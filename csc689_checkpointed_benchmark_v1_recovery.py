"""CSC689: checkpointed four-arm MaxCut benchmark, protocol V1.

Default: small DEVELOPMENT smoke test. For held-out results, use
--graph-id <held-out ID> --restart <0|1|2> --full.
Each completed arm is checkpointed separately; previous results are protected.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from cvar_objective import cvar_cut_from_counts
from fpc_auxiliary_candidates import (
    build_auxiliary_fpc_circuit, generate_auxiliary_candidates,
)
from fpc_auxiliary_selection_policy import CandidateEvidence, select_auxiliary
from fpc_schedules import build_fpc_schedules
from maxcut_classical import cut_value
from qaoa_core import build_qaoa_circuit

MANIFEST = Path('results/csc689_benchmark_manifest_v1.json')
ARMS = (
    'standard_QAOA_p2',
    'original_FPC_noisy_only',
    'original_FPC_hybrid_preview',
    'auxiliary_selection_FPC_V1',
)


def rng_for(graph_id, restart, arm, role):
    label = f'CSC689_V1|{graph_id}|{restart}|{arm}|{role}'
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], 'big')
    return np.random.default_rng(seed)


def fresh_seed(rng):
    return int(rng.integers(100_000, 2**31 - 1))


def read_config():
    with MANIFEST.open(encoding='utf-8') as f:
        config = json.load(f)
    assert config['protocol_id'] == 'CSC689_AUX_FPC_V1'
    assert config['status'] == 'frozen_for_evaluation'
    assert config['algorithm']['fpc_N'] == 2
    assert config['algorithm']['fpc_T'] == 4.0
    assert config['algorithm']['cvar_alpha'] == 0.95
    assert config['simulation']['backend'] == 'FakeGuadalupeV2'
    assert config['optimizer']['method'] == 'COBYLA'
    assert config['budget_caps']['total_calls'] == 120
    assert config['budget_caps']['selector_noisy_continuation_max'] == 72
    assert config['budget_caps']['selector_noisy_screen_max'] == 9
    assert config['budget_caps']['selector_ideal_preview_max'] == 39
    assert config['budget_caps']['hybrid_original_ideal_preview_max'] == 39
    assert config['budget_caps']['hybrid_original_noisy_max'] == 81
    assert config['comparators'] == list(ARMS)
    return config


def graph_from_record(record):
    n = int(record['n'])
    edges = [tuple(map(int, e)) for e in record['edges']]
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    assert graph.number_of_edges() == len(edges)
    assert all(d == record['degree'] for _, d in graph.degree())
    return dict(
        graph=graph, n=n, edges=edges, seed=record['seed'],
        k=record['degree'], optimum=record['maxcut_optimum'],
    )


class Experiment:
    def __init__(self, record, config, smoke):
        self.graph_id = record['id']
        self.g = graph_from_record(record)
        self.n = self.g['n']
        self.edges = self.g['edges']
        self.optimum = self.g['optimum']
        self.scores = np.array([
            cut_value(self.edges, format(i, f'0{self.n}b')[::-1])
            for i in range(2 ** self.n)
        ], dtype=float)
        assert int(self.scores.max()) == self.optimum
        self.config = config
        self.smoke = smoke
        self.N, self.T, self.P, self.alpha = 2, 4.0, 2, 0.95
        self.shots = 256 if smoke else config['simulation']['training_shots_per_noisy_call']
        self.val_shots = 1024 if smoke else config['simulation']['validation_shots_per_repeat']
        self.val_repeats = 2 if smoke else config['simulation']['validation_repeats']
        self.preview_budget = 5 if smoke else 12
        self.screen_repeats = 1 if smoke else 3
        self.continuation_cap = 8 if smoke else 72
        self.noisy_budget = 10 if smoke else 81
        self.backend = FakeGuadalupeV2()
        self.noisy_sim = AerSimulator.from_backend(
            self.backend, method='matrix_product_state')
        self.ideal_sim = AerSimulator(method='matrix_product_state')
        self.candidates = {
            c['name']: c for c in generate_auxiliary_candidates(self.g)
        }
        self.names = [
            name for name in config['algorithm']['candidates']
            if name in self.candidates
        ]
        assert self.names[0] == 'original_uniform_z'
        assert self.names[1] == 'no_auxiliary'
        assert len(self.names) in (2, 3)
        self.models = {}
        for name in self.names + ['QAOA_p2']:
            self.models[name] = self.compile_model(name)

    def make_numeric(self, name, x):
        if name == 'QAOA_p2':
            angles = np.r_[2*np.pi*x[:2], np.pi*x[2:]]
            return build_qaoa_circuit(self.edges, self.n, angles)
        return build_auxiliary_fpc_circuit(
            self.edges, self.n, x, self.N, self.candidates[name], T=self.T)

    def compile_model(self, name):
        count = 2*self.P if name == 'QAOA_p2' else 3*self.N
        phi = ParameterVector(f'phi_{name}', count)
        qc = QuantumCircuit(self.n)
        qc.h(range(self.n))
        if name == 'QAOA_p2':
            for j in range(self.P):
                for u, v in self.edges:
                    qc.rzz(-2*np.pi*phi[j], u, v)
                for q in range(self.n):
                    qc.rx(2*np.pi*phi[self.P+j], q)
        else:
            candidate = self.candidates[name]
            for j in range(self.N):
                cost, aux, mixer = phi[3*j:3*j+3]
                for u, v in self.edges:
                    qc.rzz(cost, u, v)
                for q, weight in enumerate(candidate['local_z']):
                    if abs(weight) > 1e-12:
                        qc.rz(float(weight)*aux, q)
                for u, v, weight in candidate['pair_zz']:
                    if abs(weight) > 1e-12:
                        qc.rzz(float(weight)*aux, u, v)
                for q in range(self.n):
                    qc.rx(mixer, q)

        def binder(x, circuit):
            if name == 'QAOA_p2':
                mapping = {phi[i]: float(x[i]) for i in range(2*self.P)}
            else:
                f1, f2, f3 = build_fpc_schedules(x)
                mapping = {}
                for j in range(self.N):
                    s = (j+.5)/self.N
                    mapping[phi[3*j]] = self.T/self.N*float(f2(s))
                    mapping[phi[3*j+1]] = 2*self.T/self.N*float(f3(s))
                    mapping[phi[3*j+2]] = -2*self.T/self.N*float(f1(s))
            return {k: v for k, v in mapping.items() if k in circuit.parameters}

        check = np.array([.2, .45, .3, .6]) if name == 'QAOA_p2' else np.array([.7, .4, .5])
        symbolic = Statevector.from_instruction(qc.assign_parameters(binder(check, qc))).probabilities()
        reference = Statevector.from_instruction(self.make_numeric(name, check)).probabilities()
        assert np.allclose(symbolic, reference, atol=1e-10), f'Template: {name}'
        qc.measure_all()
        compiled = transpile(
            qc, backend=self.backend,
            optimization_level=self.config['simulation']['compiler_level'],
            seed_transpiler=self.config['simulation']['compiler_seed'],
        )
        return {
            'compiled': compiled,
            'bind': binder,
            'native_2q': sum(len(op.qubits) == 2 for op in compiled.data),
            'depth': int(compiled.depth()),
        }

    def exact(self, name, x):
        probs = Statevector.from_instruction(self.make_numeric(name, x)).probabilities()
        mean = float(np.dot(probs, self.scores)/self.optimum)
        # Use the same bit-string convention as our validated objective module.
        cvar = float(cvar_cut_from_counts(
            {format(i, f'0{self.n}b'): float(p) for i, p in enumerate(probs)},
            self.edges, alpha=self.alpha))
        return mean, cvar

    def sample(self, name, x, shots, rng, noisy=True):
        model = self.models[name]
        qc = model['compiled'].assign_parameters(
            model['bind'](x, model['compiled']))
        simulator = self.noisy_sim if noisy else self.ideal_sim
        counts = simulator.run(
            qc, shots=shots, seed_simulator=fresh_seed(rng)
        ).result().get_counts()
        assert sum(counts.values()) == shots
        return counts

    def sample_stats(self, counts):
        shots = sum(counts.values())
        mean, second, popt = 0., 0., 0.
        for bits, count in counts.items():
            value = self.scores[int(bits.replace(' ', ''), 2)]/self.optimum
            w = count/shots
            mean += w*value
            second += w*value**2
            if np.isclose(value, 1):
                popt += w
        sem = np.sqrt(max(0, second-mean**2)/shots)
        cvar = float(cvar_cut_from_counts(counts, self.edges, alpha=self.alpha))
        return dict(ratio=mean, sem=float(sem), popt=popt, cvar=cvar)

    def optimize(self, name, initial, calls, rng, noisy):
        x0 = initial.copy()
        best = {'score': -np.inf, 'params': x0.copy()}
        used, attempts = 0, 0
        def objective(x):
            nonlocal used
            x = np.clip(np.asarray(x, dtype=float), 0, 1)
            if noisy:
                counts = self.sample(name, x, self.shots, rng)
                score = self.sample_stats(counts)['cvar']
            else:
                score = self.exact(name, x)[1]
            used += 1
            if used % 10 == 0 or used == calls:
                print(f'    {name} {"noisy" if noisy else "ideal"}: {used}/{calls} evaluations', flush=True)
            if score > best['score'] + 1e-12:
                best.update(score=score, params=x.copy())
            return -score
        while used < calls:
            remaining = calls-used
            # COBYLA requires >= number-of-parameters + 2 evaluations.
            if remaining < len(initial)+2:
                for _ in range(remaining):
                    objective(best['params'])
                break
            if attempts == 0:
                start = x0.copy()
            elif attempts % 2:
                start = best['params'].copy()
            else:
                start = rng.uniform(.1, .9, size=len(initial))
            before = used
            result = minimize(
                objective, start, method='COBYLA',
                bounds=[(0., 1.)]*len(initial),
                options={'maxiter': remaining, 'rhobeg': .2, 'tol': 1e-5},
            )
            assert result.nfev == used-before and used <= calls
            attempts += 1
        assert used == calls
        return best['params'].copy()

    def validate(self, name, params, rng):
        total = Counter()
        for rep in range(self.val_repeats):
            print(f'  validation {name}: repeat {rep+1}/{self.val_repeats} '
                  f'({self.val_shots} noisy shots)', flush=True)
            total.update(self.sample(name, params, self.val_shots, rng))
            print(f'  validation repeat {rep+1}: done', flush=True)
        print('  computing sampled validation statistics...', flush=True)
        summary = self.sample_stats(total)
        print('  computing exact ideal ratio...', flush=True)
        summary['ideal_ratio'] = self.exact(name, params)[0]
        return summary


def execute_arm(exp, arm, restart):
    rng = rng_for(exp.graph_id, restart, arm, 'training')
    validation_rng = rng_for(exp.graph_id, restart, arm, 'validation')
    # Shared per-graph/restart initialization for all FPC comparison arms.
    initial_rng = rng_for(exp.graph_id, restart, 'all_arms', 'initial')
    fpc_start = initial_rng.uniform(.1, .9, 3)
    qaoa_start = initial_rng.uniform(.1, .9, 4)
    ideal_calls = 0
    noisy_calls = 0
    screen_calls = 0
    screen_shots = 0
    selected = 'original_uniform_z'
    policy_detail = ''

    # Preserve completed optimization separately from final validation.
    checkpoint_dir = Path(
        'results/csc689_smoke_prevalidation_v1' if exp.smoke
        else 'results/csc689_heldout_prevalidation_v1'
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    stage_path = checkpoint_dir / (
        f'{exp.graph_id}_restart{restart}_{arm}_prevalidation.json'
    )
    resumed = stage_path.exists()
    if resumed:
        with stage_path.open(encoding='utf-8') as f:
            stage = json.load(f)
        assert stage['manifest_sha256'] == hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        assert stage['graph_id'] == exp.graph_id
        assert stage['restart'] == restart and stage['arm'] == arm
        assert stage['smoke_only'] == exp.smoke
        selected = stage['selected']
        assert selected in exp.models
        params = np.asarray(stage['params'], dtype=float)
        assert params.shape == ((4,) if selected == 'QAOA_p2' else (3,))
        assert np.all(np.isfinite(params))
        ideal_calls = int(stage['ideal_calls'])
        noisy_calls = int(stage['noisy_calls'])
        screen_calls = int(stage['screen_calls'])
        screen_shots = int(stage['screen_shots'])
        policy_detail = stage['policy_detail']
        print(f'RESUMED saved prevalidation parameters: {stage_path}', flush=True)

    if not resumed and arm == 'standard_QAOA_p2':
        selected = 'QAOA_p2'
        params = exp.optimize(selected, qaoa_start, exp.noisy_budget, rng, True)
        noisy_calls = exp.noisy_budget
    elif not resumed and arm == 'original_FPC_noisy_only':
        params = exp.optimize(selected, fpc_start, exp.noisy_budget, rng, True)
        noisy_calls = exp.noisy_budget
    elif not resumed and arm == 'original_FPC_hybrid_preview':
        previews = []
        for j in range(3):
            init = fpc_start if j == 0 else rng.uniform(.1, .9, 3)
            candidate = exp.optimize(selected, init, exp.preview_budget, rng, False)
            previews.append(candidate)
            ideal_calls += exp.preview_budget
            ideal_calls += 1  # final exact comparison after preview
        preview_best = max(previews, key=lambda x: exp.exact(selected, x)[1])
        params = exp.optimize(selected, preview_best, exp.noisy_budget, rng, True)
        noisy_calls = exp.noisy_budget
    elif not resumed and arm == 'auxiliary_selection_FPC_V1':
        evidence = []
        preview = {}
        for name in exp.names:
            candidate = exp.optimize(name, fpc_start, exp.preview_budget, rng, False)
            preview[name] = candidate
            ideal_calls += exp.preview_budget+1
            ratio, _ = exp.exact(name, candidate)
            measured = Counter()
            for _ in range(exp.screen_repeats):
                measured.update(exp.sample(name, candidate, exp.shots, rng))
            screen = exp.sample_stats(measured)
            model = exp.models[name]
            evidence.append(CandidateEvidence(
                name=name, ideal_ratio=ratio, noisy_ratio=screen['ratio'],
                noisy_sem=screen['sem'], two_qubit_gates=model['native_2q'],
                compiled_depth=model['depth'],
                trainable_parameters=2 if name == 'no_auxiliary' else 3,
                screen_evaluations=exp.preview_budget+1+exp.screen_repeats,
                screen_shots=exp.screen_repeats*exp.shots,
            ))
            print(f'  screen {name}: noisy_ratio={screen["ratio"]:.6f}', flush=True)
        budget_limit = 120 if not exp.smoke else 100
        decision = select_auxiliary(evidence, objective_budget=budget_limit)
        selected = decision['selected']
        policy_detail = json.dumps(decision['decisions'], sort_keys=True)
        screen_calls = exp.screen_repeats*len(exp.names)
        screen_shots = decision['screen_shots']
        continuation = min(exp.continuation_cap, decision['remaining_evaluations'])
        params = exp.optimize(selected, preview[selected], continuation, rng, True)
        noisy_calls = screen_calls + continuation
        assert ideal_calls + noisy_calls <= budget_limit
        print(f'  selected={selected}; continuation={continuation}', flush=True)
    elif not resumed:
        raise ValueError(arm)

    if not resumed:
        stage = {
            'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            'graph_id': exp.graph_id,
            'restart': restart,
            'arm': arm,
            'smoke_only': exp.smoke,
            'selected': selected,
            'params': params.tolist(),
            'ideal_calls': ideal_calls,
            'noisy_calls': noisy_calls,
            'screen_calls': screen_calls,
            'screen_shots': screen_shots,
            'policy_detail': policy_detail,
        }
        temporary_stage = stage_path.with_suffix('.tmp')
        with temporary_stage.open('w', encoding='utf-8') as f:
            json.dump(stage, f, indent=2)
        temporary_stage.replace(stage_path)
        print(f'SAVED prevalidation parameters: {stage_path}', flush=True)

    outcome = exp.validate(selected, params, validation_rng)
    model = exp.models[selected]
    # Native resources refer to the parameterized circuit ACTUALLY simulated.
    result = {
        'protocol_id': 'CSC689_AUX_FPC_V1',
        'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        'initial_parameters': repr((qaoa_start if arm == 'standard_QAOA_p2' else fpc_start).tolist()),
        'graph_id': exp.graph_id, 'restart': restart, 'arm': arm,
        'selected_candidate': selected, 'noisy_ratio': outcome['ratio'],
        'shot_sem': outcome['sem'], 'optimal_probability': outcome['popt'],
        'noisy_cvar': outcome['cvar'], 'ideal_ratio': outcome['ideal_ratio'],
        'ideal_calls': ideal_calls, 'noisy_calls': noisy_calls,
        'screen_noisy_calls': screen_calls, 'training_noisy_shots': noisy_calls*exp.shots,
        'ideal_preview_calls': ideal_calls, 'screen_shots': screen_shots,
        'validation_shots': exp.val_repeats*exp.val_shots,
        'native_2q_template': model['native_2q'],
        'compiled_template_depth': model['depth'],
        'parameters': repr(params.tolist()),
        'policy_decisions': policy_detail, 'smoke_only': exp.smoke,
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph-id', default='n8_seed0')
    parser.add_argument('--restart', type=int, default=0)
    parser.add_argument('--full', action='store_true', help='Required for held-out graphs')
    args = parser.parse_args()
    config = read_config()
    records = config['development_graphs'] + config['held_out_graphs']
    matches = [g for g in records if g['id'] == args.graph_id]
    if len(matches) != 1:
        raise ValueError('Unknown graph ID')
    heldout = args.graph_id in {g['id'] for g in config['held_out_graphs']}
    if heldout != args.full:
        raise ValueError('Use --full ONLY with a held-out graph; omit it for development smoke')
    if not 0 <= args.restart < 3:
        raise ValueError('Restart must be 0, 1, or 2')
    smoke = not args.full
    output_dir = Path('results/csc689_smoke_checkpoints_v1' if smoke
                      else 'results/csc689_heldout_checkpoints_v1')
    output_dir.mkdir(parents=True, exist_ok=True)
    exp = Experiment(matches[0], config, smoke)
    print(f'=== CSC689 FOUR-ARM CHECKPOINTED {"SMOKE" if smoke else "HELD-OUT"} RUN ===', flush=True)
    print(f'Graph={args.graph_id}, restart={args.restart}; candidates={exp.names}', flush=True)
    print(f'Shots/call={exp.shots}; validation={exp.val_repeats}x{exp.val_shots}', flush=True)
    for arm in ARMS:
        path = output_dir/f'{args.graph_id}_restart{args.restart}_{arm}.json'
        if path.exists():
            with path.open(encoding='utf-8') as f:
                saved = json.load(f)
            assert saved['arm'] == arm and saved['graph_id'] == args.graph_id
            assert saved['restart'] == args.restart and saved['smoke_only'] == smoke
            assert saved['manifest_sha256'] == hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
            print(f'SKIPPED saved checkpoint: {arm}', flush=True)
            continue
        print(f'RUNNING: {arm}', flush=True)
        row = execute_arm(exp, arm, args.restart)
        # Atomic checkpoint: interruptions cannot leave a partially written result.
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as f:
            json.dump(row, f, indent=2)
        temporary.replace(path)
        print(f'  ratio={row["noisy_ratio"]:.6f}; ideal_calls={row["ideal_calls"]}; noisy_calls={row["noisy_calls"]}', flush=True)
        print(f'  saved={path}', flush=True)
    print('Four-arm checkpointed run completed!', flush=True)


if __name__ == '__main__':
    main()
