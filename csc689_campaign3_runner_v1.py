"""CSC689 Campaign 3 — checkpointed circuit-depth benchmark, frozen V1 policy.

Place beside the EXISTING CSC689 Python modules, then use:
    python csc689_campaign3_runner_v1.py --prepare
    python csc689_campaign3_runner_v1.py --pilot
    python csc689_campaign3_runner_v1.py --queue --size 8
    python csc689_campaign3_runner_v1.py --queue --size 10

Repeat the exact --queue command after Ctrl+C. Completed units, algorithm arms,
validation repetitions, selector samples, and *individual optimizer objective
calls* are checkpointed. If interrupted during a quantum simulation, only that
unfinished evaluation must repeat. Resumed optimization replays saved objective
values, verifying every parameter vector. It must NEVER silently change the
frozen V1 decision function.

Campaign 3 is a separate, newly frozen depth study. Legacy arm ID
"standard_QAOA_p2" refers to QAOA at ACTUAL p=depth in this campaign.

Design (prespecified, resource-constrained):
  - Three new n=8 graph instances: depths 1,2,3,5,7,10 in all three envs.
  - Two new n=10 graph instances: depths 1,2,10 in all three envs;
    depths 3,5,7 in ideal continuation only (V1 STILL has noisy screening).
  - COBYLA, restart 0, 4 algorithms, training CVaR(.95), final mean cut/OPT.
  - Same objective-call caps and shot counts as Campaign 2; detailed cost ledger.
  - 5x10,000 validation shots per sampled case. Different pipelines have
    different ideal/noisy effort, all reported; do not call this equal-cost.
  - No graph/optimizer/policy tuning from previously observed performance.

IMPORTANT: n=8 graphs may be isomorphic to older campaigns' graphs. The
frozen protocol records legacy overlap. Do not pool campaigns as replicates.
High-depth n=10 noisy work is selectively omitted for measured runtime reasons.
"""

import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit.quantum_info import Statevector

import csc689_checkpointed_benchmark_v1 as base
import csc689_campaign2_runner_v1 as c2
from csc689_campaign3_depth_probe_v1 import DepthExperiment, DEPTHS
from csc689_optimizer_budget_pilot_v1 import bounded_minimize

VERSION = 'CSC689_C3_FROZEN_DEPTH_V1_20261111'
ROOT = Path('results/csc689_campaign3_v1')
PROTOCOL_PATH = ROOT / 'frozen_depth_protocol.json'
ARMS = tuple(base.ARMS)
ENVS = ('ideal', 'finite_shot', 'device_noisy')
METHOD = 'COBYLA'
SIZES = (8, 10)
SHOTS = 1024
VAL_REPS = 5
VAL_SHOTS = 10000
SETTINGS = {
    'depths': list(DEPTHS), 'n8_graph_count': 3, 'n10_graph_count': 2,
    'n8_env_by_depth': {str(d): list(ENVS) for d in DEPTHS},
    'n10_env_by_depth': {str(d): list(ENVS if d in (1,2,10) else ('ideal',)) for d in DEPTHS},
    'optimizer': METHOD, 'restart': 0, 'training_shots_per_sampled_call': SHOTS,
    'validation_repeats': VAL_REPS, 'validation_shots_per_repeat': VAL_SHOTS,
    'baseline_final_calls': 81, 'hybrid_ideal_starts': 3,
    'preview_calls_per_start': 12, 'selector_screen_repetitions': 3,
    'selector_continuation_calls': 72, 'selector_total_budget': 120,
    'fpc_fixed_schedule_coordinates': 3, 'qaoa_variables': '2 * layer_count',
    'fpc_T': 4.0, 'cvar_alpha': .95, 'compiler_level': 2,
    'compiler_seed': 2027, 'backend': 'FakeGuadalupeV2',
    'simulator_method': 'density_matrix',
    'note': 'Original frozen V1 noisy screening retained even for ideal and finite-shot continuation.'
}
SOURCES = ('csc689_checkpointed_benchmark_v1.py', 'csc689_campaign2_runner_v1.py',
           'csc689_campaign3_depth_probe_v1.py', 'csc689_optimizer_budget_pilot_v1.py',
           'fpc_auxiliary_candidates.py', 'fpc_auxiliary_selection_policy.py',
           'fpc_schedules.py', 'qaoa_core.py', 'maxcut_classical.py', 'cvar_objective.py',
           'csc689_campaign3_runner_v1.py')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_hashes():
    return {name: digest(Path(name).read_bytes()) for name in SOURCES}


def seed_for(*parts):
    payload = '|'.join(map(str, (VERSION, *parts))).encode('utf-8')
    return 100000 + int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') % 2000000000


def rng_for(*parts):
    return np.random.default_rng(seed_for(*parts))


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def read_checked(path, ident):
    if not path.exists():
        return None
    obj = json.loads(path.read_text(encoding='utf-8'))
    for key, val in ident.items():
        if obj.get(key) != val:
            raise RuntimeError(f'Checkpoint mismatch on {key}: {path}')
    return obj


def graph_record(n, seed):
    g = nx.random_regular_graph(d=n//2, n=n, seed=seed)
    edges = sorted(tuple(sorted(e)) for e in g.edges())
    optimum = max(sum(bits[u] != bits[v] for u, v in edges)
                  for bits in itertools.product((0, 1), repeat=n))
    return dict(id=f'c3_n{n}_seed{seed}', n=n, seed=seed, degree=n//2,
                edges=[list(edge) for edge in edges], maxcut_optimum=int(optimum))


def build_fresh_graphs(original, c2proto):
    previous = original['development_graphs'] + original['held_out_graphs'] + c2proto['new_test_graphs']
    old_by_n = {}
    for n in SIZES:
        old_by_n[n] = []
        for rec in previous:
            if int(rec['n']) == n:
                g = nx.Graph()
                g.add_nodes_from(range(n))
                g.add_edges_from(rec['edges'])
                old_by_n[n].append(g)
    fresh = []
    for n, seed_begin, count in ((8, 71001, SETTINGS['n8_graph_count']),
                                 (10, 81001, SETTINGS['n10_graph_count'])):
        new_graphs = []
        for seed in range(seed_begin, seed_begin+5000):
            rec = graph_record(n, seed)
            g = nx.Graph()
            g.add_nodes_from(range(n))
            g.add_edges_from(rec['edges'])
            if any(nx.is_isomorphic(g, old) for old in new_graphs):
                continue
            rec['isomorphic_to_legacy_graph'] = any(nx.is_isomorphic(g, old) for old in old_by_n[n])
            fresh.append(rec)
            new_graphs.append(g)
            if len(new_graphs) == count:
                break
        if len(new_graphs) != count:
            raise RuntimeError(f'Could not generate {count} distinct n={n} graph classes')
    return fresh


def expected_units(proto, size=None):
    for rec in proto['graphs']:
        n = int(rec['n'])
        if size is not None and n != size:
            continue
        by_depth = SETTINGS['n8_env_by_depth'] if n == 8 else SETTINGS['n10_env_by_depth']
        for depth in DEPTHS:
            for env in by_depth[str(depth)]:
                yield rec['id'], depth, env


def prepare():
    c2proto = c2.load_locked()  # Original C1 & C2 settings and code must be intact.
    original = base.read_config()
    if tuple(DEPTHS) != (1,2,3,5,7,10):
        raise RuntimeError('Depth feasibility file does not match C3 plan')
    protocol = dict(version=VERSION, status='frozen_before_campaign3_evaluation',
                    settings=SETTINGS, source_sha256=source_hashes(),
                    original_manifest_sha256=digest(base.MANIFEST.read_bytes()),
                    c2_protocol_sha256=digest(c2.FROZEN.read_bytes()),
                    arms=list(ARMS), graphs=build_fresh_graphs(original, c2proto),
                    development_pilot=dict(graph_id='n8_seed3', depth=3,
                                           environment='device_noisy', optimizer=METHOD),
                    notice='Depth-study graphs chosen by deterministic seed search for distinct C3 isomorphism classes; prior overlap recorded; no outcome filtering.')
    if PROTOCOL_PATH.exists():
        previous = json.loads(PROTOCOL_PATH.read_text(encoding='utf-8'))
        if previous != protocol:
            raise RuntimeError('Frozen protocol would change. Refusing overwrite.')
    else:
        atomic_json(PROTOCOL_PATH, protocol)
    units = list(expected_units(protocol))
    print('FROZEN Campaign 3:', PROTOCOL_PATH, flush=True)
    print('Graphs:', ', '.join(rec['id'] for rec in protocol['graphs']), flush=True)
    print(f'{len(units)} four-arm units; n8 all six depths x three environments; n10 partial noisy grid.', flush=True)
    print('Use --pilot, then --queue --size 8. Ctrl+C and rerun the same queue command to resume.', flush=True)
    return protocol


def load_protocol():
    if not PROTOCOL_PATH.exists():
        raise RuntimeError('First run python csc689_campaign3_runner_v1.py --prepare')
    p = json.loads(PROTOCOL_PATH.read_text(encoding='utf-8'))
    if p.get('version') != VERSION or p.get('status') != 'frozen_before_campaign3_evaluation':
        raise RuntimeError('Unexpected C3 frozen protocol identity')
    if p['settings'] != SETTINGS or p['arms'] != list(ARMS):
        raise RuntimeError('C3 protocol settings have changed')
    if p['source_sha256'] != source_hashes():
        raise RuntimeError('C3 source code changed since --prepare: investigate before resuming')
    if p['original_manifest_sha256'] != digest(base.MANIFEST.read_bytes()):
        raise RuntimeError('C1 manifest changed')
    if p['c2_protocol_sha256'] != digest(c2.FROZEN.read_bytes()):
        raise RuntimeError('C2 frozen protocol changed')
    c2.load_locked()
    return p


def exp_for(record, depth):
    exp = DepthExperiment(record, base.read_config(), depth)
    exp.shots = SHOTS
    if not exp.N == exp.P == depth or exp.alpha != .95 or exp.T != 4.0:
        raise RuntimeError('DepthExperiment did not honor requested depth/settings')
    return exp


def paths(kind, graph_id, depth, env, arm):
    folder = ROOT / kind
    stem = f'{graph_id}_depth{depth}_{METHOD}_{env}_r0_{arm}'
    return folder, stem, folder / f'{stem}_training.json', folder / f'{stem}_final.json'


def identity(proto, kind, graph_id, depth, env, arm):
    return dict(version=VERSION, protocol_sha256=digest(PROTOCOL_PATH.read_bytes()),
                kind=kind, graph_id=graph_id, layer_count=depth,
                optimizer=METHOD, environment=env, restart=0, arm=arm,
                training_shots=SHOTS, validation_shots_per_repeat=VAL_SHOTS)


def train(exp, proto, kind, arm, env, depth):
    graph_id = exp.graph_id
    folder, stem, _, _ = paths(kind, graph_id, depth, env, arm)
    ident = identity(proto, kind, graph_id, depth, env, arm)
    common = rng_for('shared_start', graph_id, depth, 0)
    fpc_start = common.uniform(.1, .9, 3)
    qaoa_start = common.uniform(.1, .9, 2*depth)
    account = dict(ideal_calls=0, finite_shot_calls=0, noisy_calls=0,
                   ideal_preview_calls=0, selection_noisy_calls=0, screen_shots=0,
                   continuation_calls=0, objective_computation_seconds=0.0,
                   selector_screen_seconds=0.0)
    evaluations = []
    started = time.perf_counter()

    def phase(name, initial, phase_env, cap, role):
        phase_path = folder / f'{stem}_{role}_{name}_objective_trace.json'
        phase_id = {**ident, 'role':role, 'candidate':name, 'phase_environment':phase_env,
                    'evaluation_cap':cap, 'initial_params':np.asarray(initial).tolist()}
        saved = read_checked(phase_path, phase_id)
        trace = list(saved.get('trace', [])) if saved else []
        rng = rng_for('phase_shots', graph_id, depth, env, arm, role, name)
        if trace:
            rng.bit_generator.state = trace[-1]['rng_state_after']
        replay_index = 0

        def score(params):
            nonlocal replay_index
            x = np.clip(np.asarray(params, dtype=float), 0, 1)
            if replay_index < len(trace):
                old = trace[replay_index]
                if not np.allclose(x, np.asarray(old['params']), rtol=0, atol=1e-10):
                    raise RuntimeError(f'Optimizer replay diverged in {phase_path} at evaluation {replay_index+1}; do not continue')
                replay_index += 1
                return float(old['score'])
            t0 = time.perf_counter()
            if phase_env == 'ideal':
                value = float(exp.exact(name, x)[1])
            else:
                counts = exp.sample(name, x, SHOTS, rng, noisy=phase_env=='device_noisy')
                value = float(exp.sample_stats(counts)['cvar'])
            objective_seconds = time.perf_counter() - t0
            if not math.isfinite(value):
                raise RuntimeError('Nonfinite training score')
            trace.append(dict(params=x.tolist(), score=value, rng_state_after=rng.bit_generator.state,
                              objective_seconds=objective_seconds))
            replay_index += 1
            atomic_json(phase_path, {**phase_id, 'trace': trace})
            if len(trace) % 10 == 0:
                print(f'    {arm} depth={depth} {role}: saved {len(trace)}/{cap} evaluations', flush=True)
            return value

        result = bounded_minimize(score, initial, METHOD, cap,
                                  seed_for('spsa', graph_id, depth, env, arm, role, name))
        if replay_index != len(trace) or result['calls'] != len(trace):
            raise RuntimeError('Training trace length mismatch at optimization completion')
        counter = {'ideal':'ideal_calls', 'finite_shot':'finite_shot_calls',
                   'device_noisy':'noisy_calls'}[phase_env]
        account[counter] += result['calls']
        # Replayed computations retain their original runtime in the durable trace.
        account['objective_computation_seconds'] += sum(t['objective_seconds'] for t in trace)
        evaluations.append(dict(candidate=name, role=role, environment=phase_env,
                                actual_calls=result['calls'], cap=cap))
        return result

    def screen(name, x):
        aggregate = Counter()
        for rep in range(SETTINGS['selector_screen_repetitions']):
            path = folder / f'{stem}_selector_screen_{name}_rep{rep+1}.json'
            sid = {**ident, 'candidate':name, 'screen_repeat':rep,
                   'screen_shots_per_repeat':SHOTS}
            old = read_checked(path, sid)
            if old is None:
                rng = rng_for('selector_screen', graph_id, depth, env, arm, name, rep)
                sample_started = time.perf_counter()
                counts = exp.sample(name, x, SHOTS, rng, noisy=True)
                screen_seconds = time.perf_counter()-sample_started
                atomic_json(path, {**sid, 'params':np.asarray(x).tolist(), 'counts':counts,
                                   'sample_seconds':screen_seconds})
            else:
                if not np.allclose(np.asarray(old['params']), x, rtol=0, atol=1e-10):
                    raise RuntimeError('Frozen selector sample parameter mismatch')
                counts = old['counts']
                screen_seconds = old['sample_seconds']
            account['selector_screen_seconds'] += screen_seconds
            if sum(counts.values()) != SHOTS:
                raise RuntimeError('Selector screen wrong shots')
            aggregate.update(counts)
            account['noisy_calls'] += 1
            account['selection_noisy_calls'] += 1
            account['screen_shots'] += SHOTS
        return exp.sample_stats(aggregate)

    if arm == 'standard_QAOA_p2':
        selected = 'QAOA_p2'  # Legacy ID; actual number of layers = depth.
        result = phase(selected, qaoa_start, env, SETTINGS['baseline_final_calls'], 'final')
        decisions = []
    elif arm == 'original_FPC_noisy_only':
        selected = 'original_uniform_z'
        result = phase(selected, fpc_start, env, SETTINGS['baseline_final_calls'], 'final')
        decisions = []
    elif arm == 'original_FPC_hybrid_preview':
        selected = 'original_uniform_z'
        previews = []
        for j in range(SETTINGS['hybrid_ideal_starts']):
            initial = fpc_start if j == 0 else rng_for('hybrid_start', graph_id, depth, env, j).uniform(.1,.9,3)
            p = phase(selected, initial, 'ideal', SETTINGS['preview_calls_per_start'], f'preview{j}')
            account['ideal_calls'] += 1
            previews.append((exp.exact(selected, p['params'])[1], p['params']))
        account['ideal_preview_calls'] = account['ideal_calls']
        result = phase(selected, max(previews, key=lambda x:x[0])[1], env,
                       SETTINGS['baseline_final_calls'], 'final')
        decisions = []
    elif arm == 'auxiliary_selection_FPC_V1':
        candidate_params = {}
        evidence = []
        for name in exp.names:
            p = phase(name, fpc_start, 'ideal', SETTINGS['preview_calls_per_start'], f'preview_{name}')
            candidate_params[name] = p['params']
            exact_ratio, _ = exp.exact(name, p['params'])
            account['ideal_calls'] += 1
            stats = screen(name, p['params'])
            model = exp.models[name]
            evidence.append(base.CandidateEvidence(
                name=name, ideal_ratio=exact_ratio, noisy_ratio=stats['ratio'],
                noisy_sem=stats['sem'], two_qubit_gates=model['native_2q'],
                compiled_depth=model['depth'],
                trainable_parameters=2 if name=='no_auxiliary' else 3,
                screen_evaluations=p['calls']+1+SETTINGS['selector_screen_repetitions'],
                screen_shots=SHOTS*SETTINGS['selector_screen_repetitions']))
        account['ideal_preview_calls'] = account['ideal_calls']
        decision = base.select_auxiliary(evidence, objective_budget=SETTINGS['selector_total_budget'])
        selected = decision['selected']
        decisions = decision['decisions']
        continuation_cap = min(SETTINGS['selector_continuation_calls'], decision['remaining_evaluations'])
        result = phase(selected, candidate_params[selected], env, continuation_cap, 'final')
    else:
        raise RuntimeError('Unexpected frozen algorithm arm')

    account['continuation_calls'] = result['calls']
    account['total_training_calls'] = account['ideal_calls']+account['finite_shot_calls']+account['noisy_calls']
    account['sampled_training_shots'] = (account['finite_shot_calls']+account['noisy_calls'])*SHOTS
    if account['total_training_calls'] > SETTINGS['selector_total_budget']:
        raise RuntimeError('Training budget exceeded')
    recorded_compute_seconds = account['objective_computation_seconds'] + account['selector_screen_seconds']
    return dict(params=result['params'], initial_params=(qaoa_start if selected=='QAOA_p2' else fpc_start).tolist(),
                selected_candidate=selected, training_environment=env, optimizer=METHOD,
                actual_p=depth, actual_N=depth, qaoa_nominal_parameters=2*depth,
                fpc_nominal_parameters=3, accounts=account, phase_evaluations=evaluations,
                selection_decisions=decisions, best_training_score=result['best_training_score'],
                optimizer_calls_final=result['calls'], optimizer_status=result['message'],
                elapsed_training_seconds=recorded_compute_seconds,
                training_runtime_definition='Sum of checkpointed objective and selector sample durations; excludes setup/optimizer overhead',
                session_wall_seconds=time.perf_counter()-started)


def graph_for(proto, kind, graph_id):
    if kind == 'development_pilot':
        dev = {rec['id']:rec for rec in base.read_config()['development_graphs']}
        if graph_id not in dev:
            raise RuntimeError('Pilot cannot use held-out graph')
        return dev[graph_id]
    graphs = {rec['id']:rec for rec in proto['graphs']}
    if graph_id not in graphs:
        raise RuntimeError('Test graph not in frozen Campaign 3')
    return graphs[graph_id]


def validation_worker(proto, args):
    kind, graph_id, depth, env, arm, rep = args.kind, args.graph_id, args.depth, args.environment, args.arm, args.validation_repeat
    folder, stem, train_path, _ = paths(kind, graph_id, depth, env, arm)
    ident = identity(proto, kind, graph_id, depth, env, arm)
    training = read_checked(train_path, ident)
    if training is None:
        raise RuntimeError('Missing training checkpoint')
    params = training['params']
    name = training['selected_candidate']
    rep_path = folder / f'{stem}_validation_rep{rep+1}.json'
    rid = {**ident, 'validation_repeat':rep, 'validation_shots':VAL_SHOTS}
    prior = read_checked(rep_path, rid)
    if prior is not None:
        if prior['params'] != params or sum(prior['counts'].values()) != VAL_SHOTS:
            raise RuntimeError('Invalid existing validation checkpoint')
        print(f'SKIPPED saved validation repeat {rep+1}', flush=True)
        return
    exp = exp_for(graph_for(proto, kind, graph_id), depth)
    rng = rng_for('validation', kind, graph_id, depth, env, arm, rep)
    counts = exp.sample(name, np.asarray(params, dtype=float), VAL_SHOTS, rng,
                        noisy=env == 'device_noisy')
    if sum(counts.values()) != VAL_SHOTS:
        raise RuntimeError('Validation shot mismatch')
    atomic_json(rep_path, {**rid, 'params': params, 'counts': counts})
    print(f'SAVED validation repeat {rep+1}/{VAL_REPS}', flush=True)


def validate(exp, proto, kind, graph_id, depth, env, arm, training):
    params = np.asarray(training['params'], dtype=float)
    name = training['selected_candidate']
    ideal_ratio, _ = exp.exact(name, params)
    probs = Statevector.from_instruction(exp.make_numeric(name, params)).probabilities()
    ideal_popt = float(np.sum(probs[np.isclose(exp.scores, exp.optimum)]))
    if env == 'ideal':
        return dict(ratio=ideal_ratio, sem=0.0, optimal_probability=ideal_popt,
                    ideal_at_trained=ideal_ratio, validation_shots=0)
    folder, stem, _, _ = paths(kind, graph_id, depth, env, arm)
    ident = identity(proto, kind, graph_id, depth, env, arm)
    combined = Counter()
    for rep in range(VAL_REPS):
        path = folder / f'{stem}_validation_rep{rep+1}.json'
        rid = {**ident, 'validation_repeat':rep, 'validation_shots':VAL_SHOTS}
        old = read_checked(path, rid)
        if old is None:
            cmd = [sys.executable, str(Path(__file__).resolve()), '--worker',
                   '--kind', kind, '--graph-id',graph_id, '--depth',str(depth),
                   '--environment',env, '--arm',arm, '--validation-repeat',str(rep)]
            completed = subprocess.run(cmd, check=False)
            if completed.returncode != 0:
                raise RuntimeError(f'Validation subprocess failed at repeat {rep+1} (exit {completed.returncode}); safe to rerun')
            old = read_checked(path, rid)
        if old is None or old['params'] != training['params'] or sum(old['counts'].values()) != VAL_SHOTS:
            raise RuntimeError('Invalid saved validation result')
        combined.update(old['counts'])
    stats = exp.sample_stats(combined)
    return dict(ratio=stats['ratio'], sem=stats['sem'], optimal_probability=stats['popt'],
                ideal_at_trained=ideal_ratio, validation_shots=VAL_REPS*VAL_SHOTS)


def regenerate_summary(kind):
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    fields = ['graph_id','layer_count','optimizer','environment','arm','selected_candidate',
              'ratio','sem','optimal_probability','ideal_at_trained', 'compiled_depth',
              'native_two_qubit_gates','nominal_optimizer_parameters','effective_circuit_parameters',
              'elapsed_training_seconds','total_training_calls','ideal_calls','finite_shot_calls',
              'noisy_calls','screen_shots','sampled_training_shots','validation_shots']
    rows = []
    for path in sorted(folder.glob('*_final.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        rows.append({field: ({**row, **row['accounts']}).get(field) for field in fields})
    with (folder/'summary.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return folder/'summary.csv'


def run_one(proto, kind, graph_id, depth, env):
    if kind == 'new_heldout':
        if (graph_id, depth, env) not in set(expected_units(proto)):
            raise RuntimeError('Requested configuration is outside frozen Campaign 3 matrix')
    elif kind != 'development_pilot' or (graph_id, depth, env) != ('n8_seed3',3,'device_noisy'):
        raise RuntimeError('Unexpected pilot configuration')
    exp = exp_for(graph_for(proto, kind, graph_id), depth)
    print(f'=== Campaign 3 {kind}: {graph_id} depth={depth} optimizer={METHOD} env={env} ===', flush=True)
    print('V1 frozen; ideal/finite-shot V1 uses noisy selection screening and that cost is recorded.', flush=True)
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        _, stem, train_path, final_path = paths(kind, graph_id, depth, env, arm)
        ident = identity(proto, kind, graph_id, depth, env, arm)
        prior = read_checked(final_path, ident)
        if prior is not None:
            print(f'SKIPPED completed {arm}', flush=True)
            continue
        training = read_checked(train_path, ident)
        if training is None:
            print(f'TRAINING {arm}', flush=True)
            training = {**ident, **train(exp, proto, kind, arm, env, depth)}
            atomic_json(train_path, training)
            print(f'SAVED training {arm}', flush=True)
        else:
            print(f'RESUMED saved training {arm}', flush=True)
        quality = validate(exp, proto, kind, graph_id, depth, env, arm, training)
        selected = training['selected_candidate']
        model = exp.models[selected]
        result = {**training, **quality,
                  'compiled_depth':model['depth'], 'native_two_qubit_gates':model['native_2q'],
                  'nominal_optimizer_parameters':2*depth if arm=='standard_QAOA_p2' else 3,
                  'effective_circuit_parameters':2*depth if arm=='standard_QAOA_p2' else
                      2 if selected=='no_auxiliary' else 3}
        atomic_json(final_path, result)
        a = training['accounts']
        print(f"DONE {arm}: ratio={result['ratio']:.6f}, calls ideal/finite/noisy="
              f"{a['ideal_calls']}/{a['finite_shot_calls']}/{a['noisy_calls']}", flush=True)
    summary = regenerate_summary(kind)
    print('COMPLETE four-arm unit:', graph_id, depth, env, '| Summary:', summary, flush=True)


def completed_unit(proto, graph_id, depth, env):
    for arm in ARMS:
        *_, final_path = paths('new_heldout',graph_id,depth,env,arm)
        ident = identity(proto,'new_heldout',graph_id,depth,env,arm)
        data = read_checked(final_path, ident)
        if data is None:
            return False
        if not isinstance(data.get('ratio'), (float,int)) or not math.isfinite(data['ratio']):
            raise RuntimeError('Invalid ratio in final checkpoint')
        if data.get('validation_shots') != (0 if env == 'ideal' else VAL_REPS*VAL_SHOTS):
            raise RuntimeError('Wrong final validation shot count')
    return True


def queue(proto, size, dry_run=False):
    units = list(expected_units(proto,size))
    todo = [u for u in units if not completed_unit(proto,*u)]
    print(f'Campaign 3 frozen depth study: {len(units)} selected units, '
          f'{len(units)-len(todo)} complete, {len(todo)} remaining.', flush=True)
    if dry_run:
        for unit in units:
            print(('SKIP' if completed_unit(proto,*unit) else 'RUN '), *unit, flush=True)
        return
    logs = ROOT / 'queue_logs'
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / ('queue_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S')+'.log')
    with log_path.open('a', encoding='utf-8') as log:
        def emit(message):
            print(message, flush=True)
            log.write(message+'\n')
            log.flush()
        emit(f'QUEUE start size={size if size else "ALL"}; log={log_path}')
        for i, unit in enumerate(todo,1):
            graph_id, depth, env = unit
            if completed_unit(proto,*unit):
                emit(f'ALREADY COMPLETE {i}/{len(todo)}: {unit}')
                continue
            emit(f'RUN {i}/{len(todo)}: graph={graph_id} depth={depth} environment={env}')
            command = [sys.executable,str(Path(__file__).resolve()),'--run',
                       '--graph-id',graph_id,'--depth',str(depth),'--environment',env]
            child = None
            started = time.perf_counter()
            try:
                child = subprocess.Popen(command, stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                         text=True,encoding='utf-8',errors='replace',bufsize=1,
                                         creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0))
                for line in child.stdout:
                    print(line,end='',flush=True)
                    log.write(line)
                    log.flush()
                code = child.wait()
            except KeyboardInterrupt:
                if child is not None and child.poll() is None:
                    # On Windows, signal the entire child group, including a validation worker.
                    if os.name == 'nt':
                        try:
                            child.send_signal(signal.CTRL_BREAK_EVENT)
                        except OSError:
                            child.terminate()
                    else:
                        child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                raise
            finally:
                if child is not None and child.stdout is not None:
                    child.stdout.close()
            if code != 0:
                emit(f'STOPPED: run returned exit code {code}; all completed checkpoints are safe')
                raise SystemExit(code)
            if not completed_unit(proto,*unit):
                raise RuntimeError('Runner exited without all 4 validated final checkpoints')
            emit(f'PASSED {i}/{len(todo)} in {time.perf_counter()-started:.1f}s')
        emit('QUEUE COMPLETE; results at '+str(ROOT/'new_heldout'/'summary.csv'))
    print('Full queue log:',log_path,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true')
    group.add_argument('--pilot',action='store_true')
    group.add_argument('--run',action='store_true')
    group.add_argument('--queue',action='store_true')
    group.add_argument('--status',action='store_true')
    group.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--size',type=int,choices=SIZES,help='Only n=8 or only n=10 for queue')
    parser.add_argument('--graph-id')
    parser.add_argument('--depth',type=int,choices=DEPTHS)
    parser.add_argument('--environment',choices=ENVS)
    parser.add_argument('--dry-run',action='store_true',help='For --queue: list plans and skips')
    parser.add_argument('--kind',choices=('new_heldout','development_pilot'),help=argparse.SUPPRESS)
    parser.add_argument('--arm',choices=ARMS,help=argparse.SUPPRESS)
    parser.add_argument('--validation-repeat',type=int,help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    proto = load_protocol()
    if args.pilot:
        run_one(proto, 'development_pilot', 'n8_seed3', 3, 'device_noisy')
    elif args.status:
        for size in SIZES:
            units = list(expected_units(proto,size))
            complete = sum(completed_unit(proto,*u) for u in units)
            print(f'n={size}: {complete}/{len(units)} four-arm units completed',flush=True)
    elif args.queue:
        queue(proto,args.size,args.dry_run)
    elif args.run:
        if args.graph_id is None or args.depth is None or args.environment is None:
            parser.error('--run requires --graph-id --depth --environment')
        run_one(proto,'new_heldout',args.graph_id,args.depth,args.environment)
    elif args.worker:
        if not (args.graph_id and args.depth is not None and args.environment and
                args.kind and args.arm and args.validation_repeat is not None and
                0 <= args.validation_repeat < VAL_REPS):
            parser.error('Incomplete validation worker identity')
        validation_worker(proto,args)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('INTERRUPTED. Your completed objective/selection/validation checkpoints are safe. '
              'Rerun the SAME command to resume.', file=sys.stderr, flush=True)
        raise SystemExit(130)
