"""CSC689 Campaign 3: depth 1,2,3,5,7,10 DEVELOPMENT-ONLY feasibility probe.

Run:
    python csc689_campaign3_depth_probe_v1.py --probe

Does NOT optimize, select V1 auxiliaries, generate held-out evidence, or modify
Campaign 1/2. It checks numeric-vs-compiled parameterization and profiles small
noise samples for QAOA and original FPC at each layer count, on n8 development
and a reproducible synthetic n10 development graph. It checks the frozen C2
manifest/source fingerprints before running.
"""
import argparse
import csv
import hashlib
import itertools
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

import csc689_checkpointed_benchmark_v1 as base
import csc689_campaign2_runner_v1 as c2

VERSION = 'CSC689_CAMPAIGN3_DEPTH_PROBE_V1'
ROOT = Path('results/csc689_campaign3_depth_probe_v1')
DEPTHS = (1, 2, 3, 5, 7, 10)
SHOTS = 256


def checksum(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode('utf-8')).hexdigest()


def synthetic_n10():
    # Independent of all research results: this is a feasibility graph ONLY.
    n, degree, seed = 10, 5, 910031
    g = nx.random_regular_graph(degree, n, seed=seed)
    edges = sorted(tuple(sorted(edge)) for edge in g.edges())
    optimum = max(sum(bits[u] != bits[v] for u, v in edges)
                  for bits in itertools.product((0, 1), repeat=n))
    return dict(id='c3_dev_n10_seed910031', n=n, seed=seed, degree=degree,
                edges=[list(e) for e in edges], maxcut_optimum=optimum)


class DepthExperiment(base.Experiment):
    """Reuse the frozen QAOA/FPC circuits, allowing p=N=depth.

    base.Experiment assumes p=N=2, so its initializer and the QAOA numeric
    angle expansion must be generalized. Training/selection policy is NOT edited.
    """

    def __init__(self, record, manifest, depth):
        if depth not in DEPTHS:
            raise ValueError('Depth not in planned set')
        self.graph_id = record['id']
        self.g = base.graph_from_record(record)
        self.n = self.g['n']
        self.edges = self.g['edges']
        self.optimum = self.g['optimum']
        self.scores = np.array([
            base.cut_value(self.edges, format(i, f'0{self.n}b')[::-1])
            for i in range(2 ** self.n)
        ], dtype=float)
        if int(self.scores.max()) != self.optimum:
            raise AssertionError('MaxCut reference mismatch')
        self.config = manifest
        self.smoke = True
        self.N = self.P = depth
        self.T = 4.0
        self.alpha = .95
        self.shots = SHOTS
        self.backend = base.FakeGuadalupeV2()
        self.noisy_sim = AerSimulator.from_backend(
            self.backend, method='density_matrix',
            max_parallel_threads=4, max_parallel_shots=1,
            max_parallel_experiments=1)
        self.ideal_sim = AerSimulator(
            method='density_matrix', max_parallel_threads=4,
            max_parallel_shots=1, max_parallel_experiments=1)
        self.candidates = {x['name']: x for x in base.generate_auxiliary_candidates(self.g)}
        self.names = [name for name in manifest['algorithm']['candidates']
                      if name in self.candidates]
        if self.names[:2] != ['original_uniform_z', 'no_auxiliary']:
            raise AssertionError('Frozen V1 candidate ordering changed')
        self.models = {name: self.compile_model(name)
                       for name in self.names + ['QAOA_p2']}

    def make_numeric(self, name, x):
        x = np.asarray(x, dtype=float)
        if name == 'QAOA_p2':
            if x.shape != (2 * self.P,):
                raise ValueError(f'Expected {2*self.P} QAOA coordinates')
            angles = np.r_[2 * np.pi * x[:self.P], np.pi * x[self.P:]]
            return base.build_qaoa_circuit(self.edges, self.n, angles)
        if x.shape != (3,):
            raise ValueError('FPC has exactly 3 schedule coordinates at all depths')
        return base.build_auxiliary_fpc_circuit(
            self.edges, self.n, x, self.N, self.candidates[name], T=self.T)

    def compile_model(self, name):
        p = self.P
        nphi = 2 * p if name == 'QAOA_p2' else 3 * self.N
        phi = ParameterVector(f'phi_{name}', nphi)
        qc = QuantumCircuit(self.n)
        qc.h(range(self.n))
        if name == 'QAOA_p2':
            for j in range(p):
                for u, v in self.edges:
                    qc.rzz(-2 * np.pi * phi[j], u, v)
                for q in range(self.n):
                    qc.rx(2 * np.pi * phi[p+j], q)
        else:
            cand = self.candidates[name]
            for j in range(self.N):
                cost, aux, mixer = phi[3*j:3*j+3]
                for u, v in self.edges:
                    qc.rzz(cost, u, v)
                for q, weight in enumerate(cand['local_z']):
                    if abs(weight) > 1e-12:
                        qc.rz(float(weight) * aux, q)
                for u, v, weight in cand['pair_zz']:
                    if abs(weight) > 1e-12:
                        qc.rzz(float(weight) * aux, u, v)
                for q in range(self.n):
                    qc.rx(mixer, q)

        def binder(x, circuit):
            if name == 'QAOA_p2':
                mapping = {phi[i]: float(x[i]) for i in range(2*p)}
            else:
                f1, f2, f3 = base.build_fpc_schedules(x)
                mapping = {}
                for j in range(self.N):
                    t = (j + .5) / self.N
                    mapping[phi[3*j]] = self.T / self.N * float(f2(t))
                    mapping[phi[3*j+1]] = 2*self.T / self.N * float(f3(t))
                    mapping[phi[3*j+2]] = -2*self.T / self.N * float(f1(t))
            return {k: v for k, v in mapping.items() if k in circuit.parameters}

        test_x = (np.linspace(.2, .7, 2*p) if name == 'QAOA_p2'
                  else np.array([.7, .4, .5]))
        symbolic = Statevector.from_instruction(
            qc.assign_parameters(binder(test_x, qc))).probabilities()
        reference = Statevector.from_instruction(
            self.make_numeric(name, test_x)).probabilities()
        if not np.allclose(symbolic, reference, atol=1e-10):
            raise RuntimeError(f'Depth {self.N}, candidate {name}: numeric/template mismatch')
        qc.measure_all()
        compiled = transpile(qc, backend=self.backend,
                             optimization_level=self.config['simulation']['compiler_level'],
                             seed_transpiler=self.config['simulation']['compiler_seed'])
        return dict(compiled=compiled, bind=binder,
                    native_2q=sum(len(inst.qubits) == 2 for inst in compiled.data),
                    depth=int(compiled.depth()))


def run_probe():
    locked = c2.load_locked()  # Does not modify the C2 manifest or results.
    original_manifest = base.read_config()
    dev = {g['id']: g for g in original_manifest['development_graphs']}
    if 'n8_seed3' not in dev:
        raise RuntimeError('Expected frozen development graph n8_seed3')
    records = (dev['n8_seed3'], synthetic_n10())
    settings = dict(version=VERSION, c2_sha=checksum(locked), depths=list(DEPTHS),
                    graph_ids=[x['id'] for x in records], shots=SHOTS,
                    simulator='density_matrix', original_v1_selection_unchanged=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    metadata_path = ROOT / 'settings.json'
    if metadata_path.exists():
        if json.loads(metadata_path.read_text(encoding='utf-8')) != settings:
            raise RuntimeError('Depth probe settings changed; refusing to overwrite')
    else:
        metadata_path.write_text(json.dumps(settings, indent=2, sort_keys=True), encoding='utf-8')
    result_rows = []
    print('=== CSC689 CAMPAIGN 3 DEPTH FEASIBILITY: DEVELOPMENT ONLY ===', flush=True)
    for record in records:
        for depth in DEPTHS:
            checkpoint = ROOT / f"{record['id']}_depth{depth}.json"
            if checkpoint.exists():
                row = json.loads(checkpoint.read_text(encoding='utf-8'))
                if row.get('version') != VERSION or row.get('graph_id') != record['id'] or row.get('layer_count') != depth:
                    raise RuntimeError('Depth probe checkpoint identity mismatch')
                print(f"SKIPPED {record['id']} depth {depth}", flush=True)
            else:
                started = time.perf_counter()
                exp = DepthExperiment(record, original_manifest, depth)
                candidate_resources = {name: dict(compiled_depth=exp.models[name]['depth'],
                                      two_qubit_gates=exp.models[name]['native_2q'])
                                      for name in exp.models}
                sample_info = {}
                for name in ('QAOA_p2', 'original_uniform_z'):
                    x = (np.linspace(.2, .7, 2*depth) if name == 'QAOA_p2'
                         else np.array([.7, .4, .5]))
                    rng = np.random.default_rng(c2.seed_for('c3-depth-probe', record['id'], depth, name))
                    t0 = time.perf_counter()
                    counts = exp.sample(name, x, SHOTS, rng, noisy=True)
                    elapsed = time.perf_counter() - t0
                    if sum(counts.values()) != SHOTS:
                        raise RuntimeError('Bad shot count')
                    ideal_ratio, _ = exp.exact(name, x)
                    sample_info[name] = dict(seconds=elapsed,
                                             ideal_ratio=ideal_ratio,
                                             sampled_ratio=exp.sample_stats(counts)['ratio'])
                row = dict(version=VERSION, graph_id=record['id'], n=record['n'],
                           layer_count=depth, qaoa_parameters=2*depth,
                           fpc_schedule_parameters=3,
                           resources=candidate_resources, samples=sample_info,
                           total_seconds=time.perf_counter()-started)
                tmp = checkpoint.with_suffix('.tmp')
                tmp.write_text(json.dumps(row, indent=2, sort_keys=True), encoding='utf-8')
                tmp.replace(checkpoint)
                print(f"PASS {record['id']} N=p={depth}: 2q(Q/F)="
                      f"{candidate_resources['QAOA_p2']['two_qubit_gates']}/"
                      f"{candidate_resources['original_uniform_z']['two_qubit_gates']}; "
                      f"noisy sample sec(Q/F)="
                      f"{sample_info['QAOA_p2']['seconds']:.2f}/"
                      f"{sample_info['original_uniform_z']['seconds']:.2f}",flush=True)
            result_rows.append(row)
    columns = ['graph_id', 'n', 'layer_count', 'qaoa_parameters',
               'fpc_schedule_parameters', 'qaoa_compiled_depth',
               'fpc_compiled_depth', 'qaoa_native_2q', 'fpc_native_2q',
               'qaoa_noisy_sample_seconds', 'fpc_noisy_sample_seconds', 'total_seconds']
    with (ROOT / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in result_rows:
            qr, fr = row['resources']['QAOA_p2'], row['resources']['original_uniform_z']
            writer.writerow(dict(graph_id=row['graph_id'], n=row['n'],
                layer_count=row['layer_count'], qaoa_parameters=row['qaoa_parameters'],
                fpc_schedule_parameters=row['fpc_schedule_parameters'],
                qaoa_compiled_depth=qr['compiled_depth'], fpc_compiled_depth=fr['compiled_depth'],
                qaoa_native_2q=qr['two_qubit_gates'], fpc_native_2q=fr['two_qubit_gates'],
                qaoa_noisy_sample_seconds=row['samples']['QAOA_p2']['seconds'],
                fpc_noisy_sample_seconds=row['samples']['original_uniform_z']['seconds'],
                total_seconds=row['total_seconds']))
    print(f'COMPLETE: {len(result_rows)} development depth probes, no training/held-out evidence.', flush=True)
    print('Summary:', ROOT / 'summary.csv', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', action='store_true', required=True)
    args = parser.parse_args()
    run_probe()


if __name__ == '__main__':
    main()
