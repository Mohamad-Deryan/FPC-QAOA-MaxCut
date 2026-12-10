"""CSC689 development-only FPC-QAOA vs QAOA correctness/reproduction check.

This is NOT a Campaign 1 re-run and not a faithful reproduction of the paper's
10,000-shot experiment. It uses noiseless exact statevectors and the project's
frozen CVaR alpha (default 0.95). It only reads *development* graphs from the
frozen manifest, and never reads/changes held-out checkpoints or policy settings.

Run first:
    python csc689_fpc_reproduction_check.py --quick

Then, if the quick run is satisfactory:
    python csc689_fpc_reproduction_check.py --graphs n6_seed0 n8_seed3 \
        --depths 2 3 5 --starts 3 --max-evals 180

Output: results/csc689_ideal_reproduction_dev_v1/*.json and summary.csv
"""

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector

from cvar_objective import cvar_cut_from_counts
from fpc_qaoa import build_fpc_qaoa_circuit, exact_fpc_expected_cut
from fpc_schedules import build_fpc_schedules
from maxcut_classical import brute_force_maxcut, cut_value
from qaoa_core import build_qaoa_circuit, exact_expected_cut

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'results' / 'csc689_benchmark_manifest_v1.json'
OUT = ROOT / 'results' / 'csc689_ideal_reproduction_dev_v1'
FIELDS = [
    'graph_id', 'n', 'edges', 'optimum', 'depth', 'restart', 'algorithm',
    'parameter_count', 'max_evals', 'nfev', 'optimizer_success',
    'alpha', 'best_cvar', 'expected_cut', 'approx_ratio', 'paper_R',
    'circuit_depth', 'rzz_count', 'rx_count', 'rz_count',
    'wall_seconds', 'initial_params', 'optimized_params', 'manifest_sha256',
]


def deterministic_rng(*parts):
    stamp = 'CSC689_ideal_reproduction_dev_v1|' + '|'.join(map(str, parts))
    seed = int.from_bytes(hashlib.sha256(stamp.encode('utf8')).digest()[:8], 'big')
    return np.random.default_rng(seed)


def read_manifest():
    if not MANIFEST.is_file():
        raise FileNotFoundError(f'Missing frozen manifest: {MANIFEST}')
    raw = MANIFEST.read_bytes()
    cfg = json.loads(raw)
    if cfg.get('protocol_id') != 'CSC689_AUX_FPC_V1' or cfg.get('status') != 'frozen_for_evaluation':
        raise RuntimeError('Unexpected benchmark manifest; do not proceed')
    return cfg, hashlib.sha256(raw).hexdigest()


def scores_for_graph(edges, n):
    scores = np.zeros(2**n, dtype=np.float64)
    for integer in range(2**n):
        # Qiskit statevector index i encodes qubit 0 as the LSB.
        bits = format(integer, f'0{n}b')[::-1]
        scores[integer] = cut_value(edges, bits)
    return scores


def circuit_for(algorithm, edges, n, depth, x):
    if algorithm == 'QAOA':
        # Compare same digitized depth: p=depth -> 2*depth parameters.
        gammas = 2 * np.pi * x[:depth]
        betas = np.pi * x[depth:]
        return build_qaoa_circuit(edges, n, np.r_[gammas, betas])
    if algorithm == 'FPC':
        # One parameter per F1, F2, F3; T=4, epsilon=1.
        return build_fpc_qaoa_circuit(edges, n, x, N=depth, T=4.0, epsilon=1.0)
    raise ValueError(algorithm)


def ideal_metrics(algorithm, edges, n, depth, x, scores, alpha):
    state = Statevector.from_instruction(circuit_for(algorithm, edges, n, depth, x))
    p = np.asarray(state.probabilities(), dtype=np.float64)
    if not np.isclose(p.sum(), 1.0, atol=1e-10):
        raise AssertionError('Statevector probabilities do not sum to one')
    expected_cut = float(p @ scores)
    # Weights are exact probabilities, not measurements.
    probs_by_qiskit_bitstring = {format(i, f'0{n}b'): float(pi)
                                 for i, pi in enumerate(p) if pi > 0}
    cvar = float(cvar_cut_from_counts(probs_by_qiskit_bitstring, edges, alpha=alpha))
    return expected_cut, cvar


def preflight(cfg):
    # Reproduce the known 4-vertex calculation from qaoa_core.py.
    test_edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    observed = exact_expected_cut(test_edges, 4, [np.pi/4, np.pi/8])
    assert np.isclose(observed, 3.0, atol=1e-9), ('QAOA four-vertex check', observed)
    f1, f2, f3 = build_fpc_schedules([0.7, 0.4, 0.5])
    assert np.allclose([f1(0), f1(1), f2(0), f2(1), f3(0), f3(1)],
                       [1, 0, 0, 1, 0, 0], atol=1e-12)
    for record in cfg['development_graphs']:
        n = int(record['n'])
        edges = [tuple(map(int, edge)) for edge in record['edges']]
        scores = scores_for_graph(edges, n)
        assert int(scores.max()) == record['maxcut_optimum']
    # Test independent expectation implementations on one nontrivial circuit.
    record = cfg['development_graphs'][0]
    n, edges = int(record['n']), [tuple(e) for e in record['edges']]
    scores = scores_for_graph(edges, n)
    xq = np.array([0.21, 0.67, 0.31, 0.59])
    q_expected = ideal_metrics('QAOA', edges, n, 2, xq, scores, .95)[0]
    q_reference = exact_expected_cut(edges, n, np.r_[2*np.pi*xq[:2], np.pi*xq[2:]])
    assert np.isclose(q_expected, q_reference, atol=1e-9)
    xf = np.array([.7, .4, .5])
    f_expected = ideal_metrics('FPC', edges, n, 2, xf, scores, .95)[0]
    f_reference = exact_fpc_expected_cut(edges, n, xf, N=2, T=4.0)
    assert np.isclose(f_expected, f_reference, atol=1e-9)
    print('PRECHECK PASSED: schedules, QAOA example, MaxCut optima, exact expectations', flush=True)


def run_one(record, depth, restart, algorithm, budget, alpha, digest):
    graph_id = str(record['id'])
    n = int(record['n'])
    edges = [tuple(map(int, e)) for e in record['edges']]
    optimum = int(record['maxcut_optimum'])
    scores = scores_for_graph(edges, n)
    dimensions = 3 if algorithm == 'FPC' else 2 * depth
    rng = deterministic_rng(graph_id, restart, algorithm)
    initial = rng.uniform(.1, .9, size=dimensions)
    evals = 0
    best = {'score': -np.inf, 'params': initial.copy()}

    def objective(x):
        nonlocal evals
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        mean, cv = ideal_metrics(algorithm, edges, n, depth, x, scores, alpha)
        evals += 1
        if cv > best['score']:
            best.update(score=cv, params=x.copy())
        return -cv

    started = time.perf_counter()
    result = minimize(objective, initial, method='COBYLA',
                      bounds=[(0., 1.)] * dimensions,
                      options={'maxiter': budget, 'rhobeg': .2, 'tol': 1e-5})
    elapsed = time.perf_counter() - started
    if not (1 <= evals <= budget):
        raise AssertionError(f'Expected <= {budget} objective evaluations, found {evals}')
    params = best['params']
    mean, cvar = ideal_metrics(algorithm, edges, n, depth, params, scores, alpha)
    circuit = circuit_for(algorithm, edges, n, depth, params)
    if not 0 <= mean <= optimum + 1e-8:
        raise AssertionError('Invalid expected MaxCut score')
    # The paper's Eq. 12: normalized energy reduction relative to |+>^n,
    # for unweighted MaxCut with initial expected cut |E|/2.
    random_mean = len(edges) / 2
    denominator = optimum - random_mean
    paper_R = (mean - random_mean) / denominator if denominator > 0 else float('nan')
    counts = circuit.count_ops()
    return {
        'graph_id': graph_id, 'n': n, 'edges': len(edges), 'optimum': optimum,
        'depth': depth, 'restart': restart, 'algorithm': algorithm,
        'parameter_count': dimensions, 'max_evals': budget, 'nfev': evals,
        'optimizer_success': bool(result.success), 'alpha': alpha,
        'best_cvar': round(cvar, 12), 'expected_cut': round(mean, 12),
        'approx_ratio': round(mean / optimum, 12), 'paper_R': round(paper_R, 12),
        'circuit_depth': int(circuit.depth()),
        'rzz_count': counts.get('rzz', 0), 'rx_count': counts.get('rx', 0),
        'rz_count': counts.get('rz', 0), 'wall_seconds': round(elapsed, 4),
        'initial_params': initial.tolist(), 'optimized_params': params.tolist(),
        'manifest_sha256': digest,
    }


def case_path(graph_id, depth, restart, algorithm, budget, alpha):
    alpha_tag = str(alpha).replace('.', 'p')
    return OUT / f'{graph_id}_N{depth}_r{restart}_{algorithm}_e{budget}_a{alpha_tag}.json'


def save_json(path, row):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(row, f, indent=2)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--quick', action='store_true', help='One small development graph, N=3, 1 restart, 60 calls/arm')
    parser.add_argument('--graphs', nargs='+', default=['n6_seed0', 'n8_seed3'])
    parser.add_argument('--depths', type=int, nargs='+', default=[3, 5])
    parser.add_argument('--starts', type=int, default=2)
    parser.add_argument('--max-evals', type=int, default=150)
    parser.add_argument('--alpha', type=float, default=.95)
    args = parser.parse_args()
    if args.quick:
        args.graphs, args.depths, args.starts, args.max_evals = ['n6_seed0'], [3], 1, 60
    if not args.starts >= 1 or not args.max_evals >= 10 or not 0 < args.alpha <= 1:
        parser.error('starts >= 1, max-evals >= 10, and 0 < alpha <= 1 required')
    if any(d < 1 for d in args.depths):
        parser.error('depths must be positive')
    cfg, digest = read_manifest()
    development = {r['id']: r for r in cfg['development_graphs']}
    for graph_id in args.graphs:
        if graph_id not in development:
            parser.error(f'{graph_id} is NOT a development graph; held-out data forbidden')
    print('CSC689 ORIGINAL FPC vs QAOA: development-only IDEAL baseline reproduction')
    print('No device noise; exact statevectors; equal objective evaluation caps; objective=CVaR')
    print(f'Graphs={args.graphs}; depths={args.depths}; starts={args.starts}; max_evals={args.max_evals}; alpha={args.alpha}')
    print('This does not modify Campaign 1 or the frozen selection policy.')
    preflight(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for graph_id in args.graphs:
        for depth in args.depths:
            for restart in range(args.starts):
                for algorithm in ['QAOA', 'FPC']:
                    path = case_path(graph_id, depth, restart, algorithm, args.max_evals, args.alpha)
                    if path.exists():
                        with path.open(encoding='utf8') as f:
                            row = json.load(f)
                        if row['manifest_sha256'] != digest:
                            raise ValueError(f'Existing result has mismatching manifest: {path}')
                        print(f'SKIPPED saved {graph_id} N={depth} r={restart} {algorithm}', flush=True)
                    else:
                        print(f'RUNNING {graph_id} N={depth} r={restart} {algorithm}...', flush=True)
                        row = run_one(development[graph_id], depth, restart, algorithm,
                                      args.max_evals, args.alpha, digest)
                        save_json(path, row)
                    rows.append(row)
                    print(f'  approx={row["approx_ratio"]:.6f} paper_R={row["paper_R"]:+.6f} '
                          f'evals={row["nfev"]} vars={row["parameter_count"]} '
                          f'time={row["wall_seconds"]:.1f}s', flush=True)
    dest = OUT / 'summary.csv'
    with dest.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print('\nPAIRED COMPARISONS (ideal, development-only)', flush=True)
    for graph_id in args.graphs:
        for depth in args.depths:
            matched = [r for r in rows if r['graph_id'] == graph_id and r['depth'] == depth]
            q = [r['paper_R'] for r in matched if r['algorithm'] == 'QAOA']
            f = [r['paper_R'] for r in matched if r['algorithm'] == 'FPC']
            print(f'  {graph_id} N={depth}: mean paper_R QAOA={np.mean(q):+.5f} '
                  f'FPC={np.mean(f):+.5f} diff(FPC-QAOA)={np.mean(f)-np.mean(q):+.5f}', flush=True)
    print(f'\nCOMPLETE: {len(rows)} algorithm cases. Saved to {dest}', flush=True)
    print('Interpretation: small ideal sanity test, NOT a reproduction of published 10k-shot figures.')


if __name__ == '__main__':
    main()
