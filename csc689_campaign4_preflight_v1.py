"""CSC689 Campaign 4: graph-independence and runtime PREFLIGHT (no held-out outcomes).

This script DOES NOT run Campaign 4's optimizer or freeze its scientific protocol.
It creates a deterministic candidate set of six unseen non-isomorphic ten-qubit
5-regular graph classes, comparing against C1/C2/C3 archived graphs.
Its optional timing probe performs single 256-shot simulations at FIXED parameters
without inspecting or saving cut ratios / performance; no optimizer is involved.

From the CSC689 project directory (with .venv activated):
    python csc689_campaign4_preflight_v1.py --prepare-candidates
    python csc689_campaign4_preflight_v1.py --timing-quick

Later, if the first probes are affordable:
    python csc689_campaign4_preflight_v1.py --timing-all

All outputs are separate under results/csc689_campaign4_planning/. C1/C2/C3
checkpoints, source files, frozen manifests and V1's selection policy are NEVER
modified. Do not interpret these timing probes as research results.
"""

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import networkx as nx

VERSION = 'CSC689_C4_GRAPH_PREFLIGHT_20261115_V1'
ROOT = Path('results/csc689_campaign4_planning')
CANDIDATES = ROOT / 'candidate_graphs.json'
MANIFESTS = {
    'campaign1': Path('results/csc689_benchmark_manifest_v1.json'),
    'campaign2': Path('results/csc689_campaign2_v1/frozen_protocol_and_graphs.json'),
    'campaign3': Path('results/csc689_campaign3_v1/frozen_depth_protocol.json'),
}
COUNT = 6
N = 10
DEGREE = 5
SEED_START = 92000


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read_manifests():
    data = {}
    digests = {}
    for name, path in MANIFESTS.items():
        if not path.is_file():
            raise FileNotFoundError(f'Missing prior frozen research manifest: {path}')
        raw = path.read_bytes()
        data[name] = json.loads(raw)
        digests[name] = sha(raw)
    c1, c2, c3 = data['campaign1'], data['campaign2'], data['campaign3']
    if c2.get('original_manifest_sha256') != digests['campaign1']:
        raise RuntimeError('C1 manifest does not match the frozen Campaign 2 reference')
    if c3.get('original_manifest_sha256') != digests['campaign1']:
        raise RuntimeError('C1 manifest does not match the frozen Campaign 3 reference')
    if c3.get('c2_protocol_sha256') != digests['campaign2']:
        raise RuntimeError('C2 protocol does not match the frozen Campaign 3 reference')
    if c3.get('status') != 'frozen_before_campaign3_evaluation':
        raise RuntimeError('Unexpected Campaign 3 frozen protocol status')
    return data, digests


def as_graph(record):
    n = int(record['n'])
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(tuple(map(int, edge)) for edge in record['edges'])
    if g.number_of_nodes() != n:
        raise RuntimeError('Invalid graph node labels')
    return g


def prior_graphs(data):
    c1, c2, c3 = data['campaign1'], data['campaign2'], data['campaign3']
    records = (list(c1['development_graphs']) + list(c1['held_out_graphs'])
               + list(c2['new_test_graphs']) + list(c3['graphs']))
    relevant = [as_graph(r) for r in records if int(r['n']) == N]
    # The depth-timing diagnostic's development instance was also inspected.
    relevant.append(nx.random_regular_graph(DEGREE, N, seed=910031))
    return relevant


def maxcut_optimum(edges):
    # Small N=10: exhaustive reference value is inexpensive and deterministic.
    return max(sum(bits[u] != bits[v] for u, v in edges)
               for bits in itertools.product((0, 1), repeat=N))


def build_candidates(data, digests):
    old = prior_graphs(data)
    fresh_graphs = []
    out = []
    for seed in range(SEED_START, SEED_START + 15000):
        graph = nx.random_regular_graph(DEGREE, N, seed=seed)
        if any(nx.is_isomorphic(graph, prior) for prior in old):
            continue
        if any(nx.is_isomorphic(graph, prior) for prior in fresh_graphs):
            continue
        edges = sorted(tuple(sorted((int(u), int(v)))) for u, v in graph.edges())
        out.append({
            'id': f'c4_n10_seed{seed}', 'n': N, 'degree': DEGREE, 'seed': seed,
            'edges': [list(edge) for edge in edges],
            'maxcut_optimum': int(maxcut_optimum(edges)),
            'new_isomorphism_class_relative_to_c1_c2_c3': True,
            'selector_candidate_count_not_screened': True,
        })
        fresh_graphs.append(graph)
        if len(out) == COUNT:
            break
    if len(out) != COUNT:
        raise RuntimeError(f'Found only {len(out)} eligible graph classes')
    return {
        'version': VERSION,
        'status': 'PREFLIGHT_CANDIDATES_NOT_CAMPAIGN4_FROZEN_PROTOCOL',
        'prior_protocol_sha256': digests,
        'graph_selection': 'first six new nonisomorphic 10-vertex 5-regular graphs in seed order; no performance or runtime filtering',
        'graphs': out,
        'proposed_primary_design': {
            'graph_classes': 6, 'depths': [1, 2],
            'optimizers': ['COBYLA', 'SPSA'],
            'environments': ['device_noisy'], 'restarts': 3, 'arms': 4,
            'algorithm_runs': 288, 'four_arm_units': 72,
            'primary_contrast': 'V1 minus hybrid FPC, paired within graph/depth/optimizer/restart',
        },
        'notice': 'Do NOT analyze performance on candidate graphs until the complete protocol is frozen.',
    }


def atomic_write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old != content:
            raise RuntimeError(f'Previously saved candidate set differs; refusing overwrite: {path}')
        return 'REUSED'
    # Unique temp file avoids a shared .tmp filename across applications.
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as f:
            json.dump(content, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        if path.exists():
            raise RuntimeError('Another process created the candidate manifest')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return 'SAVED'


def prepare():
    data, digests = read_manifests()
    manifest = build_candidates(data, digests)
    status = atomic_write_once(CANDIDATES, manifest)
    print(f'{status} C4 preliminary candidate set: {CANDIDATES}', flush=True)
    for row in manifest['graphs']:
        print(f"  {row['id']} | degree=5 | optimal MaxCut={row['maxcut_optimum']} | class new=True", flush=True)
    print('6 new graph classes; proposed 72 four-arm units = 288 algorithm runs.', flush=True)
    print('THIS IS NOT A FROZEN CAMPAIGN 4 EXPERIMENTAL PROTOCOL.', flush=True)
    print('Next: python csc689_campaign4_preflight_v1.py --timing-quick', flush=True)
    return manifest


def timing(quick):
    import numpy as np
    import csc689_checkpointed_benchmark_v1 as base
    from csc689_campaign3_depth_probe_v1 import DepthExperiment

    manifest = prepare()
    rows = manifest['graphs'][:2] if quick else manifest['graphs']
    folder = ROOT / ('timing_quick' if quick else 'timing_all')
    folder.mkdir(parents=True, exist_ok=True)
    print('PREFLIGHT timing only: NO ratios, outcomes, optimization or algorithm ranking.', flush=True)
    for rec in rows:
        for depth in (1, 2):
            print(f"COMPILING {rec['id']} depth={depth}", flush=True)
            start = time.perf_counter()
            exp = DepthExperiment(rec, base.read_config(), depth)
            compile_seconds = time.perf_counter() - start
            for arm_name in ('QAOA_p2', 'original_uniform_z'):
                # Arbitrary fixed, a priori parameters. No performance interpretation.
                x = (np.linspace(.27, .63, 2*depth) if arm_name == 'QAOA_p2'
                     else np.asarray([.25, .55, .75]))
                tag = f"{rec['id']}_depth{depth}_{arm_name}"
                path = folder / f'{tag}.json'
                if path.exists():
                    row = json.loads(path.read_text(encoding='utf-8'))
                    if row.get('version') != VERSION or row.get('graph_id') != rec['id'] or row.get('depth') != depth:
                        raise RuntimeError(f'Timing checkpoint identity mismatch: {path}')
                    print(f"REUSED {tag}: {row['sample_seconds']:.1f}s", flush=True)
                    continue
                rng = np.random.default_rng(910000 + int(rec['seed'])*3 + depth*100 + (arm_name == 'original_uniform_z'))
                t0 = time.perf_counter()
                # IMPORTANT: Do not collect, inspect or save any performance data.
                _unused_counts = exp.sample(arm_name, x, 256, rng, noisy=True)
                sample_seconds = time.perf_counter() - t0
                info = {
                    'version': VERSION, 'graph_id': rec['id'], 'depth': depth,
                    'candidate': arm_name, 'sample_shots': 256,
                    'sample_seconds': sample_seconds,
                    'compile_all_candidates_seconds': compile_seconds,
                    'compiled_two_qubit_gates': exp.models[arm_name]['native_2q'],
                    'purpose': 'NON-OUTCOME timing only; NO algorithm performance inspected',
                }
                atomic_write_once(path, info)
                print(f'PASS {tag}: 256-shot noisy sample {sample_seconds:.1f}s, 2q={info["compiled_two_qubit_gates"]}', flush=True)
    print(f'DONE: planning-only timing in {folder}', flush=True)
    print('Send the terminal output for final Campaign 4 runtime budgeting.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument('--prepare-candidates', action='store_true')
    m.add_argument('--timing-quick', action='store_true')
    m.add_argument('--timing-all', action='store_true')
    args = p.parse_args()
    if args.prepare_candidates:
        prepare()
    else:
        timing(quick=args.timing_quick)


if __name__ == '__main__':
    main()
