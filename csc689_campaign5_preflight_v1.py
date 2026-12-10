"""CSC689 Campaign 5 — NEW-graph and runtime preflight, NO outcome inspection.

This is PLANNING ONLY. Does not run optimizer, compute ratios, choose an
auxiliary on performance, or freeze C5. Does not modify previous campaigns.

Install alongside existing C1-C4 scripts in the CSC689 research project.

    python csc689_campaign5_preflight_v1.py --prepare-candidates
    python csc689_campaign5_preflight_v1.py --timing-quick
    python csc689_campaign5_preflight_v1.py --timing-all

The deterministic candidate selection uses the first eight 10-node, 5-regular
isomorphism classes not present in C1/C2/C3/C4 or earlier n10 diagnostic graph.
Classes are selected before timing or algorithm outcomes are considered.

C5 scientific design under consideration (NOT frozen by this script):
  V1 selection versus FORCED fixed original_uniform_z, no_auxiliary,
  centered_triangle_z. All four should perform the exact same three ideal
  candidate previews and three device-noisy screenings per candidate, then
  the same fixed continuation cap and matched paired seeds. Record actual
  calls/shots/runtime. Note that forced-arm preview/screening is deliberately
  expensive to isolate *selection*, not to claim efficient fixed baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path

import networkx as nx

import csc689_campaign4_preflight_v1 as c4pre

VERSION = 'CSC689_C5_GRAPH_PREFLIGHT_V1_20261117'
ROOT = Path('results/csc689_campaign5_planning')
CANDIDATES = ROOT / 'candidate_graphs.json'
FROZEN_C4 = Path('results/csc689_campaign4_v1/frozen_campaign4_protocol.json')
C4_CANDIDATES = Path('results/csc689_campaign4_planning/candidate_graphs.json')
COUNT = 8
SEED_BEGIN = 95000
N, DEGREE = 10, 5
CANDIDATE_NAMES = ('QAOA_p2', 'original_uniform_z', 'no_auxiliary', 'centered_triangle_z')


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_sources():
    # The original C4 preflight verifies linked C1/C2/C3 manifest hashes.
    old, checksums = c4pre.read_manifests()
    if not FROZEN_C4.is_file():
        raise FileNotFoundError(f'Missing prior frozen C4 protocol: {FROZEN_C4}')
    if not C4_CANDIDATES.is_file():
        raise FileNotFoundError(f'Missing C4 candidate file: {C4_CANDIDATES}')
    c4raw = FROZEN_C4.read_bytes()
    c4 = json.loads(c4raw)
    if c4.get('status') != 'frozen_before_campaign4_algorithm_performance':
        raise RuntimeError('Campaign 4 frozen protocol has unexpected status')
    if c4.get('prior_manifest_sha256') != checksums:
        raise RuntimeError('C4 frozen references to earlier campaigns no longer match')
    if c4.get('candidate_sha256') != sha(C4_CANDIDATES.read_bytes()):
        raise RuntimeError('C4 candidate manifest does not match frozen C4 protocol')
    if len(c4.get('graphs', [])) != 6 or len(c4.get('units', [])) != 52:
        raise RuntimeError('Unexpected C4 graph or study allocation')
    checksums = {**checksums, 'campaign4':sha(c4raw)}
    return old, c4, checksums


def exact_cut(edges):
    return max(sum(bits[u] != bits[v] for u, v in edges)
               for bits in itertools.product((0,1),repeat=N))


def generate_candidates(old, c4, checksums):
    known = c4pre.prior_graphs(old)
    for record in c4['graphs']:
        if int(record['n']) == N:
            known.append(c4pre.as_graph(record))
    fresh = []
    results = []
    for seed in range(SEED_BEGIN, SEED_BEGIN + 40000):
        graph = nx.random_regular_graph(DEGREE, N, seed=seed)
        if any(nx.is_isomorphic(graph, other) for other in known):
            continue
        if any(nx.is_isomorphic(graph, other) for other in fresh):
            continue
        edges = sorted((min(int(u),int(v)), max(int(u),int(v)))
                       for u,v in graph.edges())
        results.append({
            'id':f'c5_n10_seed{seed}', 'seed':seed, 'n':N, 'degree':DEGREE,
            'edges':[list(edge) for edge in edges],
            'maxcut_optimum':int(exact_cut(edges)),
            'new_isomorphism_class_relative_to_c1_c2_c3_c4':True,
        })
        fresh.append(graph)
        if len(results) == COUNT:
            break
    if len(results) != COUNT:
        raise RuntimeError(f'Insufficient unseen graph classes: found {len(results)}/{COUNT}')
    return {
        'version':VERSION,
        'status':'PLANNING_ONLY_NOT_FROZEN_AND_NO_ALGORITHM_OUTCOMES',
        'source_manifest_sha256':checksums,
        'selection_rule':'First 8 unseen n=10 5-regular isomorphism classes from seeds >=95000, prior C1-C4 & n10 diagnostic excluded; no timings or outcomes used for graph selection',
        'graphs':results,
        'research_question':'Does frozen V1 auxiliary-selection decision outperform each forced auxiliary when all candidate previews/screenings and final optimization caps are matched?',
        'proposed_arms':[
            'frozen_auxiliary_selection_FPC_V1',
            'forced_original_uniform_z',
            'forced_no_auxiliary',
            'forced_centered_triangle_z',
        ],
        'control_policy':'Every arm performs the SAME 3 ideal previews and SAME noisy screening for each of the three candidates; choice differs; same continuation cap and paired seeds, actual costs recorded. Must be implemented and frozen separately.',
        'warning':'Preflight only. No C5 optimization, validation, experimental allocation, or frozen C5 protocol yet.',
    }


def write_once(path, payload):
    # Existing C4 unique-temp, immutable compare-to-old implementation.
    return c4pre.atomic_write_once(path, payload)


def prepare():
    old,c4,checksums = load_sources()
    manifest = generate_candidates(old,c4,checksums)
    state = write_once(CANDIDATES, manifest)
    print(f'{state} C5 planning candidate manifest: {CANDIDATES}', flush=True)
    for rec in manifest['graphs']:
        print(f"  {rec['id']} | new nonisomorphic class | MaxCut optimum {rec['maxcut_optimum']}",flush=True)
    print('NO training or outcome analysis; Campaign 5 NOT frozen.',flush=True)
    return manifest


def timing(quick):
    import numpy as np
    import csc689_checkpointed_benchmark_v1 as base
    from csc689_campaign3_depth_probe_v1 import DepthExperiment

    manifest = prepare()
    planned = manifest['graphs'][:2] if quick else manifest['graphs']
    folder = ROOT/('timing_quick' if quick else 'timing_all')
    folder.mkdir(parents=True,exist_ok=True)
    print('TIMING ONLY: 1024 training shots, no optimization, no cut scores saved.',flush=True)
    for row in planned:
        for depth in (1,2):
            print(f"COMPILING {row['id']} depth={depth}",flush=True)
            t0 = time.perf_counter()
            experiment = DepthExperiment(row,base.read_config(),depth)
            compilation_seconds = time.perf_counter()-t0
            for j,name in enumerate(CANDIDATE_NAMES):
                tag = f"{row['id']}_depth{depth}_{name}_1024shots"
                target = folder / f'{tag}.json'
                if target.exists():
                    previous = json.loads(target.read_text(encoding='utf-8'))
                    if (previous.get('version')!=VERSION or previous.get('graph_id')!=row['id']
                        or previous.get('depth')!=depth or previous.get('candidate')!=name
                        or previous.get('sample_shots')!=1024):
                        raise RuntimeError(f'Invalid preexisting timing file: {target}')
                    print(f"REUSED {tag}: {previous['sample_seconds']:.2f}s",flush=True)
                    continue
                params = (np.linspace(.27,.63,2*depth) if name=='QAOA_p2'
                          else np.asarray([.25,.55,.75],dtype=float))
                rng = np.random.default_rng(290000 + row['seed']*13 + depth*7 + j)
                t1 = time.perf_counter()
                # Do not log, preserve, return, rank, or inspect counts.
                _ = experiment.sample(name,params,1024,rng,noisy=True)
                elapsed = time.perf_counter()-t1
                rec = {
                    'version':VERSION,'graph_id':row['id'],'depth':depth,
                    'candidate':name,'sample_shots':1024,'sample_seconds':elapsed,
                    'compile_all_candidates_seconds':compilation_seconds,
                    'native_two_qubit_gates':experiment.models[name]['native_2q'],
                    'purpose':'Preflight runtime ONLY; no performance outcome retained',
                }
                write_once(target,rec)
                print(f"PASS {tag}: {elapsed:.2f}s; 2q={rec['native_two_qubit_gates']}",flush=True)
    print(f'COMPLETE C5 cost-only preflight: {folder}',flush=True)
    print('Send timing output before choosing and freezing C5 replication allocation.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    cmd=parser.add_mutually_exclusive_group(required=True)
    cmd.add_argument('--prepare-candidates',action='store_true')
    cmd.add_argument('--timing-quick',action='store_true')
    cmd.add_argument('--timing-all',action='store_true')
    args=parser.parse_args()
    if args.prepare_candidates:
        prepare()
    else:
        timing(args.timing_quick)


if __name__=='__main__':
    main()
