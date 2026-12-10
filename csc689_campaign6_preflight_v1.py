"""CSC689 Campaign 6 — NEW independent-graph, COST-ONLY preflight.

FINAL confirmation study: frozen V1 vs matched screened No Auxiliary vs practical
unscreened No Auxiliary (same 72-call continuation or 81-call reinvestment).

DO NOT select graphs by performance, tune V1, or inspect cut scores here.
Graph selection: first 16 unseen non-isomorphic n=10, 5-regular graphs from
seeds >=97000, excluding every C1-C5 studied/development graph.

Commands (from the existing CSC689 research folder):
  python csc689_campaign6_preflight_v1.py --self-test
  python csc689_campaign6_preflight_v1.py --prepare-candidates
  python csc689_campaign6_preflight_v1.py --timing-all

Preflight NEVER optimizes, records cut scores, or freezes Campaign 6.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
import networkx as nx

import csc689_campaign5_preflight_v1 as c5pre

VERSION = 'CSC689_C6_COST_PREFLIGHT_V1_20261118'
ROOT = Path('results/csc689_campaign6_planning')
CANDIDATES = ROOT / 'candidate_graphs.json'
C5_FROZEN = Path('results/csc689_campaign5_v1/frozen_campaign5_protocol.json')
C5_CANDIDATES = Path('results/csc689_campaign5_planning/candidate_graphs.json')
C6_COUNT, N, DEGREE, SEED_START = 16, 10, 5, 97000
NAMES = ('original_uniform_z','no_auxiliary','centered_triangle_z')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_previous():
    old, c4, references = c5pre.load_sources()  # C1-C4 cross-references checked.
    if not C5_FROZEN.exists() or not C5_CANDIDATES.exists():
        raise FileNotFoundError('Campaign 5 frozen protocol / candidates missing; preserve originals')
    c5raw = C5_FROZEN.read_bytes()
    c5 = json.loads(c5raw)
    c5candraw = C5_CANDIDATES.read_bytes()
    if c5.get('status') != 'frozen_before_any_campaign5_algorithm_outcomes':
        raise RuntimeError('Unexpected frozen C5 status')
    if c5.get('candidate_sha256') != sha(c5candraw):
        raise RuntimeError('C5 candidate hash mismatch')
    if c5.get('prior_manifest_sha256') != references:
        raise RuntimeError('C5 prior manifest linkage does not match C1-C4')
    if len(c5.get('graphs', [])) != 8 or len(c5.get('units', [])) != 80:
        raise RuntimeError('Unexpected C5 graph allocation')
    previous_graphs = c5pre.c4pre.prior_graphs(old)
    previous_graphs.extend(c5pre.c4pre.as_graph(rec) for rec in c4['graphs'])
    previous_graphs.extend(c5pre.c4pre.as_graph(rec) for rec in c5['graphs'])
    # Also exclude the complete development graph inventory (already handled
    # for C1-C3 by prior_graphs and synthetic n10 feasibility instance).
    refs = {**references, 'campaign5':sha(c5raw)}
    return old, c4, c5, previous_graphs, refs


def cut_optimum(edges):
    return max(sum(bits[u] != bits[v] for u, v in edges)
               for bits in itertools.product((0,1),repeat=N))


def build_candidates(previous, refs):
    unique = []
    out = []
    for seed in range(SEED_START, SEED_START+50000):
        graph = nx.random_regular_graph(DEGREE, N, seed=seed)
        if any(nx.is_isomorphic(graph, g) for g in previous):
            continue
        if any(nx.is_isomorphic(graph, g) for g in unique):
            continue
        edges = sorted((min(int(u),int(v)),max(int(u),int(v))) for u,v in graph.edges())
        out.append({
            'id':f'c6_n10_seed{seed}', 'n':N, 'degree':DEGREE, 'seed':seed,
            'edges':[list(e) for e in edges], 'maxcut_optimum':int(cut_optimum(edges)),
            'unseen_isomorphism_class_relative_to_C1_C5':True,
        })
        unique.append(graph)
        if len(out) == C6_COUNT:
            break
    if len(out)!=C6_COUNT:
        raise RuntimeError(f'Only {len(out)} unseen graph classes, expected {C6_COUNT}')
    return {
        'version':VERSION,
        'status':'COST_ONLY_PLANNING_NO_OPTIMIZATION_NOT_FROZEN',
        'previous_frozen_manifest_sha256':refs,
        'graph_selection_rule':'First 16 unseen n10 degree5 graph classes with integer seeds >= 97000; exclude all C1-C5 and n10 development instances; no performance-based selection',
        'graphs':out,
        'anticipated_depth':1,
        'planned_comparisons':['frozen_v1','screened_fixed_noaux','unscreened_noaux_72','unscreened_noaux_81'],
        'warning':'This is a candidate/timing manifest only. Final size/allocation must be frozen before outcomes.',
    }


def prepare():
    _,_,_,prev,refs = load_previous()
    m = build_candidates(prev,refs)
    state = c5pre.c4pre.atomic_write_once(CANDIDATES,m)
    print(f'{state} C6 NEW-CLASS candidate manifest: {CANDIDATES}',flush=True)
    for r in m['graphs']:
        print(f"  {r['id']} | new class | optimum={r['maxcut_optimum']}",flush=True)
    print('NO training, no ratio inspection; Campaign 6 NOT FROZEN.',flush=True)
    return m


def timing(quick):
    import numpy as np
    import csc689_checkpointed_benchmark_v1 as base
    from csc689_campaign3_depth_probe_v1 import DepthExperiment
    m=prepare()
    selection=m['graphs'][:4] if quick else m['graphs']
    folder=ROOT / ('timing_quick' if quick else 'timing_all')
    folder.mkdir(parents=True,exist_ok=True)
    print(f'TIMING ONLY: {len(selection)} graphs, depth=1, 1024 shots/call; NO optimization or scores saved.',flush=True)
    for row in selection:
        t0=time.perf_counter()
        exp=DepthExperiment(row,base.read_config(),1)
        compilation=time.perf_counter()-t0
        for j,name in enumerate(NAMES):
            tag=f"{row['id']}_depth1_{name}_1024shots"
            path=folder/f'{tag}.json'
            if path.exists():
                prior=json.loads(path.read_text(encoding='utf-8'))
                if any([prior.get('version')!=VERSION,
                        prior.get('graph_id')!=row['id'],
                        prior.get('candidate')!=name,
                        prior.get('training_shots')!=1024,
                        prior.get('depth')!=1]):
                    raise RuntimeError(f'Unexpected timing record: {path}')
                print(f"REUSED {tag}: {prior['sample_seconds']:.2f}s",flush=True)
                continue
            rng=np.random.default_rng(620000 + int(row['seed'])*13+j)
            x=np.array([.25,.55,.75],dtype=float)
            t1=time.perf_counter()
            _ = exp.sample(name,x,1024,rng,noisy=True)
            runtime=time.perf_counter()-t1
            record={
                'version':VERSION,'graph_id':row['id'],'seed':int(row['seed']),
                'depth':1,'candidate':name,'training_shots':1024,
                'sample_seconds':runtime,'compile_all_candidates_seconds':compilation,
                'native_two_qubit_gates':exp.models[name]['native_2q'],
                'purpose':'COST-ONLY; sampled counts discarded; no MaxCut score or ranking',
            }
            c5pre.c4pre.atomic_write_once(path,record)
            print(f"PASS {tag}: {runtime:.2f}s; 2q={record['native_two_qubit_gates']}",flush=True)
    print('C6 preflight done:',folder,flush=True)


def self_test():
    assert C6_COUNT==16 and (N,DEGREE)==(10,5)
    assert len(NAMES)==3 and len(set(NAMES))==3
    a=nx.random_regular_graph(5,10,seed=97000)
    assert a.number_of_edges()==25 and all(d==5 for _,d in a.degree())
    assert len({tuple(sorted(e)) for e in a.edges()})==25
    print('PASS: C6 graph regularity, fixed unseen-class selection rule, fixed three-circuit timing scope.')
    print('NO quantum calls, outcomes, or C6 files created by self-test.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','prepare-candidates','timing-quick','timing-all'):
        g.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    if a.self_test: self_test()
    elif a.prepare_candidates: prepare()
    else: timing(a.timing_quick)

if __name__=='__main__':
    main()
