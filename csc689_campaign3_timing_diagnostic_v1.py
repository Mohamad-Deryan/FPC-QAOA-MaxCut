"""CSC689 Campaign 3: isolated, read-only 10-qubit simulator timing diagnostic.

Runs only DEVELOPMENT graph c3_dev_n10_seed910031. Does not train,
change source modules, overwrite probes, or use held-out graphs.

Commands:
    python csc689_campaign3_timing_diagnostic_v1.py --quick
    python csc689_campaign3_timing_diagnostic_v1.py --depth7

Quick: re-measure QAOA 10-qubit depth 2 once, depth 10 twice, and FPC
10-qubit depth 10 once. Capture reported Aer method, device and timings.
Deep (optional): compare QAOA depth 7 once, if necessary after quick.
"""
import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from csc689_campaign3_depth_probe_v1 import DepthExperiment, synthetic_n10
import csc689_checkpointed_benchmark_v1 as base
import csc689_campaign2_runner_v1 as c2

VERSION = 'CSC689_C3_TIMING_DIAGNOSTIC_V1'
ROOT = Path('results/csc689_campaign3_timing_diagnostic_v1')
SHOTS = 256


def atomic_json(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(item, sort_keys=True, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def run_once(exp, depth, name, rep):
    stem = f'c3_dev_n10_seed910031_depth{depth}_{name}_rep{rep}'
    path = ROOT / (stem + '.json')
    if path.exists():
        row = json.loads(path.read_text(encoding='utf-8'))
        if (row.get('version'), row.get('depth'), row.get('name'), row.get('rep'), row.get('shots')) != (VERSION, depth, name, rep, SHOTS):
            raise RuntimeError('Checkpoint identity mismatch: ' + str(path))
        print('SKIPPED', stem, f"{row['wall_seconds']:.2f}s", flush=True)
        return row
    if name == 'QAOA_p2':
        x = np.linspace(.2, .7, 2*depth)
    elif name == 'original_uniform_z':
        x = np.array([.7, .4, .5])
    else:
        raise ValueError(name)
    model = exp.models[name]
    qc = model['compiled'].assign_parameters(model['bind'](x, model['compiled']))
    if qc.parameters:
        raise RuntimeError('Unbound parameters remain in circuit')
    op_counts = {k:int(v) for k,v in qc.count_ops().items()}
    seed = 42_000 + depth * 10 + rep + (0 if name == 'QAOA_p2' else 1000)
    t0 = time.perf_counter()
    result = exp.noisy_sim.run(qc, shots=SHOTS, seed_simulator=seed).result()
    elapsed = time.perf_counter()-t0
    if not result.success:
        raise RuntimeError('Aer simulation failed: '+str(result.status))
    counts = result.get_counts()
    if sum(counts.values()) != SHOTS:
        raise RuntimeError('Shot-count mismatch')
    metadata = dict(result.results[0].metadata)
    sim_meta = {key:metadata.get(key) for key in (
        'method', 'device', 'num_qubits', 'parallel_state_update', 'parallel_shots',
        'measure_sampling', 'fusion', 'noise', 'runtime_parameter_bind',
        'time_taken', 'batched_shots_optimization', 'shot_branching_enabled',
        'shot_branching_sampling_enabled'
    ) if key in metadata}
    row = dict(version=VERSION, depth=depth, name=name, rep=rep, shots=SHOTS,
               seed=seed, wall_seconds=elapsed, result_time_taken=result.time_taken,
               simulator_metadata=sim_meta, gate_counts=op_counts,
               compiled_depth=int(qc.depth()), native_2q=model['native_2q'],
               sampled_ratio=exp.sample_stats(counts)['ratio'],
               source='frozen compiled circuits; development graph only',
               graph_id='c3_dev_n10_seed910031')
    atomic_json(path, row)
    print('PASS', stem, f'{elapsed:.2f}s', 'Aer method='+str(sim_meta.get('method')),
          'device='+str(sim_meta.get('device')), '2q='+str(row['native_2q']), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--quick',action='store_true')
    group.add_argument('--depth7',action='store_true')
    args = parser.parse_args()
    c2.load_locked()  # enforce frozen original fingerprint
    manifest = base.read_config()
    record = synthetic_n10()
    plan = ([(2,'QAOA_p2',1), (10,'QAOA_p2',1),
             (10,'QAOA_p2',2), (10,'original_uniform_z',1)]
            if args.quick else [(7,'QAOA_p2',1)])
    print('CSC689 C3 timing diagnostic: DEVELOPMENT ONLY, no training, no held-out changes.',flush=True)
    cache = {}
    rows = []
    for depth,name,rep in plan:
        if depth not in cache:
            cache[depth] = DepthExperiment(record,manifest,depth)
        rows.append(run_once(cache[depth],depth,name,rep))
    out = ROOT / ('quick_summary.json' if args.quick else 'depth7_summary.json')
    atomic_json(out, {'version':VERSION, 'cases':rows})
    print('COMPLETE. Results saved:',out,flush=True)
    print('Send each PASS timing and Aer method/device plus the summary if needed.',flush=True)


if __name__ == '__main__':
    main()
