"""CSC689 Campaign 4 full-shot COST-ONLY timing probe (NOT an experimental campaign).

Uses the same circuits, FakeGuadalupeV2 density-matrix simulator and compiler as
Campaign 3 / the Campaign 4 preliminary preflight, but measures the actual
Campaign 3 training and validation shot counts (1,024 and 10,000).

No optimization, MaxCut score, ratio, policy decision, or scientific outcome is
computed, inspected, printed, or saved. This is strictly computer-time planning.
The six graph classes were chosen before this probe using their seed order,
independently of performance. This script MUST NOT change the candidate set.

Commands (from the CSC689 project root, with the virtual environment active):
    python csc689_campaign4_fullshot_timing_v1.py --quick
    python csc689_campaign4_fullshot_timing_v1.py --all

--quick: first slow and very fast graph, depths 1 and 2, representative circuits.
--all: every candidate graph; reuse individual checkpoints from --quick.

The programme is resumable: rerun the SAME command if interrupted. Saved probe
measurements are skipped. Campaigns 1/2/3, V1, and all frozen protocols are
never changed. This script does NOT freeze Campaign 4.
"""

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

import csc689_campaign4_preflight_v1 as preflight

VERSION = 'CSC689_C4_FULLSHOT_TIMING_V1_20261115'
OUTDIR = Path('results/csc689_campaign4_planning/fullshot_timing_v1')
DEPTHS = (1, 2)
TRAINING_SHOTS = 1024
VALIDATION_SHOTS = 10000


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    """Write-once checkpoint. Unique temporary filename + Windows lock retries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old != obj:
            raise RuntimeError(f'Existing timing checkpoint differs: {path}')
        return
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 7:
                    raise
                time.sleep(min(.15 * (attempt + 1), 1.0))
    finally:
        tmp.unlink(missing_ok=True)


def candidate_cases(depth, names):
    """Probe all candidate screening costs at depth 2; two validation templates."""
    if depth == 1:
        candidates = ['QAOA_p2', 'original_uniform_z']
    else:
        candidates = ['QAOA_p2'] + list(names)
    cases = [(name, TRAINING_SHOTS) for name in candidates]
    # All algorithms' validation runs use a template from one of these two
    # structural families; they share gate counts with the other auxiliaries.
    cases.extend((name, VALIDATION_SHOTS) for name in
                 ('QAOA_p2', 'original_uniform_z'))
    return cases


def summary(rows):
    dest = OUTDIR / 'summary.csv'
    columns = ['graph_id', 'depth', 'candidate', 'shots', 'seconds',
               'native_2q', 'compiled_depth', 'compile_seconds', 'purpose']
    temp = dest.with_name(f'{dest.name}.{os.getpid()}.tmp')
    with temp.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r['graph_id'], r['depth'], r['shots'], r['candidate'])):
            writer.writerow({c: row.get(c) for c in columns})
    for attempt in range(8):
        try:
            os.replace(temp, dest)
            break
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.15 * (attempt + 1))
    return dest


def run(mode):
    # Explicitly reuse the preliminary graph selection; never regenerate it
    # from a different seed range or filter graphs using observed runtimes.
    manifest = preflight.prepare()
    if manifest.get('status') != 'PREFLIGHT_CANDIDATES_NOT_CAMPAIGN4_FROZEN_PROTOCOL':
        raise RuntimeError('Candidate graph selection status changed unexpectedly')
    full = manifest['graphs']
    if len(full) != 6 or len({r['id'] for r in full}) != 6:
        raise RuntimeError('Expected exactly six preliminary graph classes')
    # Chosen solely as one slow and one fast measured graph, NOT on MaxCut ratios.
    graph_ids = ('c4_n10_seed92000', 'c4_n10_seed92008') if mode == 'quick' else tuple(r['id'] for r in full)
    from csc689_campaign3_depth_probe_v1 import DepthExperiment
    import csc689_checkpointed_benchmark_v1 as base
    model_config = base.read_config()
    manifest_sha = sha256(preflight.CANDIDATES)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f'=== CAMPAIGN 4 FULL-SHOT COST-ONLY {mode.upper()} ===', flush=True)
    print('No optimizer, no cut scores, no candidate ranking, no held-out performance inspection.', flush=True)
    print('Actual shot counts: training=1024; validation=10000. Unfrozen C4 design.', flush=True)
    for rec in full:
        if rec['id'] not in graph_ids:
            continue
        for depth in DEPTHS:
            start = time.perf_counter()
            exp = DepthExperiment(rec, model_config, depth)
            compile_seconds = time.perf_counter() - start
            cases = candidate_cases(depth, exp.names)
            for name, shots in cases:
                tag = f"{rec['id']}_depth{depth}_{name}_{shots}shots"
                file = OUTDIR / f'{tag}.json'
                if file.exists():
                    row = json.loads(file.read_text(encoding='utf-8'))
                    check = {'version': VERSION, 'candidate_manifest_sha256': manifest_sha,
                             'graph_id': rec['id'], 'depth': depth,
                             'candidate': name, 'shots': shots}
                    for k, v in check.items():
                        if row.get(k) != v:
                            raise RuntimeError(f'Old checkpoint identity mismatch: {file}: {k}')
                    print(f"REUSED {tag}: {row['seconds']:.2f}s", flush=True)
                else:
                    if name == 'QAOA_p2':
                        params = np.linspace(.27, .63, 2 * depth)
                    else:
                        params = np.asarray([.25, .55, .75])
                    seed = int.from_bytes(hashlib.sha256(tag.encode('utf8')).digest()[:8], 'big') % (2**32)
                    rng = np.random.default_rng(seed)
                    begin = time.perf_counter()
                    # Deliberately discard raw counts without deriving MaxCut outcomes.
                    _counts = exp.sample(name, params, shots, rng, noisy=True)
                    seconds = time.perf_counter() - begin
                    row = dict(version=VERSION, candidate_manifest_sha256=manifest_sha,
                               graph_id=rec['id'], depth=depth, candidate=name,
                               shots=shots, seconds=float(seconds),
                               native_2q=int(exp.models[name]['native_2q']),
                               compiled_depth=int(exp.models[name]['depth']),
                               compile_seconds=float(compile_seconds),
                               purpose='COST_ONLY_NO_OPTIMIZATION_OR_PERFORMANCE')
                    save_json(file, row)
                    print(f'PASS {tag}: {seconds:.2f}s; 2q={row["native_2q"]}', flush=True)
                rows.append(row)
                del row
    report = summary(rows)
    print(f'COMPLETE {len(rows)} cost-only samples. Summary: {report}', flush=True)
    print('This does NOT freeze Campaign 4 or establish a worst-case runtime.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--quick', action='store_true')
    choice.add_argument('--all', action='store_true')
    args = parser.parse_args()
    run('quick' if args.quick else 'all')


if __name__ == '__main__':
    main()
