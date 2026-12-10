"""CSC689 Campaign 4 — frozen V1 independent-graph statistical validation.

Purpose: extend held-out DEVICE-NOISY performance comparisons to six genuinely
new 10-vertex 5-regular graph classes, two classical optimizers, and several
optimization restarts. Allocation is determined ONLY from preflight timing,
NOT preliminary performance.

A cost-stratified, 52 four-arm-unit (208 algorithm-result) design:
  * All six new graphs: depth 1, COBYLA/SPSA, restarts 0/1/2 = 36 units.
  * Fast measured graphs 92003/92008: depth 2, COBYLA/SPSA,
    restarts 0/1/2 = 12 units.
  * Slow measured graphs 92000/92002/92005/92007: depth 2,
    COBYLA and restart 0 only = 4 units.

Caution: this is an UNBALANCED design. Use the six-graph paired contrasts at
fixed depth as primary graph-level observations; do not count restarts as
independent graph classes. The depth-2 SPSA contrast is limited to two fast
classes. The original frozen V1 selection policy is untouched.

Run from your original project directory with the .venv activated:
    python csc689_campaign4_runner_v1.py --self-test
    python csc689_campaign4_runner_v1.py --prepare
    python csc689_campaign4_runner_v1.py --pilot
    python csc689_campaign4_runner_v1.py --queue

Press Ctrl+C to stop. Repeat EXACT SAME --queue command to resume. Every
objective evaluation, selector repetition, training checkpoint, and validation
repeat is saved. An interrupted native simulation may need to be rerun.

This code wraps the FROZEN Campaign 3 scientific implementation in memory and
adds a new campaign identity, unique seeds for each restart, separate results,
Windows-safe checkpoint writes, and cost-only allocation. It NEVER modifies
C1/C2/C3 files, source scripts, or the V1 selection function.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tempfile

VERSION = 'CSC689_C4_FROZEN_NOISY_VALIDATION_V1_20261115'
ROOT = Path('results/csc689_campaign4_v1')
FROZEN = ROOT / 'frozen_campaign4_protocol.json'
CANDIDATE_PATH = Path('results/csc689_campaign4_planning/candidate_graphs.json')
ARMS = ('standard_QAOA_p2', 'original_FPC_noisy_only',
        'original_FPC_hybrid_preview', 'auxiliary_selection_FPC_V1')
METHODS = ('COBYLA', 'SPSA')
ENVIRONMENT = 'device_noisy'
FAST_DEPTH2 = ('c4_n10_seed92003', 'c4_n10_seed92008')
SLOW_DEPTH2 = ('c4_n10_seed92000', 'c4_n10_seed92002',
               'c4_n10_seed92005', 'c4_n10_seed92007')
ALL_GRAPH_IDS = ('c4_n10_seed92000', 'c4_n10_seed92002',
                 'c4_n10_seed92003', 'c4_n10_seed92005',
                 'c4_n10_seed92007', 'c4_n10_seed92008')
SHOTS, VAL_REPS, VAL_SHOTS = 1024, 5, 10000
SOURCE_FILES = (
    'csc689_checkpointed_benchmark_v1.py',
    'csc689_campaign2_runner_v1.py',
    'csc689_campaign3_depth_probe_v1.py',
    'csc689_campaign3_runner_v1.py',
    'csc689_campaign3_windows_safe_queue_v1.py',
    'csc689_campaign4_preflight_v1.py',
    'csc689_optimizer_budget_pilot_v1.py',
    'fpc_auxiliary_candidates.py',
    'fpc_auxiliary_selection_policy.py',
    'fpc_schedules.py', 'qaoa_core.py', 'maxcut_classical.py',
    'cvar_objective.py',
    'csc689_campaign4_runner_v1.py',
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def source_hashes():
    return {name: file_sha(name) for name in SOURCE_FILES}


def planned_units():
    """Order by resource burden, then graph, optimizer, restart."""
    units = []
    for graph in ALL_GRAPH_IDS:
        for method in METHODS:
            for restart in range(3):
                units.append((graph, 1, ENVIRONMENT, method, restart))
    for graph in FAST_DEPTH2:
        for method in METHODS:
            for restart in range(3):
                units.append((graph, 2, ENVIRONMENT, method, restart))
    for graph in SLOW_DEPTH2:
        units.append((graph, 2, ENVIRONMENT, 'COBYLA', 0))
    if len(units) != 52 or len(set(units)) != 52:
        raise AssertionError('Expected 52 unique four-arm units')
    return units


def protocol_body():
    import csc689_campaign4_preflight_v1 as preflight
    source, digests = preflight.read_manifests()
    # Existing candidate set is immutable and was created using NO performance.
    if not CANDIDATE_PATH.is_file():
        raise RuntimeError('Run csc689_campaign4_preflight_v1.py --prepare-candidates first')
    candidate = json.loads(CANDIDATE_PATH.read_text(encoding='utf-8'))
    generated = preflight.build_candidates(source, digests)
    if candidate != generated:
        raise RuntimeError('Candidate graph manifest changed or no longer matches original manifests')
    if tuple(row['id'] for row in candidate['graphs']) != ALL_GRAPH_IDS:
        raise RuntimeError('Candidate graph IDs differ from the prespecified set')
    if any(not r['new_isomorphism_class_relative_to_c1_c2_c3'] for r in candidate['graphs']):
        raise RuntimeError('Graph class overlap detected')
    return {
        'version':VERSION,
        'status':'frozen_before_campaign4_algorithm_performance',
        'source_sha256':source_hashes(),
        'candidate_sha256':file_sha(CANDIDATE_PATH),
        'prior_manifest_sha256':digests,
        'graphs':candidate['graphs'],
        'algorithm_arms':list(ARMS),
        'units': [list(u) for u in planned_units()],
        'settings':{
            'n':10, 'degree':5, 'depths':[1,2],
            'optimizer_methods':list(METHODS),
            'training_environment':ENVIRONMENT,
            'restarts':[0,1,2],
            'training_shots_per_sampled_objective':SHOTS,
            'validation_repetitions':VAL_REPS,
            'shots_per_validation_rep':VAL_SHOTS,
            'simulator':'density_matrix',
            'noise_backend':'FakeGuadalupeV2',
            'training_objective':'CVaR alpha=.95',
            'validation_metric':'expected cut divided by exact MaxCut optimum',
            'baseline_max_final_optimizer_calls':81,
            'hybrid_ideal_preview_starts':3,
            'preview_cap_per_start':12,
            'selector_noisy_screen_reps_per_candidate':3,
            'selector_max_final_optimizer_calls':72,
            'selector_total_objective_budget':120,
            'selector_policy':'original frozen V1, unchanged',
            'cost_policy':'Record all ideal/noisy calls and shots, including V1 screening',
        },
        'allocation': {
            'primary': 'All six graphs: depth1, 2 optimizers, 3 restarts',
            'fast_secondary': '92003 and 92008: depth2, 2 optimizers, 3 restarts',
            'slow_secondary': '92000, 92002, 92005, 92007: depth2, COBYLA, restart0',
            'basis':'Only preflight sample time; NO MaxCut performance was inspected',
            'warning':'Unequal number of restarts and optimizers by graph/depth. Do not pool as balanced factorial or treat restarts as independent graphs.',
        },
        'primary_contrast':'V1 minus Hybrid FPC, paired per graph/depth/optimizer/restart; graph-level aggregation',
        'development_pilot': {'graph':'n8_seed3', 'depth':1,
                              'environment':ENVIRONMENT, 'optimizer':'COBYLA', 'restart':0},
    }


def save_json(path, obj):
    # Only used for the immutable protocol, not for high-frequency checkpoints.
    from csc689_campaign3_windows_safe_queue_v1 import safe_atomic_json
    safe_atomic_json(path, obj)


def prepare():
    body = protocol_body()
    if FROZEN.exists():
        old = json.loads(FROZEN.read_text(encoding='utf-8'))
        if old != body:
            raise RuntimeError('Refusing to change existing frozen C4 protocol')
        print('REUSED frozen Campaign 4 protocol:', FROZEN, flush=True)
    else:
        save_json(FROZEN, body)
        print('FROZEN Campaign 4 protocol:', FROZEN, flush=True)
    print('52 four-arm units = 208 algorithm results. No quantum training started.', flush=True)
    print('Next: python csc689_campaign4_runner_v1.py --pilot', flush=True)
    return body


def locked():
    if not FROZEN.is_file():
        raise RuntimeError('First run --prepare to freeze the Campaign 4 scientific protocol')
    raw = json.loads(FROZEN.read_text(encoding='utf-8'))
    if raw != protocol_body():
        raise RuntimeError('Frozen Campaign 4 settings, candidate graphs, or source hashes changed')
    return raw


# Bound only during a given child process/unit. Each checkpoint identity includes
# both fields. No two optimizer/restart pairs can share an objective trace.
_CURRENT_OPTIMIZER = 'COBYLA'
_CURRENT_RESTART = 0


def configure_science():
    """Reuse exact frozen math/optimizer policy, not the old C3 result folder."""
    import csc689_campaign3_runner_v1 as c3
    from csc689_campaign3_windows_safe_queue_v1 import safe_atomic_json

    c3.VERSION = VERSION
    c3.ROOT = ROOT
    c3.PROTOCOL_PATH = FROZEN
    c3.atomic_json = safe_atomic_json
    old_seed_for = c3.seed_for

    def seeded(*parts):
        return old_seed_for(*parts, 'C4_RESTART', _CURRENT_RESTART)

    c3.seed_for = seeded

    def c4_paths(kind, graph_id, depth, env, arm):
        folder = ROOT / kind
        stem = f'{graph_id}_depth{depth}_{_CURRENT_OPTIMIZER}_{env}_r{_CURRENT_RESTART}_{arm}'
        return folder, stem, folder / f'{stem}_training.json', folder / f'{stem}_final.json'

    c3.paths = c4_paths
    old_identity = c3.identity

    def c4_identity(proto, kind, graph_id, depth, env, arm):
        record = old_identity(proto, kind, graph_id, depth, env, arm)
        record['optimizer'] = _CURRENT_OPTIMIZER
        record['restart'] = _CURRENT_RESTART
        return record

    c3.identity = c4_identity

    # The imported C3 validate() uses its script name for isolated validation
    # subprocesses. Redirect workers into THIS new C4 script, preserving the
    # exact inherited optimizer + restart identity.
    original_run = subprocess.run
    old_c3_source = Path(c3.__file__).resolve()
    this_source = Path(__file__).resolve()

    def route_worker(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and len(cmd) > 2 and '--worker' in cmd[2:]:
            try:
                old_target = Path(os.fspath(cmd[1])).resolve()
            except (TypeError, ValueError, OSError):
                old_target = None
            if old_target == old_c3_source:
                cmd = [cmd[0], str(this_source), *cmd[2:], '--optimizer',
                       _CURRENT_OPTIMIZER, '--restart', str(_CURRENT_RESTART)]
        return original_run(cmd, *args, **kwargs)

    subprocess.run = route_worker
    return c3


def bind_context(c3, optimizer, restart):
    global _CURRENT_OPTIMIZER, _CURRENT_RESTART
    if optimizer not in METHODS or restart not in (0,1,2):
        raise RuntimeError('Unexpected C4 optimizer/restart')
    _CURRENT_OPTIMIZER, _CURRENT_RESTART = optimizer, restart
    c3.METHOD = optimizer


def case_ident(proto, kind, graph_id, depth, env, method, restart, arm):
    return dict(version=VERSION,
                protocol_sha256=file_sha(FROZEN),
                kind=kind, graph_id=graph_id, layer_count=depth,
                optimizer=method, environment=env, restart=restart,
                arm=arm, training_shots=SHOTS,
                validation_shots_per_repeat=VAL_SHOTS)


def unit_run(proto, kind, graph_id, depth, env, method, restart):
    unit = (graph_id, depth, env, method, restart)
    if kind == 'new_heldout':
        if unit not in set(planned_units()):
            raise RuntimeError('Unit is outside frozen C4 study matrix')
    elif kind == 'development_pilot':
        if unit != ('n8_seed3', 1, ENVIRONMENT, 'COBYLA', 0):
            raise RuntimeError('Unexpected pilot configuration')
    else:
        raise RuntimeError('Invalid kind')

    c3 = configure_science()
    bind_context(c3, method, restart)
    exp = c3.exp_for(c3.graph_for(proto, kind, graph_id), depth)
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    print(f'=== C4 {kind}: {graph_id} depth={depth} {method} restart={restart} {env} ===', flush=True)
    print('Frozen V1, including its costly noisy selection screening, unchanged.', flush=True)
    for arm in ARMS:
        _, stem, training_file, result_file = c3.paths(kind, graph_id, depth, env, arm)
        ident = case_ident(proto, kind, graph_id, depth, env, method, restart, arm)
        completed = c3.read_checked(result_file, ident)
        if completed is not None:
            print('SKIPPED completed', arm, flush=True)
            continue
        training = c3.read_checked(training_file, ident)
        if training is None:
            print('TRAINING', arm, flush=True)
            training = {**ident, **c3.train(exp, proto, kind, arm, env, depth)}
            c3.atomic_json(training_file, training)
            print('SAVED training', arm, flush=True)
        else:
            print('RESUMED saved training', arm, flush=True)
        outcome = c3.validate(exp, proto, kind, graph_id, depth, env, arm, training)
        chosen = training['selected_candidate']
        model = exp.models[chosen]
        result = {**training, **outcome,
                  'compiled_depth':model['depth'],
                  'native_two_qubit_gates':model['native_2q'],
                  'nominal_optimizer_parameters':2*depth if arm=='standard_QAOA_p2' else 3,
                  'effective_circuit_parameters':2*depth if arm=='standard_QAOA_p2'
                         else 2 if chosen=='no_auxiliary' else 3}
        c3.atomic_json(result_file, result)
        accounts = result['accounts']
        print(f"DONE {arm}: ratio={result['ratio']:.6f}, "
              f"ideal/noisy calls={accounts['ideal_calls']}/{accounts['noisy_calls']}", flush=True)
    summary = write_summary(kind)
    print(f'COMPLETE four-arm unit: {unit}; summary={summary}', flush=True)


def write_summary(kind):
    folder = ROOT / kind
    folder.mkdir(parents=True, exist_ok=True)
    columns = ['graph_id','layer_count','optimizer','restart','environment','arm',
               'selected_candidate','ratio','sem','optimal_probability','ideal_at_trained',
               'compiled_depth','native_two_qubit_gates','nominal_optimizer_parameters',
               'effective_circuit_parameters','elapsed_training_seconds',
               'total_training_calls','ideal_calls','finite_shot_calls','noisy_calls',
               'screen_shots','sampled_training_shots','validation_shots']
    finals = sorted(folder.glob('*_final.json'))
    rows = []
    for path in finals:
        row = json.loads(path.read_text(encoding='utf-8'))
        if row.get('version') != VERSION:
            raise RuntimeError(f'Foreign result in C4 result directory: {path}')
        rows.append({col: ({**row, **row['accounts']}).get(col) for col in columns})
    target = folder / 'summary.csv'
    import io
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    # Atomic unique-temp CSV update, tolerant of transient Windows file scans.
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=folder,
                                         prefix=f'.{target.name}.', suffix='.tmp',
                                         delete=False, newline='') as temp:
            tmp_name = temp.name
            temp.write(buffer.getvalue())
            temp.flush()
            os.fsync(temp.fileno())
        for attempt in range(12):
            try:
                os.replace(tmp_name, target)
                tmp_name = None
                break
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(min(0.15 * 2**attempt, 2.0))
    finally:
        if tmp_name is not None:
            try: Path(tmp_name).unlink(missing_ok=True)
            except PermissionError: pass
    return target


def unit_completed(proto, unit, strict=True):
    graph_id, depth, env, method, restart = unit
    folder = ROOT / 'new_heldout'
    for arm in ARMS:
        path = folder / f'{graph_id}_depth{depth}_{method}_{env}_r{restart}_{arm}_final.json'
        identity = case_ident(proto, 'new_heldout', graph_id, depth, env, method, restart, arm)
        if not path.exists():
            return False
        row = json.loads(path.read_text(encoding='utf-8'))
        for key, value in identity.items():
            if row.get(key) != value:
                raise RuntimeError(f'Completed checkpoint identity mismatch in {path} ({key})')
        if not math.isfinite(float(row['ratio'])) or row['validation_shots'] != VAL_REPS*VAL_SHOTS:
            raise RuntimeError(f'Completed checkpoint invalid in {path}')
    return True


def queue(proto, dry_run=False):
    units = planned_units()
    ready = sum(unit_completed(proto, u) for u in units)
    todo = [u for u in units if not unit_completed(proto, u)]
    print(f'C4 frozen study: {len(units)} four-arm units; {ready} complete, {len(todo)} remaining.', flush=True)
    if dry_run:
        for u in units:
            print(('SKIP' if unit_completed(proto,u) else 'RUN '), *u, flush=True)
        return
    folder = ROOT / 'queue_logs'
    folder.mkdir(parents=True, exist_ok=True)
    filename = folder / f"queue_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    with filename.open('a', encoding='utf-8') as log:
        def emit(s):
            print(s, flush=True)
            log.write(s+'\n')
            log.flush()
        emit('C4 queue: '+str(filename))
        for index, unit in enumerate(todo,1):
            if unit_completed(proto, unit):
                continue
            emit(f'RUN {index}/{len(todo)}: {unit}')
            gid, depth, env, method, restart = unit
            cmd = [sys.executable, str(Path(__file__).resolve()), '--run',
                   '--graph-id',gid, '--depth',str(depth), '--environment',env,
                   '--optimizer',method, '--restart',str(restart)]
            child = None
            started = time.perf_counter()
            code = None
            try:
                child = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding='utf-8', errors='replace', bufsize=1,
                                         creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0))
                for line in child.stdout:
                    print(line,end='',flush=True)
                    log.write(line)
                    log.flush()
                code = child.wait()
            except KeyboardInterrupt:
                if child is not None and child.poll() is None:
                    if os.name == 'nt':
                        try: child.send_signal(signal.CTRL_BREAK_EVENT)
                        except OSError: child.terminate()
                    else:
                        child.terminate()
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                raise
            finally:
                if child is not None and child.stdout is not None:
                    child.stdout.close()
            if code != 0:
                emit(f'STOPPED with error code {code}. Saved checkpoints remain reusable.')
                raise SystemExit(code)
            if not unit_completed(proto, unit):
                raise RuntimeError('Child returned success without all four final results')
            emit(f'PASSED {index}/{len(todo)} in {time.perf_counter()-started:.1f}s')
        emit('C4 QUEUE COMPLETE: '+str(ROOT/'new_heldout'/'summary.csv'))
    print('Full queue log:', filename, flush=True)


def self_test():
    from csc689_campaign3_windows_safe_queue_v1 import self_test as io_test
    io_test()
    units = planned_units()
    counts = {
        'depth1':sum(u[1]==1 for u in units),
        'depth2_fast':sum(u[1]==2 and u[0] in FAST_DEPTH2 for u in units),
        'depth2_slow':sum(u[1]==2 and u[0] in SLOW_DEPTH2 for u in units),
    }
    assert counts == {'depth1':36, 'depth2_fast':12, 'depth2_slow':4},counts
    assert 4*len(units)==208
    assert len({(u[0],u[1],u[3],u[4]) for u in units})==len(units)
    assert len({(u[0],u[1]) for u in units})==12
    print('PASS: 52 distinct units, 208 four-arm results, graph/depth strata, restarts, immutable result path naming')
    print('Self-test performs NO simulation and does not write to result manifests.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = p.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','prepare','pilot','run','queue','status'):
        group.add_argument('--'+flag, action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--graph-id')
    p.add_argument('--depth',type=int,choices=(1,2))
    p.add_argument('--environment',choices=('device_noisy',),default=ENVIRONMENT)
    p.add_argument('--optimizer',choices=METHODS)
    p.add_argument('--restart',type=int,choices=(0,1,2))
    p.add_argument('--kind',choices=('development_pilot','new_heldout'),help=argparse.SUPPRESS)
    p.add_argument('--arm',choices=ARMS,help=argparse.SUPPRESS)
    p.add_argument('--validation-repeat',type=int,help=argparse.SUPPRESS)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.prepare:
        prepare()
        return
    proto = locked()
    if args.pilot:
        unit_run(proto,'development_pilot','n8_seed3',1,ENVIRONMENT,'COBYLA',0)
    elif args.run:
        if args.graph_id is None or args.depth is None or args.optimizer is None or args.restart is None:
            p.error('--run requires --graph-id, --depth, --optimizer, --restart')
        unit_run(proto,'new_heldout',args.graph_id,args.depth,args.environment,
                 args.optimizer,args.restart)
    elif args.worker:
        if (args.kind is None or args.arm is None or args.graph_id is None or
            args.depth is None or args.optimizer is None or args.restart is None or
            args.validation_repeat is None or not 0 <= args.validation_repeat < VAL_REPS):
            p.error('Incomplete validation worker request')
        if args.kind not in ('development_pilot','new_heldout'):
            p.error('Unexpected validation worker kind')
        c3 = configure_science()
        bind_context(c3,args.optimizer,args.restart)
        if args.kind=='new_heldout' and (args.graph_id,args.depth,args.environment,args.optimizer,args.restart) not in set(planned_units()):
            raise RuntimeError('Validation worker outside frozen matrix')
        c3.validation_worker(proto,args)
    elif args.queue:
        queue(proto,args.dry_run)
    elif args.status:
        units = planned_units()
        print(f'C4 results: {sum(unit_completed(proto,u) for u in units)}/{len(units)} four-arm units complete.', flush=True)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('INTERRUPTED. Existing objective/selector/validation checkpoints remain safe. '
              'Rerun the same queue command to resume.',file=sys.stderr,flush=True)
        raise SystemExit(130)
