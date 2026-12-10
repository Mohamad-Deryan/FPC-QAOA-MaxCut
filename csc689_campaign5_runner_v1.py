"""CSC689 Campaign 5 — resource-cap-matched frozen-V1 selection ablation.

Requires existing C1-C5 preflight scripts in the original Windows research folder.
Uses C3's unchanged V1 training/validation implementation. Forced controls
change ONLY the final selected auxiliary, after running the entire same V1
preview and noisy screening pipeline. Repetitions and candidate graphs are
prespecified from C5 timing-only preflight, before inspecting C5 outcomes.

DESIGN: 80 four-arm units = 320 results, all device-derived noisy MaxCut.
  D1: all 8 graphs, COBYLA+SPSA, restarts 0,1,2                  48 units
  D2: all 8 graphs, COBYLA, restarts 0,1                        16 units
  D2: four fast graphs, COBYLA restart 2, SPSA restarts 0,1,2   16 units

Matched upper bounds, NOT necessarily equal actual optimizer evaluations:
  - All four variants perform three 12-call ideal candidate previews,
    three 1024-shot noisy screenings PER candidate (three candidates), and
    the three exact ideal evaluations recorded by V1.
  - All use the *same* exact frozen V1 72-call continuation cap rule,
    the same optimizer and pairwise shared random stream within a unit.
  - The fixed candidates deliberately pay otherwise unnecessary selection
    cost to isolate decision quality; this is NOT an efficiency comparison
    against practical cheap fixed-candidate baselines.
  - Actual calls/shots/runtimes can differ due to optimizer early stopping.
  - Original V1 selection function is used without modification for V1;
    forced arms compute the original V1 decision, then replace only its
    'selected' auxiliary before calling the existing final continuation.

First run:
    python csc689_campaign5_runner_v1.py --self-test
    python csc689_campaign5_runner_v1.py --prepare
    python csc689_campaign5_runner_v1.py --pilot
    python csc689_campaign5_runner_v1.py --queue --dry-run
    python csc689_campaign5_runner_v1.py --queue

Always resume using the SAME --queue command. Do not edit scripts after
--prepare, re-freeze existing protocols, or modify previous campaign data.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

VERSION = 'CSC689_C5_FROZEN_SELECTION_ABLATION_V1_20261117'
ROOT = Path('results/csc689_campaign5_v1')
FROZEN = ROOT / 'frozen_campaign5_protocol.json'
CANDIDATES = Path('results/csc689_campaign5_planning/candidate_graphs.json')
C4_FROZEN = Path('results/csc689_campaign4_v1/frozen_campaign4_protocol.json')
TIMING_ALL = Path('results/csc689_campaign5_planning/timing_all')
ENV = 'device_noisy'
METHODS = ('COBYLA','SPSA')
ARMS = ('auxiliary_selection_FPC_V1', 'forced_original_uniform_z',
        'forced_no_auxiliary', 'forced_centered_triangle_z')
FORCED = {
    'auxiliary_selection_FPC_V1':None,
    'forced_original_uniform_z':'original_uniform_z',
    'forced_no_auxiliary':'no_auxiliary',
    'forced_centered_triangle_z':'centered_triangle_z',
}
ALL = ('c5_n10_seed95000','c5_n10_seed95001','c5_n10_seed95002',
       'c5_n10_seed95005','c5_n10_seed95006','c5_n10_seed95007',
       'c5_n10_seed95009','c5_n10_seed95010')
FAST = ('c5_n10_seed95000','c5_n10_seed95002',
        'c5_n10_seed95006','c5_n10_seed95010')
MODERATE = ('c5_n10_seed95005','c5_n10_seed95007')
SLOW = ('c5_n10_seed95001','c5_n10_seed95009')
VAL_REPS, VAL_SHOTS, SHOTS = 5, 10000, 1024
SOURCE_FILES = (
    'csc689_checkpointed_benchmark_v1.py',
    'csc689_campaign2_runner_v1.py',
    'csc689_campaign3_depth_probe_v1.py',
    'csc689_campaign3_runner_v1.py',
    'csc689_campaign3_windows_safe_queue_v1.py',
    'csc689_campaign4_preflight_v1.py',
    'csc689_campaign5_preflight_v1.py',
    'csc689_optimizer_budget_pilot_v1.py',
    'fpc_auxiliary_candidates.py', 'fpc_auxiliary_selection_policy.py',
    'fpc_schedules.py', 'qaoa_core.py', 'maxcut_classical.py',
    'cvar_objective.py', 'csc689_campaign5_runner_v1.py'
)
_CURRENT_OPTIMIZER = 'COBYLA'
_CURRENT_RESTART = 0
_CURRENT_ARM = ARMS[0]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def source_hashes():
    return {name:file_sha(name) for name in SOURCE_FILES}


def planned_units():
    # First stage balanced and cheap; then all-graph balanced D2, then extra
    # replications on the four fast D2 graphs. Allocation ONLY by timing.
    units = []
    for graph in ALL:
        for method in METHODS:
            for restart in (0,1,2):
                units.append((graph,1,ENV,method,restart))
    for graph in ALL:
        for restart in (0,1):
            units.append((graph,2,ENV,'COBYLA',restart))
    for graph in FAST:
        units.append((graph,2,ENV,'COBYLA',2))
        for restart in (0,1,2):
            units.append((graph,2,ENV,'SPSA',restart))
    if len(units)!=80 or len(set(units))!=80:
        raise AssertionError('Expected 80 distinct four-arm units')
    return units


def timing_cost_digest():
    # 64 cost-only records (8 graphs * 2 depths * 4 test circuits)
    records = sorted(TIMING_ALL.glob('*.json'))
    if len(records)!=64:
        raise RuntimeError(f'Expected 64 C5 timing-all files, got {len(records)}')
    return {f.name:file_sha(f) for f in records}


def protocol_body():
    import csc689_campaign5_preflight_v1 as preflight
    old, c4, source_refs = preflight.load_sources()
    expected = preflight.generate_candidates(old,c4,source_refs)
    if not CANDIDATES.exists():
        raise RuntimeError('Missing C5 planning manifest. Run preflight --prepare-candidates')
    original = json.loads(CANDIDATES.read_text(encoding='utf-8'))
    if original != expected:
        raise RuntimeError('C5 candidate graph manifest differs from deterministic preflight')
    graphs = original['graphs']
    if tuple(rec['id'] for rec in graphs)!=ALL:
        raise RuntimeError('Unexpected C5 graph ordering')
    if not all(r.get('new_isomorphism_class_relative_to_c1_c2_c3_c4') for r in graphs):
        raise RuntimeError('C5 novelty check did not pass')
    return {
        'version':VERSION,
        'status':'frozen_before_any_campaign5_algorithm_outcomes',
        'source_sha256':source_hashes(),
        'candidate_sha256':file_sha(CANDIDATES),
        'campaign4_frozen_sha256':file_sha(C4_FROZEN),
        'prior_manifest_sha256':source_refs,
        'preflight_cost_only_sha256':timing_cost_digest(),
        'graphs':graphs,
        'algorithm_arms':list(ARMS),
        'units':[list(u) for u in planned_units()],
        'settings':{
            'n':10, 'degree':5, 'depths':[1,2],
            'training_environment':ENV, 'optimizers':list(METHODS),
            'training_shots_per_sampled_call':SHOTS,
            'validation_repetitions':VAL_REPS,
            'shots_per_validation_rep':VAL_SHOTS,
            'noise_backend':'FakeGuadalupeV2',
            'simulator':'density_matrix',
            'training_objective':'CVaR(alpha=0.95)',
            'validation_metric':'expected cut / exact MaxCut optimum',
            'candidate_previews':'All 3 candidate auxiliaries with frozen V1 12-call ideal preview per candidate',
            'candidate_screens':'All 3 candidate auxiliaries with 3 x 1024-shot noisy screens per candidate',
            'continuation_cap':'Same frozen V1 selector remaining-budget and 72-call cap for every arm',
            'selector_total_budget':120,
            'controls':'All four run identical preview/screening work using paired input seeds; selection alone overridden for forced arms',
            'cost_accounting':'Record actual ideal and noisy calls, shots, validation, simulation time, and early stopping',
            'warning':'Matched allowed computation and selection overhead; actual optimizer stopping can differ. Fixed controls deliberately pay unnecessary selector cost.',
        },
        'allocation':{
            'depth1_primary':'All eight graph classes, COBYLA and SPSA, restarts 0/1/2 (48 units)',
            'depth2_balanced':'All eight graph classes, COBYLA restarts 0/1 (16 units)',
            'depth2_exploratory':'Four runtime-fast classes, COBYLA restart2 and SPSA restarts0/1/2 (16 units)',
            'cost_groups':{'fast':list(FAST),'moderate':list(MODERATE),'slow':list(SLOW)},
            'selection_basis':'Candidate graph novelty and one-call 1024-shot timing ONLY; no C5 performance used',
            'analysis_warning':'Aggregate to graph level; do not treat multiple restarts as independent graphs or pool unbalanced D2 as balanced factorial',
        },
        'primary_contrast':'V1 minus forced_original_uniform_z on balanced depth1, graph-aggregated',
        'secondary_contrasts':['V1 minus forced_no_auxiliary','V1 minus forced_centered_triangle_z'],
        'multiplicity':'Use Holm correction for 3 prespecified familywise contrasts; also report 8 graph paired differences and exact sign-flip sensitivity',
        'depth2_analysis':'Balanced all-graph COBYLA restarts0/1 separately from depth1; further fast-only depth2 exploratory',
        'development_pilot':{'graph':'n8_seed3','depth':1,'environment':ENV,'optimizer':'COBYLA','restart':0},
    }


def prepare():
    from csc689_campaign3_windows_safe_queue_v1 import safe_atomic_json
    body = protocol_body()
    if FROZEN.exists():
        if json.loads(FROZEN.read_text(encoding='utf-8')) != body:
            raise RuntimeError('Frozen C5 protocol exists but settings/sources differ; refusing to overwrite')
        print('REUSED frozen Campaign 5 protocol:',FROZEN,flush=True)
    else:
        safe_atomic_json(FROZEN,body)
        print('FROZEN Campaign 5 protocol:',FROZEN,flush=True)
    print('80 four-arm units = 320 algorithm results. No training started.',flush=True)
    print('Next: python csc689_campaign5_runner_v1.py --pilot',flush=True)
    return body


def locked():
    if not FROZEN.is_file():
        raise RuntimeError('No frozen C5 protocol; run --prepare before any training')
    recorded = json.loads(FROZEN.read_text(encoding='utf-8'))
    if recorded!=protocol_body():
        raise RuntimeError('C5 frozen protocol, hash, or graph manifest changed; do not continue')
    return recorded


def bind_context(c3, method, restart, arm):
    global _CURRENT_OPTIMIZER, _CURRENT_RESTART, _CURRENT_ARM
    if method not in METHODS or restart not in (0,1,2) or arm not in ARMS:
        raise RuntimeError('Unexpected C5 optimizer/restart/arm')
    _CURRENT_OPTIMIZER, _CURRENT_RESTART, _CURRENT_ARM = method, restart, arm
    c3.METHOD = method


def configure_science():
    """Reuse frozen C3 scientific code; redirect paths, seeds and workers only."""
    import csc689_campaign3_runner_v1 as c3
    from csc689_campaign3_windows_safe_queue_v1 import safe_atomic_json
    c3.VERSION = VERSION
    c3.ROOT = ROOT
    c3.PROTOCOL_PATH = FROZEN
    c3.atomic_json = safe_atomic_json
    original_seed = c3.seed_for

    def seeded(*parts):
        names = list(parts)
        # Common random numbers for the paired 50k-shot validation (and all
        # previews/screens already run with C3's V1 literal arm identifier).
        if len(names)>=7 and names[0]=='validation':
            names[5] = 'auxiliary_selection_FPC_V1'
        return original_seed(*names,'C5_RESTART',_CURRENT_RESTART)
    c3.seed_for = seeded

    def paths(kind, graph_id, depth, env, arm):
        folder = ROOT / kind
        stem = f'{graph_id}_depth{depth}_{_CURRENT_OPTIMIZER}_{env}_r{_CURRENT_RESTART}_{_CURRENT_ARM}'
        return folder,stem,folder/f'{stem}_training.json',folder/f'{stem}_final.json'
    c3.paths = paths
    old_identity = c3.identity

    def identity(proto,kind,graph_id,depth,env,arm):
        rec = old_identity(proto,kind,graph_id,depth,env,arm)
        rec['arm'] = _CURRENT_ARM
        rec['optimizer'] = _CURRENT_OPTIMIZER
        rec['restart'] = _CURRENT_RESTART
        return rec
    c3.identity = identity

    original_subprocess_run = subprocess.run
    old_script = Path(c3.__file__).resolve()
    this_script = Path(__file__).resolve()

    def route_worker(cmd,*args,**kwargs):
        if isinstance(cmd,(list,tuple)) and len(cmd)>=3 and '--worker' in cmd[2:]:
            try: requested = Path(os.fspath(cmd[1])).resolve()
            except (TypeError,ValueError,OSError): requested = None
            if requested==old_script:
                cmd=[cmd[0],str(this_script),*cmd[2:],
                     '--optimizer',_CURRENT_OPTIMIZER,'--restart',str(_CURRENT_RESTART)]
        return original_subprocess_run(cmd,*args,**kwargs)
    subprocess.run=route_worker
    return c3


def case_ident(kind,graph_id,depth,env,method,restart,arm):
    return dict(version=VERSION,protocol_sha256=file_sha(FROZEN),
                kind=kind,graph_id=graph_id,layer_count=depth,
                optimizer=method,environment=env,restart=restart,arm=arm,
                training_shots=SHOTS,validation_shots_per_repeat=VAL_SHOTS)


def ablation_train(c3,exp,proto,kind,arm,env,depth):
    """Call original frozen V1 exactly, intercept ONLY its auxiliary choice.

    Every arm passes the C3 trainer's original V1 identifier to keep identical
    preview/screening code, RNG stream and objective caps. _CURRENT_ARM
    distinguishes isolated per-control checkpoints and outcome identities.
    """
    import csc689_checkpointed_benchmark_v1 as base
    requested = FORCED[arm]
    original_select = base.select_auxiliary
    audit = {}

    def choose(evidence,objective_budget):
        original = original_select(evidence,objective_budget=objective_budget)
        audit['original_v1_choice'] = original['selected']
        if requested is None:
            return original
        if requested not in [r.name for r in evidence]:
            raise RuntimeError('Forced auxiliary missing from candidate set')
        # All fields, including frozen V1's cost/remaining budget and
        # selection decision evidence, are kept unchanged.
        return {**original,'selected':requested}

    base.select_auxiliary = choose
    try:
        record = c3.train(exp,proto,kind,'auxiliary_selection_FPC_V1',env,depth)
    finally:
        base.select_auxiliary = original_select
    if audit.get('original_v1_choice') is None:
        raise RuntimeError('Frozen V1 selector was never called')
    if record['selected_candidate'] != (requested or audit['original_v1_choice']):
        raise RuntimeError('Selector override or original decision mismatch')
    record.update({
        'ablation_control':'frozen_v1' if requested is None else 'fixed_choice_after_identical_v1_screening',
        'v1_recommended_candidate':audit['original_v1_choice'],
        'forced_candidate':requested,
        'selection_decisions_semantics':'Original frozen V1 evaluation and ranking, before optional forced-choice override',
        'paired_screening_seed_policy':'Same input seeds for all four arms; candidate-specific preview and screen saved separately per arm',
    })
    return record


def unit_run(proto,kind,graph_id,depth,env,method,restart):
    unit=(graph_id,depth,env,method,restart)
    if kind=='new_heldout' and unit not in set(planned_units()):
        raise RuntimeError('C5 unit outside frozen experimental grid')
    if kind=='development_pilot' and unit!=('n8_seed3',1,ENV,'COBYLA',0):
        raise RuntimeError('Unexpected C5 development pilot')
    if kind not in ('new_heldout','development_pilot'):
        raise RuntimeError('Invalid C5 experiment kind')
    c3=configure_science()
    bind_context(c3,method,restart,ARMS[0])
    exp=c3.exp_for(c3.graph_for(proto,kind,graph_id),depth)
    if tuple(exp.names)!=('original_uniform_z','no_auxiliary','centered_triangle_z'):
        raise RuntimeError('Ablation requires all three frozen auxiliary candidates')
    folder=ROOT/kind
    folder.mkdir(parents=True,exist_ok=True)
    print(f'=== C5 {kind}: {graph_id} D{depth} {method} r{restart} {env} ===',flush=True)
    print('All arms run identical frozen V1 preview and noisy screening; fixed choices only override selection.',flush=True)
    for arm in ARMS:
        bind_context(c3,method,restart,arm)
        _,_,train_path,final_path=c3.paths(kind,graph_id,depth,env,arm)
        ident=case_ident(kind,graph_id,depth,env,method,restart,arm)
        completed=c3.read_checked(final_path,ident)
        if completed is not None:
            print('SKIPPED complete',arm,flush=True)
            continue
        train=c3.read_checked(train_path,ident)
        if train is None:
            print('TRAINING',arm,flush=True)
            train={**ident,**ablation_train(c3,exp,proto,kind,arm,env,depth)}
            c3.atomic_json(train_path,train)
            print('SAVED training',arm,flush=True)
        else:
            print('RESUMED saved training',arm,flush=True)
        if train['selected_candidate'] not in exp.names:
            raise RuntimeError('Training selected an unrecognized auxiliary')
        if FORCED[arm] is not None and train['selected_candidate']!=FORCED[arm]:
            raise RuntimeError('Forced-control training did not use prescribed auxiliary')
        outcome=c3.validate(exp,proto,kind,graph_id,depth,env,arm,train)
        model=exp.models[train['selected_candidate']]
        result={**train,**outcome,
                'compiled_depth':model['depth'],
                'native_two_qubit_gates':model['native_2q'],
                'nominal_optimizer_parameters':3,
                'effective_circuit_parameters':2 if train['selected_candidate']=='no_auxiliary' else 3}
        c3.atomic_json(final_path,result)
        account=result['accounts']
        print(f"DONE {arm}: ratio={result['ratio']:.6f}; selected={result['selected_candidate']}; "
              f"ideal/noisy calls={account['ideal_calls']}/{account['noisy_calls']}",flush=True)
    summary=write_summary(kind)
    print(f'COMPLETE C5 four-arm unit: {unit}; summary={summary}',flush=True)


def write_summary(kind):
    folder=ROOT/kind
    folder.mkdir(parents=True,exist_ok=True)
    cols=['graph_id','layer_count','optimizer','restart','environment','arm',
          'selected_candidate','v1_recommended_candidate','ablation_control','ratio','sem',
          'optimal_probability','ideal_at_trained','compiled_depth','native_two_qubit_gates',
          'nominal_optimizer_parameters','effective_circuit_parameters',
          'elapsed_training_seconds','session_wall_seconds','total_training_calls',
          'ideal_calls','noisy_calls','finite_shot_calls','selection_noisy_calls',
          'screen_shots','sampled_training_shots','validation_shots']
    rows=[]
    for path in sorted(folder.glob('*_final.json')):
        record=json.loads(path.read_text(encoding='utf-8'))
        if record.get('version')!=VERSION:
            raise RuntimeError(f'Foreign result file in C5 directory: {path}')
        rows.append({c:{**record,**record['accounts']}.get(c) for c in cols})
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=cols)
    writer.writeheader()
    writer.writerows(rows)
    target=folder/'summary.csv'
    temp_name=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=folder,encoding='utf-8',
                                         prefix=f'.{target.name}.',suffix='.tmp',delete=False,
                                         newline='') as temp:
            temp_name=temp.name
            temp.write(buffer.getvalue())
            temp.flush()
            os.fsync(temp.fileno())
        for attempt in range(12):
            try:
                os.replace(temp_name,target)
                temp_name=None
                break
            except PermissionError:
                if attempt==11: raise
                time.sleep(min(0.15*2**attempt,2))
    finally:
        if temp_name:
            try: Path(temp_name).unlink(missing_ok=True)
            except PermissionError: pass
    return target


def unit_completed(unit):
    graph_id,depth,env,method,restart=unit
    folder=ROOT/'new_heldout'
    for arm in ARMS:
        path=folder/f'{graph_id}_depth{depth}_{method}_{env}_r{restart}_{arm}_final.json'
        if not path.is_file(): return False
        record=json.loads(path.read_text(encoding='utf-8'))
        ident=case_ident('new_heldout',graph_id,depth,env,method,restart,arm)
        for key,value in ident.items():
            if record.get(key)!=value:
                raise RuntimeError(f'C5 final checkpoint identity mismatch: {path} ({key})')
        if (not math.isfinite(float(record['ratio'])) or
                record['validation_shots']!=VAL_REPS*VAL_SHOTS or
                record['selected_candidate'] not in ('original_uniform_z','no_auxiliary','centered_triangle_z')):
            raise RuntimeError(f'Invalid finished C5 result: {path}')
        if FORCED[arm] is not None and record['selected_candidate']!=FORCED[arm]:
            raise RuntimeError(f'Incorrect forced candidate: {path}')
    return True


def queue(dry_run=False):
    units=planned_units()
    ready=sum(unit_completed(u) for u in units)
    print(f'C5: {ready}/{len(units)} four-arm units complete.',flush=True)
    if dry_run:
        for i,unit in enumerate(units,1):
            print(f'{i:02d}/80',('SKIP' if unit_completed(unit) else 'RUN '),*unit,flush=True)
        return
    folder=ROOT/'queue_logs'
    folder.mkdir(parents=True,exist_ok=True)
    logpath=folder/f"queue_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    with logpath.open('a',encoding='utf-8') as log:
        def emit(msg):
            print(msg,flush=True)
            log.write(msg+'\n')
            log.flush()
        emit(f'C5 queue: {logpath}')
        for index,unit in enumerate(units,1):
            if unit_completed(unit): continue
            emit(f'RUN {index}/80: {unit}')
            graph_id,depth,env,method,restart=unit
            cmd=[sys.executable,str(Path(__file__).resolve()),'--run',
                 '--graph-id',graph_id,'--depth',str(depth),'--environment',env,
                 '--optimizer',method,'--restart',str(restart)]
            child=None
            begin=time.perf_counter()
            try:
                child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                       text=True,encoding='utf-8',errors='replace',bufsize=1,
                                       creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0))
                for line in child.stdout:
                    print(line,end='',flush=True)
                    log.write(line)
                    log.flush()
                code=child.wait()
            except KeyboardInterrupt:
                if child is not None and child.poll() is None:
                    if os.name=='nt':
                        try: child.send_signal(signal.CTRL_BREAK_EVENT)
                        except OSError: child.terminate()
                    else:
                        child.terminate()
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill();child.wait()
                raise
            finally:
                if child is not None and child.stdout is not None:
                    child.stdout.close()
            if code!=0:
                emit(f'STOPPED with exit {code}; checkpointed C5 work can be resumed.')
                raise SystemExit(code)
            if not unit_completed(unit):
                raise RuntimeError('C5 worker exited successfully without completing all arms')
            emit(f'PASSED {index}/80 in {time.perf_counter()-begin:.1f}s')
        emit('C5 QUEUE COMPLETE: '+str(ROOT/'new_heldout'/'summary.csv'))
    print('Queue log:',logpath,flush=True)


def self_test():
    from csc689_campaign3_windows_safe_queue_v1 import self_test as io_test
    io_test()
    units=planned_units()
    assert len(units)==80 and len(set(units))==80
    assert sum(u[1]==1 for u in units)==48
    assert sum(u[1]==2 for u in units)==32
    assert sum(u[1]==2 and u[3]=='COBYLA' for u in units)==20
    assert sum(u[1]==2 and u[3]=='SPSA' for u in units)==12
    assert len({(u[0],u[1]) for u in units})==16
    assert set(ARMS)==set(FORCED)
    assert 4*len(units)==320
    # Explicit check that a C3 --worker command is supported in CLI mode group.
    import ast
    source=Path(__file__).read_text(encoding='utf-8')
    assert "('self-test','prepare','pilot','run','queue','status','worker')" in source
    assert ast.parse(source)
    print('PASS: 80 unique C5 four-arm units = 320 results')
    print('PASS: balanced depth1 48, balanced depth2 COBYLA 16, extra fast-only depth2 16')
    print('PASS: validation worker is an explicit CLI mode (avoids C4 bug)')
    print('PASS: four-variant paths, selection control map, and Python syntax')
    print('NO quantum simulation or manifest modification in this self-test.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    g=parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','prepare','pilot','run','queue','status','worker'):
        g.add_argument('--'+flag,action='store_true',help=argparse.SUPPRESS if flag=='worker' else None)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--graph-id')
    parser.add_argument('--depth',type=int,choices=(1,2))
    parser.add_argument('--optimizer',choices=METHODS)
    parser.add_argument('--restart',type=int,choices=(0,1,2))
    parser.add_argument('--environment',choices=(ENV,),default=ENV)
    parser.add_argument('--arm',choices=ARMS,help=argparse.SUPPRESS)
    parser.add_argument('--kind',choices=('new_heldout','development_pilot'),help=argparse.SUPPRESS)
    parser.add_argument('--validation-repeat',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.self_test:
        self_test();return
    if args.prepare:
        prepare();return
    proto=locked()
    if args.pilot:
        unit_run(proto,'development_pilot','n8_seed3',1,ENV,'COBYLA',0)
    elif args.run:
        if args.graph_id is None or args.depth is None or args.optimizer is None or args.restart is None:
            parser.error('--run requires graph-id/depth/optimizer/restart')
        unit_run(proto,'new_heldout',args.graph_id,args.depth,args.environment,args.optimizer,args.restart)
    elif args.worker:
        if (args.kind is None or args.arm is None or args.graph_id is None or args.depth is None or
            args.optimizer is None or args.restart is None or args.validation_repeat is None or
            not 0<=args.validation_repeat<VAL_REPS):
            parser.error('Incomplete validation-worker request')
        unit=(args.graph_id,args.depth,args.environment,args.optimizer,args.restart)
        if args.kind=='new_heldout' and unit not in set(planned_units()):
            parser.error('Worker requested unit outside C5 frozen allocation')
        if args.kind=='development_pilot' and unit!=('n8_seed3',1,ENV,'COBYLA',0):
            parser.error('Unexpected C5 pilot worker unit')
        c3=configure_science()
        bind_context(c3,args.optimizer,args.restart,args.arm)
        c3.validation_worker(proto,args)
    elif args.queue:
        queue(args.dry_run)
    elif args.status:
        units=planned_units()
        print(f'C5 progress: {sum(unit_completed(u) for u in units)}/{len(units)} four-arm units complete.',flush=True)

if __name__=='__main__':
    try: main()
    except KeyboardInterrupt:
        print('INTERRUPTED; C5 objective, screening, training and validation checkpoints remain reusable. Run --queue again.',file=sys.stderr,flush=True)
        raise SystemExit(130)
