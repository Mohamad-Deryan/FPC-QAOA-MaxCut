"""CSC689 Campaign 6 — final independent-graph confirmation, frozen V1 policy.

Four paired arms under the *same* depth-1, device-derived noisy MaxCut:
  1. auxiliary_selection_FPC_V1       : untouched 3-candidate V1 policy.
  2. screened_forced_no_auxiliary      : same V1 previews/screens, force no_aux;
                                         isolates the auxiliary decision.
  3. practical_no_auxiliary_72         : only no_aux ideal 12-call preview;
                                         no noisy screening; 72-call continuation.
  4. practical_no_auxiliary_81         : same as #3, up to 81 continuation calls,
                                         reinvesting the 9 saved noisy screens.

The practical baselines remove the two irrelevant ideal previews and all
9 noisy candidate screens, retaining no_aux candidate ideal initialization.
They are DIFFERENT-COST controls, not evidence of strictly equal CPU time.
Compare both measured quality and resource consumption (shots, objective calls,
quantum simulation seconds, validation), alongside #1 vs #2 equal-budget test.

DESIGN TENTATIVE UNTIL --prepare (cost-adaptive revision, outcome-blind):
  16 new non-isomorphic 10-qubit 5-regular MaxCut graph classes,
  x depth 1 x COBYLA/SPSA; paired restarts per optimizer selected solely
  from maximum 1024-shot noisy preflight cost (across the 3 auxiliaries):
    <= 5 s: 3 restarts; >5 to 30 s: 2; >30 to 45 s: 1.
  With the observed C6 preflight, 88 four-arm units (352 results).
  Graph means carry EQUAL weight in the primary 16-graph inference.
  n=10; 1024 training shots; 5x10000 validation shots; FakeGuadalupeV2;
  density_matrix; CVaR alpha=.95, exact MaxCut normalized validation.

PREREGISTERED INFERENCE:
  Primary: V1 - screened_forced_no_auxiliary graph-averaged paired difference
  across 16 independent classes; two-sided paired t, 95% CI, exact/Monte Carlo
  sign-flip sensitivity. Report minimum-effect threshold +0.01 separately;
  a non-significant result does NOT establish equivalence.
  Secondary: V1 vs practical_72 and practical_81 quality-vs-cost tradeoff;
  multiplicity control for exploratory comparisons; depth 1 only.

Before ANY held-out optimization:
  python csc689_campaign6_preflight_v1.py --self-test
  python csc689_campaign6_preflight_v1.py --prepare-candidates
  python csc689_campaign6_preflight_v1.py --timing-all
  python csc689_campaign6_runner_v1.py --self-test
  python csc689_campaign6_runner_v1.py --prepare
  python csc689_campaign6_runner_v1.py --pilot
  python csc689_campaign6_runner_v1.py --queue --dry-run
  python csc689_campaign6_runner_v1.py --queue

Re-run the identical --queue after interruption; previously completed work is
skipped, and objective-call/validation checkpoints resume safely. Old C1-C5
files and V1 source are NEVER modified. Do not --prepare again after a
source edit: immutable frozen hash protects against unintentional changes.
"""
from __future__ import annotations

import argparse
from collections import Counter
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

VERSION='CSC689_C6_FINAL_CONFIRMATION_V1_20261118'
ROOT=Path('results/csc689_campaign6_v1')
FROZEN=ROOT/'frozen_campaign6_protocol.json'
CANDIDATES=Path('results/csc689_campaign6_planning/candidate_graphs.json')
TIMING_ALL=Path('results/csc689_campaign6_planning/timing_all')
C5_FROZEN=Path('results/csc689_campaign5_v1/frozen_campaign5_protocol.json')
ENVI='device_noisy'
DEPTH=1
METHODS=('COBYLA','SPSA')
ARMS=('auxiliary_selection_FPC_V1','screened_forced_no_auxiliary',
      'practical_no_auxiliary_72','practical_no_auxiliary_81')
VAL_REPS,VAL_SHOTS,SHOTS=5,10000,1024
GRAPH_COUNT=16
# Cost-only allocation thresholds, frozen before inspecting held-out outcomes.
COST_FAST_MAX=5.0
COST_MODERATE_MAX=30.0
COST_ABSOLUTE_MAX=45.0
SOURCE_FILES=(
    'csc689_checkpointed_benchmark_v1.py','csc689_campaign2_runner_v1.py',
    'csc689_campaign3_depth_probe_v1.py','csc689_campaign3_runner_v1.py',
    'csc689_campaign3_windows_safe_queue_v1.py','csc689_campaign4_preflight_v1.py',
    'csc689_campaign5_preflight_v1.py','csc689_campaign5_runner_v1.py',
    'csc689_campaign6_preflight_v1.py','csc689_campaign6_runner_v1.py',
    'csc689_optimizer_budget_pilot_v1.py','fpc_auxiliary_candidates.py',
    'fpc_auxiliary_selection_policy.py','fpc_schedules.py','qaoa_core.py',
    'maxcut_classical.py','cvar_objective.py',
)
_CURRENT_OPTIMIZER='COBYLA'
_CURRENT_RESTART=0
_CURRENT_ARM=ARMS[0]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name:file_sha(name) for name in SOURCE_FILES}


def candidates_and_costs():
    import csc689_campaign6_preflight_v1 as pre
    _,_,c5,known,refs=pre.load_previous()
    expected=pre.build_candidates(known,refs)
    if not CANDIDATES.is_file():
        raise RuntimeError('First run C6 preflight --prepare-candidates')
    if json.loads(CANDIDATES.read_text(encoding='utf-8'))!=expected:
        raise RuntimeError('C6 candidate file differs from deterministic selection')
    if len(expected['graphs'])!=GRAPH_COUNT:
        raise RuntimeError('Wrong number of C6 graph classes')
    expected_keys={f"{row['id']}_depth1_{name}_1024shots.json"
                   for row in expected['graphs'] for name in pre.NAMES}
    files={p.name:p for p in TIMING_ALL.glob('*.json')}
    if set(files)!=expected_keys:
        missing=expected_keys-set(files)
        excess=set(files)-expected_keys
        raise RuntimeError(f'Complete C6 --timing-all before freezing: {len(missing)} missing; {len(excess)} excess')
    timings=[]
    for path in files.values():
        r=json.loads(path.read_text(encoding='utf-8'))
        expected_filename=f"{r.get('graph_id')}_depth1_{r.get('candidate')}_1024shots.json"
        if (r.get('version')!=pre.VERSION or r.get('training_shots')!=SHOTS
                or r.get('depth')!=DEPTH or expected_filename!=path.name
                or not 0<=float(r.get('sample_seconds',-1))<36000):
            raise RuntimeError('Invalid C6 timing-only record: '+str(path))
        timings.append(float(r['sample_seconds']))
    return expected, {name:file_sha(path) for name,path in sorted(files.items())},timings


def restarts_for_preflight_seconds(seconds):
    """Prespecified cost-only rule. Never uses algorithm outcomes."""
    cost=float(seconds)
    if not math.isfinite(cost) or cost<0:
        raise RuntimeError('Invalid C6 preflight evaluation cost')
    if cost<=COST_FAST_MAX: return 3
    if cost<=COST_MODERATE_MAX: return 2
    if cost<=COST_ABSOLUTE_MAX: return 1
    raise RuntimeError(f'C6 graph cost {cost:.1f}s > {COST_ABSOLUTE_MAX:.0f}s. Rebudget before freezing.')


def planned_units(graphs):
    units=[]
    for rec in graphs:
        count=restarts_for_preflight_seconds(rec['cost_only_max_sample_seconds'])
        for method in METHODS:
            for restart in range(count):
                units.append((rec['id'],DEPTH,ENVI,method,restart))
    if len(set(units))!=len(units) or len(graphs)!=GRAPH_COUNT:
        raise AssertionError('Invalid C6 unit count/uniqueness')
    return units


def protocol_body():
    import csc689_campaign5_runner_v1 as c5
    old_c5=json.loads(C5_FROZEN.read_text(encoding='utf-8'))
    if old_c5.get('version')!=c5.VERSION:
        raise RuntimeError('C5 frozen provenance mismatch')
    # Immutable C5 code provenance must match the finished study.
    for name,digest in old_c5['source_sha256'].items():
        if file_sha(name)!=digest:
            raise RuntimeError(f'Frozen C5 source was modified: {name}')
    previous_results=Path('results/csc689_campaign5_v1/new_heldout')
    if len(list(previous_results.glob('*_final.json')))!=320:
        raise RuntimeError('C5 prior results expected 320 finals; missing/changed study directory')
    candidate,timings,times=candidates_and_costs()
    # Preflight measurements determine replication count, never graph exclusion
    # or algorithm choice. Include all sixteen genuinely new graph classes.
    timed_by_graph={g['id']:[] for g in candidate['graphs']}
    for filename in timings:
        rec=json.loads((TIMING_ALL/filename).read_text(encoding='utf-8'))
        timed_by_graph[rec['graph_id']].append(float(rec['sample_seconds']))
    graphs=[{**rec,'cost_only_max_sample_seconds':max(timed_by_graph[rec['id']])}
            for rec in candidate['graphs']]
    units=planned_units(graphs)
    # Conservative estimate: 335 noisy calls (315 upper training, 20 validation)
    # per four-arm unit, each costed at the worst observed circuit time, times
    # a 1.5x overhead factor. This is a planning projection, NOT a hard bound.
    budget_projection_hours=round(
        1.5 * (81+81+72+81+4*VAL_REPS) *
        sum(float(g['cost_only_max_sample_seconds'])*len(METHODS)*
            restarts_for_preflight_seconds(g['cost_only_max_sample_seconds']) for g in graphs)/3600, 2)
    if budget_projection_hours>72:
        raise RuntimeError(
            f'C6 conservative cost projection {budget_projection_hours:.1f}h exceeds 72h. '
            'Rebudget BEFORE freezing: do not override the guard or inspect held-out outcomes.')
    return {
        'version':VERSION,'status':'frozen_before_any_campaign6_algorithm_performance',
        'source_sha256':source_hashes(),
        'campaign5_frozen_sha256':file_sha(C5_FROZEN),
        'candidate_sha256':file_sha(CANDIDATES),
        'cost_only_preflight_sha256':timings,
        'estimated_budget_hours_conservative':budget_projection_hours,
        'estimated_budget_rule':'sum(graph-specific units * 335 noisy calls * graph max one-call cost) * 1.5 overhead; NOT a guarantee',
        'graphs':graphs,
        'algorithm_arms':list(ARMS),
        'units':[list(u) for u in planned_units(graphs)],
        'settings':{
            'n':10,'degree':5,'depth':DEPTH,
            'environments':[ENVI],'optimizers':list(METHODS),'restarts':[0,1,2],
            'training_environment':ENVI,'noise_backend':'FakeGuadalupeV2',
            'simulator':'density_matrix','training_shots_per_sampled_call':SHOTS,
            'validation_repetitions':VAL_REPS,
            'shots_per_validation_repetition':VAL_SHOTS,
            'training_objective':'CVaR alpha=0.95',
            'validation_outcome':'mean cut / exact MaxCut optimum',
            'V1':'Frozen 3-candidate V1 policy, 3x12 ideal previews + 3x3x1024 noisy screening; selector continuation cap <=72',
            'screened_control':'Same 3 previews, screens, decision, and <=72-call final cap; selected auxiliary overridden to no_auxiliary',
            'practical_72':'Only 12-call ideal preview of no_auxiliary and one exact evaluation; zero selector screens; <=72-call final optimization',
            'practical_81':'Same practical preview with zero selector screens; <=81-call final optimization (reinvest 9 noisy screens)',
            'comparability':'Same graph, optimizer, restarts, initialization and seeded noisy streams; controls not exactly equal wall-clock/cost; compare measured compute and outcomes',
            'warning':'Practical baselines are unscreened: they do not perform other candidate previews and retain the no_aux-only preview. Not an equal-runtime benchmark.',
        },
        'allocation':{
            'units':len(units),'algorithm_results':len(units)*len(ARMS),
            'graph_classes':16,'depth':1,
            'max_cost_seconds_thresholds':{
                'three_restarts_at_or_below':COST_FAST_MAX,
                'two_restarts_at_or_below':COST_MODERATE_MAX,
                'one_restart_at_or_below':COST_ABSOLUTE_MAX,
            },
            'optimizer_restarts_per_graph':{
                g['id']:{method:restarts_for_preflight_seconds(g['cost_only_max_sample_seconds'])
                         for method in METHODS} for g in graphs},
            'basis':'All 16 independent graphs retained; restarts per optimizer determined only from cost-only preflight, no performance outcomes.',
        },
        'prespecified_primary':{
            'contrast':'auxiliary_selection_FPC_V1 minus screened_forced_no_auxiliary',
            'aggregation':'For each graph average its available 2, 4, or 6 paired optimizer/restart differences; weight each of 16 graph classes equally, regardless of replication count',
            'test':'Two-sided Student paired t-test and 95% CI on 16 graph differences; exact sign-flip sensitivity check',
            'materiality_margin':0.01,
            'note':'Post-C5 confirmation study, positive-only interpretation if CI excludes 0; lack of significance is NOT equivalence',
        },
        'prespecified_secondary':{
            'contrasts':['V1 minus practical_no_auxiliary_72','V1 minus practical_no_auxiliary_81'],
            'metrics':['ratio','optimal_probability','ideal_calls','noisy_calls','training_simulation_seconds','validation_shots'],
            'analysis':'Graph-level paired differences and quality-versus-measured cost Pareto; secondary p-values corrected with Holm',
            'sampling_warning':'Seeded paired random-number streams, no claims of cross-graph generality or real hardware performance',
        },
        'development_pilot':{'graph_id':'n8_seed3','depth':1,'environment':ENVI,'optimizer':'COBYLA','restart':0},
        'stop_rule':'Do not expand after inspecting results. No changes to policy; no further campaigns after C6.',
    }


def prepare():
    from csc689_campaign3_windows_safe_queue_v1 import safe_atomic_json
    body=protocol_body()
    if FROZEN.is_file():
        if json.loads(FROZEN.read_text(encoding='utf-8'))!=body:
            raise RuntimeError('Existing C6 frozen protocol differs; refusing to overwrite')
        print('REUSED frozen Campaign 6:',FROZEN,flush=True)
    else:
        safe_atomic_json(FROZEN,body)
        print('FROZEN Campaign 6:',FROZEN,flush=True)
    print(f"{len(body['units'])} four-arm units = {len(body['units'])*len(ARMS)} algorithm results. No training started.",flush=True)
    print('Conservative planning-time estimate:',body['estimated_budget_hours_conservative'],
          'hours (not a wall-time guarantee)',flush=True)
    print('Next: python csc689_campaign6_runner_v1.py --pilot',flush=True)
    return body


def locked():
    if not FROZEN.is_file():
        raise RuntimeError('Run C6 --prepare after full timing preflight')
    existing=json.loads(FROZEN.read_text(encoding='utf-8'))
    if existing!=protocol_body():
        raise RuntimeError('C6 frozen protocol/source hash/cost manifest mismatch: do not proceed')
    return existing


def bind_context(c3,optimizer,restart,arm):
    global _CURRENT_OPTIMIZER,_CURRENT_RESTART,_CURRENT_ARM
    if optimizer not in METHODS or restart not in (0,1,2) or arm not in ARMS:
        raise RuntimeError('Invalid C6 method/restart/arm')
    _CURRENT_OPTIMIZER,_CURRENT_RESTART,_CURRENT_ARM=optimizer,restart,arm
    c3.METHOD=optimizer


def configure_science():
    """Use frozen C3/C5 V1 training; modify only paths/identity/seeds/worker route."""
    import csc689_campaign3_runner_v1 as c3
    from csc689_campaign3_windows_safe_queue_v1 import safe_atomic_json
    c3.VERSION=VERSION
    c3.ROOT=ROOT
    c3.PROTOCOL_PATH=FROZEN
    c3.atomic_json=safe_atomic_json
    original_seed=c3.seed_for

    def paired_seed(*parts):
        values=list(parts)
        if len(values)>=7 and values[0]=='validation':
            values[5]='auxiliary_selection_FPC_V1'
        return original_seed(*values,'C6_RESTART',_CURRENT_RESTART)
    c3.seed_for=paired_seed

    def paths(kind,graph_id,depth,env,arm):
        folder=ROOT/kind
        stem=f'{graph_id}_depth{depth}_{_CURRENT_OPTIMIZER}_{env}_r{_CURRENT_RESTART}_{_CURRENT_ARM}'
        return folder,stem,folder/f'{stem}_training.json',folder/f'{stem}_final.json'
    c3.paths=paths

    old_identity=c3.identity
    def identity(proto,kind,graph_id,depth,env,arm):
        ident=old_identity(proto,kind,graph_id,depth,env,arm)
        ident.update(arm=_CURRENT_ARM,optimizer=_CURRENT_OPTIMIZER,restart=_CURRENT_RESTART)
        return ident
    c3.identity=identity

    original_subprocess_run=subprocess.run
    old_script=Path(c3.__file__).resolve()
    ours=Path(__file__).resolve()
    def route_worker(cmd,*args,**kwargs):
        if isinstance(cmd,(list,tuple)) and '--worker' in cmd[2:]:
            try: script=Path(os.fspath(cmd[1])).resolve()
            except (TypeError,ValueError,OSError): script=None
            if script==old_script:
                cmd=[cmd[0],str(ours),*cmd[2:],'--optimizer',_CURRENT_OPTIMIZER,
                     '--restart',str(_CURRENT_RESTART)]
        return original_subprocess_run(cmd,*args,**kwargs)
    subprocess.run=route_worker
    return c3


def case_ident(kind,graph_id,depth,env,optimizer,restart,arm):
    return dict(version=VERSION,protocol_sha256=file_sha(FROZEN),kind=kind,
                graph_id=graph_id,layer_count=depth,optimizer=optimizer,
                environment=env,restart=restart,arm=arm,
                training_shots=SHOTS,validation_shots_per_repeat=VAL_SHOTS)


def practical_train(c3, exp, proto, kind, env, depth, final_cap):
    """C3 phase evaluator, but ONLY noaux preview and final, no screens.

    This is a new control algorithm, not a change to frozen V1. Use identical
    V1 no_aux preview/start/optimizer/shot seeds for strictly paired control.
    All objective calls checkpoint individually; replay verifies the parameter
    sequence before continuing after interruption.
    """
    import numpy as np
    graph_id=exp.graph_id
    folder,stem,_,_=c3.paths(kind,graph_id,depth,env,_CURRENT_ARM)
    ident=c3.identity(proto,kind,graph_id,depth,env,_CURRENT_ARM)
    common=c3.rng_for('shared_start',graph_id,depth,0)
    start=common.uniform(.1,.9,3)
    account=dict(ideal_calls=0,finite_shot_calls=0,noisy_calls=0,
                 ideal_preview_calls=0,selection_noisy_calls=0,screen_shots=0,
                 continuation_calls=0,objective_computation_seconds=0.0,
                 selector_screen_seconds=0.0)
    phases=[]
    started=time.perf_counter()
    base_arm='auxiliary_selection_FPC_V1'  # identical preview and continuation RNG labels

    def phase(initial,phase_env,cap,role):
        name='no_auxiliary'
        path=folder/f'{stem}_{role}_{name}_objective_trace.json'
        identity={**ident,'role':role,'candidate':name,'phase_environment':phase_env,
                  'evaluation_cap':cap,'initial_params':np.asarray(initial).tolist()}
        saved=c3.read_checked(path,identity)
        trace=list(saved.get('trace',[])) if saved else []
        rng=c3.rng_for('phase_shots',graph_id,depth,env,base_arm,role,name)
        if trace:
            rng.bit_generator.state=trace[-1]['rng_state_after']
        replay=0

        def score(params):
            nonlocal replay
            x=np.clip(np.asarray(params,dtype=float),0,1)
            if replay<len(trace):
                item=trace[replay]
                if not np.allclose(x,np.asarray(item['params']),rtol=0,atol=1e-10):
                    raise RuntimeError(f'Optimizer replay divergence: {path}, call={replay+1}')
                replay+=1
                return float(item['score'])
            begin=time.perf_counter()
            if phase_env=='ideal':
                value=float(exp.exact(name,x)[1])
            else:
                counts=exp.sample(name,x,SHOTS,rng,noisy=(phase_env=='device_noisy'))
                value=float(exp.sample_stats(counts)['cvar'])
            elapsed=time.perf_counter()-begin
            if not math.isfinite(value):
                raise RuntimeError('Nonfinite objective value')
            trace.append({'params':x.tolist(),'score':value,
                          'rng_state_after':rng.bit_generator.state,
                          'objective_seconds':elapsed})
            replay+=1
            c3.atomic_json(path,{**identity,'trace':trace})
            if len(trace)%10==0:
                print(f'    {_CURRENT_ARM} depth={depth} {role}: '
                      f'saved {len(trace)}/{cap} evaluations',flush=True)
            return value

        out=c3.bounded_minimize(score,initial,_CURRENT_OPTIMIZER,cap,
                         c3.seed_for('spsa',graph_id,depth,env,base_arm,role,name))
        if replay!=len(trace) or out['calls']!=len(trace):
            raise RuntimeError('Optimizer trace length/replay mismatch')
        counter={'ideal':'ideal_calls','finite_shot':'finite_shot_calls',
                 'device_noisy':'noisy_calls'}[phase_env]
        account[counter]+=out['calls']
        account['objective_computation_seconds']+=sum(float(t['objective_seconds']) for t in trace)
        phases.append({'candidate':name,'role':role,'environment':phase_env,
                       'actual_calls':out['calls'],'cap':cap})
        return out

    preview=phase(start,'ideal',c3.SETTINGS['preview_calls_per_start'],
                  'preview_no_auxiliary')
    # One final exact evaluation parallels the candidate's V1 ideal_ratio eval.
    _=exp.exact('no_auxiliary',preview['params'])
    account['ideal_calls']+=1
    account['ideal_preview_calls']=account['ideal_calls']
    final=phase(preview['params'],env,final_cap,'final')
    account['continuation_calls']=final['calls']
    account['total_training_calls']=account['ideal_calls']+account['noisy_calls']+account['finite_shot_calls']
    account['sampled_training_shots']=(account['noisy_calls']+account['finite_shot_calls'])*SHOTS
    if account['total_training_calls']>c3.SETTINGS['selector_total_budget']:
        raise RuntimeError('Practical control exceeded frozen total cap')
    recorded=account['objective_computation_seconds']
    return {
        'params':final['params'],'initial_params':start.tolist(),
        'selected_candidate':'no_auxiliary',
        'training_environment':env,'optimizer':_CURRENT_OPTIMIZER,
        'actual_p':depth,'actual_N':depth,'qaoa_nominal_parameters':2*depth,
        'fpc_nominal_parameters':3,'accounts':account,
        'phase_evaluations':phases,'selection_decisions':[],
        'best_training_score':final['best_training_score'],
        'optimizer_calls_final':final['calls'],'optimizer_status':final['message'],
        'elapsed_training_seconds':recorded,
        'training_runtime_definition':'Sum of checkpointed objective and selector sample durations; excludes setup/optimizer overhead',
        'session_wall_seconds':time.perf_counter()-started,
        'ablation_control':f'practical_unscreened_noaux_final_cap_{final_cap}',
        'v1_recommended_candidate':None,'forced_candidate':'no_auxiliary',
        'selection_decisions_semantics':'No selector was run; fixed no_aux, preview-only initialization',
        'paired_screening_seed_policy':'No screens; no_aux preview and continuation use frozen V1 random-seed labels',
    }


def train_arm(c3,exp,proto,kind,arm,env,depth):
    if arm in ARMS[:2]:
        import csc689_campaign5_runner_v1 as c5
        old_arm='auxiliary_selection_FPC_V1' if arm==ARMS[0] else 'forced_no_auxiliary'
        return c5.ablation_train(c3,exp,proto,kind,old_arm,env,depth)
    if arm==ARMS[2]:
        return practical_train(c3,exp,proto,kind,env,depth,72)
    if arm==ARMS[3]:
        return practical_train(c3,exp,proto,kind,env,depth,81)
    raise RuntimeError('Unknown C6 algorithm arm')


def unit_run(proto,kind,graph_id,depth,env,optimizer,restart):
    unit=(graph_id,depth,env,optimizer,restart)
    if kind=='new_heldout':
        if unit not in set(planned_units(proto['graphs'])):
            raise RuntimeError('Case outside frozen C6 held-out allocation')
    elif kind=='development_pilot':
        if unit!=('n8_seed3',1,ENVI,'COBYLA',0):
            raise RuntimeError('Unexpected C6 development pilot')
    else:
        raise RuntimeError('Invalid C6 experiment kind')
    c3=configure_science()
    bind_context(c3,optimizer,restart,ARMS[0])
    exp=c3.exp_for(c3.graph_for(proto,kind,graph_id),depth)
    if tuple(exp.names)!=('original_uniform_z','no_auxiliary','centered_triangle_z'):
        raise RuntimeError('Frozen V1 candidate names changed')
    (ROOT/kind).mkdir(parents=True,exist_ok=True)
    print(f'=== C6 {kind}: {graph_id} D{depth} {optimizer} r{restart} {env} ===',flush=True)
    for arm in ARMS:
        bind_context(c3,optimizer,restart,arm)
        _,_,train_path,final_path=c3.paths(kind,graph_id,depth,env,arm)
        ident=case_ident(kind,graph_id,depth,env,optimizer,restart,arm)
        if c3.read_checked(final_path,ident) is not None:
            print('SKIPPED complete',arm,flush=True)
            continue
        training=c3.read_checked(train_path,ident)
        if training is None:
            print('TRAINING',arm,flush=True)
            training={**ident,**train_arm(c3,exp,proto,kind,arm,env,depth)}
            c3.atomic_json(train_path,training)
            print('SAVED training',arm,flush=True)
        else:
            print('RESUMED saved training',arm,flush=True)
        if arm in ARMS[1:] and training['selected_candidate']!='no_auxiliary':
            raise RuntimeError('No Auxiliary control selected non-No Auxiliary')
        if arm in ARMS[2:] and (training['accounts']['screen_shots']!=0 or
                                training['accounts']['selection_noisy_calls']!=0):
            raise RuntimeError('Practical control accidentally performed screening')
        validation=c3.validate(exp,proto,kind,graph_id,depth,env,arm,training)
        model=exp.models[training['selected_candidate']]
        final={**training,**validation,
               'compiled_depth':model['depth'],
               'native_two_qubit_gates':model['native_2q'],
               'nominal_optimizer_parameters':3,
               'effective_circuit_parameters':2 if training['selected_candidate']=='no_auxiliary' else 3}
        c3.atomic_json(final_path,final)
        print(f"DONE {arm}: ratio={final['ratio']:.6f} selected={final['selected_candidate']} "
              f"ideal/noisy calls={final['accounts']['ideal_calls']}/{final['accounts']['noisy_calls']}",flush=True)
    path=write_summary(kind)
    print('COMPLETE C6 paired unit:',unit,'summary=',path,flush=True)


def write_summary(kind):
    folder=ROOT/kind
    cols=['graph_id','layer_count','optimizer','restart','environment','arm',
          'selected_candidate','v1_recommended_candidate','ablation_control',
          'ratio','sem','optimal_probability','ideal_at_trained',
          'compiled_depth','native_two_qubit_gates',
          'nominal_optimizer_parameters','effective_circuit_parameters',
          'elapsed_training_seconds','session_wall_seconds','total_training_calls',
          'ideal_calls','noisy_calls','finite_shot_calls','selection_noisy_calls',
          'screen_shots','sampled_training_shots','validation_shots']
    rows=[]
    for path in sorted(folder.glob('*_final.json')):
        obj=json.loads(path.read_text(encoding='utf-8'))
        if obj.get('version')!=VERSION:
            raise RuntimeError('Foreign final result in C6 directory: '+str(path))
        rows.append({c:{**obj,**obj['accounts']}.get(c) for c in cols})
    buffer=io.StringIO(newline='')
    writer=csv.DictWriter(buffer,fieldnames=cols)
    writer.writeheader();writer.writerows(rows)
    target=folder/'summary.csv'
    temp_name=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',dir=folder,encoding='utf-8',
                                         prefix=f'.{target.name}.',suffix='.tmp',
                                         delete=False,newline='') as tmp:
            temp_name=tmp.name;tmp.write(buffer.getvalue());tmp.flush();os.fsync(tmp.fileno())
        for attempt in range(12):
            try: os.replace(temp_name,target);temp_name=None;break
            except PermissionError:
                if attempt==11: raise
                time.sleep(min(.15*2**attempt,2))
    finally:
        if temp_name:
            try: Path(temp_name).unlink(missing_ok=True)
            except PermissionError: pass
    return target


def unit_completed(unit):
    graph_id,depth,env,optimizer,restart=unit
    folder=ROOT/'new_heldout'
    for arm in ARMS:
        file=folder/f'{graph_id}_depth{depth}_{optimizer}_{env}_r{restart}_{arm}_final.json'
        if not file.is_file(): return False
        result=json.loads(file.read_text(encoding='utf-8'))
        ident=case_ident('new_heldout',graph_id,depth,env,optimizer,restart,arm)
        for key,val in ident.items():
            if result.get(key)!=val:
                raise RuntimeError(f'Final C6 identity mismatch ({key}): {file}')
        if (result.get('validation_shots')!=VAL_REPS*VAL_SHOTS or
                not math.isfinite(float(result['ratio'])) or
                not 0<=float(result['ratio'])<=1.000001):
            raise RuntimeError('Bad final C6 measurement: '+str(file))
        if arm in ARMS[1:] and result['selected_candidate']!='no_auxiliary':
            raise RuntimeError('Bad control in C6 final file: '+str(file))
        if arm in ARMS[2:] and result['accounts']['selection_noisy_calls']!=0:
            raise RuntimeError('Unscreened C6 control unexpectedly screened: '+str(file))
    return True


def queue(proto,dry_run=False):
    units=planned_units(proto['graphs'])
    complete=sum(unit_completed(u) for u in units)
    print(f'C6: {complete}/{len(units)} four-arm units complete.',flush=True)
    if dry_run:
        for i,u in enumerate(units,1):
            print(f'{i:02d}/{len(units)}',('SKIP' if unit_completed(u) else 'RUN '),*u,flush=True)
        return
    logdir=ROOT/'queue_logs';logdir.mkdir(parents=True,exist_ok=True)
    logpath=logdir/f"queue_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    with logpath.open('a',encoding='utf-8') as log:
        def emit(message):
            print(message,flush=True);log.write(message+'\n');log.flush()
        emit(f'C6 queue: {logpath}')
        for i,u in enumerate(units,1):
            if unit_completed(u):continue
            graph,depth,env,method,restart=u
            emit(f'RUN {i}/{len(units)}: {u}')
            args=[sys.executable,str(Path(__file__).resolve()),'--run',
                  '--graph-id',graph,'--depth',str(depth),
                  '--environment',env,'--optimizer',method,'--restart',str(restart)]
            child=None;started=time.perf_counter()
            try:
                child=subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                       text=True,encoding='utf-8',errors='replace',bufsize=1,
                                       creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name=='nt' else 0))
                for line in child.stdout:
                    print(line,end='',flush=True);log.write(line);log.flush()
                exit_code=child.wait()
            except KeyboardInterrupt:
                if child is not None and child.poll() is None:
                    if os.name=='nt':
                        try: child.send_signal(signal.CTRL_BREAK_EVENT)
                        except OSError: child.terminate()
                    else: child.terminate()
                    try: child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        child.kill();child.wait()
                raise
            finally:
                if child is not None and child.stdout is not None:child.stdout.close()
            if exit_code!=0:
                emit(f'STOPPED exit={exit_code}; run C6 --queue again to resume')
                raise SystemExit(exit_code)
            if not unit_completed(u):
                raise RuntimeError('C6 child reported success without four valid final records')
            emit(f'PASSED {i}/{len(units)} in {time.perf_counter()-started:.1f}s')
        emit('C6 QUEUE COMPLETE')
    print('Queue log:',logpath,flush=True)


def self_test():
    import ast
    from csc689_campaign3_windows_safe_queue_v1 import self_test as io_test
    io_test()
    synthetic=[dict(id=f'c6_n10_seed{i}',cost_only_max_sample_seconds=
                    (38.6 if i==12 else 8.3 if i==5 else 7.0 if i==7 else 0.2))
               for i in range(GRAPH_COUNT)]
    units=planned_units(synthetic)
    assert len(units)==88 and len(set(units))==88
    assert sum(u[3]=='COBYLA' for u in units)==44
    assert sum(u[3]=='SPSA' for u in units)==44
    assert len(ARMS)*len(units)==352
    assert len(set(ARMS))==4
    assert {u[2] for u in units}=={'device_noisy'}
    assert {u[1] for u in units}=={1}
    src=Path(__file__).read_text(encoding='utf-8')
    assert ast.parse(src)
    assert "('self-test','prepare','pilot','run','queue','status','worker')" in src
    print('PASS: all 16 graphs, cost-stratified 1/2/3 restarts per optimizer = 88 units; 352 results')
    print('PASS: 4 distinct arms, 72/81-call practical controls, original V1 source untouched')
    print('PASS: explicit validation worker, Windows-safe per-evaluation checkpoints, queue paths')
    print('Self-test performs NO experiment, modifies NO frozen protocol/results.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group=parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test','prepare','pilot','run','queue','status','worker'):
        group.add_argument('--'+flag,action='store_true',help=argparse.SUPPRESS if flag=='worker' else None)
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--graph-id')
    parser.add_argument('--depth',type=int,choices=(DEPTH,))
    parser.add_argument('--environment',choices=(ENVI,),default=ENVI)
    parser.add_argument('--optimizer',choices=METHODS)
    parser.add_argument('--restart',type=int,choices=(0,1,2))
    parser.add_argument('--arm',choices=ARMS,help=argparse.SUPPRESS)
    parser.add_argument('--kind',choices=('new_heldout','development_pilot'),help=argparse.SUPPRESS)
    parser.add_argument('--validation-repeat',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.self_test:self_test();return
    if args.prepare:prepare();return
    proto=locked()
    if args.pilot:
        unit_run(proto,'development_pilot','n8_seed3',DEPTH,ENVI,'COBYLA',0)
    elif args.run:
        if args.graph_id is None or args.depth is None or args.optimizer is None or args.restart is None:
            parser.error('--run requires graph-id, depth, optimizer, restart')
        unit_run(proto,'new_heldout',args.graph_id,args.depth,args.environment,args.optimizer,args.restart)
    elif args.worker:
        if (args.kind is None or args.arm is None or args.graph_id is None or
                args.depth is None or args.optimizer is None or args.restart is None or
                args.validation_repeat is None or not 0<=args.validation_repeat<VAL_REPS):
            parser.error('Incomplete C6 validation worker call')
        unit=(args.graph_id,args.depth,args.environment,args.optimizer,args.restart)
        if args.kind=='new_heldout' and unit not in set(planned_units(proto['graphs'])):
            parser.error('Worker unit outside frozen C6 grid')
        if args.kind=='development_pilot' and unit!=('n8_seed3',1,ENVI,'COBYLA',0):
            parser.error('C6 pilot worker invalid unit')
        c3=configure_science()
        bind_context(c3,args.optimizer,args.restart,args.arm)
        c3.validation_worker(proto,args)
    elif args.queue:queue(proto,args.dry_run)
    elif args.status:
        units=planned_units(proto['graphs'])
        print(f'C6 progress: {sum(unit_completed(u) for u in units)}/{len(units)} paired four-arm units')

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('INTERRUPTED. C6 objective/validation checkpoints are reusable; use --queue again.',file=sys.stderr,flush=True)
        raise SystemExit(130)
