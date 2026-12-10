"""Read-only Campaign 1/2 integrity audit and paired MPS-vs-density-matrix diagnostic.

Run from CSC689-QAOA-Research project root:
    python csc689_campaign12_audit_v1.py --static
    python csc689_campaign12_audit_v1.py --paired-quick
    python csc689_campaign12_audit_v1.py --paired-full

--static checks all 84 C1 checkpoints in results.zip (or C1 checkpoint folder)
and all 96 C2 final checkpoints plus 50k-shot validation raw counts, source hashes,
protocol identity, and cost accounting. It does NOT run quantum simulations.

--paired-quick checks 4 PREDECLARED frozen-parameter C1/C2 circuits at 8 qubits,
with 2x2048 shots per method. --paired-full checks 16 PREDECLARED C1/C2
circuits at 8/10 qubits, 5x2048 shots per method. Each native Aer call is run
in a new process to isolate a possible MPS crash. Jobs are checkpointed and
never overwrite original experiment data. No training, tuning, or changes to
Campaign 1, Campaign 2, the frozen policy, or source files.

A statistically compatible pair does not mathematically prove simulator
identity or justify pooling differently designed campaigns.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path
from zipfile import ZipFile

ROOT = Path('results/csc689_campaign12_audit_v1')
C2 = Path('results/csc689_campaign2_v1')
C2_FROZEN = C2 / 'frozen_protocol_and_graphs.json'
C1_ZIP = Path('results.zip')
C1_DIRECTORY = Path('results/csc689_heldout_checkpoints_v1')
C1_MANIFEST = Path('results/csc689_benchmark_manifest_v1.json')
ARMS = ('standard_QAOA_p2', 'original_FPC_noisy_only',
        'original_FPC_hybrid_preview', 'auxiliary_selection_FPC_V1')
SIM_METHODS = ('matrix_product_state', 'density_matrix')
QUICK_CASES = tuple((campaign, n, arm) for campaign in ('c1', 'c2') for n in (8,)
                    for arm in ('standard_QAOA_p2', 'auxiliary_selection_FPC_V1'))
FULL_CASES = tuple((campaign, n, arm) for campaign in ('c1', 'c2') for n in (8, 10)
                   for arm in ARMS)
# A ±0.01 approximation-ratio equivalence margin is an explicitly chosen
# practical diagnostic threshold; 90% CI inside this band is stronger than
# merely failing to detect a difference, but is not a universal guarantee.
EQUIVALENCE_MARGIN = .01


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding='utf-8')
    temp.replace(path)


def load_c1():
    """Return archived manifest and C1 per-arm checkpoints (without touching originals)."""
    if C1_ZIP.exists():
        with ZipFile(C1_ZIP) as z:
            names = z.namelist()
            cfgname = next((s for s in names if s.endswith('csc689_benchmark_manifest_v1.json')), None)
            if cfgname is None:
                raise RuntimeError('results.zip lacks original C1 manifest')
            raw_manifest = z.read(cfgname)
            paths = [s for s in names if 'csc689_heldout_checkpoints_v1/' in s and s.endswith('.json')]
            rows = [json.loads(z.read(s)) for s in paths]
    else:
        if not C1_MANIFEST.exists() or not C1_DIRECTORY.is_dir():
            raise FileNotFoundError('Need results.zip or the original C1 manifest and checkpoint folder')
        raw_manifest = C1_MANIFEST.read_bytes()
        rows = [load_json(p) for p in C1_DIRECTORY.glob('*.json')]
    return json.loads(raw_manifest), sha(raw_manifest), rows


def load_c2():
    if not C2_FROZEN.is_file():
        raise FileNotFoundError('Frozen Campaign 2 file not found: ' + str(C2_FROZEN))
    proto = load_json(C2_FROZEN)
    if proto.get('status') != 'locked_before_campaign2_test':
        raise RuntimeError('Unexpected C2 frozen protocol status')
    return proto


def c1_checkpoint_index(rows, manifest_sha, manifest):
    idx = {}
    for r in rows:
        ident = (r['graph_id'], r['restart'], r['arm'])
        if ident in idx:
            raise RuntimeError('C1 duplicate result: ' + repr(ident))
        if r.get('manifest_sha256') != manifest_sha or r.get('smoke_only') is not False:
            raise RuntimeError('C1 manifest/protocol mismatch: ' + repr(ident))
        if r.get('protocol_id') != 'CSC689_AUX_FPC_V1':
            raise RuntimeError('C1 original protocol changed: ' + repr(ident))
        if not (0 <= float(r['noisy_ratio']) <= 1):
            raise RuntimeError('C1 ratio out of range: ' + repr(ident))
        if r['validation_shots'] != 50000:
            raise RuntimeError('C1 validation count incorrect: ' + repr(ident))
        if r['training_noisy_shots'] != 1024 * r['noisy_calls']:
            raise RuntimeError('C1 shot accounting incorrect: ' + repr(ident))
        if r['screen_shots'] != 1024 * r['screen_noisy_calls']:
            raise RuntimeError('C1 screening accounting incorrect: ' + repr(ident))
        if r['ideal_calls'] + r['noisy_calls'] > 120:
            raise RuntimeError('C1 total evaluation budget exceeded: ' + repr(ident))
        if r['arm'] not in ARMS:
            raise RuntimeError('Unknown C1 arm: ' + repr(ident))
        params = ast.literal_eval(r['parameters'])
        if len(params) != (4 if r['arm'] == ARMS[0] else 3):
            raise RuntimeError('C1 optimizer vector length wrong: ' + repr(ident))
        if not all(math.isfinite(v) and -1e-9 <= v <= 1 + 1e-9 for v in params):
            raise RuntimeError('C1 optimizer vector out of bounds: ' + repr(ident))
        idx[ident] = r
    graphs = [g['id'] for g in manifest['held_out_graphs']]
    expected = {(g, restart, arm) for g in graphs for restart in range(3) for arm in ARMS}
    if set(idx) != expected or len(idx) != 84:
        missing = expected - set(idx)
        extra = set(idx) - expected
        raise RuntimeError(f'C1 incomplete: n={len(idx)}, missing={list(missing)[:3]}, extra={list(extra)[:3]}')
    return idx


def cut_value(edges, bits):
    # Qiskit get_counts strings have qubit 0 at the RIGHT, i.e. bit index q.
    v = int(str(bits).replace(' ', ''), 2)
    return sum(((v >> int(u)) & 1) != ((v >> int(w)) & 1) for u, w in edges)


def independent_sample_stats(counts, record):
    total = sum(counts.values())
    if total <= 0:
        raise RuntimeError('Empty counts')
    optimum = int(record['maxcut_optimum'])
    values = [(cut_value(record['edges'], bits) / optimum, int(count))
              for bits, count in counts.items()]
    mean = sum(v * c for v, c in values) / total
    second = sum(v * v * c for v, c in values) / total
    sem = math.sqrt(max(0, second - mean * mean) / total)
    popt = sum(c for v, c in values if math.isclose(v, 1.0)) / total
    return mean, sem, popt


def c2_finals_audit(proto, original_manifest_sha):
    if proto.get('original_manifest_sha256') != original_manifest_sha:
        raise RuntimeError('C2 original manifest does not match archived C1 manifest')
    if proto.get('arms') != list(ARMS):
        raise RuntimeError('C2 arm names differ from C1')
    # Check all files that existed at protocol freeze against their hashes.
    for filename, expected in proto['source_sha256'].items():
        p = Path(filename)
        if not p.is_file() or sha(p.read_bytes()) != expected:
            raise RuntimeError(f'C2 source hash differs from frozen protocol: {filename}')
    settings = proto['settings']
    if settings.get('simulator_method') != 'density_matrix':
        raise RuntimeError('C2 simulator must be density_matrix')
    records = {r['id']:r for r in proto['new_test_graphs']}
    out = C2 / 'new_heldout'
    idx = {}
    for path in out.glob('*_final.json'):
        r = load_json(path)
        ident = (r['graph_id'], r['restart'], r['optimizer'], r['environment'], r['arm'])
        if ident in idx:
            raise RuntimeError('C2 duplicate final: ' + repr(ident))
        fixed = {'version':proto['version'], 'original_manifest_sha256':original_manifest_sha,
                 'graph_id':r['graph_id'], 'restart':r['restart'], 'optimizer':r['optimizer'],
                 'environment':r['environment'], 'arm':r['arm'], 'kind':'new_heldout',
                 'settings':settings, 'simulator_method':'density_matrix'}
        for key, value in fixed.items():
            if r.get(key) != value:
                raise RuntimeError(f'C2 identity mismatch: {key}: {path.name}')
        if ident[0] not in records or ident[4] not in ARMS:
            raise RuntimeError('Unexpected C2 graph or arm')
        if r['selected_candidate'] == 'QAOA_p2' and ident[4] != 'standard_QAOA_p2':
            raise RuntimeError('Invalid C2 candidate')
        if len(r['params']) != (4 if ident[4] == 'standard_QAOA_p2' else 3):
            raise RuntimeError('C2 invalid parameter dimension')
        if not all(math.isfinite(float(x)) and 0 <= x <= 1 for x in r['params']):
            raise RuntimeError('C2 parameters out of bounds')
        acct = r['accounts']
        total_calls = sum(acct[k] for k in ('ideal_calls','finite_shot_calls','noisy_calls'))
        if acct['total_training_calls'] != total_calls or total_calls > settings['selector_total_budget']:
            raise RuntimeError('C2 call accounting invalid: '+path.name)
        if acct['sampled_training_shots'] != settings['training_shots_per_sampled_call'] * (acct['finite_shot_calls'] + acct['noisy_calls']):
            raise RuntimeError('C2 shot accounting invalid: '+path.name)
        if acct['screen_shots'] != settings['training_shots_per_sampled_call'] * acct['selection_noisy_calls']:
            raise RuntimeError('C2 selector shot accounting invalid: '+path.name)
        if ident[4] != 'auxiliary_selection_FPC_V1' and acct['selection_noisy_calls'] != 0:
            raise RuntimeError('Selector cost on non-V1 arm')
        if ident[4] == 'auxiliary_selection_FPC_V1' and acct['selection_noisy_calls'] <= 0:
            raise RuntimeError('Missing V1 noise selection')
        phase_calls = sum(p['actual_calls'] for p in r['phase_evaluations'])
        extra_exact = 3 if ident[4] == 'original_FPC_hybrid_preview' else (
            len(r['phase_evaluations']) - 1 if ident[4] == 'auxiliary_selection_FPC_V1' else 0)
        # V1 has one preview per candidate + one final optimizer phase.
        if phase_calls + extra_exact + acct['selection_noisy_calls'] != total_calls:
            raise RuntimeError('C2 phase and total evaluations do not reconcile: '+path.name)
        sampled = ident[3] != 'ideal'
        expected_shots = settings['validation_repeats'] * settings['validation_shots_per_repeat'] if sampled else 0
        if r['validation_shots'] != expected_shots:
            raise RuntimeError('C2 validation total is wrong: '+path.name)
        if not 0 <= r['ratio'] <= 1 or not math.isfinite(r['ratio']) or r['sem'] < 0:
            raise RuntimeError('C2 ratio/sem invalid: '+path.name)
        if sampled:
            all_counts = Counter()
            for rep in range(settings['validation_repeats']):
                stem = path.name.removesuffix('_final.json')
                rep_path = out / f'{stem}_validation_repeat{rep+1}.json'
                if not rep_path.exists():
                    raise RuntimeError('C2 validation repetition missing: '+str(rep_path))
                data = load_json(rep_path)
                if data.get('params') != r['params'] or data.get('validation_repeat') != rep:
                    raise RuntimeError('C2 validation parameters/repetition mismatch: '+str(rep_path))
                if data.get('settings') != settings or data.get('simulator_method') != 'density_matrix':
                    raise RuntimeError('C2 validation protocol mismatch: '+str(rep_path))
                counts = data['counts']
                if sum(counts.values()) != settings['validation_shots_per_repeat']:
                    raise RuntimeError('C2 validation shot count wrong: '+str(rep_path))
                all_counts.update(counts)
            mean, sem, popt = independent_sample_stats(all_counts, records[ident[0]])
            for key, independent in (('ratio',mean),('sem',sem),('optimal_probability',popt)):
                if not math.isclose(r[key], independent, rel_tol=0, abs_tol=2e-9):
                    raise RuntimeError(f'C2 independent {key} mismatch: {path.name}; {r[key]} vs {independent}')
        else:
            if r['sem'] != 0 or not math.isclose(r['ratio'],r['ideal_at_trained'],rel_tol=0, abs_tol=2e-12):
                raise RuntimeError('Ideal C2 ratio inconsistent: '+path.name)
        idx[ident] = r
    expected = {(g,0,m,e,a) for g in records for m in proto['methods']
                for e in proto['environments'] for a in proto['arms']}
    if set(idx) != expected or len(idx) != 96:
        raise RuntimeError(f'C2 result coverage incomplete: have {len(idx)}, expected 96; missing {list(expected-set(idx))[:3]}')
    return idx


def static_audit(verbose=True):
    manifest, manifest_sha, c1rows = load_c1()
    c1idx = c1_checkpoint_index(c1rows, manifest_sha, manifest)
    proto = load_c2()
    c2idx = c2_finals_audit(proto, manifest_sha)
    report = {'status':'PASS', 'c1_checkpoints':len(c1idx), 'c1_units':len(c1idx)//4,
              'c2_checkpoints':len(c2idx), 'c2_units':len(c2idx)//4,
              'c1_simulator':'matrix_product_state (one documented DM recovered validation repetition)',
              'c2_simulator':'density_matrix',
              'c1_manifest_sha256':manifest_sha,
              'c2_frozen_version':proto['version'],
              'c2_independent_sampled_validation':'recomputed from all saved repetition counts',
              'warning':'C1/C2 use different graphs and optimization/budget procedures; do not pool raw performance as if matched.'}
    path = ROOT / 'static_integrity_report.json'
    write_json(path, report)
    if verbose:
        print(f'PASS C1: {len(c1idx)}/84 archived checkpoints, manifest and shot accounting')
        print(f'PASS C2: {len(c2idx)}/96 final checkpoints; all sampled ratios, SEMs and optimal probabilities independently recomputed')
        print('IMPORTANT: C1/C2 optimizer and graph differences remain confounders.')
        print('Saved audit report:', path)
    return manifest, c1idx, proto, c2idx


def case_identity(campaign, n, arm):
    if campaign == 'c1':
        return dict(campaign=campaign, graph_id='n8_seed8' if n==8 else 'n10_seed0',
                    restart=0, arm=arm)
    return dict(campaign=campaign, graph_id='c2_n8_seed50519' if n==8 else 'c2_n10_seed60000',
                restart=0, optimizer='COBYLA', environment='device_noisy', arm=arm)


def retrieve_case(manifest, c1idx, proto, c2idx, key):
    camp, gid, arm = key['campaign'], key['graph_id'], key['arm']
    if camp == 'c1':
        rec = next(r for r in manifest['held_out_graphs'] if r['id'] == gid)
        saved = c1idx[(gid,0,arm)]
        params = ast.literal_eval(saved['parameters'])
    else:
        rec = next(r for r in proto['new_test_graphs'] if r['id'] == gid)
        saved = c2idx[(gid,0,'COBYLA','device_noisy',arm)]
        params = saved['params']
    return rec, saved['selected_candidate'], params


def make_seed(*items):
    payload = json.dumps(['CSC689_C12_SIM_AUDIT_V1',*items], sort_keys=True).encode()
    return 10000 + int.from_bytes(hashlib.sha256(payload).digest()[:8],'big') % 2000000000


def paired_path(mode, key, method, rep):
    stem = f"{key['campaign']}_{key['graph_id']}_r0_{key['arm']}_{method}_rep{rep+1}.json"
    return ROOT / f'paired_{mode}' / stem


def worker(mode, key, method, rep, shots):
    import numpy as np
    from qiskit_aer import AerSimulator
    import csc689_checkpointed_benchmark_v1 as base
    # Each worker re-reads frozen saved trained parameters. It NEVER retrains.
    manifest, c1idx, proto, c2idx = static_audit(verbose=False)
    rec, selected, params = retrieve_case(manifest,c1idx,proto,c2idx,key)
    exp = base.Experiment(rec,manifest,smoke=True)
    if selected not in exp.models:
        raise RuntimeError('Selected circuit unavailable; check source configuration')
    model = exp.models[selected]
    qc = model['compiled'].assign_parameters(model['bind'](np.asarray(params,float),model['compiled']))
    sim = AerSimulator.from_backend(exp.backend,method=method,
        max_parallel_threads=1,max_parallel_shots=1,max_parallel_experiments=1)
    seed = make_seed(mode,key,method,rep,shots)
    t0=time.perf_counter()
    result = sim.run(qc,shots=shots,seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError('Aer failed: '+str(result.status))
    counts={str(k):int(v) for k,v in result.get_counts().items()}
    if sum(counts.values())!=shots:
        raise RuntimeError('Paired test wrong shot count')
    versions={}
    for package in ('qiskit','qiskit-aer','qiskit-ibm-runtime'):
        try: versions[package]=metadata.version(package)
        except metadata.PackageNotFoundError: versions[package]='unknown'
    row = dict(case=key,candidate=selected,params=list(map(float,params)),method=method,
               shots=shots,rep=rep,seed=seed,compiled_depth=model['depth'],
               two_qubit_gates=model['native_2q'],counts=counts,versions=versions,
               seconds=time.perf_counter()-t0)
    path=paired_path(mode,key,method,rep)
    if path.exists():
        raise FileExistsError('Will never overwrite a paired-method checkpoint: '+str(path))
    write_json(path,row)
    print(f' SAVED {path.name}; {row["seconds"]:.1f}s',flush=True)


def aggregate_pair(mode, key, reps, shots, rec):
    totals={}
    results={}
    for method in SIM_METHODS:
        c=Counter()
        for rep in range(reps):
            item=load_json(paired_path(mode,key,method,rep))
            if item['case']!=key or item['method']!=method or item['shots']!=shots or item['rep']!=rep:
                raise RuntimeError('Invalid method repetition checkpoint')
            c.update(item['counts'])
        totals[method]=c
        results[method]=independent_sample_stats(c,rec)
    m, d = results[SIM_METHODS[0]], results[SIM_METHODS[1]]
    delta=d[0]-m[0]
    combined=math.hypot(m[1],d[1])
    z=abs(delta)/combined if combined else (0 if delta==0 else float('inf'))
    ci_low=delta-1.645*combined
    ci_high=delta+1.645*combined
    return {'campaign':key['campaign'],'graph_id':key['graph_id'],'arm':key['arm'],
            'shots_per_method':shots*reps,'mps_ratio':m[0],'dm_ratio':d[0],
            'dm_minus_mps':delta,'combined_sem':combined,'abs_z':z,
            'ci90_lower':ci_low,'ci90_upper':ci_high,
            'within_0.01_equivalence_margin':ci_low > -EQUIVALENCE_MARGIN and ci_high < EQUIVALENCE_MARGIN,
            'large_z_warning':z>3, 'mps_popt':m[2], 'dm_popt':d[2]}


def paired(mode):
    manifest,c1idx,proto,c2idx=static_audit()
    cases,reps,shots=(QUICK_CASES,2,2048) if mode=='quick' else (FULL_CASES,5,2048)
    results=[]
    for i,(camp,n,arm) in enumerate(cases,1):
        key=case_identity(camp,n,arm)
        rec,candidate,params=retrieve_case(manifest,c1idx,proto,c2idx,key)
        print(f'CASE {i}/{len(cases)} {key["campaign"]}/{key["graph_id"]}/{arm} fixed={candidate}',flush=True)
        for method in SIM_METHODS:
            for rep in range(reps):
                path=paired_path(mode,key,method,rep)
                if path.exists():
                    saved=load_json(path)
                    if saved['params']!=list(map(float,params)) or saved['candidate']!=candidate or saved['seed']!=make_seed(mode,key,method,rep,shots):
                        raise RuntimeError('Saved paired case does not match the fixed parameters')
                    if sum(saved['counts'].values())!=shots:
                        raise RuntimeError('Saved paired shot count wrong')
                    print(f' SKIP saved {method} rep{rep+1}',flush=True)
                    continue
                cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',
                     '--mode',mode,'--campaign',camp,'--n',str(n),'--arm',arm,
                     '--method',method,'--rep',str(rep),'--shots',str(shots)]
                proc=subprocess.run(cmd,check=False)
                if proc.returncode:
                    raise RuntimeError(f'Simulator worker failed ({proc.returncode}) on {key} / {method} rep{rep+1}; safe to rerun after investigating. Do not modify original results.')
        result=aggregate_pair(mode,key,reps,shots,rec)
        results.append(result)
        print(f' MPS={result["mps_ratio"]:.6f}, DM={result["dm_ratio"]:.6f}, '
              f'diff={result["dm_minus_mps"]:+.6f}, |z|={result["abs_z"]:.2f}, '
              f'90%CI in ±0.01={result["within_0.01_equivalence_margin"]}',flush=True)
    folder=ROOT/f'paired_{mode}'
    out=folder/'summary.csv'
    with out.open('w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(results[0]))
        writer.writeheader();writer.writerows(results)
    flagged=sum(r['large_z_warning'] for r in results)
    equiv=sum(r['within_0.01_equivalence_margin'] for r in results)
    print(f'COMPLETE: {len(results)} method pairs, {flagged} with |z|>3, '
          f'{equiv} with 90% CI entirely inside ±0.01.',flush=True)
    print(f'Diagnostic saved: {out}',flush=True)
    print('Do NOT change V1 or pool different campaign designs based on this diagnostic alone.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--static',action='store_true')
    group.add_argument('--paired-quick',action='store_true')
    group.add_argument('--paired-full',action='store_true')
    group.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--mode',choices=('quick','full'),help=argparse.SUPPRESS)
    parser.add_argument('--campaign',choices=('c1','c2'),help=argparse.SUPPRESS)
    parser.add_argument('--n',type=int,choices=(8,10),help=argparse.SUPPRESS)
    parser.add_argument('--arm',choices=ARMS,help=argparse.SUPPRESS)
    parser.add_argument('--method',choices=SIM_METHODS,help=argparse.SUPPRESS)
    parser.add_argument('--rep',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--shots',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.static: static_audit()
    elif args.paired_quick: paired('quick')
    elif args.paired_full: paired('full')
    else:
        if None in (args.mode,args.campaign,args.n,args.arm,args.method,args.rep,args.shots):
            parser.error('Incomplete worker arguments')
        key=case_identity(args.campaign,args.n,args.arm)
        worker(args.mode,key,args.method,args.rep,args.shots)


if __name__=='__main__':
    main()
