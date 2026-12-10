"""CSC689 Campaign 2: frozen V1, cross-environment, four-optimizer benchmark.

REQUIRES the existing CSC689 project modules and original frozen manifest.
Commands:
    python csc689_campaign2_runner_v1.py --prepare
    python csc689_campaign2_runner_v1.py --pilot
    python csc689_campaign2_runner_v1.py --run --graph-id ID_PRINTED_BY_PREPARE --optimizer COBYLA --environment device_noisy --restart 0

--prepare: freeze NEW nonisomorphic 8/10-qubit test graphs and protocol BEFORE testing.
--pilot: full-budget four-arm run on DEVELOPMENT graph n8_seed3; NOT research evidence.
--run: one four-arm tuple on a new frozen test graph, independently checkpointed.

Retains V1 selection: ideal previews, device-noisy screening in ALL environments.
Ideal or finite-shot V1 is MIXED-environment training and must be labeled so.
The evaluation uses exact ideal values or independent sampled mean cut, while
training maximizes CVaR(0.95). Training / preview / screening / validation costs
are separately recorded. QAOA & FPC have different pipeline costs by design.

Do not tune policy, optimizer hyperparameters or the new test-set selection after
looking at Campaign 2 results. All older Campaign 1 data remain untouched.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from itertools import product
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

import csc689_checkpointed_benchmark_v1 as base
from csc689_optimizer_budget_pilot_v1 import bounded_minimize
import fpc_auxiliary_selection_policy as selection_policy

VERSION = "CSC689_C2_FROZEN_V1_N2_20261110"
ROOT = Path("results/csc689_campaign2_v1")
FROZEN = ROOT / "frozen_protocol_and_graphs.json"
METHODS = ("COBYLA", "SPSA", "Nelder-Mead", "Powell")
ENVS = ("ideal", "finite_shot", "device_noisy")
ARMS = base.ARMS
CONFIG = dict(
    fpc_N=2, qaoa_p=2, T=4.0, cvar_alpha=0.95,
    baseline_final_calls=81, hybrid_ideal_starts=3,
    preview_calls_per_start=12, selector_screen_repetitions=3,
    selector_continuation_calls=72, selector_total_budget=120,
    training_shots_per_sampled_call=1024,
    validation_repeats=5, validation_shots_per_repeat=10000,
    simulator_method="density_matrix", compiler_level=2, compiler_seed=2027,
    backend="FakeGuadalupeV2",
)
SOURCE_FILES = (
    "csc689_checkpointed_benchmark_v1.py",
    "csc689_optimizer_budget_pilot_v1.py",
    "fpc_auxiliary_selection_policy.py",
    "fpc_auxiliary_candidates.py",
    "fpc_schedules.py",
    "qaoa_core.py",
    "maxcut_classical.py",
    "cvar_objective.py",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_fingerprints():
    result = {}
    for filename in SOURCE_FILES:
        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"Required source file missing: {filename}")
        result[filename] = digest(path.read_bytes())
    return result


def seed_for(*parts):
    label = "|".join(map(str, (VERSION, *parts))).encode("utf-8")
    return 100_000 + int.from_bytes(hashlib.sha256(label).digest()[:8], "big") % 2_000_000_000


def rng_for(*parts):
    return np.random.default_rng(seed_for(*parts))


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, sort_keys=True, indent=2), encoding="utf-8")
    temp.replace(path)


def checked(path, expected):
    if not path.exists():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if row.get(key) != value:
            raise RuntimeError(f"Checkpoint mismatch for {key}: {path}")
    return row


def check_frozen_settings(manifest):
    assert manifest["protocol_id"] == "CSC689_AUX_FPC_V1"
    assert manifest["status"] == "frozen_for_evaluation"
    assert manifest["algorithm"]["fpc_N"] == CONFIG["fpc_N"]
    assert manifest["algorithm"]["fpc_T"] == CONFIG["T"]
    assert manifest["algorithm"]["cvar_alpha"] == CONFIG["cvar_alpha"]
    assert manifest["simulation"]["backend"] == CONFIG["backend"]
    assert manifest["simulation"]["compiler_level"] == CONFIG["compiler_level"]
    assert manifest["simulation"]["compiler_seed"] == CONFIG["compiler_seed"]
    assert manifest["budget_caps"]["total_calls"] == CONFIG["selector_total_budget"]
    assert manifest["budget_caps"]["selector_noisy_continuation_max"] == CONFIG["selector_continuation_calls"]
    assert manifest["comparators"] == list(ARMS)
    keys = {
        "min_gain":"MIN_GAIN", "confidence_z":"CONFIDENCE_Z",
        "max_2q_ratio":"MAX_2Q_RATIO", "max_depth_ratio":"MAX_DEPTH_RATIO",
        "noise_drop_weight":"NOISE_DROP_WEIGHT", "resource_weight":"RESOURCE_WEIGHT",
    }
    for manifest_key, code_key in keys.items():
        assert manifest["algorithm"]["policy_thresholds"][manifest_key] == getattr(selection_policy, code_key), code_key


def make_graphs(manifest):
    # Deterministically take the FIRST graph whose isomorphism class is unseen.
    # No filtering by optimum, triangle counts, difficulty, or performance.
    old = manifest["development_graphs"] + manifest["held_out_graphs"]
    existing = {n: [] for n in (8, 10)}
    for rec in old:
        if rec["n"] in existing:
            g = nx.Graph()
            g.add_nodes_from(range(rec["n"]))
            g.add_edges_from(rec["edges"])
            existing[rec["n"]].append(g)
    result = []
    for n, start_seed in ((8, 50000), (10, 60000)):
        for s in range(start_seed, start_seed + 1000):
            graph = nx.random_regular_graph(d=n//2, n=n, seed=s)
            if any(nx.is_isomorphic(graph, prior) for prior in existing[n]):
                continue
            edges = [list(e) for e in sorted(tuple(sorted(edge)) for edge in graph.edges())]
            optimum = max(sum(bits[u] != bits[v] for u,v in edges)
                          for bits in product((0,1), repeat=n))
            result.append(dict(id=f"c2_n{n}_seed{s}", n=n, seed=s, degree=n//2,
                               edges=edges, maxcut_optimum=optimum))
            existing[n].append(graph)
            break
        else:
            raise RuntimeError(f"Cannot find a fresh nonisomorphic n={n} graph")
    # n=6,k=3 has only two nonisomorphic simple graphs, already in DEVELOPMENT;
    # therefore it cannot supply a third distinct isomorphism class.
    return result


def prepare():
    raw = base.MANIFEST.read_bytes()
    manifest = base.read_config()
    check_frozen_settings(manifest)
    protocol = {
        "version": VERSION, "status": "locked_before_campaign2_test",
        "original_manifest_sha256": digest(raw),
        "source_sha256": file_fingerprints(),
        "settings": CONFIG, "methods": list(METHODS), "environments":list(ENVS),
        "arms":list(ARMS), "new_test_graphs":make_graphs(manifest),
        "pilot_development_graph": "n8_seed3",
        "notice": "New held-out graphs selected by first-nonisomorphic deterministic rule; no performance tuning permitted",
    }
    if FROZEN.exists():
        if json.loads(FROZEN.read_text(encoding="utf-8")) != protocol:
            raise RuntimeError("Frozen protocol differs. Do not overwrite; investigate changes first.")
    else:
        atomic_json(FROZEN, protocol)
    print("Protocol frozen:", FROZEN)
    print("New graphs:", ", ".join(rec["id"] for rec in protocol["new_test_graphs"]))
    print("Depth fixed N=2 / p=2; 4 optimizers x 3 environments; one restart per --run")
    print("C1 held-out results and original V1 selector remain unchanged.")
    return protocol


def load_locked():
    if not FROZEN.exists():
        raise RuntimeError("First run: python csc689_campaign2_runner_v1.py --prepare")
    proto = json.loads(FROZEN.read_text(encoding="utf-8"))
    if proto["version"] != VERSION or proto["settings"] != CONFIG or proto["arms"] != list(ARMS):
        raise RuntimeError("Frozen protocol definition changed")
    if digest(base.MANIFEST.read_bytes()) != proto["original_manifest_sha256"]:
        raise RuntimeError("Original manifest changed since freezing")
    if file_fingerprints() != proto["source_sha256"]:
        raise RuntimeError("Source module changed since freezing: investigate instead of silently continuing")
    check_frozen_settings(base.read_config())
    return proto


def experiment(record, manifest):
    exp = base.Experiment(record, manifest, smoke=True)
    exp.shots = CONFIG["training_shots_per_sampled_call"]
    exp.noisy_sim = AerSimulator.from_backend(exp.backend, method="density_matrix",
        max_parallel_threads=4, max_parallel_shots=1, max_parallel_experiments=1)
    exp.ideal_sim = AerSimulator(method="density_matrix", max_parallel_threads=4,
        max_parallel_shots=1, max_parallel_experiments=1)
    assert exp.N == 2 and exp.P == 2 and exp.T == 4.0 and exp.alpha == .95
    return exp


def objective(exp, name, environment, rng):
    def score(params):
        if environment == "ideal":
            return exp.exact(name, params)[1]
        counts = exp.sample(name, params, CONFIG["training_shots_per_sampled_call"], rng,
                            noisy=environment == "device_noisy")
        return exp.sample_stats(counts)["cvar"]
    return score


def train(exp, arm, method, environment, restart):
    graph_id = exp.graph_id
    # Shared initialization independent of optimizer and environment.
    common = rng_for("shared_start", graph_id, restart)
    fpc_start = common.uniform(.1, .9, 3)
    qaoa_start = common.uniform(.1, .9, 4)
    account = dict(ideal_calls=0, finite_shot_calls=0, noisy_calls=0,
                   ideal_preview_calls=0, selection_noisy_calls=0, screen_shots=0,
                   continuation_calls=0)
    evaluations = []
    def phase(candidate, x0, phase_env, cap, role):
        rng = rng_for("train_shots", graph_id, restart, method, environment, arm, role, candidate)
        result = bounded_minimize(objective(exp,candidate,phase_env,rng), x0, method, cap,
              seed_for("spsa",graph_id,restart,method,environment,arm,role,candidate))
        key={"ideal":"ideal_calls","finite_shot":"finite_shot_calls","device_noisy":"noisy_calls"}[phase_env]
        account[key] += result["calls"]
        evaluations.append(dict(role=role, candidate=candidate, environment=phase_env,
                                actual_calls=result["calls"], cap=cap))
        return result
    started = time.perf_counter()
    if arm == "standard_QAOA_p2":
        selected="QAOA_p2"
        result=phase(selected,qaoa_start,environment,CONFIG["baseline_final_calls"],"final")
        decisions=[]
    elif arm == "original_FPC_noisy_only":
        selected="original_uniform_z"
        result=phase(selected,fpc_start,environment,CONFIG["baseline_final_calls"],"final")
        decisions=[]
    elif arm == "original_FPC_hybrid_preview":
        selected="original_uniform_z"
        previews=[]
        for j in range(CONFIG["hybrid_ideal_starts"]):
            start=fpc_start if j == 0 else rng_for("hybrid_start",graph_id,restart,method,environment,j).uniform(.1,.9,3)
            preview=phase(selected,start,"ideal",CONFIG["preview_calls_per_start"],f"preview{j}")
            exact_cv=exp.exact(selected,preview["params"])[1]
            account["ideal_calls"]+=1
            previews.append((exact_cv,preview["params"]))
        account["ideal_preview_calls"]=account["ideal_calls"]
        result=phase(selected,max(previews,key=lambda x:x[0])[1],environment,CONFIG["baseline_final_calls"],"final")
        decisions=[]
    elif arm == "auxiliary_selection_FPC_V1":
        preview_params={}
        evidence=[]
        for candidate in exp.names:
            preview=phase(candidate,fpc_start,"ideal",CONFIG["preview_calls_per_start"],f"preview_{candidate}")
            preview_params[candidate]=preview["params"]
            ideal_ratio,_=exp.exact(candidate,preview["params"])
            account["ideal_calls"]+=1
            screen_counts=Counter()
            shots=CONFIG["training_shots_per_sampled_call"]
            rng=rng_for("screen",graph_id,restart,method,environment,arm,candidate)
            for _ in range(CONFIG["selector_screen_repetitions"]):
                screen_counts.update(exp.sample(candidate,preview["params"],shots,rng,noisy=True))
            stats=exp.sample_stats(screen_counts)
            account["noisy_calls"]+=CONFIG["selector_screen_repetitions"]
            account["selection_noisy_calls"]+=CONFIG["selector_screen_repetitions"]
            account["screen_shots"]+=shots*CONFIG["selector_screen_repetitions"]
            model=exp.models[candidate]
            evidence.append(base.CandidateEvidence(
                name=candidate,ideal_ratio=ideal_ratio,noisy_ratio=stats["ratio"],
                noisy_sem=stats["sem"],two_qubit_gates=model["native_2q"],
                compiled_depth=model["depth"],
                trainable_parameters=2 if candidate=="no_auxiliary" else 3,
                screen_evaluations=preview["calls"]+1+CONFIG["selector_screen_repetitions"],
                screen_shots=shots*CONFIG["selector_screen_repetitions"],
            ))
        account["ideal_preview_calls"]=account["ideal_calls"]
        choice=base.select_auxiliary(evidence,objective_budget=CONFIG["selector_total_budget"])
        selected=choice["selected"]
        decisions=choice["decisions"]
        cap=min(CONFIG["selector_continuation_calls"],choice["remaining_evaluations"])
        result=phase(selected,preview_params[selected],environment,cap,"final")
    else:
        raise ValueError(arm)
    account["continuation_calls"]=result["calls"]
    account["total_training_calls"]=account["ideal_calls"]+account["finite_shot_calls"]+account["noisy_calls"]
    account["sampled_training_shots"]=(account["finite_shot_calls"]+account["noisy_calls"])*CONFIG["training_shots_per_sampled_call"]
    assert account["total_training_calls"] <= CONFIG["selector_total_budget"]
    return dict(params=result["params"],initial_params=(qaoa_start if selected=="QAOA_p2" else fpc_start).tolist(),
                selected_candidate=selected,training_environment=environment,optimizer=method,
                accounts=account,phase_evaluations=evaluations,selection_decisions=decisions,
                best_training_score=result["best_training_score"],
                optimizer_calls_final=result["calls"],optimizer_status=result["message"],
                elapsed_training_seconds=time.perf_counter()-started)


def identity(proto, graph_id, method, env, restart, arm, kind):
    return dict(version=VERSION, original_manifest_sha256=proto["original_manifest_sha256"],
                graph_id=graph_id, optimizer=method, environment=env, restart=restart,
                arm=arm, kind=kind, settings=CONFIG, simulator_method="density_matrix")


def work_paths(graph_id, method, env, restart, arm, kind):
    folder=ROOT/kind
    stem=f"{graph_id}_r{restart}_{method}_{env}_{arm}"
    return folder, stem, folder/f"{stem}_training.json",folder/f"{stem}_final.json"


def validate_one_worker(proto, args):
    graph_id, method, env, restart, arm, kind, rep = (
        args.graph_id, args.optimizer, args.environment, args.restart,
        args.arm, args.kind, args.validation_repeat
    )
    folder,stem,train_file,_=work_paths(graph_id,method,env,restart,arm,kind)
    train_id=identity(proto,graph_id,method,env,restart,arm,kind)
    saved=checked(train_file,train_id)
    if saved is None:
        raise FileNotFoundError(train_file)
    manifest=base.read_config()
    records={r["id"]:r for r in proto["new_test_graphs"]}
    records.update({r["id"]:r for r in manifest["development_graphs"]})
    exp=experiment(records[graph_id],manifest)
    candidate=saved["selected_candidate"]
    params=np.asarray(saved["params"],dtype=float)
    rep_file=folder/f"{stem}_validation_repeat{rep+1}.json"
    rep_id={**train_id,"validation_repeat":rep,"validation_shots":CONFIG["validation_shots_per_repeat"]}
    previous=checked(rep_file,rep_id)
    if previous is not None:
        if sum(previous["counts"].values()) != CONFIG["validation_shots_per_repeat"]:
            raise RuntimeError("Saved validation count mismatch")
        print(f"SKIPPED saved validation repeat {rep+1}",flush=True)
        return
    rng=rng_for("validation",kind,graph_id,restart,method,env,arm,rep)
    counts=exp.sample(candidate,params,CONFIG["validation_shots_per_repeat"],rng,
                      noisy=(env=="device_noisy"))
    if sum(counts.values()) != CONFIG["validation_shots_per_repeat"]:
        raise RuntimeError("Wrong shot count")
    atomic_json(rep_file,{**rep_id,"params":saved["params"],"counts":{str(k):int(v) for k,v in counts.items()}})
    print(f"SAVED validation repeat {rep+1}",flush=True)


def validate_parent(exp,proto, graph_id,method,env,restart,arm,kind,train):
    candidate=train["selected_candidate"]
    params=np.asarray(train["params"],dtype=float)
    ideal_ratio,_=exp.exact(candidate,params)
    probs=Statevector.from_instruction(exp.make_numeric(candidate,params)).probabilities()
    popt=float(np.sum(probs[np.isclose(exp.scores,exp.optimum)]))
    if env=="ideal":
        return dict(ratio=ideal_ratio,sem=0.0,optimal_probability=popt,
                    ideal_at_trained=ideal_ratio,validation_shots=0)
    folder,stem,_,_=work_paths(graph_id,method,env,restart,arm,kind)
    combined=Counter()
    ident=identity(proto,graph_id,method,env,restart,arm,kind)
    for rep in range(CONFIG["validation_repeats"]):
        rep_file=folder/f"{stem}_validation_repeat{rep+1}.json"
        rep_id={**ident,"validation_repeat":rep,"validation_shots":CONFIG["validation_shots_per_repeat"]}
        if not rep_file.exists():
            command=[sys.executable,str(Path(__file__).resolve()),"--worker", "--graph-id",graph_id,
                     "--optimizer",method,"--environment",env,"--restart",str(restart),
                     "--arm",arm,"--kind",kind,"--validation-repeat",str(rep)]
            completed=subprocess.run(command,check=False)
            if completed.returncode!=0:
                raise RuntimeError(f"Validation subprocess failed (exit={completed.returncode}) at repeat {rep+1}. Previously saved checkpoints are safe.")
        data=checked(rep_file,rep_id)
        if data is None or data["params"]!=train["params"] or sum(data["counts"].values())!=CONFIG["validation_shots_per_repeat"]:
            raise RuntimeError("Invalid validation checkpoint")
        combined.update(data["counts"])
    stats=exp.sample_stats(combined)
    return dict(ratio=stats["ratio"],sem=stats["sem"],optimal_probability=stats["popt"],
                ideal_at_trained=ideal_ratio,
                validation_shots=CONFIG["validation_repeats"]*CONFIG["validation_shots_per_repeat"])


def run_one(proto,kind,graph_id,method,env,restart):
    manifest=base.read_config()
    records=({r["id"]:r for r in manifest["development_graphs"]} if kind=="development_pilot"
             else {r["id"]:r for r in proto["new_test_graphs"]})
    if graph_id not in records:
        raise ValueError("Graph not permitted for this mode: "+graph_id)
    exp=experiment(records[graph_id],manifest)
    folder=ROOT/kind
    folder.mkdir(parents=True,exist_ok=True)
    print(f"=== {kind} | {graph_id}, restart={restart}, optimizer={method}, env={env} ===",flush=True)
    print("NOTE: V1 always has DEVICE-NOISY screening; includes additional cost under ideal/finite-shot.",flush=True)
    rows=[]
    for arm in ARMS:
        _,stem,train_file,final_file=work_paths(graph_id,method,env,restart,arm,kind)
        ident=identity(proto,graph_id,method,env,restart,arm,kind)
        prior=checked(final_file,ident)
        if prior is not None:
            print("SKIPPED completed",arm,flush=True)
            rows.append(prior)
            continue
        training=checked(train_file,ident)
        if training is None:
            print("TRAINING",arm,flush=True)
            training={**ident,**train(exp,arm,method,env,restart)}
            atomic_json(train_file,training)
            print("SAVED training",arm,flush=True)
        else:
            print("SKIPPED saved training",arm,flush=True)
        quality=validate_parent(exp,proto,graph_id,method,env,restart,arm,kind,training)
        model=exp.models[training["selected_candidate"]]
        result={**training,**quality,"native_two_qubit_gates":model["native_2q"],
                "compiled_depth":model["depth"],
                "nominal_optimizer_parameters":4 if arm=="standard_QAOA_p2" else 3,
                "effective_circuit_parameters": 4 if arm=="standard_QAOA_p2" else
                                               2 if training["selected_candidate"]=="no_auxiliary" else 3}
        atomic_json(final_file,result)
        rows.append(result)
        print(f"DONE {arm}: ratio={result['ratio']:.6f}, ideal/finite/noisy calls="
              f"{result['accounts']['ideal_calls']}/{result['accounts']['finite_shot_calls']}/{result['accounts']['noisy_calls']}",flush=True)
    # Summary for ALL completed results, not merely this unit (safe after restart).
    fields=["graph_id","restart","optimizer","environment","arm","selected_candidate","ratio","sem",
            "optimal_probability","ideal_at_trained","compiled_depth","native_two_qubit_gates",
            "nominal_optimizer_parameters","effective_circuit_parameters","elapsed_training_seconds",
            "total_training_calls","ideal_calls","finite_shot_calls","noisy_calls","sampled_training_shots",
            "screen_shots","validation_shots"]
    all_rows=[]
    for final in sorted(folder.glob("*_final.json")):
        row=json.loads(final.read_text(encoding="utf-8"))
        flat={**row,**row["accounts"],"arm":row["arm"]}
        all_rows.append({k:flat.get(k) for k in fields})
    with (folder/"summary.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    print("COMPLETE four-arm unit. Summary:",folder/"summary.csv",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare",action="store_true")
    modes.add_argument("--pilot",action="store_true")
    modes.add_argument("--run",action="store_true")
    modes.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--graph-id")
    parser.add_argument("--optimizer",choices=METHODS)
    parser.add_argument("--environment",choices=ENVS)
    parser.add_argument("--restart",type=int,default=0)
    parser.add_argument("--arm",choices=ARMS,help=argparse.SUPPRESS)
    parser.add_argument("--kind",choices=("development_pilot","new_heldout"),help=argparse.SUPPRESS)
    parser.add_argument("--validation-repeat",type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.prepare:
        prepare()
        return
    proto=load_locked()
    if args.worker:
        if not (args.graph_id and args.optimizer and args.environment and args.arm and args.kind and
                args.validation_repeat is not None and 0<=args.validation_repeat<CONFIG["validation_repeats"]):
            parser.error("Incomplete validation worker identity")
        validate_one_worker(proto,args)
        return
    if args.pilot:
        run_one(proto,"development_pilot","n8_seed3","COBYLA","device_noisy",0)
        return
    if not (args.graph_id and args.optimizer and args.environment):
        parser.error("--run requires --graph-id, --optimizer, and --environment")
    if args.restart not in (0,1):
        parser.error("Only prespecified restarts 0 and 1 are permitted")
    run_one(proto,"new_heldout",args.graph_id,args.optimizer,args.environment,args.restart)


if __name__ == "__main__":
    main()
