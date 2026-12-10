"""CSC689: frozen-V1 four-arm, four-optimizer, three-environment INTEGRATION SMOKE.

DEV ONLY. Does not create held-out results and does not modify Campaign 1.

Commands:
  python csc689_cross_env_integration_smoke_v1.py --quick
  python csc689_cross_env_integration_smoke_v1.py --three-env-smoke

CRUCIAL PROTOCOL DISTINCTION:
V1's auxiliary SELECTION is ALWAYS performed via its original ideal previews
and device-derived-noisy screening, including when the requested continuation
and validation environment is ideal or finite-shot noiseless. This preserves
its frozen noise-aware decision rule. Therefore "ideal V1" is a *mixed-
environment training strategy* (noisy selection, ideal continuation), not a
pure ideal-environment algorithm. All cross-environment costs are recorded.

This script tests INTEGRATION and budgets, not final comparisons. We do not
claim matched *total* objective calls across fundamentally different pipelines.
"""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from qiskit_aer import AerSimulator

import csc689_checkpointed_benchmark_v1 as original
from csc689_optimizer_budget_pilot_v1 import bounded_minimize

VERSION = "CSC689_CROSS_ENV_INTEGRATION_SMOKE_V1"
ROOT = Path("results/csc689_cross_env_integration_smoke_v1")
ARMS = original.ARMS
METHODS = ("COBYLA", "SPSA", "Nelder-Mead", "Powell")
ENVS = ("ideal", "finite_shot", "device_noisy")

MODES = {
    "quick": dict(graph="n8_seed3", environments=("ideal",), methods=("COBYLA",),
                  restarts=1, base_calls=12, preview_calls=8, screen_repeats=1,
                  continuation_calls=8, training_shots=256, val_repeats=2, val_shots=512),
    "three_env_smoke": dict(graph="n8_seed3", environments=ENVS, methods=METHODS,
                            restarts=1, base_calls=12, preview_calls=8, screen_repeats=1,
                            continuation_calls=8, training_shots=256, val_repeats=2, val_shots=512),
}


def seed_for(*parts):
    data = "|".join(map(str, (VERSION, *parts))).encode()
    return 10_000 + int.from_bytes(hashlib.sha256(data).digest()[:8], "big") % 2_000_000_000


def write_json(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def read_existing(path, identity):
    row = json.loads(path.read_text(encoding="utf-8"))
    for key, value in identity.items():
        if row.get(key) != value:
            raise RuntimeError(f"Checkpoint mismatch ({key}) in {path}")
    return row


def seeded_rng(*parts):
    return np.random.default_rng(seed_for(*parts))


def score_objective(exp, name, environment, shots, rng):
    def evaluate(x):
        if environment == "ideal":
            return exp.exact(name, x)[1]
        counts = exp.sample(name, x, shots, rng, noisy=environment == "device_noisy")
        return exp.sample_stats(counts)["cvar"]
    return evaluate


def optimize(exp, name, x0, method, environment, calls, shots, *seed_parts):
    rng = seeded_rng(*seed_parts, "shots")
    return bounded_minimize(
        score_objective(exp, name, environment, shots, rng),
        x0, method, calls, seed_for(*seed_parts, "spsa"),
    )


def select_training(exp, arm, method, env, restart, cfg):
    graph_id = cfg["graph"]
    # Shared initial parameters across all environments, optimizers and FPC arms.
    initrng = seeded_rng(graph_id, restart, "shared_init")
    fpc_start = initrng.uniform(.1, .9, 3)
    qaoa_start = initrng.uniform(.1, .9, 4)
    preview_calls, screening_reps, noisy_shots = (
        cfg["preview_calls"], cfg["screen_repeats"], cfg["training_shots"]
    )
    account = dict(ideal_calls=0, finite_shot_calls=0, noisy_calls=0,
                   ideal_preview_calls=0, selection_noisy_calls=0,
                   screen_shots=0, optimizer_training_calls=0)
    selection = None
    selection_details = []
    t0 = time.perf_counter()
    label = (graph_id, restart, method, env, arm)

    def phase(name, start, environment, calls, role):
        result = optimize(exp, name, start, method, environment,
                          calls, noisy_shots, *label, role, name)
        account[{"ideal":"ideal_calls", "finite_shot":"finite_shot_calls",
                 "device_noisy":"noisy_calls"}[environment]] += result["calls"]
        return result

    if arm == "standard_QAOA_p2":
        selected = "QAOA_p2"
        result = phase(selected, qaoa_start, env, cfg["base_calls"], "final")
    elif arm == "original_FPC_noisy_only":
        selected = "original_uniform_z"
        result = phase(selected, fpc_start, env, cfg["base_calls"], "final")
    elif arm == "original_FPC_hybrid_preview":
        selected = "original_uniform_z"
        previews = []
        for j in range(3):
            start = fpc_start if j == 0 else seeded_rng(*label, "preview_start", j).uniform(.1,.9,3)
            p = phase(selected, start, "ideal", preview_calls, f"preview{j}")
            # Exact post-preview ranking is a separate objective evaluation.
            account["ideal_calls"] += 1
            previews.append((float(exp.exact(selected, p["params"])[1]), p["params"]))
        account["ideal_preview_calls"] = account["ideal_calls"]
        best = max(previews, key=lambda entry: entry[0])[1]
        result = phase(selected, best, env, cfg["base_calls"], "final")
    elif arm == "auxiliary_selection_FPC_V1":
        preview_results = {}
        evidence = []
        for name in exp.names:
            p = phase(name, fpc_start, "ideal", preview_calls, "preview")
            preview_results[name] = p["params"]
            account["ideal_calls"] += 1
            ideal_ratio, _ = exp.exact(name, p["params"])
            counts = Counter()
            screen_rng = seeded_rng(*label, "frozen_noisy_screen", name)
            for _ in range(screening_reps):
                counts.update(exp.sample(name, p["params"], noisy_shots,
                                         screen_rng, noisy=True))
            screen = exp.sample_stats(counts)
            account["noisy_calls"] += screening_reps
            account["selection_noisy_calls"] += screening_reps
            account["screen_shots"] += screening_reps*noisy_shots
            model = exp.models[name]
            evidence.append(original.CandidateEvidence(
                name=name, ideal_ratio=ideal_ratio, noisy_ratio=screen["ratio"],
                noisy_sem=screen["sem"], two_qubit_gates=model["native_2q"],
                compiled_depth=model["depth"],
                trainable_parameters=2 if name == "no_auxiliary" else 3,
                screen_evaluations=preview_calls + 1 + screening_reps,
                screen_shots=screening_reps*noisy_shots,
            ))
        account["ideal_preview_calls"] = account["ideal_calls"]
        # Same frozen decision function, with the development smoke budget.
        # Full V1 original used total budget 120, preview 12, screen 3, continuation 72.
        decision = original.select_auxiliary(evidence, objective_budget=100)
        selected = decision["selected"]
        selection = selected
        selection_details = decision["decisions"]
        continuation = min(cfg["continuation_calls"], decision["remaining_evaluations"])
        result = phase(selected, preview_results[selected], env, continuation, "final")
    else:
        raise ValueError(arm)

    account["optimizer_training_calls"] = result["calls"]
    account["training_noisy_shots"] = account["noisy_calls"] * noisy_shots
    account["training_finite_shots"] = account["finite_shot_calls"] * noisy_shots
    account["total_calls"] = account["ideal_calls"] + account["finite_shot_calls"] + account["noisy_calls"]
    return dict(params=result["params"], selected_candidate=selected,
                best_training_score=result["best_training_score"],
                actual_optimizer_calls=result["calls"], accounts=account,
                selection=selection, policy_details=selection_details,
                elapsed_training_seconds=time.perf_counter()-t0,
                training_environment=env,
                method=method,
                **dict(preview_sourced=(arm in ("original_FPC_hybrid_preview", "auxiliary_selection_FPC_V1"))))


def validate(exp, result, mode, key, cfg, folder, identity):
    candidate = result["selected_candidate"]
    params = np.asarray(result["params"], dtype=float)
    env = result["training_environment"]
    ideal_ratio, _ = exp.exact(candidate, params)
    if env == "ideal":
        return dict(ratio=ideal_ratio, sem=0.0, validation_shots=0,
                    ideal_at_trained=ideal_ratio, optimal_probability=None)
    combined = Counter()
    for index in range(cfg["val_repeats"]):
        path = folder / f"{key}_validation_rep{index+1}.json"
        rep_ident = {**identity, "validation_repeat":index+1}
        if path.exists():
            row = read_existing(path, rep_ident)
            if row["params"] != result["params"]:
                raise RuntimeError("Validation checkpoint parameter mismatch")
            counts = row["counts"]
            print(f"  SKIPPED validation rep {index+1}", flush=True)
        else:
            rng = seeded_rng(mode, key, "validation", index)
            counts = exp.sample(candidate, params, cfg["val_shots"], rng,
                                noisy=env == "device_noisy")
            write_json(path, {**rep_ident, "params":result["params"], "counts":counts})
            print(f"  SAVED validation rep {index+1}", flush=True)
        if sum(counts.values()) != cfg["val_shots"]:
            raise RuntimeError("Wrong validation shot count")
        combined.update(counts)
    stats = exp.sample_stats(combined)
    return dict(ratio=stats["ratio"], sem=stats["sem"],
                validation_shots=cfg["val_repeats"]*cfg["val_shots"],
                ideal_at_trained=ideal_ratio, optimal_probability=stats["popt"])


def run(mode):
    cfg = MODES[mode]
    original_config = original.read_config()
    raw = original.MANIFEST.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    dev = {g["id"]:g for g in original_config["development_graphs"]}
    hold = {g["id"] for g in original_config["held_out_graphs"]}
    if cfg["graph"] not in dev or cfg["graph"] in hold:
        raise RuntimeError("Refusing to run on a non-development graph")
    exp = original.Experiment(dev[cfg["graph"]], original_config, smoke=True)
    # Consistent density-matrix simulator, same device-derived noise model.
    exp.noisy_sim = AerSimulator.from_backend(
        exp.backend, method="density_matrix", max_parallel_threads=4,
        max_parallel_shots=1, max_parallel_experiments=1)
    exp.ideal_sim = AerSimulator(method="density_matrix", max_parallel_threads=4,
                                 max_parallel_shots=1, max_parallel_experiments=1)
    folder = ROOT / mode
    folder.mkdir(parents=True, exist_ok=True)
    exp.shots = cfg["training_shots"]
    print(f"=== CSC689 cross-environment {mode.upper()}: DEVELOPMENT ONLY ===", flush=True)
    print("Frozen V1 always uses DEVICE-NOISY selection screening in all environments.",flush=True)
    print("Ideal/finite-shot V1 includes extra device-noisy screening cost.",flush=True)
    print(f"Graph={cfg['graph']} candidates={exp.names}", flush=True)
    print(f"Optimizers={cfg['methods']}; envs={cfg['environments']}; four arms",flush=True)
    print("Integration smoke budgets are REDUCED, not final benchmark budgets.",flush=True)
    rows=[]
    for env in cfg["environments"]:
        for restart in range(cfg["restarts"]):
            for method in cfg["methods"]:
                for arm in ARMS:
                    key=f"{cfg['graph']}_{env}_r{restart}_{method}_{arm}"
                    path=folder / f"{key}.json"
                    ident=dict(version=VERSION, manifest_sha256=sha, mode=mode,
                               graph_id=cfg["graph"], optimizer=method, environment=env,
                               restart=restart, arm=arm, training_shots=cfg["training_shots"])
                    if path.exists():
                        row=read_existing(path, ident)
                        print(f"SKIPPED {key}",flush=True)
                        rows.append(row)
                        continue
                    print(f"RUNNING {key}",flush=True)
                    train_path=folder/f"{key}_training.json"
                    if train_path.exists():
                        train=read_existing(train_path, ident)
                        print("  SKIPPED saved training checkpoint",flush=True)
                    else:
                        train=select_training(exp,arm,method,env,restart,cfg)
                        write_json(train_path,{**ident,**train})
                        print("  SAVED training checkpoint",flush=True)
                    outcome=validate(exp,train,mode,key,cfg,folder,ident)
                    model=exp.models[train["selected_candidate"]]
                    row={**ident,**train,**outcome, "native_2q":model["native_2q"],
                         "compiled_depth":model["depth"],
                         "num_optimizer_variables":4 if arm == "standard_QAOA_p2" else 3,
                         "effective_variables":2 if train["selected_candidate"]=="no_auxiliary" else
                                               4 if arm=="standard_QAOA_p2" else 3}
                    write_json(path,row)
                    rows.append(row)
                    a=row["accounts"]
                    print(f"  ratio={row['ratio']:.6f}; selected={row['selected_candidate']}; "
                          f"calls ideal/finite/noisy={a['ideal_calls']}/{a['finite_shot_calls']}/{a['noisy_calls']}",
                          flush=True)
    summary=folder/"summary.csv"
    columns=["graph_id","environment","restart","optimizer","arm","selected_candidate",
             "ratio","sem","ideal_at_trained","actual_optimizer_calls","native_2q",
             "compiled_depth","num_optimizer_variables","effective_variables",
             "total_calls","ideal_calls","finite_shot_calls","noisy_calls","training_noisy_shots",
             "training_finite_shots","validation_shots","elapsed_training_seconds"]
    with summary.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for row in rows:
            acc=row["accounts"]
            flat={**row,**acc}
            writer.writerow({c:flat.get(c) for c in columns})
    print(f"COMPLETE {len(rows)} development cases. Saved {summary}",flush=True)
    print("No held-out performance evidence, no policy re-tuning.",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quick",action="store_true")
    group.add_argument("--three-env-smoke",action="store_true")
    args=parser.parse_args()
    run("quick" if args.quick else "three_env_smoke")

if __name__=="__main__":
    main()
