"""CSC689 optimizer-budget PILOT, development-only, no changes to Campaign 1.

Purpose: check four optimizer implementations under the same hard evaluation cap
before integrating the frozen V1 selection policy into a new multi-environment
protocol. Uses TWO baseline algorithms only: Standard QAOA p=2 and original FPC
N=2, T=4.0. It DOES NOT claim to evaluate the proposed V1 selector.

Commands:
  python csc689_optimizer_budget_pilot_v1.py --quick
  python csc689_optimizer_budget_pilot_v1.py --three-env

Requires the same project files / environment as csc689_checkpointed_benchmark_v1.py.
All graph IDs must come from the frozen manifest's DEVELOPMENT graph list.
Training maximizes upper-tail CVaR(alpha=0.95); independent evaluation reports
MEAN expected-cut/MaxCut-optimum, not noisy training CVaR. Optimizer coordinates
are normalized [0,1], as in Campaign 1. No V1 policy or prior results modified.
"""

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

VERSION = "CSC689_OPTIMIZER_BUDGET_PILOT_V1"
ROOT = Path("results/csc689_optimizer_budget_pilot_v1")
METHODS = ("COBYLA", "SPSA", "Nelder-Mead", "Powell")
ARMS = ("standard_QAOA_p2", "original_FPC_noisy_only")
ENVIRONMENTS = ("ideal", "finite_shot", "device_noisy")
MANIFEST = Path("results/csc689_benchmark_manifest_v1.json")
MODES = {
    "quick": dict(graph_id="n6_seed0", environments=("ideal",),
                  restarts=1, calls=24, training_shots=256,
                  validation_repeats=2, validation_shots=512),
    "three_env": dict(graph_id="n6_seed0", environments=ENVIRONMENTS,
                      restarts=1, calls=32, training_shots=256,
                      validation_repeats=2, validation_shots=512),
}


def stable_seed(*items):
    message = "|".join(map(str, (VERSION, *items)))
    value = int.from_bytes(hashlib.sha256(message.encode()).digest()[:8], "big")
    return 100_000 + value % (2**31 - 100_001)


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def bounded_minimize(score_fn, x0, method, max_calls, seed):
    """Maximize score_fn under HARD evaluation cap and common [0,1] domain.

    SPSA uses 2 evaluations per gradient estimate; its pilot hyperparameters
    are fixed in advance, NOT tuned on held-out results. All methods may stop
    before the cap, and their actual use is reported. The BEST OBSERVED noisy
    training point is independently validated later to limit winner's bias.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown optimizer {method}")
    x0 = np.asarray(x0, dtype=float)
    if x0.ndim != 1 or len(x0) == 0 or not np.all(np.isfinite(x0)):
        raise ValueError("Invalid initial point")
    if max_calls < len(x0) + 3:
        raise ValueError("Insufficient objective evaluations for this pilot")
    if not np.all((x0 >= 0) & (x0 <= 1)):
        raise ValueError("Initial parameters must be in [0,1]")

    used = 0
    best = {"value": -float("inf"), "params": x0.copy()}

    class BudgetReached(Exception):
        pass

    def objective(x):
        nonlocal used
        if used >= max_calls:
            raise BudgetReached()
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        score = float(score_fn(x))
        used += 1
        if not np.isfinite(score):
            raise ValueError("Nonfinite objective")
        if score > best["value"]:
            best.update(value=score, params=x.copy())
        return -score

    started = time.perf_counter()
    if method == "SPSA":
        rng = np.random.default_rng(seed)
        theta = x0.copy()
        objective(theta)
        # Keep one objective call for the final iterate (if budget permits).
        steps = max(0, (max_calls - 2) // 2)
        for k in range(1, steps + 1):
            a_k = 0.4 / (k + 0.1 * steps) ** 0.602
            c_k = 0.1 / k ** 0.101
            delta = rng.choice((-1.0, 1.0), size=len(theta))
            plus = objective(np.clip(theta + c_k * delta, 0, 1))
            minus = objective(np.clip(theta - c_k * delta, 0, 1))
            gradient = (plus - minus) / (2 * c_k) * delta
            theta = np.clip(theta - a_k * gradient, 0, 1)
        if used < max_calls:
            objective(theta)
        success, message = None, "SPSA fixed-gain pilot"
    else:
        if method == "COBYLA":
            options = {"maxiter": max_calls, "rhobeg": 0.2, "tol": 1e-5}
        elif method == "Nelder-Mead":
            options = {"maxfev": max_calls, "xatol": 1e-6, "fatol": 1e-8}
        else:
            options = {"maxfev": max_calls, "xtol": 1e-6, "ftol": 1e-8}
        try:
            result = minimize(objective, x0.copy(), method=method,
                              bounds=[(0.0, 1.0)] * len(x0), options=options)
            success, message = bool(result.success), str(result.message)
        except BudgetReached:
            success, message = False, "Stopped at enforced evaluation cap"
    elapsed = time.perf_counter() - started
    if not 1 <= used <= max_calls:
        raise AssertionError(f"Invalid call count {used}/{max_calls}")
    return dict(params=best["params"].tolist(), best_training_score=best["value"],
                calls=used, elapsed_seconds=elapsed, success=success, message=message)


def load_development_experiment(mode):
    import csc689_checkpointed_benchmark_v1 as bench
    from qiskit_aer import AerSimulator
    cfg = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert cfg["protocol_id"] == "CSC689_AUX_FPC_V1"
    assert cfg["status"] == "frozen_for_evaluation"
    assert cfg["algorithm"]["fpc_N"] == 2
    assert cfg["algorithm"]["fpc_T"] == 4.0
    assert cfg["algorithm"]["cvar_alpha"] == 0.95
    assert cfg["simulation"]["backend"] == "FakeGuadalupeV2"
    graph_id = MODES[mode]["graph_id"]
    dev = {row["id"]: row for row in cfg["development_graphs"]}
    hold = {row["id"] for row in cfg["held_out_graphs"]}
    if graph_id not in dev or graph_id in hold:
        raise RuntimeError("Graph must be frozen DEVELOPMENT-only")
    exp = bench.Experiment(dev[graph_id], cfg, smoke=True)
    # Use one consistent simulator method (do not mix MPS and DM).
    exp.noisy_sim = AerSimulator.from_backend(
        exp.backend, method="density_matrix", max_parallel_threads=4,
        max_parallel_shots=1, max_parallel_experiments=1)
    exp.ideal_sim = AerSimulator(method="density_matrix", max_parallel_threads=4,
                                  max_parallel_shots=1, max_parallel_experiments=1)
    return exp, hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def training_fn(exp, name, env, shots, rng):
    def score(x):
        if env == "ideal":
            return exp.exact(name, x)[1]
        counts = exp.sample(name, x, shots=shots, rng=rng,
                            noisy=(env == "device_noisy"))
        return exp.sample_stats(counts)["cvar"]
    return score


def independent_quality(exp, name, x, env, shots, repeats, mode, key, directory, ident):
    if env == "ideal":
        ratio, _ = exp.exact(name, x)
        return dict(ratio=ratio, sem=0.0, validation_shots=0)
    total = Counter()
    for rep in range(repeats):
        path = directory / f"{key}_validation_rep{rep + 1}.json"
        rep_ident = {**ident, "validation_index": rep, "validation_shots": shots}
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if any(saved.get(k) != v for k, v in rep_ident.items()):
                raise ValueError(f"Invalid validation checkpoint: {path}")
            observed = saved["counts"]
            print(f"  SKIPPED validation {rep + 1}/{repeats}", flush=True)
        else:
            seed = stable_seed(mode, key, "validation", rep)
            class ReproducibleSeed:
                def integers(self, _low, _high):
                    return seed
            observed = exp.sample(name, x, shots=shots, rng=ReproducibleSeed(),
                                  noisy=(env == "device_noisy"))
            atomic_json(path, {**rep_ident, "counts":observed,
                               "seed_simulator":seed})
            print(f"  SAVED validation {rep + 1}/{repeats}", flush=True)
        if sum(observed.values()) != shots:
            raise ValueError("Saved validation shot count mismatch")
        total.update(observed)
    stats = exp.sample_stats(total)
    return dict(ratio=stats["ratio"], sem=stats["sem"],
                validation_shots=repeats*shots)


def run(mode):
    conf = MODES[mode]
    exp, sha = load_development_experiment(mode)
    outdir = ROOT / mode
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"=== CSC689 optimizer {mode}: DEVELOPMENT ONLY ===", flush=True)
    print("NOT Campaign 2 held-out evidence; frozen V1 selection policy is NOT tested.", flush=True)
    print(f"Graph={conf['graph_id']} depth=2, algorithms=QAOA + original FPC", flush=True)
    print(f"Methods={METHODS}; environments={conf['environments']}", flush=True)
    print(f"Hard cap={conf['calls']}, shots/call={conf['training_shots']}", flush=True)
    rows = []
    for env in conf["environments"]:
        for restart in range(conf["restarts"]):
            # Same arm initialization across ALL four optimizer methods.
            init_rng = np.random.default_rng(stable_seed(mode, env, restart, "init"))
            starts = {"QAOA_p2": init_rng.uniform(.1, .9, 4),
                      "original_uniform_z": init_rng.uniform(.1, .9, 3)}
            for arm in ARMS:
                name = "QAOA_p2" if arm == "standard_QAOA_p2" else "original_uniform_z"
                for method in METHODS:
                    key = f"{conf['graph_id']}_{env}_r{restart}_{arm}_{method}"
                    path = outdir / f"{key}.json"
                    ident = dict(version=VERSION, mode=mode, graph_id=conf["graph_id"],
                                 manifest_sha256=sha, env=env, restart=restart,
                                 arm=arm, optimizer=method, cap=conf['calls'],
                                 training_shots=0 if env == "ideal" else conf['training_shots'])
                    if path.exists():
                        saved = json.loads(path.read_text(encoding="utf-8"))
                        for field, expected in ident.items():
                            if saved.get(field) != expected:
                                raise ValueError(f"Mismatch in saved checkpoint {path}: {field}")
                        print(f"SKIPPED {key}", flush=True)
                        rows.append(saved)
                        continue
                    print(f"RUNNING {key}", flush=True)
                    train_path = outdir / f"{key}_training.json"
                    if train_path.exists():
                        train = json.loads(train_path.read_text(encoding="utf-8"))
                        if any(train.get(k) != v for k, v in ident.items()):
                            raise ValueError(f"Invalid training checkpoint: {train_path}")
                        result = {k: train[k] for k in ("params", "best_training_score", "calls",
                                                        "elapsed_seconds", "success", "message")}
                        if train.get("initial") != starts[name].tolist():
                            raise ValueError("Training checkpoint initialization mismatch")
                        print("  SKIPPED saved training checkpoint", flush=True)
                    else:
                        rng = np.random.default_rng(stable_seed(mode, env, restart, arm, method, "train"))
                        objective = training_fn(exp, name, env, conf['training_shots'], rng)
                        result = bounded_minimize(objective, starts[name], method,
                                                  conf['calls'], stable_seed(mode, env, restart, arm, method, 'spsa'))
                        atomic_json(train_path, {**ident, **result,
                                                 "initial": starts[name].tolist()})
                        print("  SAVED training checkpoint", flush=True)
                    x = np.asarray(result['params'], dtype=float)
                    # Training and each validation repetition are saved separately.
                    measured = independent_quality(exp, name, x, env, conf["validation_shots"],
                                                   conf["validation_repeats"], mode,
                                                   key, outdir, ident)
                    ideal_ratio, _ = exp.exact(name, x)
                    row = {**ident, **result, **measured, "ideal_at_trained":ideal_ratio,
                           "training_total_shots":0 if env == "ideal" else result['calls']*conf['training_shots'],
                           "compiled_depth": exp.models[name]['depth'],
                           "two_qubit_gates":exp.models[name]['native_2q'],
                           "num_optimizer_variables":len(starts[name]),
                           "initial":starts[name].tolist()}
                    atomic_json(path, row)
                    rows.append(row)
                    print(f"  ratio={row['ratio']:.6f}, calls={row['calls']}/{conf['calls']}, "
                          f"time={row['elapsed_seconds']:.2f}s", flush=True)
    fields = ["graph_id", "env", "restart", "arm", "optimizer", "ratio", "sem",
              "calls", "elapsed_seconds", "training_total_shots", "validation_shots",
              "ideal_at_trained", "two_qubit_gates", "compiled_depth", "num_optimizer_variables"]
    summary = outdir/"summary.csv"
    with summary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:row.get(k) for k in fields})
    print(f"COMPLETE: {len(rows)} cases. Saved {summary}", flush=True)
    print("Pilot only: V1/hybrid comparisons require a separate frozen cross-environment rule.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choices = p.add_mutually_exclusive_group(required=True)
    choices.add_argument("--quick", action="store_true")
    choices.add_argument("--three-env", action="store_true")
    args = p.parse_args()
    run("quick" if args.quick else "three_env")

if __name__ == "__main__":
    main()
