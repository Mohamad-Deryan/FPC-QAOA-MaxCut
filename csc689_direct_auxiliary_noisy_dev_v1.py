"""CSC689 -- DEVELOPMENT-ONLY direct noisy comparison of FPC auxiliary choices.

Purpose
-------
Isolate auxiliary-Hamiltonian behavior from the frozen V1 selector by training
three fixed candidates independently using equal noisy-objective budgets.

  python csc689_direct_auxiliary_noisy_dev_v1.py --quick
  python csc689_direct_auxiliary_noisy_dev_v1.py --full

Uses ONLY development graphs from the FROZEN manifest. Does not import or inspect
held-out results or change the V1 policy, the manifest, or Campaign 1 data.

Small QUICK smoke: 1 graph x 1 depth x 1 start x 3 candidates = 3 cases.
FULL development pilot: 2 graphs x 2 depths x 2 starts x 3 candidates = 24 cases.

Qiskit Aer density_matrix is used CONSISTENTLY, for training and validation,
to avoid the native matrix_product_state crashes previously seen on Windows.
It uses FakeGuadalupeV2-derived noise and Campaign 1 circuit construction,
compiler optimization level/seed, FPC schedules, and CVaR alpha. Depth 5 is
a NEW development condition, not a preexisting Campaign 1 circuit.
The simulation method differs from Campaign 1 and must be reported honestly.

Each completed TRAINING is saved before validation. Validation repetitions are
also checkpointed; a child process performs validation and can be safely retried.
A failed case is NOT silently treated as a zero score or successful checkpoint.

The no_auxiliary case retains a nominal 3-component FPC parameter vector, even
though F3 is ineffective without an auxiliary Hamiltonian. This is deliberate
compatibility with the frozen benchmark, not a claim of 3 effective parameters.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from qiskit_aer import AerSimulator

import csc689_checkpointed_benchmark_v1 as bench

VERSION = "CSC689_DIRECT_AUX_NOISY_DEV_V1"
MANIFEST = Path("results/csc689_benchmark_manifest_v1.json")
ROOT = Path("results/csc689_direct_auxiliary_noisy_dev_v1")
CANDIDATES = ("original_uniform_z", "no_auxiliary", "centered_triangle_z")
DEVELOPMENT_GRAPHS = ("n8_seed2", "n8_seed3")

MODES = {
    "quick": {
        "graphs": ("n8_seed3",), "depths": (2,), "restarts": range(1),
        "calls": 10, "training_shots": 256, "validation_repeats": 2,
        "validation_shots": 512,
    },
    "full": {
        "graphs": DEVELOPMENT_GRAPHS, "depths": (2, 5), "restarts": range(2),
        "calls": 81, "training_shots": 1024, "validation_repeats": 5,
        "validation_shots": 2048,
    },
}


def stable_seed(*parts):
    digest = hashlib.sha256("|".join(map(str, (VERSION, *parts))).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def atomic_write(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as output:
        json.dump(row, output, indent=2, sort_keys=True)
    tmp.replace(path)


def config_and_graphs(mode):
    raw = MANIFEST.read_bytes()
    config = json.loads(raw)
    assert config["protocol_id"] == "CSC689_AUX_FPC_V1"
    assert config["status"] == "frozen_for_evaluation"
    assert config["algorithm"]["fpc_T"] == 4.0
    assert config["algorithm"]["cvar_alpha"] == 0.95
    assert config["simulation"]["backend"] == "FakeGuadalupeV2"
    assert config["simulation"]["compiler_level"] == 2
    assert config["simulation"]["compiler_seed"] == 2027
    assert config["optimizer"]["method"] == "COBYLA"
    assert tuple(config["algorithm"]["candidates"]) == CANDIDATES
    dev = {r["id"]: r for r in config["development_graphs"]}
    held_out_ids = {r["id"] for r in config["held_out_graphs"]}
    for graph_id in MODES[mode]["graphs"]:
        if graph_id not in dev or graph_id in held_out_ids:
            raise ValueError("Only preregistered DEVELOPMENT graphs are permitted")
    return config, dev, hashlib.sha256(raw).hexdigest()


def identity(mode, graph_id, depth, restart, candidate, manifest_sha):
    return {
        "protocol": VERSION,
        "mode": mode,
        "manifest_sha256": manifest_sha,
        "graph_id": graph_id,
        "depth": int(depth),
        "restart": int(restart),
        "candidate": candidate,
        "simulator_method": "density_matrix",
        "noise_backend": "FakeGuadalupeV2",
        "max_objective_calls": MODES[mode]["calls"],
        "training_shots_per_call": MODES[mode]["training_shots"],
        "validation_repeats": MODES[mode]["validation_repeats"],
        "validation_shots_per_repeat": MODES[mode]["validation_shots"],
        "cvar_alpha": 0.95,
        "T": 4.0,
    }


def paths(mode, graph_id, depth, restart, candidate):
    prefix = f"{graph_id}_N{depth}_restart{restart}_{candidate}"
    directory = ROOT / mode
    return (
        directory / f"{prefix}_training.json",
        directory / f"{prefix}_final.json",
        prefix,
    )


def read_verified(path, expected):
    if not path.exists():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"Saved data mismatch for {key}: {path}")
    return row


def build_experiment(config, record, depth, mode):
    # Reuse Campaign 1's numerically cross-checked circuit, transpilation,
    # objective, MaxCut scoring, and compilation settings.
    exp = bench.Experiment(record, config, smoke=True)
    exp.N = int(depth)
    exp.shots = MODES[mode]["training_shots"]
    exp.val_shots = MODES[mode]["validation_shots"]
    exp.val_repeats = MODES[mode]["validation_repeats"]
    exp.noisy_sim = AerSimulator.from_backend(
        exp.backend, method="density_matrix",
        max_parallel_threads=4,
        max_parallel_shots=1,
        max_parallel_experiments=1,
    )
    if depth != 2:
        # Experiment.__init__ compiles at N=2. Rebuild the FPC models after
        # changing depth, so parameter binding and the physical gates match.
        exp.models = {name: exp.compile_model(name)
                      for name in exp.names + ["QAOA_p2"]}
    if not set(CANDIDATES).issubset(exp.candidates):
        raise ValueError(f"Graph {exp.graph_id} is missing a required candidate")
    return exp


def shared_initial(mode, graph_id, depth, restart):
    # Identical initial FPC controls for ALL three auxiliaries in this pair.
    rng = np.random.default_rng(stable_seed(mode, graph_id, depth, restart, "initial"))
    return rng.uniform(0.1, 0.9, size=3)


def train_one(exp, mode, graph_id, depth, restart, candidate, manifest_sha):
    train_path, _, _ = paths(mode, graph_id, depth, restart, candidate)
    expected = identity(mode, graph_id, depth, restart, candidate, manifest_sha)
    existing = read_verified(train_path, expected)
    if existing is not None:
        print(f"SKIPPED training checkpoint: {train_path.name}", flush=True)
        return existing

    start = shared_initial(mode, graph_id, depth, restart)
    rng = np.random.default_rng(stable_seed(mode, graph_id, depth, restart, candidate, "training"))
    print(f"TRAIN {graph_id} N={depth} start={restart} {candidate}", flush=True)
    optimized = exp.optimize(candidate, start, MODES[mode]["calls"], rng, noisy=True)
    if optimized.shape != (3,) or not np.all(np.isfinite(optimized)):
        raise ValueError("Invalid optimized FPC parameters")

    model = exp.models[candidate]
    row = {
        **expected,
        "development_only": True,
        "initial_parameters": start.tolist(),
        "optimized_parameters": optimized.tolist(),
        "actual_objective_calls": MODES[mode]["calls"],
        "training_shots_total": MODES[mode]["calls"] * MODES[mode]["training_shots"],
        "optimizer": "COBYLA",
        "nominal_optimizer_variables": 3,
        "effective_circuit_variables": 2 if candidate == "no_auxiliary" else 3,
        "native_two_qubit_gates": int(model["native_2q"]),
        "compiled_circuit_depth": int(model["depth"]),
    }
    atomic_write(train_path, row)
    print(f"SAVED training checkpoint: {train_path}", flush=True)
    return row


class FixedSeed:
    def __init__(self, seed):
        self.seed = int(seed)

    def integers(self, _low, _high):
        return self.seed


def repeat_path(mode, prefix, rep):
    return ROOT / mode / f"{prefix}_validation_rep{rep + 1}.json"


def validation_worker(mode, graph_id, depth, restart, candidate):
    config, dev, manifest_sha = config_and_graphs(mode)
    train_path, _, prefix = paths(mode, graph_id, depth, restart, candidate)
    expected = identity(mode, graph_id, depth, restart, candidate, manifest_sha)
    train = read_verified(train_path, expected)
    if train is None:
        raise FileNotFoundError("No training checkpoint; cannot validate")

    exp = build_experiment(config, dev[graph_id], depth, mode)
    parameters = np.asarray(train["optimized_parameters"], dtype=float)
    if parameters.shape != (3,) or not np.all(np.isfinite(parameters)):
        raise ValueError("Invalid training checkpoint parameters")

    for rep in range(MODES[mode]["validation_repeats"]):
        path = repeat_path(mode, prefix, rep)
        seed = stable_seed(mode, graph_id, depth, restart, candidate, "validation", rep)
        # Qiskit Aer accepts 32-bit integer simulator seeds.
        seed = 100_000 + seed % (2**31 - 100_001)
        match = {**expected, "validation_repeat_index": rep, "seed_simulator": seed}
        previous = read_verified(path, match)
        if previous is not None:
            assert sum(previous["counts"].values()) == exp.val_shots
            print(f"  SKIPPED saved validation rep {rep+1}/{exp.val_repeats}", flush=True)
            continue
        print(f"  VALIDATING repeat {rep+1}/{exp.val_repeats} "
              f"({exp.val_shots} shots)", flush=True)
        counts = exp.sample(candidate, parameters, exp.val_shots, FixedSeed(seed), noisy=True)
        assert sum(counts.values()) == exp.val_shots
        atomic_write(path, {**match, "counts": {str(k): int(v) for k,v in counts.items()}})
        print(f"  SAVED validation rep {rep+1}/{exp.val_repeats}", flush=True)


def finalize_one(exp, mode, graph_id, depth, restart, candidate, manifest_sha):
    train_path, final_path, prefix = paths(mode, graph_id, depth, restart, candidate)
    expected = identity(mode, graph_id, depth, restart, candidate, manifest_sha)
    existing = read_verified(final_path, expected)
    if existing is not None:
        print(f"SKIPPED final result: {final_path.name}", flush=True)
        return existing
    train = read_verified(train_path, expected)
    if train is None:
        raise FileNotFoundError("Missing saved training stage")
    pooled = Counter()
    for rep in range(MODES[mode]["validation_repeats"]):
        repeat = read_verified(repeat_path(mode, prefix, rep),
                               {**expected, "validation_repeat_index": rep})
        if repeat is None:
            raise FileNotFoundError(f"Missing validation repetition {rep+1}")
        if sum(repeat["counts"].values()) != exp.val_shots:
            raise ValueError("Invalid validation shot total")
        pooled.update(repeat["counts"])
    if sum(pooled.values()) != exp.val_shots * exp.val_repeats:
        raise ValueError("Invalid pooled validation shot total")
    stats = exp.sample_stats(pooled)
    optimized = np.asarray(train["optimized_parameters"], dtype=float)
    exact_ratio, exact_cvar = exp.exact(candidate, optimized)
    cutoff = len(exp.edges) / 2
    row = {
        **train,
        "validation_shots_total": exp.val_shots * exp.val_repeats,
        "noisy_approximation_ratio": float(stats["ratio"]),
        "noisy_ratio_shot_sem": float(stats["sem"]),
        "noisy_cvar": float(stats["cvar"]),
        "optimal_probability": float(stats["popt"]),
        "ideal_approximation_ratio_at_noisy_optimum": float(exact_ratio),
        "ideal_cvar_at_noisy_optimum": float(exact_cvar),
        "paper_normalized_noisy_reduction": float(
            (stats["ratio"] * exp.optimum - cutoff) / (exp.optimum - cutoff)
        ),
        "ideal_minus_noisy_ratio": float(exact_ratio - stats["ratio"]),
    }
    atomic_write(final_path, row)
    print(f"DONE {graph_id} N={depth} start={restart} {candidate}: "
          f"noisy_ratio={stats['ratio']:.6f} +/- {stats['sem']:.6f} "
          f"ideal_at_trained={exact_ratio:.6f}", flush=True)
    return row


def summarize(rows, mode):
    summary_path = ROOT / mode / f"summary_{mode}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "graph_id", "depth", "restart", "candidate",
        "noisy_approximation_ratio", "noisy_ratio_shot_sem",
        "paper_normalized_noisy_reduction", "optimal_probability",
        "ideal_approximation_ratio_at_noisy_optimum", "ideal_minus_noisy_ratio",
        "actual_objective_calls", "training_shots_total",
        "validation_shots_total", "nominal_optimizer_variables",
        "effective_circuit_variables", "native_two_qubit_gates",
        "compiled_circuit_depth", "simulator_method", "noise_backend",
        "manifest_sha256",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in columns})
    print(f"SAVED summary: {summary_path}", flush=True)
    print("\nPAIRED NOISY RESULTS (triangle minus original; exploratory):", flush=True)
    for graph_id in MODES[mode]["graphs"]:
        for depth in MODES[mode]["depths"]:
            relevant = [r for r in rows if r["graph_id"] == graph_id and r["depth"] == depth]
            base = {r["restart"]: r["noisy_approximation_ratio"]
                    for r in relevant if r["candidate"] == "original_uniform_z"}
            triangle = {r["restart"]: r["noisy_approximation_ratio"]
                        for r in relevant if r["candidate"] == "centered_triangle_z"}
            noaux = {r["restart"]: r["noisy_approximation_ratio"]
                     for r in relevant if r["candidate"] == "no_auxiliary"}
            delta_tri = [triangle[k] - base[k] for k in sorted(base)]
            delta_noaux = [noaux[k] - base[k] for k in sorted(base)]
            print(f"  {graph_id} N={depth}: triangle-original mean={np.mean(delta_tri):+.6f} "
                  f"differences={[round(x,6) for x in delta_tri]}; "
                  f"noaux-original mean={np.mean(delta_noaux):+.6f}", flush=True)
    print("Development only; no held-out evidence or policy retuning.", flush=True)
    print("No_auxiliary retains a redundant third optimizer variable.", flush=True)


def run_mode(mode):
    config, dev, manifest_sha = config_and_graphs(mode)
    settings = MODES[mode]
    print(f"CSC689 DIRECT AUXILIARY NOISY DEV: {mode.upper()}", flush=True)
    print(f"Graphs={list(settings['graphs'])}, N={list(settings['depths'])}, "
          f"starts={len(settings['restarts'])}", flush=True)
    print(f"Candidates={list(CANDIDATES)}, COBYLA calls/case={settings['calls']}, "
          f"training_shots/call={settings['training_shots']}, "
          f"validation={settings['validation_repeats']} x {settings['validation_shots']}", flush=True)
    print("All arms: compiled FakeGuadalupeV2 noise, density_matrix, alpha=0.95; "
          "no ideal preview.", flush=True)
    print("DEVELOPMENT ONLY. Does not change the frozen selector or Campaign 1.", flush=True)
    rows = []
    total_cases = len(settings["graphs"]) * len(settings["depths"]) * len(settings["restarts"]) * len(CANDIDATES)
    for graph_id in settings["graphs"]:
        for depth in settings["depths"]:
            exp = build_experiment(config, dev[graph_id], depth, mode)
            assert set(CANDIDATES).issubset(exp.candidates)
            for restart in settings["restarts"]:
                for candidate in CANDIDATES:
                    print(f"\nCASE {len(rows)+1}/{total_cases}", flush=True)
                    _, final_path, _ = paths(mode, graph_id, depth, restart, candidate)
                    expected = identity(mode, graph_id, depth, restart, candidate, manifest_sha)
                    saved = read_verified(final_path, expected)
                    if saved is not None:
                        print(f"SKIPPED completed: {final_path.name}", flush=True)
                        rows.append(saved)
                        continue
                    train_one(exp, mode, graph_id, depth, restart, candidate, manifest_sha)
                    cmd = [sys.executable, str(Path(__file__).resolve()),
                           "--worker", "--mode", mode,
                           "--graph-id", graph_id, "--depth", str(depth),
                           "--restart", str(restart), "--candidate", candidate]
                    worker = subprocess.run(cmd, check=False)
                    if worker.returncode != 0:
                        raise RuntimeError(
                            f"Validation failed for {graph_id}, N={depth}, start={restart}, "
                            f"candidate={candidate}; exit={worker.returncode}. "
                            "Saved training and completed validation repetitions remain. "
                            "Do NOT delete checkpoints or change the experiment settings."
                        )
                    rows.append(finalize_one(
                        exp, mode, graph_id, depth, restart, candidate, manifest_sha
                    ))
    summarize(rows, mode)
    print(f"COMPLETE: {len(rows)} cases; saved in {ROOT / mode}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quick", action="store_true", help="Short 3-case smoke test")
    group.add_argument("--full", action="store_true", help="24-case noisy development comparison")
    group.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=list(MODES), help=argparse.SUPPRESS)
    parser.add_argument("--graph-id", help=argparse.SUPPRESS)
    parser.add_argument("--depth", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--restart", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--candidate", choices=CANDIDATES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if (args.mode is None or args.graph_id not in MODES[args.mode]["graphs"]
                or args.depth not in MODES[args.mode]["depths"]
                or args.restart not in MODES[args.mode]["restarts"]
                or args.candidate not in CANDIDATES):
            raise ValueError("Invalid worker parameters: development cases only")
        validation_worker(args.mode, args.graph_id, args.depth, args.restart, args.candidate)
    else:
        run_mode("quick" if args.quick else "full")


if __name__ == "__main__":
    main()
