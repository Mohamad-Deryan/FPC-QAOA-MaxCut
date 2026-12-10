"""CSC689 V1 validation-only recovery for a native MPS crash.

This does not change training parameters, circuit, FakeGuadalupe noise model,
compiled topology, shot counts, or frozen algorithm settings. It reuses saved
MPS repetitions and runs only missing repetitions using the density-matrix
engine, explicitly recording engine provenance. The new engine targets the
same theoretical noisy output distribution but changes the simulator.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import csc689_checkpointed_benchmark_v1_recovery as bench

ARM = "auxiliary_selection_FPC_V1"
STAGE_DIR = Path("results/csc689_heldout_prevalidation_v1")
REPEAT_DIR = Path("results/csc689_heldout_validation_repeats_v1")
FINAL_DIR = Path("results/csc689_heldout_checkpoints_v1")


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def context(graph_id, restart):
    config = bench.read_config()
    records = {r["id"]: r for r in config["held_out_graphs"]}
    if graph_id not in records or restart not in (0, 1, 2):
        raise ValueError("Unknown held-out graph or invalid restart")
    digest = hashlib.sha256(bench.MANIFEST.read_bytes()).hexdigest()
    path = STAGE_DIR / f"{graph_id}_restart{restart}_{ARM}_prevalidation.json"
    with path.open(encoding="utf-8") as f:
        stage = json.load(f)
    if not (stage["manifest_sha256"] == digest
            and stage["graph_id"] == graph_id
            and stage["restart"] == restart
            and stage["arm"] == ARM
            and stage["smoke_only"] is False):
        raise ValueError("Prevalidation checkpoint does not match frozen protocol")
    params = np.asarray(stage["params"], dtype=float)
    if params.shape != (3,) or not np.all(np.isfinite(params)):
        raise ValueError("Invalid saved FPC parameters")
    return config, records[graph_id], stage, digest, params


def repetition_path(graph_id, restart, rep):
    return REPEAT_DIR / f"{graph_id}_restart{restart}_{ARM}_repeat{rep + 1}.json"


def worker(graph_id, restart, rep):
    config, record, stage, digest, params = context(graph_id, restart)
    exp = bench.Experiment(record, config, smoke=False)
    # Native MPS + noise crashes on Windows during long validation. Keep the
    # same FakeGuadalupe backend/noise and compiled circuit, but evaluate ONLY
    # missing validation repetitions using the density-matrix engine.
    # Single-thread settings reduce unrelated native threading concerns.
    exp.noisy_sim = bench.AerSimulator.from_backend(
        exp.backend,
        method="density_matrix",
        max_parallel_threads=1,
        max_parallel_shots=1,
    )
    if stage["selected"] not in exp.models:
        raise ValueError("Saved auxiliary is not a candidate for this graph")
    # Reproduce the original validation stream: each repetition uses the next
    # RNG-derived simulator seed. It is not affected by training RNG state.
    rng = bench.rng_for(graph_id, restart, ARM, "validation")
    for _ in range(rep):
        bench.fresh_seed(rng)
    seed = bench.fresh_seed(rng)
    # Provide the exact same seed to Experiment.sample via a tiny adapter.
    class SeedOnce:
        def __init__(self, value):
            self.value = value
        def integers(self, lo, hi):
            return self.value
    counts = exp.sample(stage["selected"], params, exp.val_shots, SeedOnce(seed))
    if sum(counts.values()) != exp.val_shots:
        raise RuntimeError("Invalid validation shot total")
    path = repetition_path(graph_id, restart, rep)
    atomic_json(path, {
        "manifest_sha256": digest,
        "graph_id": graph_id,
        "restart": restart,
        "arm": ARM,
        "selected": stage["selected"],
        "params": stage["params"],
        "repeat_index": rep,
        "shots": exp.val_shots,
        "simulator_seed": seed,
        "simulator_method": "density_matrix",
        "counts": {str(k): int(v) for k, v in counts.items()},
    })
    print(f"SAVED validation repeat {rep + 1}/{exp.val_repeats}: {path}", flush=True)


def valid_saved_rep(path, stage, digest, graph_id, restart, rep, shots):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    ok = (data.get("manifest_sha256") == digest
          and data.get("graph_id") == graph_id
          and data.get("restart") == restart
          and data.get("arm") == ARM
          and data.get("selected") == stage["selected"]
          and data.get("params") == stage["params"]
          and data.get("repeat_index") == rep
          and data.get("shots") == shots
          and sum(data.get("counts", {}).values()) == shots)
    if not ok:
        raise ValueError(f"Existing validation checkpoint does not match: {path}")
    return data


def orchestrate(graph_id, restart):
    config, record, stage, digest, params = context(graph_id, restart)
    final_path = FINAL_DIR / f"{graph_id}_restart{restart}_{ARM}.json"
    if final_path.exists():
        print(f"Final checkpoint already exists. No work needed: {final_path}")
        return
    shots = int(config["simulation"]["validation_shots_per_repeat"])
    reps = int(config["simulation"]["validation_repeats"])
    assert reps == 5 and shots == 10_000, "Unexpected frozen validation settings"
    print(f"Isolated validation recovery: {graph_id}, restart={restart}, "
          f"selected={stage['selected']}, {reps}x{shots} shots", flush=True)
    print("Previously saved MPS repetitions will be preserved; "
          "missing repetitions use density_matrix with the SAME backend noise model.",
          flush=True)
    for rep in range(reps):
        path = repetition_path(graph_id, restart, rep)
        if valid_saved_rep(path, stage, digest, graph_id, restart, rep, shots):
            print(f"SKIPPED saved repeat {rep + 1}/{reps}", flush=True)
            continue
        print(f"RUNNING validation repeat {rep + 1}/{reps}", flush=True)
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--graph-id", graph_id, "--restart", str(restart),
                   "--worker", str(rep)]
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Validation repeat {rep + 1} failed "
                               f"(code {result.returncode}). "
                               "Earlier repeat files are preserved. Do not rerun "
                               "training; investigate this failure first.")
        valid_saved_rep(path, stage, digest, graph_id, restart, rep, shots)

    # Compute one final pooled estimate, just as Experiment.validate() does.
    exp = bench.Experiment(record, config, smoke=False)
    pooled = Counter()
    for rep in range(reps):
        with repetition_path(graph_id, restart, rep).open(encoding="utf-8") as f:
            pooled.update(json.load(f)["counts"])
    assert sum(pooled.values()) == reps * shots
    outcome = exp.sample_stats(pooled)
    outcome["ideal_ratio"] = exp.exact(stage["selected"], params)[0]
    model = exp.models[stage["selected"]]
    initial_rng = bench.rng_for(graph_id, restart, "all_arms", "initial")
    fpc_start = initial_rng.uniform(.1, .9, 3)
    row = {
        "protocol_id": "CSC689_AUX_FPC_V1",
        "manifest_sha256": digest,
        "initial_parameters": repr(fpc_start.tolist()),
        "graph_id": graph_id, "restart": restart, "arm": ARM,
        "selected_candidate": stage["selected"],
        "noisy_ratio": outcome["ratio"],
        "shot_sem": outcome["sem"],
        "optimal_probability": outcome["popt"],
        "noisy_cvar": outcome["cvar"],
        "ideal_ratio": outcome["ideal_ratio"],
        "ideal_calls": int(stage["ideal_calls"]),
        "noisy_calls": int(stage["noisy_calls"]),
        "screen_noisy_calls": int(stage["screen_calls"]),
        "training_noisy_shots": int(stage["noisy_calls"]) * exp.shots,
        "ideal_preview_calls": int(stage["ideal_calls"]),
        "screen_shots": int(stage["screen_shots"]),
        "validation_shots": reps * shots,
        "native_2q_template": model["native_2q"],
        "compiled_template_depth": model["depth"],
        "parameters": repr(params.tolist()),
        "policy_decisions": stage["policy_detail"],
        "smoke_only": False,
        # Transparently record how every validation repetition was simulated.
        "validation_simulator_methods": [
            json.loads(repetition_path(graph_id, restart, j).read_text(encoding="utf-8"))
            .get("simulator_method", "matrix_product_state")
            for j in range(reps)
        ],
        "validation_engine_recovery_note": (
            "MPS validation produced a native Windows crash; "
            "saved MPS counts were preserved and missing repetitions "
            "used density_matrix with the same FakeGuadalupe noise model. "
            "Simulator-method equivalence requires development-set audit."
        ),
    }
    if final_path.exists():
        raise FileExistsError(f"Refusing to overwrite result: {final_path}")
    atomic_json(final_path, row)
    print(f"PASS: ratio={row['noisy_ratio']:.6f}; "
          f"ideal_calls={row['ideal_calls']}; noisy_calls={row['noisy_calls']}", flush=True)
    print(f"SAVED final checkpoint: {final_path}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--graph-id", required=True)
    p.add_argument("--restart", type=int, required=True)
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker is None:
        orchestrate(args.graph_id, args.restart)
    else:
        if args.worker not in range(5):
            raise ValueError("Invalid validation repetition")
        worker(args.graph_id, args.restart, args.worker)


if __name__ == "__main__":
    main()
