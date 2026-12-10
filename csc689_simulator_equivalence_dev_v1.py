"""CSC689: DEVELOPMENT-ONLY FakeGuadalupe simulator-method consistency audit.

Compare matrix_product_state and density_matrix on IDENTICAL fixed,
transpiled FPC circuits and the SAME device-derived noise configuration.
Each independent noisy sampling repetition runs in a fresh subprocess and is
saved separately. Native Aer crashes cannot erase completed repetitions.

This is a diagnostic, NOT proof of mathematical equivalence and NOT a change
of the frozen Campaign 1 protocol. No held-out graph is accessed.

First:  python csc689_simulator_equivalence_dev_v1.py --quick
Then:   python csc689_simulator_equivalence_dev_v1.py --full
"""
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

import numpy as np
from qiskit_aer import AerSimulator

import csc689_checkpointed_benchmark_v1 as bench

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "csc689_simulator_equivalence_dev_v1"
METHODS = ("matrix_product_state", "density_matrix")
PARAMS = (0.70, 0.40, 0.50)  # fixed predeclared FPC parameters; no optimization
QUICK_CASES = (("n6_seed0", "original_uniform_z"),)
FULL_CASES = (
    ("n8_seed0", "original_uniform_z"),
    ("n8_seed3", "original_uniform_z"),
    ("n8_seed3", "centered_triangle_z"),
)


def digest_manifest():
    return hashlib.sha256(bench.MANIFEST.read_bytes()).hexdigest()


def get_record(graph_id):
    config = bench.read_config()
    records = {r["id"]: r for r in config["development_graphs"]}
    if graph_id not in records:
        raise ValueError("Only FROZEN DEVELOPMENT graphs are allowed")
    return config, records[graph_id]


def seed_for(graph_id, candidate, method, rep, shots):
    label = f"CSC689_method_audit_dev_v1|{graph_id}|{candidate}|{method}|{rep}|{shots}"
    return 100000 + (int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big") % (2**31 - 100001))


def file_for(graph_id, candidate, method, rep, shots):
    return OUT / f"{graph_id}_{candidate}_{method}_{shots}shots_rep{rep+1}.json"


def atomic_json(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)
    temp.replace(path)


def worker(graph_id, candidate, method, rep, shots):
    if method not in METHODS or shots < 1 or rep < 0:
        raise ValueError("Invalid simulation settings")
    config, record = get_record(graph_id)
    exp = bench.Experiment(record, config, smoke=False)
    if candidate not in exp.names:
        raise ValueError(f"Candidate {candidate!r} absent on {graph_id}")
    model = exp.models[candidate]
    bound = model["compiled"].assign_parameters(model["bind"](
        np.asarray(PARAMS), model["compiled"]
    ))
    # from_backend copies FakeGuadalupeV2's device noise model and topology.
    # Both methods receive the *same* compiled circuit and noise definition.
    sim = AerSimulator.from_backend(
        exp.backend, method=method,
        max_parallel_threads=1, max_parallel_shots=1, max_parallel_experiments=1,
    )
    seed = seed_for(graph_id, candidate, method, rep, shots)
    result = sim.run(bound, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(f"Simulator reported unsuccessful result: {result.status}")
    counts = result.get_counts()
    if sum(counts.values()) != shots:
        raise RuntimeError("Shot-count mismatch")
    # Track Aer / Qiskit versions to interpret simulator differences later.
    versions = {}
    for package in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "unknown"
    row = {
        "graph_id": graph_id, "candidate": candidate,
        "method": method, "repeat_index": rep,
        "shots": shots, "seed_simulator": seed,
        "params": list(PARAMS), "manifest_sha256": digest_manifest(),
        "backend": "FakeGuadalupeV2",
        "compiler_level": config["simulation"]["compiler_level"],
        "compiler_seed": config["simulation"]["compiler_seed"],
        "compiled_depth": model["depth"],
        "native_2q": model["native_2q"],
        "versions": versions,
        "counts": {str(k): int(v) for k, v in counts.items()},
    }
    dest = file_for(graph_id, candidate, method, rep, shots)
    if dest.exists():
        raise FileExistsError(f"Never overwrite saved repetition: {dest}")
    atomic_json(dest, row)
    print(f"  SAVED {graph_id}/{candidate}/{method} repeat {rep+1}: {dest.name}", flush=True)


def read_saved(graph_id, candidate, method, rep, shots):
    path = file_for(graph_id, candidate, method, rep, shots)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "graph_id": graph_id, "candidate": candidate, "method": method,
        "repeat_index": rep, "shots": shots, "params": list(PARAMS),
        "manifest_sha256": digest_manifest(),
        "seed_simulator": seed_for(graph_id, candidate, method, rep, shots),
    }
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Saved repetition does not match the audit protocol: {path}")
    if sum(data.get("counts", {}).values()) != shots:
        raise ValueError(f"Invalid saved counts: {path}")
    return data


def aggregate(graph_id, candidate, shots, reps):
    config, record = get_record(graph_id)
    exp = bench.Experiment(record, config, smoke=False)
    data_by_method = {}
    stats = {}
    for method in METHODS:
        counts = Counter()
        for rep in range(reps):
            data = read_saved(graph_id, candidate, method, rep, shots)
            if data is None:
                raise FileNotFoundError(f"Missing {graph_id} {candidate} {method} rep {rep+1}")
            counts.update(data["counts"])
        data_by_method[method] = counts
        stats[method] = exp.sample_stats(counts)
    mps, dm = stats[METHODS[0]], stats[METHODS[1]]
    difference = dm["ratio"] - mps["ratio"]
    combined_sem = math.hypot(mps["sem"], dm["sem"])
    z = abs(difference) / combined_sem if combined_sem else (
        0.0 if difference == 0 else float("inf")
    )
    status = "COMPATIBLE_AT_THIS_SHOT_BUDGET" if z <= 3.0 else "REVIEW_DIFFERENCE"
    summary = {
        "graph_id": graph_id, "candidate": candidate,
        "shots_per_repeat": shots, "repeats_per_method": reps,
        "total_shots_per_method": shots * reps,
        "mps_ratio": mps["ratio"], "dm_ratio": dm["ratio"],
        "mps_sem": mps["sem"], "dm_sem": dm["sem"],
        "dm_minus_mps": difference,
        "difference_sem": combined_sem, "abs_z": z,
        "mps_popt": mps["popt"], "dm_popt": dm["popt"],
        "mps_cvar": mps["cvar"], "dm_cvar": dm["cvar"],
        "diagnostic": status,
    }
    print(f"  MPS ratio={mps['ratio']:.6f} ± {mps['sem']:.6f} (shot SE)", flush=True)
    print(f"   DM ratio={dm['ratio']:.6f} ± {dm['sem']:.6f} (shot SE)", flush=True)
    print(f"   DM-MPS={difference:+.6f} | z={z:.2f} | {status}", flush=True)
    return summary


def orchestrate(mode):
    cases = QUICK_CASES if mode == "quick" else FULL_CASES
    shots, reps = (512, 2) if mode == "quick" else (2048, 5)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"CSC689 DEVELOPMENT-ONLY simulator-method audit: {mode.upper()}", flush=True)
    print(f"Backend=FakeGuadalupeV2; fixed FPC params={PARAMS}; {shots} shots × {reps} repeats per method", flush=True)
    print("Same frozen transpiled circuit and device noise; methods: MPS vs density_matrix", flush=True)
    summary = []
    for graph_id, candidate in cases:
        # Validate names before launching any worker.
        config, record = get_record(graph_id)
        if candidate not in [c["name"] for c in bench.generate_auxiliary_candidates(bench.graph_from_record(record))]:
            raise ValueError(f"{candidate} unavailable for {graph_id}")
        print(f"\nCASE {graph_id} / {candidate}", flush=True)
        for method in METHODS:
            for rep in range(reps):
                if read_saved(graph_id, candidate, method, rep, shots) is not None:
                    print(f"  SKIPPED saved {method} repeat {rep+1}/{reps}", flush=True)
                    continue
                print(f"  RUNNING {method} repeat {rep+1}/{reps}", flush=True)
                cmd = [sys.executable, str(Path(__file__).resolve()),
                       "--worker", "--graph-id", graph_id,
                       "--candidate", candidate, "--method", method,
                       "--rep", str(rep), "--shots", str(shots)]
                completed = subprocess.run(cmd, cwd=ROOT, check=False)
                if completed.returncode != 0:
                    raise RuntimeError(
                        f"Native simulator or Python error: {method}, {graph_id}, "
                        f"rep {rep+1}, returncode={completed.returncode}. "
                        "Previous repetitions are safe. Stop here and share output."
                    )
                if read_saved(graph_id, candidate, method, rep, shots) is None:
                    raise RuntimeError("Worker exited without saving expected repetition")
        summary.append(aggregate(graph_id, candidate, shots, reps))
    summary_path = OUT / f"summary_{mode}.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nCOMPLETE: {len(summary)} comparison(s). Saved {summary_path}", flush=True)
    print("NOTE: A compatible result is NOT a proof that the two simulation methods are identical.", flush=True)
    print("This diagnostic never modifies held-out results or the frozen policy.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quick", action="store_true")
    group.add_argument("--full", action="store_true")
    group.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--graph-id", default=None)
    parser.add_argument("--candidate", default=None)
    parser.add_argument("--method", choices=METHODS, default=None)
    parser.add_argument("--rep", type=int, default=None)
    parser.add_argument("--shots", type=int, default=None)
    args = parser.parse_args()
    if args.worker:
        if None in (args.graph_id, args.candidate, args.method, args.rep, args.shots):
            parser.error("Worker arguments missing")
        worker(args.graph_id, args.candidate, args.method, args.rep, args.shots)
    else:
        orchestrate("quick" if args.quick else "full")


if __name__ == "__main__":
    main()
