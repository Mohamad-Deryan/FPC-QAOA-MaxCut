"""CSC689: DEVELOPMENT-ONLY ideal pilot for a blended graph-aware FPC auxiliary.

Research question: Does retaining the uniform-Z term while adding a fixed,
triangle-based correction outperform the original uniform-Z auxiliary?

H_aux(lambda) = sum_i a_i(lambda) Z_i, where
  raw_i = 1 + lambda * w_i,
  w_i = centered_triangle_z_i from fpc_auxiliary_candidates.py,
  a_i = n * raw_i / sum_j abs(raw_j).
This preserves L1 coefficient magnitude n (uniform Z has magnitude n).
The lambda choices, 0, 0.25, 0.5, are NOT trainable parameters.

Protocol: same FPC circuit/schedules, exact ideal statevector, CVaR alpha=0.95,
COBYLA bounded [0,1], T=4, matched 3-parameter starts, and matched objective
caps. Only frozen-manifest DEVELOPMENT graphs are permitted; no held-out runs,
no policy tuning, no modification of existing Campaign 1 outputs.

Examples:
  python csc689_blended_triangle_ideal_dev_v1.py --quick
  python csc689_blended_triangle_ideal_dev_v1.py --full

Each case checkpoints independently; a rerun skips validated identical cases.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from cvar_objective import cvar_cut_from_counts
from fpc_auxiliary_candidates import (
    build_auxiliary_fpc_circuit,
    generate_auxiliary_candidates,
)
from fpc_qaoa import build_fpc_qaoa_circuit
from maxcut_classical import cut_value

PROTOCOL = "CSC689_blended_triangle_ideal_dev_v1"
MANIFEST = Path("results/csc689_benchmark_manifest_v1.json")
OUTPUT_ROOT = Path("results/csc689_blended_triangle_ideal_dev_v1")
GRAPH_IDS = ("n8_seed2", "n8_seed3")
DEPTHS = (2, 5)
LAMBDAS = (0.0, 0.25, 0.50)
T = 4.0
EPSILON = 1.0
ALPHA = 0.95
OPT_BOUNDS = (0.0, 1.0)


def stable_hash(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
    temp.replace(path)


def atomic_csv(path, rows, fields):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def source_digests():
    # Checkpoints will reject silently mixed source-code versions.
    names = (
        "csc689_blended_triangle_ideal_dev_v1.py",
        "fpc_auxiliary_candidates.py",
        "fpc_schedules.py",
        "fpc_qaoa.py",
        "cvar_objective.py",
        "maxcut_classical.py",
    )
    output = {}
    for name in names:
        file = Path(__file__).resolve().parent / name
        if not file.is_file():
            raise FileNotFoundError(f"Required file missing beside experiment: {name}")
        output[name] = hashlib.sha256(file.read_bytes()).hexdigest()
    return output


def load_development_manifest():
    raw = MANIFEST.read_bytes()
    manifest = json.loads(raw)
    if manifest.get("status") != "frozen_for_evaluation":
        raise RuntimeError("Unexpected frozen benchmark manifest status")
    development = {r["id"]: r for r in manifest["development_graphs"]}
    heldout = {r["id"] for r in manifest["held_out_graphs"]}
    for graph_id in GRAPH_IDS:
        if graph_id not in development or graph_id in heldout:
            raise RuntimeError(f"Graph {graph_id} is not in the development set")
    return development, hashlib.sha256(raw).hexdigest()


def graph_context(record):
    n = int(record["n"])
    edges = [tuple(map(int, e)) for e in record["edges"]]
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    if graph.number_of_edges() != len(edges):
        raise ValueError("Duplicate graph edges")
    if not all(d == int(record["degree"]) for _, d in graph.degree()):
        raise ValueError("Invalid graph degree")
    optimum = int(record["maxcut_optimum"])
    scores = np.array(
        [cut_value(edges, format(i, f"0{n}b")[::-1]) for i in range(1 << n)],
        dtype=float,
    )
    if scores.max() != optimum or optimum <= len(edges) / 2:
        raise ValueError("MaxCut optimum or graph record inconsistent")
    return {"n": n, "edges": edges, "graph": graph}, optimum, scores


def candidate_for_lambda(context, lambda_value):
    n = context["n"]
    by_name = {
        c["name"]: c for c in generate_auxiliary_candidates(context)
    }
    if "original_uniform_z" not in by_name or "centered_triangle_z" not in by_name:
        raise ValueError("Development graph does not offer triangle candidate")
    triangle = np.asarray(by_name["centered_triangle_z"]["local_z"], dtype=float)
    if abs(triangle.sum()) > 1e-9 or not np.isclose(np.abs(triangle).sum(), n):
        raise ValueError("Centered triangle coefficients not zero-sum or L1-normalized")
    raw = np.ones(n, dtype=float) + lambda_value * triangle
    norm = float(np.abs(raw).sum())
    if norm <= 1e-12:
        raise ValueError("Invalid blended auxiliary")
    weights = raw * (n / norm)
    if not np.isclose(np.abs(weights).sum(), n):
        raise AssertionError("Blended L1 normalization failed")
    if lambda_value == 0 and not np.allclose(weights, np.ones(n)):
        raise AssertionError("Lambda=0 must be original FPC exactly")
    label = "uniform_z" if lambda_value == 0 else f"blend_lambda_{lambda_value:.2f}".replace(".", "p")
    return {
        "name": label,
        "local_z": tuple(float(x) for x in weights),
        "pair_zz": (),
        "note": "L1-normalized (uniform Z + fixed centered-triangle correction)",
    }, triangle.tolist()


def objective_metrics(context, candidate, params, depth, optimum, scores):
    circuit = build_auxiliary_fpc_circuit(
        context["edges"], context["n"], params, depth, candidate,
        T=T, epsilon=EPSILON,
    )
    state = Statevector.from_instruction(circuit)
    probabilities = state.probabilities()
    expected = float(np.dot(probabilities, scores))
    cvar = float(cvar_cut_from_counts(
        state.probabilities_dict(), context["edges"], alpha=ALPHA
    ))
    return {
        "expected_cut": expected,
        "approximation_ratio": expected / optimum,
        "paper_normalized_reduction": (
            expected - len(context["edges"]) / 2
        ) / (optimum - len(context["edges"]) / 2),
        "optimal_bitstring_probability": float(probabilities[scores == optimum].sum()),
        "cvar_cut": cvar,
    }


def initial_parameters(graph_id, depth, start):
    seed = hashlib.sha256(
        f"CSC689_blended_triangle_dev_v1|{graph_id}|N{depth}|start{start}".encode()
    ).digest()
    return np.random.default_rng(int.from_bytes(seed[:8], "big")).uniform(0.1, 0.9, size=3)


def run_one(graph_id, record, depth, start, lambda_value,
            max_evals, manifest_sha, hashes, output_dir):
    context, optimum, scores = graph_context(record)
    candidate, centered_weights = candidate_for_lambda(context, lambda_value)
    init = initial_parameters(graph_id, depth, start)
    identity = {
        "protocol": PROTOCOL,
        "development_only": True,
        "graph_id": graph_id,
        "graph_record": {"n": context["n"], "edges": context["edges"], "optimum": optimum},
        "depth": depth,
        "start": start,
        "lambda_value": lambda_value,
        "max_evaluations": max_evals,
        "T": T, "epsilon": EPSILON, "cvar_alpha": ALPHA,
        "optimizer": "COBYLA", "rhobeg": 0.2, "tol": 1e-5,
        "bounds": OPT_BOUNDS,
        "manifest_sha256": manifest_sha,
        "sources_sha256": hashes,
        "initial_parameters": init.tolist(),
        "auxiliary_coefficients": list(candidate["local_z"]),
        "triangle_coefficients": centered_weights,
    }
    signature = stable_hash(identity)
    filename = f"{graph_id}_N{depth}_start{start}_{candidate['name']}.json"
    filepath = output_dir / filename
    if filepath.exists():
        row = json.loads(filepath.read_text(encoding="utf-8"))
        if row.get("run_signature") != signature:
            raise RuntimeError(f"Existing checkpoint does not match frozen settings: {filepath}")
        print(f"SKIPPED existing checkpoint: {filename}", flush=True)
        return row

    if lambda_value == 0:
        test = Statevector.from_instruction(build_auxiliary_fpc_circuit(
            context["edges"], context["n"], init, depth, candidate,
            T=T, epsilon=EPSILON
        )).probabilities()
        reference = Statevector.from_instruction(build_fpc_qaoa_circuit(
            context["edges"], context["n"], init, depth,
            T=T, epsilon=EPSILON
        )).probabilities()
        if not np.allclose(test, reference, atol=1e-10, rtol=0):
            raise RuntimeError("Lambda=0 baseline does not match original FPC")

    calls = 0
    best_cvar = -float("inf")
    best_x = init.copy()

    def objective(x):
        nonlocal calls, best_cvar, best_x
        x = np.clip(np.asarray(x, dtype=float), *OPT_BOUNDS)
        metrics = objective_metrics(context, candidate, x, depth, optimum, scores)
        calls += 1
        if metrics["cvar_cut"] > best_cvar + 1e-12:
            best_cvar = metrics["cvar_cut"]
            best_x = x.copy()
        return -metrics["cvar_cut"]

    result = minimize(
        objective, init.copy(), method="COBYLA",
        bounds=[OPT_BOUNDS] * 3,
        options={"maxiter": max_evals, "rhobeg": 0.2, "tol": 1e-5},
    )
    if calls > max_evals or calls != result.nfev:
        raise RuntimeError(f"COBYLA evaluation budget mismatch: {calls}/{max_evals}")
    metrics = objective_metrics(context, candidate, best_x, depth, optimum, scores)
    row = {
        **identity,
        "run_signature": signature,
        "candidate": candidate["name"],
        "nominal_optimizer_parameters": 3,
        "effective_parameters": 3,
        "actual_evaluations": calls,
        "optimized_parameters": best_x.tolist(),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        **metrics,
    }
    atomic_json(filepath, row)
    print(
        f"SAVED {graph_id} N={depth} start={start} {candidate['name']}: "
        f"approx={metrics['approximation_ratio']:.6f} "
        f"paper_R={metrics['paper_normalized_reduction']:+.6f} "
        f"evals={calls}", flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--quick", action="store_true")
    choice.add_argument("--full", action="store_true")
    args = parser.parse_args()
    graphs, manifest_sha = load_development_manifest()
    hashes = source_digests()
    ids = ("n8_seed3",) if args.quick else GRAPH_IDS
    depths = (2,) if args.quick else DEPTHS
    starts = range(1) if args.quick else range(3)
    max_evals = 60 if args.quick else 180
    output = OUTPUT_ROOT / ("quick" if args.quick else "full")
    output.mkdir(parents=True, exist_ok=True)

    print(f"=== {PROTOCOL} — {'QUICK' if args.quick else 'FULL'} ===")
    print(f"Development graphs={list(ids)}, depths={list(depths)}, starts={len(starts)}")
    print(f"Candidates lambda={LAMBDAS}; ideal CVaR alpha={ALPHA}; COBYLA cap={max_evals}")
    print("L1-normalized auxiliaries; fixed lambda values, not extra trainable parameters")
    print("No noise. No held-out instances. No modifications to Campaign 1 or V1 policy.")

    rows = []
    for graph_id in ids:
        for depth in depths:
            for start in starts:
                for lambda_value in LAMBDAS:
                    rows.append(run_one(
                        graph_id, graphs[graph_id], depth, start, lambda_value,
                        max_evals, manifest_sha, hashes, output,
                    ))

    columns = [
        "graph_id", "depth", "start", "candidate", "lambda_value",
        "approximation_ratio", "paper_normalized_reduction",
        "optimal_bitstring_probability", "cvar_cut", "actual_evaluations",
        "nominal_optimizer_parameters", "effective_parameters",
    ]
    atomic_csv(output / "summary.csv", rows, columns)

    print("\nPAIRED COMPARISONS: blend minus uniform Z (exploratory)")
    for graph_id in ids:
        for depth in depths:
            subset = [r for r in rows if r["graph_id"] == graph_id and r["depth"] == depth]
            base = {r["start"]: r["approximation_ratio"] for r in subset if r["lambda_value"] == 0}
            for lam in LAMBDAS[1:]:
                alt = {r["start"]: r["approximation_ratio"] for r in subset if r["lambda_value"] == lam}
                diffs = [alt[s] - base[s] for s in sorted(base)]
                print(f"  {graph_id} N={depth} lambda={lam}: "
                      f"mean_delta={np.mean(diffs):+.6f}; "
                      f"start_deltas={[round(x, 6) for x in diffs]}")

    print(f"COMPLETE: {len(rows)} cases saved in {output}")
    print("Development exploration ONLY; do not tune V1 or treat as held-out evidence.")


if __name__ == "__main__":
    main()
