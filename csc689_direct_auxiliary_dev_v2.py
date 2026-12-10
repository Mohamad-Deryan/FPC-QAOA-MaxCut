"""CSC689: DEVELOPMENT-ONLY direct auxiliary comparison, ideal statevector.

Purpose: separate the candidate Hamiltonian's performance from frozen V1
selection-policy decisions. This script does NOT use held-out graphs, change
Campaign 1 checkpoints, retune V1, or establish noisy performance.

Quick: python csc689_direct_auxiliary_dev_v2.py --quick
Full:  python csc689_direct_auxiliary_dev_v2.py --full
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector

from cvar_objective import cvar_cut_from_counts
from fpc_auxiliary_candidates import (
    build_auxiliary_fpc_circuit,
    generate_auxiliary_candidates,
)
from fpc_qaoa import build_fpc_qaoa_circuit
from maxcut_classical import cut_value

MANIFEST = Path("results/csc689_benchmark_manifest_v1.json")
OUTPUT_DIR = Path("results/csc689_direct_auxiliary_ideal_dev_v2")
CANDIDATE_NAMES = (
    "original_uniform_z", "no_auxiliary", "centered_triangle_z"
)
T = 4.0
ALPHA = 0.95


def atomic_save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
    tmp.replace(path)


def graph_context(record):
    import networkx as nx

    edges = [tuple(map(int, e)) for e in record["edges"]]
    n = int(record["n"])
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    assert all(d == record["degree"] for _, d in graph.degree())
    optimum = int(record["maxcut_optimum"])
    scores = np.array([
        cut_value(edges, format(i, f"0{n}b")[::-1])
        for i in range(2 ** n)
    ], dtype=float)
    assert int(scores.max()) == optimum
    return {"graph": graph, "edges": edges, "n": n}, optimum, scores


def evaluate(g, candidate, params, depth, optimum, scores):
    circuit = build_auxiliary_fpc_circuit(
        g["edges"], g["n"], params, depth, candidate, T=T
    )
    state = Statevector.from_instruction(circuit)
    probs = state.probabilities()
    mean_cut = float(np.dot(probs, scores))
    cvar = float(cvar_cut_from_counts(
        state.probabilities_dict(), g["edges"], alpha=ALPHA
    ))
    return {
        "mean_cut": mean_cut,
        "approximation_ratio": mean_cut / optimum,
        "paper_normalized_reduction": (
            (mean_cut - len(g["edges"]) / 2)
            / (optimum - len(g["edges"]) / 2)
        ),
        "optimal_probability": float(probs[scores == optimum].sum()),
        "cvar_cut": cvar,
    }


def run_case(graph_id, record, depth, restart, candidate_name,
             max_evals, manifest_sha):
    path = OUTPUT_DIR / (
        f"{graph_id}_N{depth}_start{restart}_budget{max_evals}_"
        f"{candidate_name}.json"
    )
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["manifest_sha256"] == manifest_sha
        assert data["candidate"] == candidate_name
        assert data["max_evaluations"] == max_evals
        print(f"SKIPPED saved: {path.name}", flush=True)
        return data

    g, optimum, scores = graph_context(record)
    by_name = {c["name"]: c for c in generate_auxiliary_candidates(g)}
    if candidate_name not in by_name:
        raise ValueError(f"{candidate_name} missing for development graph {graph_id}")
    candidate = by_name[candidate_name]

    # Same initial parameters across all three candidates for this graph,
    # depth, and restart. The policy itself is NOT used here.
    seed_bytes = hashlib.sha256(
        f"CSC689_direct_aux_v2|{graph_id}|N{depth}|start{restart}".encode()
    ).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes[:8], "big"))
    initial = rng.uniform(0.1, 0.9, size=3)

    if candidate_name == "original_uniform_z":
        a = Statevector.from_instruction(build_auxiliary_fpc_circuit(
            g["edges"], g["n"], initial, depth, candidate, T=T
        )).probabilities()
        b = Statevector.from_instruction(build_fpc_qaoa_circuit(
            g["edges"], g["n"], initial, depth, T=T
        )).probabilities()
        assert np.allclose(a, b, atol=1e-10), "Original-FPC circuit mismatch"

    best = {"cvar": -float("inf"), "params": initial.copy()}
    calls = [0]

    def objective(x):
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        metrics = evaluate(g, candidate, x, depth, optimum, scores)
        calls[0] += 1
        if metrics["cvar_cut"] > best["cvar"] + 1e-12:
            best["cvar"] = metrics["cvar_cut"]
            best["params"] = x.copy()
        return -metrics["cvar_cut"]

    result = minimize(
        objective, initial.copy(), method="COBYLA",
        bounds=[(0.0, 1.0)] * 3,
        options={"maxiter": max_evals, "rhobeg": 0.2, "tol": 1e-5},
    )
    assert result.nfev == calls[0] <= max_evals
    final = evaluate(g, candidate, best["params"], depth, optimum, scores)
    row = {
        "protocol": "CSC689_direct_aux_ideal_dev_v2",
        "development_only": True,
        "manifest_sha256": manifest_sha,
        "graph_id": graph_id,
        "depth": depth,
        "restart": restart,
        "candidate": candidate_name,
        "max_evaluations": max_evals,
        "actual_evaluations": calls[0],
        "nominal_optimizer_parameters": 3,
        "effective_circuit_parameters": 2 if candidate_name == "no_auxiliary" else 3,
        "T": T,
        "cvar_alpha": ALPHA,
        "initial_parameters": initial.tolist(),
        "optimized_parameters": best["params"].tolist(),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
        **final,
    }
    atomic_save(path, row)
    print(
        f"SAVED {graph_id} N={depth} start={restart} {candidate_name}: "
        f"ratio={final['approximation_ratio']:.6f} "
        f"paper_R={final['paper_normalized_reduction']:+.6f} "
        f"evals={calls[0]}", flush=True
    )
    return row


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--quick", action="store_true")
    group.add_argument("--full", action="store_true")
    args = parser.parse_args()

    raw = MANIFEST.read_bytes()
    manifest = json.loads(raw)
    assert manifest["status"] == "frozen_for_evaluation"
    dev_by_id = {r["id"]: r for r in manifest["development_graphs"]}
    heldout_ids = {r["id"] for r in manifest["held_out_graphs"]}
    graphs = ["n8_seed3"] if args.quick else ["n8_seed2", "n8_seed3"]
    depths = [2] if args.quick else [2, 5]
    starts = range(1) if args.quick else range(3)
    max_evals = 60 if args.quick else 180
    assert all(g in dev_by_id and g not in heldout_ids for g in graphs)
    manifest_sha = hashlib.sha256(raw).hexdigest()

    print("CSC689 DEVELOPMENT-ONLY ideal auxiliary comparison")
    print(f"Graphs: {graphs}; depths: {depths}; starts: {len(starts)}; "
          f"max_evals: {max_evals}; CVaR alpha: {ALPHA}")
    print("No device noise. V1 policy and all held-out results stay untouched.")

    rows = []
    for graph_id in graphs:
        g, _, _ = graph_context(dev_by_id[graph_id])
        available = {c["name"] for c in generate_auxiliary_candidates(g)}
        assert set(CANDIDATE_NAMES).issubset(available), graph_id
        for depth in depths:
            for restart in starts:
                for candidate in CANDIDATE_NAMES:
                    rows.append(run_case(
                        graph_id, dev_by_id[graph_id], depth, restart,
                        candidate, max_evals, manifest_sha
                    ))

    print("\nPAIRED RESULTS (triangle minus original):")
    for graph_id in graphs:
        for depth in depths:
            subset = [r for r in rows if r["graph_id"] == graph_id and r["depth"] == depth]
            base = {r["restart"]: r["approximation_ratio"] for r in subset
                    if r["candidate"] == "original_uniform_z"}
            triangle = {r["restart"]: r["approximation_ratio"] for r in subset
                        if r["candidate"] == "centered_triangle_z"}
            deltas = [triangle[k] - base[k] for k in sorted(base)]
            print(f"  {graph_id}, N={depth}: mean_delta={np.mean(deltas):+.6f}, "
                  f"individual_deltas={[round(x, 6) for x in deltas]}")
    print(f"COMPLETE: {len(rows)} saved algorithm cases in {OUTPUT_DIR}")
    print("Exploratory results only; NOT a held-out test or proof of superiority.")


if __name__ == "__main__":
    main()
