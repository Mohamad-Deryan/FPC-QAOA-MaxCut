
"""CSC689: exploratory ideal optimization of graph-aware FPC auxiliaries.

Uses the already validated auxiliary module and CVaR objective. These graphs
are DEVELOPMENT/PILOT graphs, not independent held-out test instances.
No previously generated files are changed.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.quantum_info import Statevector

from graph_instances import generate_unique_graphs
from maxcut_classical import cut_value
from fpc_qaoa import build_fpc_qaoa_circuit
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from cvar_objective import cvar_cut_from_counts

N = 5
T = 4.0
ALPHA = 0.95
MAX_EVALS = 80  # Screening budget, not the final benchmark budget
STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
]
OUTPUT = Path("results/fpc_auxiliary_optimization_screen.csv")

if OUTPUT.exists():
    raise FileExistsError(f"Preserving previous results: {OUTPUT}")

GRAPHS = (
    generate_unique_graphs(6, target_count=2)
    + generate_unique_graphs(8, target_count=2)
)


def exact_metrics(circuit, edges, optimum, scores):
    state = Statevector.from_instruction(circuit)
    probabilities = state.probabilities()
    mean = float(np.dot(probabilities, scores))
    p_opt = float(probabilities[scores == optimum].sum())
    cvar = float(cvar_cut_from_counts(
        state.probabilities_dict(), edges, alpha=ALPHA
    ))
    return mean, p_opt, cvar


def generic_resources(circuit):
    compiled = transpile(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
    )
    return int(compiled.count_ops().get("cx", 0)), int(compiled.depth())


print("========== OPTIMIZED AUXILIARY SCREEN ==========")
print(f"Pilot graphs: {len(GRAPHS)} | FPC N={N}, T={T}")
print(f"CVaR alpha={ALPHA} (exact statevector objective)")
print(f"COBYLA | {MAX_EVALS} maximum evaluations | {len(STARTS)} starts")
print("This is development screening, not held-out performance evidence.")

rows = []
for graph in GRAPHS:
    n, edges, optimum = graph["n"], graph["edges"], graph["optimum"]
    graph_id = f"n{n}_seed{graph['seed']}"
    candidates = generate_auxiliary_candidates(graph)
    scores = np.array([
        cut_value(edges, format(i, f"0{n}b")[::-1])
        for i in range(2**n)
    ], dtype=float)
    assert int(scores.max()) == optimum
    assert candidates[0]["name"] == "original_uniform_z"

    # Verify the new baseline construction matches the validated original.
    reference = Statevector.from_instruction(
        build_fpc_qaoa_circuit(edges, n, STARTS[0], N, T=T)
    ).probabilities()
    proposed = Statevector.from_instruction(
        build_auxiliary_fpc_circuit(edges, n, STARTS[0], N,
                                    candidates[0], T=T)
    ).probabilities()
    assert np.allclose(reference, proposed, atol=1e-10)

    print(f"\n--- {graph_id}: {len(candidates)} candidates, optimum={optimum} ---")
    for candidate in candidates:
        name = candidate["name"]
        candidate_results = []
        for restart, initial in enumerate(STARTS):
            # Keep evaluation count and incumbent isolated per optimization.
            tracking = {
                "n": 0,
                "best_loss": float("inf"),
                "best_params": initial.copy(),
            }

            def objective(params):
                params = np.clip(np.asarray(params, dtype=float), 0.0, 1.0)
                tracking["n"] += 1
                circuit = build_auxiliary_fpc_circuit(
                    edges, n, params, N, candidate, T=T
                )
                _, _, cvar = exact_metrics(circuit, edges, optimum, scores)
                loss = -cvar
                if loss < tracking["best_loss"] - 1e-12:
                    tracking["best_loss"] = loss
                    tracking["best_params"] = params.copy()
                return loss

            result = minimize(
                objective,
                initial.copy(),
                method="COBYLA",
                bounds=[(0.0, 1.0)] * 3,
                options={"maxiter": MAX_EVALS, "rhobeg": 0.2, "tol": 1e-5},
            )
            assert result.nfev == tracking["n"] <= MAX_EVALS
            selected_params = tracking["best_params"]
            selected_circuit = build_auxiliary_fpc_circuit(
                edges, n, selected_params, N, candidate, T=T
            )
            mean, p_opt, cvar = exact_metrics(
                selected_circuit, edges, optimum, scores
            )
            assert np.isclose(cvar, -tracking["best_loss"], atol=1e-9)
            cx, depth = generic_resources(selected_circuit)

            row = {
                "graph_id": graph_id,
                "candidate": name,
                "restart": restart,
                "alpha": ALPHA,
                "N": N,
                "T": T,
                "budget": MAX_EVALS,
                "initial_parameters": repr(initial.tolist()),
                "selected_parameters": repr(selected_params.tolist()),
                "nominal_trainable_parameters": 3,
                "effective_trainable_parameters": (
                    2 if name == "no_auxiliary" else 3
                ),
                "exact_mean_cut": mean,
                "approximation_ratio": mean / optimum,
                "optimal_probability": p_opt,
                "exact_cvar": cvar,
                "evaluations": tracking["n"],
                "optimizer_success": bool(result.success),
                "optimizer_message": str(result.message),
                "generic_cx": cx,
                "generic_depth": depth,
            }
            rows.append(row)
            candidate_results.append(row)

        ratios = np.array([r["approximation_ratio"] for r in candidate_results])
        print(
            f"{name:29s} mean_ratio={ratios.mean():.6f} "
            f"best={ratios.max():.6f} "
            f"CX={candidate_results[0]['generic_cx']:3d} "
            f"evals={[r['evaluations'] for r in candidate_results]}"
        )

print("\n========== PAIRED DIFFERENCE FROM ORIGINAL FPC ==========")
original = {
    (r["graph_id"], r["restart"]): r
    for r in rows if r["candidate"] == "original_uniform_z"
}
for row in rows:
    ref = original[(row["graph_id"], row["restart"])]
    row["delta_ratio_vs_original"] = (
        row["approximation_ratio"] - ref["approximation_ratio"]
    )
    row["extra_generic_cx_vs_original"] = (
        row["generic_cx"] - ref["generic_cx"]
    )

for graph in GRAPHS:
    graph_id = f"n{graph['n']}_seed{graph['seed']}"
    for candidate in generate_auxiliary_candidates(graph):
        name = candidate["name"]
        items = [r for r in rows if r["graph_id"] == graph_id
                 and r["candidate"] == name]
        print(
            f"{graph_id:9s} {name:29s} "
            f"mean_delta={np.mean([r['delta_ratio_vs_original'] for r in items]):+.6f} "
            f"extra_CX={items[0]['extra_generic_cx_vs_original']:+d}"
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {OUTPUT}")
print("Optimized auxiliary screen completed!")
