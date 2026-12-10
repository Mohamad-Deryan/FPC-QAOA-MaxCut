
"""CSC689: budget-accounted, resource-gated auxiliary selection pilot.

Development graphs only. This is a noiseless proof of concept, NOT yet
noise-aware selection or independent evidence of performance advantage.
No previous scripts or CSVs are overwritten.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.quantum_info import Statevector

from graph_instances import generate_unique_graphs
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from maxcut_classical import cut_value
from cvar_objective import cvar_cut_from_counts


N = 5
T = 4.0
ALPHA = 0.95

TOTAL_BUDGET = 120
SCREEN_PER_CANDIDATE = 20
FINAL_BUDGET = TOTAL_BUDGET - 2 * SCREEN_PER_CANDIDATE

# Predefined minimum screening improvement: 1 percentage point
MIN_PREVIEW_GAIN = 0.01

STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
]

OUTPUT = Path(
    "results/fpc_resource_aware_selection_pilot.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Protecting existing result: {OUTPUT}"
    )

# All three were already used as development graphs.
GRAPHS = generate_unique_graphs(8, target_count=3)


def circuit_for(graph, candidate, params):
    return build_auxiliary_fpc_circuit(
        graph["edges"],
        graph["n"],
        params,
        N,
        candidate,
        T=T,
    )


def metrics(graph, candidate, params, scores):
    psi = Statevector.from_instruction(
        circuit_for(graph, candidate, params)
    )

    probabilities = psi.probabilities()

    mean = float(
        np.dot(probabilities, scores)
    )

    cvar = float(
        cvar_cut_from_counts(
            psi.probabilities_dict(),
            graph["edges"],
            alpha=ALPHA,
        )
    )

    return mean / graph["optimum"], cvar


def resources(graph, candidate):
    compiled = transpile(
        circuit_for(graph, candidate, STARTS[0]),
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
    )

    return (
        int(compiled.count_ops().get("cx", 0)),
        int(compiled.depth()),
    )


def optimize(graph, candidate, initial, scores, budget):
    count = 0
    best_loss = float("inf")
    best_params = initial.copy()

    def objective(params):
        nonlocal count, best_loss, best_params

        params = np.clip(
            np.asarray(params, dtype=float),
            0.0,
            1.0,
        )

        count += 1

        _, cvar = metrics(
            graph, candidate, params, scores
        )

        loss = -cvar

        if loss < best_loss - 1e-12:
            best_loss = loss
            best_params = params.copy()

        return loss

    result = minimize(
        objective,
        initial.copy(),
        method="COBYLA",
        bounds=[(0.0, 1.0)] * len(initial),
        options={
            "maxiter": budget,
            "rhobeg": 0.2,
            "tol": 1e-5,
        },
    )

    assert 1 <= count == result.nfev <= budget

    ratio, cvar = metrics(
        graph, candidate, best_params, scores
    )

    assert np.isclose(
        cvar, -best_loss, atol=1e-9
    )

    return {
        "params": best_params,
        "ratio": ratio,
        "cvar": cvar,
        "evals": count,
    }


print(
    "========== BUDGET-ACCOUNTED AUXILIARY SELECTION =========="
)
print(
    f"Development graphs: {len(GRAPHS)}, "
    f"FPC N={N}, T={T}, CVaR alpha={ALPHA}"
)
print(f"Per-start cap: {TOTAL_BUDGET} evaluations")
print(
    f"Screen: {SCREEN_PER_CANDIDATE} per candidate; "
    f"final: {FINAL_BUDGET}"
)
print(
    f"Minimum screening gain: {MIN_PREVIEW_GAIN:.1%}"
)
print(
    "Selection considers circuit resources; "
    "noise screening is NOT included yet."
)

rows = []

for graph in GRAPHS:
    graph_id = (
        f"n{graph['n']}_seed{graph['seed']}"
    )

    candidates = {
        c["name"]: c
        for c in generate_auxiliary_candidates(graph)
    }

    original = candidates["original_uniform_z"]
    triangle = candidates.get("centered_triangle_z")

    if triangle is None:
        print(
            f"{graph_id}: no nonzero centered-triangle "
            "field; skipping"
        )
        continue

    n = graph["n"]

    scores = np.array([
        cut_value(
            graph["edges"],
            format(i, f"0{n}b")[::-1],
        )
        for i in range(2 ** n)
    ], dtype=float)

    assert int(scores.max()) == graph["optimum"]

    base_cx, base_depth = resources(
        graph, original
    )

    variant_cx, variant_depth = resources(
        graph, triangle
    )

    resource_eligible = (
        variant_cx <= base_cx
        and variant_depth <= base_depth
    )

    print(
        f"\n--- {graph_id}: "
        f"optimum={graph['optimum']}, "
        f"resource_eligible={resource_eligible} ---"
    )

    for restart, initial in enumerate(STARTS):
        # Reference: original FPC with full budget.
        baseline = optimize(
            graph,
            original,
            initial,
            scores,
            TOTAL_BUDGET,
        )

        # Selection screening: up to 20 + 20 evaluations.
        base_screen = optimize(
            graph,
            original,
            initial,
            scores,
            SCREEN_PER_CANDIDATE,
        )

        tri_screen = optimize(
            graph,
            triangle,
            initial,
            scores,
            SCREEN_PER_CANDIDATE,
        )

        preview_gain = (
            tri_screen["ratio"]
            - base_screen["ratio"]
        )

        choose_triangle = bool(
            resource_eligible
            and preview_gain >= MIN_PREVIEW_GAIN
        )

        selected = (
            triangle if choose_triangle else original
        )

        chosen_screen = (
            tri_screen if choose_triangle else base_screen
        )

        # Continue with the selected auxiliary.
        finish = optimize(
            graph,
            selected,
            chosen_screen["params"],
            scores,
            FINAL_BUDGET,
        )

        # Retain the candidate with the best training CVaR.
        best = (
            finish
            if finish["cvar"] > chosen_screen["cvar"]
            else chosen_screen
        )

        total_evals = (
            base_screen["evals"]
            + tri_screen["evals"]
            + finish["evals"]
        )

        assert total_evals <= TOTAL_BUDGET

        row = {
            "graph_id": graph_id,
            "restart": restart,
            "alpha": ALPHA,
            "original_full_ratio": baseline["ratio"],
            "original_full_evals": baseline["evals"],
            "screen_original_ratio": base_screen["ratio"],
            "screen_triangle_ratio": tri_screen["ratio"],
            "screen_gain": preview_gain,
            "selected": selected["name"],
            "selected_ratio": best["ratio"],
            "delta_vs_full_original": (
                best["ratio"] - baseline["ratio"]
            ),
            "screen_evals": (
                base_screen["evals"] + tri_screen["evals"]
            ),
            "continuation_evals": finish["evals"],
            "total_selection_evals": total_evals,
            "original_generic_cx": base_cx,
            "selected_generic_cx": (
                variant_cx if choose_triangle else base_cx
            ),
            "original_generic_depth": base_depth,
            "selected_generic_depth": (
                variant_depth if choose_triangle else base_depth
            ),
            "selected_params": repr(
                best["params"].tolist()
            ),
        }

        rows.append(row)

        print(
            f"Start {restart}: "
            f"preview_gain={preview_gain:+.6f} | "
            f"chosen={selected['name']} | "
            f"original={baseline['ratio']:.6f} | "
            f"selected={best['ratio']:.6f} | "
            f"delta={row['delta_vs_full_original']:+.6f} | "
            f"evals={baseline['evals']} vs {total_evals}"
        )


assert rows

print("\n========== SCREENING SUMMARY ==========")

selected_count = sum(
    row["selected"] == "centered_triangle_z"
    for row in rows
)

mean_delta = np.mean([
    row["delta_vs_full_original"]
    for row in rows
])

print(
    f"Triangle selected: "
    f"{selected_count}/{len(rows)}"
)
print(f"Mean paired delta: {mean_delta:+.6f}")
print(
    "Development-only results; selection threshold "
    "is not a final research claim."
)


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "x", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {OUTPUT}")
print(
    "Budget-accounted auxiliary selection pilot completed!"
)
