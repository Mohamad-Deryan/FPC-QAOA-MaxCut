
"""CSC689 — FPC auxiliary mechanism ablation.

Development experiment: determine whether graph-specific
triangle alignment explains improvements in FPC-QAOA.

Preserves all previous scripts and CSV results.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.quantum_info import Statevector

from graph_instances import generate_unique_graphs
from maxcut_classical import cut_value
from cvar_objective import cvar_cut_from_counts
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)


N = 5
T = 4.0
ALPHA = 0.95
MAX_EVALS = 120

STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
    np.array([0.62, 0.28, 0.82]),
]

OUTPUT = Path(
    "results/fpc_auxiliary_mechanism_ablation.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving previous results: {OUTPUT}"
    )

# Previously used development graphs, not held-out data.
GRAPHS = generate_unique_graphs(8, target_count=2)


def make_local_variant(baseline, name, coefficients):
    candidate = baseline.copy()
    candidate["name"] = name
    candidate["local_z"] = tuple(
        float(x) for x in coefficients
    )
    candidate["pair_zz"] = ()
    candidate["note"] = (
        "Development ablation; no new trained parameters"
    )
    return candidate


def candidate_controls(graph):
    options = generate_auxiliary_candidates(graph)

    lookup = {
        candidate["name"]: candidate
        for candidate in options
    }

    assert "centered_triangle_z" in lookup

    original = lookup["original_uniform_z"]
    centered = lookup["centered_triangle_z"]

    weights = np.asarray(
        centered["local_z"], dtype=float
    )

    # Shuffle existing coefficients to break their
    # structural alignment with graph vertices.
    # Values, coefficient norm, and gate cost are retained.
    rng = np.random.default_rng(
        20261031 + int(graph["seed"])
    )

    signatures = {
        tuple(np.round(weights, 10))
    }

    shuffled = []

    while len(shuffled) < 2:
        trial = rng.permutation(weights)
        signature = tuple(np.round(trial, 10))

        if signature not in signatures:
            signatures.add(signature)
            shuffled.append(trial)

    return [
        original,
        lookup["no_auxiliary"],
        centered,
        make_local_variant(
            centered,
            "negative_triangle_z",
            -weights,
        ),
        make_local_variant(
            centered,
            "shuffled_triangle_z_1",
            shuffled[0],
        ),
        make_local_variant(
            centered,
            "shuffled_triangle_z_2",
            shuffled[1],
        ),
    ]


def metrics(graph, candidate, params, scores):
    circuit = build_auxiliary_fpc_circuit(
        graph["edges"],
        graph["n"],
        params,
        N,
        candidate,
        T=T,
    )

    state = Statevector.from_instruction(circuit)
    probabilities = state.probabilities()

    mean = float(
        np.dot(probabilities, scores)
    )

    optimum = graph["optimum"]

    p_opt = float(
        probabilities[scores == optimum].sum()
    )

    cvar = float(
        cvar_cut_from_counts(
            state.probabilities_dict(),
            graph["edges"],
            alpha=ALPHA,
        )
    )

    return mean, p_opt, cvar


def generic_resources(graph, candidate):
    circuit = build_auxiliary_fpc_circuit(
        graph["edges"],
        graph["n"],
        STARTS[0],
        N,
        candidate,
        T=T,
    )

    compiled = transpile(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
    )

    return (
        int(compiled.count_ops().get("cx", 0)),
        int(compiled.depth()),
    )


print("========== FPC AUXILIARY MECHANISM ABLATION ==========")
print(f"Graphs: {len(GRAPHS)}")
print(f"FPC N={N}, T={T}")
print(f"CVaR alpha={ALPHA}")
print(f"COBYLA maximum evaluations={MAX_EVALS}")
print(f"Starts per candidate={len(STARTS)}")
print("Development graphs only; no held-out claims.")

rows = []

for graph in GRAPHS:
    n = graph["n"]
    optimum = graph["optimum"]

    graph_id = f"n{n}_seed{graph['seed']}"

    scores = np.array([
        cut_value(
            graph["edges"],
            format(index, f"0{n}b")[::-1],
        )
        for index in range(2 ** n)
    ], dtype=float)

    assert int(scores.max()) == optimum

    candidates = candidate_controls(graph)

    print(f"\n========== {graph_id} ==========")
    print(f"MaxCut optimum: {optimum}")

    print(
        "Centered triangle coefficients:",
        candidates[2]["local_z"],
    )

    reference_cx, _ = generic_resources(
        graph, candidates[0]
    )

    for candidate in candidates:
        name = candidate["name"]

        cx, depth = generic_resources(
            graph, candidate
        )

        # All Z-only ablations have the same CX count.
        if name not in {
            "original_uniform_z",
            "no_auxiliary",
        }:
            assert cx == reference_cx

        candidate_ratios = []

        for restart, initial in enumerate(STARTS):
            tracker = {
                "evaluations": 0,
                "best_cvar": -np.inf,
                "best_params": initial.copy(),
            }

            def objective(params):
                params = np.clip(
                    np.asarray(params, dtype=float),
                    0.0,
                    1.0,
                )

                tracker["evaluations"] += 1

                _, _, cvar = metrics(
                    graph,
                    candidate,
                    params,
                    scores,
                )

                if cvar > tracker["best_cvar"] + 1e-12:
                    tracker["best_cvar"] = cvar
                    tracker["best_params"] = params.copy()

                return -cvar

            result = minimize(
                objective,
                x0=initial.copy(),
                method="COBYLA",
                bounds=[(0.0, 1.0)] * 3,
                options={
                    "maxiter": MAX_EVALS,
                    "rhobeg": 0.2,
                    "tol": 1e-5,
                },
            )

            assert (
                result.nfev
                == tracker["evaluations"]
                <= MAX_EVALS
            )

            final_params = tracker["best_params"]

            mean, p_opt, cvar = metrics(
                graph,
                candidate,
                final_params,
                scores,
            )

            assert np.isclose(
                cvar,
                tracker["best_cvar"],
                atol=1e-9,
            )

            ratio = mean / optimum
            candidate_ratios.append(ratio)

            rows.append({
                "graph_id": graph_id,
                "candidate": name,
                "restart": restart,
                "alpha": ALPHA,
                "N": N,
                "T": T,
                "maximum_evaluations": MAX_EVALS,
                "initial_params": repr(
                    initial.tolist()
                ),
                "selected_params": repr(
                    final_params.tolist()
                ),
                "local_z": repr(
                    candidate["local_z"]
                ),
                "effective_parameter_count": (
                    2 if name == "no_auxiliary" else 3
                ),
                "exact_mean_cut": mean,
                "approximation_ratio": ratio,
                "optimal_probability": p_opt,
                "exact_cvar": cvar,
                "evaluations": tracker["evaluations"],
                "optimizer_success": bool(
                    result.success
                ),
                "generic_cx": cx,
                "generic_depth": depth,
            })

        print(
            f"{name:26s} "
            f"mean_ratio={np.mean(candidate_ratios):.6f} "
            f"best={max(candidate_ratios):.6f} "
            f"CX={cx}"
        )


print("\n========== PAIRED DELTAS VS ORIGINAL ==========")

baselines = {
    (row["graph_id"], row["restart"]):
        row["approximation_ratio"]
    for row in rows
    if row["candidate"] == "original_uniform_z"
}

for row in rows:
    row["paired_delta"] = (
        row["approximation_ratio"]
        - baselines[
            (row["graph_id"], row["restart"])
        ]
    )

for graph in GRAPHS:
    graph_id = (
        f"n{graph['n']}_seed{graph['seed']}"
    )

    for candidate in candidate_controls(graph):
        selected = [
            row for row in rows
            if row["graph_id"] == graph_id
            and row["candidate"] == candidate["name"]
        ]

        delta = np.mean([
            row["paired_delta"]
            for row in selected
        ])

        print(
            f"{graph_id:9s} "
            f"{candidate['name']:26s} "
            f"mean_delta={delta:+.6f}"
        )


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()
    writer.writerows(rows)


print(f"\nSaved: {OUTPUT}")
print("FPC auxiliary mechanism ablation completed!")
