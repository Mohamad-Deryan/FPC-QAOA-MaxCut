
"""CSC689 — Freeze benchmark protocol V1.

Creates a reproducible graph split and experimental plan.
Does not run any quantum simulations or modify past results.
"""

import json
from pathlib import Path

import networkx as nx

from graph_instances import generate_unique_graphs
from fpc_auxiliary_selection_policy import (
    MIN_GAIN,
    CONFIDENCE_Z,
    MAX_2Q_RATIO,
    MAX_DEPTH_RATIO,
    NOISE_DROP_WEIGHT,
    RESOURCE_WEIGHT,
)


OUTPUT = Path(
    "results/csc689_benchmark_manifest_v1.json"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Existing benchmark manifest protected: {OUTPUT}"
    )


# Generate non-isomorphic graph catalogs.
six = generate_unique_graphs(6, target_count=2)
eight = generate_unique_graphs(8, target_count=5)
ten = generate_unique_graphs(10, target_count=5)

# Previously explored auxiliary-development graphs.
development = six + eight[:3]

# Unused auxiliary-evaluation graphs.
held_out = eight[3:] + ten


def graph_entry(graph):
    triangles = nx.triangles(graph["graph"])

    return {
        "id": f"n{graph['n']}_seed{graph['seed']}",
        "n": int(graph["n"]),
        "degree": int(graph["k"]),
        "seed": int(graph["seed"]),
        "edges": [
            list(edge) for edge in graph["edges"]
        ],
        "maxcut_optimum": int(graph["optimum"]),
        "centered_triangle_available": (
            len(set(triangles.values())) > 1
        ),
    }


# Ensure no test graph is isomorphic to a
# previously used development graph.
for dev in development:
    for test in held_out:
        if dev["n"] == test["n"]:
            assert not nx.is_isomorphic(
                dev["graph"],
                test["graph"],
            )

assert len(development) == 5
assert len(held_out) == 7


manifest = {
    "protocol_id": "CSC689_AUX_FPC_V1",
    "status": "frozen_for_evaluation",

    "development_graphs": [
        graph_entry(g) for g in development
    ],

    "held_out_graphs": [
        graph_entry(g) for g in held_out
    ],

    "algorithm": {
        "fpc_N": 2,
        "fpc_T": 4.0,
        "cvar_alpha": 0.95,

        "candidates": [
            "original_uniform_z",
            "no_auxiliary",
            "centered_triangle_z",
        ],

        "fallback": "original_uniform_z",

        "missing_candidate_rule": (
            "Omit unavailable graph-derived candidates"
        ),

        "policy_thresholds": {
            "min_gain": MIN_GAIN,
            "confidence_z": CONFIDENCE_Z,
            "max_2q_ratio": MAX_2Q_RATIO,
            "max_depth_ratio": MAX_DEPTH_RATIO,
            "noise_drop_weight": NOISE_DROP_WEIGHT,
            "resource_weight": RESOURCE_WEIGHT,
        },
    },

    "simulation": {
        "backend": "FakeGuadalupeV2",
        "compiler_level": 2,
        "compiler_seed": 2027,

        "training_shots_per_noisy_call": 1024,

        "validation_repeats": 5,
        "validation_shots_per_repeat": 10000,
    },

    "optimizer": {
        "method": "COBYLA",
        "rhobeg": 0.2,
        "tol": 1e-5,
        "parameter_bounds": [0.0, 1.0],
        "planned_independent_training_restarts": 3,
    },

    "budget_caps": {
        "total_calls": 120,

        "selector_ideal_preview_max": 39,
        "selector_noisy_screen_max": 9,
        "selector_noisy_continuation_max": 72,

        "selector_total_noisy_max": 81,

        "hybrid_original_ideal_preview_max": 39,
        "hybrid_original_noisy_max": 81,
    },

    "comparators": [
        "standard_QAOA_p2",
        "original_FPC_noisy_only",
        "original_FPC_hybrid_preview",
        "auxiliary_selection_FPC_V1",
    ],

    "primary_metric": (
        "independent_noisy_approximation_ratio"
    ),

    "secondary_metrics": [
        "optimal_cut_probability",
        "training_evaluations",
        "training_shots",
        "shot_uncertainty",
        "compiled_two_qubit_gates",
        "compiled_depth",
        "runtime_seconds",
    ],

    "methodology_notes": [
        "Record actual costs, not just maximum budgets",
        "Ideal and noisy calls have different costs",
        "Report training variability separately from shot uncertainty",
        "Do not use test results to change selection thresholds",
        "Record actual compiled circuit resources",
        "Keep N=5 as a separate depth-sensitivity control",
    ],
}


assert 39 + 9 + 72 == 120
assert 9 + 72 == 81

OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "x", encoding="utf-8"
) as file:
    json.dump(manifest, file, indent=2)


print("========== CSC689 BENCHMARK MANIFEST V1 ==========")

print("\nDevelopment graphs:")
for graph in manifest["development_graphs"]:
    print(" ", graph["id"])

print("\nHeld-out graphs:")
for graph in manifest["held_out_graphs"]:
    print(
        f"  {graph['id']} | "
        f"optimum={graph['maxcut_optimum']} | "
        f"triangle_candidate="
        f"{graph['centered_triangle_available']}"
    )

print(
    "\nDevelopment/held-out isomorphism check: PASSED"
)

print(
    "FPC N=2, T=4.0, CVaR alpha=0.95"
)

print(
    "Primary optimizer: COBYLA"
)

print(
    "Comparators: QAOA, original FPC, "
    "hybrid original FPC, selected FPC"
)

print(
    "Budget: 39 ideal + up to 81 noisy calls "
    "for selector and hybrid control"
)

print("\nNo quantum simulations performed.")
print(f"Saved: {OUTPUT}")
print("Benchmark manifest preparation completed!")
