
# CSC689 — Validated QAOA vs FPC-QAOA Comparison
# Reuses our existing research modules.
# Original pilot results are preserved.

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.quantum_info import Statevector

from graph_instances import generate_unique_graphs
from maxcut_classical import cut_value
from qaoa_core import build_qaoa_circuit, exact_expected_cut
from fpc_qaoa import (
    build_fpc_qaoa_circuit,
    exact_fpc_expected_cut,
)


# Experiment configuration
N_VERTICES = 6
GRAPH_SEED = 1

QAOA_DEPTHS = [1, 2, 3]
FPC_N = 5
FPC_T = 4.0

RESTARTS = 3
MAX_EVALS = 120
RANDOM_SEED = 20261030

OUTPUT = Path(
    "results/qaoa_vs_fpc_ideal_pilot_refactored.csv"
)


# Reuse our validated graph catalog.
# For n=6, seed 1 is the second distinct graph.
catalog = generate_unique_graphs(
    N_VERTICES, target_count=2
)

graph_data = next(
    (item for item in catalog
     if item["seed"] == GRAPH_SEED),
    None
)

assert graph_data is not None, (
    "Original graph seed not found in catalog."
)

edges = graph_data["edges"]
optimum = graph_data["optimum"]

# Build classical scores in Qiskit's little-endian order.
scores = np.array([
    cut_value(
        edges,
        format(index, f"0{N_VERTICES}b")[::-1]
    )
    for index in range(2 ** N_VERTICES)
], dtype=float)

assert int(scores.max()) == optimum == 9


def build_standard_qaoa(params, depth):
    """Use our existing standard QAOA implementation."""

    # Optimizer variables are normalized to [0, 1].
    # Convert to the angles expected by qaoa_core.py.
    angles = np.concatenate([
        2 * np.pi * params[:depth],
        np.pi * params[depth:]
    ])

    return build_qaoa_circuit(
        edges, N_VERTICES, angles
    )


def build_original_fpc(params):
    """Use our existing original FPC-QAOA implementation."""

    return build_fpc_qaoa_circuit(
        edges,
        N_VERTICES,
        params,
        FPC_N,
        T=FPC_T
    )


def evaluate(circuit):
    """Return exact mean cut and optimal-cut probability."""

    probabilities = Statevector.from_instruction(
        circuit
    ).probabilities()

    mean_cut = float(
        np.dot(probabilities, scores)
    )

    optimal_probability = float(
        probabilities[scores == optimum].sum()
    )

    return mean_cut, optimal_probability


def circuit_resources(circuit):
    """Count gates after generic basis translation."""

    compiled = transpile(
        circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0
    )

    return (
        int(compiled.count_ops().get("cx", 0)),
        int(compiled.depth())
    )


# Cross-check the shared evaluator against our modules.
test_qaoa_params = np.array([0.25, 0.125])
test_qaoa_angles = np.array([
    2 * np.pi * test_qaoa_params[0],
    np.pi * test_qaoa_params[1]
])

assert np.isclose(
    evaluate(build_standard_qaoa(
        test_qaoa_params, 1
    ))[0],
    exact_expected_cut(
        edges, N_VERTICES, test_qaoa_angles
    ),
    atol=1e-10
)

test_fpc_params = np.array([0.7, 0.4, 0.5])

assert np.isclose(
    evaluate(build_original_fpc(
        test_fpc_params
    ))[0],
    exact_fpc_expected_cut(
        edges,
        N_VERTICES,
        test_fpc_params,
        FPC_N,
        T=FPC_T
    ),
    atol=1e-10
)

print("Shared implementation checks: PASSED")


rng = np.random.default_rng(RANDOM_SEED)
rows = []

methods = [
    (
        f"QAOA-p{p}",
        2 * p,
        lambda x, p=p: build_standard_qaoa(x, p)
    )
    for p in QAOA_DEPTHS
]

methods.append(
    ("FPC-N5-T4", 3, build_original_fpc)
)


print("\n=== REFACTORED IDEAL QAOA vs FPC PILOT ===")
print(
    f"Graph: n={N_VERTICES}, "
    f"degree={N_VERTICES // 2}, "
    f"seed={GRAPH_SEED}"
)
print(f"Edges: {edges}")
print(f"Exact MaxCut optimum: {optimum}")
print("Optimizer: COBYLA")
print(f"Max evaluations per restart: {MAX_EVALS}")
print(f"Restarts: {RESTARTS}")


for name, parameter_count, circuit_builder in methods:

    print(f"\n----- {name} -----")

    for restart in range(RESTARTS):

        if name == "FPC-N5-T4" and restart == 0:
            initial = np.array([0.7, 0.4, 0.5])
        else:
            initial = rng.uniform(
                0.1, 0.9, parameter_count
            )

        evaluations = [0]

        def objective(params):
            evaluations[0] += 1

            mean_cut, _ = evaluate(
                circuit_builder(params)
            )

            return -mean_cut

        result = minimize(
            objective,
            x0=initial.copy(),
            method="COBYLA",
            bounds=[(0.0, 1.0)] * parameter_count,
            options={
                "maxiter": MAX_EVALS,
                "rhobeg": 0.2,
                "tol": 1e-5
            }
        )

        circuit = circuit_builder(result.x)

        mean_cut, optimal_probability = evaluate(
            circuit
        )

        cx_count, depth = circuit_resources(
            circuit
        )

        ratio = mean_cut / optimum

        row = {
            "method": name,
            "restart": restart,
            "mean_cut": mean_cut,
            "approximation_ratio": ratio,
            "optimal_probability": optimal_probability,
            "evaluations": evaluations[0],
            "optimizer_success": result.success,
            "optimizer_message": str(result.message),
            "parameters": repr(result.x.tolist()),
            "cx_count": cx_count,
            "compiled_depth": depth
        }

        rows.append(row)

        print(
            f"Restart {restart}: "
            f"mean={mean_cut:.6f}, "
            f"ratio={ratio:.6f}, "
            f"P(opt)={optimal_probability:.6f}, "
            f"evals={evaluations[0]}, "
            f"success={result.success}"
        )

    method_rows = [
        row for row in rows
        if row["method"] == name
    ]

    best = max(
        method_rows,
        key=lambda row: row["mean_cut"]
    )

    print(
        f"Best ratio: "
        f"{best['approximation_ratio']:.6f}"
    )
    print(
        f"Best P(opt): "
        f"{best['optimal_probability']:.6f}"
    )
    print(f"CNOT count: {best['cx_count']}")
    print(
        f"Compiled depth: {best['compiled_depth']}"
    )


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


print(f"\nSaved: {OUTPUT}")
print("Refactored ideal comparison completed!")
