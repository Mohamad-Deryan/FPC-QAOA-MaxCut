
# CSC689 — FPC-QAOA Evolution-Time Sensitivity Pilot
#
# Algorithm: Saavedra-Pino et al. (2026)
# Optimization: SciPy COBYLA
# Simulation: Exact Qiskit Statevector
# Experiment design: CSC689 research project

import csv
from pathlib import Path

import numpy as np
import networkx as nx
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector

from fpc_qaoa import build_fpc_qaoa_circuit
from maxcut_classical import brute_force_maxcut, cut_value


N_QUBITS = 6
GRAPH_SEED = 0

T_VALUES = [0.5, 1.0, 2.0, 4.0]
STEPS = [3, 5]

RESTARTS = 2
MAX_EVALS = 180
BASE_SEED = 2026

graph = nx.random_regular_graph(
    d=N_QUBITS // 2,
    n=N_QUBITS,
    seed=GRAPH_SEED
)

edges = sorted(graph.edges())
optimum, optimal_assignments = brute_force_maxcut(
    edges, N_QUBITS
)

results = []


def evaluate(params, N, T):
    """Evaluate mean cut and optimal-solution probability."""

    circuit = build_fpc_qaoa_circuit(
        edges, N_QUBITS, params, N, T=T
    )

    state = Statevector.from_instruction(circuit)

    expected_cut = 0.0
    optimal_probability = 0.0

    for label, probability in state.probabilities_dict().items():
        bits = label[::-1]
        cut = cut_value(edges, bits)

        expected_cut += probability * cut

        if cut == optimum:
            optimal_probability += probability

    return float(expected_cut), float(optimal_probability)


print("========== FPC-QAOA EVOLUTION-TIME PILOT ==========")
print(f"Vertices: {N_QUBITS}")
print(f"Graph seed: {GRAPH_SEED}")
print(f"Exact MaxCut optimum: {optimum}")
print("Training objective: Mean cut")

for N in STEPS:

    for T in T_VALUES:

        print(f"\n----- N={N}, T={T} -----")

        for restart in range(1, RESTARTS + 1):

            # Same starting parameters across T values
            rng = np.random.default_rng(
                np.random.SeedSequence([
                    BASE_SEED, N, restart
                ])
            )

            initial_params = rng.uniform(0, 1, size=3)

            def objective(params):
                mean_cut, _ = evaluate(params, N, T)
                return -mean_cut

            result = minimize(
                objective,
                x0=initial_params,
                method="COBYLA",
                bounds=[(0.0, 1.0)] * 3,
                options={
                    "maxiter": MAX_EVALS,
                    "rhobeg": 0.2,
                    "tol": 1e-5
                }
            )

            mean_cut, optimal_probability = evaluate(
                result.x, N, T
            )

            ratio = mean_cut / optimum

            assert 0 <= ratio <= 1 + 1e-9

            results.append({
                "n": N_QUBITS,
                "graph_seed": GRAPH_SEED,
                "steps": N,
                "evolution_time": T,
                "restart": restart,
                "trainable_parameters": 3,
                "mean_cut": mean_cut,
                "approximation_ratio": ratio,
                "optimal_probability": optimal_probability,
                "evaluations": result.nfev,
                "success": bool(result.success),
                "initial_params": repr(initial_params.tolist()),
                "optimized_params": repr(result.x.tolist())
            })

            print(
                f"Restart {restart}: "
                f"ratio={ratio:.6f}, "
                f"P(optimal)={optimal_probability:.6f}, "
                f"evals={result.nfev}, "
                f"success={result.success}"
            )


# Compare the tested evolution times
print("\n========== TIME SWEEP SUMMARY ==========")

for N in STEPS:
    for T in T_VALUES:

        matching = [
            r for r in results
            if r["steps"] == N
            and r["evolution_time"] == T
        ]

        mean_ratio = np.mean([
            r["approximation_ratio"] for r in matching
        ])

        best_ratio = max(
            r["approximation_ratio"] for r in matching
        )

        print(
            f"N={N}, T={T}: "
            f"mean ratio={mean_ratio:.6f}, "
            f"best ratio={best_ratio:.6f}"
        )


# Save all individual runs
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "fpc_time_sweep_pilot.csv"

with output_path.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

assert len(results) == (
    len(STEPS) * len(T_VALUES) * RESTARTS
)

print(f"\nSaved: {output_path}")
print("FPC evolution-time pilot completed!")
