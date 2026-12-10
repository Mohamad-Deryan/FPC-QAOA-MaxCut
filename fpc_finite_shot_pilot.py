
# CSC689 — FPC-QAOA Finite-Shot Optimization Pilot
#
# FPC-QAOA: Saavedra-Pino et al. (2026)
# CVaR: Barkoutsos et al. (2020)
# Optimization: SciPy COBYLA
# Sampling: Qiskit Aer
# Implementation: CSC689 project

import numpy as np
import networkx as nx

from scipy.optimize import minimize
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from fpc_qaoa import build_fpc_qaoa_circuit
from cvar_objective import (
    mean_cut_from_counts,
    cvar_cut_from_counts
)
from maxcut_classical import brute_force_maxcut, cut_value


# Configuration
n = 6
graph_seed = 1

N = 5
T = 4.0
SHOTS = 10000
MAX_EVALS = 120

initial_params = np.array([0.7, 0.4, 0.5])

graph = nx.random_regular_graph(
    d=n // 2, n=n, seed=graph_seed
)

edges = sorted(graph.edges())
optimum, _ = brute_force_maxcut(edges, n)

simulator = AerSimulator(method="statevector")


def sample_fpc_counts(params, shots, seed):
    """Run FPC-QAOA with finite measurement shots."""

    circuit = build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )

    circuit.measure_all()

    result = simulator.run(
        circuit,
        shots=shots,
        seed_simulator=seed
    ).result()

    return result.get_counts()


def evaluate_exact(params):
    """Return exact mean cut and optimal-cut probability."""

    circuit = build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )

    probabilities = Statevector.from_instruction(
        circuit
    ).probabilities_dict()

    mean_cut = 0.0
    optimal_probability = 0.0

    for label, probability in probabilities.items():
        bits = label[::-1]
        score = cut_value(edges, bits)

        mean_cut += probability * score

        if score == optimum:
            optimal_probability += probability

    return mean_cut, optimal_probability


print("========== FPC FINITE-SHOT OPTIMIZATION ==========")
print(f"Graph seed: {graph_seed}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"Digitization steps N: {N}")
print(f"Evolution time T: {T}")
print(f"Training shots: {SHOTS}")


for alpha in [1.0, 0.25]:

    print(f"\n----- CVaR alpha={alpha} -----")

    training_rng = np.random.default_rng(2026)
    evaluations = 0

    def objective(params):
        nonlocal_placeholder = None  # No effect on optimization
        global evaluations

        evaluations += 1

        seed = int(
            training_rng.integers(1, 2**31 - 1)
        )

        counts = sample_fpc_counts(
            params, SHOTS, seed
        )

        score = cvar_cut_from_counts(
            counts, edges, alpha=alpha
        )

        return -score

    result = minimize(
        objective,
        x0=initial_params.copy(),
        method="COBYLA",
        bounds=[(0.0, 1.0)] * 3,
        options={
            "maxiter": MAX_EVALS,
            "rhobeg": 0.2,
            "tol": 1e-5
        }
    )

    optimized_params = result.x

    exact_mean, p_optimal = evaluate_exact(
        optimized_params
    )

    # Independent measurement validation
    validation_rng = np.random.default_rng(9999)

    validation_means = []
    validation_cvars = []

    for repetition in range(3):

        seed = int(
            validation_rng.integers(1, 2**31 - 1)
        )

        counts = sample_fpc_counts(
            optimized_params,
            SHOTS,
            seed
        )

        validation_means.append(
            mean_cut_from_counts(counts, edges)
        )

        validation_cvars.append(
            cvar_cut_from_counts(
                counts, edges, alpha=alpha
            )
        )

    print(f"Optimized parameters: {optimized_params}")
    print(f"Exact mean cut: {exact_mean:.6f}")
    print(f"Approximation ratio: {exact_mean / optimum:.6f}")
    print(f"Probability of optimal cut: {p_optimal:.6f}")

    print(
        f"Independent sampled mean: "
        f"{np.mean(validation_means):.6f}"
    )

    print(
        f"Independent sampled CVaR: "
        f"{np.mean(validation_cvars):.6f}"
    )

    print(f"Function evaluations: {result.nfev}")
    print(f"Tracked evaluations: {evaluations}")
    print(f"Optimizer success: {result.success}")

    assert result.nfev == evaluations
    assert 0 <= exact_mean <= optimum + 1e-9


print("\nFPC finite-shot pilot completed!")
