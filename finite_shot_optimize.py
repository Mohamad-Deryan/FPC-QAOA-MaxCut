
# CSC689 — Finite-Shot QAOA Optimization Pilot
#
# QAOA: Farhi et al. (2014)
# Optimization: SciPy COBYLA
# Simulation: IBM Qiskit Aer
# Experiment implementation: CSC689 research project

import numpy as np
import networkx as nx

from scipy.optimize import minimize

from qaoa_core import exact_expected_cut
from shot_validation import sampled_expected_cut
from maxcut_classical import brute_force_maxcut


# Experiment settings
n = 6
k = 3
graph_seed = 0

p = 1
shots_per_evaluation = 1000
max_evals = 120
optimizer_seed = 2026

# Generate the same graph used in earlier benchmarks
graph = nx.random_regular_graph(
    d=k, n=n, seed=graph_seed
)

edges = sorted(graph.edges())

optimum, _ = brute_force_maxcut(edges, n)

# Initial QAOA parameters
initial_params = np.array([0.6, 0.35])

# Use fresh but reproducible measurement randomness
training_rng = np.random.default_rng(optimizer_seed)

evaluation_count = 0


def noisy_objective(params):
    global evaluation_count

    evaluation_count += 1

    seed = int(training_rng.integers(1, 2**31 - 1))

    estimated_cut = sampled_expected_cut(
        edges=edges,
        n=n,
        params=params,
        shots=shots_per_evaluation,
        seed=seed
    )

    # COBYLA minimizes, but MaxCut is maximized
    return -estimated_cut


print("========== FINITE-SHOT QAOA OPTIMIZATION ==========")
print(f"Graph: n={n}, k={k}, seed={graph_seed}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"Shots per objective evaluation: {shots_per_evaluation}")
print(f"Maximum evaluations: {max_evals}")

initial_exact_cut = exact_expected_cut(
    edges, n, initial_params
)

# Optimize using noisy, finite-shot objective values
result = minimize(
    noisy_objective,
    x0=initial_params,
    method="COBYLA",
    options={
        "maxiter": max_evals,
        "rhobeg": 0.25,
        "tol": 1e-4
    }
)

optimized_params = result.x

# Evaluate optimized parameters without sampling noise
optimized_exact_cut = exact_expected_cut(
    edges, n, optimized_params
)

print("\n----- Optimization results -----")
print(f"Initial exact cut: {initial_exact_cut:.6f}")
print(f"Optimized parameters: {optimized_params}")

print(
    f"Optimizer-reported sampled cut: "
    f"{-result.fun:.6f}"
)

print(
    f"Optimized exact expected cut: "
    f"{optimized_exact_cut:.6f}"
)

print(
    f"Exact approximation ratio: "
    f"{optimized_exact_cut / optimum:.6f}"
)

print(f"Function evaluations: {result.nfev}")
print(f"Tracked evaluations: {evaluation_count}")
print(f"Optimizer success: {result.success}")
print(f"Optimizer message: {result.message}")

assert evaluation_count == result.nfev

# Independent validation using new measurement samples
print("\n----- Independent 10,000-shot validation -----")

validation_rng = np.random.default_rng(9999)
validation_estimates = []

for repetition in range(1, 6):

    seed = int(validation_rng.integers(1, 2**31 - 1))

    estimate = sampled_expected_cut(
        edges=edges,
        n=n,
        params=optimized_params,
        shots=10000,
        seed=seed
    )

    validation_estimates.append(estimate)

    print(
        f"Validation {repetition}: "
        f"estimated cut = {estimate:.6f}"
    )

validation_estimates = np.array(validation_estimates)

print(
    f"\nIndependent validation mean: "
    f"{validation_estimates.mean():.6f}"
)

print(
    f"Independent validation std: "
    f"{validation_estimates.std(ddof=1):.6f}"
)

print(
    f"Exact expected cut: "
    f"{optimized_exact_cut:.6f}"
)

print("\nFinite-shot optimization pilot completed!")
