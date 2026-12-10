
# CSC689 — Finite-Shot Four-Optimizer Pilot
#
# Standard QAOA: Farhi et al. (2014)
# Optimizers: SciPy + our SPSA implementation
# Sampling: Qiskit Aer
# Experimental integration: CSC689 research project

import csv
import json
from pathlib import Path

import numpy as np
import networkx as nx

from optimizer_methods import optimize_with_method
from shot_validation import sampled_expected_cut
from qaoa_core import exact_expected_cut
from maxcut_classical import brute_force_maxcut


# Experiment settings
N = 6
K = 3
GRAPH_SEED = 0

SHOTS = 1000
MAX_EVALS = 120
VALIDATION_SHOTS = 10000
VALIDATION_REPEATS = 3

METHODS = ["COBYLA", "Nelder-Mead", "Powell", "SPSA"]

graph = nx.random_regular_graph(
    d=K, n=N, seed=GRAPH_SEED
)

edges = sorted(graph.edges())
optimum, _ = brute_force_maxcut(edges, N)

# Same starting parameters for every optimizer
initial_params = np.array([0.6, 0.35])

results = []

print("========== FINITE-SHOT OPTIMIZER COMPARISON ==========")
print(f"Graph: n={N}, k={K}, seed={GRAPH_SEED}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"Training shots per evaluation: {SHOTS}")
print(f"Maximum evaluations: {MAX_EVALS}")

for method_index, method in enumerate(METHODS):

    # Independent, reproducible sampling randomness
    training_rng = np.random.default_rng(
        2026 + method_index
    )

    def sampled_score(edges, n, params):

        measurement_seed = int(
            training_rng.integers(1, 2**31 - 1)
        )

        return sampled_expected_cut(
            edges=edges,
            n=n,
            params=params,
            shots=SHOTS,
            seed=measurement_seed
        )

    # Optimize using sampled objective values
    result = optimize_with_method(
        edges=edges,
        n=N,
        initial_params=initial_params,
        method=method,
        max_evals=MAX_EVALS,
        seed=2026 + method_index,
        score_function=sampled_score
    )

    best_params = result["best_params"]

    # Exact ideal evaluation of selected parameters
    exact_cut = exact_expected_cut(
        edges, N, best_params
    )

    # Independent finite-shot validation
    validation_rng = np.random.default_rng(
        9000 + method_index
    )

    validation_scores = []

    for _ in range(VALIDATION_REPEATS):

        validation_seed = int(
            validation_rng.integers(1, 2**31 - 1)
        )

        score = sampled_expected_cut(
            edges=edges,
            n=N,
            params=best_params,
            shots=VALIDATION_SHOTS,
            seed=validation_seed
        )

        validation_scores.append(score)

    validation_mean = float(np.mean(validation_scores))
    validation_std = float(
        np.std(validation_scores, ddof=1)
    )

    ratio = exact_cut / optimum

    assert 0 <= ratio <= 1 + 1e-9
    assert result["evaluations"] <= MAX_EVALS

    row = {
        "optimizer": method,
        "graph_seed": GRAPH_SEED,
        "n": N,
        "depth": 1,
        "training_shots": SHOTS,
        "max_evals": MAX_EVALS,
        "evaluations": result["evaluations"],
        "best_training_sample": result["best_cut"],
        "exact_validation_cut": exact_cut,
        "exact_approximation_ratio": ratio,
        "independent_validation_mean": validation_mean,
        "independent_validation_std": validation_std,
        "runtime_seconds": result["runtime_seconds"],
        "success": result["success"],
        "best_parameters": json.dumps(best_params.tolist())
    }

    results.append(row)

    print(f"\nOptimizer: {method}")
    print(f"Best sampled training cut: {result['best_cut']:.6f}")
    print(f"Exact validation cut: {exact_cut:.6f}")
    print(f"Approximation ratio: {ratio:.6f}")
    print(f"Independent validation mean: {validation_mean:.6f}")
    print(f"Independent validation std: {validation_std:.6f}")
    print(f"Evaluations: {result['evaluations']}")
    print(f"Success: {result['success']}")


# Save experimental results
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "finite_shot_optimizer_pilot.csv"

with output_path.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

assert len(results) == 4

print(f"\nResults saved: {output_path}")
print("Finite-shot optimizer comparison completed!")
