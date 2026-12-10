
# CSC689 — Four-Optimizer QAOA Benchmark
#
# Standard QAOA: Farhi et al. (2014)
# Graph generation: NetworkX
# COBYLA, Nelder-Mead, Powell: SciPy
# SPSA: Our optimizer_methods.py implementation
# Benchmark code: CSC689 research project

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from graph_instances import generate_unique_graphs
from optimizer_methods import optimize_with_method


# Experiment configuration
GRAPH_TARGETS = {6: 2, 8: 2}
DEPTHS = [1, 3]

METHODS = [
    "COBYLA",
    "Nelder-Mead",
    "Powell",
    "SPSA"
]

RESTARTS = 2
MAX_EVALS = 300
BASE_SEED = 2026

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

runs = []
summaries = []


def save_csv(filename, rows):
    path = OUTPUT_DIR / filename

    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# Run experiments
for n, target_count in GRAPH_TARGETS.items():

    graphs = generate_unique_graphs(n, target_count)

    for graph_index, graph_info in enumerate(graphs, 1):

        edges = graph_info["edges"]
        optimum = graph_info["optimum"]
        graph_seed = graph_info["seed"]
        graph_id = f"n{n}_graph{graph_index}"

        print(f"\n{'=' * 55}")
        print(f"Graph: {graph_id}")
        print(f"Exact optimum: {optimum}")

        for p in DEPTHS:

            # Same initial points for every optimizer
            starting_points = []

            for restart in range(1, RESTARTS + 1):

                seed_sequence = np.random.SeedSequence([
                    BASE_SEED, n, graph_seed, p, restart
                ])

                rng = np.random.default_rng(seed_sequence)

                initial_gammas = rng.uniform(
                    0, np.pi, size=p
                )

                initial_betas = rng.uniform(
                    0, np.pi / 2, size=p
                )

                starting_points.append(
                    np.concatenate([
                        initial_gammas,
                        initial_betas
                    ])
                )

            print(f"\nDepth p={p}")

            for method in METHODS:

                method_runs = []

                for restart, initial_params in enumerate(
                    starting_points, start=1
                ):

                    # Reproducible SPSA perturbation seed
                    spsa_rng = np.random.default_rng(
                        np.random.SeedSequence([
                            BASE_SEED, n, graph_seed,
                            p, restart, 91
                        ])
                    )

                    spsa_seed = int(
                        spsa_rng.integers(0, 2**32)
                    )

                    result = optimize_with_method(
                        edges=edges,
                        n=n,
                        initial_params=initial_params,
                        method=method,
                        max_evals=MAX_EVALS,
                        seed=spsa_seed
                    )

                    best_cut = result["best_cut"]
                    ratio = best_cut / optimum

                    assert 0 <= ratio <= 1 + 1e-8
                    assert result["evaluations"] <= MAX_EVALS

                    row = {
                        "graph_id": graph_id,
                        "n": n,
                        "degree": graph_info["k"],
                        "graph_seed": graph_seed,
                        "graph_edges": json.dumps(edges),
                        "exact_optimum": optimum,
                        "depth": p,
                        "restart": restart,
                        "method": method,
                        "simulation": "ideal_statevector",
                        "max_evals": MAX_EVALS,
                        "initialization_seed": BASE_SEED,
                        "spsa_seed": spsa_seed,
                        "initial_parameters": json.dumps(
                            initial_params.tolist()
                        ),
                        "best_parameters": json.dumps(
                            result["best_params"].tolist()
                        ),
                        "best_expected_cut": best_cut,
                        "approximation_ratio": ratio,
                        "evaluations": result["evaluations"],
                        "runtime_seconds": result["runtime_seconds"],
                        "success": result["success"],
                        "message": result["message"]
                    }

                    runs.append(row)
                    method_runs.append(row)

                    print(
                        f"  {method}, restart {restart}: "
                        f"ratio={ratio:.6f}, "
                        f"evals={result['evaluations']}"
                    )

                ratios = [
                    row["approximation_ratio"]
                    for row in method_runs
                ]

                evaluations = [
                    row["evaluations"]
                    for row in method_runs
                ]

                summary = {
                    "graph_id": graph_id,
                    "n": n,
                    "graph_seed": graph_seed,
                    "depth": p,
                    "method": method,
                    "restarts": RESTARTS,
                    "mean_ratio": mean(ratios),
                    "best_ratio": max(ratios),
                    "std_ratio": stdev(ratios),
                    "mean_evaluations": mean(evaluations),
                    "mean_runtime_seconds": mean(
                        row["runtime_seconds"]
                        for row in method_runs
                    )
                }

                summaries.append(summary)

                print(
                    f"  Mean ratio ({method}): "
                    f"{summary['mean_ratio']:.6f}"
                )


# Save all results
save_csv(
    "optimizer_comparison_runs.csv",
    runs
)

save_csv(
    "optimizer_comparison_summary.csv",
    summaries
)

expected_runs = (
    sum(GRAPH_TARGETS.values())
    * len(DEPTHS)
    * len(METHODS)
    * RESTARTS
)

expected_summaries = expected_runs // RESTARTS

assert len(runs) == expected_runs
assert len(summaries) == expected_summaries

print("\nFour-optimizer benchmark validated!")
print(f"Total optimization runs: {len(runs)}")
print(f"Summary rows: {len(summaries)}")
