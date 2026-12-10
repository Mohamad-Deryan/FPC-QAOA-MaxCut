
# CSC689 — Standard QAOA Benchmark Pilot
#
# QAOA algorithm: Farhi et al. (2014)
# Graph generation: NetworkX
# Optimization: SciPy COBYLA
# Benchmark implementation: CSC689 research project

import csv
import json
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import networkx as nx

from maxcut_classical import brute_force_maxcut
from qaoa_core import optimize_qaoa


# -----------------------------------
# Experiment configuration
# -----------------------------------

GRAPH_SIZES = [6, 8]
GRAPH_SEEDS = [42]
DEPTHS = [1, 3]

RESTARTS = 3
MAX_EVALS = 300
OPTIMIZER_SEED = 2026

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)


# -----------------------------------
# Main benchmark
# -----------------------------------

all_results = []
summaries = []

for n in GRAPH_SIZES:

    k = n // 2

    for graph_seed in GRAPH_SEEDS:

        graph = nx.random_regular_graph(
            d=k,
            n=n,
            seed=graph_seed
        )

        edges = sorted(graph.edges())

        optimum, optimal_assignments = brute_force_maxcut(
            edges, n
        )

        print(f"\n{'=' * 50}")
        print(f"Graph: n={n}, k={k}, seed={graph_seed}")
        print(f"Edges: {len(edges)}")
        print(f"Exact MaxCut optimum: {optimum}")
        print(f"{'=' * 50}")

        for p in DEPTHS:

            depth_results = []

            print(f"\nQAOA depth p={p}")

            for restart in range(1, RESTARTS + 1):

                # Independent, reproducible initialization
                rng = np.random.default_rng(
                    np.random.SeedSequence([
                        OPTIMIZER_SEED,
                        n,
                        graph_seed,
                        p,
                        restart
                    ])
                )

                initial_gammas = rng.uniform(
                    0, np.pi, size=p
                )

                initial_betas = rng.uniform(
                    0, np.pi / 2, size=p
                )

                initial_params = np.concatenate([
                    initial_gammas,
                    initial_betas
                ])

                start_time = time.perf_counter()

                result = optimize_qaoa(
                    edges=edges,
                    n=n,
                    p=p,
                    initial_params=initial_params,
                    max_evals=MAX_EVALS
                )

                runtime = time.perf_counter() - start_time

                expected_cut = -float(result.fun)
                ratio = expected_cut / optimum

                assert -1e-8 <= expected_cut <= optimum + 1e-8

                row = {
                    "algorithm": "Standard QAOA",
                    "optimizer": "COBYLA",
                    "simulation": "ideal_statevector",
                    "n": n,
                    "k": k,
                    "graph_seed": graph_seed,
                    "graph_edges": json.dumps(edges),
                    "depth": p,
                    "restart": restart,
                    "optimizer_seed": OPTIMIZER_SEED,
                    "trainable_parameters": 2 * p,
                    "max_evals": MAX_EVALS,
                    "exact_optimum": optimum,
                    "expected_cut": expected_cut,
                    "approximation_ratio": ratio,
                    "function_evaluations": result.nfev,
                    "optimizer_success": bool(result.success),
                    "optimizer_message": str(result.message),
                    "runtime_seconds": runtime,
                    "logical_rzz_gates": len(edges) * p,
                    "logical_rx_gates": n * p,
                    "initial_parameters": json.dumps(
                        initial_params.tolist()
                    ),
                    "optimized_parameters": json.dumps(
                        result.x.tolist()
                    )
                }

                all_results.append(row)
                depth_results.append(row)

                print(
                    f"  Restart {restart}: "
                    f"ratio={ratio:.6f}, "
                    f"evaluations={result.nfev}, "
                    f"success={result.success}"
                )

            # Summarize this depth and graph
            scores = [
                r["expected_cut"]
                for r in depth_results
            ]

            ratios = [
                r["approximation_ratio"]
                for r in depth_results
            ]

            evaluations = [
                r["function_evaluations"]
                for r in depth_results
            ]

            successes = sum(
                r["optimizer_success"]
                for r in depth_results
            )

            summary = {
                "n": n,
                "k": k,
                "graph_seed": graph_seed,
                "depth": p,
                "restarts": RESTARTS,
                "exact_optimum": optimum,
                "mean_expected_cut": mean(scores),
                "best_expected_cut": max(scores),
                "std_expected_cut": stdev(scores),
                "mean_approximation_ratio": mean(ratios),
                "mean_evaluations": mean(evaluations),
                "successful_runs": successes
            }

            summaries.append(summary)

            print(
                f"  Mean ratio: "
                f"{summary['mean_approximation_ratio']:.6f}"
            )

            print(
                f"  Best cut: "
                f"{summary['best_expected_cut']:.6f}"
            )


# -----------------------------------
# Save results
# -----------------------------------

def save_csv(filename, rows):

    if not rows:
        return

    path = OUTPUT_DIR / filename

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


save_csv(
    "standard_qaoa_pilot_runs.csv",
    all_results
)

save_csv(
    "standard_qaoa_pilot_summary.csv",
    summaries
)

print("\nBenchmark pilot completed!")
print(f"Total optimization runs: {len(all_results)}")
