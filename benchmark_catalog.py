
# CSC689 — Non-Isomorphic Graph Benchmark Pilot
#
# QAOA: Farhi, Goldstone & Gutmann (2014)
# Graph generation: NetworkX
# Optimization: SciPy COBYLA
# Benchmark implementation: CSC689 research project

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from graph_instances import generate_unique_graphs
from qaoa_core import optimize_qaoa


# Experiment settings
GRAPH_TARGETS = {6: 2, 8: 2}
DEPTHS = [1, 3]
RESTARTS = 2
MAX_EVALS = 300
OPTIMIZER_SEED = 2026

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

runs = []
summaries = []


for n, graph_count in GRAPH_TARGETS.items():

    graphs = generate_unique_graphs(n, graph_count)

    for graph_index, graph_info in enumerate(graphs, start=1):

        edges = graph_info["edges"]
        optimum = graph_info["optimum"]
        graph_seed = graph_info["seed"]
        graph_id = f"n{n}_graph{graph_index}"

        print(f"\n{'=' * 55}")
        print(f"Graph: {graph_id}")
        print(f"Original seed: {graph_seed}")
        print(f"Vertices: {n}")
        print(f"Degree: {graph_info['k']}")
        print(f"Edges: {len(edges)}")
        print(f"Exact optimum: {optimum}")

        for p in DEPTHS:

            depth_runs = []

            print(f"\nQAOA depth p={p}")

            for restart in range(1, RESTARTS + 1):

                # Reproducible initialization
                rng = np.random.default_rng(
                    np.random.SeedSequence([
                        OPTIMIZER_SEED,
                        n,
                        graph_seed,
                        p,
                        restart
                    ])
                )

                gammas = rng.uniform(0, np.pi, size=p)
                betas = rng.uniform(0, np.pi / 2, size=p)

                initial_params = np.concatenate(
                    [gammas, betas]
                )

                result = optimize_qaoa(
                    edges=edges,
                    n=n,
                    p=p,
                    initial_params=initial_params,
                    max_evals=MAX_EVALS
                )

                expected_cut = -float(result.fun)
                ratio = expected_cut / optimum

                assert -1e-8 <= expected_cut <= optimum + 1e-8

                row = {
                    "graph_id": graph_id,
                    "n": n,
                    "degree": graph_info["k"],
                    "graph_seed": graph_seed,
                    "edges": json.dumps(edges),
                    "exact_optimum": optimum,
                    "depth": p,
                    "restart": restart,
                    "optimizer": "COBYLA",
                    "optimizer_seed": OPTIMIZER_SEED,
                    "max_evals": MAX_EVALS,
                    "initial_parameters": json.dumps(
                        initial_params.tolist()
                    ),
                    "optimized_parameters": json.dumps(
                        result.x.tolist()
                    ),
                    "expected_cut": expected_cut,
                    "approximation_ratio": ratio,
                    "evaluations": result.nfev,
                    "success": bool(result.success),
                    "message": str(result.message)
                }

                runs.append(row)
                depth_runs.append(row)

                print(
                    f"  Restart {restart}: "
                    f"ratio={ratio:.6f}, "
                    f"evals={result.nfev}, "
                    f"success={result.success}"
                )

            scores = [r["expected_cut"] for r in depth_runs]
            ratios = [r["approximation_ratio"] for r in depth_runs]

            summary = {
                "graph_id": graph_id,
                "n": n,
                "graph_seed": graph_seed,
                "depth": p,
                "restarts": RESTARTS,
                "mean_cut": mean(scores),
                "best_cut": max(scores),
                "std_cut": stdev(scores),
                "mean_ratio": mean(ratios),
                "mean_evaluations": mean(
                    r["evaluations"] for r in depth_runs
                ),
                "successful_runs": sum(
                    r["success"] for r in depth_runs
                )
            }

            summaries.append(summary)

            print(
                f"  Mean ratio: {summary['mean_ratio']:.6f}"
            )


def save_csv(filename, rows):

    path = OUTPUT_DIR / filename

    with path.open(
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


save_csv("catalog_pilot_runs.csv", runs)
save_csv("catalog_pilot_summary.csv", summaries)

assert len(runs) == 16
assert len(summaries) == 8

print("\nCatalog benchmark validation passed!")
print(f"Optimization runs: {len(runs)}")
print(f"Graph/depth summaries: {len(summaries)}")
