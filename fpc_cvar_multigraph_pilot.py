
# CSC689 — Multi-Graph CVaR Alpha Pilot
# Validate CVaR behavior beyond a single MaxCut graph.
# Preserve all previous scripts and results.

import csv
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from graph_instances import generate_unique_graphs
from fpc_qaoa import build_fpc_qaoa_circuit
from cvar_objective import cvar_cut_from_counts
from maxcut_classical import cut_value


ALPHAS = [0.75, 0.90, 0.95, 1.0]

FPC_N = 5
FPC_T = 4.0
SHOTS = 10000
MAX_EVALS = 120

STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
]

OUTPUT = Path(
    "results/fpc_cvar_multigraph_pilot.csv"
)

# Protect previous results from accidental overwriting.
if OUTPUT.exists():
    raise FileExistsError(
        f"{OUTPUT} already exists. Preserve it before rerunning."
    )

# One n=6 graph not used in the earlier alpha pilot,
# plus two non-isomorphic n=8 graphs.
graphs = (
    generate_unique_graphs(6, target_count=1)
    + generate_unique_graphs(8, target_count=2)
)

simulator = AerSimulator(method="statevector")
rows = []


def make_circuit(edges, n, params):
    return build_fpc_qaoa_circuit(
        edges, n, params, FPC_N, T=FPC_T
    )


def exact_metrics(edges, n, optimum, params):
    circuit = make_circuit(edges, n, params)

    probabilities = Statevector.from_instruction(
        circuit
    ).probabilities()

    scores = np.array([
        cut_value(
            edges,
            format(index, f"0{n}b")[::-1]
        )
        for index in range(2 ** n)
    ], dtype=float)

    mean = float(np.dot(probabilities, scores))
    p_opt = float(
        probabilities[scores == optimum].sum()
    )

    return mean, p_opt


def sampled_cvar(edges, n, params, alpha, seed):
    circuit = make_circuit(edges, n, params)
    circuit.measure_all()

    counts = simulator.run(
        circuit,
        shots=SHOTS,
        seed_simulator=seed
    ).result().get_counts()

    return cvar_cut_from_counts(
        counts, edges, alpha=alpha
    )


print("========== MULTI-GRAPH CVaR PILOT ==========")
print(f"Graph count: {len(graphs)}")
print(f"Alpha values: {ALPHAS}")
print(f"Starts per alpha per graph: {len(STARTS)}")
print(f"FPC N={FPC_N}, T={FPC_T}")
print(f"Training shots: {SHOTS}")
print(f"Maximum evaluations: {MAX_EVALS}")


for graph in graphs:
    n = graph["n"]
    edges = graph["edges"]
    graph_seed = graph["seed"]
    optimum = graph["optimum"]
    graph_id = f"n{n}_seed{graph_seed}"

    print(f"\n========== GRAPH {graph_id} ==========")
    print(f"Edges: {len(edges)}")
    print(f"MaxCut optimum: {optimum}")

    for alpha in ALPHAS:

        print(f"\n--- alpha={alpha:.2f} ---")

        for restart, initial in enumerate(STARTS):

            # Matched seed sequence across alpha settings.
            rng_seed = (
                20261030 + 1000 * n
                + 10 * graph_seed + restart
            )

            rng = np.random.default_rng(rng_seed)
            evaluations = [0]

            initial_mean, initial_popt = exact_metrics(
                edges, n, optimum, initial
            )

            def objective(params):
                evaluations[0] += 1

                seed = int(
                    rng.integers(1, 2**31 - 1)
                )

                score = sampled_cvar(
                    edges, n, params, alpha, seed
                )

                return -score

            start_time = time.perf_counter()

            result = minimize(
                objective,
                x0=initial.copy(),
                method="COBYLA",
                bounds=[(0.0, 1.0)] * 3,
                options={
                    "maxiter": MAX_EVALS,
                    "rhobeg": 0.2,
                    "tol": 1e-5
                }
            )

            runtime = time.perf_counter() - start_time

            final_mean, final_popt = exact_metrics(
                edges, n, optimum, result.x
            )

            initial_plateau = (
                initial_popt >= alpha - 1e-10
            )

            final_plateau = (
                final_popt >= alpha - 1e-10
            )

            assert evaluations[0] == result.nfev
            assert evaluations[0] <= MAX_EVALS
            assert 0 <= final_mean <= optimum + 1e-9

            row = {
                "graph_id": graph_id,
                "n": n,
                "graph_seed": graph_seed,
                "optimum": optimum,
                "alpha": alpha,
                "restart": restart,
                "initial_parameters": repr(
                    initial.tolist()
                ),
                "final_parameters": repr(
                    result.x.tolist()
                ),
                "initial_ratio": initial_mean / optimum,
                "initial_popt": initial_popt,
                "initial_plateau": initial_plateau,
                "final_mean": final_mean,
                "approximation_ratio": final_mean / optimum,
                "final_popt": final_popt,
                "final_plateau": final_plateau,
                "evaluations": evaluations[0],
                "success": bool(result.success),
                "optimizer_message": str(result.message),
                "runtime_seconds": runtime
            }

            rows.append(row)

            print(
                f"Restart {restart}: "
                f"ratio={final_mean / optimum:.6f} | "
                f"P(opt)={final_popt:.6f} | "
                f"evals={evaluations[0]} | "
                f"plateau={final_plateau}"
            )


print("\n========== AGGREGATE SUMMARY ==========")

for alpha in ALPHAS:

    selected = [
        row for row in rows
        if row["alpha"] == alpha
    ]

    ratios = np.array([
        row["approximation_ratio"]
        for row in selected
    ])

    plateau_count = sum(
        row["final_plateau"]
        for row in selected
    )

    print(
        f"alpha={alpha:.2f} | "
        f"mean_ratio={ratios.mean():.6f} | "
        f"std={ratios.std(ddof=1):.6f} | "
        f"plateaus={plateau_count}/{len(selected)} | "
        f"mean_evals={np.mean([r['evaluations'] for r in selected]):.1f}"
    )


print("\n========== PAIRED COMPARISON AGAINST ALPHA=1 ==========")

reference = {
    (r["graph_id"], r["restart"]): r
    for r in rows
    if r["alpha"] == 1.0
}

for alpha in ALPHAS[:-1]:

    differences = []

    for row in rows:
        if row["alpha"] != alpha:
            continue

        key = (row["graph_id"], row["restart"])

        differences.append(
            row["approximation_ratio"]
            - reference[key]["approximation_ratio"]
        )

    differences = np.array(differences)

    print(
        f"alpha={alpha:.2f} | "
        f"mean_delta={differences.mean():+.6f} | "
        f"wins={int(np.sum(differences > 0))}/{len(differences)}"
    )


OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)


print(f"\nSaved: {OUTPUT}")
print("Multi-graph CVaR pilot completed!")
