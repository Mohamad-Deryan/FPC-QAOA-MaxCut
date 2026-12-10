
# CSC689 — FPC-QAOA CVaR Alpha Optimization Pilot
# Purpose: characterize CVaR saturation during training.
# Does not modify existing experiments or results.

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


# Fixed pilot configuration
N_VERTICES = 6
GRAPH_SEED = 1
FPC_N = 5
FPC_T = 4.0

SHOTS = 10000
MAX_EVALS = 120

ALPHAS = [0.25, 0.50, 0.75, 0.90, 0.95, 1.0]

STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
]

OUTPUT = Path("results/fpc_cvar_alpha_pilot.csv")


# Reuse the validated graph catalog
catalog = generate_unique_graphs(
    N_VERTICES, target_count=2
)

graph = next(
    item for item in catalog
    if item["seed"] == GRAPH_SEED
)

edges = graph["edges"]
optimum = graph["optimum"]

assert optimum == 9

simulator = AerSimulator(method="statevector")


def make_circuit(params):
    return build_fpc_qaoa_circuit(
        edges,
        N_VERTICES,
        params,
        FPC_N,
        T=FPC_T
    )


def exact_metrics(params, alpha):
    probabilities = Statevector.from_instruction(
        make_circuit(params)
    ).probabilities_dict()

    mean = 0.0
    p_opt = 0.0

    for label, probability in probabilities.items():
        score = cut_value(edges, label[::-1])

        mean += probability * score

        if score == optimum:
            p_opt += probability

    cvar = cvar_cut_from_counts(
        probabilities,
        edges,
        alpha=alpha
    )

    return float(mean), float(p_opt), float(cvar)


def sampled_cvar(params, alpha, seed):
    circuit = make_circuit(params)
    circuit.measure_all()

    counts = simulator.run(
        circuit,
        shots=SHOTS,
        seed_simulator=seed
    ).result().get_counts()

    return cvar_cut_from_counts(
        counts,
        edges,
        alpha=alpha
    )


print("========== FPC CVaR ALPHA OPTIMIZATION ==========")
print(f"Graph: n={N_VERTICES}, seed={GRAPH_SEED}")
print(f"MaxCut optimum: {optimum}")
print(f"FPC: N={FPC_N}, T={FPC_T}")
print(f"Shots per evaluation: {SHOTS}")
print(f"Evaluation budget: {MAX_EVALS}")
print(f"Number of starts: {len(STARTS)}")

rows = []


for alpha in ALPHAS:

    print(f"\n========== CVaR alpha={alpha:.2f} ==========")

    for restart, initial in enumerate(STARTS):

        # Same seed sequence for each alpha at a given restart.
        rng = np.random.default_rng(20261030 + restart)

        initial_mean, initial_popt, initial_cvar = (
            exact_metrics(initial, alpha)
        )

        evaluations = [0]

        def objective(params):
            evaluations[0] += 1

            seed = int(rng.integers(1, 2**31 - 1))

            return -sampled_cvar(
                params,
                alpha,
                seed
            )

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

        final_mean, final_popt, final_cvar = (
            exact_metrics(result.x, alpha)
        )

        saturated_initial = (
            initial_popt >= alpha - 1e-10
        )

        saturated_final = (
            final_popt >= alpha - 1e-10
        )

        assert result.nfev == evaluations[0]
        assert evaluations[0] <= MAX_EVALS

        row = {
            "alpha": alpha,
            "restart": restart,
            "initial_parameters": repr(initial.tolist()),
            "final_parameters": repr(result.x.tolist()),
            "initial_mean": initial_mean,
            "initial_popt": initial_popt,
            "initial_cvar": initial_cvar,
            "initial_saturated": saturated_initial,
            "final_mean": final_mean,
            "approximation_ratio": final_mean / optimum,
            "final_popt": final_popt,
            "final_cvar": final_cvar,
            "final_saturated": saturated_final,
            "evaluations": evaluations[0],
            "optimizer_success": bool(result.success),
            "optimizer_message": str(result.message),
            "runtime_seconds": runtime,
        }

        rows.append(row)

        print(
            f"Restart {restart} | "
            f"ratio={final_mean / optimum:.6f} | "
            f"P(opt)={final_popt:.6f} | "
            f"CVaR={final_cvar:.6f} | "
            f"evals={evaluations[0]} | "
            f"initial_plateau={saturated_initial} | "
            f"final_plateau={saturated_final}"
        )


OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n========== ALPHA SUMMARY ==========")

for alpha in ALPHAS:
    matching = [
        row for row in rows
        if row["alpha"] == alpha
    ]

    ratios = [
        row["approximation_ratio"]
        for row in matching
    ]

    plateau_count = sum(
        row["final_saturated"]
        for row in matching
    )

    print(
        f"alpha={alpha:.2f} | "
        f"mean_ratio={np.mean(ratios):.6f} | "
        f"std={np.std(ratios, ddof=1):.6f} | "
        f"plateaus={plateau_count}/{len(matching)} | "
        f"mean_evals={np.mean([r['evaluations'] for r in matching]):.1f}"
    )


print(f"\nSaved: {OUTPUT}")
print("FPC CVaR alpha optimization pilot completed!")
