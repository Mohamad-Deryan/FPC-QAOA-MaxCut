
# CSC689 — Four-Optimizer FPC Finite-Shot Pilot
# Compare against the previous ideal-simulation pilot.
# Existing files and results remain unchanged.

import csv
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from graph_instances import generate_unique_graphs
from fpc_qaoa import build_fpc_qaoa_circuit
from cvar_objective import (
    cvar_cut_from_counts,
    mean_cut_from_counts,
)
from maxcut_classical import cut_value


ALPHA = 0.95
N = 5
T = 4.0
SHOTS = 10000
MAX_EVALS = 120

METHODS = ["COBYLA", "Nelder-Mead", "Powell", "SPSA"]

STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
]

VALIDATION_REPEATS = 3

OUTPUT = Path(
    "results/fpc_four_optimizer_finite_shot_pilot.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Result already exists: {OUTPUT}"
    )

graph = generate_unique_graphs(6, target_count=1)[0]
edges = graph["edges"]
n = graph["n"]
optimum = graph["optimum"]

assert optimum == 7

simulator = AerSimulator(method="statevector")


def make_circuit(params):
    return build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )


def sample_counts(params, seed):
    circuit = make_circuit(params)
    circuit.measure_all()

    result = simulator.run(
        circuit,
        shots=SHOTS,
        seed_simulator=int(seed)
    ).result()

    return result.get_counts()


def exact_metrics(params):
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

    exact_cvar = cvar_cut_from_counts(
        probabilities, edges, alpha=ALPHA
    )

    return float(mean), float(p_opt), float(exact_cvar)


def optimize(initial, method, seed):
    rng = np.random.default_rng(seed)

    evaluations = 0
    best_observed_loss = float("inf")
    best_observed_params = initial.copy()

    def objective(params):
        nonlocal evaluations
        nonlocal best_observed_loss
        nonlocal best_observed_params

        if evaluations >= MAX_EVALS:
            raise RuntimeError(
                "Optimization exceeded evaluation budget"
            )

        params = np.clip(
            np.asarray(params, dtype=float),
            0.0,
            1.0
        )

        sample_seed = int(
            rng.integers(1, 2**31 - 1)
        )

        counts = sample_counts(params, sample_seed)

        sampled_cvar = cvar_cut_from_counts(
            counts, edges, alpha=ALPHA
        )

        loss = -float(sampled_cvar)
        evaluations += 1

        if loss < best_observed_loss - 1e-12:
            best_observed_loss = loss
            best_observed_params = params.copy()

        return loss

    start_time = time.perf_counter()

    if method == "SPSA":
        params = initial.copy()

        objective(params)

        iterations = (MAX_EVALS - 2) // 2

        a = 0.4
        c = 0.1
        A = 0.1 * iterations

        for iteration in range(1, iterations + 1):
            a_t = a / (
                (iteration + A) ** 0.602
            )
            c_t = c / (
                iteration ** 0.101
            )

            delta = rng.choice(
                [-1.0, 1.0],
                size=len(params)
            )

            plus = np.clip(
                params + c_t * delta, 0, 1
            )
            minus = np.clip(
                params - c_t * delta, 0, 1
            )

            f_plus = objective(plus)
            f_minus = objective(minus)

            gradient = (
                (f_plus - f_minus) / (2 * c_t)
            ) * delta

            params = np.clip(
                params - a_t * gradient, 0, 1
            )

        objective(params)

        returned_params = params.copy()
        success = None
        message = "SPSA budget completed"

    else:
        if method == "COBYLA":
            options = {
                "maxiter": MAX_EVALS,
                "rhobeg": 0.2,
                "tol": 1e-5
            }
        elif method == "Nelder-Mead":
            options = {
                "maxfev": MAX_EVALS,
                "xatol": 1e-6,
                "fatol": 1e-8
            }
        elif method == "Powell":
            options = {
                "maxfev": MAX_EVALS,
                "xtol": 1e-6,
                "ftol": 1e-8
            }
        else:
            raise ValueError(method)

        result = minimize(
            objective,
            x0=initial.copy(),
            method=method,
            bounds=[(0.0, 1.0)] * len(initial),
            options=options,
        )

        returned_params = np.clip(
            result.x, 0.0, 1.0
        )

        success = bool(result.success)
        message = str(result.message)

        assert result.nfev == evaluations

    runtime = time.perf_counter() - start_time

    assert evaluations <= MAX_EVALS

    returned_mean, returned_popt, returned_cvar = (
        exact_metrics(returned_params)
    )

    observed_mean, observed_popt, observed_cvar = (
        exact_metrics(best_observed_params)
    )

    # Independent validation of the returned parameters.
    validation_means = []
    validation_cvars = []

    for index in range(VALIDATION_REPEATS):
        validation_seed = (
            900000 + seed * 10 + index
        )

        counts = sample_counts(
            returned_params,
            validation_seed
        )

        validation_means.append(
            mean_cut_from_counts(counts, edges)
        )

        validation_cvars.append(
            cvar_cut_from_counts(
                counts, edges, alpha=ALPHA
            )
        )

    return {
        "returned_params": returned_params.tolist(),
        "returned_mean": returned_mean,
        "returned_popt": returned_popt,
        "returned_cvar": returned_cvar,
        "best_observed_params": best_observed_params.tolist(),
        "best_sampled_cvar": -best_observed_loss,
        "best_observed_exact_mean": observed_mean,
        "best_observed_exact_popt": observed_popt,
        "best_observed_exact_cvar": observed_cvar,
        "validation_mean": float(
            np.mean(validation_means)
        ),
        "validation_cvar": float(
            np.mean(validation_cvars)
        ),
        "evaluations": evaluations,
        "training_shots": evaluations * SHOTS,
        "validation_shots": VALIDATION_REPEATS * SHOTS,
        "runtime": runtime,
        "success": success,
        "message": message,
    }


print("========== FPC FOUR-OPTIMIZER FINITE-SHOT PILOT ==========")
print(f"Graph: n={n}, seed={graph['seed']}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"FPC N={N}, T={T}")
print(f"CVaR alpha: {ALPHA}")
print(f"Training shots per evaluation: {SHOTS}")
print(f"Maximum evaluations: {MAX_EVALS}")
print(f"Restarts: {len(STARTS)}")

rows = []

for method_index, method in enumerate(METHODS):
    print(f"\n========== {method} ==========")

    for restart, initial in enumerate(STARTS):
        result = optimize(
            initial,
            method,
            seed=20261030 + restart
        )

        ratio = result["returned_mean"] / optimum

        row = {
            "graph_id": "n6_seed0",
            "method": method,
            "restart": restart,
            "alpha": ALPHA,
            "FPC_N": N,
            "FPC_T": T,
            "shots_per_evaluation": SHOTS,
            "initial_parameters": repr(initial.tolist()),
            "returned_parameters": repr(
                result["returned_params"]
            ),
            "approximation_ratio": ratio,
            "optimal_probability": result["returned_popt"],
            "exact_cvar": result["returned_cvar"],
            "best_sampled_cvar": result["best_sampled_cvar"],
            "best_observed_exact_ratio": (
                result["best_observed_exact_mean"] / optimum
            ),
            "best_observed_parameters": repr(
                result["best_observed_params"]
            ),
            "validation_sampled_mean": result["validation_mean"],
            "validation_sampled_cvar": result["validation_cvar"],
            "evaluations": result["evaluations"],
            "training_shots": result["training_shots"],
            "validation_shots": result["validation_shots"],
            "runtime_seconds": result["runtime"],
            "success": result["success"],
            "message": result["message"],
        }

        rows.append(row)

        print(
            f"Restart {restart}: "
            f"ratio={ratio:.6f} | "
            f"P(opt)={result['returned_popt']:.6f} | "
            f"CVaR={result['returned_cvar']:.6f} | "
            f"evals={result['evaluations']} | "
            f"best_seen_ratio="
            f"{row['best_observed_exact_ratio']:.6f}"
        )


print("\n========== FINITE-SHOT OPTIMIZER SUMMARY ==========")

for method in METHODS:
    selected = [
        row for row in rows
        if row["method"] == method
    ]

    ratios = np.array([
        row["approximation_ratio"]
        for row in selected
    ])

    print(
        f"{method}: "
        f"mean_ratio={ratios.mean():.6f} | "
        f"std={ratios.std(ddof=1):.6f} | "
        f"mean_evals="
        f"{np.mean([r['evaluations'] for r in selected]):.1f}"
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
print("Four-optimizer finite-shot FPC pilot completed!")
