
# CSC689 — Four-Optimizer FPC-QAOA Ideal Pilot
# Fixed CVaR alpha = 0.95
# Bounded optimization on [0, 1]^3

import csv
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit.quantum_info import Statevector

from graph_instances import generate_unique_graphs
from fpc_qaoa import build_fpc_qaoa_circuit
from cvar_objective import cvar_cut_from_counts
from maxcut_classical import cut_value


ALPHA = 0.95
N = 5
T = 4.0
MAX_EVALS = 120

METHODS = ["COBYLA", "Nelder-Mead", "Powell", "SPSA"]

STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
]

OUTPUT = Path("results/fpc_four_optimizer_ideal_pilot.csv")

if OUTPUT.exists():
    raise FileExistsError(f"Preserving existing result: {OUTPUT}")

graph = generate_unique_graphs(6, target_count=1)[0]

edges = graph["edges"]
n = graph["n"]
optimum = graph["optimum"]


def evaluate(params):
    params = np.asarray(params, dtype=float)

    circuit = build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )

    probabilities = Statevector.from_instruction(
        circuit
    ).probabilities_dict()

    mean = 0.0
    p_opt = 0.0

    for label, probability in probabilities.items():
        score = cut_value(edges, label[::-1])
        mean += probability * score

        if score == optimum:
            p_opt += probability

    cvar = cvar_cut_from_counts(
        probabilities, edges, alpha=ALPHA
    )

    return float(mean), float(p_opt), float(cvar)


def optimize(initial, method, seed):
    rng = np.random.default_rng(seed)

    evaluations = 0
    best_loss = float("inf")
    best_params = initial.copy()

    def objective(params):
        nonlocal evaluations, best_loss, best_params

        if evaluations >= MAX_EVALS:
            raise RuntimeError("Evaluation budget exceeded")

        params = np.clip(
            np.asarray(params, dtype=float), 0.0, 1.0
        )

        _, _, cvar = evaluate(params)
        loss = -cvar

        evaluations += 1

        if loss < best_loss - 1e-12:
            best_loss = loss
            best_params = params.copy()

        return loss

    start_time = time.perf_counter()

    if method == "SPSA":
        params = initial.copy()
        objective(params)

        iterations = (MAX_EVALS - 2) // 2

        a = 0.4
        c = 0.1
        A = 0.1 * iterations

        for t in range(1, iterations + 1):
            a_t = a / ((t + A) ** 0.602)
            c_t = c / (t ** 0.101)

            delta = rng.choice(
                [-1.0, 1.0], size=len(params)
            )

            plus = np.clip(params + c_t * delta, 0, 1)
            minus = np.clip(params - c_t * delta, 0, 1)

            f_plus = objective(plus)
            f_minus = objective(minus)

            gradient = (
                (f_plus - f_minus) / (2 * c_t)
            ) * delta

            params = np.clip(
                params - a_t * gradient, 0, 1
            )

        objective(params)

        success = None
        message = "SPSA fixed-budget pilot completed"

    else:
        if method == "COBYLA":
            options = {
                "maxiter": MAX_EVALS,
                "rhobeg": 0.2,
                "tol": 1e-5,
            }
        elif method == "Nelder-Mead":
            options = {
                "maxfev": MAX_EVALS,
                "xatol": 1e-6,
                "fatol": 1e-8,
            }
        elif method == "Powell":
            options = {
                "maxfev": MAX_EVALS,
                "xtol": 1e-6,
                "ftol": 1e-8,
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

        success = bool(result.success)
        message = str(result.message)

    runtime = time.perf_counter() - start_time

    mean, p_opt, cvar = evaluate(best_params)

    assert evaluations <= MAX_EVALS
    assert np.all(best_params >= 0)
    assert np.all(best_params <= 1)
    assert 0 <= mean <= optimum + 1e-9
    assert np.isclose(cvar, -best_loss, atol=1e-9)

    return {
        "mean": mean,
        "p_opt": p_opt,
        "cvar": cvar,
        "parameters": best_params.tolist(),
        "evaluations": evaluations,
        "runtime": runtime,
        "success": success,
        "message": message,
    }


print("========== FPC FOUR-OPTIMIZER IDEAL PILOT ==========")
print(f"Graph: n={n}, seed={graph['seed']}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"FPC: N={N}, T={T}, parameters=3")
print(f"CVaR alpha: {ALPHA}")
print(f"Max evaluations: {MAX_EVALS}")
print(f"Restarts: {len(STARTS)}")

rows = []

for method in METHODS:
    print(f"\n========== {method} ==========")

    for restart, initial in enumerate(STARTS):
        result = optimize(
            initial,
            method,
            seed=20261030 + restart,
        )

        ratio = result["mean"] / optimum

        row = {
            "graph_id": "n6_seed0",
            "method": method,
            "restart": restart,
            "alpha": ALPHA,
            "FPC_N": N,
            "FPC_T": T,
            "initial_parameters": repr(initial.tolist()),
            "best_parameters": repr(result["parameters"]),
            "mean_cut": result["mean"],
            "approximation_ratio": ratio,
            "optimal_probability": result["p_opt"],
            "exact_cvar": result["cvar"],
            "evaluations": result["evaluations"],
            "runtime_seconds": result["runtime"],
            "success": result["success"],
            "message": result["message"],
        }

        rows.append(row)

        print(
            f"Restart {restart}: "
            f"ratio={ratio:.6f} | "
            f"P(opt)={result['p_opt']:.6f} | "
            f"CVaR={result['cvar']:.6f} | "
            f"evals={result['evaluations']}"
        )


print("\n========== OPTIMIZER SUMMARY ==========")

for method in METHODS:
    selected = [
        row for row in rows if row["method"] == method
    ]

    ratios = np.array([
        row["approximation_ratio"] for row in selected
    ])

    print(
        f"{method}: "
        f"mean_ratio={ratios.mean():.6f} | "
        f"std={ratios.std(ddof=1):.6f} | "
        f"best_ratio={ratios.max():.6f} | "
        f"mean_evals={np.mean([r['evaluations'] for r in selected]):.1f}"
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
print("Four-optimizer ideal FPC pilot completed!")
