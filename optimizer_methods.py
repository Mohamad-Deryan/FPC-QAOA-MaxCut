
# CSC689 — Classical Optimizers for QAOA
#
# QAOA objective: Our qaoa_core.py
# COBYLA, Powell, Nelder-Mead: SciPy
# SPSA: Project implementation of Spall's method (1992)
#
# This is an initial optimizer validation, not the final benchmark.

import time

import numpy as np
import networkx as nx

from scipy.optimize import minimize

from qaoa_core import exact_expected_cut
from maxcut_classical import brute_force_maxcut


def optimize_with_method(
    edges, n, initial_params, method,
    max_evals=200, seed=2026,
    score_function=None
):
    """Optimize QAOA using a specified classical method."""

    initial_params = np.asarray(
        initial_params, dtype=float
    )

    evaluations = 0
    best_loss = float("inf")
    best_params = initial_params.copy()

    def objective(params):
        nonlocal evaluations, best_loss, best_params

        if score_function is None:
            cut = exact_expected_cut(edges, n, params)
        else:
            cut = score_function(edges, n, params)

        loss = -float(cut)

        evaluations += 1

        if loss < best_loss:
            best_loss = float(loss)
            best_params = np.array(params, copy=True)

        return loss

    start = time.perf_counter()

    if method == "SPSA":

        rng = np.random.default_rng(seed)
        params = initial_params.copy()

        # Initial objective evaluation
        objective(params)

        iterations = (max_evals - 2) // 2

        # Initial SPSA hyperparameters for this pilot
        a = 0.4
        c = 0.1
        A = 0.1 * iterations
        alpha = 0.602
        gamma = 0.101

        for t in range(1, iterations + 1):

            a_t = a / ((t + A) ** alpha)
            c_t = c / (t ** gamma)

            delta = rng.choice(
                [-1.0, 1.0],
                size=len(params)
            )

            loss_plus = objective(
                params + c_t * delta
            )

            loss_minus = objective(
                params - c_t * delta
            )

            gradient = (
                (loss_plus - loss_minus)
                / (2 * c_t)
            ) * delta

            params = params - a_t * gradient

        # Evaluate the final SPSA iterate
        objective(params)

        success = None
        message = "SPSA fixed-budget pilot completed"

    else:

        if method == "COBYLA":
            options = {
                "maxiter": max_evals,
                "rhobeg": 0.25,
                "tol": 1e-6
            }

        elif method == "Nelder-Mead":
            options = {
                "maxfev": max_evals,
                "xatol": 1e-6,
                "fatol": 1e-8
            }

        elif method == "Powell":
            options = {
                "maxfev": max_evals,
                "xtol": 1e-6,
                "ftol": 1e-8
            }

        else:
            raise ValueError(
                f"Unsupported optimizer: {method}"
            )

        result = minimize(
            objective,
            x0=initial_params,
            method=method,
            options=options
        )

        success = bool(result.success)
        message = str(result.message)

    runtime = time.perf_counter() - start

    return {
        "method": method,
        "best_cut": -best_loss,
        "best_params": best_params,
        "evaluations": evaluations,
        "success": success,
        "message": message,
        "runtime_seconds": runtime
    }


if __name__ == "__main__":

    print("========== OPTIMIZER SMOKE TEST ==========")

    n = 6
    k = 3
    graph_seed = 0

    graph = nx.random_regular_graph(
        d=k, n=n, seed=graph_seed
    )

    edges = sorted(graph.edges())

    optimum, _ = brute_force_maxcut(edges, n)

    # Same starting angles for every optimizer
    initial_params = [0.6, 0.35]

    methods = [
        "COBYLA",
        "Nelder-Mead",
        "Powell",
        "SPSA"
    ]

    print(f"Graph: n={n}, k={k}, seed={graph_seed}")
    print(f"Exact MaxCut optimum: {optimum}")

    for method in methods:

        result = optimize_with_method(
            edges=edges,
            n=n,
            initial_params=initial_params,
            method=method,
            max_evals=200,
            seed=2026
        )

        ratio = result["best_cut"] / optimum

        assert 0 <= ratio <= 1 + 1e-9
        assert result["evaluations"] <= 200

        print(f"\nOptimizer: {method}")
        print(f"Best expected cut: {result['best_cut']:.6f}")
        print(f"Approximation ratio: {ratio:.6f}")
        print(f"Evaluations: {result['evaluations']}")
        print(f"Runtime: {result['runtime_seconds']:.3f}s")
        print(f"Success: {result['success']}")
        print(f"Message: {result['message']}")

    print("\nAll four optimizer tests completed!")
