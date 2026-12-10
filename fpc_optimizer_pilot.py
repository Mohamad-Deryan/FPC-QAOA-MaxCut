
# CSC689 — FPC-QAOA Optimization Pilot
#
# Research basis: Saavedra-Pino et al. (2026)
# Optimizer: SciPy COBYLA
# CVaR: Barkoutsos et al. (2020)
# Implementation: CSC689 research project

import numpy as np

from scipy.optimize import minimize
from qiskit.quantum_info import Statevector

from fpc_qaoa import (
    build_fpc_qaoa_circuit,
    exact_fpc_expected_cut
)
from cvar_objective import cvar_cut_from_counts
from maxcut_classical import brute_force_maxcut


# Four-vertex MaxCut test graph
edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
n = 4

optimum, _ = brute_force_maxcut(edges, n)

# One control point per schedule = 3 trainable parameters
initial_params = np.array([0.7, 0.4, 0.5])

T = 1.0
MAX_EVALS = 150


def evaluate_fpc(params, N, alpha):
    """Calculate exact mean cut and upper-tail CVaR."""

    circuit = build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )

    state = Statevector.from_instruction(circuit)
    probabilities = state.probabilities_dict()

    mean_cut = exact_fpc_expected_cut(
        edges, n, params, N, T=T
    )

    cvar_cut = cvar_cut_from_counts(
        probabilities, edges, alpha=alpha
    )

    return mean_cut, cvar_cut


print("========== FPC-QAOA OPTIMIZATION PILOT ==========")
print(f"Exact MaxCut optimum: {optimum}")
print(f"Evolution time T: {T}")
print(f"Trainable parameters: {len(initial_params)}")


for N in [3, 5]:

    for alpha in [1.0, 0.25]:

        print(f"\n----- N={N}, CVaR alpha={alpha} -----")

        initial_mean, initial_cvar = evaluate_fpc(
            initial_params, N, alpha
        )

        def objective(params):
            _, cvar_value = evaluate_fpc(
                params, N, alpha
            )

            # Maximize CVaR by minimizing its negative
            return -cvar_value

        result = minimize(
            objective,
            x0=initial_params.copy(),
            method="COBYLA",
            bounds=[(0.0, 1.0)] * len(initial_params),
            options={
                "maxiter": MAX_EVALS,
                "rhobeg": 0.2,
                "tol": 1e-5
            }
        )

        optimized_params = result.x

        final_mean, final_cvar = evaluate_fpc(
            optimized_params, N, alpha
        )

        ratio = final_mean / optimum

        assert -1e-9 <= final_mean <= optimum + 1e-9
        assert final_cvar >= final_mean - 1e-9
        assert result.nfev <= MAX_EVALS

        print(f"Initial mean cut: {initial_mean:.6f}")
        print(f"Initial CVaR cut: {initial_cvar:.6f}")

        print(f"Optimized parameters: {optimized_params}")

        print(f"Final mean cut: {final_mean:.6f}")
        print(f"Final CVaR cut: {final_cvar:.6f}")

        print(f"Mean-cut approximation ratio: {ratio:.6f}")

        print(f"Function evaluations: {result.nfev}")
        print(f"Optimizer success: {result.success}")
        print(f"Optimizer message: {result.message}")

print("\nFPC-QAOA optimization pilot completed!")
