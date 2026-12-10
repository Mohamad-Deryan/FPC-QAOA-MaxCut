
# CSC689 — Reusable Standard QAOA Core
#
# Algorithm: Farhi, Goldstone, Gutmann (2014)
# Quantum operations: IBM Qiskit
# Classical optimization: SciPy
# Implementation: CSC689 research project

import numpy as np

from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from maxcut_classical import cut_value


def build_qaoa_circuit(edges, n, params):
    """Build standard QAOA for any number of layers."""

    params = np.asarray(params, dtype=float)

    if params.ndim != 1 or params.size == 0 or params.size % 2:
        raise ValueError("Expected an even, nonzero parameter count.")

    p = params.size // 2

    gammas = params[:p]
    betas = params[p:]

    qc = QuantumCircuit(n)
    qc.h(range(n))

    for gamma, beta in zip(gammas, betas):

        for u, v in edges:
            qc.rzz(-float(gamma), u, v)

        for qubit in range(n):
            qc.rx(2 * float(beta), qubit)

    return qc


def exact_expected_cut(edges, n, params):
    """Evaluate expected MaxCut using an ideal statevector."""

    circuit = build_qaoa_circuit(edges, n, params)
    state = Statevector.from_instruction(circuit)

    expectation = 0.0

    for label, probability in state.probabilities_dict().items():
        bitstring = label[::-1]
        expectation += probability * cut_value(edges, bitstring)

    return float(expectation)


def optimize_qaoa(edges, n, p, initial_params, max_evals=600):
    """Optimize standard QAOA using COBYLA."""

    initial_params = np.asarray(initial_params, dtype=float)

    if initial_params.shape != (2 * p,):
        raise ValueError("Expected exactly 2p initial parameters.")

    def objective(params):
        return -exact_expected_cut(edges, n, params)

    result = minimize(
        objective,
        x0=initial_params,
        method="COBYLA",
        options={
            "maxiter": max_evals,
            "rhobeg": 0.25,
            "tol": 1e-6
        }
    )

    return result


if __name__ == "__main__":

    # Validation against our previous four-vertex test
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    n = 4

    parameters = [np.pi / 4, np.pi / 8]

    score = exact_expected_cut(edges, n, parameters)

    print(f"Four-vertex validation score: {score:.6f}")

    assert abs(score - 3.0) < 1e-9

    print("Reusable QAOA core validated!")
