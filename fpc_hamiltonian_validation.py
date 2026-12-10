
# CSC689 — Independent FPC-QAOA Hamiltonian Validation
#
# Research basis:
# Saavedra-Pino et al. (2026), FPC-QAOA
#
# Matrix exponentiation: SciPy
# Circuit implementation: our fpc_qaoa.py
# Independent validation: CSC689 research project

import numpy as np

from scipy.linalg import expm
from qiskit.quantum_info import Statevector

from fpc_schedules import build_fpc_schedules
from fpc_qaoa import build_fpc_qaoa_circuit


I = np.eye(2, dtype=complex)

X = np.array([
    [0, 1],
    [1, 0]
], dtype=complex)

Z = np.array([
    [1, 0],
    [0, -1]
], dtype=complex)


def pauli_operator(n, pauli, targets):
    """Construct a multi-qubit Pauli matrix."""

    matrices = [
        pauli if qubit in targets else I
        for qubit in range(n - 1, -1, -1)
    ]

    result = matrices[0]

    for matrix in matrices[1:]:
        result = np.kron(result, matrix)

    return result


def reference_evolution(edges, n, params, N, T=1.0, epsilon=1.0):
    """Calculate digitized FPC evolution directly from matrices."""

    dimension = 2 ** n

    # Initial Hamiltonian: Hi = -epsilon sum(Xj)
    H_i = np.zeros((dimension, dimension), dtype=complex)

    for qubit in range(n):
        H_i -= epsilon * pauli_operator(n, X, {qubit})

    # Problem Hamiltonian: Hp = -HC
    H_p = -0.5 * len(edges) * np.eye(
        dimension, dtype=complex
    )

    for u, v in edges:
        H_p += 0.5 * pauli_operator(n, Z, {u, v})

    # Original MaxCut auxiliary: Haux = sum(Zj)
    H_aux = np.zeros((dimension, dimension), dtype=complex)

    for qubit in range(n):
        H_aux += pauli_operator(n, Z, {qubit})

    # Initial state: |+> tensor product n times
    state = np.ones(dimension, dtype=complex) / np.sqrt(dimension)

    F1, F2, F3 = build_fpc_schedules(params)

    dt = T / N

    for j in range(N):

        s = (j + 0.5) / N

        f1 = float(F1(s))
        f2 = float(F2(s))
        f3 = float(F3(s))

        # Independently calculate the evolution operators
        U_problem = expm(-1j * dt * f2 * H_p)
        U_aux = expm(-1j * dt * f3 * H_aux)
        U_initial = expm(-1j * dt * f1 * H_i)

        # Apply problem, auxiliary, then initial evolution
        state = U_initial @ (U_aux @ (U_problem @ state))

    return state


print("========== FPC HAMILTONIAN VALIDATION ==========")

params = np.array([0.7, 0.4, 0.5])

test_graphs = [
    (2, [(0, 1)]),
    (4, [(0, 1), (0, 2), (1, 3), (2, 3)])
]

for n, edges in test_graphs:

    for N in [3, 5, 10]:

        # Actual Qiskit circuit
        circuit = build_fpc_qaoa_circuit(
            edges, n, params, N
        )

        circuit_state = Statevector.from_instruction(circuit).data

        # Independent matrix calculation
        reference_state = reference_evolution(
            edges, n, params, N
        )

        # Fidelity ignores physically irrelevant global phase
        fidelity = abs(
            np.vdot(reference_state, circuit_state)
        ) ** 2

        probability_error = np.max(
            np.abs(
                np.abs(reference_state) ** 2
                - np.abs(circuit_state) ** 2
            )
        )

        print(f"\nn={n}, N={N}")
        print(f"State fidelity: {fidelity:.12f}")
        print(f"Maximum probability error: {probability_error:.12e}")

        assert np.isclose(fidelity, 1.0, atol=1e-10)
        assert probability_error < 1e-10

print("\nIndependent FPC Hamiltonian validation passed!")
