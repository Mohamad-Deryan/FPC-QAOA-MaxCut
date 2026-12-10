
# CSC689 — Original FPC-QAOA Circuit
#
# Research basis:
# Saavedra-Pino et al. (2026), EPJ Quantum Technology
# DOI: 10.1140/epjqt/s40507-026-00548-1
# Equations (5)-(9), (14), Appendix A
#
# Scheduling: our fpc_schedules.py
# Circuit gates: IBM Qiskit
# Implementation: CSC689 research project

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from fpc_schedules import build_fpc_schedules
from maxcut_classical import cut_value, brute_force_maxcut


def build_fpc_qaoa_circuit(
    edges, n, params, N, T=1.0, epsilon=1.0
):
    """Construct an FPC-QAOA circuit for unweighted MaxCut."""

    if N < 1 or not isinstance(N, int):
        raise ValueError("N must be a positive integer.")

    if T <= 0 or epsilon <= 0:
        raise ValueError("T and epsilon must be positive.")

    # Construct three interpolated schedules
    F1, F2, F3 = build_fpc_schedules(params)

    delta_t = T / N

    qc = QuantumCircuit(n)

    # Ground state of the initial Hamiltonian
    qc.h(range(n))

    # Apply N digitized evolution steps
    for j in range(N):

        # Normalized midpoint of this Trotter step
        s = (j + 0.5) / N

        f1 = float(F1(s))
        f2 = float(F2(s))
        f3 = float(F3(s))

        # Problem Hamiltonian:
        # Hp = -HC = 1/2 sum_edges (ZuZv - I)
        # Identity terms contribute only global phase.
        for u, v in edges:
            qc.rzz(delta_t * f2, u, v)

        # Original MaxCut auxiliary Hamiltonian:
        # Haux = sum_j Zj (uniform coefficients)
        for qubit in range(n):
            qc.rz(2 * delta_t * f3, qubit)

        # Initial Hamiltonian:
        # Hi = -epsilon * sum_j Xj
        for qubit in range(n):
            qc.rx(-2 * epsilon * delta_t * f1, qubit)

    return qc


def exact_fpc_expected_cut(edges, n, params, N, T=1.0):
    """Evaluate the ideal expected MaxCut score."""

    circuit = build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )

    state = Statevector.from_instruction(circuit)

    expected_cut = 0.0

    for label, probability in state.probabilities_dict().items():

        bits = label[::-1]

        expected_cut += probability * cut_value(edges, bits)

    return float(expected_cut)


if __name__ == "__main__":

    print("========== FPC-QAOA CIRCUIT VALIDATION ==========")

    # Our previously validated four-vertex graph
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    n = 4

    optimum, _ = brute_force_maxcut(edges, n)

    # One trainable control point per schedule
    params = np.array([0.7, 0.4, 0.5])

    print(f"Vertices: {n}")
    print(f"Edges: {len(edges)}")
    print(f"Exact MaxCut optimum: {optimum}")

    for N in [3, 5, 10]:

        circuit = build_fpc_qaoa_circuit(
            edges, n, params, N
        )

        state = Statevector.from_instruction(circuit)

        expected_cut = exact_fpc_expected_cut(
            edges, n, params, N
        )

        ratio = expected_cut / optimum

        # Verify valid quantum state and cut score
        assert np.isclose(np.linalg.norm(state.data), 1.0)
        assert -1e-9 <= expected_cut <= optimum + 1e-9

        # Verify expected gate counts
        counts = circuit.count_ops()

        assert counts.get("rzz", 0) == len(edges) * N
        assert counts.get("rz", 0) == n * N
        assert counts.get("rx", 0) == n * N

        print(f"\nTrotter steps N = {N}")
        print(f"Trainable parameters: {len(params)}")
        print(f"RZZ gates: {counts.get('rzz', 0)}")
        print(f"RZ gates: {counts.get('rz', 0)}")
        print(f"RX gates: {counts.get('rx', 0)}")
        print(f"Circuit depth: {circuit.depth()}")
        print(f"Expected cut: {expected_cut:.6f}")
        print(f"Approximation ratio: {ratio:.6f}")

    print("\nFPC-QAOA circuit validation passed!")
