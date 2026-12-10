
# MaxCut cost Hamiltonian
# Mathematical source: Farhi, Goldstone & Gutmann (2014)
# Qiskit implementation: CSC689 research project

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from maxcut_classical import cut_value


def build_maxcut_hamiltonian(edges, n):
    """
    H_C = sum over edges (I - Z_u Z_v) / 2

    The eigenvalue of H_C for a computational-basis
    bitstring equals its classical MaxCut value.
    """

    # Identity contribution: one +1/2 per edge
    terms = [("I" * n, len(edges) / 2)]

    # Add -1/2 * Z_u Z_v for every edge
    for u, v in edges:
        pauli = ["I"] * n

        # Qiskit Pauli labels use rightmost = qubit 0
        pauli[n - 1 - u] = "Z"
        pauli[n - 1 - v] = "Z"

        terms.append(("".join(pauli), -0.5))

    return SparsePauliOp.from_list(terms).simplify()


# Use our original square graph
edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
n = 4

H_C = build_maxcut_hamiltonian(edges, n)

# Verify that classical and quantum scores agree
for bitstring in ["0000", "0101", "0110", "1001", "1111"]:

    # Prepare the computational-basis state |z>
    qc = QuantumCircuit(n)

    for qubit, bit in enumerate(bitstring):
        if bit == "1":
            qc.x(qubit)

    state = Statevector.from_instruction(qc)

    # Compute the Hamiltonian expectation value
    quantum_score = state.expectation_value(H_C).real

    # Compute the classical score
    classical_score = cut_value(edges, bitstring)

    print(
        f"{bitstring}: Classical = {classical_score}, "
        f"Quantum = {quantum_score:.1f}"
    )

    assert abs(quantum_score - classical_score) < 1e-9

print("All Hamiltonian validation tests passed!")
