
# CSC689 — CVaR Validation with Actual QAOA Measurements
#
# Standard QAOA: Farhi et al. (2014)
# CVaR method: Barkoutsos et al. (2020)
# Simulation: IBM Qiskit Aer
# Implementation: CSC689 research project

import numpy as np

from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from qaoa_core import build_qaoa_circuit, exact_expected_cut
from cvar_objective import (
    mean_cut_from_counts,
    cvar_cut_from_counts
)

# Our validated four-vertex MaxCut graph
edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
n = 4

# One-layer QAOA, previously validated parameters
params = [np.pi / 4, np.pi / 8]

shots = 10000

# Build QAOA circuit
circuit = build_qaoa_circuit(edges, n, params)

# Exact ideal output distribution
state = Statevector.from_instruction(circuit)
exact_probabilities = state.probabilities_dict()

exact_mean = exact_expected_cut(edges, n, params)

# Add measurements to a copy of the circuit
measured_circuit = circuit.copy()
measured_circuit.measure_all()

simulator = AerSimulator()

compiled = transpile(
    measured_circuit,
    simulator,
    optimization_level=0
)

result = simulator.run(
    compiled,
    shots=shots,
    seed_simulator=2026
).result()

counts = result.get_counts()

sampled_mean = mean_cut_from_counts(counts, edges)

print("========== QAOA CVaR VALIDATION ==========")
print(f"Measurement shots: {shots}")
print(f"Exact expected cut: {exact_mean:.6f}")
print(f"Sampled mean cut: {sampled_mean:.6f}")

print("\n----- CVaR Comparison -----")

for alpha in [1.0, 0.75, 0.5, 0.25]:

    exact_cvar = cvar_cut_from_counts(
        exact_probabilities, edges, alpha
    )

    sampled_cvar = cvar_cut_from_counts(
        counts, edges, alpha
    )

    print(
        f"Alpha={alpha:.2f} | "
        f"Exact CVaR={exact_cvar:.6f} | "
        f"Sampled CVaR={sampled_cvar:.6f}"
    )

    assert sampled_mean - 1e-9 <= sampled_cvar <= 4 + 1e-9

assert abs(exact_mean - 3.0) < 1e-9

assert abs(
    cvar_cut_from_counts(counts, edges, 1.0)
    - sampled_mean
) < 1e-9

assert abs(
    cvar_cut_from_counts(exact_probabilities, edges, 0.25)
    - 4.0
) < 1e-9

print("\nQAOA CVaR validation passed!")
