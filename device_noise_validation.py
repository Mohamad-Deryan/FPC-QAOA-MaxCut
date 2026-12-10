
# CSC689 — Device-Derived Noise Validation
#
# Standard QAOA: Farhi et al. (2014)
# Backend snapshot: IBM Qiskit FakePerth
# Simulation: Qiskit Aer
# Implementation: CSC689 research project

import numpy as np
import networkx as nx

from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakePerth

from qaoa_core import build_qaoa_circuit, exact_expected_cut
from maxcut_classical import cut_value, brute_force_maxcut


def score_from_counts(counts, edges):
    """Calculate sampled expected MaxCut from measurements."""

    total_shots = sum(counts.values())
    total_score = 0.0

    for label, count in counts.items():
        bitstring = label.replace(" ", "")[::-1]
        total_score += count * cut_value(edges, bitstring)

    return total_score / total_shots


# Same graph used in our previous finite-shot tests
n = 6
k = 3
graph_seed = 0

graph = nx.random_regular_graph(
    d=k, n=n, seed=graph_seed
)
edges = sorted(graph.edges())

optimum, _ = brute_force_maxcut(edges, n)

# Fixed parameters: validation only, not training
params = np.array([0.6, 0.35])

# Ideal reference value
exact_cut = exact_expected_cut(edges, n, params)

# Load the historical IBM device snapshot
backend = FakePerth()

# Create ideal and backend-derived noisy simulators
ideal_simulator = AerSimulator()
noisy_simulator = AerSimulator.from_backend(backend)

# Build and measure our QAOA circuit
circuit = build_qaoa_circuit(edges, n, params)
circuit.measure_all()

# Compile to the device's native gates and connectivity
compiled = transpile(
    circuit,
    backend=backend,
    optimization_level=1,
    seed_transpiler=2026
)

print("========== DEVICE-DERIVED NOISE VALIDATION ==========")
print(f"Backend: {backend.name}")
print(f"Backend qubits: {backend.num_qubits}")
print(f"Graph vertices: {n}")
print(f"Graph edges: {len(edges)}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"Ideal exact expected cut: {exact_cut:.6f}")

print("\n----- Compiled circuit resources -----")
print(f"Compiled circuit depth: {compiled.depth()}")
print(f"Two-qubit/multiqubit operations: {compiled.num_nonlocal_gates()}")
print(f"Native operation counts: {dict(compiled.count_ops())}")

shots = 10000
repetitions = 3

ideal_scores = []
noisy_scores = []

for repetition in range(1, repetitions + 1):

    seed = 2026 + repetition

    # Same compiled circuit, without hardware noise
    ideal_result = ideal_simulator.run(
        compiled,
        shots=shots,
        seed_simulator=seed
    ).result()

    # Same compiled circuit, with device-derived noise
    noisy_result = noisy_simulator.run(
        compiled,
        shots=shots,
        seed_simulator=seed
    ).result()

    ideal_score = score_from_counts(
        ideal_result.get_counts(), edges
    )

    noisy_score = score_from_counts(
        noisy_result.get_counts(), edges
    )

    ideal_scores.append(ideal_score)
    noisy_scores.append(noisy_score)

    print(f"\nRepetition {repetition}")
    print(f"  Ideal sampled cut: {ideal_score:.6f}")
    print(f"  Noisy sampled cut: {noisy_score:.6f}")

print("\n----- Final comparison -----")
print(f"Exact ideal expected cut: {exact_cut:.6f}")
print(f"Mean noiseless sampled cut: {np.mean(ideal_scores):.6f}")
print(f"Mean device-derived noisy cut: {np.mean(noisy_scores):.6f}")
print(f"Noisy approximation ratio: {np.mean(noisy_scores) / optimum:.6f}")

print("\nDevice-derived noise validation completed!")
