
# CSC689 — Standard QAOA Baseline
#
# Algorithm:
# Farhi, Goldstone, and Gutmann (2014)
# "A Quantum Approximate Optimization Algorithm"
# https://arxiv.org/abs/1411.4028
#
# Quantum gates: IBM Qiskit (RZZ and RX)
# Implementation: CSC689 research project

import numpy as np
import networkx as nx

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from maxcut_classical import cut_value, brute_force_maxcut
from scipy.optimize import minimize


def build_qaoa_circuit(edges, n, gamma, beta):
    """Build one layer of standard QAOA for MaxCut."""

    qc = QuantumCircuit(n)

    # Step 1: Initial equal superposition
    qc.h(range(n))

    # Step 2: Apply the cost unitary
    for u, v in edges:
        qc.rzz(-gamma, u, v)

    # Step 3: Apply the mixer unitary
    for qubit in range(n):
        qc.rx(2 * beta, qubit)

    return qc


# Test graph: two vertices connected by one edge
# Four-vertex square graph
edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
n = 4

# Example QAOA parameters
gamma = np.pi / 4
beta = np.pi / 8

# Build the quantum circuit
qc = build_qaoa_circuit(edges, n, gamma, beta)

print("QAOA Circuit:")
print(qc.draw(output="text"))

# Simulate the final quantum state
state = Statevector.from_instruction(qc)

# Obtain exact measurement probabilities
probabilities = state.probabilities_dict()

expected_cut = 0.0

print("\nQAOA Measurement Probabilities:")

for qiskit_label, probability in sorted(probabilities.items()):

    # Convert Qiskit's bit ordering to our vertex ordering
    bitstring = qiskit_label[::-1]

    # Calculate the classical cut value
    value = cut_value(edges, bitstring)

    # Update the expected MaxCut value
    expected_cut += probability * value

    print(
        f"{bitstring}: Probability = {probability:.4f}, "
        f"Cut value = {value}"
    )

print(f"\nExpected MaxCut value: {expected_cut:.4f}")

# Obtain the exact classical optimum
optimal_value, optimal_assignments = brute_force_maxcut(edges, n)

# Calculate the approximation ratio
approximation_ratio = expected_cut / optimal_value

print(f"Exact classical optimum: {optimal_value}")
print(f"Optimal assignments: {optimal_assignments}")
print(f"Approximation ratio: {approximation_ratio:.4f}")


# Step 4: Classical parameter optimization with COBYLA

def objective_function(params):
    gamma, beta = params

    # Build QAOA using the candidate parameters
    candidate_circuit = build_qaoa_circuit(
        edges, n, gamma, beta
    )

    # Calculate the exact output probabilities
    state = Statevector.from_instruction(candidate_circuit)
    probabilities = state.probabilities_dict()

    # Calculate the expected MaxCut value
    expected_value = 0.0

    for label, probability in probabilities.items():
        bitstring = label[::-1]
        expected_value += probability * cut_value(edges, bitstring)

    # SciPy minimizes, whereas MaxCut is maximized
    return -expected_value


# Starting guess for gamma and beta
initial_parameters = [0.5, 0.3]

# Run the classical optimizer
result = minimize(
    objective_function,
    x0=initial_parameters,
    method="COBYLA",
    options={
        "maxiter": 150,
        "rhobeg": 0.3,
        "tol": 1e-5
    }
)

# Extract optimized parameters
optimized_gamma, optimized_beta = result.x
optimized_cut = -result.fun

print("\n--- COBYLA Optimization ---")
print(f"Optimized gamma: {optimized_gamma:.6f}")
print(f"Optimized beta: {optimized_beta:.6f}")
print(f"Optimized expected cut: {optimized_cut:.6f}")
print(f"Approximation ratio: {optimized_cut / optimal_value:.6f}")
print(f"Function evaluations: {result.nfev}")
print(f"Optimizer success: {result.success}")
print(f"Optimizer message: {result.message}")



# Step 5: Generalize standard QAOA to multiple layers

def build_multilayer_qaoa_circuit(edges, n, gammas, betas):
    """Construct standard QAOA with an arbitrary number of layers."""

    if len(gammas) != len(betas) or len(gammas) == 0:
        raise ValueError("Provide one gamma and beta for each layer.")

    qc = QuantumCircuit(n)

    # Prepare the initial equal superposition
    qc.h(range(n))

    # Apply p alternating cost and mixer layers
    for gamma, beta in zip(gammas, betas):

        # Cost unitary for this layer
        for u, v in edges:
            qc.rzz(-gamma, u, v)

        # Mixer unitary for this layer
        for qubit in range(n):
            qc.rx(2 * beta, qubit)

    return qc


def exact_expected_cut(circuit, edges):
    """Evaluate the exact expected MaxCut value."""

    state = Statevector.from_instruction(circuit)

    total = 0.0

    for label, probability in state.probabilities_dict().items():
        bitstring = label[::-1]
        total += probability * cut_value(edges, bitstring)

    return total


print("\n--- Multi-layer QAOA Test ---")

for p in [1, 3]:

    # Fixed example parameters, not optimized yet
    gammas = [np.pi / 4] * p
    betas = [np.pi / 8] * p

    circuit = build_multilayer_qaoa_circuit(
        edges, n, gammas, betas
    )

    score = exact_expected_cut(circuit, edges)

    print(f"\nQAOA layers: {p}")
    print(f"Number of parameters: {2 * p}")
    print(f"RZZ gates: {circuit.count_ops().get('rzz', 0)}")
    print(f"RX gates: {circuit.count_ops().get('rx', 0)}")
    print(f"Expected cut value: {score:.6f}")
    print(f"Approximation ratio: {score / optimal_value:.6f}")

    if p == 1:
        assert abs(score - 3.0) < 1e-9

print("\nMulti-layer circuit construction validated!")



# Step 6: Optimize multi-layer QAOA with COBYLA

def optimize_multilayer_qaoa(edges, n, p, max_evals=400, initial_params=None):
    """Optimize all 2p QAOA parameters using COBYLA."""

    def objective_function(params):

        # First p parameters are gammas
        gammas = params[:p]

        # Last p parameters are betas
        betas = params[p:]

        # Build multi-layer QAOA circuit
        circuit = build_multilayer_qaoa_circuit(
            edges, n, gammas, betas
        )

        # SciPy minimizes, so negate expected MaxCut
        return -exact_expected_cut(circuit, edges)

    # Initial guess: repeat our previously tested angles
    if initial_params is None:
        initial_params = np.array(
            [np.pi / 4] * p + [np.pi / 8] * p
        )
    else:
        initial_params = np.asarray(initial_params, dtype=float)

        if initial_params.shape != (2 * p,):
            raise ValueError("Expected exactly 2p parameters.")

    initial_cut = -objective_function(initial_params)

    # Optimize every parameter independently
    result = minimize(
        objective_function,
        x0=initial_params,
        method="COBYLA",
        options={
            "maxiter": max_evals,
            "rhobeg": 0.25,
            "tol": 1e-6
        }
    )

    return result, initial_cut


print("\n--- Multi-layer COBYLA Optimization ---")

for p in [1, 3]:

    result, initial_cut = optimize_multilayer_qaoa(
        edges, n, p
    )

    optimized_cut = -result.fun

    optimized_gammas = result.x[:p]
    optimized_betas = result.x[p:]

    print(f"\nQAOA depth p = {p}")
    print(f"Number of trainable parameters: {2 * p}")

    print(f"Initial expected cut: {initial_cut:.6f}")
    print(f"Optimized expected cut: {optimized_cut:.6f}")

    print(
        f"Approximation ratio: "
        f"{optimized_cut / optimal_value:.6f}"
    )

    print(f"Optimized gammas: {optimized_gammas}")
    print(f"Optimized betas: {optimized_betas}")

    print(f"Function evaluations: {result.nfev}")
    print(f"Optimizer success: {result.success}")
    print(f"Optimizer message: {result.message}")




# Step 7: Six-vertex, 3-regular MaxCut experiment

print("\n========== SIX-VERTEX QAOA EXPERIMENT ==========")

# Generate a reproducible random regular graph
six_n = 6
six_k = 3
six_seed = 42

six_graph = nx.random_regular_graph(
    d=six_k,
    n=six_n,
    seed=six_seed
)

six_edges = list(six_graph.edges())

print(f"Vertices: {six_n}")
print(f"Degree: {six_k}")
print(f"Edges: {len(six_edges)}")
print(f"Graph seed: {six_seed}")
print(f"Graph edges: {sorted(six_edges)}")

# Calculate the exact classical optimum
six_optimum, six_assignments = brute_force_maxcut(
    six_edges, six_n
)

print(f"\nExact MaxCut optimum: {six_optimum}")
print(f"Number of optimal assignments: {len(six_assignments)}")

# Run optimized standard QAOA at two depths
for p in [1, 3]:

    print(f"\n---------- QAOA Depth p = {p} ----------")

    result, initial_cut = optimize_multilayer_qaoa(
        six_edges,
        six_n,
        p,
        max_evals=400
    )

    optimized_cut = -result.fun
    approximation_ratio = optimized_cut / six_optimum

    optimized_gammas = result.x[:p]
    optimized_betas = result.x[p:]

    # Build the optimized circuit for gate counting
    optimized_circuit = build_multilayer_qaoa_circuit(
        six_edges,
        six_n,
        optimized_gammas,
        optimized_betas
    )

    print(f"Trainable parameters: {2 * p}")
    print(f"Initial expected cut: {initial_cut:.6f}")
    print(f"Optimized expected cut: {optimized_cut:.6f}")
    print(f"Approximation ratio: {approximation_ratio:.6f}")

    print(f"Optimized gammas: {optimized_gammas}")
    print(f"Optimized betas: {optimized_betas}")

    print(f"Function evaluations: {result.nfev}")
    print(f"Optimizer success: {result.success}")
    print(f"Optimizer message: {result.message}")

    print(
        f"RZZ gates: "
        f"{optimized_circuit.count_ops().get('rzz', 0)}"
    )
    print(
        f"RX gates: "
        f"{optimized_circuit.count_ops().get('rx', 0)}"
    )

    # Basic validity checks
    assert -1e-9 <= optimized_cut <= six_optimum + 1e-9
    assert 0 <= approximation_ratio <= 1 + 1e-9

print("\nSix-vertex experiment completed!")



# Step 8: Reproducible multi-start COBYLA experiment

import csv

print("\n========== MULTI-START COBYLA EXPERIMENT ==========")

optimizer_seed = 2026
rng = np.random.default_rng(optimizer_seed)

number_of_restarts = 3
evaluation_budget = 600

results = []

for p in [1, 3]:

    print(f"\n----- QAOA depth p = {p} -----")

    for restart in range(1, number_of_restarts + 1):

        # Generate a reproducible random starting point
        initial_gammas = rng.uniform(0, np.pi, size=p)
        initial_betas = rng.uniform(0, np.pi / 2, size=p)

        initial_params = np.concatenate(
            [initial_gammas, initial_betas]
        )

        # Optimize all 2p parameters
        result, initial_cut = optimize_multilayer_qaoa(
            six_edges,
            six_n,
            p,
            max_evals=evaluation_budget,
            initial_params=initial_params
        )

        optimized_cut = -result.fun
        ratio = optimized_cut / six_optimum

        # Store the complete result
        results.append({
            "graph_seed": six_seed,
            "optimizer_seed": optimizer_seed,
            "depth": p,
            "restart": restart,
            "initial_cut": initial_cut,
            "optimized_cut": optimized_cut,
            "approximation_ratio": ratio,
            "function_evaluations": result.nfev,
            "success": result.success,
            "gammas": list(result.x[:p]),
            "betas": list(result.x[p:])
        })

        print(
            f"Restart {restart}: "
            f"initial={initial_cut:.6f}, "
            f"optimized={optimized_cut:.6f}, "
            f"ratio={ratio:.6f}, "
            f"evaluations={result.nfev}, "
            f"success={result.success}"
        )

# Summarize performance across the three restarts
print("\n========== RESTART SUMMARY ==========")

for p in [1, 3]:

    scores = np.array([
        row["optimized_cut"]
        for row in results
        if row["depth"] == p
    ])

    print(f"\nQAOA depth p = {p}")
    print(f"Best expected cut: {scores.max():.6f}")
    print(f"Mean expected cut: {scores.mean():.6f}")
    print(f"Standard deviation: {scores.std(ddof=1):.6f}")
    print(f"Mean approximation ratio: {scores.mean() / six_optimum:.6f}")

# Save results for reproducibility and future analysis
output_file = "six_vertex_cobyla_restarts.csv"

with open(output_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to: {output_file}")
