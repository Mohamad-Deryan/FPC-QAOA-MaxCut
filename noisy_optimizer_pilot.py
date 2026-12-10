
# CSC689 — Device-Derived Noisy QAOA Optimization
# QAOA: Farhi et al. (2014)
# Optimizer: SciPy COBYLA
# Device snapshot: IBM FakePerth
# Simulation: Qiskit Aer
# Experimental code: CSC689 research project

import numpy as np
import networkx as nx

from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakePerth

from qaoa_core import exact_expected_cut
from maxcut_classical import cut_value, brute_force_maxcut


# Experiment configuration
n = 6
k = 3
graph_seed = 0

training_shots = 1000
max_evals = 60

graph = nx.random_regular_graph(
    d=k, n=n, seed=graph_seed
)

edges = sorted(graph.edges())
optimum, _ = brute_force_maxcut(edges, n)

backend = FakePerth()
simulator = AerSimulator.from_backend(backend)

# Build a parameterized one-layer QAOA circuit
gamma = Parameter("gamma")
beta = Parameter("beta")

qc = QuantumCircuit(n)
qc.h(range(n))

for u, v in edges:
    qc.rzz(-gamma, u, v)

for qubit in range(n):
    qc.rx(2 * beta, qubit)

qc.measure_all()

# Compile once, using the hardware's native gate set
compiled = transpile(
    qc,
    backend=backend,
    optimization_level=1,
    seed_transpiler=2026
)

def noisy_expected_cut(params, shots, seed):
    """Evaluate a QAOA circuit with FakePerth noise."""

    assigned = compiled.assign_parameters({
        gamma: float(params[0]),
        beta: float(params[1])
    })

    result = simulator.run(
        assigned,
        shots=shots,
        seed_simulator=seed
    ).result()

    counts = result.get_counts()

    total = 0.0

    for label, count in counts.items():
        bits = label.replace(" ", "")[::-1]
        total += count * cut_value(edges, bits)

    return total / shots


# COBYLA receives fresh measurement samples each time
training_rng = np.random.default_rng(2026)
evaluations = 0

def objective(params):
    global evaluations

    evaluations += 1

    seed = int(
        training_rng.integers(1, 2**31 - 1)
    )

    return -noisy_expected_cut(
        params,
        shots=training_shots,
        seed=seed
    )


# Deliberately start farther from the previously found ideal optimum
initial_params = np.array([0.15, 0.10])

initial_exact = exact_expected_cut(
    edges, n, initial_params
)

print("========== NOISY QAOA OPTIMIZATION ==========")
print(f"Backend: {backend.name}")
print(f"Graph: n={n}, k={k}, seed={graph_seed}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"Compiled depth: {compiled.depth()}")
print(f"Native CX gates: {compiled.count_ops().get('cx', 0)}")

result = minimize(
    objective,
    x0=initial_params,
    method="COBYLA",
    options={
        "maxiter": max_evals,
        "rhobeg": 0.25,
        "tol": 1e-4
    }
)

optimized_params = result.x

optimized_exact = exact_expected_cut(
    edges, n, optimized_params
)

print("\n----- Optimization results -----")
print(f"Initial exact expected cut: {initial_exact:.6f}")
print(f"Optimized parameters: {optimized_params}")
print(f"Optimized ideal expected cut: {optimized_exact:.6f}")
print(f"Ideal approximation ratio: {optimized_exact / optimum:.6f}")
print(f"Function evaluations: {result.nfev}")
print(f"Tracked evaluations: {evaluations}")
print(f"Optimizer success: {result.success}")
print(f"Optimizer message: {result.message}")

assert evaluations == result.nfev

# Independent validation under the SAME device noise model
print("\n----- Independent noisy validation -----")

validation_rng = np.random.default_rng(9999)
validation_scores = []

for repetition in range(1, 4):

    seed = int(
        validation_rng.integers(1, 2**31 - 1)
    )

    score = noisy_expected_cut(
        optimized_params,
        shots=10000,
        seed=seed
    )

    validation_scores.append(score)

    print(f"Repetition {repetition}: {score:.6f}")

validation_scores = np.array(validation_scores)

print(
    f"\nMean noisy validation cut: "
    f"{validation_scores.mean():.6f}"
)

print(
    f"Noisy approximation ratio: "
    f"{validation_scores.mean() / optimum:.6f}"
)

print(
    f"Noisy validation std: "
    f"{validation_scores.std(ddof=1):.6f}"
)

print("\nNoisy optimization pilot completed!")



# Independent comparison of initial vs optimized parameters

print("\n----- Initial vs Optimized: Noisy Comparison -----")

comparison_rng = np.random.default_rng(12345)

initial_scores = []
final_scores = []

for repetition in range(1, 4):

    seed = int(
        comparison_rng.integers(1, 2**31 - 1)
    )

    initial_score = noisy_expected_cut(
        initial_params,
        shots=10000,
        seed=seed
    )

    final_score = noisy_expected_cut(
        optimized_params,
        shots=10000,
        seed=seed
    )

    initial_scores.append(initial_score)
    final_scores.append(final_score)

    print(
        f"Repetition {repetition}: "
        f"initial={initial_score:.6f}, "
        f"optimized={final_score:.6f}"
    )

initial_mean = np.mean(initial_scores)
final_mean = np.mean(final_scores)

print(f"\nInitial noisy mean: {initial_mean:.6f}")
print(f"Optimized noisy mean: {final_mean:.6f}")
print(f"Difference: {final_mean - initial_mean:.6f}")
