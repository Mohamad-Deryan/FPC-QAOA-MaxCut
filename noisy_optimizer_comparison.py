
# CSC689 — Four-Optimizer Device-Derived Noise Pilot
#
# QAOA: Farhi et al. (2014)
# Optimizers: optimizer_methods.py
# Backend: IBM FakePerth historical snapshot
# Simulation: Qiskit Aer
# Implementation: CSC689 research project

import csv
import json
from pathlib import Path

import numpy as np
import networkx as nx

from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakePerth

from optimizer_methods import optimize_with_method
from qaoa_core import exact_expected_cut
from maxcut_classical import cut_value, brute_force_maxcut


# ---------------------------------------
# Experiment configuration
# ---------------------------------------

N = 6
K = 3
GRAPH_SEED = 0

METHODS = ["COBYLA", "Nelder-Mead", "Powell", "SPSA"]

TRAINING_SHOTS = 1000
MAX_EVALS = 120

VALIDATION_SHOTS = 10000
VALIDATION_REPEATS = 3

INITIAL_PARAMS = np.array([0.15, 0.10])

# ---------------------------------------
# Prepare graph and hardware backend
# ---------------------------------------

graph = nx.random_regular_graph(
    d=K, n=N, seed=GRAPH_SEED
)

edges = sorted(graph.edges())
optimum, _ = brute_force_maxcut(edges, N)

backend = FakePerth()
simulator = AerSimulator.from_backend(backend)

# ---------------------------------------
# Construct and compile circuit once
# ---------------------------------------

gamma = Parameter("gamma")
beta = Parameter("beta")

qc = QuantumCircuit(N)
qc.h(range(N))

for u, v in edges:
    qc.rzz(-gamma, u, v)

for qubit in range(N):
    qc.rx(2 * beta, qubit)

qc.measure_all()

compiled = transpile(
    qc,
    backend=backend,
    optimization_level=1,
    seed_transpiler=2026
)


def device_sampled_cut(params, shots, seed):
    """Evaluate MaxCut using the compiled noisy circuit."""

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
        bitstring = label.replace(" ", "")[::-1]
        total += count * cut_value(edges, bitstring)

    assert sum(counts.values()) == shots

    return total / shots


# ---------------------------------------
# Independent validation settings
# ---------------------------------------

validation_rng = np.random.default_rng(9999)

validation_seeds = [
    int(validation_rng.integers(1, 2**31 - 1))
    for _ in range(VALIDATION_REPEATS)
]


def validate_parameters(params):
    """Use independent noisy measurements for validation."""

    scores = [
        device_sampled_cut(
            params,
            shots=VALIDATION_SHOTS,
            seed=seed
        )
        for seed in validation_seeds
    ]

    return float(np.mean(scores)), float(np.std(scores, ddof=1))


initial_noisy_mean, _ = validate_parameters(INITIAL_PARAMS)

# ---------------------------------------
# Run four-optimizer comparison
# ---------------------------------------

print("========== NOISY OPTIMIZER COMPARISON ==========")
print(f"Backend: {backend.name}")
print(f"Graph: n={N}, k={K}, seed={GRAPH_SEED}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"Compiled depth: {compiled.depth()}")
print(f"Native CX gates: {compiled.count_ops().get('cx', 0)}")
print(f"Training shots: {TRAINING_SHOTS}")
print(f"Maximum evaluations: {MAX_EVALS}")
print(f"Initial noisy validation mean: {initial_noisy_mean:.6f}")

results = []

for index, method in enumerate(METHODS):

    # Different reproducible random streams for training
    training_rng = np.random.default_rng(2026 + index)

    def sampled_score(graph_edges, n, params):

        if n != N or list(graph_edges) != edges:
            raise ValueError("Unexpected graph supplied.")

        seed = int(
            training_rng.integers(1, 2**31 - 1)
        )

        return device_sampled_cut(
            params,
            shots=TRAINING_SHOTS,
            seed=seed
        )

    result = optimize_with_method(
        edges=edges,
        n=N,
        initial_params=INITIAL_PARAMS,
        method=method,
        max_evals=MAX_EVALS,
        seed=2026 + index,
        score_function=sampled_score
    )

    best_params = result["best_params"]

    # Ideal score at selected parameters (diagnostic)
    exact_cut = exact_expected_cut(
        edges, N, best_params
    )

    # Independent device-derived noisy validation
    noisy_mean, noisy_std = validate_parameters(best_params)

    improvement = noisy_mean - initial_noisy_mean

    row = {
        "optimizer": method,
        "backend": backend.name,
        "graph_seed": GRAPH_SEED,
        "n": N,
        "depth": 1,
        "training_shots": TRAINING_SHOTS,
        "max_evals": MAX_EVALS,
        "evaluations": result["evaluations"],
        "best_training_sample": result["best_cut"],
        "exact_ideal_cut": exact_cut,
        "independent_noisy_cut": noisy_mean,
        "noisy_validation_std": noisy_std,
        "noisy_approximation_ratio": noisy_mean / optimum,
        "improvement_from_initial": improvement,
        "runtime_seconds": result["runtime_seconds"],
        "success": result["success"],
        "best_parameters": json.dumps(best_params.tolist()),
        "compiled_depth": compiled.depth(),
        "native_cx_gates": compiled.count_ops().get("cx", 0)
    }

    results.append(row)

    print(f"\n----- {method} -----")
    print(f"Best sampled training cut: {result['best_cut']:.6f}")
    print(f"Exact ideal expected cut: {exact_cut:.6f}")
    print(f"Independent noisy cut: {noisy_mean:.6f}")
    print(f"Noisy validation std: {noisy_std:.6f}")
    print(f"Noisy approximation ratio: {noisy_mean / optimum:.6f}")
    print(f"Improvement from initial: {improvement:+.6f}")
    print(f"Evaluations: {result['evaluations']}")
    print(f"Success: {result['success']}")
    print(f"Selected parameters: {best_params}")


# ---------------------------------------
# Save results
# ---------------------------------------

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "noisy_optimizer_pilot.csv"

with output_path.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file, fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)

assert len(results) == 4
assert all(r["evaluations"] <= MAX_EVALS for r in results)

print(f"\nSaved: {output_path}")
print("Four-optimizer noisy pilot completed!")
