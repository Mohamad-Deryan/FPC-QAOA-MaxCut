
# CSC689 — FPC-QAOA Device-Derived Noise Validation
# Fixed-parameter circuit evaluation, without optimization.
# Uses our validated FPC, graph, MaxCut, and CVaR modules.

import csv
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakePerth

from graph_instances import generate_unique_graphs
from fpc_qaoa import build_fpc_qaoa_circuit
from cvar_objective import (
    cvar_cut_from_counts,
    mean_cut_from_counts,
)
from maxcut_classical import cut_value


N = 5
T = 4.0
ALPHA = 0.95
SHOTS = 10000
REPEATS = 3

PARAMETER_SETS = {
    "start_0": np.array([0.7, 0.4, 0.5]),
    "start_1": np.array([0.25, 0.75, 0.3]),
}

OUTPUT = Path("results/fpc_device_noise_validation.csv")

if OUTPUT.exists():
    raise FileExistsError(f"Preserving existing file: {OUTPUT}")

graph = generate_unique_graphs(6, target_count=1)[0]
edges = graph["edges"]
n = graph["n"]
optimum = graph["optimum"]

backend = FakePerth()
ideal_simulator = AerSimulator()
noisy_simulator = AerSimulator.from_backend(backend)

assert n <= backend.num_qubits


def exact_metrics(circuit):
    probabilities = Statevector.from_instruction(
        circuit
    ).probabilities_dict()

    exact_mean = 0.0
    exact_popt = 0.0

    for label, probability in probabilities.items():
        score = cut_value(edges, label[::-1])
        exact_mean += probability * score

        if score == optimum:
            exact_popt += probability

    exact_cvar = cvar_cut_from_counts(
        probabilities, edges, alpha=ALPHA
    )

    return exact_mean, exact_popt, exact_cvar


def sample_metrics(simulator, compiled, seed):
    counts = simulator.run(
        compiled,
        shots=SHOTS,
        seed_simulator=int(seed)
    ).result().get_counts()

    assert sum(counts.values()) == SHOTS

    mean = mean_cut_from_counts(counts, edges)
    cvar = cvar_cut_from_counts(
        counts, edges, alpha=ALPHA
    )

    p_opt = sum(
        count
        for label, count in counts.items()
        if cut_value(
            edges, label.replace(" ", "")[::-1]
        ) == optimum
    ) / SHOTS

    return mean, cvar, p_opt


print("========== FPC DEVICE-NOISE VALIDATION ==========")
print(f"Backend: {backend.name}")
print(f"Backend qubits: {backend.num_qubits}")
print(f"Graph: n={n}, seed={graph['seed']}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"FPC: N={N}, T={T}")
print(f"CVaR alpha: {ALPHA}")
print(f"Shots: {SHOTS}")
print(f"Independent repetitions: {REPEATS}")

rows = []

for name, params in PARAMETER_SETS.items():
    print(f"\n========== {name} ==========")

    circuit = build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )

    exact_mean, exact_popt, exact_cvar = (
        exact_metrics(circuit)
    )

    measured = circuit.copy()
    measured.measure_all()

    compiled = transpile(
        measured,
        backend=backend,
        optimization_level=1,
        seed_transpiler=2026
    )

    cx_count = compiled.count_ops().get("cx", 0)
    compiled_depth = compiled.depth()

    print(f"Parameters: {params}")
    print(f"Exact ideal mean: {exact_mean:.6f}")
    print(f"Exact ideal P(opt): {exact_popt:.6f}")
    print(f"Exact ideal CVaR: {exact_cvar:.6f}")
    print(f"Native CX gates: {cx_count}")
    print(f"Compiled depth: {compiled_depth}")

    ideal_means = []
    noisy_means = []

    for repetition in range(REPEATS):
        seed = 20261030 + repetition

        ideal_mean, ideal_cvar, ideal_popt = (
            sample_metrics(
                ideal_simulator, compiled, seed
            )
        )

        noisy_mean, noisy_cvar, noisy_popt = (
            sample_metrics(
                noisy_simulator, compiled, seed
            )
        )

        ideal_means.append(ideal_mean)
        noisy_means.append(noisy_mean)

        rows.append({
            "parameter_set": name,
            "parameters": repr(params.tolist()),
            "repetition": repetition,
            "backend": backend.name,
            "n": n,
            "N": N,
            "T": T,
            "alpha": ALPHA,
            "shots": SHOTS,
            "exact_ideal_mean": exact_mean,
            "exact_ideal_popt": exact_popt,
            "exact_ideal_cvar": exact_cvar,
            "sampled_ideal_mean": ideal_mean,
            "sampled_ideal_popt": ideal_popt,
            "sampled_ideal_cvar": ideal_cvar,
            "sampled_noisy_mean": noisy_mean,
            "sampled_noisy_popt": noisy_popt,
            "sampled_noisy_cvar": noisy_cvar,
            "noisy_approximation_ratio": noisy_mean / optimum,
            "native_cx": cx_count,
            "compiled_depth": compiled_depth,
        })

        print(
            f"Repeat {repetition}: "
            f"ideal={ideal_mean:.6f} | "
            f"noisy={noisy_mean:.6f} | "
            f"noisy_ratio={noisy_mean / optimum:.6f} | "
            f"noisy_CVaR={noisy_cvar:.6f}"
        )

    average_ideal = float(np.mean(ideal_means))
    average_noisy = float(np.mean(noisy_means))

    # Detect compilation, measurement, or bit-order problems.
    assert abs(average_ideal - exact_mean) < 0.15, (
        "Compiled ideal circuit disagrees with exact reference."
    )

    print(f"\nAverage ideal sampled: {average_ideal:.6f}")
    print(f"Average noisy sampled: {average_noisy:.6f}")
    print(
        f"Mean noise difference: "
        f"{average_noisy - average_ideal:+.6f}"
    )


OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nCompiled ideal consistency checks: PASSED")
print(f"Saved: {OUTPUT}")
print("FPC device-derived noise validation completed!")
