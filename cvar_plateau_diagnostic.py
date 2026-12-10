
# CSC689 — FPC-QAOA CVaR Plateau Diagnostic
# Investigates CVaR saturation in our finite-shot pilot.
# Reuses the existing validated research modules.

import csv
from pathlib import Path

import networkx as nx
import numpy as np

from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from fpc_qaoa import build_fpc_qaoa_circuit
from cvar_objective import (
    cvar_cut_from_counts,
    mean_cut_from_counts,
)
from maxcut_classical import (
    brute_force_maxcut,
    cut_value,
)


# Configuration: identical to previous FPC finite-shot pilot
n = 6
graph_seed = 1
N = 5
T = 4.0
SHOTS = 10000

ALPHAS = [0.25, 0.50, 0.75, 1.0]

OUTPUT = Path("results/cvar_plateau_diagnostic.csv")

graph = nx.random_regular_graph(
    d=n // 2, n=n, seed=graph_seed
)
edges = sorted(graph.edges())

optimum, _ = brute_force_maxcut(edges, n)
assert optimum == 9

simulator = AerSimulator(method="statevector")
rows = []


def make_circuit(params):
    return build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )


def exact_metrics(params, alpha):
    circuit = make_circuit(params)

    probabilities = Statevector.from_instruction(
        circuit
    ).probabilities_dict()

    mean_cut = 0.0
    p_optimal = 0.0

    for label, probability in probabilities.items():
        score = cut_value(edges, label[::-1])

        mean_cut += probability * score

        if score == optimum:
            p_optimal += probability

    cvar_cut = cvar_cut_from_counts(
        probabilities, edges, alpha=alpha
    )

    return mean_cut, p_optimal, cvar_cut


def record(source, name, alpha, params, mean, p_opt, cvar,
           seed=""):
    rows.append({
        "source": source,
        "name": name,
        "alpha": alpha,
        "parameters": repr(list(np.asarray(params))),
        "mean_cut": mean,
        "approximation_ratio": mean / optimum,
        "optimal_probability": p_opt,
        "cvar_cut": cvar,
        "seed": seed,
    })


print("========== FPC-QAOA CVaR PLATEAU DIAGNOSTIC ==========")
print(f"Graph seed: {graph_seed}")
print(f"Exact MaxCut optimum: {optimum}")
print(f"N={N}, T={T}, shots={SHOTS}")

# Parameters obtained in our previous finite-shot experiment.
parameter_sets = {
    "Initial": np.array([0.7, 0.4, 0.5]),
    "Mean-trained": np.array([
        0.69926406, 0.94340538, 0.20273646
    ]),
    "CVaR-trained": np.array([0.9, 0.4, 0.5]),
}


# TEST A: Exact CVaR across multiple alpha values
print("\n========== TEST A: EXACT CVaR ==========")

for name, params in parameter_sets.items():

    print(f"\n----- {name} -----")
    print(f"Parameters: {params}")

    for alpha in ALPHAS:
        mean, p_opt, cvar = exact_metrics(
            params, alpha
        )

        record(
            "exact", name, alpha, params,
            mean, p_opt, cvar
        )

        print(
            f"alpha={alpha:.2f} | "
            f"mean={mean:.6f} | "
            f"P(opt)={p_opt:.6f} | "
            f"CVaR={cvar:.6f}"
        )


# TEST B: Check whether nearby points share the same CVaR.
print("\n========== TEST B: LOCAL PLATEAU ==========")

center = parameter_sets["CVaR-trained"]

perturbations = [
    [0.0, 0.0, 0.0],
    [0.02, 0.0, 0.0],
    [-0.02, 0.0, 0.0],
    [0.0, 0.02, 0.0],
    [0.0, -0.02, 0.0],
    [0.0, 0.0, 0.02],
    [0.0, 0.0, -0.02],
]

plateau_count = 0

for index, delta in enumerate(perturbations):

    params = np.clip(
        center + np.array(delta),
        0.0, 1.0
    )

    mean, p_opt, cvar = exact_metrics(
        params, alpha=0.25
    )

    is_saturated = np.isclose(
        cvar, optimum, atol=1e-9
    )

    plateau_count += int(is_saturated)

    record(
        "perturbation",
        f"neighbor_{index}",
        0.25, params, mean, p_opt, cvar
    )

    print(
        f"Point {index}: "
        f"mean={mean:.6f} | "
        f"P(opt)={p_opt:.6f} | "
        f"CVaR={cvar:.6f} | "
        f"saturated={is_saturated}"
    )

print(
    f"\nSaturated points: "
    f"{plateau_count}/{len(perturbations)}"
)


# TEST C: Verify plateau under independent finite-shot sampling.
print("\n========== TEST C: FINITE SHOTS ==========")

params = parameter_sets["CVaR-trained"]

circuit = make_circuit(params)
circuit.measure_all()

for seed in [111, 222, 333]:

    counts = simulator.run(
        circuit,
        shots=SHOTS,
        seed_simulator=seed
    ).result().get_counts()

    mean = mean_cut_from_counts(
        counts, edges
    )

    cvar = cvar_cut_from_counts(
        counts, edges, alpha=0.25
    )

    optimal_shots = sum(
        count
        for label, count in counts.items()
        if cut_value(
            edges, label.replace(" ", "")[::-1]
        ) == optimum
    )

    p_opt = optimal_shots / SHOTS

    record(
        "finite_shot",
        "CVaR-trained",
        0.25, params, mean, p_opt, cvar,
        seed=seed
    )

    print(
        f"seed={seed} | "
        f"mean={mean:.6f} | "
        f"P(opt)={p_opt:.6f} | "
        f"CVaR={cvar:.6f}"
    )


# Final mathematical consistency checks.
mean, p_opt, cvar = exact_metrics(
    parameter_sets["CVaR-trained"],
    alpha=0.25
)

assert p_opt >= 0.25
assert np.isclose(cvar, optimum, atol=1e-9)

for name, params in parameter_sets.items():
    mean, _, cvar = exact_metrics(params, 1.0)
    assert np.isclose(mean, cvar, atol=1e-9)

print("\nCVaR saturation consistency checks: PASSED")


# Save without overwriting previous research results.
OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved: {OUTPUT}")
print("CVaR plateau diagnostic completed!")
