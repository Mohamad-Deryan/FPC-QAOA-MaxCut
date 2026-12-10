
"""CSC689 — 8-qubit device-derived noise preflight.

Checks compilation and sampling before noise-aware selection.
Uses previous optimized development parameters.
Does not overwrite prior results.
"""

import ast
import csv
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import fake_provider

from graph_instances import generate_unique_graphs
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from maxcut_classical import cut_value
from cvar_objective import (
    mean_cut_from_counts,
    cvar_cut_from_counts,
)


GRAPH_ID = "n8_seed0"
N, T, ALPHA = 5, 4.0, 0.95
SHOTS, REPEATS = 1024, 2

INPUT = Path(
    "results/fpc_auxiliary_optimization_screen.csv"
)
OUTPUT = Path(
    "results/fpc_eight_qubit_noise_preflight.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Previous results protected: {OUTPUT}"
    )


# Find a compatible device-derived noise backend.
backend = None

for name in (
    "FakeGuadalupeV2",
    "FakeAuckland",
    "FakeAlgiers",
    "FakeKolkataV2",
):
    cls = getattr(fake_provider, name, None)

    if cls is None:
        continue

    try:
        candidate_backend = cls()

        if candidate_backend.num_qubits >= 8:
            backend = candidate_backend
            break

    except Exception as exc:
        print(
            f"{name} unavailable: "
            f"{type(exc).__name__}: {exc}"
        )

if backend is None:
    raise RuntimeError(
        "No compatible 8+ qubit fake backend found."
    )


simulator_ideal = AerSimulator(
    method="matrix_product_state"
)

simulator_noisy = AerSimulator.from_backend(
    backend,
    method="matrix_product_state",
)


graph = generate_unique_graphs(
    8, target_count=1
)[0]

assert graph["seed"] == 0
assert graph["n"] == 8

n = graph["n"]
edges = graph["edges"]
optimum = graph["optimum"]

scores = np.array([
    cut_value(
        edges,
        format(i, f"0{n}b")[::-1]
    )
    for i in range(2 ** n)
], dtype=float)

assert int(scores.max()) == optimum


candidates = {
    c["name"]: c
    for c in generate_auxiliary_candidates(graph)
}

names = (
    "original_uniform_z",
    "centered_triangle_z",
)

assert all(
    name in candidates for name in names
)


# Load parameters from our earlier optimization screen.
with INPUT.open(
    newline="", encoding="utf-8"
) as file:
    saved_rows = list(
        csv.DictReader(file)
    )


params_by_name = {}

for name in names:
    matches = [
        row for row in saved_rows
        if row["graph_id"] == GRAPH_ID
        and row["candidate"] == name
        and int(row["restart"]) == 0
    ]

    assert len(matches) == 1, (
        f"Missing optimized row for {name}"
    )

    params_by_name[name] = np.array(
        ast.literal_eval(
            matches[0]["selected_parameters"]
        ),
        dtype=float,
    )


print("========== 8-QUBIT DEVICE-NOISE PREFLIGHT ==========")
print(
    f"Backend: {backend.name} "
    f"({backend.num_qubits} physical qubits)"
)
print(f"Graph: {GRAPH_ID}")
print(f"MaxCut optimum: {optimum}")
print(f"FPC N={N}, T={T}, CVaR alpha={ALPHA}")
print(f"Shots per repeat: {SHOTS}")
print(f"Independent repeats: {REPEATS}")
print("Parameters are from the ideal development pilot.")

rows = []


for name in names:
    params = params_by_name[name]

    circuit = build_auxiliary_fpc_circuit(
        edges,
        n,
        params,
        N,
        candidates[name],
        T=T,
    )

    exact_mean = float(
        np.dot(
            Statevector.from_instruction(
                circuit
            ).probabilities(),
            scores,
        )
    )

    measured = circuit.copy()
    measured.measure_all()

    compiled = transpile(
        measured,
        backend=backend,
        optimization_level=1,
        seed_transpiler=2026,
    )

    operations = compiled.count_ops()

    two_qubit_count = sum(
        int(operations.get(gate, 0))
        for gate in ("cx", "ecr", "cz", "rzz")
    )

    sampled_ideal = []
    sampled_noisy = []

    for rep in range(REPEATS):
        seed = 31100 + rep

        ideal_counts = simulator_ideal.run(
            compiled,
            shots=SHOTS,
            seed_simulator=seed,
        ).result().get_counts()

        noisy_counts = simulator_noisy.run(
            compiled,
            shots=SHOTS,
            seed_simulator=seed,
        ).result().get_counts()

        ideal_mean = mean_cut_from_counts(
            ideal_counts,
            edges,
        )

        noisy_mean = mean_cut_from_counts(
            noisy_counts,
            edges,
        )

        sampled_ideal.append(
            float(ideal_mean)
        )

        sampled_noisy.append(
            float(noisy_mean)
        )

        rows.append({
            "graph_id": GRAPH_ID,
            "candidate": name,
            "repetition": rep,
            "backend": backend.name,
            "backend_physical_qubits": (
                backend.num_qubits
            ),
            "ideal_exact_ratio": (
                exact_mean / optimum
            ),
            "sampled_ideal_ratio": (
                ideal_mean / optimum
            ),
            "sampled_noisy_ratio": (
                noisy_mean / optimum
            ),
            "sampled_noisy_cvar": (
                cvar_cut_from_counts(
                    noisy_counts,
                    edges,
                    alpha=ALPHA,
                )
            ),
            "native_two_qubit_gate_count": (
                two_qubit_count
            ),
            "compiled_depth": (
                compiled.depth()
            ),
            "shots": SHOTS,
            "parameters": repr(
                params.tolist()
            ),
        })

    assert abs(
        np.mean(sampled_ideal) - exact_mean
    ) < 0.30, (
        f"Compiled ideal mismatch for {name}"
    )

    print(
        f"\n{name}: "
        f"exact_ratio={exact_mean / optimum:.6f} | "
        f"sampled_ideal="
        f"{np.mean(sampled_ideal) / optimum:.6f} | "
        f"sampled_noisy="
        f"{np.mean(sampled_noisy) / optimum:.6f} | "
        f"2Q_gates={two_qubit_count} | "
        f"depth={compiled.depth()}"
    )


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with OUTPUT.open(
    "x",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()
    writer.writerows(rows)


print("\nCompiled ideal checks: PASSED")
print(f"Saved: {OUTPUT}")
print("8-qubit device-noise preflight completed!")
