
"""CSC689 — 8-qubit FakeGuadalupe compilation-resource pilot.

Development graph only. Reuses previously optimized parameters;
no retraining, no noise runs, and no prior CSV files overwritten.
"""

import ast
import csv
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from maxcut_classical import cut_value


N = 5
T = 4.0
GRAPH_ID = "n8_seed0"
LEVELS = (1, 2, 3)
TRANSPILE_SEEDS = (2026, 2027, 2028)
CANDIDATE_NAMES = (
    "original_uniform_z",
    "centered_triangle_z",
)

INPUT = Path(
    "results/fpc_auxiliary_optimization_screen.csv"
)
OUTPUT = Path(
    "results/fpc_guadalupe_compiler_sweep.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Previous results protected: {OUTPUT}"
    )

backend = FakeGuadalupeV2()

graph = generate_unique_graphs(
    8, target_count=1
)[0]

assert graph["n"] == 8 and graph["seed"] == 0

n = graph["n"]
edges = graph["edges"]
optimum = graph["optimum"]

candidates = {
    c["name"]: c
    for c in generate_auxiliary_candidates(graph)
}

with INPUT.open(
    newline="", encoding="utf-8"
) as file:
    saved = list(csv.DictReader(file))


params_by_name = {}

for name in CANDIDATE_NAMES:
    matches = [
        r for r in saved
        if r["graph_id"] == GRAPH_ID
        and r["candidate"] == name
        and int(r["restart"]) == 0
    ]

    assert len(matches) == 1, (
        f"Expected one stored row for {name}"
    )

    params_by_name[name] = np.asarray(
        ast.literal_eval(
            matches[0]["selected_parameters"]
        ),
        dtype=float,
    )


scores = np.asarray([
    cut_value(
        edges,
        format(i, f"0{n}b")[::-1]
    )
    for i in range(2 ** n)
], dtype=float)

assert int(scores.max()) == optimum


print(
    "========== FAKEGUADALUPE COMPILER RESOURCE SWEEP =========="
)
print(
    f"Backend: {backend.name}, "
    f"physical qubits: {backend.num_qubits}"
)
print(f"Graph: {GRAPH_ID}, optimum: {optimum}")
print(
    f"FPC N={N}, T={T}; "
    "reused ideal-pilot parameters"
)
print(f"Optimization levels: {LEVELS}")
print(f"Transpiler seeds: {TRANSPILE_SEEDS}")
print(
    "Compilation only: no parameter optimization, "
    "no noisy sampling."
)


rows = []

for name in CANDIDATE_NAMES:
    circuit = build_auxiliary_fpc_circuit(
        edges,
        n,
        params_by_name[name],
        N,
        candidates[name],
        T=T
    )

    ideal_ratio = float(
        np.dot(
            Statevector.from_instruction(
                circuit
            ).probabilities(),
            scores
        ) / optimum
    )

    measured = circuit.copy()
    measured.measure_all()

    print(
        f"\n--- {name}: "
        f"ideal_ratio={ideal_ratio:.6f} ---"
    )

    for level in LEVELS:
        for seed in TRANSPILE_SEEDS:

            compiled = transpile(
                measured,
                backend=backend,
                optimization_level=level,
                seed_transpiler=seed,
            )

            ops = compiled.count_ops()

            two_qubit = sum(
                1
                for instruction in compiled.data
                if len(instruction.qubits) == 2
            )

            cx = int(ops.get("cx", 0))
            depth = int(compiled.depth())

            # Cross-check previous noise preflight.
            if level == 1 and seed == 2026:
                assert (
                    two_qubit == 429
                    and depth == 357
                ), (
                    f"Preflight resource mismatch for {name}: "
                    f"2Q={two_qubit}, depth={depth}"
                )

            rows.append({
                "graph_id": GRAPH_ID,
                "candidate": name,
                "backend": backend.name,
                "level": level,
                "seed_transpiler": seed,
                "ideal_ratio_before_compilation": (
                    ideal_ratio
                ),
                "native_two_qubit_gates": two_qubit,
                "cx_gates": cx,
                "compiled_depth": depth,
                "native_gate_counts": repr(dict(ops)),
                "parameters": repr(
                    params_by_name[name].tolist()
                ),
            })

            print(
                f"level={level} seed={seed}: "
                f"2Q={two_qubit}, "
                f"CX={cx}, depth={depth}"
            )


print("\n========== BEST RESOURCE SETTINGS ==========")

for name in CANDIDATE_NAMES:
    group = [
        r for r in rows
        if r["candidate"] == name
    ]

    best = min(
        group,
        key=lambda r: (
            r["native_two_qubit_gates"],
            r["compiled_depth"]
        ),
    )

    print(
        f"{name}: "
        f"level={best['level']}, "
        f"seed={best['seed_transpiler']}, "
        f"2Q={best['native_two_qubit_gates']}, "
        f"depth={best['compiled_depth']}"
    )


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "x", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)


print("\nPreflight resource checks: PASSED")
print(f"Saved: {OUTPUT}")
print(
    "FakeGuadalupe compiler resource sweep completed!"
)
