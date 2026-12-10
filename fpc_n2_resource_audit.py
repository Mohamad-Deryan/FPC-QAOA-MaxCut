
"""CSC689 — Audit N=2 compiled resource differences.

Check why optimized auxiliary candidates can produce
very different native two-qubit gate counts.

No training, noisy sampling, or existing results modified.
"""

import ast
import csv
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from fpc_schedules import build_fpc_schedules
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)


N = 2
T = 4.0

SOURCE = Path(
    "results/fpc_n2_auxiliary_control_summary.csv"
)
OUTPUT = Path(
    "results/fpc_n2_resource_audit.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing result: {OUTPUT}"
    )

with SOURCE.open(
    newline="", encoding="utf-8"
) as file:
    saved = list(csv.DictReader(file))

graphs = generate_unique_graphs(8, target_count=3)
backend = FakeGuadalupeV2()

rows = []

print("========== FPC N=2 RESOURCE AUDIT ==========")
print(f"Backend: {backend.name}")
print("Compilation level=2, seed=2027")
print("No optimization or noisy simulation.\n")


for graph in graphs:
    graph_id = f"n8_seed{graph['seed']}"

    candidates = {
        c["name"]: c
        for c in generate_auxiliary_candidates(graph)
    }

    print(f"--- {graph_id} ---")

    for name in (
        "original_uniform_z",
        "no_auxiliary",
        "centered_triangle_z",
    ):
        matches = [
            r for r in saved
            if r["graph_id"] == graph_id
            and r["candidate"] == name
        ]

        assert len(matches) == 1

        prior = matches[0]

        params = np.asarray(
            ast.literal_eval(prior["parameters"]),
            dtype=float,
        )

        F1, F2, F3 = build_fpc_schedules(params)

        midpoint_times = (
            np.arange(N) + 0.5
        ) / N

        cost_angles = [
            float(T / N * F2(s))
            for s in midpoint_times
        ]

        auxiliary_angles = [
            float(2 * T / N * F3(s))
            for s in midpoint_times
        ]

        circuit = build_auxiliary_fpc_circuit(
            graph["edges"],
            graph["n"],
            params,
            N,
            candidates[name],
            T=T,
        )

        raw_ops = circuit.count_ops()

        measured = circuit.copy()
        measured.measure_all()

        compiled = transpile(
            measured,
            backend=backend,
            optimization_level=2,
            seed_transpiler=2027,
        )

        native_2q = sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        )

        depth = int(compiled.depth())

        prior_2q = int(prior["two_qubit_gates"])
        prior_depth = int(prior["compiled_depth"])

        assert native_2q == prior_2q, (
            f"2Q mismatch: {graph_id}/{name}"
        )

        assert depth == prior_depth, (
            f"Depth mismatch: {graph_id}/{name}"
        )

        row = {
            "graph_id": graph_id,
            "candidate": name,
            "parameters": repr(params.tolist()),
            "cost_angles": repr(cost_angles),
            "auxiliary_angles": repr(
                auxiliary_angles
            ),
            "raw_rzz_count": int(
                raw_ops.get("rzz", 0)
            ),
            "raw_rz_count": int(
                raw_ops.get("rz", 0)
            ),
            "native_two_qubit_count": native_2q,
            "compiled_depth": depth,
            "previous_count_matched": True,
        }

        rows.append(row)

        print(
            f"  {name}: "
            f"2Q={native_2q}, "
            f"depth={depth}"
        )
        print(
            f"    cost angles: "
            f"{np.round(cost_angles, 6)}"
        )
        print(
            f"    auxiliary angles: "
            f"{np.round(auxiliary_angles, 6)}"
        )

    print()


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "x", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys(),
    )
    writer.writeheader()
    writer.writerows(rows)


print("Resource reproducibility checks: PASSED")
print(f"Saved: {OUTPUT}")
print("N=2 resource audit completed!")
