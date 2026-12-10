
"""CSC689 — Ten-qubit device-noise feasibility check.

Uses a synthetic graph non-isomorphic to held-out n=10 graphs.
Compiles QAOA and FPC auxiliary candidates.
Runs small ideal/noisy tests for QAOA and original FPC only.
No optimization or previous results modified.
"""

import csv
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np

from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from qaoa_core import build_qaoa_circuit
from fpc_qaoa import build_fpc_qaoa_circuit
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from maxcut_classical import cut_value
from cvar_objective import mean_cut_from_counts


MANIFEST = Path(
    "results/csc689_benchmark_manifest_v1.json"
)
OUTPUT = Path(
    "results/csc689_ten_qubit_noise_feasibility.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing result: {OUTPUT}"
    )

with MANIFEST.open(encoding="utf-8") as handle:
    config = json.load(handle)

assert config["protocol_id"] == "CSC689_AUX_FPC_V1"
assert config["simulation"]["backend"] == "FakeGuadalupeV2"


# Reconstruct held-out graphs only for isomorphism checking.
# Do not evaluate them.

heldout_ten = []

for record in config["held_out_graphs"]:
    if record["n"] == 10:
        g = nx.Graph()
        g.add_nodes_from(range(10))
        g.add_edges_from(record["edges"])
        heldout_ten.append(g)

assert len(heldout_ten) == 5


# Construct a synthetic graph outside the held-out set.

graph = None
synthetic_seed = None

for seed in range(900001, 900101):
    trial = nx.random_regular_graph(
        5, 10, seed=seed
    )

    if all(
        not nx.is_isomorphic(trial, test)
        for test in heldout_ten
    ):
        graph = trial
        synthetic_seed = seed
        break

assert graph is not None

assert all(
    not nx.is_isomorphic(graph, test)
    for test in heldout_ten
)

n = 10

edges = sorted(
    tuple(sorted(pair))
    for pair in graph.edges()
)

assert len(edges) == 25


# Exact MaxCut scores for the synthetic graph.

scores = np.array([
    cut_value(
        edges,
        format(i, f"0{n}b")[::-1]
    )
    for i in range(2**n)
], dtype=float)

optimum = int(scores.max())


# Set up the device-derived noise model.

backend = FakeGuadalupeV2()

assert backend.num_qubits >= n

level = config["simulation"]["compiler_level"]
compiler_seed = config["simulation"]["compiler_seed"]

ideal_sim = AerSimulator(
    method="matrix_product_state"
)

noisy_sim = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)


# Fixed parameters: no training in this test.

fpc_params = np.array([
    0.7, 0.4, 0.5
])

qaoa_norm = np.array([
    0.2, 0.45, 0.3, 0.6
])

qaoa_angles = np.concatenate((
    2 * np.pi * qaoa_norm[:2],
    np.pi * qaoa_norm[2:]
))


synthetic_info = {
    "graph": graph,
    "k": 5,
    "n": n,
    "edges": edges,
    "seed": synthetic_seed,
    "optimum": optimum,
}

auxiliaries = {
    c["name"]: c
    for c in generate_auxiliary_candidates(
        synthetic_info
    )
}


# Build the circuits.

circuits = {
    "QAOA_p2": build_qaoa_circuit(
        edges, n, qaoa_angles
    ),

    "original_FPC_N2": build_fpc_qaoa_circuit(
        edges, n, fpc_params, 2, T=4.0
    ),

    "no_auxiliary_FPC_N2":
        build_auxiliary_fpc_circuit(
            edges, n, fpc_params, 2,
            auxiliaries["no_auxiliary"],
            T=4.0
        ),
}

if "centered_triangle_z" in auxiliaries:
    circuits["triangle_FPC_N2"] = (
        build_auxiliary_fpc_circuit(
            edges, n, fpc_params, 2,
            auxiliaries["centered_triangle_z"],
            T=4.0
        )
    )


IDEAL_SHOTS = 2048
NOISY_SHOTS = 128


print(
    "========== 10-QUBIT NOISY FEASIBILITY ==========",
    flush=True
)

print(
    f"Synthetic graph seed: {synthetic_seed}; "
    f"edges: {len(edges)}"
)

print(f"Exact MaxCut optimum: {optimum}")

print(
    f"Backend: {backend.name}; "
    f"physical qubits: {backend.num_qubits}"
)

print(
    f"Compiler: level={level}, "
    f"seed={compiler_seed}"
)

print(
    "No held-out graphs used; no training performed.",
    flush=True
)


rows = []

for name, circuit in circuits.items():
    print(
        f"\n--- {name}: compiling ---",
        flush=True
    )

    exact_ratio = float(
        np.dot(
            Statevector.from_instruction(
                circuit
            ).probabilities(),
            scores
        ) / optimum
    )

    measured = circuit.copy()
    measured.measure_all()

    start = time.perf_counter()

    compiled = transpile(
        measured,
        backend=backend,
        optimization_level=level,
        seed_transpiler=compiler_seed,
    )

    compile_seconds = (
        time.perf_counter() - start
    )

    two_q = sum(
        len(inst.qubits) == 2
        for inst in compiled.data
    )

    depth = int(compiled.depth())

    print(
        f"Compiled: 2Q={two_q}, depth={depth}",
        flush=True
    )

    # Limit actual noisy execution to two baseline circuits.
    execute = name in (
        "QAOA_p2",
        "original_FPC_N2",
    )

    ideal_ratio = None
    noisy_ratio = None
    noisy_seconds = None

    if execute:
        ideal_counts = ideal_sim.run(
            compiled,
            shots=IDEAL_SHOTS,
            seed_simulator=521987,
        ).result().get_counts()

        ideal_ratio = float(
            mean_cut_from_counts(
                ideal_counts, edges
            ) / optimum
        )

        assert abs(
            ideal_ratio - exact_ratio
        ) < 0.06, (
            f"Compiled ideal mismatch for {name}"
        )

        print(
            "Ideal sampling check: PASSED",
            flush=True
        )

        print(
            f"Starting {NOISY_SHOTS}-shot "
            "noisy feasibility run...",
            flush=True
        )

        start = time.perf_counter()

        counts = noisy_sim.run(
            compiled,
            shots=NOISY_SHOTS,
            seed_simulator=832741,
        ).result().get_counts()

        noisy_seconds = (
            time.perf_counter() - start
        )

        assert sum(counts.values()) == NOISY_SHOTS

        noisy_ratio = float(
            mean_cut_from_counts(
                counts, edges
            ) / optimum
        )

        print(
            f"Noisy execution PASSED | "
            f"ratio={noisy_ratio:.6f} | "
            f"runtime={noisy_seconds:.2f}s",
            flush=True
        )

    rows.append({
        "synthetic_seed": synthetic_seed,
        "method": name,
        "backend": backend.name,
        "n": n,
        "optimum": optimum,
        "exact_ratio": exact_ratio,
        "sampled_ideal_ratio": ideal_ratio,
        "noisy_ratio": noisy_ratio,
        "noisy_shots": (
            NOISY_SHOTS if execute else 0
        ),
        "compiled_2q": two_q,
        "compiled_depth": depth,
        "compile_seconds": compile_seconds,
        "noisy_seconds": noisy_seconds,
    })


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

with OUTPUT.open(
    "x",
    newline="",
    encoding="utf-8"
) as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


print(
    "\n10-qubit noise execution feasibility: PASSED"
)

print(f"Saved: {OUTPUT}")
