
"""CSC689 — Frozen Benchmark V1 Execution Preflight.

Check manifest consistency, original algorithm circuits,
noiseless and noisy execution, backend capacity, and
budget handling before independent benchmarks.

No held-out graph is used for performance evaluation.
No existing files are modified.
"""

import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np

from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from qaoa_core import build_qaoa_circuit
from fpc_qaoa import build_fpc_qaoa_circuit
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from fpc_auxiliary_selection_policy import (
    MIN_GAIN,
    CONFIDENCE_Z,
    MAX_2Q_RATIO,
    MAX_DEPTH_RATIO,
    NOISE_DROP_WEIGHT,
    RESOURCE_WEIGHT,
)
from maxcut_classical import cut_value
from cvar_objective import mean_cut_from_counts


MANIFEST = Path(
    "results/csc689_benchmark_manifest_v1.json"
)

OUTPUT = Path(
    "results/csc689_benchmark_preflight_v1.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing result: {OUTPUT}"
    )

with MANIFEST.open(
    encoding="utf-8"
) as file:
    config = json.load(file)


# ---------- Manifest validation ----------

assert config["protocol_id"] == "CSC689_AUX_FPC_V1"

assert len(config["development_graphs"]) == 5
assert len(config["held_out_graphs"]) == 7

development_ids = {
    g["id"] for g in config["development_graphs"]
}

test_ids = {
    g["id"] for g in config["held_out_graphs"]
}

assert development_ids.isdisjoint(test_ids)

assert config["algorithm"]["fpc_N"] == 2
assert config["algorithm"]["fpc_T"] == 4.0
assert config["algorithm"]["cvar_alpha"] == 0.95

policy_settings = {
    "min_gain": MIN_GAIN,
    "confidence_z": CONFIDENCE_Z,
    "max_2q_ratio": MAX_2Q_RATIO,
    "max_depth_ratio": MAX_DEPTH_RATIO,
    "noise_drop_weight": NOISE_DROP_WEIGHT,
    "resource_weight": RESOURCE_WEIGHT,
}

assert (
    config["algorithm"]["policy_thresholds"]
    == policy_settings
), "Policy code differs from frozen manifest."

budget = config["budget_caps"]

assert budget["total_calls"] == 120
assert budget["selector_ideal_preview_max"] == 39
assert budget["selector_noisy_screen_max"] == 9
assert budget["selector_noisy_continuation_max"] == 72

print("=== CSC689 BENCHMARK EXECUTION PREFLIGHT ===")
print("Frozen manifest consistency: PASSED")
print("Policy threshold consistency: PASSED")


# ---------- Budget adaptation ----------

print("\n========== CANDIDATE BUDGET CHECK ==========")

for candidate_count in (2, 3):
    ideal_calls = 13 * candidate_count
    noisy_screen_calls = 3 * candidate_count

    continuation_cap = min(
        budget["selector_noisy_continuation_max"],
        budget["total_calls"]
        - ideal_calls
        - noisy_screen_calls,
    )

    total = (
        ideal_calls
        + noisy_screen_calls
        + continuation_cap
    )

    assert ideal_calls <= 39
    assert noisy_screen_calls <= 9
    assert noisy_screen_calls + continuation_cap <= 81
    assert total <= 120
    assert continuation_cap >= 0

    print(
        f"{candidate_count} candidates: "
        f"ideal={ideal_calls}, "
        f"noisy_screen={noisy_screen_calls}, "
        f"continuation_cap={continuation_cap}, "
        f"total_max={total}"
    )

print("Candidate budget checks: PASSED")


# ---------- Simulator setup ----------

backend = FakeGuadalupeV2()

assert backend.num_qubits >= 10

ideal_sim = AerSimulator(
    method="matrix_product_state"
)

noisy_sim = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)

level = config["simulation"]["compiler_level"]
compiler_seed = config["simulation"]["compiler_seed"]

print("\n========== BACKEND ==========")
print(f"Backend: {backend.name}")
print(f"Physical qubits: {backend.num_qubits}")
print(f"Compiler: level={level}, seed={compiler_seed}")


# ---------- Development graph ----------

graph = generate_unique_graphs(
    8, target_count=1
)[0]

assert graph["seed"] == 0

dev_record = next(
    g for g in config["development_graphs"]
    if g["id"] == "n8_seed0"
)

assert graph["edges"] == [
    tuple(edge)
    for edge in dev_record["edges"]
]

n = graph["n"]
edges = graph["edges"]
optimum = graph["optimum"]

scores = np.asarray([
    cut_value(
        edges,
        format(i, f"0{n}b")[::-1]
    )
    for i in range(2 ** n)
], dtype=float)

assert int(scores.max()) == optimum

candidates = {
    candidate["name"]: candidate
    for candidate in generate_auxiliary_candidates(graph)
}


# ---------- Build validation circuits ----------

fpc_params = np.array([0.7, 0.4, 0.5])

qaoa_normalized = np.array([
    0.2, 0.45, 0.3, 0.6
])

qaoa_angles = np.concatenate([
    2 * np.pi * qaoa_normalized[:2],
    np.pi * qaoa_normalized[2:],
])

circuits = {
    "QAOA_p2": build_qaoa_circuit(
        edges, n, qaoa_angles
    ),
    "original_FPC_N2": build_fpc_qaoa_circuit(
        edges, n, fpc_params, 2, T=4.0
    ),
    "no_auxiliary_FPC_N2": (
        build_auxiliary_fpc_circuit(
            edges, n, fpc_params, 2,
            candidates["no_auxiliary"], T=4.0
        )
    ),
    "triangle_FPC_N2": (
        build_auxiliary_fpc_circuit(
            edges, n, fpc_params, 2,
            candidates["centered_triangle_z"], T=4.0
        )
    ),
}

# Verify original FPC matches the candidate interface.
reference = Statevector.from_instruction(
    circuits["original_FPC_N2"]
).probabilities()

candidate_original = Statevector.from_instruction(
    build_auxiliary_fpc_circuit(
        edges, n, fpc_params, 2,
        candidates["original_uniform_z"], T=4.0
    )
).probabilities()

assert np.allclose(
    reference,
    candidate_original,
    atol=1e-10,
)

print("\nOriginal FPC circuit equivalence: PASSED")


# ---------- Execute development-graph circuits ----------

IDEAL_SHOTS = 2048
NOISY_SHOTS = 256

rows = []

print("\n========== DEVELOPMENT CIRCUIT CHECK ==========")

for name, circuit in circuits.items():

    exact_probabilities = Statevector.from_instruction(
        circuit
    ).probabilities()

    exact_ratio = float(
        np.dot(exact_probabilities, scores) / optimum
    )

    measured = circuit.copy()
    measured.measure_all()

    compiled = transpile(
        measured,
        backend=backend,
        optimization_level=level,
        seed_transpiler=compiler_seed,
    )

    ideal_counts = ideal_sim.run(
        compiled,
        shots=IDEAL_SHOTS,
        seed_simulator=812341,
    ).result().get_counts()

    sampled_ideal_ratio = (
        mean_cut_from_counts(ideal_counts, edges)
        / optimum
    )

    assert abs(
        sampled_ideal_ratio - exact_ratio
    ) < 0.04, (
        f"Compilation check failed for {name}"
    )

    noisy_counts = noisy_sim.run(
        compiled,
        shots=NOISY_SHOTS,
        seed_simulator=932147,
    ).result().get_counts()

    assert sum(noisy_counts.values()) == NOISY_SHOTS

    noisy_ratio = (
        mean_cut_from_counts(noisy_counts, edges)
        / optimum
    )

    two_qubit = sum(
        len(instruction.qubits) == 2
        for instruction in compiled.data
    )

    rows.append({
        "case": name,
        "graph": "n8_seed0_development",
        "exact_ratio": exact_ratio,
        "sampled_ideal_ratio": sampled_ideal_ratio,
        "sampled_noisy_ratio": noisy_ratio,
        "native_2q": two_qubit,
        "compiled_depth": compiled.depth(),
    })

    print(
        f"{name}: "
        f"ideal={exact_ratio:.6f}, "
        f"sampled_ideal={sampled_ideal_ratio:.6f}, "
        f"noisy={noisy_ratio:.6f}, "
        f"2Q={two_qubit}, "
        f"depth={compiled.depth()}",
        flush=True,
    )


# ---------- Independent 10-qubit compiler capacity ----------

# Synthetic compiler-only graph.
# It must NOT be one of our held-out graphs.

print("\n========== 10-QUBIT COMPILER CHECK ==========")

test_graphs = []

for record in config["held_out_graphs"]:
    if record["n"] != 10:
        continue

    g = nx.Graph()
    g.add_nodes_from(range(10))
    g.add_edges_from(record["edges"])
    test_graphs.append(g)

synthetic = None

for seed in range(900001, 900051):
    candidate_graph = nx.random_regular_graph(
        5, 10, seed=seed
    )

    if not any(
        nx.is_isomorphic(candidate_graph, held_out)
        for held_out in test_graphs
    ):
        synthetic = candidate_graph
        break

assert synthetic is not None

synthetic_edges = sorted(
    tuple(sorted(edge))
    for edge in synthetic.edges()
)

ten_circuit = build_fpc_qaoa_circuit(
    synthetic_edges,
    10,
    fpc_params,
    2,
    T=4.0,
)

ten_circuit.measure_all()

ten_compiled = transpile(
    ten_circuit,
    backend=backend,
    optimization_level=level,
    seed_transpiler=compiler_seed,
)

ten_2q = sum(
    len(instruction.qubits) == 2
    for instruction in ten_compiled.data
)

assert ten_2q > 0
assert ten_compiled.depth() > 0

print(
    f"Synthetic 10-qubit circuit: "
    f"2Q={ten_2q}, "
    f"depth={ten_compiled.depth()}"
)

print(
    "10-qubit backend compilation: PASSED"
)
print(
    "No held-out performance measurements performed."
)


# ---------- Save preflight evidence ----------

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

print(f"\nSaved: {OUTPUT}")
print("Benchmark execution preflight completed!")
