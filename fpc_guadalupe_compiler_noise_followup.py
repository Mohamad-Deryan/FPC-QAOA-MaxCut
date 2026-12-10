
"""CSC689 — Noise after FakeGuadalupe circuit compilation.

Development n8_seed0 only, using saved ideal-optimized parameters.
Compare preflight compilation with the lower-CX compilation found
in the previous sweep. No optimization or previous results overwritten.
"""

import ast
import csv
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from cvar_objective import mean_cut_from_counts, cvar_cut_from_counts
from maxcut_classical import cut_value

GRAPH_ID = "n8_seed0"
N, T, ALPHA = 5, 4.0, 0.95
SHOTS = 1024
REPEATS = 3
IDEAL_CHECK_SHOTS = 4096

CANDIDATES = (
    "original_uniform_z",
    "centered_triangle_z",
)

SETTINGS = (
    ("preflight", 1, 2026),
    ("lower_cx", 2, 2027),
)

OPTIMIZATION_CSV = Path(
    "results/fpc_auxiliary_optimization_screen.csv"
)
COMPILATION_CSV = Path(
    "results/fpc_guadalupe_compiler_sweep.csv"
)
OUTPUT = Path(
    "results/fpc_guadalupe_compiler_noise_followup.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Protecting existing result: {OUTPUT}"
    )


def csv_rows(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing previous result: {path}"
        )

    with path.open(
        newline="", encoding="utf-8"
    ) as handle:
        return list(csv.DictReader(handle))


optimization_rows = csv_rows(OPTIMIZATION_CSV)
compilation_rows = csv_rows(COMPILATION_CSV)

graph = generate_unique_graphs(
    8, target_count=1
)[0]

assert graph["n"] == 8 and graph["seed"] == 0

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

assert int(scores.max()) == optimum == 12

candidate_map = {
    candidate["name"]: candidate
    for candidate in generate_auxiliary_candidates(graph)
}

backend = FakeGuadalupeV2()

ideal_sim = AerSimulator(
    method="matrix_product_state"
)

noisy_sim = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)


def optimized_parameters(name):
    matches = [
        row for row in optimization_rows
        if row["graph_id"] == GRAPH_ID
        and row["candidate"] == name
        and int(row["restart"]) == 0
    ]

    assert len(matches) == 1, (
        f"Missing saved optimizer result: {name}"
    )

    return np.array(
        ast.literal_eval(
            matches[0]["selected_parameters"]
        ),
        dtype=float
    )


def previous_compilation(name, level, seed):
    matches = [
        row for row in compilation_rows
        if row["graph_id"] == GRAPH_ID
        and row["candidate"] == name
        and int(row["level"]) == level
        and int(row["seed_transpiler"]) == seed
    ]

    assert len(matches) == 1, (
        f"Missing saved compilation: "
        f"{name}, {level}, {seed}"
    )

    return matches[0]


def counts_metrics(counts):
    total_shots = sum(counts.values())

    assert total_shots > 0

    mean = float(
        mean_cut_from_counts(counts, edges)
    )

    cvar = float(
        cvar_cut_from_counts(
            counts,
            edges,
            alpha=ALPHA
        )
    )

    p_opt = sum(
        count
        for bits, count in counts.items()
        if cut_value(
            edges,
            bits.replace(" ", "")[::-1]
        ) == optimum
    ) / total_shots

    return mean / optimum, float(p_opt), cvar


print(
    "========== GUADALUPE COMPILATION NOISE FOLLOW-UP =========="
)
print(
    f"Backend: {backend.name}, "
    f"physical qubits={backend.num_qubits}"
)
print(
    f"Graph: {GRAPH_ID}, "
    f"exact MaxCut optimum={optimum}"
)
print(
    f"FPC: N={N}, T={T}, CVaR alpha={ALPHA}"
)
print(
    f"Shots per noisy repetition: {SHOTS}; "
    f"repeats: {REPEATS}"
)
print(
    f"Ideal consistency check shots: {IDEAL_CHECK_SHOTS}"
)
print(
    "Development graph; saved ideal-trained parameters; NO retraining"
)

results = []

for setting_name, level, compiler_seed in SETTINGS:
    print(
        f"\n========== {setting_name}: "
        f"level={level}, seed={compiler_seed} =========="
    )

    for name in CANDIDATES:
        params = optimized_parameters(name)

        circuit = build_auxiliary_fpc_circuit(
            edges,
            n,
            params,
            N,
            candidate_map[name],
            T=T
        )

        exact_mean = float(
            np.dot(
                Statevector.from_instruction(
                    circuit
                ).probabilities(),
                scores
            )
        )

        measured = circuit.copy()
        measured.measure_all()

        compiled = transpile(
            measured,
            backend=backend,
            optimization_level=level,
            seed_transpiler=compiler_seed
        )

        ops = compiled.count_ops()
        cx = int(ops.get("cx", 0))

        two_q = sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        )

        depth = int(compiled.depth())

        prior = previous_compilation(
            name, level, compiler_seed
        )

        assert two_q == int(
            prior["native_two_qubit_gates"]
        )
        assert cx == int(
            prior["cx_gates"]
        )
        assert depth == int(
            prior["compiled_depth"]
        )

        # Verify logical measurements after
        # physical-qubit mapping.
        ideal_counts = ideal_sim.run(
            compiled,
            shots=IDEAL_CHECK_SHOTS,
            seed_simulator=50011
        ).result().get_counts()

        sampled_ideal_ratio, _, _ = counts_metrics(
            ideal_counts
        )

        exact_ratio = exact_mean / optimum

        assert abs(
            sampled_ideal_ratio - exact_ratio
        ) < 0.025, (
            f"Ideal compilation mismatch for {name} "
            f"at {setting_name}: "
            f"sampled={sampled_ideal_ratio}, "
            f"exact={exact_ratio}"
        )

        noisy_ratios = []

        for repeat in range(REPEATS):
            seed = 63001 + repeat

            counts = noisy_sim.run(
                compiled,
                shots=SHOTS,
                seed_simulator=seed
            ).result().get_counts()

            noisy_ratio, noisy_p_opt, noisy_cvar = (
                counts_metrics(counts)
            )

            noisy_ratios.append(noisy_ratio)

            results.append({
                "graph_id": GRAPH_ID,
                "candidate": name,
                "setting": setting_name,
                "optimization_level": level,
                "transpiler_seed": compiler_seed,
                "repeat": repeat,
                "sampler_seed": seed,
                "shots": SHOTS,
                "exact_ideal_ratio": exact_ratio,
                "compiled_sampled_ideal_ratio": (
                    sampled_ideal_ratio
                ),
                "noisy_ratio": noisy_ratio,
                "noisy_optimal_probability": noisy_p_opt,
                "noisy_cvar": noisy_cvar,
                "cx_count": cx,
                "native_two_qubit_count": two_q,
                "compiled_depth": depth,
                "parameters": repr(params.tolist())
            })

        print(
            f"{name}: "
            f"ideal={exact_ratio:.6f} | "
            f"compiled_ideal={sampled_ideal_ratio:.6f} | "
            f"noisy={np.mean(noisy_ratios):.6f} "
            f"(sd={np.std(noisy_ratios, ddof=1):.6f}) | "
            f"CX={cx} | depth={depth}"
        )


print("\n========== PAIRWISE NOISY DELTAS ==========")

for setting_name, _, _ in SETTINGS:
    orig = sorted(
        (
            row for row in results
            if row["setting"] == setting_name
            and row["candidate"] == CANDIDATES[0]
        ),
        key=lambda row: row["repeat"]
    )

    tri = sorted(
        (
            row for row in results
            if row["setting"] == setting_name
            and row["candidate"] == CANDIDATES[1]
        ),
        key=lambda row: row["repeat"]
    )

    deltas = [
        b["noisy_ratio"] - a["noisy_ratio"]
        for a, b in zip(orig, tri)
    ]

    print(
        f"{setting_name}: "
        f"triangle minus original="
        f"{np.mean(deltas):+.6f} "
        f"(sd={np.std(deltas, ddof=1):.6f})"
    )


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

with OUTPUT.open(
    "x", newline="", encoding="utf-8"
) as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=results[0].keys()
    )

    writer.writeheader()
    writer.writerows(results)


print(
    "\nCompiler and ideal-circuit consistency checks: PASSED"
)
print(f"Saved: {OUTPUT}")
print(
    "Guadalupe compilation noise follow-up completed!"
)
