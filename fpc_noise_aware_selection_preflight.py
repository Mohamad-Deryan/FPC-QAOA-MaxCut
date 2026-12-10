
"""CSC689 — Noise-aware auxiliary selection preflight.

Uses previously optimized FPC parameters.
Screens candidates using shot-based ideal/noisy estimates
and native circuit resources, then validates independently.

Development graphs only. No new parameter optimization.
"""

import ast
import csv
from collections import Counter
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
from maxcut_classical import cut_value
from cvar_objective import cvar_cut_from_counts


# Experiment settings
N = 5
T = 4.0
ALPHA = 0.95

LEVEL = 2
TRANSPILE_SEED = 2027

SCREEN_SHOTS = 2048
SCREEN_REPEATS = 2

VALIDATION_SHOTS = 4096
VALIDATION_REPEATS = 3

# Development-only selection thresholds
MIN_NOISY_GAIN_CUT = 0.10
UNCERTAINTY_MULTIPLIER = 2.0
MAX_EXTRA_NOISE_DROP_CUT = 0.20
MAX_DEPTH_RATIO = 1.05

SCREEN_FILE = Path(
    "results/fpc_auxiliary_optimization_screen.csv"
)
ALIGNMENT_FILE = Path(
    "results/fpc_triangle_alignment_pilot.csv"
)

OUTPUT = Path(
    "results/fpc_noise_aware_selection_preflight.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing result: {OUTPUT}"
    )


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing previous experiment: {path}"
        )

    with path.open(
        newline="", encoding="utf-8"
    ) as handle:
        return list(csv.DictReader(handle))


screen_rows = read_csv(SCREEN_FILE)
alignment_rows = read_csv(ALIGNMENT_FILE)

backend = FakeGuadalupeV2()

noisy_sim = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)

ideal_sim = AerSimulator(
    method="matrix_product_state"
)

graphs = generate_unique_graphs(
    8, target_count=3
)


def saved_parameters(graph_id, name):
    if graph_id == "n8_seed3":
        source = alignment_rows
    else:
        source = screen_rows

    matches = [
        row for row in source
        if row["graph_id"] == graph_id
        and row["candidate"] == name
        and int(row["restart"]) == 0
    ]

    assert len(matches) == 1, (
        f"Expected one saved row: {graph_id}, {name}"
    )

    params = np.asarray(
        ast.literal_eval(
            matches[0]["selected_parameters"]
        ),
        dtype=float
    )

    assert params.shape == (3,)

    return params


def summarize(counts, edges, optimum):
    shots = sum(counts.values())
    assert shots > 0

    score_weight = [
        (
            cut_value(
                edges,
                bits.replace(" ", "")[::-1]
            ),
            int(count)
        )
        for bits, count in counts.items()
    ]

    mean = sum(
        score * count
        for score, count in score_weight
    ) / shots

    second = sum(
        score**2 * count
        for score, count in score_weight
    ) / shots

    sem = np.sqrt(
        max(0.0, second - mean**2) / shots
    )

    p_opt = sum(
        count
        for score, count in score_weight
        if score == optimum
    ) / shots

    cvar = cvar_cut_from_counts(
        counts, edges, alpha=ALPHA
    )

    return {
        "mean": float(mean),
        "sem": float(sem),
        "p_opt": float(p_opt),
        "cvar": float(cvar),
    }


def aggregate_samples(
    simulator, circuit, seeds, shots
):
    combined = Counter()

    for seed in seeds:
        counts = simulator.run(
            circuit,
            shots=shots,
            seed_simulator=seed
        ).result().get_counts()

        assert sum(counts.values()) == shots
        combined.update(counts)

    return combined


print(
    "========== NOISE-AWARE AUXILIARY SELECTION PREFLIGHT =========="
)

print(
    f"Backend: {backend.name} "
    f"({backend.num_qubits} physical qubits)"
)

print(
    "Development graphs:",
    ["n8_seed" + str(g["seed"]) for g in graphs]
)

print(f"FPC N={N}, T={T}, CVaR alpha={ALPHA}")

print(
    f"Compiler: level={LEVEL}, "
    f"seed={TRANSPILE_SEED}"
)

print(
    f"Screen: {SCREEN_REPEATS} x {SCREEN_SHOTS} "
    "shots, ideal AND noisy per candidate"
)

print(
    f"Independent validation: "
    f"{VALIDATION_REPEATS} x {VALIDATION_SHOTS} "
    "noisy shots per candidate"
)

print(
    "Uses saved ideal-trained parameters; "
    "this is not noisy retraining."
)


rows = []

for graph in graphs:
    graph_id = f"n8_seed{graph['seed']}"

    n = graph["n"]
    edges = graph["edges"]
    optimum = graph["optimum"]

    candidate_map = {
        c["name"]: c
        for c in generate_auxiliary_candidates(graph)
    }

    names = [
        "original_uniform_z",
        "centered_triangle_z"
    ]

    assert all(
        name in candidate_map for name in names
    )

    measurements = {}

    for name in names:
        params = saved_parameters(graph_id, name)

        circuit = build_auxiliary_fpc_circuit(
            edges,
            n,
            params,
            N,
            candidate_map[name],
            T=T
        )

        measured = circuit.copy()
        measured.measure_all()

        compiled = transpile(
            measured,
            backend=backend,
            optimization_level=LEVEL,
            seed_transpiler=TRANSPILE_SEED
        )

        two_qubit = sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        )

        depth = compiled.depth()

        screen_ideal = summarize(
            aggregate_samples(
                ideal_sim,
                compiled,
                [7101, 7102],
                SCREEN_SHOTS
            ),
            edges,
            optimum
        )

        screen_noisy = summarize(
            aggregate_samples(
                noisy_sim,
                compiled,
                [7101, 7102],
                SCREEN_SHOTS
            ),
            edges,
            optimum
        )

        # Check that compilation preserves the
        # original circuit's ideal solution quality.
        probs = Statevector.from_instruction(
            circuit
        ).probabilities()

        exact_scores = np.array([
            cut_value(
                edges,
                format(i, f"0{n}b")[::-1]
            )
            for i in range(2**n)
        ])

        exact_mean = float(
            np.dot(probs, exact_scores)
        )

        assert abs(
            screen_ideal["mean"] - exact_mean
        ) < 0.25, (
            f"Compiled noiseless mismatch: "
            f"{graph_id}, {name}"
        )

        measurements[name] = {
            "ideal": screen_ideal,
            "noisy": screen_noisy,
            "compiled": compiled,
            "two_qubit": two_qubit,
            "depth": depth,
        }

    original = measurements[names[0]]
    triangle = measurements[names[1]]

    # Screening uses only sampled data.
    gain = (
        triangle["noisy"]["mean"]
        - original["noisy"]["mean"]
    )

    gain_sem = float(
        np.hypot(
            triangle["noisy"]["sem"],
            original["noisy"]["sem"]
        )
    )

    threshold = max(
        MIN_NOISY_GAIN_CUT,
        UNCERTAINTY_MULTIPLIER * gain_sem
    )

    original_drop = (
        original["ideal"]["mean"]
        - original["noisy"]["mean"]
    )

    triangle_drop = (
        triangle["ideal"]["mean"]
        - triangle["noisy"]["mean"]
    )

    extra_drop = triangle_drop - original_drop

    resource_ok = (
        triangle["two_qubit"] <= original["two_qubit"]
        and triangle["depth"]
        <= MAX_DEPTH_RATIO * original["depth"]
    )

    choose_triangle = bool(
        resource_ok
        and gain >= threshold
        and extra_drop <= MAX_EXTRA_NOISE_DROP_CUT
    )

    selected = (
        names[1] if choose_triangle else names[0]
    )

    # Fresh measurements AFTER selection.
    for name in names:
        measurements[name]["validation"] = summarize(
            aggregate_samples(
                noisy_sim,
                measurements[name]["compiled"],
                [9201, 9202, 9203],
                VALIDATION_SHOTS
            ),
            edges,
            optimum
        )

    row = {
        "graph_id": graph_id,
        "screen_shots_per_candidate_per_condition":
            SCREEN_REPEATS * SCREEN_SHOTS,
        "validation_shots_per_candidate":
            VALIDATION_REPEATS * VALIDATION_SHOTS,
        "original_2q": original["two_qubit"],
        "triangle_2q": triangle["two_qubit"],
        "original_depth": original["depth"],
        "triangle_depth": triangle["depth"],
        "resource_eligible": resource_ok,
        "original_screen_ideal_ratio":
            original["ideal"]["mean"] / optimum,
        "triangle_screen_ideal_ratio":
            triangle["ideal"]["mean"] / optimum,
        "original_screen_noisy_ratio":
            original["noisy"]["mean"] / optimum,
        "triangle_screen_noisy_ratio":
            triangle["noisy"]["mean"] / optimum,
        "original_screen_noisy_cvar":
            original["noisy"]["cvar"],
        "triangle_screen_noisy_cvar":
            triangle["noisy"]["cvar"],
        "screen_noisy_gain_cut": gain,
        "screen_gain_sem_cut": gain_sem,
        "required_gain_cut": threshold,
        "extra_noise_drop_cut": extra_drop,
        "selected": selected,
        "original_validation_ratio":
            original["validation"]["mean"] / optimum,
        "triangle_validation_ratio":
            triangle["validation"]["mean"] / optimum,
        "selected_validation_ratio":
            measurements[selected]["validation"]["mean"]
            / optimum,
        "validation_delta_selected_vs_original": (
            measurements[selected]["validation"]["mean"]
            - original["validation"]["mean"]
        ) / optimum,
    }

    rows.append(row)

    print(
        f"\n{graph_id}: "
        f"original={row['original_screen_noisy_ratio']:.6f}, "
        f"triangle={row['triangle_screen_noisy_ratio']:.6f}"
    )

    print(
        f"Screen gain={gain:+.4f} cut | "
        f"required={threshold:.4f} | "
        f"extra noise drop={extra_drop:+.4f}"
    )

    print(
        f"Two-qubit gates: "
        f"{original['two_qubit']} / "
        f"{triangle['two_qubit']}"
    )

    print(f"Selected: {selected}")

    print(
        f"Validation: "
        f"original={row['original_validation_ratio']:.6f}, "
        f"triangle={row['triangle_validation_ratio']:.6f}, "
        f"selected_delta="
        f"{row['validation_delta_selected_vs_original']:+.6f}"
    )


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "x", newline="", encoding="utf-8"
) as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


print("\nNoise-aware selection preflight completed!")
print(f"Saved: {OUTPUT}")
