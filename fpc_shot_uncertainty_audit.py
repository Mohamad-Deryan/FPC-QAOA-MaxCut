
"""CSC689 — Audit sampling uncertainty in the FPC N=2 pilot.

Uses four fresh FakeGuadalupe noisy samples, without retraining.
Preserves all previous scripts and CSV files.
"""

import ast
import csv
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from maxcut_classical import cut_value


N = 2
T = 4.0
AUDIT_SHOTS = 4096
PREVIOUS_SHOTS = 10000

CANDIDATES = (
    "original_uniform_z",
    "centered_triangle_z",
)

TRAINING_CSV = Path(
    "results/fpc_shallow_depth_noise_pilot.csv"
)
CONFIRMATION_CSV = Path(
    "results/fpc_n2_noise_confirmation.csv"
)
OUTPUT = Path(
    "results/fpc_shot_uncertainty_audit.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Existing audit protected: {OUTPUT}"
    )


def read_csv(path):
    with path.open(
        newline="", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


training = read_csv(TRAINING_CSV)
previous = read_csv(CONFIRMATION_CSV)

backend = FakeGuadalupeV2()

noisy_sim = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)

graphs = generate_unique_graphs(
    8, target_count=3
)

selected_graphs = (
    graphs[0],
    graphs[2],
)


print(
    "========== N=2 SHOT UNCERTAINTY AUDIT ==========",
    flush=True
)
print(f"Backend: {backend.name}")
print(f"Audit shots per candidate: {AUDIT_SHOTS}")
print("Previous confirmation: 5 x 10,000 shots")
print(
    "Checking empirical SD against "
    "shot-outcome variance.\n",
    flush=True
)


rows = []

for graph in selected_graphs:
    graph_id = f"n8_seed{graph['seed']}"
    edges = graph["edges"]
    n = graph["n"]
    optimum = graph["optimum"]

    candidates = {
        c["name"]: c
        for c in generate_auxiliary_candidates(graph)
    }

    print(f"--- {graph_id} ---", flush=True)

    for index, name in enumerate(CANDIDATES):
        saved = [
            r for r in training
            if r["graph_id"] == graph_id
            and r["candidate"] == name
            and int(r["N"]) == N
        ]

        assert len(saved) == 1

        params = np.asarray(
            ast.literal_eval(
                saved[0]["best_parameters"]
            ),
            dtype=float
        )

        assert params.shape == (3,)

        circuit = build_auxiliary_fpc_circuit(
            edges,
            n,
            params,
            N,
            candidates[name],
            T=T
        )

        circuit.measure_all()

        compiled = transpile(
            circuit,
            backend=backend,
            optimization_level=2,
            seed_transpiler=2027
        )

        counts = noisy_sim.run(
            compiled,
            shots=AUDIT_SHOTS,
            seed_simulator=88001 + index
        ).result().get_counts()

        assert sum(counts.values()) == AUDIT_SHOTS

        # Estimate the distribution of cut scores
        # directly from the sampled bitstrings.
        histogram = np.zeros(
            optimum + 1, dtype=float
        )

        for bitstring, count in counts.items():
            cut = cut_value(
                edges,
                bitstring.replace(" ", "")[::-1]
            )
            histogram[cut] += count

        probabilities = histogram / AUDIT_SHOTS

        values = np.arange(
            optimum + 1, dtype=float
        )

        mean_cut = float(
            probabilities @ values
        )

        variance_cut = float(
            probabilities @ (values - mean_cut) ** 2
        )

        # Expected standard deviation of a
        # 10,000-shot approximation-ratio estimate.
        expected_sd = (
            np.sqrt(
                variance_cut / PREVIOUS_SHOTS
            ) / optimum
        )

        # Read the five previous noisy repetitions.
        old = sorted(
            (
                r for r in previous
                if r["graph_id"] == graph_id
                and r["candidate"] == name
            ),
            key=lambda r: int(r["repeat"])
        )

        assert len(old) == 5
        assert all(
            int(r["shots"]) == PREVIOUS_SHOTS
            for r in old
        )

        old_ratios = np.asarray([
            float(r["noisy_ratio"])
            for r in old
        ])

        observed_sd = float(
            old_ratios.std(ddof=1)
        )

        sd_fraction = (
            observed_sd / expected_sd
            if expected_sd > 0
            else float("nan")
        )

        row = {
            "graph_id": graph_id,
            "candidate": name,
            "prior_mean_ratio": float(
                old_ratios.mean()
            ),
            "prior_empirical_sd": observed_sd,
            "expected_shot_sd": float(expected_sd),
            "sd_fraction": float(sd_fraction),
            "audit_mean_ratio": mean_cut / optimum,
            "audit_variance_cut": variance_cut,
            "audit_shots": AUDIT_SHOTS,
            "prior_shots": PREVIOUS_SHOTS,
            "compiled_2q_gates": sum(
                len(inst.qubits) == 2
                for inst in compiled.data
            ),
            "compiled_depth": int(
                compiled.depth()
            ),
        }

        rows.append(row)

        print(
            f"{name}: "
            f"prior_ratio={old_ratios.mean():.6f} | "
            f"prior_SD={observed_sd:.6f} | "
            f"expected_SD={expected_sd:.6f} | "
            f"SD_fraction={sd_fraction:.3f}",
            flush=True
        )

    original, triangle = rows[-2:]

    improvement = (
        triangle["prior_mean_ratio"]
        - original["prior_mean_ratio"]
    )

    print(
        f"Triangle minus original: "
        f"{improvement:+.6f}",
        flush=True
    )

    if min(
        original["sd_fraction"],
        triangle["sd_fraction"]
    ) < 0.2:
        print(
            "WARNING: Previous repetitions varied "
            "much less than independent-shot "
            "sampling predicts.",
            flush=True
        )

    print()


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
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


print(f"Saved: {OUTPUT}")
print("Shot-uncertainty audit completed!")
