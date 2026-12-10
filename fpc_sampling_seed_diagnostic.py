
"""CSC689: diagnose unexpectedly small noisy-shot variability.

No retraining. Uses one n=8 development circuit and a simple H-gate
control. Preserves all existing results; saves both summary and counts.
"""

import ast
import csv
import json
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from maxcut_classical import cut_value

SOURCE = Path("results/fpc_shallow_depth_noise_pilot.csv")
SUMMARY = Path("results/fpc_sampling_seed_diagnostic.csv")
RAW = Path("results/fpc_sampling_seed_diagnostic_counts.json")

for path in (SUMMARY, RAW):
    if path.exists():
        raise FileExistsError(f"Preserving existing file: {path}")

SEEDS = (31001, 31002, 31003, 823741, 176201)
SHOT_COUNTS = (512, 2048)

with SOURCE.open(newline="", encoding="utf-8") as file:
    prior = list(csv.DictReader(file))

backend = FakeGuadalupeV2()
simulator = AerSimulator.from_backend(
    backend, method="matrix_product_state"
)

# Control: a fair bit from a one-qubit Hadamard circuit.
control = QuantumCircuit(1, 1)
control.h(0)
control.measure(0, 0)
control = transpile(
    control, backend=backend,
    optimization_level=2, seed_transpiler=2027,
)

graph = generate_unique_graphs(8, target_count=1)[0]
assert graph["seed"] == 0
n, edges, optimum = graph["n"], graph["edges"], graph["optimum"]

selected = [
    row for row in prior
    if row["graph_id"] == "n8_seed0"
    and row["candidate"] == "original_uniform_z"
    and int(row["N"]) == 2
]
assert len(selected) == 1

params = np.asarray(
    ast.literal_eval(selected[0]["best_parameters"]), dtype=float
)

candidates = {
    item["name"]: item
    for item in generate_auxiliary_candidates(graph)
}

fpc = build_auxiliary_fpc_circuit(
    edges, n, params, 2,
    candidates["original_uniform_z"], T=4.0
)
fpc.measure_all()
fpc = transpile(
    fpc, backend=backend,
    optimization_level=2, seed_transpiler=2027,
)

print("=== NOISY SAMPLING SEED DIAGNOSTIC ===", flush=True)
print(f"Backend: {backend.name}; method: matrix_product_state")
print(f"Seeds: {SEEDS}")
print(f"Shot counts: {SHOT_COUNTS}")
print("One-qubit H control and saved n8_seed0 FPC N=2.",
      flush=True)

rows = []
raw = {}

for circuit_name, circuit in (
    ("hadamard_control", control),
    ("fpc_n8_seed0_N2", fpc),
):
    for shots in SHOT_COUNTS:
        run_counts = []
        ratios = []
        score_hist = np.zeros(
            2 if circuit_name == "hadamard_control"
            else optimum + 1,
            dtype=float,
        )

        print(f"\n{circuit_name}: shots={shots}", flush=True)

        for seed in SEEDS:
            result = simulator.run(
                circuit, shots=shots, seed_simulator=seed
            ).result()

            counts = result.get_counts()
            assert sum(counts.values()) == shots

            histogram = np.zeros_like(score_hist)

            for bitstring, count in counts.items():
                clean_bits = bitstring.replace(" ", "")

                if circuit_name == "hadamard_control":
                    score = int(clean_bits, 2)
                else:
                    score = cut_value(
                        edges, clean_bits[::-1]
                    )

                histogram[score] += count

            ratio = float(
                np.dot(
                    histogram,
                    np.arange(len(histogram))
                ) / (
                    shots * (
                        1 if circuit_name == "hadamard_control"
                        else optimum
                    )
                )
            )

            score_hist += histogram
            ratios.append(ratio)
            run_counts.append(counts)

            rows.append({
                "circuit": circuit_name,
                "shots": shots,
                "seed": seed,
                "mean_ratio": ratio,
                "distinct_bitstrings": len(counts),
            })

            raw[
                f"{circuit_name}_shots{shots}_seed{seed}"
            ] = counts

            print(
                f"  seed={seed}: mean={ratio:.6f}, "
                f"distinct_bitstrings={len(counts)}",
                flush=True,
            )

        values = np.arange(
            len(score_hist), dtype=float
        )

        values /= (
            1 if circuit_name == "hadamard_control"
            else optimum
        )

        distribution = score_hist / score_hist.sum()

        variance = max(
            0.0,
            float(
                np.dot(distribution, values**2)
                - np.dot(distribution, values)**2
            ),
        )

        expected_sd = np.sqrt(variance / shots)
        observed_sd = float(np.std(ratios, ddof=1))

        same_histograms = all(
            counts == run_counts[0]
            for counts in run_counts[1:]
        )

        print(
            f"  observed SD={observed_sd:.6f}; "
            f"expected independent-shot SD={expected_sd:.6f}; "
            f"ratio={observed_sd / expected_sd:.3f}; "
            f"identical counts={same_histograms}",
            flush=True,
        )

        if (
            expected_sd > 0
            and observed_sd / expected_sd < 0.2
        ):
            print(
                "  WARNING: unexpectedly small "
                "between-seed variation.",
                flush=True,
            )


SUMMARY.parent.mkdir(parents=True, exist_ok=True)

with SUMMARY.open(
    "x", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

with RAW.open("x", encoding="utf-8") as file:
    json.dump(raw, file, indent=2, sort_keys=True)

print(f"\nSaved: {SUMMARY}")
print(f"Saved raw distributions: {RAW}")
print("Sampling-seed diagnostic completed!", flush=True)
