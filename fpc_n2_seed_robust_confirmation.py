
"""CSC689: independent-seed confirmation of N=2 noisy FPC outcomes.

Development graphs only. Uses saved ideal-trained parameters and fresh,
well-separated simulator seeds. Does not modify any earlier results.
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
    build_auxiliary_fpc_circuit,
    generate_auxiliary_candidates,
)
from maxcut_classical import cut_value

N = 2
T = 4.0
SHOTS = 4096
REPEATS = 5
COMPILER_LEVEL = 2
COMPILER_SEED = 2027
NAMES = ("original_uniform_z", "centered_triangle_z")

SOURCE = Path("results/fpc_shallow_depth_noise_pilot.csv")
RUNS_FILE = Path("results/fpc_n2_fresh_seed_runs.csv")
SUMMARY_FILE = Path("results/fpc_n2_fresh_seed_summary.csv")

for path in (RUNS_FILE, SUMMARY_FILE):
    if path.exists():
        raise FileExistsError(f"Preserving existing result: {path}")

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

with SOURCE.open(newline="", encoding="utf-8") as handle:
    saved = list(csv.DictReader(handle))

catalog = generate_unique_graphs(8, target_count=3)
graphs = (catalog[0], catalog[2])
assert [g["seed"] for g in graphs] == [0, 3]

backend = FakeGuadalupeV2()
simulator = AerSimulator.from_backend(
    backend, method="matrix_product_state"
)

# Reproducible, distinct, widely separated seeds.
seed_rng = np.random.default_rng(20261031)

seed_pool = np.arange(
    110_003, 2_000_000, 70_001, dtype=np.int64
)

seeds = seed_rng.permutation(seed_pool)[
    :len(graphs) * len(NAMES) * REPEATS
]

assert len(seeds) == (
    len(graphs) * len(NAMES) * REPEATS
)

seed_iter = iter(int(seed) for seed in seeds)


def saved_parameters(graph_id, name):
    matches = [
        row for row in saved
        if row["graph_id"] == graph_id
        and row["candidate"] == name
        and int(row["N"]) == N
    ]

    assert len(matches) == 1, (
        f"Missing parameters: {graph_id}/{name}"
    )

    values = np.asarray(
        ast.literal_eval(
            matches[0]["best_parameters"]
        ),
        dtype=float,
    )

    assert values.shape == (3,)
    return values


def score_statistics(counts, edges, optimum):
    total = sum(counts.values())
    assert total == SHOTS

    histogram = np.zeros(
        optimum + 1, dtype=np.int64
    )

    for bitstring, count in counts.items():
        score = cut_value(
            edges,
            bitstring.replace(" ", "")[::-1]
        )
        histogram[score] += int(count)

    values = (
        np.arange(optimum + 1, dtype=float)
        / optimum
    )

    probabilities = histogram / total

    mean_ratio = float(
        np.dot(probabilities, values)
    )

    shot_variance = float(
        np.dot(
            probabilities,
            (values - mean_ratio) ** 2
        )
    )

    optimal_probability = float(
        histogram[optimum] / total
    )

    return (
        mean_ratio,
        shot_variance,
        optimal_probability,
    )


print(
    "========== FPC N=2 FRESH-SEED CONFIRMATION ==========",
    flush=True,
)

print(f"Backend: {backend.name}")
print(
    f"N={N}, T={T}, shots={SHOTS}, "
    f"repetitions={REPEATS}"
)
print(
    f"Compiler: level={COMPILER_LEVEL}, "
    f"seed={COMPILER_SEED}"
)
print("Distinct nonconsecutive simulator seeds; no retraining.")
print(
    "Development graphs only; uncertainty is "
    "for shots, not graphs.\n"
)

run_rows = []
summary_rows = []

for graph in graphs:
    graph_id = f"n8_seed{graph['seed']}"
    edges = graph["edges"]
    n = graph["n"]
    optimum = graph["optimum"]

    candidates = {
        item["name"]: item
        for item in generate_auxiliary_candidates(graph)
    }

    summaries = {}

    print(
        f"--- {graph_id} (optimum={optimum}) ---",
        flush=True,
    )

    for name in NAMES:
        params = saved_parameters(graph_id, name)

        circuit = build_auxiliary_fpc_circuit(
            edges, n, params, N,
            candidates[name], T=T
        )

        circuit.measure_all()

        compiled = transpile(
            circuit,
            backend=backend,
            optimization_level=COMPILER_LEVEL,
            seed_transpiler=COMPILER_SEED,
        )

        two_qubit = sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        )

        ratios = []
        variances = []

        for rep in range(REPEATS):
            seed = next(seed_iter)

            counts = simulator.run(
                compiled,
                shots=SHOTS,
                seed_simulator=seed,
            ).result().get_counts()

            ratio, variance, p_opt = (
                score_statistics(
                    counts, edges, optimum
                )
            )

            ratios.append(ratio)
            variances.append(variance)

            run_rows.append({
                "graph_id": graph_id,
                "candidate": name,
                "repetition": rep,
                "seed_simulator": seed,
                "shots": SHOTS,
                "approximation_ratio": ratio,
                "within_shot_variance_ratio": variance,
                "optimal_probability": p_opt,
                "native_two_qubit_gates": two_qubit,
                "compiled_depth": compiled.depth(),
                "parameters": repr(
                    params.tolist()
                ),
            })

            print(
                f"  {name} rep={rep}: "
                f"seed={seed}, ratio={ratio:.6f}",
                flush=True,
            )

        ratios = np.asarray(
            ratios, dtype=float
        )

        pooled_var = (
            float(np.mean(variances))
            * SHOTS / (SHOTS - 1)
        )

        independent_shot_sem = float(
            np.sqrt(
                pooled_var / (REPEATS * SHOTS)
            )
        )

        empirical_sd = float(
            np.std(ratios, ddof=1)
        )

        expected_rep_sd = float(
            np.sqrt(pooled_var / SHOTS)
        )

        summaries[name] = {
            "mean": float(np.mean(ratios)),
            "variance": pooled_var,
            "sem": independent_shot_sem,
            "empirical_sd": empirical_sd,
            "expected_rep_sd": expected_rep_sd,
        }

        print(
            f"  {name}: "
            f"mean={np.mean(ratios):.6f}, "
            f"empirical_SD={empirical_sd:.6f}, "
            f"expected_SD={expected_rep_sd:.6f}, "
            f"2Q={two_qubit}",
            flush=True,
        )

    original = summaries[NAMES[0]]
    triangle = summaries[NAMES[1]]

    delta = (
        triangle["mean"] - original["mean"]
    )

    # Different independent seed streams
    # for the two candidate measurements.
    delta_sem = float(
        np.hypot(
            original["sem"],
            triangle["sem"]
        )
    )

    lower = delta - 1.96 * delta_sem
    upper = delta + 1.96 * delta_sem

    summary_rows.append({
        "graph_id": graph_id,
        "original_mean_ratio": original["mean"],
        "triangle_mean_ratio": triangle["mean"],
        "triangle_minus_original": delta,
        "shot_based_SE_difference": delta_sem,
        "approx_95pct_CI_lower": lower,
        "approx_95pct_CI_upper": upper,
        "shots_per_candidate": SHOTS * REPEATS,
        "repetitions_per_candidate": REPEATS,
        "original_observed_SD": (
            original["empirical_sd"]
        ),
        "original_expected_SD": (
            original["expected_rep_sd"]
        ),
        "triangle_observed_SD": (
            triangle["empirical_sd"]
        ),
        "triangle_expected_SD": (
            triangle["expected_rep_sd"]
        ),
    })

    print(
        f"  Difference (triangle - original): "
        f"{delta:+.6f} "
        f"(approx. 95% shot CI "
        f"[{lower:+.6f}, {upper:+.6f}])\n",
        flush=True,
    )


for path, records in (
    (RUNS_FILE, run_rows),
    (SUMMARY_FILE, summary_rows),
):
    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    with path.open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)


print(f"Saved: {RUNS_FILE}")
print(f"Saved: {SUMMARY_FILE}")
print("Fresh-seed confirmation completed!", flush=True)
