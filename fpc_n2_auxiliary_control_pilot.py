
"""CSC689 — N=2 auxiliary control experiment.

Compare original FPC, no auxiliary, and centered-triangle Z
on three development graphs.

Reuse earlier optimized parameters where possible.
Train missing configurations with identical settings.
Use independent noisy measurements for validation.

No existing results are overwritten.
"""

import ast
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from fpc_auxiliary_candidates import (
    build_auxiliary_fpc_circuit,
    generate_auxiliary_candidates,
)
from cvar_objective import cvar_cut_from_counts
from maxcut_classical import cut_value


N = 2
T = 4.0
ALPHA = 0.95
MAX_EVALS = 80

STARTS = (
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
)

SHOTS = 4096
REPEATS = 4

NAMES = (
    "original_uniform_z",
    "no_auxiliary",
    "centered_triangle_z",
)

SOURCE = Path(
    "results/fpc_shallow_depth_noise_pilot.csv"
)

RUNS = Path(
    "results/fpc_n2_auxiliary_control_runs.csv"
)

SUMMARY = Path(
    "results/fpc_n2_auxiliary_control_summary.csv"
)

for path in (RUNS, SUMMARY):
    if path.exists():
        raise FileExistsError(
            f"Preserving previous result: {path}"
        )

if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

with SOURCE.open(
    newline="", encoding="utf-8"
) as handle:
    saved = list(csv.DictReader(handle))


catalog = generate_unique_graphs(
    8, target_count=3
)

assert [g["seed"] for g in catalog] == [0, 2, 3]

backend = FakeGuadalupeV2()

ideal_sim = AerSimulator(
    method="matrix_product_state"
)

noisy_sim = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)

# Reproducible, well-separated simulator seeds.
seed_pool = np.arange(
    110003, 10_000_000, 100003,
    dtype=np.int64
)

seed_rng = np.random.default_rng(6892026)

seeds = iter(
    int(s)
    for s in seed_rng.choice(
        seed_pool,
        size=len(catalog) * len(NAMES) * REPEATS,
        replace=False,
    )
)


def circuit_for(graph, candidate, params):
    return build_auxiliary_fpc_circuit(
        graph["edges"],
        graph["n"],
        params,
        N,
        candidate,
        T=T,
    )


def exact_metrics(graph, candidate, params, scores):
    state = Statevector.from_instruction(
        circuit_for(graph, candidate, params)
    )

    probabilities = state.probabilities()

    mean = float(
        np.dot(probabilities, scores)
    )

    cvar = float(
        cvar_cut_from_counts(
            state.probabilities_dict(),
            graph["edges"],
            alpha=ALPHA,
        )
    )

    return mean, cvar


def get_trained_parameters(graph, name, candidate, scores):
    graph_id = f"n8_seed{graph['seed']}"

    matches = [
        row for row in saved
        if row["graph_id"] == graph_id
        and row["candidate"] == name
        and int(row["N"]) == N
    ]

    if len(matches) == 1:
        params = np.array(
            ast.literal_eval(
                matches[0]["best_parameters"]
            ),
            dtype=float,
        )

        assert params.shape == (3,)

        return (
            params,
            "reused",
            int(matches[0]["training_evaluations_both_starts"]),
        )

    assert not matches

    winner = None
    total_calls = 0

    for initial in STARTS:
        best = {
            "cvar": -np.inf,
            "params": initial.copy(),
        }

        calls = [0]

        def loss(values):
            calls[0] += 1

            values = np.clip(
                np.asarray(values, dtype=float),
                0, 1,
            )

            _, cvar = exact_metrics(
                graph, candidate, values, scores
            )

            if cvar > best["cvar"] + 1e-12:
                best["cvar"] = cvar
                best["params"] = values.copy()

            return -cvar

        result = minimize(
            loss,
            initial.copy(),
            method="COBYLA",
            bounds=[(0.0, 1.0)] * 3,
            options={
                "maxiter": MAX_EVALS,
                "rhobeg": 0.2,
                "tol": 1e-5,
            },
        )

        assert result.nfev == calls[0] <= MAX_EVALS

        total_calls += calls[0]

        if (
            winner is None
            or best["cvar"] > winner["cvar"] + 1e-12
        ):
            winner = best

    return (
        winner["params"],
        "trained_now",
        total_calls,
    )


def measurement_summary(counts, edges, optimum):
    histogram = np.zeros(
        optimum + 1,
        dtype=np.int64,
    )

    for bitstring, count in counts.items():
        score = cut_value(
            edges,
            bitstring.replace(" ", "")[::-1],
        )

        histogram[score] += int(count)

    assert histogram.sum() == sum(counts.values())

    values = (
        np.arange(optimum + 1, dtype=float)
        / optimum
    )

    probabilities = histogram / histogram.sum()

    mean = float(
        np.dot(probabilities, values)
    )

    variance = float(
        np.dot(
            probabilities,
            (values - mean) ** 2,
        )
    )

    p_opt = float(
        histogram[optimum] / histogram.sum()
    )

    return mean, variance, p_opt


print(
    "========== N=2 AUXILIARY CONTROL PILOT ==========",
    flush=True,
)

print(
    f"Backend: {backend.name} | "
    f"FPC N={N}, T={T}, alpha={ALPHA}"
)

print(
    f"Noisy validation: {REPEATS} x "
    f"{SHOTS} shots per candidate"
)

print(
    f"Ideal training: COBYLA, "
    f"{len(STARTS)} starts, "
    f"max {MAX_EVALS} evals/start"
)

print(
    "Development graphs only; "
    "includes no-auxiliary control.\n",
    flush=True,
)


run_rows = []
summary_rows = []

for graph in catalog:
    graph_id = f"n8_seed{graph['seed']}"

    optimum = graph["optimum"]
    edges = graph["edges"]
    n = graph["n"]

    candidates = {
        c["name"]: c
        for c in generate_auxiliary_candidates(graph)
    }

    assert all(
        name in candidates for name in NAMES
    )

    scores = np.array([
        cut_value(
            edges,
            format(i, f"0{n}b")[::-1],
        )
        for i in range(2**n)
    ], dtype=float)

    assert int(scores.max()) == optimum

    print(
        f"--- {graph_id}, optimum={optimum} ---",
        flush=True,
    )

    graph_rows = {}

    for name in NAMES:
        candidate = candidates[name]

        params, origin, training_evals = (
            get_trained_parameters(
                graph, name, candidate, scores
            )
        )

        circuit = circuit_for(
            graph, candidate, params
        )

        exact_mean, exact_cvar = exact_metrics(
            graph, candidate, params, scores
        )

        measured = circuit.copy()
        measured.measure_all()

        compiled = transpile(
            measured,
            backend=backend,
            optimization_level=2,
            seed_transpiler=2027,
        )

        two_qubit = sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        )

        depth = int(compiled.depth())

        ideal_counts = ideal_sim.run(
            compiled,
            shots=4096,
            seed_simulator=683000 + graph["seed"],
        ).result().get_counts()

        ideal_sampled_ratio, _, _ = (
            measurement_summary(
                ideal_counts,
                edges,
                optimum,
            )
        )

        assert abs(
            ideal_sampled_ratio
            - exact_mean / optimum
        ) < 0.04, (
            f"Compiled ideal mismatch: {graph_id}/{name}"
        )

        histogram_total = np.zeros(
            optimum + 1,
            dtype=np.int64,
        )

        repetition_ratios = []

        for rep in range(REPEATS):
            seed = next(seeds)

            counts = noisy_sim.run(
                compiled,
                shots=SHOTS,
                seed_simulator=seed,
            ).result().get_counts()

            mean_ratio, variance_ratio, p_opt = (
                measurement_summary(
                    counts, edges, optimum
                )
            )

            repetition_ratios.append(mean_ratio)

            for bits, count in counts.items():
                score = cut_value(
                    edges,
                    bits.replace(" ", "")[::-1],
                )

                histogram_total[score] += count

            run_rows.append({
                "graph_id": graph_id,
                "candidate": name,
                "repeat": rep,
                "seed_simulator": seed,
                "shots": SHOTS,
                "noisy_ratio": mean_ratio,
                "noisy_popt": p_opt,
                "within_shot_variance_ratio": variance_ratio,
            })

        pooled_prob = (
            histogram_total / histogram_total.sum()
        )

        values = (
            np.arange(optimum + 1, dtype=float)
            / optimum
        )

        pooled_mean = float(
            np.dot(pooled_prob, values)
        )

        pooled_variance = float(
            np.dot(
                pooled_prob,
                (values - pooled_mean) ** 2,
            )
        )

        shot_sem = float(
            np.sqrt(
                pooled_variance / histogram_total.sum()
            )
        )

        observed_sd = float(
            np.std(repetition_ratios, ddof=1)
        )

        row = {
            "graph_id": graph_id,
            "candidate": name,
            "params_source": origin,
            "parameters": repr(params.tolist()),
            "training_evals_two_starts": training_evals,
            "N": N,
            "T": T,
            "alpha": ALPHA,
            "ideal_ratio": exact_mean / optimum,
            "ideal_cvar": exact_cvar,
            "noisy_ratio": pooled_mean,
            "noisy_ratio_shot_sem": shot_sem,
            "observed_repetition_sd": observed_sd,
            "expected_repetition_sd": float(
                np.sqrt(pooled_variance / SHOTS)
            ),
            "two_qubit_gates": two_qubit,
            "compiled_depth": depth,
            "total_noisy_shots": SHOTS * REPEATS,
        }

        graph_rows[name] = row
        summary_rows.append(row)

        print(
            f"  {name:22s} "
            f"ideal={row['ideal_ratio']:.6f} "
            f"noisy={pooled_mean:.6f} "
            f"SD={observed_sd:.6f} "
            f"2Q={two_qubit} "
            f"source={origin}",
            flush=True,
        )

    original = graph_rows["original_uniform_z"]

    for name in NAMES[1:]:
        candidate = graph_rows[name]

        delta = (
            candidate["noisy_ratio"]
            - original["noisy_ratio"]
        )

        difference_sem = float(
            np.hypot(
                candidate["noisy_ratio_shot_sem"],
                original["noisy_ratio_shot_sem"],
            )
        )

        lower = delta - 1.96 * difference_sem
        upper = delta + 1.96 * difference_sem

        print(
            f"  {name} - original: "
            f"{delta:+.6f} "
            f"(approx. 95% shot CI "
            f"[{lower:+.6f}, {upper:+.6f}])",
            flush=True,
        )

    print(flush=True)


for path, data in (
    (RUNS, run_rows),
    (SUMMARY, summary_rows),
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=data[0].keys(),
        )

        writer.writeheader()
        writer.writerows(data)


print(f"Saved: {RUNS}")
print(f"Saved: {SUMMARY}")
print(
    "N=2 auxiliary control pilot completed!",
    flush=True,
)
