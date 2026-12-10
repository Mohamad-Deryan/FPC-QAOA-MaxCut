
"""CSC689 — Matched-cost original FPC development control.

Compare the saved auxiliary-selection result against original
FPC with matched noisy training evaluations, with and without
an ideal-preview allowance.

Development graph only. Previous results are preserved.
"""

import ast
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from fpc_schedules import build_fpc_schedules
from fpc_auxiliary_candidates import (
    build_auxiliary_fpc_circuit,
    generate_auxiliary_candidates,
)
from cvar_objective import cvar_cut_from_counts
from maxcut_classical import cut_value


N, T, ALPHA = 2, 4.0, 0.95
SHOTS_TRAIN = 1024
SHOTS_VALIDATE = 4096
VALIDATE_REPEATS = 5
PREVIEW_PER_START = 13

STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
    np.array([0.62, 0.28, 0.82]),
]

INPUT = Path(
    "results/fpc_selection_vs_baseline_dev.csv"
)
OUTPUT = Path(
    "results/fpc_matched_training_budget_dev.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing result: {OUTPUT}"
    )

with INPUT.open(
    newline="", encoding="utf-8"
) as handle:
    previous = list(csv.DictReader(handle))

by_label = {
    row["label"]: row
    for row in previous
}

assert set(by_label) == {
    "original_screen",
    "original_full_budget",
    "selected_screen",
    "selected_trained",
}

selected_row = by_label["selected_trained"]
selected_name = selected_row["candidate"]

assert selected_name in (
    "original_uniform_z",
    "centered_triangle_z",
    "no_auxiliary",
)

noisy_eval_target = (
    int(selected_row["selector_noisy_training_shots"])
    // SHOTS_TRAIN
)

assert (
    noisy_eval_target * SHOTS_TRAIN
    == int(selected_row["selector_noisy_training_shots"])
)

original_evals_previous = int(
    selected_row["original_only_calls"]
)


# Graph and simulators
graph = generate_unique_graphs(
    8, target_count=1
)[0]

assert graph["seed"] == 0
assert graph["n"] == 8

n = graph["n"]
edges = graph["edges"]
optimum = graph["optimum"]

candidates = {
    item["name"]: item
    for item in generate_auxiliary_candidates(graph)
}

backend = FakeGuadalupeV2()

noisy = AerSimulator.from_backend(
    backend,
    method="matrix_product_state",
)

ideal = AerSimulator(
    method="matrix_product_state"
)

train_rng = np.random.default_rng(68920261103)
validation_rng = np.random.default_rng(68920261104)


def next_seed(rng):
    return int(
        rng.integers(100003, 2**31 - 1)
    )


def numeric(name, params):
    return build_auxiliary_fpc_circuit(
        edges, n, params, N,
        candidates[name], T=T
    )


def exact(name, params):
    state = Statevector.from_instruction(
        numeric(name, params)
    )

    probabilities = state.probabilities_dict()

    mean_cut = sum(
        float(probability) * cut_value(
            edges, bits[::-1]
        )
        for bits, probability in probabilities.items()
    )

    cvar = cvar_cut_from_counts(
        probabilities,
        edges,
        alpha=ALPHA,
    )

    return mean_cut / optimum, float(cvar)


def compile_model(name):
    phi = ParameterVector(
        "phi_" + name, 3 * N
    )

    circuit = QuantumCircuit(n)
    circuit.h(range(n))

    for layer in range(N):
        a, b, c = phi[
            3 * layer:3 * layer + 3
        ]

        for u, v in edges:
            circuit.rzz(a, u, v)

        for q, weight in enumerate(
            candidates[name]["local_z"]
        ):
            if abs(weight) > 1e-12:
                circuit.rz(
                    float(weight) * b, q
                )

        for u, v, weight in candidates[name]["pair_zz"]:
            if abs(weight) > 1e-12:
                circuit.rzz(
                    float(weight) * b, u, v
                )

        for q in range(n):
            circuit.rx(c, q)

    return circuit, phi


def bindings(params, phi, circuit):
    f1, f2, f3 = build_fpc_schedules(params)

    values = {}

    for layer in range(N):
        s = (layer + 0.5) / N

        values[phi[3 * layer]] = (
            T / N * float(f2(s))
        )

        values[phi[3 * layer + 1]] = (
            2 * T / N * float(f3(s))
        )

        values[phi[3 * layer + 2]] = (
            -2 * T / N * float(f1(s))
        )

    return {
        key: value
        for key, value in values.items()
        if key in circuit.parameters
    }


# Compile and validate reusable circuits
models = {}

for name in (
    "original_uniform_z",
    selected_name,
):
    if name in models:
        continue

    template, phi = compile_model(name)

    test = STARTS[0]

    symbolic = Statevector.from_instruction(
        template.assign_parameters(
            bindings(test, phi, template)
        )
    ).probabilities()

    reference = Statevector.from_instruction(
        numeric(name, test)
    ).probabilities()

    assert np.allclose(
        symbolic, reference, atol=1e-10
    )

    template.measure_all()

    compiled = transpile(
        template,
        backend=backend,
        optimization_level=2,
        seed_transpiler=2027,
    )

    models[name] = (
        compiled, phi
    )


def sampled_counts(
    name, params, shots, rng, simulator=noisy
):
    compiled, phi = models[name]

    bound = compiled.assign_parameters(
        bindings(params, phi, compiled)
    )

    counts = simulator.run(
        bound,
        shots=shots,
        seed_simulator=next_seed(rng),
    ).result().get_counts()

    assert sum(counts.values()) == shots

    return counts


def metrics(counts):
    shots = sum(counts.values())

    mean = 0.0
    second = 0.0

    for bits, count in counts.items():
        cut = cut_value(
            edges,
            bits.replace(" ", "")[::-1]
        ) / optimum

        mean += cut * count / shots
        second += cut * cut * count / shots

    sem = np.sqrt(
        max(0.0, second - mean * mean) / shots
    )

    cvar = cvar_cut_from_counts(
        counts,
        edges,
        alpha=ALPHA,
    )

    return float(mean), float(sem), float(cvar)


def train_noisy(initial, target_calls):
    """Spend the full specified noisy-evaluation budget."""

    counter = 0

    best = {
        "cvar": -np.inf,
        "params": initial.copy(),
    }

    starts = [initial] + STARTS[1:] + STARTS
    attempt = 0

    def objective(params):
        nonlocal counter

        clipped = np.clip(
            np.asarray(params, dtype=float),
            0, 1
        )

        counts = sampled_counts(
            "original_uniform_z",
            clipped,
            SHOTS_TRAIN,
            train_rng,
        )

        _, _, cvar = metrics(counts)
        counter += 1

        if cvar > best["cvar"] + 1e-12:
            best["cvar"] = cvar
            best["params"] = clipped.copy()

        return -cvar

    while counter < target_calls:
        remaining = target_calls - counter

        start = starts[attempt % len(starts)]

        if attempt > 0 and attempt % 2 == 0:
            start = best["params"].copy()

        # COBYLA requires at least n_parameters + 2
        # evaluations. Use any smaller remaining budget
        # for direct noisy reevaluations of the incumbent.
        if remaining < len(start) + 2:
            for _ in range(remaining):
                objective(best["params"].copy())
            break
        
        before = counter

        result = minimize(
            objective,
            start.copy(),
            method="COBYLA",
            bounds=[(0.0, 1.0)] * 3,
            options={
                "maxiter": remaining,
                "rhobeg": 0.2,
                "tol": 1e-5,
            },
        )

        assert result.nfev == counter - before
        assert counter <= target_calls

        if counter == before:
            raise RuntimeError(
                "COBYLA consumed no evaluations"
            )

        attempt += 1

    return best["params"], counter, attempt


def train_ideal_preview():
    """Give original FPC the same ideal-preview allowance."""

    total = 0

    best = {
        "cvar": -np.inf,
        "params": STARTS[0].copy(),
    }

    for start in STARTS:
        calls = 0

        def objective(params):
            nonlocal calls
            calls += 1

            clipped = np.clip(
                np.asarray(params, dtype=float),
                0, 1
            )

            _, cvar = exact(
                "original_uniform_z",
                clipped
            )

            if cvar > best["cvar"] + 1e-12:
                best["cvar"] = cvar
                best["params"] = clipped.copy()

            return -cvar

        result = minimize(
            objective,
            start.copy(),
            method="COBYLA",
            bounds=[(0.0, 1.0)] * 3,
            options={
                "maxiter": PREVIEW_PER_START,
                "rhobeg": 0.2,
                "tol": 1e-5,
            },
        )

        assert result.nfev == calls
        assert calls <= PREVIEW_PER_START

        total += calls

    return best["params"], total


print(
    "=== MATCHED TRAINING-COST DEVELOPMENT CONTROL ===",
    flush=True,
)

print(
    f"Graph=n8_seed0; backend={backend.name}; "
    f"N={N}, alpha={ALPHA}"
)

print(
    f"Previous selected auxiliary: {selected_name}"
)

print(
    f"Selector noisy calls={noisy_eval_target}; "
    f"previous original noisy calls={original_evals_previous}"
)

print(
    "Fresh controls receive matched noisy-call budgets.",
    flush=True,
)


# Compiled consistency checks
for name in models:
    counts = sampled_counts(
        name,
        STARTS[0],
        4096,
        validation_rng,
        simulator=ideal,
    )

    observed, _, _ = metrics(counts)
    expected, _ = exact(name, STARTS[0])

    assert abs(observed - expected) < 0.04

    print(
        f"Compiled ideal consistency: {name}: PASSED",
        flush=True,
    )


# Control A: matched noisy-shot budget
no_preview_params, no_preview_calls, no_preview_restarts = (
    train_noisy(
        STARTS[0],
        noisy_eval_target,
    )
)

print(
    f"No-preview control: {no_preview_calls} "
    f"noisy calls; {no_preview_restarts} COBYLA attempts",
    flush=True,
)


# Control B: matched ideal previews and noisy shots
preview_params, preview_calls = (
    train_ideal_preview()
)

hybrid_params, hybrid_calls, hybrid_restarts = (
    train_noisy(
        preview_params,
        noisy_eval_target,
    )
)

print(
    f"Hybrid control: {preview_calls} ideal and "
    f"{hybrid_calls} noisy calls; "
    f"{hybrid_restarts} COBYLA attempts",
    flush=True,
)


# Fresh independent validation of all configurations
configs = [
    (
        "selected_previous",
        selected_name,
        np.array(
            ast.literal_eval(
                selected_row["parameters"]
            )
        ),
        39,
        noisy_eval_target,
    ),
    (
        "original_previous",
        "original_uniform_z",
        np.array(
            ast.literal_eval(
                by_label["original_full_budget"]["parameters"]
            )
        ),
        0,
        original_evals_previous,
    ),
    (
        "original_matched_noisy",
        "original_uniform_z",
        no_preview_params,
        0,
        no_preview_calls,
    ),
    (
        "original_matched_hybrid",
        "original_uniform_z",
        hybrid_params,
        preview_calls,
        hybrid_calls,
    ),
]


rows = []

for label, name, params, ideal_calls, noisy_calls in configs:
    combined = Counter()
    repeats = []

    for _ in range(VALIDATE_REPEATS):
        counts = sampled_counts(
            name,
            params,
            SHOTS_VALIDATE,
            validation_rng,
        )

        repeats.append(
            metrics(counts)[0]
        )

        combined.update(counts)

    ratio, sem, cvar = metrics(combined)
    exact_ratio, _ = exact(name, params)

    compiled, _ = models[name]

    row = {
        "configuration": label,
        "candidate": name,
        "noisy_ratio": ratio,
        "shot_sem": sem,
        "exact_ideal_ratio": exact_ratio,
        "noisy_cvar": cvar,
        "repetition_sd": float(
            np.std(repeats, ddof=1)
        ),
        "ideal_preview_calls": ideal_calls,
        "noisy_training_calls": noisy_calls,
        "training_shots": noisy_calls * SHOTS_TRAIN,
        "validation_shots": (
            VALIDATE_REPEATS * SHOTS_VALIDATE
        ),
        "native_2q_template": sum(
            len(op.qubits) == 2
            for op in compiled.data
        ),
        "compiled_depth": int(compiled.depth()),
        "parameters": repr(params.tolist()),
    }

    rows.append(row)

    print(
        f"{label}: "
        f"noisy_ratio={ratio:.6f} "
        f"(shot_SE={sem:.6f}), "
        f"ideal_ratio={exact_ratio:.6f}; "
        f"ideal_calls={ideal_calls}, "
        f"noisy_calls={noisy_calls}",
        flush=True,
    )


reference = rows[0]

for control in rows[2:]:
    delta = (
        reference["noisy_ratio"]
        - control["noisy_ratio"]
    )

    delta_sem = float(
        np.hypot(
            reference["shot_sem"],
            control["shot_sem"]
        )
    )

    print(
        f"Selected minus {control['configuration']}: "
        f"{delta:+.6f} "
        f"(approx. shot-only 95% interval "
        f"[{delta - 1.96 * delta_sem:+.6f}, "
        f"{delta + 1.96 * delta_sem:+.6f}])",
        flush=True,
    )


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with OUTPUT.open(
    "x",
    newline="",
    encoding="utf-8",
) as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()
    writer.writerows(rows)


print(f"\nSaved: {OUTPUT}")
print(
    "Matched-cost development control completed!",
    flush=True,
)
