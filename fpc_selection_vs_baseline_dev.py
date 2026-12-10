
"""CSC689: Original FPC vs auxiliary-selection development pilot.

Both methods have a maximum of 120 optimization calls.
The selector mixes ideal and noisy evaluations, whereas
the original baseline uses noisy evaluations only.

Records both shot costs separately. Not a held-out test.
"""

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
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from fpc_auxiliary_selection_policy import (
    CandidateEvidence,
    select_auxiliary,
)
from cvar_objective import cvar_cut_from_counts
from maxcut_classical import cut_value


N, T, ALPHA = 2, 4.0, 0.95
BUDGET = 120
PREVIEW = 12
TRAINING_SHOTS = 1024
SCREEN_REPEATS = 3
VALIDATION_SHOTS = 4096
VALIDATION_REPEATS = 3
INITIAL = np.array([0.7, 0.4, 0.5])

NAMES = (
    "original_uniform_z",
    "no_auxiliary",
    "centered_triangle_z",
)

OUTPUT = Path(
    "results/fpc_selection_vs_baseline_dev.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Existing result protected: {OUTPUT}"
    )


graph = generate_unique_graphs(8, target_count=1)[0]
assert graph["n"] == 8 and graph["seed"] == 0

edges = graph["edges"]
n = graph["n"]
optimum = graph["optimum"]

candidates = {
    c["name"]: c
    for c in generate_auxiliary_candidates(graph)
}

assert all(name in candidates for name in NAMES)

scores = np.array([
    cut_value(
        edges,
        format(i, f"0{n}b")[::-1]
    )
    for i in range(2**n)
], dtype=float)

assert scores.max() == optimum


backend = FakeGuadalupeV2()

noisy = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)

ideal = AerSimulator(
    method="matrix_product_state"
)

training_rng = np.random.default_rng(68920261101)
validation_rng = np.random.default_rng(68920261102)


def numeric(name, params):
    return build_auxiliary_fpc_circuit(
        edges, n, params, N,
        candidates[name], T=T
    )


def ideal_metrics(name, params):
    state = Statevector.from_instruction(
        numeric(name, params)
    )

    probabilities = state.probabilities()

    ratio = float(
        np.dot(probabilities, scores) / optimum
    )

    cvar = float(
        cvar_cut_from_counts(
            state.probabilities_dict(),
            edges,
            alpha=ALPHA
        )
    )

    return ratio, cvar


def template_for(name):
    candidate = candidates[name]

    phi = ParameterVector(
        f"phi_{name}",
        length=3 * N
    )

    circuit = QuantumCircuit(n)
    circuit.h(range(n))

    for layer in range(N):
        cost, auxiliary, mixer = phi[
            3 * layer:3 * layer + 3
        ]

        for u, v in edges:
            circuit.rzz(cost, u, v)

        for q, weight in enumerate(
            candidate["local_z"]
        ):
            if abs(weight) > 1e-12:
                circuit.rz(
                    float(weight) * auxiliary, q
                )

        for u, v, weight in candidate["pair_zz"]:
            if abs(weight) > 1e-12:
                circuit.rzz(
                    float(weight) * auxiliary, u, v
                )

        for q in range(n):
            circuit.rx(mixer, q)

    return circuit, phi


def bindings(params, phi, circuit):
    F1, F2, F3 = build_fpc_schedules(params)
    dt = T / N
    values = {}

    for layer in range(N):
        s = (layer + 0.5) / N

        values[phi[3 * layer]] = (
            dt * float(F2(s))
        )

        values[phi[3 * layer + 1]] = (
            2 * dt * float(F3(s))
        )

        values[phi[3 * layer + 2]] = (
            -2 * dt * float(F1(s))
        )

    return {
        key: val
        for key, val in values.items()
        if key in circuit.parameters
    }


# Build and check each symbolic template.
models = {}

for name in NAMES:
    template, phi = template_for(name)

    reference = Statevector.from_instruction(
        numeric(name, INITIAL)
    ).probabilities()

    symbolic = Statevector.from_instruction(
        template.assign_parameters(
            bindings(INITIAL, phi, template)
        )
    ).probabilities()

    assert np.allclose(
        reference, symbolic, atol=1e-10
    ), name

    template.measure_all()

    compiled = transpile(
        template,
        backend=backend,
        optimization_level=2,
        seed_transpiler=2027
    )

    models[name] = {
        "phi": phi,
        "compiled": compiled,
        "two_q": sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        ),
        "depth": int(compiled.depth())
    }


def sampled(name, params, shots, simulator, rng):
    model = models[name]

    bound = model["compiled"].assign_parameters(
        bindings(
            params,
            model["phi"],
            model["compiled"]
        )
    )

    seed = int(
        rng.integers(100003, 2**31 - 1)
    )

    counts = simulator.run(
        bound,
        shots=shots,
        seed_simulator=seed
    ).result().get_counts()

    assert sum(counts.values()) == shots
    return counts


def stats(counts):
    shots = sum(counts.values())

    mean = 0.0
    second = 0.0

    for label, number in counts.items():
        ratio = cut_value(
            edges,
            label.replace(" ", "")[::-1]
        ) / optimum

        mean += ratio * number / shots
        second += ratio**2 * number / shots

    sem = float(
        np.sqrt(
            max(0.0, second - mean**2) / shots
        )
    )

    cvar = float(
        cvar_cut_from_counts(
            counts, edges, alpha=ALPHA
        )
    )

    return float(mean), sem, cvar


print(
    "=== FPC SELECTION VS ORIGINAL: DEVELOPMENT CONTROL ===",
    flush=True
)

print(
    f"Graph=n8_seed0, optimum={optimum}; "
    f"backend={backend.name}"
)

print(
    f"N={N}, T={T}, alpha={ALPHA}, "
    f"max calls={BUDGET}"
)

print(
    "Both methods use 1024 shots per noisy training call."
)

print(
    "The selector also uses ideal-preview calls; "
    "total shot costs may differ.",
    flush=True
)


# Independent compiled-ideal checks.
for name in NAMES:
    counts = sampled(
        name, INITIAL, 4096,
        ideal, validation_rng
    )

    reference_ratio, _ = ideal_metrics(
        name, INITIAL
    )

    sampled_ratio, _, _ = stats(counts)

    assert abs(
        reference_ratio - sampled_ratio
    ) < 0.04, name

    print(
        f"Template and compiled ideal: {name}: PASSED",
        flush=True
    )


# Candidate screening
preview = {}
evidence = []

for name in NAMES:
    tracker = {
        "calls": 0,
        "best": -np.inf,
        "params": INITIAL.copy()
    }

    def loss(params):
        params = np.clip(
            np.asarray(params, dtype=float),
            0, 1
        )

        tracker["calls"] += 1

        _, cvar = ideal_metrics(name, params)

        if cvar > tracker["best"] + 1e-12:
            tracker["best"] = cvar
            tracker["params"] = params.copy()

        return -cvar

    result = minimize(
        loss,
        INITIAL.copy(),
        method="COBYLA",
        bounds=[(0, 1)] * 3,
        options={
            "maxiter": PREVIEW,
            "rhobeg": 0.2,
            "tol": 1e-5
        }
    )

    assert result.nfev == tracker["calls"] <= PREVIEW

    params = tracker["params"]

    # Charge this extra ideal evaluation.
    ideal_ratio, _ = ideal_metrics(
        name, params
    )

    aggregate = Counter()

    for _ in range(SCREEN_REPEATS):
        aggregate.update(
            sampled(
                name,
                params,
                TRAINING_SHOTS,
                noisy,
                training_rng
            )
        )

    noisy_ratio, sem, _ = stats(aggregate)

    calls = (
        tracker["calls"] + 1 + SCREEN_REPEATS
    )

    evidence.append(
        CandidateEvidence(
            name=name,
            ideal_ratio=ideal_ratio,
            noisy_ratio=noisy_ratio,
            noisy_sem=sem,
            two_qubit_gates=models[name]["two_q"],
            compiled_depth=models[name]["depth"],
            trainable_parameters=(
                2 if name == "no_auxiliary" else 3
            ),
            screen_evaluations=calls,
            screen_shots=(
                SCREEN_REPEATS * TRAINING_SHOTS
            )
        )
    )

    preview[name] = params.copy()

    print(
        f"Screen {name}: "
        f"ideal={ideal_ratio:.6f}, "
        f"noisy={noisy_ratio:.6f}, "
        f"SE={sem:.6f}, calls={calls}",
        flush=True
    )


# Select the auxiliary using Policy V1.
selection = select_auxiliary(
    evidence,
    objective_budget=BUDGET
)

chosen = selection["selected"]
remaining = selection["remaining_evaluations"]

print(
    f"Selected={chosen}; "
    f"screen calls={selection['screen_evaluations']}; "
    f"continuation cap={remaining}",
    flush=True
)


# Both the original and selected algorithm use
# the same noisy objective during optimization.
def noisy_optimize(name, start, cap):
    tracker = {
        "calls": 0,
        "best": -np.inf,
        "params": start.copy()
    }

    def loss(params):
        params = np.clip(
            np.asarray(params, dtype=float),
            0, 1
        )

        tracker["calls"] += 1

        _, _, cvar = stats(
            sampled(
                name,
                params,
                TRAINING_SHOTS,
                noisy,
                training_rng
            )
        )

        if cvar > tracker["best"] + 1e-12:
            tracker["best"] = cvar
            tracker["params"] = params.copy()

        return -cvar

    if cap > 0:
        result = minimize(
            loss,
            start.copy(),
            method="COBYLA",
            bounds=[(0, 1)] * 3,
            options={
                "maxiter": cap,
                "rhobeg": 0.2,
                "tol": 1e-5
            }
        )

        assert result.nfev == tracker["calls"] <= cap

    return tracker


# Proposed algorithm: continue after selection.
selected_train = noisy_optimize(
    chosen,
    preview[chosen],
    remaining
)

# Control algorithm: original FPC from the same initial state.
baseline_train = noisy_optimize(
    "original_uniform_z",
    INITIAL,
    BUDGET
)

selection_total_calls = (
    selection["screen_evaluations"]
    + selected_train["calls"]
)

assert selection_total_calls <= BUDGET

selector_shots = (
    selection["screen_shots"]
    + selected_train["calls"] * TRAINING_SHOTS
)

baseline_shots = (
    baseline_train["calls"] * TRAINING_SHOTS
)

print(
    f"Selected continuation calls="
    f"{selected_train['calls']} "
    f"(total={selection_total_calls}/{BUDGET}, "
    f"noisy training shots={selector_shots})",
    flush=True
)

print(
    f"Original-only training calls="
    f"{baseline_train['calls']}/{BUDGET} "
    f"(noisy training shots={baseline_shots})",
    flush=True
)


# Independent validation: NOT used for selection.
validation = {}
rows = []

configurations = (
    (
        "original_screen",
        "original_uniform_z",
        preview["original_uniform_z"]
    ),
    (
        "original_full_budget",
        "original_uniform_z",
        baseline_train["params"]
    ),
    (
        "selected_screen",
        chosen,
        preview[chosen]
    ),
    (
        "selected_trained",
        chosen,
        selected_train["params"]
    )
)

for label, name, params in configurations:
    combined = Counter()

    for _ in range(VALIDATION_REPEATS):
        combined.update(
            sampled(
                name,
                params,
                VALIDATION_SHOTS,
                noisy,
                validation_rng
            )
        )

    ratio, shot_sem, cvar = stats(combined)

    validation[label] = {
        "ratio": ratio,
        "sem": shot_sem
    }

    ideal_ratio, _ = ideal_metrics(
        name, params
    )

    rows.append({
        "label": label,
        "candidate": name,
        "parameters": repr(params.tolist()),
        "noisy_ratio": ratio,
        "shot_sem": shot_sem,
        "noisy_cvar": cvar,
        "ideal_ratio": ideal_ratio,
        "selected_auxiliary": chosen,
        "selector_total_calls": selection_total_calls,
        "selector_noisy_training_shots": selector_shots,
        "original_only_calls": baseline_train["calls"],
        "original_only_noisy_training_shots": baseline_shots,
        "validation_shots": (
            VALIDATION_REPEATS * VALIDATION_SHOTS
        ),
        "native_2q_template": models[name]["two_q"],
        "compiled_template_depth": models[name]["depth"]
    })

    print(
        f"Independent {label}: "
        f"noisy ratio={ratio:.6f}, "
        f"shot_SE={shot_sem:.6f}",
        flush=True
    )


delta = (
    validation["selected_trained"]["ratio"]
    - validation["original_full_budget"]["ratio"]
)

delta_sem = float(
    np.hypot(
        validation["selected_trained"]["sem"],
        validation["original_full_budget"]["sem"]
    )
)

print(
    f"\nSelected minus fully trained original: "
    f"{delta:+.6f}"
)

print(
    f"Approx. shot-only 95% interval: "
    f"[{delta - 1.96 * delta_sem:+.6f}, "
    f"{delta + 1.96 * delta_sem:+.6f}]"
)

print(
    "Not a matched shot-budget or "
    "held-out generalization test."
)


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

with OUTPUT.open(
    "x", newline="",
    encoding="utf-8"
) as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)


print(f"Saved: {OUTPUT}")
print(
    "Development comparison completed!",
    flush=True
)
