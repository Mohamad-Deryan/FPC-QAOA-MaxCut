
"""CSC689 — End-to-end noise-aware FPC auxiliary selection.

Single DEVELOPMENT graph; not a held-out benchmark.
Fresh candidate screening, policy V1, noisy continuation.
No existing files or results overwritten.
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
from maxcut_classical import cut_value
from cvar_objective import cvar_cut_from_counts


N = 2
T = 4.0
ALPHA = 0.95

TOTAL_BUDGET = 120
PREVIEW_BUDGET = 12

SCREEN_NOISY_REPEATS = 3
SCREEN_SHOTS = 1024

VALIDATION_REPEATS = 3
VALIDATION_SHOTS = 4096

INITIAL = np.array([0.7, 0.4, 0.5])

NAMES = (
    "original_uniform_z",
    "no_auxiliary",
    "centered_triangle_z",
)

OUTPUT = Path(
    "results/fpc_selection_end_to_end_smoke.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing output: {OUTPUT}"
    )


# Development graph
graph = generate_unique_graphs(
    8, target_count=1
)[0]

assert graph["seed"] == 0

n = graph["n"]
edges = graph["edges"]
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
    for i in range(2 ** n)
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

seed_rng = np.random.default_rng(6891030)


def new_seed():
    return int(
        seed_rng.integers(100_000, 2**31 - 1)
    )


def make_numeric(name, params):
    return build_auxiliary_fpc_circuit(
        edges,
        n,
        params,
        N,
        candidates[name],
        T=T,
    )


def ideal_metrics(name, params):
    state = Statevector.from_instruction(
        make_numeric(name, params)
    )

    probabilities = state.probabilities()

    mean = float(
        np.dot(probabilities, scores)
    )

    cvar = float(
        cvar_cut_from_counts(
            state.probabilities_dict(),
            edges,
            alpha=ALPHA,
        )
    )

    return mean / optimum, cvar


def make_template(name):
    candidate = candidates[name]

    phi = ParameterVector(
        f"phi_{name}",
        length=3 * N,
    )

    circuit = QuantumCircuit(n)
    circuit.h(range(n))

    for j in range(N):
        cost, aux, mixer = phi[
            3*j:3*j+3
        ]

        for u, v in edges:
            circuit.rzz(cost, u, v)

        for q, weight in enumerate(
            candidate["local_z"]
        ):
            if abs(weight) > 1e-12:
                circuit.rz(
                    float(weight) * aux,
                    q,
                )

        for u, v, weight in candidate["pair_zz"]:
            if abs(weight) > 1e-12:
                circuit.rzz(
                    float(weight) * aux,
                    u,
                    v,
                )

        for q in range(n):
            circuit.rx(mixer, q)

    return circuit, phi


def bind_params(params, phi, circuit):
    F1, F2, F3 = build_fpc_schedules(params)

    dt = T / N
    values = {}

    for j in range(N):
        s = (j + 0.5) / N

        values[phi[3*j]] = (
            dt * float(F2(s))
        )

        values[phi[3*j + 1]] = (
            2 * dt * float(F3(s))
        )

        values[phi[3*j + 2]] = (
            -2 * dt * float(F1(s))
        )

    return {
        p: value
        for p, value in values.items()
        if p in circuit.parameters
    }


def sample_counts(name, params, shots, simulator):
    model = models[name]
    compiled = model["compiled"]

    bound = compiled.assign_parameters(
        bind_params(
            params,
            model["phi"],
            compiled,
        )
    )

    counts = simulator.run(
        bound,
        shots=shots,
        seed_simulator=new_seed(),
    ).result().get_counts()

    assert sum(counts.values()) == shots

    return counts


def sampled_stats(counts):
    shots = sum(counts.values())

    mean = 0.0
    second = 0.0

    for bits, count in counts.items():
        score = cut_value(
            edges,
            bits.replace(" ", "")[::-1],
        ) / optimum

        mean += score * count / shots
        second += score**2 * count / shots

    variance = max(
        0.0,
        second - mean**2,
    )

    cvar = float(
        cvar_cut_from_counts(
            counts,
            edges,
            alpha=ALPHA,
        )
    )

    sem = float(
        np.sqrt(variance / shots)
    )

    return mean, sem, cvar


print(
    "=== END-TO-END FPC AUXILIARY SELECTION ===",
    flush=True,
)

print(
    f"Graph: n={n}, seed={graph['seed']}, "
    f"optimum={optimum}"
)

print(
    f"Backend: {backend.name}"
)

print(
    f"FPC N={N}, T={T}, alpha={ALPHA}"
)

print(
    f"Total training budget: {TOTAL_BUDGET}"
)

print(
    f"Preview: {PREVIEW_BUDGET} "
    "ideal evaluations per candidate"
)

print(
    f"Noisy screen: {SCREEN_NOISY_REPEATS} "
    f"x {SCREEN_SHOTS} shots per candidate"
)

print(
    "Development test only; fresh screening.\n",
    flush=True,
)


# Build and validate symbolic templates
models = {}

for name in NAMES:
    template, phi = make_template(name)

    symbolic = template.assign_parameters(
        bind_params(INITIAL, phi, template)
    )

    reference = make_numeric(
        name, INITIAL
    )

    assert np.allclose(
        Statevector.from_instruction(
            symbolic
        ).probabilities(),
        Statevector.from_instruction(
            reference
        ).probabilities(),
        atol=1e-10,
    )

    template.measure_all()

    compiled = transpile(
        template,
        backend=backend,
        optimization_level=2,
        seed_transpiler=2027,
    )

    models[name] = {
        "compiled": compiled,
        "phi": phi,
        "two_q": sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        ),
        "depth": int(compiled.depth()),
    }

    # Diagnostic check, separate from training budget
    check_counts = sample_counts(
        name,
        INITIAL,
        4096,
        ideal,
    )

    check_ratio, _, _ = sampled_stats(
        check_counts
    )

    exact_ratio, _ = ideal_metrics(
        name, INITIAL
    )

    assert abs(
        check_ratio - exact_ratio
    ) < 0.04

    print(
        f"Template validation: {name}: PASSED",
        flush=True,
    )


# Candidate preview and noisy screening
rows = []
evidence = []
preview = {}

for name in NAMES:
    tracker = {
        "calls": 0,
        "best": -np.inf,
        "params": INITIAL.copy(),
    }

    def preview_objective(params):
        params = np.clip(
            np.asarray(params, dtype=float),
            0,
            1,
        )

        tracker["calls"] += 1

        _, cvar = ideal_metrics(
            name, params
        )

        if cvar > tracker["best"] + 1e-12:
            tracker["best"] = cvar
            tracker["params"] = params.copy()

        return -cvar

    result = minimize(
        preview_objective,
        INITIAL.copy(),
        method="COBYLA",
        bounds=[(0.0, 1.0)] * 3,
        options={
            "maxiter": PREVIEW_BUDGET,
            "rhobeg": 0.2,
            "tol": 1e-5,
        },
    )

    assert (
        result.nfev
        == tracker["calls"]
        <= PREVIEW_BUDGET
    )

    params = tracker["params"]

    # Charge this extra exact evaluation too
    ideal_ratio, _ = ideal_metrics(
        name, params
    )

    total_counts = Counter()

    for _ in range(SCREEN_NOISY_REPEATS):
        total_counts.update(
            sample_counts(
                name,
                params,
                SCREEN_SHOTS,
                noisy,
            )
        )

    noisy_ratio, sem, _ = sampled_stats(
        total_counts
    )

    calls = (
        tracker["calls"]
        + 1
        + SCREEN_NOISY_REPEATS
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
                SCREEN_SHOTS * SCREEN_NOISY_REPEATS
            ),
        )
    )

    preview[name] = params.copy()

    rows.append({
        "phase": "screen",
        "candidate": name,
        "selected": "",
        "ideal_ratio": ideal_ratio,
        "noisy_ratio": noisy_ratio,
        "noisy_sem": sem,
        "objective_calls": calls,
        "native_2q": models[name]["two_q"],
        "depth": models[name]["depth"],
        "parameters": repr(params.tolist()),
    })

    print(
        f"Screen {name}: "
        f"ideal={ideal_ratio:.6f}, "
        f"noisy={noisy_ratio:.6f}, "
        f"sem={sem:.6f}, "
        f"calls={calls}, "
        f"2Q={models[name]['two_q']}",
        flush=True,
    )


# Actual Policy V1 decision
selection = select_auxiliary(
    evidence,
    objective_budget=TOTAL_BUDGET,
)

chosen = selection["selected"]
remaining = selection["remaining_evaluations"]

print(f"\nSelected: {chosen}")

print(
    f"Screen calls: "
    f"{selection['screen_evaluations']} | "
    f"Remaining: {remaining}",
    flush=True,
)

for decision in selection["decisions"]:
    print(
        f"  {decision['candidate']}: "
        f"score={decision['score']:+.6f}, "
        f"eligible={decision['eligible']}",
        flush=True,
    )

assert remaining >= 0


# Noisy optimization continuation
tracking = {
    "calls": 0,
    "best": -np.inf,
    "params": preview[chosen].copy(),
}


def noisy_objective(params):
    params = np.clip(
        np.asarray(params, dtype=float),
        0,
        1,
    )

    tracking["calls"] += 1

    counts = sample_counts(
        chosen,
        params,
        SCREEN_SHOTS,
        noisy,
    )

    _, _, cvar = sampled_stats(counts)

    if cvar > tracking["best"] + 1e-12:
        tracking["best"] = cvar
        tracking["params"] = params.copy()

    return -cvar


if remaining > 0:
    result = minimize(
        noisy_objective,
        preview[chosen].copy(),
        method="COBYLA",
        bounds=[(0.0, 1.0)] * 3,
        options={
            "maxiter": remaining,
            "rhobeg": 0.2,
            "tol": 1e-5,
        },
    )

    assert (
        result.nfev
        == tracking["calls"]
        <= remaining
    )

    chosen_params = tracking["params"]

else:
    chosen_params = preview[chosen]


total_training_calls = (
    selection["screen_evaluations"]
    + tracking["calls"]
)

assert total_training_calls <= TOTAL_BUDGET

print(
    f"Noisy continuation calls: "
    f"{tracking['calls']} | "
    f"Total charged: {total_training_calls}",
    flush=True,
)


# Independent validation
# Validation results are not used for selection
for label, name, params in (
    (
        "original_screen",
        "original_uniform_z",
        preview["original_uniform_z"],
    ),
    (
        "selected_screen",
        chosen,
        preview[chosen],
    ),
    (
        "selected_trained",
        chosen,
        chosen_params,
    ),
):
    values = []

    for _ in range(VALIDATION_REPEATS):
        counts = sample_counts(
            name,
            params,
            VALIDATION_SHOTS,
            noisy,
        )

        ratio, _, _ = sampled_stats(counts)
        values.append(ratio)

    ideal_ratio, _ = ideal_metrics(
        name, params
    )

    rows.append({
        "phase": label,
        "candidate": name,
        "selected": chosen,
        "ideal_ratio": ideal_ratio,
        "noisy_ratio": float(np.mean(values)),
        "noisy_sem": float(
            np.std(values, ddof=1)
            / np.sqrt(len(values))
        ),
        "objective_calls": 0,
        "native_2q": models[name]["two_q"],
        "depth": models[name]["depth"],
        "parameters": repr(params.tolist()),
    })

    print(
        f"Independent {label}: "
        f"ratio={np.mean(values):.6f}",
        flush=True,
    )


# Save complete budget metadata
for record in rows:
    record["policy_selected"] = chosen
    record["total_screen_calls"] = (
        selection["screen_evaluations"]
    )
    record["continuation_calls"] = tracking["calls"]
    record["total_training_calls"] = total_training_calls
    record["screen_shots_all"] = selection["screen_shots"]
    record["post_selection_validation_shots"] = (
        3 * VALIDATION_REPEATS * VALIDATION_SHOTS
    )


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True,
)

with OUTPUT.open(
    "x",
    newline="",
    encoding="utf-8",
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()
    writer.writerows(rows)


print(f"\nSaved: {OUTPUT}")
print(
    "Integrated selection smoke test completed!",
    flush=True,
)
