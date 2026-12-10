
"""CSC689: four-arm benchmark-runner smoke test.

DEVELOPMENT ONLY — no held-out graph is evaluated.
Uses reduced budgets to test the complete comparison workflow.
Preserves all previous results.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from qaoa_core import build_qaoa_circuit
from fpc_schedules import build_fpc_schedules
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from fpc_auxiliary_selection_policy import (
    CandidateEvidence,
    select_auxiliary,
)
from cvar_objective import (
    cvar_cut_from_counts,
    mean_cut_from_counts,
)
from maxcut_classical import cut_value


MANIFEST = Path(
    "results/csc689_benchmark_manifest_v1.json"
)
OUTPUT = Path(
    "results/csc689_four_arm_smoke_v1.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing result: {OUTPUT}"
    )

with MANIFEST.open(encoding="utf-8") as handle:
    config = json.load(handle)

assert config["protocol_id"] == "CSC689_AUX_FPC_V1"
assert config["algorithm"]["fpc_N"] == 2
assert config["algorithm"]["cvar_alpha"] == 0.95
assert config["simulation"]["backend"] == "FakeGuadalupeV2"


# Reduced smoke-test budgets.
# These do not replace the frozen benchmark settings.
N, T, ALPHA, P = 2, 4.0, 0.95, 2

PREVIEW_EVALS = 8
SCREEN_EVALS = 2
NOISY_TOTAL = 20

SHOTS = 256
VALIDATION_SHOTS = 1024
VALIDATION_REPEATS = 2

START = np.array([0.7, 0.4, 0.5])
QAOA_START = np.array([0.2, 0.45, 0.3, 0.6])

CANDIDATES = (
    "original_uniform_z",
    "no_auxiliary",
    "centered_triangle_z",
)

seed_rng = np.random.default_rng(68920261031)


def fresh_seed():
    return int(
        seed_rng.integers(100_000, 2**31 - 1)
    )


# Use only a previously explored development graph.
graph = generate_unique_graphs(
    8, target_count=1
)[0]

assert graph["seed"] == 0

assert any(
    entry["id"] == "n8_seed0"
    for entry in config["development_graphs"]
)

assert all(
    entry["id"] != "n8_seed0"
    for entry in config["held_out_graphs"]
)

n = graph["n"]
edges = graph["edges"]
optimum = graph["optimum"]

variants = {
    x["name"]: x
    for x in generate_auxiliary_candidates(graph)
}

assert all(
    name in variants for name in CANDIDATES
)

backend = FakeGuadalupeV2()

noisy_sim = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)

ideal_sim = AerSimulator(
    method="matrix_product_state"
)

models = {}


# ---------- Parameterized FPC circuits ----------

def setup_fpc(name):
    phi = ParameterVector(
        "phi_" + name, 3 * N
    )

    template = QuantumCircuit(n)
    template.h(range(n))

    candidate = variants[name]

    for j in range(N):
        cost, aux, mixer = phi[
            3*j:3*j+3
        ]

        for u, v in edges:
            template.rzz(cost, u, v)

        for q, weight in enumerate(
            candidate["local_z"]
        ):
            if abs(weight) > 1e-12:
                template.rz(
                    float(weight) * aux, q
                )

        for u, v, weight in candidate["pair_zz"]:
            if abs(weight) > 1e-12:
                template.rzz(
                    float(weight) * aux, u, v
                )

        for q in range(n):
            template.rx(mixer, q)

    def bind(x, circuit):
        f1, f2, f3 = build_fpc_schedules(x)
        dt = T / N
        values = {}

        for j in range(N):
            s = (j + 0.5) / N

            values[phi[3*j]] = (
                dt * float(f2(s))
            )
            values[phi[3*j+1]] = (
                2 * dt * float(f3(s))
            )
            values[phi[3*j+2]] = (
                -2 * dt * float(f1(s))
            )

        return {
            key: value
            for key, value in values.items()
            if key in circuit.parameters
        }

    reference = Statevector.from_instruction(
        build_auxiliary_fpc_circuit(
            edges, n, START, N, candidate, T=T
        )
    ).probabilities()

    symbolic = Statevector.from_instruction(
        template.assign_parameters(
            bind(START, template)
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

    return {
        "compiled": compiled,
        "bind": bind,
    }


# ---------- Parameterized standard QAOA ----------

def setup_qaoa():
    theta = ParameterVector(
        "qaoa", 2 * P
    )

    template = QuantumCircuit(n)
    template.h(range(n))

    for j in range(P):
        for u, v in edges:
            template.rzz(
                -2 * np.pi * theta[j], u, v
            )

        for q in range(n):
            template.rx(
                2 * np.pi * theta[P+j], q
            )

    def bind(x, circuit):
        return {
            theta[i]: float(x[i])
            for i in range(2 * P)
            if theta[i] in circuit.parameters
        }

    angles = np.concatenate((
        2 * np.pi * QAOA_START[:P],
        np.pi * QAOA_START[P:]
    ))

    reference = Statevector.from_instruction(
        build_qaoa_circuit(
            edges, n, angles
        )
    ).probabilities()

    symbolic = Statevector.from_instruction(
        template.assign_parameters(
            bind(QAOA_START, template)
        )
    ).probabilities()

    assert np.allclose(
        reference, symbolic, atol=1e-10
    )

    template.measure_all()

    compiled = transpile(
        template,
        backend=backend,
        optimization_level=2,
        seed_transpiler=2027
    )

    return {
        "compiled": compiled,
        "bind": bind,
    }


for name in CANDIDATES:
    models[name] = setup_fpc(name)

models["QAOA_p2"] = setup_qaoa()

print(
    "All four circuit-template checks: PASSED",
    flush=True
)


# ---------- Exact and sampled evaluation ----------

def exact_metrics(name, x):
    if name == "QAOA_p2":
        angles = np.concatenate((
            2 * np.pi * x[:P],
            np.pi * x[P:]
        ))

        circuit = build_qaoa_circuit(
            edges, n, angles
        )
    else:
        circuit = build_auxiliary_fpc_circuit(
            edges, n, x, N,
            variants[name], T=T
        )

    probabilities = Statevector.from_instruction(
        circuit
    ).probabilities_dict()

    mean = sum(
        float(probability) * cut_value(
            edges, bits[::-1]
        )
        for bits, probability in probabilities.items()
    ) / optimum

    cvar = cvar_cut_from_counts(
        probabilities, edges, alpha=ALPHA
    )

    return float(mean), float(cvar)


def sampled_metrics(
    name, x, shots, simulator=None
):
    if simulator is None:
        simulator = noisy_sim

    model = models[name]

    bound = model["compiled"].assign_parameters(
        model["bind"](
            x, model["compiled"]
        )
    )

    counts = simulator.run(
        bound,
        shots=shots,
        seed_simulator=fresh_seed()
    ).result().get_counts()

    assert sum(counts.values()) == shots

    ratio = (
        mean_cut_from_counts(counts, edges)
        / optimum
    )

    cvar = cvar_cut_from_counts(
        counts, edges, alpha=ALPHA
    )

    second = sum(
        (
            cut_value(
                edges,
                bits.replace(" ", "")[::-1]
            ) / optimum
        ) ** 2 * count
        for bits, count in counts.items()
    ) / shots

    sem = np.sqrt(
        max(0.0, second - ratio**2) / shots
    )

    return float(ratio), float(cvar), float(sem)


# Check backend-compiled circuits against exact values.
for name, initial in (
    [(x, START) for x in CANDIDATES]
    + [("QAOA_p2", QAOA_START)]
):
    sampled_ratio, _, _ = sampled_metrics(
        name, initial, 2048, ideal_sim
    )

    exact_ratio, _ = exact_metrics(
        name, initial
    )

    assert abs(
        sampled_ratio - exact_ratio
    ) < 0.04, name

print(
    "Compiled ideal-sampling checks: PASSED",
    flush=True
)


# ---------- Budget-controlled optimization ----------

def optimize(name, initial, budget, noise):
    best = {
        "score": -np.inf,
        "params": initial.copy()
    }

    count = 0
    attempt = 0

    def objective(x):
        nonlocal count

        x = np.clip(
            np.asarray(x, dtype=float),
            0, 1
        )

        if noise:
            score = sampled_metrics(
                name, x, SHOTS
            )[1]
        else:
            score = exact_metrics(
                name, x
            )[1]

        count += 1

        if score > best["score"] + 1e-12:
            best["score"] = score
            best["params"] = x.copy()

        return -score

    while count < budget:
        left = budget - count

        # Avoid COBYLA's minimum evaluation requirement.
        if left < len(initial) + 2:
            for _ in range(left):
                objective(
                    best["params"].copy()
                )
            break

        if attempt == 0:
            starting = initial.copy()
        elif attempt % 2:
            starting = best["params"].copy()
        else:
            rng = np.random.default_rng(
                7000 + attempt
            )

            starting = np.clip(
                initial + 0.1 * rng.normal(
                    size=len(initial)
                ),
                0, 1
            )

        before = count

        result = minimize(
            objective,
            starting,
            method="COBYLA",
            bounds=[(0, 1)] * len(initial),
            options={
                "maxiter": left,
                "rhobeg": 0.2,
                "tol": 1e-5
            }
        )

        assert result.nfev == count - before
        assert count <= budget

        attempt += 1

    assert count == budget

    return best["params"], count


print(
    "\n=== FOUR-ARM DEVELOPMENT BENCHMARK SMOKE ===",
    flush=True
)

print(
    f"Graph=n8_seed0, optimum={optimum}, "
    f"backend={backend.name}"
)

print(
    f"CVaR alpha={ALPHA}, "
    f"shots per noisy call={SHOTS}"
)

print(
    "Reduced smoke budgets; "
    "NOT held-out performance evidence.",
    flush=True
)


# ---------- Candidate screening ----------

evidence = []
previews = []

for name in CANDIDATES:
    params, ideal_calls = optimize(
        name,
        START,
        PREVIEW_EVALS,
        noise=False
    )

    observations = [
        sampled_metrics(
            name, params, SHOTS
        )
        for _ in range(SCREEN_EVALS)
    ]

    ratios = np.array([
        observation[0]
        for observation in observations
    ])

    ideal_ratio, _ = exact_metrics(
        name, params
    )

    sem = np.sqrt(
        sum(
            observation[2] ** 2
            for observation in observations
        )
    ) / SCREEN_EVALS

    compiled = models[name]["compiled"]

    evidence.append(
        CandidateEvidence(
            name=name,
            ideal_ratio=ideal_ratio,
            noisy_ratio=float(
                ratios.mean()
            ),
            noisy_sem=float(sem),
            two_qubit_gates=sum(
                len(inst.qubits) == 2
                for inst in compiled.data
            ),
            compiled_depth=int(
                compiled.depth()
            ),
            trainable_parameters=(
                2 if name == "no_auxiliary"
                else 3
            ),
            screen_evaluations=(
                ideal_calls + 1 + SCREEN_EVALS
            ),
            screen_shots=SCREEN_EVALS * SHOTS
        )
    )

    previews.append(
        (name, params.copy())
    )

    print(
        f"Screen {name}: "
        f"noisy_ratio={ratios.mean():.6f}",
        flush=True
    )

preview_params = dict(previews)


# ---------- Apply frozen selection policy ----------

total_smoke_budget = (
    len(CANDIDATES) * (PREVIEW_EVALS + 1)
    + NOISY_TOTAL
)

policy = select_auxiliary(
    evidence,
    objective_budget=total_smoke_budget
)

chosen = policy["selected"]

remaining = policy[
    "remaining_evaluations"
]

assert remaining == (
    NOISY_TOTAL
    - len(CANDIDATES) * SCREEN_EVALS
)

print(
    f"\nSelected auxiliary: {chosen}",
    flush=True
)

selected_params, continuation_calls = optimize(
    chosen,
    preview_params[chosen],
    remaining,
    noise=True
)

assert (
    policy["screen_evaluations"]
    + continuation_calls
    == total_smoke_budget
)


# ---------- Strong hybrid FPC control ----------

print(
    "Training original FPC hybrid control...",
    flush=True
)

preview_starts = [
    START,
    np.array([0.25, 0.75, 0.3]),
    np.array([0.62, 0.28, 0.82])
]

hybrid_candidates = [
    optimize(
        "original_uniform_z",
        x,
        PREVIEW_EVALS,
        False
    )[0]
    for x in preview_starts
]

hybrid_start = max(
    hybrid_candidates,
    key=lambda x: exact_metrics(
        "original_uniform_z", x
    )[1]
)

hybrid_params, _ = optimize(
    "original_uniform_z",
    hybrid_start,
    NOISY_TOTAL,
    True
)


# ---------- Original FPC without ideal preview ----------

print(
    "Training original FPC noisy-only control...",
    flush=True
)

original_params, _ = optimize(
    "original_uniform_z",
    START,
    NOISY_TOTAL,
    True
)


# ---------- Standard QAOA ----------

print(
    "Training standard QAOA p=2...",
    flush=True
)

qaoa_params, _ = optimize(
    "QAOA_p2",
    QAOA_START,
    NOISY_TOTAL,
    True
)


# ---------- Independent validation ----------

arms = [
    (
        "standard_QAOA_p2",
        "QAOA_p2",
        qaoa_params,
        0,
        NOISY_TOTAL
    ),
    (
        "original_FPC_noisy_only",
        "original_uniform_z",
        original_params,
        0,
        NOISY_TOTAL
    ),
    (
        "original_FPC_hybrid_preview",
        "original_uniform_z",
        hybrid_params,
        len(preview_starts) * (PREVIEW_EVALS + 1),
        NOISY_TOTAL
    ),
    (
        "auxiliary_selection_FPC_V1",
        chosen,
        selected_params,
        len(CANDIDATES) * (PREVIEW_EVALS + 1),
        NOISY_TOTAL
    ),
]

rows = []

for arm, name, params, ideal_calls, noisy_calls in arms:

    samples = np.array([
        sampled_metrics(
            name,
            params,
            VALIDATION_SHOTS
        )[0]
        for _ in range(VALIDATION_REPEATS)
    ])

    compiled = models[name]["compiled"]

    exact_ratio, _ = exact_metrics(
        name, params
    )

    row = {
        "arm": arm,
        "candidate": name,
        "graph_id": "n8_seed0",
        "mean_noisy_ratio": float(
            samples.mean()
        ),
        "repetition_sd": float(
            samples.std(ddof=1)
        ),
        "exact_ideal_ratio": exact_ratio,
        "ideal_training_calls": ideal_calls,
        "noisy_training_calls": noisy_calls,
        "noisy_training_shots": (
            noisy_calls * SHOTS
        ),
        "validation_shots": (
            VALIDATION_SHOTS * VALIDATION_REPEATS
        ),
        "compiled_two_qubit_gates": sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        ),
        "compiled_depth": int(
            compiled.depth()
        ),
        "parameters": repr(
            params.tolist()
        ),
        "smoke_only": True,
    }

    rows.append(row)

    print(
        f"{arm}: "
        f"ratio={samples.mean():.6f} | "
        f"2Q={row['compiled_two_qubit_gates']}",
        flush=True
    )


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "x",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)


print(f"\nSaved: {OUTPUT}")
print(
    "Four-arm benchmark runner smoke completed!",
    flush=True
)
