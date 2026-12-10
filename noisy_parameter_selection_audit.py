
# CSC689 — Noisy Parameter-Selection Audit
# Compare returned optimizer parameters against
# the best parameters observed during training.
# Uses fresh validation seeds and the original
# parameterized circuit compilation procedures.

import ast
import csv
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakePerth

from graph_instances import generate_unique_graphs
from qaoa_core import build_qaoa_circuit
from fpc_qaoa import build_fpc_qaoa_circuit
from fpc_schedules import build_fpc_schedules
from cvar_objective import (
    mean_cut_from_counts,
    cvar_cut_from_counts,
)
from maxcut_classical import cut_value


P = 5
N = 5
T = 4.0
ALPHA = 0.95
SHOTS = 10000
SEEDS = [1201, 1202, 1203, 1204, 1205]

METHODS = [
    "COBYLA", "Nelder-Mead", "Powell", "SPSA"
]

SOURCE_FILES = {
    "QAOA": Path(
        "results/qaoa_four_optimizer_noisy_pilot.csv"
    ),
    "FPC": Path(
        "results/fpc_four_optimizer_noisy_pilot.csv"
    ),
}

OUTPUT = Path(
    "results/noisy_parameter_selection_audit.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing output: {OUTPUT}"
    )


def read_rows(path):
    with path.open(
        newline="", encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == len(METHODS)
    assert {r["method"] for r in rows} == set(METHODS)

    return {
        row["method"]: row
        for row in rows
    }


source = {
    name: read_rows(path)
    for name, path in SOURCE_FILES.items()
}

graph = generate_unique_graphs(6, target_count=1)[0]
edges = graph["edges"]
n = graph["n"]
optimum = graph["optimum"]

assert graph["seed"] == 0
assert optimum == 7

backend = FakePerth()
simulator = AerSimulator.from_backend(backend)


# ---------- Standard QAOA template ----------

theta = ParameterVector("theta", length=2 * P)

qaoa_template = QuantumCircuit(n)
qaoa_template.h(range(n))

for layer in range(P):
    for u, v in edges:
        qaoa_template.rzz(
            -2 * np.pi * theta[layer], u, v
        )

    for qubit in range(n):
        qaoa_template.rx(
            2 * np.pi * theta[P + layer], qubit
        )


def bind_qaoa(params):
    assert len(params) == 2 * P

    return {
        theta[i]: float(params[i])
        for i in range(2 * P)
    }


def qaoa_reference(params):
    physical = np.concatenate([
        2 * np.pi * params[:P],
        np.pi * params[P:]
    ])

    return build_qaoa_circuit(
        edges, n, physical
    )


# ---------- FPC-QAOA template ----------

phi = ParameterVector("phi", length=3 * N)

fpc_template = QuantumCircuit(n)
fpc_template.h(range(n))

for j in range(N):
    for u, v in edges:
        fpc_template.rzz(
            phi[3 * j], u, v
        )

    for qubit in range(n):
        fpc_template.rz(
            phi[3 * j + 1], qubit
        )

    for qubit in range(n):
        fpc_template.rx(
            phi[3 * j + 2], qubit
        )


def bind_fpc(params):
    assert len(params) == 3

    F1, F2, F3 = build_fpc_schedules(params)
    dt = T / N
    bindings = {}

    for j in range(N):
        s = (j + 0.5) / N

        bindings[phi[3 * j]] = (
            dt * float(F2(s))
        )
        bindings[phi[3 * j + 1]] = (
            2 * dt * float(F3(s))
        )
        bindings[phi[3 * j + 2]] = (
            -2 * dt * float(F1(s))
        )

    return bindings


def fpc_reference(params):
    return build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )


models = {
    "QAOA": {
        "template": qaoa_template,
        "binder": bind_qaoa,
        "reference": qaoa_reference,
    },
    "FPC": {
        "template": fpc_template,
        "binder": bind_fpc,
        "reference": fpc_reference,
    },
}


# Verify the exact circuit before compilation,
# then reproduce the previous compilation.
for name, model in models.items():
    first_row = source[name]["COBYLA"]

    test_params = np.array(
        ast.literal_eval(
            first_row["initial_parameters"]
        ),
        dtype=float,
    )

    reference_probs = Statevector.from_instruction(
        model["reference"](test_params)
    ).probabilities()

    symbolic_probs = Statevector.from_instruction(
        model["template"].assign_parameters(
            model["binder"](test_params)
        )
    ).probabilities()

    assert np.allclose(
        reference_probs,
        symbolic_probs,
        atol=1e-10,
    )

    measured = model["template"].copy()
    measured.measure_all()

    compiled = transpile(
        measured,
        backend=backend,
        optimization_level=1,
        seed_transpiler=2026,
    )

    model["compiled"] = compiled

    cx = int(compiled.count_ops().get("cx", 0))
    depth = int(compiled.depth())

    # Confirm that the same compilation used in
    # the previous noisy pilot was reproduced.
    assert cx == int(first_row["native_cx"])
    assert depth == int(
        first_row["compiled_depth"]
    ), "Compiled circuit differs from the pilot."

    print(
        f"{name} template validation: PASSED | "
        f"CX={cx}, depth={depth}"
    )


# ---------- Independent evaluation ----------

def sampled_metrics(name, params, seed):
    model = models[name]

    circuit = model["compiled"].assign_parameters(
        model["binder"](params)
    )

    counts = simulator.run(
        circuit,
        shots=SHOTS,
        seed_simulator=int(seed),
    ).result().get_counts()

    assert sum(counts.values()) == SHOTS

    mean = mean_cut_from_counts(counts, edges)
    cvar = cvar_cut_from_counts(
        counts, edges, alpha=ALPHA
    )

    p_opt = sum(
        count
        for label, count in counts.items()
        if cut_value(
            edges,
            label.replace(" ", "")[::-1]
        ) == optimum
    ) / SHOTS

    return mean, p_opt, cvar


def evaluate_candidate(name, params):
    exact = Statevector.from_instruction(
        models[name]["reference"](params)
    ).probabilities_dict()

    exact_mean = sum(
        probability * cut_value(
            edges, label[::-1]
        )
        for label, probability in exact.items()
    )

    samples = np.array([
        sampled_metrics(name, params, seed)
        for seed in SEEDS
    ])

    return {
        "exact_ratio": exact_mean / optimum,
        "noisy_ratio": samples[:, 0].mean() / optimum,
        "noisy_ratio_std": (
            samples[:, 0].std(ddof=1) / optimum
        ),
        "noisy_popt": samples[:, 1].mean(),
        "noisy_cvar": samples[:, 2].mean(),
    }


print("\n========== NOISY PARAMETER AUDIT ==========")
print(f"Backend: {backend.name}")
print(f"Graph: n={n}, seed={graph['seed']}")
print(f"MaxCut optimum: {optimum}")
print(f"CVaR alpha: {ALPHA}")
print(f"Shots per repeat: {SHOTS}")
print(f"Fresh validation repeats: {len(SEEDS)}")

rows = []

for name in ["QAOA", "FPC"]:
    print(f"\n========== {name} ==========")

    for method in METHODS:
        original = source[name][method]

        candidates = {
            "initial": original["initial_parameters"],
            "returned": original["returned_parameters"],
            "best_training": (
                original["best_sampled_training_params"]
            ),
        }

        results = {}

        for selection, parameter_text in candidates.items():
            params = np.array(
                ast.literal_eval(parameter_text),
                dtype=float,
            )

            metrics = evaluate_candidate(
                name, params
            )

            results[selection] = metrics

            rows.append({
                "algorithm": name,
                "method": method,
                "selection": selection,
                "parameters": repr(params.tolist()),
                "exact_ideal_ratio": metrics["exact_ratio"],
                "noisy_ratio": metrics["noisy_ratio"],
                "noisy_ratio_std": metrics[
                    "noisy_ratio_std"
                ],
                "noisy_popt": metrics["noisy_popt"],
                "noisy_cvar": metrics["noisy_cvar"],
                "validation_repeats": len(SEEDS),
                "shots_per_repeat": SHOTS,
                "native_cx": int(
                    models[name]["compiled"]
                    .count_ops().get("cx", 0)
                ),
                "compiled_depth": (
                    models[name]["compiled"].depth()
                ),
            })

        final_ratio = results["returned"]["noisy_ratio"]
        best_ratio = results[
            "best_training"
        ]["noisy_ratio"]

        initial_ratio = results["initial"]["noisy_ratio"]

        print(
            f"{method}: "
            f"initial={initial_ratio:.6f} | "
            f"returned={final_ratio:.6f} | "
            f"best_training={best_ratio:.6f} | "
            f"delta={best_ratio - final_ratio:+.6f}"
        )


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys(),
    )

    writer.writeheader()
    writer.writerows(rows)


print(f"\nSaved: {OUTPUT}")
print("Noisy parameter-selection audit completed!")
