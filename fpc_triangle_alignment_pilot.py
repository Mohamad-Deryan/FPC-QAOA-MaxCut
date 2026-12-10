
"""CSC689: triangle-field alignment development pilot.

Compare graph-aligned triangle fields against the original
FPC auxiliary, no auxiliary, and four shuffled alternatives.

Also verify the global bit-flip symmetry of sign reversal.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import transpile
from qiskit.quantum_info import Statevector

from graph_instances import generate_unique_graphs
from maxcut_classical import cut_value
from cvar_objective import cvar_cut_from_counts
from fpc_auxiliary_candidates import (
    build_auxiliary_fpc_circuit,
    generate_auxiliary_candidates,
)


N = 5
T = 4.0
ALPHA = 0.95
MAX_EVALS = 120

STARTS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
    np.array([0.62, 0.28, 0.82]),
]

OUTPUT = Path(
    "results/fpc_triangle_alignment_pilot.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Result already exists: {OUTPUT}"
    )


# Third distinct eight-vertex development graph.
graph = generate_unique_graphs(
    8, target_count=3
)[2]

assert graph["n"] == 8
assert graph["seed"] == 3

n = graph["n"]
edges = graph["edges"]
optimum = graph["optimum"]

scores = np.array([
    cut_value(
        edges,
        format(i, f"0{n}b")[::-1]
    )
    for i in range(2 ** n)
], dtype=float)

assert int(scores.max()) == optimum


base_candidates = {
    candidate["name"]: candidate
    for candidate in generate_auxiliary_candidates(graph)
}

centered = base_candidates["centered_triangle_z"]

weights = np.asarray(
    centered["local_z"], dtype=float
)


def local_variant(name, coefficients):
    candidate = dict(centered)

    candidate["name"] = name
    candidate["local_z"] = tuple(
        float(x) for x in coefficients
    )
    candidate["pair_zz"] = ()

    return candidate


# Generate shuffled controls with identical coefficient values.
rng = np.random.default_rng(20261030)

seen = {
    tuple(np.round(weights, 10))
}

permutations = []

while len(permutations) < 4:
    trial = rng.permutation(weights)
    signature = tuple(np.round(trial, 10))

    if (
        signature not in seen
        and tuple(np.round(-trial, 10)) not in seen
    ):
        seen.add(signature)
        permutations.append(trial)


candidates = [
    base_candidates["original_uniform_z"],
    base_candidates["no_auxiliary"],
    centered,
]

for index, permutation in enumerate(permutations):
    candidates.append(
        local_variant(
            f"shuffled_triangle_{index + 1}",
            permutation
        )
    )


def make_state(candidate, params):
    circuit = build_auxiliary_fpc_circuit(
        edges, n, params, N, candidate, T=T
    )

    return Statevector.from_instruction(circuit)


def evaluate(candidate, params):
    state = make_state(candidate, params)

    probabilities = state.probabilities()

    mean = float(
        np.dot(probabilities, scores)
    )

    p_opt = float(
        probabilities[scores == optimum].sum()
    )

    cvar = float(
        cvar_cut_from_counts(
            state.probabilities_dict(),
            edges,
            alpha=ALPHA
        )
    )

    return mean, p_opt, cvar


# Verify sign-flip symmetry.
negative = local_variant(
    "negative_triangle_z", -weights
)

bitflip_indices = (
    np.arange(2 ** n) ^ (2 ** n - 1)
)

for params in STARTS:
    positive_probs = make_state(
        centered, params
    ).probabilities()

    negative_probs = make_state(
        negative, params
    ).probabilities()

    assert np.allclose(
        negative_probs,
        positive_probs[bitflip_indices],
        atol=1e-10
    )

print("Triangle sign-flip symmetry: PASSED")


print("\n========== TRIANGLE FIELD ALIGNMENT PILOT ==========")
print(f"Graph: n={n}, seed={graph['seed']}")
print(f"Edges: {len(edges)}")
print(f"MaxCut optimum: {optimum}")
print(f"FPC N={N}, T={T}")
print(f"CVaR alpha={ALPHA}")
print(f"Maximum evaluations: {MAX_EVALS}")
print(f"Restarts: {len(STARTS)}")
print("Development graph only; not held-out evidence.")

rows = []

for candidate in candidates:
    name = candidate["name"]

    reference_circuit = build_auxiliary_fpc_circuit(
        edges, n, STARTS[0], N, candidate, T=T
    )

    compiled = transpile(
        reference_circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0
    )

    cx = int(
        compiled.count_ops().get("cx", 0)
    )

    depth = int(compiled.depth())

    ratios = []

    print(f"\n----- {name} -----")

    for restart, initial in enumerate(STARTS):

        tracker = {
            "evaluations": 0,
            "best_loss": float("inf"),
            "best_params": initial.copy()
        }

        def objective(params):
            params = np.clip(
                np.asarray(params, dtype=float),
                0.0, 1.0
            )

            tracker["evaluations"] += 1

            _, _, cvar = evaluate(
                candidate, params
            )

            loss = -cvar

            if loss < tracker["best_loss"] - 1e-12:
                tracker["best_loss"] = loss
                tracker["best_params"] = params.copy()

            return loss

        result = minimize(
            objective,
            x0=initial.copy(),
            method="COBYLA",
            bounds=[(0.0, 1.0)] * 3,
            options={
                "maxiter": MAX_EVALS,
                "rhobeg": 0.2,
                "tol": 1e-5
            }
        )

        assert (
            result.nfev
            == tracker["evaluations"]
            <= MAX_EVALS
        )

        selected = tracker["best_params"]

        mean, p_opt, cvar = evaluate(
            candidate, selected
        )

        assert np.isclose(
            cvar,
            -tracker["best_loss"],
            atol=1e-9
        )

        ratio = mean / optimum
        ratios.append(ratio)

        rows.append({
            "graph_id": "n8_seed3",
            "candidate": name,
            "restart": restart,
            "initial_parameters": repr(
                initial.tolist()
            ),
            "selected_parameters": repr(
                selected.tolist()
            ),
            "local_z": repr(
                candidate["local_z"]
            ),
            "alpha": ALPHA,
            "N": N,
            "T": T,
            "evaluation_budget": MAX_EVALS,
            "evaluations": tracker["evaluations"],
            "exact_mean": mean,
            "approximation_ratio": ratio,
            "optimal_probability": p_opt,
            "exact_cvar": cvar,
            "generic_cx": cx,
            "generic_depth": depth,
            "optimizer_success": bool(result.success)
        })

        print(
            f"Restart {restart}: "
            f"ratio={ratio:.6f} | "
            f"P(opt)={p_opt:.6f} | "
            f"evals={tracker['evaluations']}"
        )

    print(
        f"Mean ratio: {np.mean(ratios):.6f} | "
        f"Best: {np.max(ratios):.6f} | "
        f"CX: {cx}"
    )


# Calculate paired differences against original FPC.
baseline = {
    row["restart"]: row["approximation_ratio"]
    for row in rows
    if row["candidate"] == "original_uniform_z"
}

for row in rows:
    row["paired_delta_from_original"] = (
        row["approximation_ratio"]
        - baseline[row["restart"]]
    )


print("\n========== PAIRED DELTAS ==========")

for candidate in candidates:
    selected = [
        row for row in rows
        if row["candidate"] == candidate["name"]
    ]

    delta = np.mean([
        row["paired_delta_from_original"]
        for row in selected
    ])

    print(
        f"{candidate['name']:24s} "
        f"delta={delta:+.6f}"
    )


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


print(f"\nSaved: {OUTPUT}")
print("Triangle field alignment pilot completed!")
