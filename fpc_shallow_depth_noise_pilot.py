
"""CSC689 — Shallow FPC depth versus noise pilot.

Optimize each auxiliary independently at N=2,3,5
using identical starting points and a fixed CVaR objective.

Validate ideal and FakeGuadalupe behavior using identical
compiler settings and independent sampling.

Existing files/results are not modified.
"""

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
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from cvar_objective import (
    cvar_cut_from_counts,
    mean_cut_from_counts,
)
from maxcut_classical import cut_value


DEPTHS = (2, 3, 5)
FPC_T = 4.0
ALPHA = 0.95
MAX_EVALS_PER_START = 80

STARTS = (
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
)

CANDIDATES = (
    "original_uniform_z",
    "centered_triangle_z",
)

SHOTS = 1024
NOISY_REPEATS = 2
IDEAL_CHECK_SHOTS = 4096

COMPILER_LEVEL = 2
COMPILER_SEED = 2027

OUTPUT = Path(
    "results/fpc_shallow_depth_noise_pilot.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Preserving existing result: {OUTPUT}"
    )


# Two previously used development graphs.
all_eight = generate_unique_graphs(
    8, target_count=3
)

graphs = (
    all_eight[0],
    all_eight[2],
)

assert [
    g["seed"] for g in graphs
] == [0, 3]


backend = FakeGuadalupeV2()

ideal_sim = AerSimulator(
    method="matrix_product_state"
)

noisy_sim = AerSimulator.from_backend(
    backend,
    method="matrix_product_state"
)


def circuit_for(graph, candidate, params, N):
    return build_auxiliary_fpc_circuit(
        graph["edges"],
        graph["n"],
        params,
        N,
        candidate,
        T=FPC_T
    )


def ideal_metrics(graph, candidate, params, N, scores):
    state = Statevector.from_instruction(
        circuit_for(graph, candidate, params, N)
    )

    prob = state.probabilities()

    mean = float(
        np.dot(prob, scores)
    )

    cvar = float(
        cvar_cut_from_counts(
            state.probabilities_dict(),
            graph["edges"],
            alpha=ALPHA
        )
    )

    popt = float(
        prob[scores == graph["optimum"]].sum()
    )

    return mean, cvar, popt


def train(graph, candidate, N, scores):
    """Use identical optimizer budgets for each configuration."""

    winner = None
    total_evals = 0

    for restart, initial in enumerate(STARTS):
        best = {
            "cvar": -float("inf"),
            "params": initial.copy()
        }

        calls = [0]

        def loss(params):
            calls[0] += 1

            clipped = np.clip(
                np.asarray(params, dtype=float),
                0.0,
                1.0
            )

            _, cvar, _ = ideal_metrics(
                graph,
                candidate,
                clipped,
                N,
                scores
            )

            if cvar > best["cvar"] + 1e-12:
                best["cvar"] = cvar
                best["params"] = clipped.copy()

            return -cvar

        result = minimize(
            loss,
            x0=initial.copy(),
            method="COBYLA",
            bounds=[(0.0, 1.0)] * 3,
            options={
                "maxiter": MAX_EVALS_PER_START,
                "rhobeg": 0.2,
                "tol": 1e-5
            }
        )

        assert (
            result.nfev
            == calls[0]
            <= MAX_EVALS_PER_START
        )

        total_evals += calls[0]

        mean, cvar, popt = ideal_metrics(
            graph,
            candidate,
            best["params"],
            N,
            scores
        )

        row = {
            "params": best["params"],
            "mean": mean,
            "cvar": cvar,
            "popt": popt,
            "restart": restart
        }

        if (
            winner is None
            or cvar > winner["cvar"] + 1e-12
        ):
            winner = row

    return winner, total_evals


def sampled_ratios(
    simulator, compiled, graph, seeds, shots
):
    ratios = []
    cvars = []

    for seed in seeds:
        counts = simulator.run(
            compiled,
            shots=shots,
            seed_simulator=int(seed)
        ).result().get_counts()

        assert sum(counts.values()) == shots

        ratios.append(
            mean_cut_from_counts(
                counts,
                graph["edges"]
            ) / graph["optimum"]
        )

        cvars.append(
            cvar_cut_from_counts(
                counts,
                graph["edges"],
                alpha=ALPHA
            )
        )

    return (
        np.asarray(ratios),
        np.asarray(cvars)
    )


print(
    "========== FPC SHALLOW DEPTH / NOISE PILOT ==========",
    flush=True
)

print(
    f"Backend: {backend.name} | "
    f"depths={DEPTHS} | T={FPC_T}"
)

print(
    f"CVaR alpha={ALPHA} | "
    f"{len(STARTS)} starts, "
    f"{MAX_EVALS_PER_START} max evals each"
)

print(
    f"Compiler level={COMPILER_LEVEL}, "
    f"seed={COMPILER_SEED}"
)

print(
    f"Noisy samples: {NOISY_REPEATS} x "
    f"{SHOTS} per case"
)

print(
    "Development graphs only, no held-out results.\n",
    flush=True
)


rows = []

for graph in graphs:
    graph_id = f"n8_seed{graph['seed']}"
    n = graph["n"]

    scores = np.array([
        cut_value(
            graph["edges"],
            format(i, f"0{n}b")[::-1]
        )
        for i in range(2 ** n)
    ], dtype=float)

    assert scores.max() == graph["optimum"]

    options = {
        x["name"]: x
        for x in generate_auxiliary_candidates(graph)
    }

    assert all(
        name in options
        for name in CANDIDATES
    )

    random_cut_ratio = (
        len(graph["edges"])
        / (2 * graph["optimum"])
    )

    print(
        f"--- {graph_id}: "
        f"optimum={graph['optimum']}, "
        f"random_cut_ratio={random_cut_ratio:.6f} ---",
        flush=True
    )

    for depth in DEPTHS:
        for name in CANDIDATES:

            print(
                f"  Training N={depth}, {name} ...",
                flush=True
            )

            winner, evals = train(
                graph,
                options[name],
                depth,
                scores
            )

            measured = circuit_for(
                graph,
                options[name],
                winner["params"],
                depth
            )

            measured.measure_all()

            compiled = transpile(
                measured,
                backend=backend,
                optimization_level=COMPILER_LEVEL,
                seed_transpiler=COMPILER_SEED
            )

            native_2q = sum(
                len(inst.qubits) == 2
                for inst in compiled.data
            )

            ideal_ratio, _ = sampled_ratios(
                ideal_sim,
                compiled,
                graph,
                [88101],
                IDEAL_CHECK_SHOTS
            )

            exact_ratio = (
                winner["mean"] / graph["optimum"]
            )

            assert abs(
                float(ideal_ratio[0]) - exact_ratio
            ) < 0.04, (
                f"Compiled ideal mismatch: "
                f"{graph_id}, N={depth}, {name}"
            )

            noisy_ratios, noisy_cvars = sampled_ratios(
                noisy_sim,
                compiled,
                graph,
                [9201, 9202],
                SHOTS
            )

            row = {
                "graph_id": graph_id,
                "candidate": name,
                "N": depth,
                "T": FPC_T,
                "alpha": ALPHA,
                "training_objective": "exact_CVaR",
                "best_restart": winner["restart"],
                "best_parameters": repr(
                    winner["params"].tolist()
                ),
                "training_evaluations_both_starts": evals,
                "exact_ideal_ratio": exact_ratio,
                "exact_ideal_popt": winner["popt"],
                "exact_ideal_cvar": winner["cvar"],
                "compiled_sampled_ideal_ratio": float(
                    ideal_ratio[0]
                ),
                "noisy_ratio_mean": float(
                    noisy_ratios.mean()
                ),
                "noisy_ratio_std": float(
                    noisy_ratios.std(ddof=1)
                ),
                "noisy_cvar_mean": float(
                    noisy_cvars.mean()
                ),
                "noisy_repetitions": NOISY_REPEATS,
                "shots_per_noisy_repeat": SHOTS,
                "native_two_qubit_gates": native_2q,
                "compiled_depth": int(
                    compiled.depth()
                ),
                "compiler_level": COMPILER_LEVEL,
                "compiler_seed": COMPILER_SEED,
                "backend": backend.name
            }

            rows.append(row)

            print(
                f"    ideal={exact_ratio:.6f} | "
                f"noisy={row['noisy_ratio_mean']:.6f} | "
                f"2Q={native_2q} | "
                f"depth={row['compiled_depth']} | "
                f"evals={evals}",
                flush=True
            )

    print(flush=True)


print(
    "========== PAIRED NOISY DELTAS "
    "(TRIANGLE - ORIGINAL) =========="
)

for graph in graphs:
    graph_id = f"n8_seed{graph['seed']}"

    for depth in DEPTHS:
        pair = {
            r["candidate"]: r
            for r in rows
            if (
                r["graph_id"] == graph_id
                and r["N"] == depth
            )
        }

        a = pair[CANDIDATES[0]]
        b = pair[CANDIDATES[1]]

        delta = (
            b["noisy_ratio_mean"]
            - a["noisy_ratio_mean"]
        )

        print(
            f"{graph_id}, N={depth}: "
            f"delta={delta:+.6f}"
        )


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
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
print("Shallow-depth noise pilot completed!")
