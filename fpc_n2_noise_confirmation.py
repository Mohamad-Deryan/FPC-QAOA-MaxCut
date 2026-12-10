
"""CSC689: high-shot confirmation of the shallow FPC N=2 pilot.

Reuse the saved ideal-optimized parameters; no retraining.
Compare original and centered-triangle auxiliaries on two development graphs.
Run independent FakeGuadalupe noisy measurement repetitions.
"""

import ast
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeGuadalupeV2

from graph_instances import generate_unique_graphs
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from cvar_objective import mean_cut_from_counts, cvar_cut_from_counts
from maxcut_classical import cut_value

N, T, ALPHA = 2, 4.0, 0.95
SHOTS = 10_000
REPEATS = 5
COMPILER_LEVEL, COMPILER_SEED = 2, 2027
NAMES = ("original_uniform_z", "centered_triangle_z")
SOURCE = Path("results/fpc_shallow_depth_noise_pilot.csv")
OUTPUT = Path("results/fpc_n2_noise_confirmation.csv")

if OUTPUT.exists():
    raise FileExistsError(f"Protecting previous results: {OUTPUT}")
if not SOURCE.exists():
    raise FileNotFoundError(SOURCE)

with SOURCE.open(newline="", encoding="utf-8") as handle:
    saved = list(csv.DictReader(handle))

graph_catalog = generate_unique_graphs(8, target_count=3)
graphs = (graph_catalog[0], graph_catalog[2])
assert [g["seed"] for g in graphs] == [0, 3]

backend = FakeGuadalupeV2()
ideal_sim = AerSimulator(method="matrix_product_state")
noisy_sim = AerSimulator.from_backend(
    backend, method="matrix_product_state"
)


def get_parameters(graph_id, name):
    matches = [
        row for row in saved
        if row["graph_id"] == graph_id
        and row["candidate"] == name
        and int(row["N"]) == N
    ]
    assert len(matches) == 1, (
        f"Missing saved N=2 result: {graph_id} {name}"
    )
    params = np.asarray(
        ast.literal_eval(matches[0]["best_parameters"]),
        dtype=float,
    )
    assert params.shape == (3,)
    return params


def metrics(counts, edges, optimum):
    mean = float(mean_cut_from_counts(counts, edges))
    cvar = float(
        cvar_cut_from_counts(counts, edges, alpha=ALPHA)
    )
    p_opt = sum(
        count for bits, count in counts.items()
        if cut_value(
            edges, bits.replace(" ", "")[::-1]
        ) == optimum
    ) / sum(counts.values())
    return mean / optimum, float(p_opt), cvar


print(
    "========== FPC N=2 HIGH-SHOT NOISE CONFIRMATION ==========",
    flush=True,
)
print(
    f"Backend: {backend.name}, "
    f"compiler level={COMPILER_LEVEL}, seed={COMPILER_SEED}"
)
print(f"FPC: N={N}, T={T}, CVaR alpha={ALPHA}")
print(
    f"Noisy validation: {REPEATS} x {SHOTS} "
    "shots per candidate"
)
print(
    "Saved ideal-trained parameters; "
    "development graphs only; no retraining.\n",
    flush=True,
)

rows = []

for graph in graphs:
    graph_id = f"n8_seed{graph['seed']}"
    edges = graph["edges"]
    n = graph["n"]
    optimum = graph["optimum"]

    candidates = {
        c["name"]: c
        for c in generate_auxiliary_candidates(graph)
    }

    ratios_by_name = {}

    print(
        f"--- {graph_id}: optimum={optimum} ---",
        flush=True,
    )

    for name in NAMES:
        params = get_parameters(graph_id, name)

        circuit = build_auxiliary_fpc_circuit(
            edges, n, params, N, candidates[name], T=T
        )

        probs = Statevector.from_instruction(
            circuit
        ).probabilities()

        scores = np.asarray([
            cut_value(
                edges,
                format(i, f"0{n}b")[::-1]
            )
            for i in range(2 ** n)
        ], dtype=float)

        exact_ratio = float(
            np.dot(probs, scores) / optimum
        )

        measured = circuit.copy()
        measured.measure_all()

        compiled = transpile(
            measured,
            backend=backend,
            optimization_level=COMPILER_LEVEL,
            seed_transpiler=COMPILER_SEED,
        )

        native_2q = sum(
            len(inst.qubits) == 2
            for inst in compiled.data
        )
        depth = int(compiled.depth())

        ideal_counts = ideal_sim.run(
            compiled,
            shots=10_000,
            seed_simulator=50701,
        ).result().get_counts()

        compiled_ideal_ratio, _, _ = metrics(
            ideal_counts, edges, optimum
        )

        assert abs(
            compiled_ideal_ratio - exact_ratio
        ) < 0.03, (
            f"Compiled ideal mismatch for {graph_id}/{name}"
        )

        noisy_ratios = []

        for rep in range(REPEATS):
            seed = 31001 + rep

            counts = noisy_sim.run(
                compiled,
                shots=SHOTS,
                seed_simulator=seed,
            ).result().get_counts()

            assert sum(counts.values()) == SHOTS

            noisy_ratio, p_opt, cvar = metrics(
                counts, edges, optimum
            )

            noisy_ratios.append(noisy_ratio)

            rows.append({
                "graph_id": graph_id,
                "candidate": name,
                "repeat": rep,
                "seed_simulator": seed,
                "shots": SHOTS,
                "N": N,
                "T": T,
                "alpha": ALPHA,
                "exact_ideal_ratio": exact_ratio,
                "compiled_sampled_ideal_ratio": (
                    compiled_ideal_ratio
                ),
                "noisy_ratio": noisy_ratio,
                "noisy_popt": p_opt,
                "noisy_cvar": cvar,
                "native_2q": native_2q,
                "compiled_depth": depth,
                "backend": backend.name,
                "params": repr(params.tolist()),
            })

        ratios_by_name[name] = np.asarray(
            noisy_ratios
        )

        print(
            f"  {name}: "
            f"ideal={exact_ratio:.6f} "
            f"noisy={np.mean(noisy_ratios):.6f} "
            f"sd={np.std(noisy_ratios, ddof=1):.6f} "
            f"2Q={native_2q} depth={depth}",
            flush=True,
        )

    paired_deltas = (
        ratios_by_name[NAMES[1]]
        - ratios_by_name[NAMES[0]]
    )

    delta_mean = float(paired_deltas.mean())

    delta_sem = float(
        paired_deltas.std(ddof=1)
        / np.sqrt(REPEATS)
    )

    margin = float(
        student_t.ppf(
            0.975, REPEATS - 1
        ) * delta_sem
    )

    print(
        f"  triangle - original: {delta_mean:+.6f} "
        f"(95% sampling CI: "
        f"[{delta_mean - margin:+.6f}, "
        f"{delta_mean + margin:+.6f}])\n",
        flush=True,
    )


OUTPUT.parent.mkdir(
    parents=True, exist_ok=True
)

with OUTPUT.open(
    "x",
    newline="",
    encoding="utf-8"
) as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)


print("Compiled ideal checks: PASSED")
print(f"Saved: {OUTPUT}")
print("FPC N=2 high-shot noise confirmation completed!")
