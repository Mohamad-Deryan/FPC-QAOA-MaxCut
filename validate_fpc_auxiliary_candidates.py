"""CSC689 — baseline-equivalence and fixed-count auxiliary smoke tests.

Run from the project root after adding fpc_auxiliary_candidates.py.
No optimization, no noise simulation, and no claims of a performance gain.
"""

import csv
from pathlib import Path

import numpy as np
from qiskit import transpile
from qiskit.quantum_info import Statevector

from graph_instances import generate_unique_graphs
from fpc_qaoa import build_fpc_qaoa_circuit
from fpc_auxiliary_candidates import (
    generate_auxiliary_candidates,
    build_auxiliary_fpc_circuit,
)
from maxcut_classical import cut_value

OUTPUT = Path("results/fpc_auxiliary_candidate_validation.csv")
if OUTPUT.exists():
    raise FileExistsError(f"Preserving existing output: {OUTPUT}")

PARAMETERS = [
    np.array([0.7, 0.4, 0.5]),
    np.array([0.25, 0.75, 0.3]),
]
N = 5
T = 4.0
GRAPHS = (
    generate_unique_graphs(6, target_count=2)
    + generate_unique_graphs(8, target_count=2)
)
rows = []

print("========== AUXILIARY CANDIDATE VALIDATION ==========")
print(f"Graphs: {len(GRAPHS)} | FPC N={N}, T={T} | nominal FPC params=3")

for graph in GRAPHS:
    n, edges, optimum = graph["n"], graph["edges"], graph["optimum"]
    candidates = generate_auxiliary_candidates(graph)
    graph_id = f"n{n}_seed{graph['seed']}"
    names = [c["name"] for c in candidates]
    assert names[0] == "original_uniform_z"
    assert "no_auxiliary" in names
    assert len(names) == len(set(names))
    scores = np.array([
        cut_value(edges, format(z, f"0{n}b")[::-1])
        for z in range(2**n)
    ], dtype=float)
    assert int(scores.max()) == optimum

    print(f"\nGraph {graph_id}: {len(edges)} edges, optimum={optimum}")
    print("Distinct candidates:", ", ".join(names))

    for candidate in candidates:
        for index, params in enumerate(PARAMETERS):
            circuit = build_auxiliary_fpc_circuit(
                edges, n, params, N, candidate, T=T
            )
            state = Statevector.from_instruction(circuit)
            probabilities = state.probabilities()
            assert np.isclose(probabilities.sum(), 1.0, atol=1e-12)
            mean_cut = float(np.dot(probabilities, scores))
            p_opt = float(probabilities[scores == optimum].sum())
            assert 0 <= mean_cut <= optimum + 1e-9
            assert 0 <= p_opt <= 1 + 1e-9

            if candidate["name"] == "original_uniform_z":
                reference = Statevector.from_instruction(
                    build_fpc_qaoa_circuit(edges, n, params, N, T=T)
                )
                fidelity = float(abs(np.vdot(reference.data, state.data))**2)
                assert np.isclose(fidelity, 1.0, atol=1e-10)
                assert np.allclose(
                    reference.probabilities(), probabilities, atol=1e-10
                )

            # Hardware-agnostic basis counts, not device-routed gate counts.
            compiled = transpile(
                circuit,
                basis_gates=["rz", "sx", "x", "cx"],
                optimization_level=0,
            )
            cx_count = int(compiled.count_ops().get("cx", 0))
            depth = int(compiled.depth())
            rows.append({
                "graph_id": graph_id,
                "n": n,
                "graph_seed": graph["seed"],
                "candidate": candidate["name"],
                "parameter_index": index,
                "nominal_fpc_parameter_count": len(params),
                "effective_parameter_count": (
                    2 if candidate["name"] == "no_auxiliary" else len(params)
                ),
                "auxiliary_z_terms": sum(
                    abs(w) > 1e-12 for w in candidate["local_z"]
                ),
                "auxiliary_zz_terms": len(candidate["pair_zz"]),
                "exact_mean_cut": mean_cut,
                "approximation_ratio": mean_cut / optimum,
                "optimal_probability": p_opt,
                "generic_cx_count": cx_count,
                "generic_compiled_depth": depth,
                "note": candidate["note"],
            })
        print(
            f"  {candidate['name']:<29} "
            f"ratio={rows[-2]['approximation_ratio']:.6f} "
            f"CX={rows[-2]['generic_cx_count']} "
            f"(fixed params 0)"
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
with OUTPUT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nOriginal FPC circuit equivalence: PASSED")
print("Candidate normalization / graph-score checks: PASSED")
print(f"Saved: {OUTPUT}")
print("Auxiliary candidate validation completed!")
