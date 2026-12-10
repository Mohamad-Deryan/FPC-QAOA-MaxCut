"""CSC689 — deterministic candidate auxiliaries for FPC-QAOA MaxCut.

This module does not alter the validated original FPC implementation.
Each candidate is a fixed graph-derived Hamiltonian controlled by the
existing FPC auxiliary schedule F3; it adds no trainable parameters.

Pairwise ZZ auxiliaries are intentionally recorded as commuting with the
MaxCut cost Hamiltonian and must be compared with appropriate controls.
"""

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit
from fpc_schedules import build_fpc_schedules


def _normalize_l1(values, target):
    values = np.asarray(values, dtype=float)
    magnitude = float(np.abs(values).sum())
    if magnitude <= 1e-12:
        return None
    return (values * (target / magnitude)).tolist()


def _candidate(name, n, local=None, pairs=None, note=""):
    local = local if local is not None else [0.0] * n
    pairs = pairs if pairs is not None else []
    return {
        "name": name,
        "local_z": tuple(float(x) for x in local),
        "pair_zz": tuple(
            (int(u), int(v), float(w)) for u, v, w in pairs
        ),
        "note": note,
    }


def generate_auxiliary_candidates(graph_record):
    """Return distinct, deterministic candidate auxiliary Hamiltonians.

    graph_record is one item returned by graph_instances.generate_unique_graphs.
    The L1 coefficient norm of each nonzero auxiliary is n, matching the
    uniform-Z original baseline. This controls only a conservative norm
    upper bound, not equivalent circuit resources or exact operator norm.
    """
    graph = graph_record["graph"]
    n = int(graph_record["n"])
    assert len(graph.nodes) == n

    candidates = [
        _candidate(
            "original_uniform_z", n, local=[1.0] * n,
            note="Original FPC-QAOA auxiliary (reference baseline)",
        ),
        _candidate(
            "no_auxiliary", n,
            note="Ablation: auxiliary term removed, F3 still exists",
        ),
    ]

    triangles = nx.triangles(graph)
    triangle_values = np.array(
        [triangles[i] for i in range(n)], dtype=float
    )
    centered = _normalize_l1(
        triangle_values - triangle_values.mean(), n
    )
    if centered is not None:
        candidates.append(_candidate(
            "centered_triangle_z", n, local=centered,
            note="Vertex triangle-count variation; zero on vertex-transitive graphs",
        ))

    nonedges = sorted(
        (u, v) for u in range(n) for v in range(u + 1, n)
        if not graph.has_edge(u, v)
    )
    if nonedges:
        uniform = _normalize_l1([1.0] * len(nonedges), n)
        candidates.append(_candidate(
            "uniform_nonedge_zz", n,
            pairs=[(u, v, w) for (u, v), w in zip(nonedges, uniform)],
            note="Graph-independent weights on graph-complement pairs (control)",
        ))
        common = [
            len(list(nx.common_neighbors(graph, u, v)))
            for u, v in nonedges
        ]
        common_weights = _normalize_l1(common, n)
        if common_weights is not None:
            candidates.append(_candidate(
                "common_neighbor_nonedge_zz", n,
                pairs=[
                    (u, v, w)
                    for (u, v), w in zip(nonedges, common_weights)
                    if abs(w) > 1e-12
                ],
                note="Graph-dependent nonedge common-neighbor weights",
            ))

    edges = list(graph_record["edges"])
    edge_triangle_counts = [
        len(list(nx.common_neighbors(graph, u, v)))
        for u, v in edges
    ]
    edge_weights = _normalize_l1(edge_triangle_counts, n)
    if edge_weights is not None:
        candidates.append(_candidate(
            "triangle_edge_zz", n,
            pairs=[
                (u, v, w)
                for (u, v), w in zip(edges, edge_weights)
                if abs(w) > 1e-12
            ],
            note="Graph-dependent edge triangle counts; commutes with MaxCut",
        ))

    # Remove mathematically identical auxiliaries on symmetric graphs.
    distinct = []
    signatures = set()
    for cand in candidates:
        signature = (
            tuple(round(w, 11) for w in cand["local_z"]),
            tuple((u, v, round(w, 11)) for u, v, w in cand["pair_zz"]),
        )
        if signature not in signatures:
            signatures.add(signature)
            distinct.append(cand)
    return distinct


def build_auxiliary_fpc_circuit(edges, n, params, N, candidate,
                                T=1.0, epsilon=1.0):
    """Build an FPC circuit with a fixed auxiliary, without changing F1/F2/F3.

    For each term w Z_i, use RZ(2*dt*F3*w).
    For each term w Z_i Z_j, use RZZ(2*dt*F3*w).
    The original cost and mixer signs match fpc_qaoa.py exactly.
    """
    if not isinstance(N, int) or N < 1:
        raise ValueError("N must be a positive integer")
    if T <= 0 or epsilon <= 0:
        raise ValueError("T and epsilon must be positive")
    if len(candidate["local_z"]) != n:
        raise ValueError("Auxiliary local coefficient dimension mismatch")
    if len(np.asarray(params).reshape(-1)) % 3:
        raise ValueError("FPC parameters must have length 3m")

    F1, F2, F3 = build_fpc_schedules(params)
    delta_t = T / N
    qc = QuantumCircuit(n)
    qc.h(range(n))

    for j in range(N):
        s = (j + 0.5) / N
        f1, f2, f3 = float(F1(s)), float(F2(s)), float(F3(s))

        for u, v in edges:
            qc.rzz(delta_t * f2, u, v)
        for q, coefficient in enumerate(candidate["local_z"]):
            if abs(coefficient) > 1e-12:
                qc.rz(2.0 * delta_t * f3 * coefficient, q)
        for u, v, coefficient in candidate["pair_zz"]:
            if abs(coefficient) > 1e-12:
                qc.rzz(2.0 * delta_t * f3 * coefficient, u, v)
        for q in range(n):
            qc.rx(-2.0 * epsilon * delta_t * f1, q)
    return qc
