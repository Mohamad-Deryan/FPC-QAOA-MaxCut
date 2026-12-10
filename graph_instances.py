
# CSC689 — Reproducible MaxCut Graph Catalog
#
# Graph generation and isomorphism: NetworkX
# Exact MaxCut: Our maxcut_classical.py implementation

import networkx as nx

from maxcut_classical import brute_force_maxcut


def generate_unique_graphs(n, target_count, max_seed=200):
    """Generate non-isomorphic k-regular graphs, k=n//2."""

    k = n // 2
    unique_graphs = []

    for seed in range(max_seed):

        graph = nx.random_regular_graph(
            d=k,
            n=n,
            seed=seed
        )

        # Skip graphs equivalent up to vertex relabeling
        if any(
            nx.is_isomorphic(graph, item["graph"])
            for item in unique_graphs
        ):
            continue

        edges = sorted(
            tuple(sorted(edge))
            for edge in graph.edges()
        )

        optimum, optimal_assignments = brute_force_maxcut(
            edges, n
        )

        unique_graphs.append({
            "graph": graph,
            "n": n,
            "k": k,
            "seed": seed,
            "edges": edges,
            "optimum": optimum,
            "optimal_count": len(optimal_assignments)
        })

        if len(unique_graphs) == target_count:
            return unique_graphs

    raise RuntimeError(
        f"Found only {len(unique_graphs)} distinct graphs "
        f"for n={n} within {max_seed} seeds."
    )


if __name__ == "__main__":

    GRAPH_TARGETS = {
        6: 2,
        8: 5,
        10: 5
    }

    for n, target_count in GRAPH_TARGETS.items():

        graphs = generate_unique_graphs(n, target_count)

        print(f"\n===== n={n}, degree={n // 2} =====")

        for index, item in enumerate(graphs, start=1):

            print(
                f"Graph {index}: "
                f"seed={item['seed']}, "
                f"edges={len(item['edges'])}, "
                f"optimum={item['optimum']}, "
                f"optimal assignments={item['optimal_count']}"
            )

        assert len(graphs) == target_count

    print("\nGraph catalog validation passed!")
