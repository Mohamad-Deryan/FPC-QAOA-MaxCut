
import networkx as nx
import matplotlib.pyplot as plt

from maxcut_classical import brute_force_maxcut

# First benchmark instance
n = 6
k = n // 2
seed = 42

# Generate a random k-regular graph
G = nx.random_regular_graph(d=k, n=n, seed=seed)

# Obtain the graph's edges
edges = list(G.edges())

# Check the degree of every vertex
degrees = dict(G.degree())

print("Number of vertices:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())
print("Vertex degrees:", degrees)

# Compute the exact MaxCut optimum
optimal_value, optimal_assignments = brute_force_maxcut(edges, n)

print("Exact MaxCut optimum:", optimal_value)
print("Number of optimal assignments:", len(optimal_assignments))

# Visualize the graph
nx.draw(
    G,
    with_labels=True,
    node_color="lightblue",
    node_size=750,
    font_weight="bold",
    edge_color="gray",
)
plt.title("Random 3-Regular Graph (6 Vertices)")
plt.show()
