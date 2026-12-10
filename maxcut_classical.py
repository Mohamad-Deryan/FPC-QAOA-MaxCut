from itertools import product
# Classical MaxCut implementation
# Mathematical basis: Farhi, Goldstone & Gutmann (2014)
# "A Quantum Approximate Optimization Algorithm"
# arXiv:1411.4028

def cut_value(edges, bitstring):
    cut = 0

    for u, v in edges:
        if bitstring[u] != bitstring[v]:
            cut += 1

    return cut


def brute_force_maxcut(edges, n):
    """
    Find the exact MaxCut optimum by checking all 2^n
    binary assignments.

    Returns:
        best_value: Maximum cut value
        best_bitstrings: All assignments achieving it
    """

    best_value = -1
    best_bitstrings = []

    # Generate all binary assignments of length n
    for bits in product("01", repeat=n):
        bitstring = "".join(bits)

        # Calculate the cut value of this assignment
        value = cut_value(edges, bitstring)

        if value > best_value:
            best_value = value
            best_bitstrings = [bitstring]

        elif value == best_value:
            best_bitstrings.append(bitstring)

    return best_value, best_bitstrings


if __name__ == "__main__":
    # Test on our 4-vertex square graph
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    n = 4
    optimal_value, optimal_assignments = brute_force_maxcut(edges, n)
    print("Number of possible assignments:", 2**n)
    print("Optimal MaxCut value:", optimal_value)
    print("Optimal assignments:", optimal_assignments)