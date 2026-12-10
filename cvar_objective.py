
# CSC689 — CVaR Objective for MaxCut
#
# CVaR-based quantum optimization:
# Barkoutsos et al. (2020), Quantum 4, 256
#
# Implementation: CSC689 research project

from maxcut_classical import cut_value


def mean_cut_from_counts(counts, edges):
    """Calculate the mean MaxCut score from measurement counts."""

    total_shots = sum(counts.values())

    if total_shots <= 0:
        raise ValueError("Measurement counts cannot be empty.")

    total_score = 0.0

    for label, count in counts.items():
        bits = label.replace(" ", "")[::-1]
        total_score += count * cut_value(edges, bits)

    return total_score / total_shots


def cvar_cut_from_counts(counts, edges, alpha=0.25):
    """
    Calculate the upper-tail CVaR score for MaxCut.

    alpha=1.0: use all measured cuts (ordinary mean).
    alpha=0.25: use the best-scoring 25% of measurements.
    """

    if not 0 < alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")

    total_shots = sum(counts.values())

    if total_shots <= 0:
        raise ValueError("Measurement counts cannot be empty.")

    # Score the measured assignments
    scored_counts = []

    for label, count in counts.items():
        bits = label.replace(" ", "")[::-1]
        score = cut_value(edges, bits)

        scored_counts.append((score, count))

    # Highest MaxCut scores first
    scored_counts.sort(reverse=True)

    target_count = alpha * total_shots

    selected = 0.0
    weighted_score = 0.0

    for score, count in scored_counts:

        remaining = target_count - selected

        if remaining <= 0:
            break

        # Fractional boundary allows any alpha in (0, 1]
        take = min(count, remaining)

        weighted_score += take * score
        selected += take

    return weighted_score / target_count


if __name__ == "__main__":

    print("========== CVaR VALIDATION ==========")

    # One-edge MaxCut graph
    edges = [(0, 1)]

    # Four hypothetical measurements:
    # 00 -> 0, 01 -> 1, 01 -> 1, 11 -> 0
    counts = {
        "00": 1,
        "01": 2,
        "11": 1
    }

    mean_score = mean_cut_from_counts(counts, edges)

    print(f"Mean cut: {mean_score:.6f}")

    for alpha in [1.0, 0.75, 0.5, 0.25]:

        score = cvar_cut_from_counts(
            counts, edges, alpha
        )

        print(f"CVaR alpha={alpha}: {score:.6f}")

        assert mean_score - 1e-9 <= score <= 1 + 1e-9

    assert abs(mean_score - 0.5) < 1e-9
    assert abs(cvar_cut_from_counts(counts, edges, 1.0) - 0.5) < 1e-9
    assert abs(cvar_cut_from_counts(counts, edges, 0.5) - 1.0) < 1e-9

    print("\nCVaR validation passed!")
