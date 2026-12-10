
# CSC689 — Finite-Shot QAOA Validation
#
# QAOA circuit: our qaoa_core.py
# Sampling: IBM Qiskit AerSimulator
# Experiment implementation: CSC689 research project

import numpy as np

from qiskit import transpile
from qiskit_aer import AerSimulator

from qaoa_core import build_qaoa_circuit, exact_expected_cut
from maxcut_classical import cut_value, brute_force_maxcut


def sampled_expected_cut(edges, n, params, shots, seed):
    """Estimate MaxCut expectation from finite-shot measurements."""

    if shots <= 0:
        raise ValueError("Number of shots must be positive.")

    circuit = build_qaoa_circuit(edges, n, params)

    # Add computational-basis measurements
    circuit.measure_all()

    # Ideal simulator: no physical noise model
    simulator = AerSimulator(method="statevector")

    compiled = transpile(
        circuit,
        simulator,
        optimization_level=0
    )

    result = simulator.run(
        compiled,
        shots=shots,
        seed_simulator=seed
    ).result()

    counts = result.get_counts()

    total_cut = 0

    for qiskit_label, count in counts.items():

        # Reverse Qiskit's bit order to match vertex indices
        bitstring = qiskit_label[::-1]

        value = cut_value(edges, bitstring)

        total_cut += count * value

    assert sum(counts.values()) == shots

    return total_cut / shots


if __name__ == "__main__":

    # Our validated four-vertex MaxCut graph
    edges = [(0, 1), (0, 2), (1, 3), (2, 3)]
    n = 4

    # One QAOA layer with previously tested angles
    params = [np.pi / 4, np.pi / 8]

    optimum, _ = brute_force_maxcut(edges, n)

    exact_cut = exact_expected_cut(edges, n, params)

    print("========== FINITE-SHOT VALIDATION ==========")
    print(f"Exact MaxCut optimum: {optimum}")
    print(f"Exact statevector expected cut: {exact_cut:.6f}")

    rng = np.random.default_rng(2026)

    for shots in [100, 1000, 10000]:

        estimates = []

        print(f"\nShots per execution: {shots}")

        # Five independent measurement experiments
        for repetition in range(1, 6):

            seed = int(rng.integers(1, 2**31 - 1))

            estimate = sampled_expected_cut(
                edges=edges,
                n=n,
                params=params,
                shots=shots,
                seed=seed
            )

            estimates.append(estimate)

            print(
                f"  Repetition {repetition}: "
                f"estimated cut = {estimate:.6f}"
            )

        estimates = np.array(estimates)

        print(f"  Mean estimate: {estimates.mean():.6f}")
        print(f"  Sample std: {estimates.std(ddof=1):.6f}")
        print(
            f"  Error from exact value: "
            f"{abs(estimates.mean() - exact_cut):.6f}"
        )

    print("\nFinite-shot validation completed!")
