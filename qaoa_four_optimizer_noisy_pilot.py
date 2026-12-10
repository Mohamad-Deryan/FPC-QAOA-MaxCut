
# CSC689 — Standard QAOA Four-Optimizer Noisy Pilot
# Control experiment for FPC-QAOA noisy results.
# No existing files or results are modified.

import csv
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakePerth

from graph_instances import generate_unique_graphs
from qaoa_core import build_qaoa_circuit
from maxcut_classical import cut_value
from cvar_objective import (
    cvar_cut_from_counts,
    mean_cut_from_counts,
)


P = 5
ALPHA = 0.95
SHOTS = 10000
MAX_EVALS = 120
VALIDATION_REPEATS = 3

METHODS = ["COBYLA", "Nelder-Mead", "Powell", "SPSA"]

INITIAL = np.random.default_rng(20261030).uniform(
    0.1, 0.9, 2 * P
)

OUTPUT = Path(
    "results/qaoa_four_optimizer_noisy_pilot.csv"
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Existing result must be preserved: {OUTPUT}"
    )

graph = generate_unique_graphs(6, target_count=1)[0]
edges = graph["edges"]
n = graph["n"]
optimum = graph["optimum"]

backend = FakePerth()
noisy_simulator = AerSimulator.from_backend(backend)
ideal_simulator = AerSimulator()

assert n <= backend.num_qubits


# Normalized optimization parameters:
# First P values -> gamma in [0, 2pi]
# Last P values -> beta in [0, pi]
def physical_angles(params):
    params = np.asarray(params, dtype=float)
    return np.concatenate([
        2 * np.pi * params[:P],
        np.pi * params[P:]
    ])


def reference_circuit(params):
    return build_qaoa_circuit(
        edges, n, physical_angles(params)
    )


# Build a symbolic circuit for one-time compilation.
theta = ParameterVector("theta", length=2 * P)

template = QuantumCircuit(n)
template.h(range(n))

for layer in range(P):
    for u, v in edges:
        template.rzz(
            -2 * np.pi * theta[layer], u, v
        )

    for qubit in range(n):
        template.rx(
            2 * np.pi * theta[P + layer], qubit
        )


def parameter_bindings(params):
    return {
        theta[i]: float(params[i])
        for i in range(2 * P)
    }


# Validate the symbolic circuit against qaoa_core.py.
unmeasured_template = template.copy()

for test_params in [
    INITIAL,
    np.linspace(0.15, 0.85, 2 * P)
]:
    reference = Statevector.from_instruction(
        reference_circuit(test_params)
    ).data

    symbolic = Statevector.from_instruction(
        unmeasured_template.assign_parameters(
            parameter_bindings(test_params)
        )
    ).data

    fidelity = abs(np.vdot(reference, symbolic)) ** 2
    assert np.isclose(fidelity, 1.0, atol=1e-10)

print("QAOA symbolic template validation: PASSED")


template.measure_all()

compiled = transpile(
    template,
    backend=backend,
    optimization_level=1,
    seed_transpiler=2026
)

CX_COUNT = int(compiled.count_ops().get("cx", 0))
COMPILED_DEPTH = int(compiled.depth())


def sample_counts(params, seed, simulator):
    circuit = compiled.assign_parameters(
        parameter_bindings(params)
    )

    counts = simulator.run(
        circuit,
        shots=SHOTS,
        seed_simulator=int(seed)
    ).result().get_counts()

    assert sum(counts.values()) == SHOTS

    return counts


def counts_metrics(counts):
    mean = mean_cut_from_counts(counts, edges)
    cvar = cvar_cut_from_counts(
        counts, edges, alpha=ALPHA
    )

    p_opt = sum(
        count
        for label, count in counts.items()
        if cut_value(
            edges, label.replace(" ", "")[::-1]
        ) == optimum
    ) / SHOTS

    return float(mean), float(p_opt), float(cvar)


def exact_metrics(params):
    probabilities = Statevector.from_instruction(
        reference_circuit(params)
    ).probabilities_dict()

    mean = 0.0
    p_opt = 0.0

    for label, probability in probabilities.items():
        score = cut_value(edges, label[::-1])
        mean += probability * score

        if score == optimum:
            p_opt += probability

    return float(mean), float(p_opt)


VALIDATION_SEEDS = [913, 147, 301]


def validate(params):
    measurements = [
        counts_metrics(
            sample_counts(
                params, seed, noisy_simulator
            )
        )
        for seed in VALIDATION_SEEDS
    ]

    values = np.asarray(measurements, dtype=float)

    return {
        "mean": float(values[:, 0].mean()),
        "std": float(values[:, 0].std(ddof=1)),
        "popt": float(values[:, 1].mean()),
        "cvar": float(values[:, 2].mean()),
    }


# Verify the backend-compiled noiseless circuit.
ideal_counts = sample_counts(
    INITIAL, 2026, ideal_simulator
)

ideal_sampled_mean, _, _ = counts_metrics(ideal_counts)
exact_initial_mean, _ = exact_metrics(INITIAL)

assert abs(ideal_sampled_mean - exact_initial_mean) < 0.15

print("Compiled ideal QAOA sampling check: PASSED")


def optimize(method, method_index):
    rng = np.random.default_rng(
        20261030 + method_index
    )

    evaluations = 0
    best_training_loss = float("inf")
    best_training_params = INITIAL.copy()

    def objective(params):
        nonlocal evaluations
        nonlocal best_training_loss
        nonlocal best_training_params

        if evaluations >= MAX_EVALS:
            raise RuntimeError("Evaluation budget exceeded")

        params = np.clip(
            np.asarray(params, dtype=float), 0.0, 1.0
        )

        seed = int(
            rng.integers(1, 2**31 - 1)
        )

        counts = sample_counts(
            params, seed, noisy_simulator
        )

        _, _, cvar = counts_metrics(counts)
        loss = -cvar

        evaluations += 1

        if loss < best_training_loss - 1e-12:
            best_training_loss = loss
            best_training_params = params.copy()

        return loss

    start_time = time.perf_counter()

    if method == "SPSA":
        params = INITIAL.copy()
        objective(params)

        iterations = (MAX_EVALS - 2) // 2

        a = 0.4
        c = 0.1
        A = 0.1 * iterations

        for t in range(1, iterations + 1):
            a_t = a / ((t + A) ** 0.602)
            c_t = c / (t ** 0.101)

            delta = rng.choice(
                [-1.0, 1.0], size=2 * P
            )

            plus = np.clip(
                params + c_t * delta, 0, 1
            )
            minus = np.clip(
                params - c_t * delta, 0, 1
            )

            f_plus = objective(plus)
            f_minus = objective(minus)

            gradient = (
                (f_plus - f_minus) / (2 * c_t)
            ) * delta

            params = np.clip(
                params - a_t * gradient, 0, 1
            )

        objective(params)

        returned = params.copy()
        success = None
        message = "SPSA budget completed"

    else:
        if method == "COBYLA":
            options = {
                "maxiter": MAX_EVALS,
                "rhobeg": 0.2,
                "tol": 1e-5,
            }
        elif method == "Nelder-Mead":
            options = {
                "maxfev": MAX_EVALS,
                "xatol": 1e-6,
                "fatol": 1e-8,
            }
        elif method == "Powell":
            options = {
                "maxfev": MAX_EVALS,
                "xtol": 1e-6,
                "ftol": 1e-8,
            }
        else:
            raise ValueError(method)

        result = minimize(
            objective,
            x0=INITIAL.copy(),
            method=method,
            bounds=[(0.0, 1.0)] * (2 * P),
            options=options,
        )

        returned = np.clip(result.x, 0, 1)
        success = bool(result.success)
        message = str(result.message)

        assert result.nfev == evaluations

    runtime = time.perf_counter() - start_time
    assert evaluations <= MAX_EVALS

    return {
        "params": returned,
        "evaluations": evaluations,
        "runtime": runtime,
        "success": success,
        "message": message,
        "best_training_cvar": -best_training_loss,
        "best_training_params": best_training_params,
    }


print("\n========== QAOA FOUR-OPTIMIZER NOISY PILOT ==========")
print(f"Backend: {backend.name}")
print(f"Graph: n={n}, seed={graph['seed']}")
print(f"MaxCut optimum: {optimum}")
print(f"QAOA p={P}, trainable parameters={2 * P}")
print(f"CVaR alpha: {ALPHA}")
print(f"Training shots: {SHOTS}")
print(f"Evaluation budget: {MAX_EVALS}")
print(f"Native CX gates: {CX_COUNT}")
print(f"Compiled depth: {COMPILED_DEPTH}")
print(f"Initial parameters: {INITIAL.tolist()}")

initial_validation = validate(INITIAL)

print(
    f"Initial noisy ratio: "
    f"{initial_validation['mean'] / optimum:.6f}"
)

rows = []

for method_index, method in enumerate(METHODS):
    print(f"\n========== {method} ==========")

    result = optimize(method, method_index)
    params = result["params"]

    exact_mean, exact_popt = exact_metrics(params)
    validation = validate(params)

    noisy_ratio = validation["mean"] / optimum
    improvement = (
        validation["mean"]
        - initial_validation["mean"]
    )

    row = {
        "graph_id": "n6_seed0",
        "method": method,
        "backend": backend.name,
        "alpha": ALPHA,
        "qaoa_p": P,
        "trainable_parameters": 2 * P,
        "initial_parameters": repr(INITIAL.tolist()),
        "returned_parameters": repr(params.tolist()),
        "exact_ideal_mean": exact_mean,
        "exact_ideal_ratio": exact_mean / optimum,
        "exact_ideal_popt": exact_popt,
        "initial_noisy_mean": initial_validation["mean"],
        "noisy_validation_mean": validation["mean"],
        "noisy_validation_std": validation["std"],
        "noisy_approximation_ratio": noisy_ratio,
        "noisy_optimal_probability": validation["popt"],
        "noisy_validation_cvar": validation["cvar"],
        "noisy_improvement_from_initial": improvement,
        "best_sampled_training_cvar": result["best_training_cvar"],
        "best_sampled_training_params": repr(
            result["best_training_params"].tolist()
        ),
        "evaluations": result["evaluations"],
        "training_shots": result["evaluations"] * SHOTS,
        "validation_shots": VALIDATION_REPEATS * SHOTS,
        "native_cx": CX_COUNT,
        "compiled_depth": COMPILED_DEPTH,
        "runtime_seconds": result["runtime"],
        "success": result["success"],
        "message": result["message"],
    }

    rows.append(row)

    print(f"Ideal ratio: {exact_mean / optimum:.6f}")
    print(f"Noisy ratio: {noisy_ratio:.6f}")
    print(f"Noisy P(opt): {validation['popt']:.6f}")
    print(f"Noisy CVaR: {validation['cvar']:.6f}")
    print(f"Noise validation std: {validation['std']:.6f}")
    print(f"Improvement from initial: {improvement:+.6f}")
    print(f"Evaluations: {result['evaluations']}")
    print(f"Optimizer success: {result['success']}")


OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(
        file, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved: {OUTPUT}")
print("QAOA four-optimizer noisy pilot completed!")
