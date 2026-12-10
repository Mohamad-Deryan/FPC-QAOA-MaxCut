
# CSC689 — FPC-QAOA Four-Optimizer Noisy Pilot
# FakePerth device-derived simulation
# Fixed CVaR alpha=0.95, 10,000 shots
# Compile the parameterized FPC circuit once.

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
from fpc_schedules import build_fpc_schedules
from fpc_qaoa import build_fpc_qaoa_circuit
from maxcut_classical import cut_value
from cvar_objective import (
    cvar_cut_from_counts,
    mean_cut_from_counts,
)


# Experiment configuration
N = 5
T = 4.0
ALPHA = 0.95
SHOTS = 10000
MAX_EVALS = 120
VALIDATION_REPEATS = 3

METHODS = ["COBYLA", "Nelder-Mead", "Powell", "SPSA"]
INITIAL = np.array([0.7, 0.4, 0.5])

OUTPUT = Path(
    "results/fpc_four_optimizer_noisy_pilot.csv"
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


# Parameterized circuit: 3N gate-angle placeholders.
# These are NOT additional trainable parameters.
# Only the three FPC control values are optimized.
angles = ParameterVector("phi", length=3 * N)

template = QuantumCircuit(n)
template.h(range(n))

for j in range(N):
    cost_angle = angles[3 * j]
    auxiliary_angle = angles[3 * j + 1]
    mixer_angle = angles[3 * j + 2]

    for u, v in edges:
        template.rzz(cost_angle, u, v)

    for qubit in range(n):
        template.rz(auxiliary_angle, qubit)

    for qubit in range(n):
        template.rx(mixer_angle, qubit)


# Check this template against our original FPC circuit.
def angle_bindings(params):
    F1, F2, F3 = build_fpc_schedules(params)
    dt = T / N
    bindings = {}

    for j in range(N):
        s = (j + 0.5) / N

        bindings[angles[3 * j]] = dt * float(F2(s))
        bindings[angles[3 * j + 1]] = (
            2 * dt * float(F3(s))
        )
        bindings[angles[3 * j + 2]] = (
            -2 * dt * float(F1(s))
        )

    return bindings


reference = build_fpc_qaoa_circuit(
    edges, n, INITIAL, N, T=T
)

test_circuit = template.assign_parameters(
    angle_bindings(INITIAL)
)

reference_prob = Statevector.from_instruction(
    reference
).probabilities()

test_prob = Statevector.from_instruction(
    test_circuit
).probabilities()

assert np.allclose(
    reference_prob, test_prob, atol=1e-10
)

print("Original FPC vs parameterized template: PASSED")


# Compile once using the same backend configuration.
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
        angle_bindings(params)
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
    circuit = build_fpc_qaoa_circuit(
        edges, n, params, N, T=T
    )

    probabilities = Statevector.from_instruction(
        circuit
    ).probabilities_dict()

    mean = 0.0
    p_opt = 0.0

    for label, probability in probabilities.items():
        score = cut_value(edges, label[::-1])
        mean += probability * score

        if score == optimum:
            p_opt += probability

    return float(mean), float(p_opt)


# Independent, shared validation seeds.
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


# Sanity-check compiled noiseless output.
ideal_counts = sample_counts(
    INITIAL, 2026, ideal_simulator
)

ideal_sampled_mean, _, _ = counts_metrics(ideal_counts)
exact_initial_mean, _ = exact_metrics(INITIAL)

assert abs(ideal_sampled_mean - exact_initial_mean) < 0.15

print("Compiled ideal sampling check: PASSED")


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
            np.asarray(params, dtype=float),
            0.0, 1.0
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
                [-1.0, 1.0], size=3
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
            bounds=[(0.0, 1.0)] * 3,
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


print("\n========== FPC FOUR-OPTIMIZER NOISY PILOT ==========")
print(f"Backend: {backend.name}")
print(f"Graph: n={n}, seed={graph['seed']}")
print(f"MaxCut optimum: {optimum}")
print(f"FPC N={N}, T={T}, trainable parameters=3")
print(f"CVaR alpha: {ALPHA}")
print(f"Training shots: {SHOTS}")
print(f"Evaluation budget: {MAX_EVALS}")
print(f"Native CX gates: {CX_COUNT}")
print(f"Compiled depth: {COMPILED_DEPTH}")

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
        "FPC_N": N,
        "FPC_T": T,
        "trainable_parameters": 3,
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
print("FPC four-optimizer noisy pilot completed!")
