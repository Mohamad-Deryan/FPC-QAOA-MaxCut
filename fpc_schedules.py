
# CSC689 — FPC-QAOA Scheduling Functions
#
# Research basis:
# Saavedra-Pino et al. (2026)
# Quantum approximate optimization algorithm
# with fixed number of parameters
#
# Interpolation: SciPy PchipInterpolator
# Implementation: CSC689 research project

import numpy as np

from scipy.interpolate import PchipInterpolator


def build_fpc_schedules(params):
    """
    Construct the three FPC-QAOA scheduling functions.

    m internal parameters per schedule.
    Total trainable parameters = 3m.
    """

    params = np.asarray(params, dtype=float)

    if (
        params.ndim != 1
        or params.size == 0
        or params.size % 3 != 0
        or not np.all(np.isfinite(params))
    ):
        raise ValueError(
            "Expected a finite parameter vector of length 3m."
        )

    m = params.size // 3

    # Equal-spaced normalized control-point times
    times = np.linspace(0.0, 1.0, m + 2)

    # Separate parameters for three schedules
    control_1 = params[:m]
    control_2 = params[m:2*m]
    control_3 = params[2*m:]

    # Boundary conditions specified in FPC-QAOA
    values_1 = np.concatenate([
        [1.0], control_1, [0.0]
    ])

    values_2 = np.concatenate([
        [0.0], control_2, [1.0]
    ])

    values_3 = np.concatenate([
        [0.0], control_3, [0.0]
    ])

    # Shape-preserving cubic Hermite interpolation
    F1 = PchipInterpolator(times, values_1, extrapolate=False)
    F2 = PchipInterpolator(times, values_2, extrapolate=False)
    F3 = PchipInterpolator(times, values_3, extrapolate=False)

    return F1, F2, F3


if __name__ == "__main__":

    print("========== FPC-QAOA SCHEDULE VALIDATION ==========")

    # One internal control value for each schedule
    params = np.array([0.7, 0.4, 0.5])

    F1, F2, F3 = build_fpc_schedules(params)

    # Verify all six required endpoint conditions
    assert np.isclose(F1(0), 1)
    assert np.isclose(F1(1), 0)

    assert np.isclose(F2(0), 0)
    assert np.isclose(F2(1), 1)

    assert np.isclose(F3(0), 0)
    assert np.isclose(F3(1), 0)

    print("Boundary conditions: PASSED")
    print(f"Trainable parameters: {len(params)}")

    for N in [3, 5, 10]:

        # Normalized midpoint of each Trotter step
        midpoints = (np.arange(N) + 0.5) / N

        schedule_values = np.column_stack([
            F1(midpoints),
            F2(midpoints),
            F3(midpoints)
        ])

        assert schedule_values.shape == (N, 3)
        assert np.all(np.isfinite(schedule_values))

        print(f"\nTrotter steps N = {N}")
        print(f"Trainable parameters = {len(params)}")

        print("Midpoint schedule values:")
        print(np.round(schedule_values, 4))

    # Check that multiple control points are supported
    params_m2 = np.array([
        0.8, 0.3,
        0.25, 0.7,
        0.4, 0.6
    ])

    schedules_m2 = build_fpc_schedules(params_m2)

    assert len(params_m2) == 6
    assert all(
        np.isfinite(float(F(0.5)))
        for F in schedules_m2
    )

    print("\nSix-parameter schedule test: PASSED")
    print("FPC-QAOA schedule validation passed!")
