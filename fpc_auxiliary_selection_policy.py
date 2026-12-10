
"""CSC689 — FPC auxiliary-selection policy, development version 1.

Decision logic only. Optimization and quantum sampling are
performed by separate experimental scripts.

Do not use held-out test results to choose or tune this policy.
"""

from dataclasses import dataclass
from math import hypot, isfinite


BASELINE = "original_uniform_z"

ALLOWED = {
    BASELINE,
    "no_auxiliary",
    "centered_triangle_z",
}

# Provisional development settings
MIN_GAIN = 0.005
CONFIDENCE_Z = 1.96
MAX_2Q_RATIO = 1.05
MAX_DEPTH_RATIO = 1.05
NOISE_DROP_WEIGHT = 0.25
RESOURCE_WEIGHT = 0.02

TOTAL_OBJECTIVE_BUDGET = 120


@dataclass(frozen=True)
class CandidateEvidence:
    name: str
    ideal_ratio: float
    noisy_ratio: float
    noisy_sem: float
    two_qubit_gates: int
    compiled_depth: int
    trainable_parameters: int
    screen_evaluations: int
    screen_shots: int

    def validate(self):
        if self.name not in ALLOWED:
            raise ValueError(
                f"Unexpected candidate: {self.name}"
            )

        for value in (
            self.ideal_ratio,
            self.noisy_ratio,
            self.noisy_sem,
        ):
            if not isfinite(value):
                raise ValueError("Nonfinite metric")

        if not 0 <= self.ideal_ratio <= 1.000001:
            raise ValueError("Invalid ideal ratio")

        if not 0 <= self.noisy_ratio <= 1.000001:
            raise ValueError("Invalid noisy ratio")

        if self.noisy_sem < 0:
            raise ValueError("Invalid uncertainty")

        if (
            self.two_qubit_gates < 0
            or self.compiled_depth < 0
        ):
            raise ValueError("Invalid circuit resources")

        if not 0 <= self.trainable_parameters <= 3:
            raise ValueError(
                "Auxiliary added trainable parameters"
            )

        if (
            self.screen_evaluations < 0
            or self.screen_shots < 0
        ):
            raise ValueError("Invalid screening cost")


def select_auxiliary(
    evidence,
    objective_budget=TOTAL_OBJECTIVE_BUDGET,
):
    """Choose an auxiliary using screening evidence only."""

    evidence = list(evidence)

    names = [item.name for item in evidence]

    if not evidence or len(set(names)) != len(names):
        raise ValueError(
            "Candidates must be distinct and nonempty"
        )

    for item in evidence:
        item.validate()

    by_name = {
        item.name: item
        for item in evidence
    }

    if BASELINE not in by_name:
        raise ValueError(
            "Original FPC baseline is mandatory"
        )

    spent = sum(
        item.screen_evaluations
        for item in evidence
    )

    if (
        objective_budget <= 0
        or spent > objective_budget
    ):
        raise ValueError(
            "Screening exceeds optimization budget"
        )

    baseline = by_name[BASELINE]
    decisions = []

    for item in evidence:
        if item.name == BASELINE:
            continue

        gain = (
            item.noisy_ratio
            - baseline.noisy_ratio
        )

        gain_sem = hypot(
            item.noisy_sem,
            baseline.noisy_sem,
        )

        uncertainty_margin = (
            CONFIDENCE_Z * gain_sem
        )

        required_gain = max(
            MIN_GAIN,
            uncertainty_margin,
        )

        resource_ok = (
            item.two_qubit_gates
            <= MAX_2Q_RATIO
            * baseline.two_qubit_gates
            and item.compiled_depth
            <= MAX_DEPTH_RATIO
            * baseline.compiled_depth
        )

        baseline_drop = (
            baseline.ideal_ratio
            - baseline.noisy_ratio
        )

        candidate_drop = (
            item.ideal_ratio
            - item.noisy_ratio
        )

        extra_noise_drop = max(
            0.0,
            candidate_drop - baseline_drop,
        )

        extra_2q = max(
            0.0,
            (
                item.two_qubit_gates
                - baseline.two_qubit_gates
            ) / max(
                1,
                baseline.two_qubit_gates,
            ),
        )

        score = (
            gain
            - uncertainty_margin
            - NOISE_DROP_WEIGHT
            * extra_noise_drop
            - RESOURCE_WEIGHT
            * extra_2q
        )

        eligible = bool(
            resource_ok
            and gain >= required_gain
            and score > 0
        )

        decisions.append({
            "candidate": item.name,
            "gain": gain,
            "gain_sem": gain_sem,
            "required_gain": required_gain,
            "extra_noise_drop": extra_noise_drop,
            "resource_ok": resource_ok,
            "score": score,
            "eligible": eligible,
        })

    approved = [
        item for item in decisions
        if item["eligible"]
    ]

    if approved:
        winner = max(
            approved,
            key=lambda item: item["score"],
        )["candidate"]
    else:
        winner = BASELINE

    return {
        "selected": winner,
        "screen_evaluations": spent,
        "remaining_evaluations": (
            objective_budget - spent
        ),
        "screen_shots": sum(
            item.screen_shots
            for item in evidence
        ),
        "decisions": decisions,
    }


if __name__ == "__main__":
    print(
        "=== FPC AUXILIARY SELECTION POLICY V1 ==="
    )

    print(
        "Smoke tests using rounded development results."
    )

    def case(
        name,
        ideal,
        noisy,
        gates,
        depth,
        sem=0.0013,
    ):
        return CandidateEvidence(
            name=name,
            ideal_ratio=ideal,
            noisy_ratio=noisy,
            noisy_sem=sem,
            two_qubit_gates=gates,
            compiled_depth=depth,
            trainable_parameters=(
                2 if name == "no_auxiliary" else 3
            ),
            screen_evaluations=15,
            screen_shots=4096,
        )

    fixtures = [
        (
            "n8_seed0_N2",
            [
                case(
                    BASELINE,
                    .672323, .672963, 130, 140
                ),
                case(
                    "no_auxiliary",
                    .769065, .688121, 130, 138
                ),
                case(
                    "centered_triangle_z",
                    .818921, .723073, 130, 140
                ),
            ],
            "centered_triangle_z",
        ),
        (
            "n8_seed2_N2",
            [
                case(
                    BASELINE,
                    .823940, .774495, 63, 75
                ),
                case(
                    "no_auxiliary",
                    .806310, .721588, 144, 161
                ),
                case(
                    "centered_triangle_z",
                    .831566, .778717, 63, 75
                ),
            ],
            BASELINE,
        ),
        (
            "n8_seed3_N2",
            [
                case(
                    BASELINE,
                    .663649, .592242, 140, 141
                ),
                case(
                    "no_auxiliary",
                    .704753, .609105, 140, 140
                ),
                case(
                    "centered_triangle_z",
                    .705595, .611398, 140, 140
                ),
            ],
            "centered_triangle_z",
        ),
    ]

    for graph_id, observations, expected in fixtures:
        outcome = select_auxiliary(observations)

        assert outcome["selected"] == expected
        assert outcome["screen_evaluations"] == 45
        assert outcome["remaining_evaluations"] == 75

        print(
            f"\n{graph_id}: "
            f"selected={outcome['selected']}"
        )

        print(
            f"Screen evaluations: "
            f"{outcome['screen_evaluations']}"
        )

        print(
            f"Remaining evaluations: "
            f"{outcome['remaining_evaluations']}"
        )

        for decision in outcome["decisions"]:
            print(
                f"  {decision['candidate']}: "
                f"gain={decision['gain']:+.6f}, "
                f"score={decision['score']:+.6f}, "
                f"eligible={decision['eligible']}"
            )

    print(
        "\nPolicy budget, fallback, resource "
        "and parameter-count checks: PASSED"
    )

    print(
        "Policy v1 smoke test completed; "
        "not a held-out benchmark."
    )
