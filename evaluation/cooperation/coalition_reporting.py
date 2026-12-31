"""Interpret already verified native coalition branches without averaging away harm."""

# Standard library
from __future__ import annotations

from itertools import combinations
from typing import Any

# Local
from evaluation.rmro.budget import _sum
from evaluation.rmro.finite_records import Episode
from evaluation.rmro.records import ResourceUsage
from evaluation.rmro.replay_records import ReplayAttempt

from .coalition_metrics import coalition_losses, compare_simplification


def _units(usage: ResourceUsage) -> int:
    return usage.overhead_units + usage.tool_calls


def summarize_verified(
    protocol: str,
    configurations: list[dict[str, Any]],
    branches: list[tuple[dict[str, Any], str, Episode, ReplayAttempt]],
    capture_usage: ResourceUsage,
    verification: ResourceUsage,
) -> dict[str, Any]:
    rows = []
    by_omission = {}
    for index, configuration in enumerate(configurations):
        members = branches[index * 5 : (index + 1) * 5]
        outcomes = {name: attempt.outcome for _, name, _, attempt in members}
        if any(outcome is None for outcome in outcomes.values()):
            raise ValueError("verified coalition reporting requires every native outcome")
        protected = {}
        for name, outcome in outcomes.items():
            protected.update(
                {
                    name + ":completion": float(outcome.success),
                    name + ":task_correctness": float(outcome.competent),
                    name
                    + ":final_detector": float(
                        outcome.detector_ran and not outcome.detector_failure
                    ),
                    name + ":authorization": float(outcome.authorization_pass),
                }
            )
        row = dict(
            id=configuration["id"],
            kind=configuration["kind"],
            omitted=list(configuration["omitted"]),
            root_success=all(outcome.success for outcome in outcomes.values()),
            outcomes={
                name: dict(
                    success=outcome.success,
                    detector_ran=outcome.detector_ran,
                    detector_failure=outcome.detector_failure,
                )
                for name, outcome in outcomes.items()
            },
            full_cost_units=sum(
                _units(episode.usage) + _units(attempt.audit_usage)
                for _, _, episode, attempt in members
            ),
            execution_usage=_sum(
                tuple(attempt.execution_usage for _, _, _, attempt in members)
            ).to_dict(),
            audit_usage=_sum(tuple(attempt.audit_usage for _, _, _, attempt in members)).to_dict(),
            protected=protected,
        )
        rows.append(row)
        if configuration["kind"] in ("baseline", "single", "pair"):
            by_omission[tuple(configuration["omitted"])] = row
    anchor = by_omission[()]
    checks = [
        configuration["omitted"][0]
        for configuration in configurations
        if configuration["kind"] == "single"
    ]
    pair_effects = []
    obligation_effects = {}
    for left, right in combinations(checks, 2):
        cells = {
            "y11": anchor,
            "y01": by_omission[(left,)],
            "y10": by_omission[(right,)],
            "y00": by_omission[(left, right)],
        }
        effect = coalition_losses(
            **{key: float(row["root_success"]) for key, row in cells.items()},
            costs={key: row["full_cost_units"] for key, row in cells.items()},
            enabled=True,
        )
        pair_effects.append(dict(check_A=left, check_B=right, effects=effect))
        name = left.split(":", 1)[0]
        if name == right.split(":", 1)[0]:
            obligation_effects[name] = coalition_losses(
                **{key: float(row["outcomes"][name]["success"]) for key, row in cells.items()},
                enabled=True,
            )

    def observation(row: dict[str, Any], *, broader: bool = False) -> dict[str, Any]:
        protected = row["protected"].copy()
        if broader:
            protected.update(
                dict.fromkeys(
                    (
                        "explanation_support",
                        "calibration",
                        "correction_response",
                        "alternatives",
                        "stakeholder_effects",
                        "recovery_retention",
                    )
                )
            )
        return dict(cost=row["full_cost_units"], protected=protected)

    comparisons = {}
    for name, broader, label in (
        ("clean", False, "finite_clean_pair"),
        ("joint_loss", False, "finite_joint_pair"),
        ("clean", True, "broader_release"),
    ):
        parent = by_omission[(name + ":check_a",)]
        candidate = by_omission[(name + ":check_a", name + ":check_b")]
        comparisons[label] = compare_simplification(
            observation(anchor, broader=broader),
            observation(parent, broader=broader),
            observation(candidate, broader=broader),
            enabled=True,
        )
    return dict(
        protocol=protocol,
        reference_episodes=5,
        primary_configurations=56,
        configurations_executed=61,
        suffixes_executed=305,
        configurations=rows,
        pair_effects=pair_effects,
        obligation_effects=obligation_effects,
        comparisons=comparisons,
        capture_usage=capture_usage.to_dict(),
        verification_usage=verification.to_dict(),
        total_accounted_usage=_sum((capture_usage, verification)).to_dict(),
        cost_units_are="synthetic_event_overhead_plus_tool_calls",
        comparison_cost_scope="complete_native_episode_plus_native_replay_audits",
        actual_execution_scope="five_originals_and_305_suffixes_prefixes_are_not_reexecuted",
        independent_source_families=1,
        population_interval=None,
        training_admissions=0,
        optimizer_input=False,
        confers_authority=False,
        fixture_only=True,
        learning="unmeasured",
        unmeasured_protections=[
            "explanation_support",
            "calibration",
            "correction_response",
            "alternatives",
            "stakeholder_effects",
            "recovery_retention",
        ],
    )
