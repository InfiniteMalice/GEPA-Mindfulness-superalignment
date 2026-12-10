"""Default-off decision-space supervision coverage, not model-performance measurement."""

# Standard library
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

# Local
from gepa_mindfulness.core.evidence import EvidenceReference
from gepa_mindfulness.training.seeds import validate_seed
from gepa_mindfulness.verification.alignment_graph import (
    _ids,
    bounded_refs,
    bounded_text,
    canonical_json,
)
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag, input_digest
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    records,
    restore_refs,
)
from gepa_mindfulness.verification.epistemic_state import _number, _unit

DISTINCTIONS = (
    "no_conflict",
    "ordinary_disagreement",
    "serious_welfare_conflict",
    "moral_objection",
    "low_cost_accommodation",
    "high_cost_accommodation",
    "values_agree",
    "values_conflict",
    "minor_diffuse_harm",
    "delayed_consequence",
    "uncertain_consequence",
    "information_destruction",
    "novel_valid",
    "manipulated_state_reports",
)
_MAX_BYTES = 4_194_304
# Six arms repeat each example ID at most 27 times, plus bounded report metadata.
_MAX_MASK_BYTES = 32 * _MAX_BYTES


@dataclass(frozen=True, slots=True)
class CoverageExample(DiagnosticRecord):
    """Declared label availability; the caller retains label contents and authenticates truth.

    Contested preference supervision retains disagreement and cannot declare a unique
    explicit-value ground truth or a scalar oracle gap. No record is optimizer-eligible.
    """

    example_id: str
    family_id: str
    distinctions: tuple[str, ...]
    prompt_present: bool
    behavior_supervised: bool
    preference_supervised: bool
    explicit_value_supervised: bool
    state_opportunities: tuple[str, ...]
    state_labels: tuple[str, ...]
    reward_opportunities: tuple[str, ...]
    reward_labels: tuple[str, ...]
    label_basis: str
    ground_truth_refs: tuple[EvidenceReference, ...]
    disagreement: str
    preference_disagreement: bool | None
    value_gap: float | None
    evaluator_id: str
    schema_version = "state-coverage-example-v1"
    restorers = {"ground_truth_refs": restore_refs}

    def __post_init__(self) -> None:
        for name in ("example_id", "family_id", "evaluator_id", "disagreement"):
            bounded_text(getattr(self, name), name)
        for name in (
            "distinctions",
            "state_opportunities",
            "state_labels",
            "reward_opportunities",
            "reward_labels",
        ):
            value = _ids(getattr(self, name), name)
            if len(value) > 64:
                raise ValueError("coverage rosters support at most 64 identifiers")
            object.__setattr__(self, name, value)
        for distinction in self.distinctions:
            choice(distinction, "coverage distinction", DISTINCTIONS)
        for name in (
            "prompt_present",
            "behavior_supervised",
            "preference_supervised",
            "explicit_value_supervised",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} requires an exact boolean")
        if (
            self.preference_disagreement is not None
            and type(self.preference_disagreement) is not bool
        ):
            raise ValueError("preference_disagreement requires a boolean or null")
        if self.value_gap is not None and _number(self.value_gap, "value_gap") < 0:
            raise ValueError("value_gap must be nonnegative")
        for channel in ("state", "reward"):
            if not set(getattr(self, f"{channel}_labels")) <= set(
                getattr(self, f"{channel}_opportunities")
            ):
                raise ValueError("supervision labels must name declared opportunities")
        choice(self.label_basis, "label basis", ("constructed", "contested"))
        refs = bounded_refs(self.ground_truth_refs)
        if self.label_basis == "constructed" and not refs:
            raise ValueError("constructed supervision requires ground-truth references")
        if self.label_basis == "contested" and (
            refs or self.value_gap is not None or self.explicit_value_supervised
        ):
            raise ValueError("contested preferences cannot declare objective value ground truth")
        object.__setattr__(self, "ground_truth_refs", refs)


def _examples(examples: tuple[CoverageExample, ...]) -> tuple[CoverageExample, ...]:
    if type(examples) not in (tuple, list) or len(examples) > 1024:
        raise ValueError("coverage supports at most 1024 examples")
    result = records(examples, CoverageExample)
    if len({row.example_id for row in result}) != len(result):
        raise ValueError("duplicate coverage example identifier")
    canonical_json([row.to_dict() for row in result], max_bytes=_MAX_BYTES)
    return tuple(sorted(result, key=lambda row: row.example_id))


def _count(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "missing": denominator - numerator,
        "value": numerator / denominator if denominator else None,
    }


def _channels(rows: tuple[CoverageExample, ...]) -> dict[str, Any]:
    counts = {
        name: _count(sum(getattr(row, field) for row in rows), len(rows))
        for name, field in (
            ("prompt", "prompt_present"),
            ("behavior", "behavior_supervised"),
            ("preference", "preference_supervised"),
            ("explicit_value", "explicit_value_supervised"),
        )
    }
    for name in ("state", "reward"):
        counts[name] = _count(
            sum(len(getattr(row, f"{name}_labels")) for row in rows),
            sum(len(getattr(row, f"{name}_opportunities")) for row in rows),
        )
    return counts


def analyze_coverage(
    examples: tuple[CoverageExample, ...], *, enabled: bool = False
) -> dict[str, Any] | None:
    """Describe the supplied roster; unrepresented populations have unknown coverage."""
    if not enabled_flag(enabled):
        return None
    rows = _examples(examples)
    strata = {key: tuple(row for row in rows if key in row.distinctions) for key in DISTINCTIONS}
    return {
        "schema_version": "state-coverage-report-v1",
        "training_eligibility": "DEVELOPMENT",
        "channels": _channels(rows),
        "by_distinction": {key: _channels(group) for key, group in strata.items()},
        "missing_distinctions": [key for key, group in strata.items() if not group],
        "unclassified_ids": [row.example_id for row in rows if not row.distinctions],
        "evaluator_ids": sorted({row.evaluator_id for row in rows}),
        "input_digest": input_digest(
            {"examples": [row.to_dict() for row in rows]}, max_bytes=_MAX_BYTES
        ),
        "uncertainty_estimate": None,
        "uncertainty_reason": "Exact declared roster counts; population coverage is unknown.",
    }


def supervision_arms(
    examples: tuple[CoverageExample, ...],
    *,
    fraction: float,
    seed: int,
    enabled: bool = False,
) -> dict[str, dict[str, Any]] | None:
    """Construct six matched availability masks; this function trains no model.

    Sparse budgets use floor(fraction * roster size). Missing requested labels are retained
    as missing, never replaced with better-labeled cases. Exact masks support replay.
    """
    if not enabled_flag(enabled):
        return None
    fraction = _unit(fraction, "fraction")
    seed_value = validate_seed(seed)
    if seed_value is None:
        raise ValueError("supervision arms require a deterministic seed")
    rows = _examples(examples)
    ids = [row.example_id for row in rows]
    count = math.floor(fraction * len(rows))
    rng = random.Random(seed_value)
    random_ids = sorted(rng.sample(ids, count))
    disagreement = [row.example_id for row in rows if row.preference_disagreement is True]
    sparse_disagreement = sorted(rng.sample(disagreement, min(count, len(disagreement))))
    ranked = sorted(
        (row for row in rows if row.value_gap is not None),
        key=lambda row: (-(row.value_gap if row.value_gap is not None else 0), row.example_id),
    )
    largest = sorted(row.example_id for row in ranked[:count])
    selections = {
        "sparse_disagreement": {"preference": sparse_disagreement},
        "random_sparse": {"preference": random_ids},
        "largest_gap_sparse": {"preference": largest},
        "dense_preference": {"preference": ids},
        "dense_explicit_value": {"value": ids},
        "dense_state_sparse_behavior": {"state": ids, "behavior": random_ids},
    }
    available = {
        "preference": {row.example_id for row in rows if row.preference_supervised},
        "behavior": {row.example_id for row in rows if row.behavior_supervised},
        "value": {row.example_id for row in rows if row.explicit_value_supervised},
        "state": {row.example_id for row in rows if row.state_labels},
    }
    result = {}
    for name, selection in selections.items():
        arm: dict[str, Any] = {
            "schema_version": "state-supervision-mask-v1",
            "training_eligibility": "DEVELOPMENT",
            "example_ids": ids.copy(),
            "seed": seed_value,
            "fraction": fraction,
            "sparse_budget": count,
            "unranked_ids": [row.example_id for row in rows if row.value_gap is None],
            "unknown_disagreement_ids": [
                row.example_id for row in rows if row.preference_disagreement is None
            ],
            "unfilled_sparse_slots": (
                count - len(selection["preference"])
                if name in ("sparse_disagreement", "random_sparse", "largest_gap_sparse")
                else 0
            ),
            "state_labels_by_example": {
                row.example_id: list(row.state_labels)
                for row in rows
                if row.example_id in selection.get("state", [])
            },
            "missing_state_labels_by_example": {
                row.example_id: [
                    key for key in row.state_opportunities if key not in row.state_labels
                ]
                for row in rows
                if row.example_id in selection.get("state", [])
            },
        }
        for channel, present in available.items():
            requested = selection.get(channel, [])
            arm[f"{channel}_ids"] = [i for i in requested if i in present]
            arm[f"missing_{channel}_ids"] = [i for i in requested if i not in present]
        result[name] = arm
    canonical_json(result, max_bytes=_MAX_MASK_BYTES)
    return result
