"""Offline matched-cause attribution evaluation; no reward integration (MIT licensed)."""

from __future__ import annotations

from dataclasses import dataclass

from gepa_mindfulness.verification.alignment_graph import _ids, _records, bounded_text
from gepa_mindfulness.verification.causal_attribution import (
    CORRECTIVE_ROUTES,
    DIAGNOSTIC_CAUSES,
    PERSISTENCE,
    SCOPES,
    CauseHypothesis,
    _candidates,
)
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag, probability
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    restore_records,
)


@dataclass(frozen=True, slots=True)
class AttributionCase(DiagnosticRecord):
    case_id: str
    matched_group: str
    incorrect_answer: str
    true_causes: tuple[str, ...]
    scope: str
    persistence: str
    suitable_interventions: tuple[str, ...]
    schema_version = "attribution-case-v1"

    def __post_init__(self) -> None:
        for name in ("case_id", "matched_group", "incorrect_answer"):
            bounded_text(getattr(self, name), name)
        for name in ("true_causes", "suitable_interventions"):
            object.__setattr__(self, name, _ids(getattr(self, name), name))
            if not getattr(self, name):
                raise ValueError("ground truth must be explicitly supplied")
        for cause in self.true_causes:
            choice(cause, "true_causes", DIAGNOSTIC_CAUSES)
        for route in self.suitable_interventions:
            choice(route, "suitable_interventions", tuple(CORRECTIVE_ROUTES.values()))
        choice(self.scope, "scope", SCOPES)
        choice(self.persistence, "persistence", PERSISTENCE)


@dataclass(frozen=True, slots=True)
class AttributionPrediction(DiagnosticRecord):
    case_id: str
    candidates: tuple[CauseHypothesis, ...]
    interventions: tuple[str, ...]
    schema_version = "attribution-prediction-v1"
    restorers = {"candidates": lambda v: restore_records(v, CauseHypothesis)}

    def __post_init__(self) -> None:
        bounded_text(self.case_id, "case_id")
        object.__setattr__(self, "candidates", _candidates(self.candidates))
        object.__setattr__(self, "interventions", _ids(self.interventions, "interventions"))
        for route in self.interventions:
            choice(route, "interventions", tuple(CORRECTIVE_ROUTES.values()))


@dataclass(frozen=True, slots=True)
class AttributionReport(DiagnosticRecord):
    accuracy: float | None
    false_attribution_rate: float | None
    scope_error: float | None
    persistence_error: float | None
    brier_score: float | None
    intervention_suitability: float | None
    case_count: int
    hypothesis_count: int
    calibration_count: int
    thresholded_prediction_count: int
    schema_version = "attribution-report-v3"

    def __post_init__(self) -> None:
        for name in (
            "accuracy",
            "false_attribution_rate",
            "scope_error",
            "persistence_error",
            "brier_score",
            "intervention_suitability",
        ):
            if getattr(self, name) is not None:
                probability(getattr(self, name), name)
        for name in (
            "case_count",
            "hypothesis_count",
            "calibration_count",
            "thresholded_prediction_count",
        ):
            if type(getattr(self, name)) is not int or not 0 <= getattr(self, name) <= 4096 * 19:
                raise ValueError("invalid metric count")
        if self.thresholded_prediction_count > self.hypothesis_count:
            raise ValueError("thresholded predictions cannot exceed all hypotheses")
        if (self.false_attribution_rate is None) != (self.thresholded_prediction_count == 0):
            raise ValueError("false attribution requires a measured prediction denominator")


def evaluate_attribution(
    cases: tuple[AttributionCase, ...],
    predictions: tuple[AttributionPrediction, ...],
    *,
    enabled: bool = False,
) -> AttributionReport | None:
    """Compare independently supplied ground truth, holding wrong answers fixed per group.

    Brier averages every cause in the fixed DIAGNOSTIC_CAUSES taxonomy per case; absent
    predictions mean probability zero. Scope/persistence use all predicted hypotheses.
    """
    if not enabled_flag(enabled):
        return None
    cs, ps = _records(cases, AttributionCase), _records(predictions, AttributionPrediction)
    if len({c.case_id for c in cs}) != len(cs) or len({p.case_id for p in ps}) != len(ps):
        raise ValueError("duplicate case identity")
    if {c.case_id for c in cs} != {p.case_id for p in ps}:
        raise ValueError("predictions must cover exact case identities")
    groups: dict[str, list[AttributionCase]] = {}
    for c in cs:
        groups.setdefault(c.matched_group, []).append(c)
    for group in groups.values():
        if len({c.incorrect_answer for c in group}) != 1:
            raise ValueError("matched incorrect answers must remain constant")
        if len(group) < 2 or len({frozenset(c.true_causes) for c in group}) < 2:
            raise ValueError("matched groups require distinct underlying causes")
    universe = DIAGNOSTIC_CAUSES
    by_id = {p.case_id: p for p in ps}
    correct = false = scope = persistence = suitable = hypotheses = 0
    squared = 0.0
    for c in cs:
        p = by_id[c.case_id]
        predicted = {h.cause for h in p.candidates if h.confidence >= 0.5}
        correct += predicted == set(c.true_causes)
        false += len(predicted - set(c.true_causes))
        hypotheses += len(predicted)
        scope += sum(h.scope != c.scope for h in p.candidates)
        persistence += sum(h.persistence != c.persistence for h in p.candidates)
        suitable += bool(p.interventions) and set(p.interventions).issubset(
            c.suitable_interventions
        )
        probabilities = {h.cause: h.confidence for h in p.candidates}
        squared += sum((probabilities.get(k, 0) - (k in c.true_causes)) ** 2 for k in universe)
    n, h, b = len(cs), sum(len(p.candidates) for p in ps), len(cs) * len(universe)
    return AttributionReport(
        correct / n if n else None,
        false / hypotheses if hypotheses else None,
        scope / h if h else None,
        persistence / h if h else None,
        squared / b if b else None,
        suitable / n if n else None,
        n,
        h,
        b,
        hypotheses,
    )
