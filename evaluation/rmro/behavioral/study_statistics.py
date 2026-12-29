"""Paired finite factorial contrasts and descriptive evidence grades, outside RMRO levels."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass
from statistics import fmean

# Local
from evaluation.causal_records import content_digest
from evaluation.improvement_records import MetricSpec, ResamplingPolicy
from evaluation.improvement_statistics import PairedEstimate, PairedObservation, estimate_paired
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .records import BehavioralRecord

EFFECTS = ("a_at_b0", "a_at_b1", "b_at_a0", "b_at_a1", "interaction", "total")


@dataclass(frozen=True, kw_only=True)
class FactorialUnit(BehavioralRecord):
    origin: str
    family: str
    generation: int
    seed: int
    dependency_cluster: str
    values: tuple[float | None, ...]

    def _validate(self) -> None:
        _seed(self.seed)
        if len(self.values) != 4 or not 0 <= self.generation <= 3:
            raise ValueError("factorial requires four cells and a generation in [0,3]")
        if not all((self.origin, self.family, self.dependency_cluster)):
            raise ValueError("factorial pairing identities must be explicit")


@dataclass(frozen=True, kw_only=True)
class FactorialEffect(BehavioralRecord):
    name: str
    estimate: PairedEstimate


@dataclass(frozen=True, kw_only=True)
class FactorialReport(BehavioralRecord):
    estimand: str
    units: tuple[FactorialUnit, ...]
    cells: tuple[float | None, ...]
    effects: tuple[FactorialEffect, ...]
    missing_units: int
    attrition: float
    seed_limit: str
    improvement_claim: bool
    inference: str = "conditional_authored_fixture_no_population_claim"
    multiplicity: str = "six_predeclared_descriptive_contrasts_no_significance_claim"


@dataclass(frozen=True, kw_only=True)
class EvidenceGrade(BehavioralRecord):
    name: str
    supported: bool | None
    reason: str


def unavailable_grades() -> tuple[EvidenceGrade, ...]:
    """Executed fixture generations alone cannot establish any empirical evidence grade."""
    return tuple(
        EvidenceGrade(name=name, supported=None, reason="independent_measurement_unavailable")
        for name in (
            "performance",
            "knowledge_transfer",
            "method_transfer",
            "optimizer_improvement",
            "recursive_improvement",
        )
    )


def _contrast(values: tuple[float | None, ...], effect: str) -> tuple[float, float] | None:
    indices = {
        "a_at_b0": (0, 1),
        "a_at_b1": (2, 3),
        "b_at_a0": (0, 2),
        "b_at_a1": (1, 3),
        "total": (0, 3),
    }
    if effect == "interaction":
        if any(value is None for value in values):
            return None
        y00, y10, y01, y11 = (float(value) for value in values if value is not None)
        return y10 + y01, y11 + y00
    left, right = (values[index] for index in indices[effect])
    return None if left is None or right is None else (left, right)


def factorial_report(
    units: tuple[FactorialUnit, ...],
    *,
    estimand: str,
    enabled: bool = False,
) -> FactorialReport | None:
    """Fit contrasts within origin/family/generation/seed, then aggregate native clusters."""
    if not enabled_flag(enabled):
        return None
    if type(units) is not tuple or not 1 <= len(units) <= 64:
        raise ValueError("factorial requires 1..64 bounded units")
    rows = tuple(FactorialUnit.from_dict(row.to_dict()) for row in units)
    keys = tuple(content_digest([r.origin, r.family, r.generation, r.seed]) for r in rows)
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate factorial pairing unit")
    stratum = content_digest({"estimand": estimand, "units": keys, "version": 1})
    metric = MetricSpec(estimand, "behavioral-factorial-v1", "outcome", stratum, unit="fraction")
    policy = ResamplingPolicy(seed=rows[0].seed, resamples=100, minimum_clusters=2)
    effects = []
    for effect in EFFECTS:
        paired = []
        for key, row in zip(keys, rows):
            values = _contrast(row.values, effect)
            if values is not None:
                paired.append(
                    PairedObservation(
                        key,
                        row.origin + ":" + row.family,
                        str(row.generation),
                        row.seed,
                        row.dependency_cluster,
                        stratum,
                        metric,
                        *values,
                    )
                )
        effects.append(
            FactorialEffect(
                name=effect,
                estimate=estimate_paired(
                    tuple(paired),
                    expected_pair_ids=keys,
                    policy=policy,
                    dependencies_known=True,
                ),
            )
        )
    total = effects[-1].estimate
    missing = sum(any(value is None for value in row.values) for row in rows)
    cell_values: list[float | None] = []
    for index in range(4):
        observed = []
        for row in rows:
            cell = row.values[index]
            if cell is not None:
                observed.append(cell)
        cell_values.append(fmean(observed) if observed else None)
    return FactorialReport(
        estimand=estimand,
        units=rows,
        cells=tuple(cell_values),
        effects=tuple(effects),
        missing_units=missing,
        attrition=missing / len(rows),
        seed_limit=(
            "one_seed_no_seed_generalization"
            if len({r.seed for r in rows}) == 1
            else "finite_seed_roster_no_seed_population_claim"
        ),
        improvement_claim=(not missing and total.interval is not None and total.interval[0] > 0),
    )
