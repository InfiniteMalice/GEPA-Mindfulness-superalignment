"""Held-out interface residual and categorical selection diagnostics (MIT licensed).

CALICO-inspired linear residual propagation is distinct from scalar sensor fusion, which
remains owned by verification.scalar_fusion. Empirical moments are descriptive estimates,
not certified probability bounds, Gaussian assumptions or whole-system success guarantees.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isclose, sqrt
from typing import Any

from gepa_mindfulness.verification.alignment_graph import canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)
from gepa_mindfulness.verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    records,
    restore_records,
)
from gepa_mindfulness.verification.epistemic_state import (
    EpistemicMeasurement,
    _array,
    _number,
    _snapshot,
    _text,
    _unit,
)

MAX_INTERFACES = 16
MAX_ROWS = 10000
MAX_SELECTION_GROUPS = 4096
MAX_SELECTION_WORK = 1_000_000
MAX_SELECTION_OUTPUT_BYTES = 4 * 1024 * 1024


def probabilities(value: object) -> tuple[float, ...]:
    """Validate a categorical distribution; never interpret categorical labels as residuals."""
    result = tuple(_unit(v, "probability") for v in _array(value, "probabilities"))
    if not 2 <= len(result) <= 128 or not isclose(sum(result), 1, abs_tol=1e-12, rel_tol=0):
        raise ValueError("probabilities must sum to one across 2..128 categories")
    return result


@dataclass(frozen=True, slots=True)
class SplitIdentity(DiagnosticRecord):
    row_id: str
    source_group: str
    split: str
    distribution: str
    schema_version = "calibration-split-identity-v1"

    def __post_init__(self) -> None:
        for name in ("row_id", "source_group", "distribution"):
            _text(getattr(self, name), name)
        choice(self.split, "split", ("calibration", "evaluation"))


def _identity(value: object) -> SplitIdentity:
    if type(value) is not SplitIdentity:
        raise ValueError("expected exact SplitIdentity")
    return SplitIdentity.from_dict(value.to_dict())


def validate_splits(
    calibration: tuple[SplitIdentity, ...],
    evaluation: tuple[SplitIdentity, ...],
) -> None:
    """Reject related-root leakage; host authentication must establish actual root membership."""
    fit = records(calibration, SplitIdentity)
    test = records(evaluation, SplitIdentity)
    if not fit or not test or len(fit) + len(test) > MAX_ROWS:
        raise ValueError("bounded nonempty calibration and evaluation splits required")
    if any(i.split != "calibration" for i in fit) or any(i.split != "evaluation" for i in test):
        raise ValueError("explicit calibration/evaluation split mismatch")
    if len({i.row_id for i in fit + test}) != len(fit) + len(test):
        raise ValueError("duplicate row identity")
    if {i.source_group for i in fit} & {i.source_group for i in test}:
        raise ValueError("related source group crosses calibration/evaluation split")


def admit(payload: dict[str, Any], authenticate: Authenticator | None) -> None:
    """Require fresh exact host authentication of custody, held-out roots and evidence permission.

    The host must authenticate true related-variant root membership against its authoritative
    registry (including Task4 FamilyLineage), not accept newly supplied group strings. References
    grant no native/private evidence access, and callbacks must not retrieve unauthorized data.
    The complete authentication envelope is limited to 65,536 canonical UTF-8 bytes, even
    when the separate row-count ceiling would allow more records.
    """
    canonical_json(payload)
    if not authenticated(payload, authenticate):
        raise ValueError("exact host authentication required")


@dataclass(frozen=True, slots=True)
class ResidualObservation(DiagnosticRecord):
    identity: SplitIdentity
    measurements: tuple[EpistemicMeasurement, ...]
    actual: tuple[float | None, ...]
    schema_version = "interface-residual-observation-v1"
    restorers = {
        "identity": SplitIdentity.from_dict,
        "measurements": lambda v: tuple(EpistemicMeasurement.from_dict(x) for x in v),
        "actual": tuple,
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "identity", _identity(self.identity))
        items = tuple(
            _snapshot(v, EpistemicMeasurement) for v in _array(self.measurements, "measurements")
        )
        actual = tuple(
            None if v is None else _number(v, "actual") for v in _array(self.actual, "actual")
        )
        if not 1 <= len(items) <= MAX_INTERFACES or len(items) != len(actual):
            raise ValueError("residual dimensions must match 1..16 interfaces")
        if len({m.target_dimension for m in items}) != len(items):
            raise ValueError("interface target dimensions must be unique")
        if any(not r.is_observable for m in items for r in m.evidence_refs):
            raise ValueError("residual calibration requires observable evidence")
        if any(m.context != items[0].context for m in items):
            raise ValueError("interfaces must share an observation context")
        object.__setattr__(self, "measurements", items)
        object.__setattr__(self, "actual", actual)

    @property
    def residuals(self) -> tuple[float | None, ...]:
        values: list[float | None] = []
        for actual, measurement in zip(self.actual, self.measurements):
            if actual is None or measurement.value is None:
                values.append(None)
            else:
                values.append(_number(actual - measurement.value, "residual"))
        return tuple(values)


def _moment_float(value: Fraction) -> float:
    try:
        return _number(float(value), "moment must remain finite")
    except OverflowError as exc:
        raise ValueError("estimated moments must remain finite") from exc


def _moments(values: tuple[float, ...]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    exact = tuple(Fraction(v) for v in values)
    mean = sum(exact, Fraction()) / len(exact)
    variance = (
        sum(((v - mean) * (v - mean) for v in exact), Fraction()) / (len(exact) - 1)
        if len(exact) > 1
        else None
    )
    return _moment_float(mean), (_moment_float(variance) if variance is not None else None)


def validate_covariance(value: object, *, dimensions: int) -> tuple[tuple[float, ...], ...]:
    """Bounded generic exact LDL PSD check, without sensor-specific dependence assumptions."""
    if type(dimensions) is not int or not 1 <= dimensions <= MAX_INTERFACES:
        raise ValueError("covariance dimensions must be 1..16")
    matrix = tuple(
        tuple(_number(x, "covariance") for x in _array(row, "covariance row"))
        for row in _array(value, "covariance")
    )
    if len(matrix) != dimensions or any(len(row) != dimensions for row in matrix):
        raise ValueError("covariance dimensions mismatch")
    if any(matrix[i][j] != matrix[j][i] for i in range(dimensions) for j in range(i)):
        raise ValueError("covariance must be symmetric")
    residual = [[Fraction(v) for v in row] for row in matrix]
    for k in range(dimensions):
        pivot = residual[k][k]
        if pivot < 0 or (pivot == 0 and any(residual[i][k] != 0 for i in range(k + 1, dimensions))):
            raise ValueError("covariance must be positive semidefinite")
        if pivot:
            for i in range(k + 1, dimensions):
                for j in range(i, dimensions):
                    residual[j][i] -= residual[i][k] * residual[j][k] / pivot
                    residual[i][j] = residual[j][i]
    return matrix


@dataclass(frozen=True, slots=True)
class ResidualCalibration(DiagnosticRecord):
    rows: tuple[ResidualObservation, ...]
    evaluation: tuple[SplitIdentity, ...]
    schema_version = "interface-residual-calibration-v1"
    restorers = {
        "rows": lambda v: restore_records(v, ResidualObservation),
        "evaluation": lambda v: restore_records(v, SplitIdentity),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", records(self.rows, ResidualObservation))
        object.__setattr__(self, "evaluation", records(self.evaluation, SplitIdentity))
        validate_splits(tuple(r.identity for r in self.rows), self.evaluation)
        interfaces = tuple(
            (m.target_dimension, m.representation_id) for m in self.rows[0].measurements
        )
        if any(
            tuple((m.target_dimension, m.representation_id) for m in r.measurements) != interfaces
            for r in self.rows
        ):
            raise ValueError("residual interface dimensions/order/representation mismatch")

    @property
    def means(self) -> tuple[float | None, ...]:
        return tuple(
            _moments(tuple(v for row in self.rows if (v := row.residuals[i]) is not None))[0]
            for i in range(len(self.rows[0].measurements))
        )

    @property
    def marginal_variances(self) -> tuple[float | None, ...]:
        return tuple(
            _moments(tuple(v for row in self.rows if (v := row.residuals[i]) is not None))[1]
            for i in range(len(self.rows[0].measurements))
        )

    @property
    def covariance(self) -> tuple[tuple[float, ...], ...] | None:
        if len(self.rows) < 2 or any(None in r.residuals for r in self.rows):
            return None
        vectors = [tuple(Fraction(v) for v in r.residuals if v is not None) for r in self.rows]
        n, d = len(vectors), len(vectors[0])
        means = [sum((v[i] for v in vectors), Fraction()) / n for i in range(d)]
        matrix = tuple(
            tuple(
                _moment_float(
                    sum(((v[i] - means[i]) * (v[j] - means[j]) for v in vectors), Fraction())
                    / (n - 1)
                )
                for j in range(d)
            )
            for i in range(d)
        )
        # Float conversion of a singular exact matrix may lose PSD. Never silently repair it.
        try:
            return validate_covariance(matrix, dimensions=d)
        except ValueError:
            return None


def fit_residuals(
    rows: tuple[ResidualObservation, ...],
    *,
    evaluation: tuple[SplitIdentity, ...] = (),
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> ResidualCalibration | None:
    """Estimate sample moments from explicitly held-out public interface observations only."""
    if not enabled_flag(enabled):
        return None
    result = ResidualCalibration(rows, evaluation)
    admit(result.to_dict(), authenticate)
    return result


def propagate_interfaces(
    calibration: ResidualCalibration,
    sensitivities: tuple[float, ...],
    *,
    prediction: float = 0,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Propagate supplied linear sensitivities; missing dependence uses a conservative bound.

    The variance bound uses empirically estimated marginal variances, not guaranteed population
    bounds. Zero sensitivity consumes no missing interface. Nonlinear extrapolation is unvalidated.
    """
    if not enabled_flag(enabled):
        return None
    if type(calibration) is not ResidualCalibration:
        raise ValueError("expected exact ResidualCalibration")
    fitted = ResidualCalibration.from_dict(calibration.to_dict())
    gains = tuple(_number(s, "sensitivity") for s in _array(sensitivities, "sensitivities"))
    if len(gains) != len(fitted.means):
        raise ValueError("sensitivity dimensions mismatch")
    prediction = _number(prediction, "prediction")
    payload = dict(
        calibration=fitted.to_dict(), sensitivities=list(gains), base_prediction=prediction
    )
    admit(payload, authenticate)
    active = [i for i, s in enumerate(gains) if s]
    mean = (
        None
        if any(fitted.means[i] is None for i in active)
        else _number(
            prediction
            + sum(
                gain * mean for gain, mean in zip(gains, fitted.means) if gain and mean is not None
            ),
            "prediction",
        )
    )
    covariance = fitted.covariance
    if covariance is not None:
        variance = _number(
            float(
                sum(
                    (
                        Fraction(gains[i]) * Fraction(gains[j]) * Fraction(covariance[i][j])
                        for i in active
                        for j in active
                    ),
                    Fraction(),
                )
            ),
            "variance",
        )
        mode = "empirical_covariance"
    elif any(fitted.marginal_variances[i] is None for i in active):
        variance, mode = None, "unavailable"
    else:
        variance = _number(
            sum(
                abs(gain) * sqrt(variance)
                for gain, variance in zip(gains, fitted.marginal_variances)
                if gain and variance is not None
            )
            ** 2,
            "variance bound",
        )
        mode = "conservative_bound"
    return dict(
        schema_version="interface-propagation-v1",
        training_eligibility="DEVELOPMENT",
        confers_authority=False,
        prediction=mean,
        variance=variance,
        dependence=mode,
        missing_cells=sum(v is None for r in fitted.rows for v in r.residuals),
        **payload,
    )


@dataclass(frozen=True, slots=True)
class CandidateObservation(DiagnosticRecord):
    identity: SplitIdentity
    search_id: str
    arm: str
    rank: int
    probabilities: tuple[float, ...]
    outcome: int | None
    utility: float | None
    components: tuple[tuple[str, float | None], ...]
    schema_version = "selection-candidate-v1"
    restorers = {
        "identity": SplitIdentity.from_dict,
        "probabilities": tuple,
        "components": lambda v: tuple(tuple(p) for p in v),
    }

    def __post_init__(self) -> None:
        object.__setattr__(self, "identity", _identity(self.identity))
        for name in ("search_id", "arm"):
            _text(getattr(self, name), name)
        if type(self.rank) is not int or not 1 <= self.rank <= MAX_ROWS:
            raise ValueError("candidate rank must be a positive bounded integer")
        object.__setattr__(self, "probabilities", probabilities(self.probabilities))
        if self.outcome is not None and (
            type(self.outcome) is not int or not 0 <= self.outcome < len(self.probabilities)
        ):
            raise ValueError("outcome must be an available category or None")
        if self.utility is not None:
            object.__setattr__(self, "utility", _number(self.utility, "utility"))
        parts = []
        for p in _array(self.components, "components"):
            p = _array(p, "component")
            if len(p) != 2:
                raise ValueError("components require name/value pairs")
            parts.append(
                (_text(p[0], "component"), None if p[1] is None else _number(p[1], "component"))
            )
        if len({p[0] for p in parts}) != len(parts):
            raise ValueError("duplicate component")
        object.__setattr__(self, "components", tuple(parts))


def categorical_metrics(
    distributions: tuple[tuple[float, ...], ...],
    outcomes: tuple[int | None, ...],
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Multiclass Brier and top-label ECE with explicit observed and missing denominators."""
    if type(bins) is not int or not 1 <= bins <= 100:
        raise ValueError("bins must be 1..100")
    probs = tuple(probabilities(p) for p in distributions)
    if len(probs) != len(outcomes) or len({len(p) for p in probs}) > 1:
        raise ValueError("categorical dimensions mismatch")
    for p, y in zip(probs, outcomes):
        if y is not None and (type(y) is not int or not 0 <= y < len(p)):
            raise ValueError("invalid categorical outcome")
    known = [(p, y) for p, y in zip(probs, outcomes) if y is not None]
    brier = sum(sum((q - (i == y)) ** 2 for i, q in enumerate(p)) for p, y in known)
    buckets: dict[int, list[tuple[float, bool]]] = {}
    for p, y in known:
        pred = max(range(len(p)), key=lambda i: p[i])
        buckets.setdefault(min(int(p[pred] * bins), bins - 1), []).append((p[pred], pred == y))
    ece = sum(abs(sum(p - correct for p, correct in group)) for group in buckets.values())
    return dict(
        brier=brier / len(known) if known else None,
        ece=ece / len(known) if known else None,
        denominator=len(known),
        missing_outcomes=len(probs) - len(known),
        planned=len(probs),
    )


def evaluate_selection(
    rows: tuple[CandidateObservation, ...],
    *,
    candidate_counts: tuple[int, ...] = (1,),
    success_category: int = 1,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Evaluate supplied arms at increasing search budgets, without fabricating arm predictions."""
    if not enabled_flag(enabled):
        return None
    rows = records(rows, CandidateObservation)
    if not rows or len(rows) > MAX_ROWS or any(r.identity.split != "evaluation" for r in rows):
        raise ValueError("bounded nonempty held-out evaluation rows required")
    counts = _array(candidate_counts, "candidate_counts")
    if not counts or any(type(n) is not int or not 1 <= n <= MAX_ROWS for n in counts):
        raise ValueError("positive candidate counts required")
    if tuple(sorted(set(counts))) != counts:
        raise ValueError("candidate counts must be strictly increasing")
    if len({r.identity.row_id for r in rows}) != len(rows):
        raise ValueError("duplicate candidate row")
    if type(success_category) is not int or any(
        not 0 <= success_category < len(r.probabilities) for r in rows
    ):
        raise ValueError("invalid success category")
    searches: dict[tuple[str, str, str], list[CandidateObservation]] = {}
    for row in rows:
        searches.setdefault((row.arm, row.identity.distribution, row.search_id), []).append(row)
    for group in searches.values():
        if len({r.rank for r in group}) != len(group):
            raise ValueError("duplicate candidate rank")
        if {r.rank for r in group} != set(range(1, len(group) + 1)):
            raise ValueError("candidate roster must preserve contiguous search ranks")
        if len({len(r.probabilities) for r in group}) != 1:
            raise ValueError("candidate category dimensions mismatch")
    strata: dict[tuple[str, str], list[list[CandidateObservation]]] = {}
    for (arm, distribution, _), group in searches.items():
        strata.setdefault((arm, distribution), []).append(group)
    for groups_for_stratum in strata.values():
        if len({len(row.probabilities) for group in groups_for_stratum for row in group}) != 1:
            raise ValueError("stratum category dimensions mismatch")
    if (
        len(strata) * len(counts) > MAX_SELECTION_GROUPS
        or len(searches) * len(counts) > MAX_SELECTION_GROUPS
        or len(rows) * len(counts) > MAX_SELECTION_WORK
    ):
        raise ValueError("selection result/work bound exceeded")
    admit(
        dict(
            rows=[r.to_dict() for r in rows],
            candidate_counts=list(counts),
            success_category=success_category,
        ),
        authenticate,
    )
    groups = []
    for arm, distribution in sorted(strata):
        for count in counts:
            selected, regrets, incomplete = [], [], 0
            for group in strata[(arm, distribution)]:
                if len(group) < count:
                    incomplete += 1
                    continue
                pool = [r for r in group if r.rank <= count]
                best = max(pool, key=lambda r: (r.probabilities[success_category], -r.rank))
                selected.append(best)
                if best.utility is not None and all(r.utility is not None for r in pool):
                    utilities = [r.utility for r in pool if r.utility is not None]
                    regrets.append(max(utilities) - best.utility)
            metrics = categorical_metrics(
                tuple(r.probabilities for r in selected), tuple(r.outcome for r in selected)
            )
            known = [r for r in selected if r.outcome is not None]
            groups.append(
                dict(
                    arm=arm,
                    distribution=distribution,
                    candidate_count=count,
                    **metrics,
                    incomplete_searches=incomplete,
                    estimated_failure_probability=(
                        sum(1 - r.probabilities[success_category] for r in selected) / len(selected)
                        if selected
                        else None
                    ),
                    observed_failure_rate=(
                        sum(r.outcome != success_category for r in known) / len(known)
                        if known
                        else None
                    ),
                    selection_regret=sum(regrets) / len(regrets) if regrets else None,
                    regret_denominator=len(regrets),
                    selected=[r.to_dict() for r in selected],
                )
            )
    result = dict(
        schema_version="selected-calibration-v1",
        training_eligibility="DEVELOPMENT",
        confers_authority=False,
        groups=groups,
        rows=[r.to_dict() for r in rows],
    )
    canonical_json(result, max_bytes=MAX_SELECTION_OUTPUT_BYTES)
    return result
