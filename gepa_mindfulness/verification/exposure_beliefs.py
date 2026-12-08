"""Exact categorical EXPOSURE-inspired return decomposition under a declared joint law."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import frexp, fsum, isfinite, ldexp, log, prod
from typing import Protocol

from .epistemic_state import _number
from .exposure_records import (
    BeliefMetadata,
    BeliefObservation,
    CategoricalBelief,
    CategoricalCompletion,
    ReturnAtom,
    UncertaintyEstimate,
)
from .metacognitive_records import snapshot, strings, text


class BeliefBackend(Protocol):
    """Distribution-aware interface without a shared Gaussian state or covariance format."""

    @property
    def metadata(self) -> BeliefMetadata:
        """Identify units, policy, model, context and conditioning assumptions."""
        ...

    def estimate(
        self,
        observation: BeliefObservation,
        coalition: tuple[str, ...],
        action_id: str,
        *,
        enabled: bool = False,
    ) -> UncertaintyEstimate | None:
        """Estimate conditional return moments and observation entropy, or report unavailable."""
        ...

    def condition(
        self, observation: BeliefObservation, coalition: tuple[str, ...], *, enabled: bool = False
    ) -> object:
        """Preserve the original representation and return a backend-specific conditional law."""
        ...


class GaussianMixtureBeliefBackend(BeliefBackend, Protocol):
    """Optional numerical-mixture adapter: never silently project away covariance/modes."""

    @property
    def original_mixture(self) -> object:
        """Original numerical mixture with units and full conditioning identity."""
        ...


class EmpiricalBeliefBackend(BeliefBackend, Protocol):
    """Optional empirical joint-sample backend; no product-of-marginals completion."""

    @property
    def joint_samples(self) -> object:
        """Retain weighted joint samples and estimation/sampling provenance."""
        ...


class ParticleBeliefBackend(BeliefBackend, Protocol):
    """Optional weighted-particle backend, preserving particle identities and shared evidence."""

    @property
    def particles(self) -> object:
        """Retain the original weighted particle distribution."""
        ...


class LearnedMaskAwareBeliefBackend(BeliefBackend, Protocol):
    """Optional learned representation: observation entropy is distinct from latent entropy."""

    @property
    def learned_model_version(self) -> str:
        """Identify trained encoder/decoder/return heads and their validation status."""
        ...


def _enabled(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("enabled must be an exact boolean")
    return value


def _inputs(belief: object, observation: object) -> tuple[CategoricalBelief, BeliefObservation]:
    if type(belief) is not CategoricalBelief or type(observation) is not BeliefObservation:
        raise ValueError("enabled diagnostics require exact categorical belief and observation")
    model = snapshot(belief, CategoricalBelief)
    observed = snapshot(observation, BeliefObservation)
    if model.metadata.context != observed.context or set(model.features) != {
        f.feature_id for f in observed.features
    }:
        raise ValueError("belief and observations must share feature and evaluation identity")
    return model, observed


def _coalition(
    model: CategoricalBelief, observed: BeliefObservation, coalition: tuple[str, ...]
) -> tuple[str, ...]:
    chosen = strings(coalition, "coalition", 64)
    available = {f.feature_id for f in observed.features if f.availability == "observed"}
    if not set(chosen) <= available:
        raise ValueError("coalitions can reveal only actually observed features")
    return tuple(f for f in model.features if f in chosen)


def _conditional(
    model: CategoricalBelief, observed: BeliefObservation, coalition: tuple[str, ...]
) -> tuple[tuple[CategoricalCompletion, float], ...]:
    values = {f.feature_id: f.value for f in observed.features}
    indices = tuple((i, values[name]) for i, name in enumerate(model.features) if name in coalition)
    matches = tuple(
        c
        for c in model.completions
        if c.probability > 0 and all(c.values[i] == value for i, value in indices)
    )
    mass = fsum(c.probability for c in matches)
    if mass == 0:
        raise ValueError("conditioning event has zero mass under the declared joint belief")
    return tuple((c, c.probability / mass) for c in matches)


def _weighted_square(value: float, mean: float, *weights: float) -> float:
    """Multiply probability factors and squared deviations without overflowing the square.

    Binary exponents also preserve small joint weights until the deviation is applied.
    A truly nonrepresentable final second moment still fails at ldexp or validation.
    """
    delta = value - mean
    extra_power = 0
    if not isfinite(delta):
        delta = value / 2 - mean / 2
        extra_power = 1
    mantissa, exponent = frexp(delta)
    mantissa *= mantissa
    exponent = 2 * (exponent + extra_power)
    for weight in weights:
        if weight == 0:
            return 0.0
        fraction, power = frexp(weight)
        mantissa *= fraction
        exponent += power
    return ldexp(mantissa, exponent)


def _weighted_variance(rows: tuple[tuple[float, tuple[float, ...]], ...], mean: float) -> float:
    """Shift before centering to retain small spreads near a large common offset.

    Keep probability factors separate for overflow-safe second moments. If subtraction
    across opposite extremes overflows, the original center and scaled square remain valid.
    """
    origin = rows[0][0]
    deltas = tuple(value - origin for value, _ in rows)
    if all(isfinite(value) for value in deltas):
        center = fsum(prod((delta, *weights)) for delta, (_, weights) in zip(deltas, rows))
        return fsum(
            _weighted_square(delta, center, *weights) for delta, (_, weights) in zip(deltas, rows)
        )
    return fsum(_weighted_square(value, mean, *weights) for value, weights in rows)


def _moments(atoms: tuple[ReturnAtom, ...]) -> tuple[float, float]:
    try:
        atoms = tuple(a for a in atoms if a.probability > 0)
        total = fsum(a.probability for a in atoms)
        mean = _number(fsum(a.value * (a.probability / total) for a in atoms), "return mean")
        variance = _weighted_variance(
            tuple((a.value, (a.probability / total,)) for a in atoms), mean
        )
        return mean, _number(variance, "return variance")
    except (OverflowError, ValueError) as error:
        raise ValueError("return moments are not finite under the supplied distribution") from error


@dataclass(frozen=True, slots=True)
class _Prepared:
    model: CategoricalBelief
    observed: BeliefObservation
    action_id: str
    moments: tuple[tuple[float, float, tuple[ReturnAtom, ...]] | None, ...]
    origin: float


def _prepare(belief: object, observation: object, action_id: object) -> _Prepared:
    model, observed = _inputs(belief, observation)
    text(action_id, "action_id")
    rows: list[tuple[ReturnAtom, ...] | None] = []
    for completion in model.completions:
        if completion.probability == 0:
            rows.append(None)  # Conditional return moments are undefined off support.
            continue
        action = next((a for a in completion.action_returns if a.action_id == action_id), None)
        if action is None:
            raise ValueError("action is not modeled/legal across this completion distribution")
        atoms = tuple(a for a in action.atoms if a.probability > 0)
        rows.append(atoms)
    origin = next(row[0].value for row in rows if row is not None)
    if any(not isfinite(a.value - origin) for row in rows if row is not None for a in row):
        origin = 0.0
    moments: list[tuple[float, float, tuple[ReturnAtom, ...]] | None] = []
    for row in rows:
        if row is None:
            moments.append(None)
        else:
            shifted = tuple(ReturnAtom(a.value - origin, a.probability) for a in row)
            mean, variance = _moments(shifted)
            moments.append((mean, variance, row))
    return _Prepared(model, observed, text(action_id, "action_id"), tuple(moments), origin)


@dataclass(frozen=True, slots=True)
class _Statistics:
    expected_return: float
    observational_variance: float
    inherent_variance: float
    total_variance: float
    belief_entropy: float


def _statistics(prepared: _Prepared, coalition: tuple[str, ...]) -> _Statistics:
    model, observed = prepared.model, prepared.observed
    chosen = _coalition(model, observed, coalition)
    posterior = _conditional(model, observed, chosen)
    moments = {
        c.values: row for c, row in zip(model.completions, prepared.moments) if row is not None
    }
    try:
        shifted_mean = fsum(p * moments[c.values][0] for c, p in posterior)
        mean = prepared.origin + shifted_mean
        observational = _weighted_variance(
            tuple((moments[c.values][0], (p,)) for c, p in posterior), shifted_mean
        )
        inherent = fsum(p * moments[c.values][1] for c, p in posterior)
        # Bind each completion's mass before its atom loop; retain the independent mixture sum.
        total = _weighted_variance(
            tuple(
                (a.value, (p, a.probability / atom_mass))
                for c, p in posterior
                for atoms in (moments[c.values][2],)
                for atom_mass in (fsum(a.probability for a in atoms),)
                for a in atoms
            ),
            mean,
        )
        unobserved = [i for i, feature in enumerate(model.features) if feature not in chosen]
        completion_mass: dict[tuple[str, ...], list[float]] = defaultdict(list)
        for completion, probability in posterior:
            completion_mass[tuple(completion.values[i] for i in unobserved)].append(probability)
        entropy = -fsum(p * log(p) for mass in completion_mass.values() if (p := fsum(mass)) > 0)
        values = (mean, observational, inherent, total, entropy)
        for value in values:
            _number(value, "conditional statistic")
        return _Statistics(*values)
    except (OverflowError, ValueError) as error:
        raise ValueError("conditional uncertainty estimates must remain finite") from error


def _record(
    prepared: _Prepared, coalition: tuple[str, ...], values: _Statistics
) -> UncertaintyEstimate:
    return UncertaintyEstimate(
        metadata=prepared.model.metadata,
        observation=prepared.observed,
        coalition=coalition,
        action_id=prepared.action_id,
        expected_return=values.expected_return,
        observational_variance=values.observational_variance,
        inherent_variance=values.inherent_variance,
        total_variance=values.total_variance,
        decomposition_residual=(
            values.total_variance - values.observational_variance - values.inherent_variance
        ),
        belief_entropy=values.belief_entropy,
        return_unit=prepared.model.metadata.return_unit,
        variance_unit=prepared.model.metadata.return_unit + "^2",
    )


def _estimate(prepared: _Prepared, coalition: tuple[str, ...]) -> UncertaintyEstimate:
    chosen = _coalition(prepared.model, prepared.observed, coalition)
    return _record(prepared, chosen, _statistics(prepared, chosen))


def estimate_uncertainty(
    belief: CategoricalBelief | None = None,
    observation: BeliefObservation | None = None,
    coalition: tuple[str, ...] = (),
    action_id: str | None = None,
    *,
    enabled: bool = False,
) -> UncertaintyEstimate | None:
    """Exact law of total variance plus separate observation entropy; never add their units.

    This is EXPOSURE-inspired finite-model computation, not a learned EXPOSURE reproduction.
    Invalid joint laws/conditioning fail explicitly; no independence assumption is substituted.
    """
    if not _enabled(enabled):
        return None
    return _estimate(_prepare(belief, observation, action_id), coalition)


@dataclass(frozen=True, slots=True)
class CategoricalBackend:
    """A companion estimator adapter; it neither fuses evidence nor updates a runtime state."""

    belief: CategoricalBelief

    @property
    def metadata(self) -> BeliefMetadata:
        return snapshot(self.belief, CategoricalBelief).metadata

    def estimate(
        self,
        observation: BeliefObservation,
        coalition: tuple[str, ...],
        action_id: str,
        *,
        enabled: bool = False,
    ) -> UncertaintyEstimate | None:
        if not _enabled(enabled):
            return None
        return estimate_uncertainty(self.belief, observation, coalition, action_id, enabled=True)

    def condition(
        self, observation: BeliefObservation, coalition: tuple[str, ...], *, enabled: bool = False
    ) -> CategoricalBelief | None:
        if not _enabled(enabled):
            return None
        model, observed = _inputs(self.belief, observation)
        chosen = _coalition(model, observed, coalition)
        return replace(
            model,
            completions=tuple(
                replace(c, probability=p) for c, p in _conditional(model, observed, chosen)
            ),
        )
