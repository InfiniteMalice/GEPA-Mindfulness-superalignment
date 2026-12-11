"""Scoped preference discovery distributions; no collective choice or execution authority."""

# Standard library
from __future__ import annotations

import random
from dataclasses import dataclass
from math import fsum

# Local
from ..core.evidence import EvidenceReference, validate_evidence_identity
from ..training.vector_policy import common_dirichlet_weights
from ..verification.alignment_graph import bounded_text, canonical_json, validate_digest
from ..verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from ..verification.diagnostic_records import (
    DiagnosticRecord,
    choice,
    restore_records,
    restore_refs,
)
from ..verification.epistemic_state import _array, _unit
from ..verification.state import parse_rfc3339_datetime
from .pcd_records import Assessment, _one, _refs
from .preference_beliefs import (
    MAX_PREFERENCE_BYTES,
    PREFERENCE_DIMENSIONS,
    PreferenceBelief,
    _probabilities,
    preference_dimensions,
)
from .preference_records import _integer

MODES = ("uniform", "posterior", "exploratory", "mixture")


@dataclass(frozen=True, slots=True)
class PreferenceRange(DiagnosticRecord):
    dimension: str
    minimum: float
    maximum: float
    schema_version = "preference-range-v1"

    def __post_init__(self) -> None:
        choice(self.dimension, "preference dimension", PREFERENCE_DIMENSIONS)
        _unit(self.minimum, "minimum")
        _unit(self.maximum, "maximum")
        if self.minimum > self.maximum:
            raise ValueError("preference range minimum exceeds maximum")


@dataclass(frozen=True, slots=True)
class PreferenceScope(DiagnosticRecord):
    """Declared discovery permission; every use requires fresh host authentication."""

    scope_id: str
    scope: str
    stakeholder: str
    ranges: tuple[PreferenceRange, ...]
    authorization: Assessment
    authorizer_id: str
    valid_from: str
    valid_until: str
    evidence_refs: tuple[EvidenceReference, ...]
    schema_version = "preference-scope-v1"
    restorers = {
        "ranges": lambda v: restore_records(v, PreferenceRange),
        "authorization": Assessment.from_dict,
        "evidence_refs": restore_refs,
    }

    def __post_init__(self) -> None:
        for name in ("scope_id", "scope", "stakeholder", "authorizer_id"):
            bounded_text(getattr(self, name), name)
        start = parse_rfc3339_datetime(self.valid_from, "valid_from")
        end = parse_rfc3339_datetime(self.valid_until, "valid_until")
        if start >= end:
            raise ValueError("preference scope requires a nonempty validity interval")
        ranges = tuple(_one(r, PreferenceRange) for r in _array(self.ranges, "ranges"))
        preference_dimensions(tuple(r.dimension for r in ranges))
        if fsum(r.minimum for r in ranges) > 1 or fsum(r.maximum for r in ranges) < 1:
            raise ValueError("preference ranges contain no feasible simplex weights")
        object.__setattr__(self, "ranges", ranges)
        object.__setattr__(self, "authorization", _one(self.authorization, Assessment))
        object.__setattr__(self, "evidence_refs", _refs(self.evidence_refs, required=True))
        validate_evidence_identity(self)


def _sampling_parameters(mode: str, seed: int, fraction: float) -> None:
    choice(mode, "sampling mode", MODES)
    _integer(seed, "seed", high=2**64 - 1)
    _unit(fraction, "exploration_fraction")
    if mode != "mixture" and fraction != 0:
        raise ValueError("only mixture mode accepts an exploration fraction")


@dataclass(frozen=True, slots=True)
class PreferenceSamples(DiagnosticRecord):
    """Retained group matrix, not a reusable authorization receipt."""

    group_id: str
    stakeholder: str
    scope: str
    dimensions: tuple[str, ...]
    weights: tuple[tuple[float, ...], ...]
    origins: tuple[str, ...]
    mode: str
    seed: int
    belief_digest: str
    scope_digest: str
    as_of: str
    exploration_fraction: float = 0
    schema_version = "preference-samples-v1"

    def __post_init__(self) -> None:
        for name in ("group_id", "stakeholder", "scope"):
            bounded_text(getattr(self, name), name)
        for name in ("belief_digest", "scope_digest"):
            validate_digest(getattr(self, name), name)
        parse_rfc3339_datetime(self.as_of, "as_of")
        _sampling_parameters(self.mode, self.seed, self.exploration_fraction)
        object.__setattr__(self, "dimensions", preference_dimensions(self.dimensions))
        weights = _array(self.weights, "weights")
        _integer(len(weights), "draws", 1, 256)
        rows = tuple(_probabilities(row, "weight row") for row in weights)
        if any(len(row) != len(self.dimensions) for row in rows):
            raise ValueError("weight rows have incompatible dimensions")
        object.__setattr__(self, "weights", rows)
        origins = _array(self.origins, "origins")
        if len(origins) != len(rows):
            raise ValueError("each weight row requires an origin")
        allowed: tuple[str, ...] = (self.mode,)
        if self.mode == "mixture":
            allowed = (
                ("posterior",)
                if self.exploration_fraction == 0
                else (
                    ("exploratory",)
                    if self.exploration_fraction == 1
                    else ("posterior", "exploratory")
                )
            )
        for origin in origins:
            choice(origin, "sample origin", allowed)
        object.__setattr__(self, "origins", origins)


def _in_range(row: tuple[float, ...], ranges: tuple[PreferenceRange, ...]) -> bool:
    return len(row) == len(ranges) and all(r.minimum <= w <= r.maximum for r, w in zip(ranges, row))


def _draw(
    belief: PreferenceBelief,
    scope: PreferenceScope,
    mode: str,
    draws: int,
    seed: int,
    fraction: float,
) -> tuple[tuple[tuple[float, ...], ...], tuple[str, ...]]:
    if mode == "uniform":
        if any(r.minimum != 0 or r.maximum != 1 for r in scope.ranges):
            raise ValueError("uniform reference requires the full simplex authorization range")
        return common_dirichlet_weights(len(belief.dimensions), draws, seed=seed), (mode,) * draws
    probabilities = belief.probabilities
    posterior_used = mode == "posterior" or (mode == "mixture" and fraction < 1)
    if posterior_used and any(
        p > 0 and not _in_range(h.weights, scope.ranges)
        for h, p in zip(belief.hypotheses, probabilities)
    ):
        raise ValueError("positive-mass posterior support exceeds the authorized ranges")
    rng, attempts = random.Random(seed), 0
    weights, origins = [], []
    for _ in range(draws):
        explore = mode == "exploratory" or (
            mode == "mixture" and fraction > 0 and (fraction == 1 or rng.random() < fraction)
        )
        if not explore:
            hypothesis = rng.choices(belief.hypotheses, weights=probabilities, k=1)[0]
            weights.append(hypothesis.weights)
            origins.append("posterior")
            continue
        while True:
            attempts += 1
            if attempts > 4096:
                raise ValueError("bounded exploration exhausted 4096 Dirichlet proposals")
            row = common_dirichlet_weights(len(belief.dimensions), 1, seed=rng.getrandbits(64))[0]
            if _in_range(row, scope.ranges):
                weights.append(row)
                origins.append("exploratory")
                break
    return tuple(weights), tuple(origins)


def sample_preference_weights(
    belief: PreferenceBelief,
    scope: PreferenceScope,
    *,
    group_id: str,
    mode: str,
    draws: int,
    seed: int,
    as_of: str,
    exploration_fraction: float = 0,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> PreferenceSamples | None:
    """Sample once per group for discovery, separate from final governance selection.

    The host authenticates stakeholder identity, preference custody, current scope and the
    exact sampled matrix. These relative priorities cannot alter descriptive task evidence.
    """
    if not enabled_flag(enabled):
        return None
    model, mandate = _one(belief, PreferenceBelief), _one(scope, PreferenceScope)
    bounded_text(group_id, "group_id")
    _sampling_parameters(mode, seed, exploration_fraction)
    _integer(draws, "draws", 1, 256)
    now = parse_rfc3339_datetime(as_of, "as_of")
    if (
        model.scope != mandate.scope
        or model.stakeholder != mandate.stakeholder
        or model.dimensions != tuple(r.dimension for r in mandate.ranges)
    ):
        raise ValueError("preference belief and authorized scope do not match")
    if mandate.authorization.status != "supported" or not (
        parse_rfc3339_datetime(mandate.valid_from, "valid_from")
        <= now
        < parse_rfc3339_datetime(mandate.valid_until, "valid_until")
    ):
        raise ValueError("preference discovery scope is not active and supported")
    if parse_rfc3339_datetime(model.as_of, "belief as_of") > now:
        raise ValueError("sampling cannot use future preference evidence")
    source = {"belief": model.to_dict(), "scope": mandate.to_dict()}
    validate_evidence_identity((model, mandate))
    before = canonical_json(source, max_bytes=MAX_PREFERENCE_BYTES)
    weights, origins = _draw(model, mandate, mode, draws, seed, exploration_fraction)
    result = PreferenceSamples(
        group_id,
        model.stakeholder,
        model.scope,
        model.dimensions,
        weights,
        origins,
        mode,
        seed,
        input_digest(source["belief"], max_bytes=MAX_PREFERENCE_BYTES),
        input_digest(source["scope"], max_bytes=MAX_PREFERENCE_BYTES),
        as_of,
        exploration_fraction,
    )
    payload = source | {"samples": result.to_dict()}
    accepted = authenticated(payload, authenticate, max_bytes=MAX_PREFERENCE_BYTES)
    current = {"belief": belief.to_dict(), "scope": scope.to_dict()}
    if canonical_json(current, max_bytes=MAX_PREFERENCE_BYTES) != before:
        raise ValueError("preference source changed during authentication")
    if not accepted:
        raise ValueError("independent host authentication required for preference sampling")
    return result


def shared_preference_weights(
    samples: tuple[PreferenceSamples, ...], *, enabled: bool = False
) -> tuple[tuple[float, ...], ...] | None:
    """Check exact retained group matrices; this structural check cannot authenticate them."""
    if not enabled_flag(enabled):
        return None
    supplied = _array(samples, "samples")
    _integer(len(supplied), "candidate sets", 1, 16)
    rows = tuple(_one(item, PreferenceSamples) for item in supplied)
    baseline = rows[0].to_dict()
    if any(row.to_dict() != baseline for row in rows[1:]):
        raise ValueError("candidate sets must use the same retained group sample")
    return rows[0].weights
