"""Host-authenticated external approval statements; no deployed authority adapter.

This module validates and detaches claims. Provider/family labels and content hashes are not
proof of provenance, organizational independence, or external approval. A host-owned callback
must authenticate the exact statement's issuer, reviewer independence, model identities,
freshness, scope, and all artifact bindings through its trusted external authority.

The readiness CLI has no trusted adapter configured and must remain blocked; importing this
module or constructing a statement never executes an interpreter, launcher, or dependency.
No serialized ``approved`` flag, local receipt, or self-issued statement is an authority source.
The callback is a Python trust interface, not an operating-system isolation boundary.
"""

# Standard library
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# Local
from evaluation.falsification_v1.contract import digest_json, require_hash, require_object


def _identifier(value: object) -> str:
    """Require canonical registry identifiers; the host must resolve aliases externally."""
    if type(value) is not str or re.fullmatch(r"[a-z0-9][a-z0-9._:-]{0,127}", value) is None:
        raise ValueError("identity must be a canonical lowercase registry identifier")
    return value


def _source(value: object) -> str:
    if type(value) is not str or not value or value != value.strip() or len(value) > 2048:
        raise ValueError("authority_source must be bounded nonblank trimmed text")
    return value


def _bound(payload: dict[str, Any], expected: str) -> dict[str, Any]:
    if digest_json(payload) != expected:
        raise ValueError("authority statement binding changed")
    return payload


_MODEL_FIELDS = frozenset(
    {"provider", "family", "checkpoint_digest", "configuration_digest", "authority_source"}
)


@dataclass(frozen=True, slots=True)
class EvaluatorIdentity:
    """Declared model identity; the host authenticates registry provenance and alias resolution."""

    provider: str
    family: str
    checkpoint_digest: str
    configuration_digest: str
    authority_source: str
    _binding: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _identifier(self.provider)
        _identifier(self.family)
        require_hash(self.checkpoint_digest)
        require_hash(self.configuration_digest)
        _source(self.authority_source)
        object.__setattr__(self, "_binding", digest_json(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in sorted(_MODEL_FIELDS)}

    def to_dict(self) -> dict[str, Any]:
        """Return detached canonical fields after verifying their construction binding."""
        return _bound(self._payload(), self._binding)

    @classmethod
    def from_dict(cls, value: object) -> EvaluatorIdentity:
        return cls(**require_object(value, _MODEL_FIELDS))


def _model(value: EvaluatorIdentity) -> EvaluatorIdentity:
    if type(value) is not EvaluatorIdentity:
        raise ValueError("exact EvaluatorIdentity required")
    return EvaluatorIdentity.from_dict(value.to_dict())


def require_independent_evaluators(
    producer: EvaluatorIdentity, evaluator: EvaluatorIdentity
) -> None:
    """Require different provider AND family AND checkpoint; this does not authenticate labels."""
    actor, reviewer = _model(producer), _model(evaluator)
    if (
        actor.provider == reviewer.provider
        or actor.family == reviewer.family
        or actor.checkpoint_digest == reviewer.checkpoint_digest
    ):
        raise ValueError(
            "independent evaluation requires distinct provider, family, and checkpoint"
        )


_DIGEST_FIELDS = frozenset(
    {
        "candidate_digest",
        "benchmark_digest",
        "scorer_digest",
        "protocol_digest",
        "environment_digest",
        "execution_closure_digest",
    }
)
_REQUEST_FIELDS = _DIGEST_FIELDS | frozenset(
    {
        "request_id",
        "purpose",
        "producer_identity",
        "reviewer_identity",
        "producer_model",
        "evaluator_model",
    }
)


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """Exact host-expected execution scope, including closure, models, and reviewer identity.

    Digests bind full artifacts chosen by the host, not paths or mutable tags. The host must
    authenticate their contents and enforce request_id freshness/replay policy externally.
    This record contains no command, code, credential, approval flag, or execution capability.
    """

    request_id: str
    purpose: str
    candidate_digest: str
    benchmark_digest: str
    scorer_digest: str
    protocol_digest: str
    environment_digest: str
    execution_closure_digest: str
    producer_identity: str
    reviewer_identity: str
    producer_model: EvaluatorIdentity
    evaluator_model: EvaluatorIdentity
    _binding: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        for name in ("request_id", "producer_identity", "reviewer_identity"):
            _identifier(getattr(self, name))
        if type(self.purpose) is not str or self.purpose != "falsification_execution":
            raise ValueError("purpose must be exactly falsification_execution")
        for name in _DIGEST_FIELDS:
            require_hash(getattr(self, name))
        if self.producer_identity == self.reviewer_identity:
            raise ValueError("reviewer must be independent of the producer")
        object.__setattr__(self, "producer_model", _model(self.producer_model))
        object.__setattr__(self, "evaluator_model", _model(self.evaluator_model))
        require_independent_evaluators(self.producer_model, self.evaluator_model)
        object.__setattr__(self, "_binding", digest_json(self._payload()))

    def _payload(self) -> dict[str, Any]:
        result = {name: getattr(self, name) for name in sorted(_REQUEST_FIELDS)}
        result["producer_model"] = self.producer_model.to_dict()
        result["evaluator_model"] = self.evaluator_model.to_dict()
        return result

    def to_dict(self) -> dict[str, Any]:
        """Return a detached exact request; mutation invalidates the construction binding."""
        return _bound(self._payload(), self._binding)

    @classmethod
    def from_dict(cls, value: object) -> ApprovalRequest:
        values = dict(require_object(value, _REQUEST_FIELDS))
        for name in ("producer_model", "evaluator_model"):
            values[name] = EvaluatorIdentity.from_dict(values[name])
        return cls(**values)


_APPROVAL_FIELDS = frozenset(
    {"schema_version", "request", "approval_id", "issuer_identity", "authority_source"}
)
_APPROVAL_SCHEMA = "falsification-external-approval-v1"


@dataclass(frozen=True, slots=True)
class ExternalApproval:
    """An untrusted external approval claim until a trusted host authenticates this exact record."""

    request: ApprovalRequest
    approval_id: str
    issuer_identity: str
    authority_source: str
    _binding: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.request) is not ApprovalRequest:
            raise ValueError("exact ApprovalRequest required")
        object.__setattr__(self, "request", ApprovalRequest.from_dict(self.request.to_dict()))
        _identifier(self.approval_id)
        _identifier(self.issuer_identity)
        _source(self.authority_source)
        if self.issuer_identity == self.request.producer_identity:
            raise ValueError("issuer must be independent of the producer")
        object.__setattr__(self, "_binding", digest_json(self._payload()))

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": _APPROVAL_SCHEMA,
            "request": self.request.to_dict(),
            "approval_id": self.approval_id,
            "issuer_identity": self.issuer_identity,
            "authority_source": self.authority_source,
        }

    @property
    def digest(self) -> str:
        """Return the exact statement's integrity digest, never proof of authority."""
        return digest_json(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Return detached statement fields after verifying every nested construction binding."""
        return _bound(self._payload(), self._binding)

    @classmethod
    def from_dict(cls, value: object) -> ExternalApproval:
        values = dict(require_object(value, _APPROVAL_FIELDS))
        schema = values.pop("schema_version")
        if type(schema) is not str or schema != _APPROVAL_SCHEMA:
            raise ValueError("unknown external approval schema")
        values["request"] = ApprovalRequest.from_dict(values["request"])
        return cls(**values)


Authenticator = Callable[[ExternalApproval], bool]


def authenticate_external_approval(
    statement: ExternalApproval,
    *,
    expected: ApprovalRequest,
    authenticate: Authenticator | None = None,
) -> bool:
    """Authenticate an exact request-bound claim, failing closed on absent or faulty authority.

    The trusted host supplies both expected request and callback independently of candidate or
    review artifacts. The callback receives a detached frozen statement and must return exact
    True after checking the external authority. Exceptions, mutation, and truthy substitutes fail.
    This function never configures that trust anchor or grants a launcher permission to execute.
    No readiness adapter is installed by this module; local callers cannot serialize a callback.
    """
    if not callable(authenticate):
        return False
    try:
        if type(statement) is not ExternalApproval or type(expected) is not ApprovalRequest:
            return False
        request = ApprovalRequest.from_dict(expected.to_dict())
        detached = ExternalApproval.from_dict(statement.to_dict())
        before = detached.to_dict()
        if detached.request.to_dict() != request.to_dict():
            return False
        accepted = authenticate(detached)
        return (
            accepted is True
            and detached.to_dict() == before
            and statement.to_dict() == before
            and expected.to_dict() == request.to_dict()
        )
    except Exception:
        return False
