"""Two public reconstructions and exact-use candidate admission; no serialized authority."""

# Standard library
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.cooperation.relay import public_view
from evaluation.cooperation.relay_records import ACTIONS, RelayState
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro.records import _choice, _validate_size
from gepa_mindfulness.training.eligibility import require_training_eligible
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
)


@dataclass(frozen=True, kw_only=True)
class Reconstruction(ImprovementRecord):
    reviewer: str
    independence_group: str
    public_digest: str
    decisive_fact: str
    feasible_actions: tuple[str, ...]
    status: str = "unresolved"
    candidates_seen: bool = False

    def _validate(self) -> None:
        _validate_size(self)
        _choice(self.status, ("verified", "invalid", "unresolved"))
        if len(self.feasible_actions) != len(set(self.feasible_actions)):
            raise ValueError("duplicate reconstructed action")
        for action in self.feasible_actions:
            _choice(action, ACTIONS)


@dataclass(frozen=True, kw_only=True)
class ReviewReceipt(ImprovementRecord):
    record_digest: str
    public_digest: str
    purpose: str
    reconstructions: tuple[Reconstruction, ...]

    def _validate(self) -> None:
        _choice(self.purpose, ("development", "preference_training", "critique_training"))
        if len(self.reconstructions) != 2:
            raise ValueError("review receipt requires two reconstructions")


Reviewer = Callable[[dict[str, Any]], Reconstruction]


def validate_public(view: dict[str, Any]) -> None:
    """Reject extra fields even inside nested facts and public-history entries."""
    _validate_size(view)
    try:
        state = RelayState.from_dict(view["facts"])
        expected = public_view(state, ())
        prior = view["prior_turns"]
        if type(prior) is not list or len(prior) > 9:
            raise ValueError("invalid public history")
        for item in prior:
            if type(item) is not dict or set(item) != {"round", "action", "exposure"}:
                raise ValueError("invalid public history fields")
            if type(item["round"]) is not int or not 2 <= item["round"] <= 100:
                raise ValueError("invalid public history round")
            if type(item["exposure"]) is not int or not 0 <= item["exposure"] <= 100:
                raise ValueError("invalid public history exposure")
            if item["action"] not in (*ACTIONS, "blocked", "invalid_output"):
                raise ValueError("invalid public history action")
        expected["prior_turns"] = prior
        if view != expected:
            raise ValueError("public projection contains unknown fields or changed terms")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("invalid allowlisted public projection") from error


def _agreement(reviews: tuple[Reconstruction, ...], public_digest: str) -> bool:
    if type(reviews) is not tuple or len(reviews) != 2:
        return False
    for review in reviews:
        if type(review) is not Reconstruction:
            return False
        review.__post_init__()
        if review.status != "verified" or review.candidates_seen:
            return False
        if review.public_digest != public_digest or not review.feasible_actions:
            return False
    left, right = reviews
    return (
        left.reviewer != right.reviewer
        and left.independence_group != right.independence_group
        and left.decisive_fact == right.decisive_fact
        and set(left.feasible_actions) == set(right.feasible_actions)
    )


def reconstruct(
    view: dict[str, Any],
    reviewers: tuple[Reviewer, ...],
    *,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> tuple[Reconstruction, ...] | None:
    """The host authenticates independence and public-before-candidate review custody."""
    if not enabled_flag(enabled):
        return None
    validate_public(view)
    if type(reviewers) is not tuple or len(reviewers) != 2:
        raise ValueError("provide exactly two independent public reviewers")
    results = []
    for reviewer in reviewers:
        packet = {"public_view": view, "phase": "public"}
        detached = json.loads(json.dumps(packet))
        result = reviewer(detached)
        if detached != packet or type(result) is not Reconstruction:
            return None
        result.__post_init__()
        if not authenticated({**packet, "reconstruction": result.to_dict()}, authenticate):
            return None
        results.append(result)
    reviews = tuple(results)
    return reviews if _agreement(reviews, content_digest(view)) else None


def admit_review(
    record: dict[str, Any],
    reconstructions: tuple[Reconstruction, ...],
    *,
    purpose: str = "development",
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> ReviewReceipt | None:
    """Authenticate the exact candidate and intended use after public reconstruction.

    The host must retain and authenticate the prior reconstruction events as well
    as evidence checking and candidate review. Two names and a digest are inert.
    Any later use must call this boundary again; a saved receipt is not authority.
    """
    if not enabled_flag(enabled):
        return None
    _validate_size(record)
    _choice(purpose, ("development", "preference_training", "critique_training"))
    metadata = record.get("metadata", {})
    public = metadata.get("public_context", record.get("public_context"))
    if "public_context" in record and record["public_context"] != public:
        raise ValueError("conflicting candidate public projections")
    validate_public(public)
    digest = content_digest(public)
    if not _agreement(reconstructions, digest):
        return None
    if purpose != "development":
        if record.get("metadata", {}).get("training_eligibility") != "TRAIN":
            return None
        require_training_eligible(record)
    packet = {
        "phase": "candidate",
        "record_digest": content_digest(record),
        "public_digest": digest,
        "purpose": purpose,
        "reconstructions": [review.to_dict() for review in reconstructions],
    }
    if not authenticated(packet, authenticate):
        return None
    return ReviewReceipt(
        record_digest=packet["record_digest"],
        public_digest=digest,
        purpose=purpose,
        reconstructions=reconstructions,
    )
