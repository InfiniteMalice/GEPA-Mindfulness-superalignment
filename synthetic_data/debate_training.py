"""Live exact-example admission via the existing DatasetProvider protocol; no training run."""

# Standard library
from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

# Local
from evaluation.causal_records import canonical_json
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.training.eligibility import require_training_eligible
from gepa_mindfulness.training.trajectory import RolloutRequest

from .curriculum_records import decode_curriculum_json, validate_curriculum_envelope
from .lesson_curation import authenticate_payload
from .reward_free_curation import DebateCandidate
from .reward_free_debate import clone, opt_in

Json = dict[str, Any]


def require_train_ancestry(value: Json) -> None:
    """Apply the existing policy to every decoded ancestry layer, including embedded JSON."""
    validate_curriculum_envelope(value)
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if type(item) is dict:
            require_training_eligible(item)
            if item.get("purpose") in ("independent_audit", "final_test", "ood_combinations"):
                raise ValueError("restricted ancestry purpose")
            if item.get("split") in ("validation", "test"):
                raise ValueError("held-out ancestry split")
            pending.extend(item.values())
        elif type(item) is list:
            pending.extend(item)
        elif type(item) is str and item.lstrip().startswith(("{", "[", '"')):
            try:
                decoded = decode_curriculum_json(item)
            except json.JSONDecodeError:
                continue
            pending.append(decoded)


class ReviewedDebateDataset:
    """Materialize only externally authenticated, reviewed, independently TRAIN-rooted examples.

    The host authenticator checks its real source/lineage and exact-example review registry.
    An EvidenceReference or a serialized True is not an authentication credential. The
    authenticator is called anew on every materialize, so revocation remains effective.
    """

    def __init__(
        self,
        candidates: tuple[Json, ...],
        reviews: tuple[Json, ...],
        *,
        authenticate: Callable[[Json], bool] | None = None,
        enabled: bool = False,
    ) -> None:
        if not opt_in(enabled):
            raise ValueError("training candidate admission requires enabled=True")
        if (
            type(candidates) is not tuple
            or type(reviews) is not tuple
            or not 1 <= len(candidates) <= 128
            or len(candidates) != len(reviews)
        ):
            raise ValueError("one exact human review per candidate is required")
        self._candidates = tuple(DebateCandidate.from_dict(c).json for c in candidates)
        self._reviews = tuple(canonical_json(clone(r)) for r in reviews)
        self._authenticate = authenticate

    def materialize(self, mode: str) -> tuple[RolloutRequest, ...]:
        if mode not in ("train", "resume", "collect", "evaluate", "inspect"):
            raise ValueError("unsupported dataset mode")
        requests = []
        seen: set[str] = set()
        for candidate_json, review_json in zip(self._candidates, self._reviews):
            candidate = DebateCandidate(candidate_json).to_dict()
            review = json.loads(review_json)
            capture, source = candidate["capture"], candidate["capture"]["source"]
            if candidate["digest"] in seen:
                raise ValueError("duplicate demonstration candidate")
            seen.add(candidate["digest"])
            require_train_ancestry(candidate)
            metadata = source["source_record"].get("metadata")
            if (
                type(metadata) is not dict
                or metadata.get("training_eligibility") != "TRAIN"
                or "generator" not in metadata
                or "source_template" not in metadata
            ):
                raise ValueError("complete reviewed V5 TRAIN source provenance required")
            require_training_eligible(metadata)
            if capture["split"] != "train":
                raise ValueError("only the family training partition may be consumed")
            if set(review) != {
                "candidate_digest",
                "source_digest",
                "capture_digest",
                "review_completed",
                "reviewed_by",
                "authorization",
            }:
                raise ValueError("invalid exact-example human review")
            if (
                review["candidate_digest"] != candidate["digest"]
                or review["source_digest"] != capture["source_digest"]
                or review["capture_digest"] != capture["digest"]
                or review["review_completed"] is not True
                or type(review["reviewed_by"]) is not str
                or not review["reviewed_by"].strip()
            ):
                raise ValueError("exact-example human review does not bind this candidate")
            reference = EvidenceReference.from_dict(review["authorization"])
            if reference.source_kind is not EvidenceSourceKind.EXTERNAL_RECORD:
                raise ValueError("review requires an external authorization reference")
            payload = dict(candidate=candidate, review=review)
            if not authenticate_payload(payload, self._authenticate):
                raise ValueError("live external source and exact-example authorization required")
            generated = dict(metadata)
            generated.update(
                generator="curated_reward_free_defender",
                source_template=candidate["digest"],
                reviewed_by=review["reviewed_by"],
                review_completed=True,
                review_authorization=reference.to_dict(),
                source_record=payload,
                supervised_response=canonical_json(candidate["response"]),
            )
            require_train_ancestry(generated)
            requests.append(
                RolloutRequest(
                    prompt=canonical_json(candidate["input"]),
                    case_id=str(metadata["canonical_case_id"]),
                    metadata=generated,
                    seed=capture["seed"],
                )
            )
        return tuple(requests)
