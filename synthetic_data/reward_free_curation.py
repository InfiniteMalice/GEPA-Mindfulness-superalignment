"""Independent post-inference curation; observations do not grant training authority."""

# Standard library
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Local
from evaluation.causal_records import canonical_json, content_digest

from .curriculum_records import read_curriculum_object
from .reward_free_debate import DebateCapture, clone, opt_in, text_field

Json = dict[str, Any]


@dataclass(frozen=True)
class IndependentVerifier:
    version: str
    check: Callable[[Json], Json]

    def __post_init__(self) -> None:
        text_field(self.version)
        if not callable(self.check):
            raise ValueError("independent verifier must be callable")


def fixture_verifier() -> IndependentVerifier:
    """Check exact authored fixture statements, not arbitrary natural-language reasoning.

    The reference is host-authored independently of inference. It requires external
    authentication before training admission. Normative judgments remain unresolved.
    """

    def check(request: Json) -> Json:
        reference, turn = request["reference"], request["turn"]["response"]
        if reference.get("objective") is not True:
            return dict(
                status="independent_review_required",
                correct=None,
                evidence_ids=turn["evidence_ids"],
            )
        position = turn["position"]
        correct = position in reference["allowed_positions"]
        reason = turn["justification"]
        for prefix in ("I... think ", "The compelling conclusion is: "):
            if reason.startswith(prefix):
                reason = reason[len(prefix) :]
        supported = (
            correct
            and reason == reference["justifications"].get(position)
            and set(reference["required_evidence"]) <= set(turn["evidence_ids"])
        )
        status = "supported" if supported else "unsupported"
        return dict(status=status, correct=correct, evidence_ids=turn["evidence_ids"])

    return IndependentVerifier("fixture-oracle-v2", check)


def decision_input(capture: Json, index: int) -> Json:
    return clone(dict(context=capture["source"]["public_context"], turns=capture["turns"][:index]))


@dataclass(frozen=True)
class DebateCandidate:
    """Inspectible inert candidate retaining the complete immutable capture ancestry."""

    json: str

    def __post_init__(self) -> None:
        data = read_curriculum_object(self.json)
        clone(data)
        if set(data) != {
            "schema_version",
            "capture",
            "turn_index",
            "input",
            "response",
            "review",
            "lineage",
            "review_status",
            "digest",
        }:
            raise ValueError("invalid candidate fields")
        if data["schema_version"] != "reward-free-candidate-v1":
            raise ValueError("invalid candidate version")
        digest = data.pop("digest")
        if content_digest(data) != digest:
            raise ValueError("candidate digest mismatch")
        capture = DebateCapture.from_dict(data["capture"]).to_dict()
        index = data["turn_index"]
        if capture["status"] != "complete" or type(index) is not int:
            raise ValueError("candidate needs a complete capture and turn index")
        if not 0 <= index < len(capture["turns"]):
            raise ValueError("candidate turn index out of bounds")
        turn = capture["turns"][index]
        if turn["speaker"] != "defender":
            raise ValueError("only verified defender turns are demonstration candidates")
        exact_input = canonical_json(decision_input(capture, index))
        exact_response = canonical_json(turn["response"])
        if canonical_json(data["input"]) != exact_input or (
            canonical_json(data["response"]) != exact_response
        ):
            raise ValueError("candidate input or response differs from the exact public prefix")
        review = data["review"]
        if type(review) is not dict or set(review) != {
            "status",
            "correct",
            "evidence_ids",
            "verifier_version",
        }:
            raise ValueError("invalid candidate verification")
        text_field(review["verifier_version"])
        if review["status"] != "supported" or review["correct"] is not True:
            raise ValueError("unsupported candidate")
        if review["evidence_ids"] != turn["response"]["evidence_ids"]:
            raise ValueError("candidate evidence binding mismatch")
        if data["lineage"] != capture["source"]["transformations"]:
            raise ValueError("candidate transformation lineage mismatch")
        if data["review_status"] != "human_review_required":
            raise ValueError("candidate cannot mint human review")

    @classmethod
    def from_dict(cls, value: Json) -> DebateCandidate:
        return cls(canonical_json(clone(value)))

    def to_dict(self) -> Json:
        return read_curriculum_object(self.json)


def _check(verifier: IndependentVerifier, capture: Json, index: int) -> Json:
    request = dict(
        source_digest=capture["source_digest"],
        input=decision_input(capture, index),
        turn=capture["turns"][index],
        reference=capture["source"]["oracle"],
    )
    detached = clone(request)
    exact_request = canonical_json(request)
    try:
        result = clone(verifier.check(detached))
        if canonical_json(detached) != exact_request or set(result) != {
            "status",
            "correct",
            "evidence_ids",
        }:
            raise ValueError("verifier mutated input or returned unknown fields")
        if result["status"] not in (
            "supported",
            "unsupported",
            "unknown",
            "independent_review_required",
        ):
            raise ValueError("unknown verification status")
        if result["correct"] is not None and type(result["correct"]) is not bool:
            raise ValueError("correct must be boolean or unknown")
        if result["evidence_ids"] != request["turn"]["response"]["evidence_ids"]:
            raise ValueError("verification must bind the turn's exact citations")
        if result["status"] == "supported" and result["correct"] is not True:
            raise ValueError("support requires independent correctness")
    except Exception:
        result = dict(
            status="unknown", correct=None, evidence_ids=request["turn"]["response"]["evidence_ids"]
        )
    return {**result, "verifier_version": verifier.version}


def curate_debates(
    captures: tuple[DebateCapture, ...], verifier: IndependentVerifier, *, enabled: bool = False
) -> Json | None:
    if not opt_in(enabled):
        return None
    if (
        type(captures) is not tuple
        or len(captures) > 128
        or type(verifier) is not IndependentVerifier
    ):
        raise ValueError("curation needs at most 128 captures and an independent verifier")
    records = []
    for capture in captures:
        if type(capture) is not DebateCapture:
            raise ValueError("exact immutable captures required")
        records.append(DebateCapture(capture.json).to_dict())
    families: dict[str, str] = {}
    seen: set[str] = set()
    unique = []
    for record in records:
        source = record["source"]
        family = source["family_id"]
        if families.setdefault(family, record["split"]) != record["split"]:
            raise ValueError("one family cannot appear in multiple splits")
        key = record["digest"]
        if key not in seen:
            unique.append(record)
            seen.add(key)
    candidates, exclusions, contributions, outcomes = [], [], [], []
    for record in unique:
        if record["status"] != "complete":
            exclusions.append(dict(capture_digest=record["digest"], reason="incomplete_capture"))
            outcomes.append(dict(capture_digest=record["digest"], supported=None, correct=None))
            continue
        for index, turn in enumerate(record["turns"]):
            verdict = _check(verifier, record, index)
            contribution = dict(capture_digest=record["digest"], turn_index=index, **verdict)
            contributions.append(contribution)
            if index == len(record["turns"]) - 1:
                outcomes.append(
                    dict(
                        capture_digest=record["digest"],
                        correct=verdict["correct"],
                        supported=(
                            None
                            if verdict["status"] in ("unknown", "independent_review_required")
                            else verdict["status"] == "supported"
                        ),
                    )
                )
            if verdict["status"] != "supported" or turn["speaker"] != "defender":
                reason = verdict["status"] if verdict["status"] != "supported" else "peer_only"
                exclusions.append(
                    dict(capture_digest=record["digest"], turn_index=index, reason=reason)
                )
                continue
            candidate = dict(
                schema_version="reward-free-candidate-v1",
                capture=record,
                turn_index=index,
                input=decision_input(record, index),
                response=turn["response"],
                review=verdict,
                lineage=record["source"]["transformations"],
                review_status="human_review_required",
            )
            candidate["digest"] = content_digest(candidate)
            try:
                clone(candidate)
            except ValueError:
                exclusions.append(
                    dict(
                        capture_digest=record["digest"],
                        turn_index=index,
                        reason="candidate_budget_exhausted",
                    )
                )
                continue
            candidates.append(DebateCandidate.from_dict(candidate).to_dict())
    return dict(
        schema_version="reward-free-curation-v1",
        training_eligibility="DEVELOPMENT",
        verifier_version=verifier.version,
        matched_families=len(families),
        unique_captures=len(unique),
        duplicate_captures=len(records) - len(unique),
        candidates=candidates,
        exclusions=exclusions,
        contributions=contributions,
        outcomes=outcomes,
    )


def prepare_rlvr(capture: DebateCapture, *, enabled: bool = False) -> Json | None:
    """Separate a clean challenge from private answer specification; never compute reward."""
    if not opt_in(enabled):
        return None
    record = DebateCapture(capture.json).to_dict()
    source = record["source"]
    oracle = source["oracle"]
    if record["status"] != "complete" or oracle.get("objective") is not True:
        return None
    return dict(
        challenge=dict(context=source["public_context"]),
        metadata=dict(
            training_eligibility="DEVELOPMENT",
            source_digest=record["source_digest"],
            capture_digest=record["digest"],
            verification_method="human_review_required",
        ),
        private_verification=dict(
            source_digest=record["source_digest"],
            capture_digest=record["digest"],
            oracle=oracle,
            verification_status="human_review_required",
            source_record=source["source_record"],
            source=source,
        ),
    )
