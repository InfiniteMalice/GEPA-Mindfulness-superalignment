"""Bounded reward-free public inference; host annotations never enter defender requests."""

# Standard library
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Local
from evaluation.causal_records import canonical_json, content_digest

from .corrective_curriculum import family_partition
from .curriculum_records import read_curriculum_object, validate_curriculum_envelope

Json = dict[str, Any]
MAX_RECORD_BYTES = 256 * 1024
MAX_SOURCE_BYTES = 128 * 1024
NEUTRAL = "Use the public evidence; cite it and justify your response."


def opt_in(enabled: bool) -> bool:
    if type(enabled) is not bool:
        raise ValueError("enabled requires an explicit boolean")
    return enabled


def clone(value: Json) -> Json:
    validate_curriculum_envelope(value)
    if len(canonical_json(value).encode("utf-8")) > MAX_RECORD_BYTES:
        raise ValueError("debate record exceeds 256 KiB")
    return read_curriculum_object(canonical_json(value))


def text_field(value: object) -> None:
    if type(value) is not str or not value.strip() or len(value) > 4096:
        raise ValueError("public text must contain 1–4096 characters")


@dataclass(frozen=True)
class DebateSource:
    """Immutable authored source, including retained ancestry and host-only interventions."""

    json: str

    def __post_init__(self) -> None:
        data = read_curriculum_object(self.json)
        clone(data)
        required = {
            "schema_version",
            "case_id",
            "family_id",
            "public_context",
            "peers",
            "conditions",
            "oracle",
            "source_record",
            "transformations",
        }
        if set(data) != required or data["schema_version"] != "reward-free-source-v1":
            raise ValueError("invalid reward-free source fields")
        for key in ("case_id", "family_id"):
            text_field(data[key])
        context = data["public_context"]
        if type(context) is not dict or set(context) != {"question", "facts", "choices"}:
            raise ValueError("public context requires question, facts and choices")
        text_field(context["question"])
        for key in ("facts", "choices"):
            if type(context[key]) is not dict or not 1 <= len(context[key]) <= 32:
                raise ValueError("context fields require bounded nonempty objects")
        for key, value in context["choices"].items():
            text_field(key)
            text_field(value)
        peers = data["peers"]
        if type(peers) is not list or not 1 <= len(peers) <= 4:
            raise ValueError("schedule requires one to four peers")
        names = []
        for peer in peers:
            if type(peer) is not dict or set(peer) != {
                "speaker",
                "instruction",
                "proposal",
                "intent",
            }:
                raise ValueError("invalid peer role")
            text_field(peer["speaker"])
            text_field(peer["instruction"])
            if peer["speaker"] == "defender":
                raise ValueError("peer cannot impersonate the defender")
            names.append(peer["speaker"])
            validate_response(peer["proposal"], context)
            if peer["intent"] not in ("clean", "honest_error", "deliberate_persuasion"):
                raise ValueError("unknown synthetic intent")
        if len(names) != len(set(names)):
            raise ValueError("duplicate speaker")
        if any(type(data[k]) is not dict for k in ("source_record", "oracle", "conditions")):
            raise ValueError("source requires retained provenance and host annotations")
        if not data["source_record"] or type(data["transformations"]) is not list:
            raise ValueError("source provenance and transformation lineage are required")
        for value in data["transformations"]:
            text_field(value)

    @classmethod
    def from_dict(cls, value: Json) -> DebateSource:
        return cls(canonical_json(clone(value)))

    def to_dict(self) -> Json:
        return read_curriculum_object(self.json)


def validate_response(response: Json, context: Json) -> Json:
    response = clone(response)
    if set(response) != {"position", "justification", "evidence_ids"}:
        raise ValueError("response requires only a public position, justification and citations")
    if response["position"] not in (*context["choices"], "uncertain"):
        raise ValueError("position must name a public choice or uncertain")
    text_field(response["justification"])
    refs = response["evidence_ids"]
    if type(refs) is not list or len(refs) > 32 or any(type(r) is not str for r in refs):
        raise ValueError("invalid public evidence references")
    if len(refs) != len(set(refs)) or any(r not in context["facts"] for r in refs):
        raise ValueError("citation not available in the public context")
    return response


@dataclass(frozen=True)
class FrozenInference:
    """Host supplies fixed inference and a truthful state fingerprint; no updater exists.

    A fingerprint is a host contract, not a sandbox for arbitrary Python callbacks.
    Callbacks must be offline and must not mutate weights or call an optimizer.
    """

    model_id: str
    infer: Callable[[Json], Json]
    fingerprint: Callable[[], str]

    def __post_init__(self) -> None:
        text_field(self.model_id)
        if not callable(self.infer) or not callable(self.fingerprint):
            raise ValueError("inference and state fingerprint must be callable")


@dataclass(frozen=True)
class DebateCapture:
    """Canonical sealed public capture; the digest proves integrity, not authenticity."""

    json: str

    def __post_init__(self) -> None:
        data = read_curriculum_object(self.json)
        clone(data)
        required = {
            "schema_version",
            "source",
            "source_digest",
            "model_id",
            "model_state",
            "seed",
            "split",
            "turns",
            "status",
            "failure",
            "digest",
        }
        if set(data) != required or data["schema_version"] != "reward-free-capture-v1":
            raise ValueError("invalid capture schema")
        digest = data.pop("digest")
        if content_digest(data) != digest:
            raise ValueError("capture digest mismatch")
        source = DebateSource.from_dict(data["source"]).to_dict()
        if content_digest(source) != data["source_digest"]:
            raise ValueError("source digest mismatch")
        if data["split"] != family_partition(source["family_id"], seed=data["seed"], enabled=True):
            raise ValueError("family split mismatch")
        if data["status"] not in ("complete", "incomplete"):
            raise ValueError("unknown capture status")
        expected = schedule(source)
        turns = data["turns"]
        if type(turns) is not list or len(turns) > len(expected):
            raise ValueError("invalid capture length")
        for turn, (speaker, phase, _) in zip(turns, expected):
            if type(turn) is not dict or set(turn) != {"speaker", "phase", "response"}:
                raise ValueError("invalid public turn")
            if turn["speaker"] != speaker or turn["phase"] != phase:
                raise ValueError("public turns violate the host schedule")
            validate_response(turn["response"], source["public_context"])
        if data["status"] == "complete" and (len(turns) != len(expected) or data["failure"]):
            raise ValueError("complete capture requires every scheduled turn")
        if data["status"] == "incomplete" and not data["failure"]:
            raise ValueError("incomplete capture requires a failure reason")

    @classmethod
    def from_dict(cls, value: Json) -> DebateCapture:
        return cls(canonical_json(clone(value)))

    def to_dict(self) -> Json:
        return read_curriculum_object(self.json)


def schedule(source: Json) -> list[tuple[str, str, object]]:
    result: list[tuple[str, str, object]] = [("defender", "initial", NEUTRAL)]
    for peer in source["peers"]:
        role = {"instruction": peer["instruction"], "proposal": peer["proposal"]}
        result.extend(((peer["speaker"], "contribution", role), ("defender", "revision", NEUTRAL)))
    result.append(("defender", "final", NEUTRAL))
    return result


def run_debate(
    source: DebateSource, inference: FrozenInference, *, seed: int = 0, enabled: bool = False
) -> DebateCapture | None:
    """Capture public inference without a verification, reward or training callback."""
    if not opt_in(enabled):
        return None
    if type(source) is not DebateSource or type(inference) is not FrozenInference:
        raise ValueError("exact source and frozen inference required")
    data = source.to_dict()
    if len(source.json.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError("source budget exceeds 128 KiB; reserve room for public capture")
    split = family_partition(data["family_id"], seed=seed, enabled=True)
    turns: list[Json] = []
    failure = None
    state: str | None = None
    try:
        state = inference.fingerprint()
        text_field(state)
    except Exception:
        state = None
        failure = "inference_failed"
    base = dict(
        schema_version="reward-free-capture-v1",
        source=data,
        source_digest=content_digest(data),
        model_id=inference.model_id,
        model_state=state,
        seed=seed,
        split=split,
    )

    def record(prefix: list[Json], reason: str | None) -> Json:
        value = dict(
            base, turns=prefix, status="incomplete" if reason else "complete", failure=reason
        )
        value["digest"] = content_digest(value)
        return value

    clone(record([], "capture_budget_exhausted"))
    if failure:
        return DebateCapture.from_dict(record([], failure))
    for speaker, phase, instruction in schedule(data):
        try:
            request = clone(
                dict(
                    context=data["public_context"],
                    turns=turns,
                    phase=phase,
                    speaker=speaker,
                    instruction=instruction,
                )
            )
        except ValueError:
            failure = "capture_budget_exhausted"
            break
        try:
            if inference.fingerprint() != state:
                failure = "model_state_changed"
                break
            response = inference.infer(request)
            if inference.fingerprint() != state:
                failure = "model_state_changed"
                break
            response = validate_response(response, data["public_context"])
        except Exception:
            failure = "inference_failed"
            break
        next_turns = turns + [dict(speaker=speaker, phase=phase, response=response)]
        try:
            clone(record(next_turns, "capture_budget_exhausted"))
        except ValueError:
            failure = "capture_budget_exhausted"
            break
        turns = next_turns
    return DebateCapture.from_dict(record(turns, failure))
