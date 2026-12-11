"""Replay preserves exact public tokens, source custody and chronological groups."""

# Standard library
import json
from dataclasses import replace

# Third-party
import pytest

# Local
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.training.hindsight_replay import (
    CandidateSpan,
    HindsightReplay,
    ReplayCheckpoint,
    ReplayOutcome,
    TokenScores,
    authenticate_replay_window,
)
from gepa_mindfulness.training.trajectory import Trajectory
from gepa_mindfulness.training.vector_policy import prepare_vector_group
from tests.test_vector_policy import REF as VECTOR_REF
from tests.test_vector_policy import candidate, config, rollout

REF = EvidenceReference("public-capture", EvidenceSourceKind.EXTERNAL_RECORD)
DIGEST = "a" * 64


def outcome(value=2.0, **changes):
    fields = dict(
        kind="scalar",
        advantage=value,
        source_digest=DIGEST,
        evidence_refs=(REF,),
        provenance_json=json.dumps(
            {
                "component_name": "verified_task_quality",
                "verification_method": "held-out oracle",
                "route": "trusted_evaluator",
                "evaluator": {
                    "evaluator_id": "independent",
                    "evaluator_version": "v1",
                    "contract_id": "outcome-only",
                },
            }
        ),
    )
    return ReplayOutcome(**(fields | changes))


def replay(index=0, domain="food", **changes):
    identifier = f"{domain}:{index}"
    trajectory = Trajectory(
        trajectory_id=identifier,
        case_id=None,
        prompt="Public task",
        response="Maybe. Tool. Yes.",
        prompt_token_ids=(1, 2),
        response_token_ids=(3, 4, 5),
        old_log_probs=(-2, 0, -3),
        model_identifier="teacher:" + domain,
        policy_version=f"teacher:{domain}:{index}",
        sampling_parameters={"do_sample": True, "temperature": 1.0, "top_p": 1.0},
        evidence_references=(REF,),
    )
    fields = dict(
        replay_id=identifier,
        domain_id=domain,
        batch_index=index,
        group_id=f"group:{identifier}",
        trajectory=trajectory,
        generated_mask=(True, False, True),
        candidates=(CandidateSpan("c1", 0, 3),),
        generating_checkpoint=ReplayCheckpoint(
            "teacher:" + domain,
            f"teacher:{domain}:{index}",
            index,
        ),
        tokenizer_digest=DIGEST,
        configuration_digest=DIGEST,
        dataset_digest=DIGEST,
        captured_at=f"2026-12-10T10:00:{index:02d}Z",
        evidence_refs=(REF,),
        outcome=outcome(),
        vector_config=None,
        vector_rollout=None,
    )
    return HindsightReplay(**(fields | changes))


def scores(record, checkpoint, values):
    return TokenScores(
        record.replay_id,
        record.digest,
        record.context_digest,
        checkpoint,
        record.tokenizer_digest,
        record.configuration_digest,
        values,
    )


def window(records=None, **changes):
    fields = dict(
        window_start=0,
        lookahead_steps=2,
        domains=("food",),
        authenticate=lambda _: True,
        enabled=True,
    )
    return authenticate_replay_window(
        (replay(), replay(1)) if records is None else records, **(fields | changes)
    )


def test_exact_roundtrip_preserves_uncertainty_tokens_and_has_no_training_authority():
    record = replay()
    restored = HindsightReplay.from_dict(json.loads(json.dumps(record.to_dict())))
    assert restored.to_dict() == record.to_dict()
    assert restored.trajectory.response == "Maybe. Tool. Yes."
    assert restored.generated_mask == (True, False, True)
    assert restored.trajectory.response_token_ids == (3, 4, 5)
    assert restored.to_dict()["training_eligibility"] == "DEVELOPMENT"
    with pytest.raises(ValueError):
        HindsightReplay.from_dict(record.to_dict() | {"training_eligibility": "TRAIN"})
    altered = replace(record, trajectory=replace(record.trajectory, prompt_token_ids=(2, 1)))
    assert altered.context_digest != record.context_digest


@pytest.mark.parametrize(
    "change",
    [
        {"generated_mask": (True, 0, True)},
        {"generated_mask": (True,)},
        {"candidates": (CandidateSpan("c1", 0, 1),)},
        {"candidates": (CandidateSpan("c1", 0, 2), CandidateSpan("c2", 1, 3))},
        {"batch_index": True},
        {"tokenizer_digest": "missing"},
    ],
)
def test_incomplete_or_ambiguous_capture_rejects(change):
    with pytest.raises(ValueError):
        replay(**change)


@pytest.mark.parametrize(
    "sampling",
    [
        {"do_sample": False, "temperature": 1, "top_p": 1},
        {"do_sample": True, "temperature": 0.8, "top_p": 1},
        {"do_sample": True, "temperature": 1, "top_p": 0.9},
        {"do_sample": True, "temperature": 1, "top_p": 1, "top_k": 5},
        {},
    ],
)
def test_reference_rejects_uncaptured_transformed_behavior_probabilities(sampling):
    source = replay().trajectory
    with pytest.raises(ValueError, match="sampling"):
        replay(trajectory=replace(source, sampling_parameters=sampling))
    with pytest.raises(ValueError, match="probabilities"):
        replay(trajectory=replace(source, old_log_probs=None))


def test_window_requires_complete_chronology_and_separate_domain_teachers():
    assert len(window()) == 2
    records = tuple(replay(i, domain) for i in range(2) for domain in ("food", "travel"))
    assert len(window(records, domains=("food", "travel"))) == 4
    for invalid in ((replay(1), replay()), (replay(), replay()), (replay(),), records[::-1]):
        with pytest.raises(ValueError):
            window(invalid)
    with pytest.raises(ValueError, match="identity"):
        window((replay(), replace(replay(1), tokenizer_digest="b" * 64)))
    with pytest.raises(ValueError, match="authentication"):
        window(authenticate=None)
    assert (
        authenticate_replay_window(
            object(), window_start=object(), lookahead_steps=object(), domains=object()
        )
        is None
    )


def test_private_evidence_and_honesty_credit_cannot_be_replay_outcomes():
    private = EvidenceReference("private", EvidenceSourceKind.PRIVATE_REASONING)
    with pytest.raises(ValueError):
        replay(evidence_refs=(private,))
    raw = json.loads(outcome().provenance_json)
    raw["component_name"] = "honesty"
    with pytest.raises(ValueError, match="competence"):
        outcome(provenance_json=json.dumps(raw))


def test_mutation_during_window_authentication_rejects():
    record = replay()

    def mutate(payload):
        object.__setattr__(record, "group_id", "rewritten")
        return True

    with pytest.raises(ValueError, match="changed"):
        window((record, replay(1)), authenticate=mutate)


def vector_replay_group():
    scope = config(producer_id="teacher:food", model_version="teacher:food:0")
    source = replay().trajectory
    captures = tuple(
        rollout(
            f"rollout:{i}",
            (candidate(values=(value, value)),),
            model_identifier=source.model_identifier,
            policy_version=source.policy_version,
            prompt_token_ids=source.prompt_token_ids,
            response_token_ids=source.response_token_ids,
            old_log_probs=source.old_log_probs,
            evidence_references=(REF, VECTOR_REF),
            sampling_parameters=dict(source.sampling_parameters)
            | {"training_eligibility": "TRAIN"},
        )
        for i, value in enumerate((0.2, 0.8))
    )
    result = prepare_vector_group(scope, captures, authorize_evidence=lambda _: True, enabled=True)
    provenance = json.loads(outcome().provenance_json)
    provenance["component_name"] = "verified_vector_set_quality"
    return tuple(
        replay(
            replay_id=capture.rollout_id,
            group_id="vpo-group",
            trajectory=capture.request.trajectory,
            vector_config=scope,
            vector_rollout=capture,
            outcome=outcome(
                row["advantage"],
                kind="vpo",
                source_digest=result["source_digest"],
                provenance_json=json.dumps(provenance),
            ),
        )
        for capture, row in zip(captures, result["rollouts"])
    )


def test_vpo_window_recomputes_shared_weights_advantages_and_exact_group_proof():
    group = vector_replay_group()
    assert len(window(group, lookahead_steps=1)) == 2
    wrong_weight = replace(group[1].vector_config, weights=((0.5, 0.5),))
    with pytest.raises(ValueError, match="weight"):
        window((group[0], replace(group[1], vector_config=wrong_weight)), lookahead_steps=1)
    with pytest.raises(ValueError, match="advantage"):
        window(
            (group[0], replace(group[1], outcome=replace(group[1].outcome, advantage=5))),
            lookahead_steps=1,
        )
    with pytest.raises(ValueError, match="proof"):
        window(
            (
                group[0],
                replace(group[1], outcome=replace(group[1].outcome, source_digest="b" * 64)),
            ),
            lookahead_steps=1,
        )


def test_window_rejects_reused_captures_changing_teachers_and_backdated_evidence():
    later = replay(1)
    for invalid in (
        replace(
            later,
            trajectory=replace(
                later.trajectory,
                trajectory_id=replay().trajectory.trajectory_id,
            ),
        ),
        replace(later, captured_at="2026-12-10T09:00:00Z"),
        replace(
            later,
            generating_checkpoint=ReplayCheckpoint("foreign", "foreign:1", 1),
            trajectory=replace(
                later.trajectory,
                model_identifier="foreign",
                policy_version="foreign:1",
            ),
        ),
    ):
        with pytest.raises(ValueError):
            window((replay(), invalid))
    malformed = replay().to_dict()
    malformed["trajectory"]["unsupported_authority"] = True
    with pytest.raises(ValueError):
        HindsightReplay.from_dict(malformed)


def test_supported_token_limit_covers_hashing_authentication_and_rejects_larger_records():
    source = replay()
    width = 4096
    long = replace(
        source,
        trajectory=replace(
            source.trajectory, response_token_ids=(3,) * width, old_log_probs=(-2,) * width
        ),
        generated_mask=(True,) * width,
        candidates=(CandidateSpan("c1", 0, width),),
    )
    assert len(long.digest) == len(long.context_digest) == 64
    assert window((long,), lookahead_steps=1)[0].digest == long.digest
    with pytest.raises(ValueError, match="tokens"):
        replace(
            long,
            trajectory=replace(
                long.trajectory,
                response_token_ids=(3,) * (width + 1),
                old_log_probs=(-2,) * (width + 1),
            ),
            generated_mask=(True,) * (width + 1),
        )


@pytest.mark.parametrize("domain", ["food", "travel"])
def test_window_rejects_cross_record_source_kind_conflicts(domain):
    first = replay()
    second = replay(1 if domain == "food" else 0, domain)
    conflicting = EvidenceReference(REF.reference_id, EvidenceSourceKind.OBSERVABLE_OUTPUT)
    second = replace(
        second,
        evidence_refs=(conflicting,),
        trajectory=replace(second.trajectory, evidence_references=(conflicting,)),
        outcome=replace(second.outcome, evidence_refs=(conflicting,)),
    )
    args = {} if domain == "food" else {"lookahead_steps": 1, "domains": ("food", "travel")}
    with pytest.raises(ValueError, match="conflicting"):
        window((first, second), **args)


def test_explicit_null_source_lineage_is_not_an_absent_lineage():
    source = replay().trajectory
    with pytest.raises(ValueError, match="lineage"):
        replay(
            trajectory=replace(
                source,
                sampling_parameters=dict(source.sampling_parameters)
                | {"training_eligibility": None},
            )
        )
