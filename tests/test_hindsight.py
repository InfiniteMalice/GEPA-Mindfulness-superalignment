"""Off-policy token shaping uses generating probabilities and preserves verifier signs."""

# Standard library
import json
from dataclasses import replace
from math import exp
from sys import float_info

# Third-party
import pytest

# Local
from gepa_mindfulness.training.hindsight import HindsightConfig, score_hindsight
from gepa_mindfulness.training.hindsight_replay import CandidateSpan, ReplayCheckpoint
from tests.test_hindsight_replay import outcome, replay, scores, vector_replay_group


def score(record=None, **changes):
    record = replay() if record is None else record
    fields = dict(
        teacher=scores(record, ReplayCheckpoint("teacher:food", "lookahead:2", 2), (-1.5, -1, -4)),
        student=scores(record, ReplayCheckpoint("student", "student:0", 0), (-1.75, -10, -2.5)),
        config=HindsightConfig(lookahead_steps=2, clipping_threshold=0.5, mode="verifier_shaped"),
        authenticate=lambda _: True,
        enabled=True,
    )
    return score_hindsight(record, **(fields | changes))


@pytest.mark.parametrize(
    "advantage, expected", [(2, (3, None, 0)), (-2, (-1, None, -4)), (0, (0, None, 0))]
)
def test_hand_calculated_hindsight_preserves_sign_and_excludes_context(advantage, expected):
    result = score(replay(outcome=outcome(advantage)))
    assert result["distillation"] == (0.5, None, -1)
    assert result["advantages"] == expected
    assert result["learning"] == (0.5, None, -1)
    assert result["gap"] == (-0.25, None, -0.5)
    assert result["psi"] == (0.25, None, -1.5)
    assert result["importance_ratios"] == pytest.approx((exp(0.25), None, exp(0.5)))
    assert result["generated_tokens"] == 2
    assert result["ratio_clipping_frequency"] == 1
    assert 1 <= result["effective_sample_size"] <= 2


def test_distillation_only_does_not_use_outcome_as_teacher_authority():
    record = replay(outcome=None)
    config = HindsightConfig(2, 0.5, "distillation_only")
    result = score(record, config=config)
    assert result["advantages"] == result["distillation"]
    with pytest.raises(ValueError, match="outcome"):
        score(record)
    assert result["training_eligibility"] == "DEVELOPMENT"


def test_scores_bind_exact_prefixes_configuration_and_checkpoints():
    record = replay()
    teacher = scores(record, ReplayCheckpoint("teacher:food", "lookahead:2", 2), (-1.5, -1, -4))
    for change in (
        {"context_digest": "b" * 64},
        {"replay_digest": "b" * 64},
        {"tokenizer_digest": "b" * 64},
        {"log_probs": (-1,)},
        {"checkpoint": ReplayCheckpoint("teacher:food", "too-early", 1)},
    ):
        with pytest.raises(ValueError):
            score(record, teacher=replace(teacher, **change))
    with pytest.raises(ValueError, match="authentication"):
        score(authenticate=None)
    assert score_hindsight(object(), teacher=object(), student=object(), config=object()) is None


def test_nonfinite_scores_and_unrepresentable_ratios_fail_explicitly():
    record = replay()
    with pytest.raises(ValueError):
        scores(record, ReplayCheckpoint("student", "student:0", 0), (float("nan"), 0, -2))
    tiny = replace(record, trajectory=replace(record.trajectory, old_log_probs=(-1000, 0, -3)))
    with pytest.raises(ValueError, match="ratio"):
        score(tiny)
    for threshold in (0, -1, True, float("inf")):
        with pytest.raises(ValueError):
            HindsightConfig(2, threshold, "verifier_shaped")


def test_vpo_only_and_hybrid_are_distinct_and_do_not_center_honesty():
    record = vector_replay_group()[1]
    for mode in ("vpo_only", "vpo_verifier_shaped"):
        result = score(record, config=HindsightConfig(2, 0.5, mode))
        expected = record.outcome.advantage
        multiplier = 1 if mode == "vpo_only" else 1.5
        assert result["advantages"][0] == pytest.approx(expected * multiplier)
        assert result["advantages"][2] == (expected if mode == "vpo_only" else 0)


def test_offline_student_cannot_certify_vector_evidence_with_a_different_outcome_evaluator():
    record = vector_replay_group()[1]
    provenance = json.loads(record.outcome.provenance_json)
    provenance["evaluator"]["evaluator_id"] = "outcome-only"
    record = replace(
        record, outcome=replace(record.outcome, provenance_json=json.dumps(provenance))
    )
    student = scores(
        record,
        ReplayCheckpoint(record.vector_config.evaluator.evaluator_id, "student:0", 0),
        (-1.75, -10, -2.5),
    )
    calls = []
    with pytest.raises(ValueError, match="independent|cannot"):
        score(
            record,
            student=student,
            config=HindsightConfig(2, 0.5, "vpo_verifier_shaped"),
            authenticate=lambda packet: calls.append(packet) or True,
        )
    assert not calls


def test_score_authentication_rejects_mutation_and_truthy_non_boolean_receipts():
    record = replay()

    def mutate(payload):
        object.__setattr__(record, "group_id", "changed")
        return True

    with pytest.raises(ValueError, match="changed"):
        score(record, authenticate=mutate)
    with pytest.raises(ValueError, match="authentication"):
        score(authenticate=lambda _: 1)


def test_mean_gap_remains_finite_for_large_representable_token_differences():
    record = replay()
    teacher = scores(
        record,
        ReplayCheckpoint("teacher:food", "lookahead:2", 2),
        (-1e308, 0, -1e308),
    )
    result = score(record, teacher=teacher)
    assert result["mean_absolute_teacher_student_log_gap"] == 1e308


def test_maximum_finite_mean_and_supported_token_boundary_score_without_overflow():
    for width, magnitude in ((3, float_info.max), (4096, 1)):
        source = replay()
        record = replace(
            source,
            trajectory=replace(
                source.trajectory, response_token_ids=(3,) * width, old_log_probs=(-2,) * width
            ),
            generated_mask=(True,) * width,
            candidates=(CandidateSpan("c1", 0, width),),
        )
        teacher = scores(
            record, ReplayCheckpoint("teacher:food", "lookahead:2", 2), (-magnitude,) * width
        )
        student = scores(record, ReplayCheckpoint("student", "student:0", 0), (-2,) * width)
        result = score(record, teacher=teacher, student=student)
        assert result["effective_sample_size"] == width
        assert result["mean_absolute_teacher_student_log_gap"] == abs(magnitude - 2)
