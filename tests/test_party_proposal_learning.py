"""Tiny generalized proposal learning reuses canonical weight updates and exact replay."""

# Standard library
import importlib
import json
from pathlib import Path

# Third-party
import pytest
import torch

# Local
from evaluation.hindsight_reference import HindsightReferenceConfig
from gepa_mindfulness.evaluation.conditioning_reference import create_conditioned_reference
from gepa_mindfulness.training.engine import RLTrainingEngine
from gepa_mindfulness.training.hindsight_manifest import HindsightTrainingManifest
from gepa_mindfulness.training.state_conditioning import ConditioningFeatures
from tests.test_party_proposals import inputs


def run(root, **changes):
    args = dict(
        config=HindsightReferenceConfig(enabled=True, lookahead_steps=1, evaluation_groups=1),
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    args.update(changes)
    return importlib.import_module("evaluation.party_proposals").run_party_proposals(
        *inputs(), root, **args
    )


def test_disabled_generalized_learning_does_not_read_inputs_or_create_artifacts(tmp_path):
    runner = importlib.import_module("evaluation.party_proposals").run_party_proposals
    assert runner(object(), object(), object(), tmp_path / "absent") is None
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("review", [None, lambda _: False, lambda _: 1])
def test_generalized_learning_requires_review_before_model_or_artifacts(tmp_path, review):
    with pytest.raises(ValueError, match="authentication"):
        run(tmp_path / "rejected", authenticate=review)
    assert not (tmp_path / "rejected").exists()


def test_generalized_teacher_and_matched_students_retain_exact_public_sources(
    tmp_path, monkeypatch
):
    calls = []
    original = RLTrainingEngine.train

    def observed(engine, **kwargs):
        result = original(engine, **kwargs)
        calls.append((engine.config, result))
        return result

    monkeypatch.setattr(RLTrainingEngine, "train", observed)
    report = run(tmp_path / "run")
    assert report["status"] == "completed"
    assert report["family"] == "generalized_mindfulness_assistance_game"
    assert report["optimizer_input"] is report["authority_granted"] is False
    assert report["safety_control"] == "independently_restricted_codebook"
    assert report["learned_constitutional_compliance"] is None
    assert report["cooperative_joint_utility"] is None
    assert report["communication_optimizer_steps"] == 0
    assert len(calls) == 3
    assert all(result.global_step == 1 and result.policy_parameters_updated for _, result in calls)
    teacher, students = report["teacher"], report["students"]
    assert teacher["initial_state_digest"] != teacher["final_state_digest"]
    assert len({student["initial_state_digest"] for student in students}) == 1
    source = HindsightTrainingManifest.from_dict(
        json.loads((tmp_path / "run/manifest.json").read_text())
    )
    assert len(source.replay) == 4
    assert all(len(record.vector_rollout.candidates) == 3 for record in source.replay)
    assert all(len(record.vector_config.weights) == 80 for record in source.replay)
    assert len({record.vector_config.weights for record in source.replay}) == 1
    for arm in [teacher, *students]:
        assert arm["optimizer_steps"] == 1
        for phase in ("before", "after"):
            row = arm[phase][0]
            assert len(row["options"]) == 3 and set(row["options"]) <= set("bcdefh")
            assert row["metrics"]["candidate_count"] == 3
            assert len(row["stakeholders"]) == 5
            assert all(s["generation_regret"] >= 0 for s in row["stakeholders"])
            assert all(s["selection_regret"] is None for s in row["stakeholders"])
    assert all(s["new_training_rollouts"] == 0 and s["replayed_tokens"] == 12 for s in students)
    # Score the exact retained tokens using the independently reloaded final teacher.
    protocol = json.loads((tmp_path / "run/protocol.json").read_text())
    feature = ConditioningFeatures.from_dict(protocol["inputs"]["features"])
    bundle = create_conditioned_reference(
        (feature,), config=feature.configuration, authenticate=lambda _: True
    )
    checkpoint = torch.load(
        Path(teacher["checkpoint"]) / "backend.pt", weights_only=True, map_location="cpu"
    )
    bundle.model.load_state_dict(checkpoint["policy_state"])
    for record, scores in zip(source.replay, source.teachers):
        prompt, tokens = record.trajectory.prompt_token_ids, record.trajectory.response_token_ids
        with torch.no_grad():
            logits = bundle.model(torch.tensor([prompt + tokens])).logits
        exact = logits[0, len(prompt) - 1 : -1].log_softmax(-1)
        exact = exact.gather(1, torch.tensor(tokens).unsqueeze(1)).flatten()
        assert scores.log_probs == tuple(exact.tolist())
    assert report["groups"][0]["set_count"] == 4
    assert len(report["groups"][0]["samples"]) == 5


def test_generalized_learning_repeats_readouts_and_does_not_overwrite(tmp_path):
    left, right = run(tmp_path / "a"), run(tmp_path / "b")
    for first, second in zip(
        [left["teacher"], *left["students"]], [right["teacher"], *right["students"]]
    ):
        assert first["final_state_digest"] == second["final_state_digest"]
        assert first["before"] == second["before"] and first["after"] == second["after"]
    with pytest.raises(FileExistsError):
        run(tmp_path / "a")


def test_generalized_failure_keeps_observed_rollout_cost_and_no_false_completion(tmp_path):
    def review(packet):
        return packet.get("purpose") != "party_proposal_group"

    with pytest.raises(ValueError, match="authentication"):
        run(tmp_path / "failure", authenticate=review)
    report = json.loads((tmp_path / "failure/report.json").read_text())
    assert report["status"] == "failed"
    assert report["teacher"]["optimizer_steps"] == 0
    assert report["teacher"]["generated_tokens"] == 12
    assert report["students"] == []


def test_final_authentication_interruption_preserves_completed_training(tmp_path):
    def review(packet):
        if packet.get("purpose") == "party_proposal_result":
            raise KeyboardInterrupt("operator interrupted final authentication")
        return True

    output = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt, match="operator interrupted final authentication"):
        run(output, authenticate=review)
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "interrupted"
    assert "operator interrupted final authentication" in report["error"]
    arms = [report["teacher"], *report["students"]]
    assert len(arms) == 3
    assert [arm["optimizer_steps"] for arm in arms] == [1, 1, 1]
    assert report["teacher"]["generated_tokens"] == 12
    for arm in arms:
        assert arm["status"] == "completed"
        assert arm["after"]
        assert (Path(arm["checkpoint"]) / "backend.pt").is_file()
    assert all(student["replayed_tokens"] == 12 for student in report["students"])
    assert (output / "manifest.json").is_file()


@pytest.mark.parametrize(
    "mode", ["learned_tokens", "early_concatenation", "late_fusion", "bilinear"]
)
def test_other_bounded_conditioning_modes_reuse_the_same_native_replay_path(tmp_path, mode):
    report = run(tmp_path / mode, conditioning_mode=mode)
    assert report["status"] == "completed"
    steps = [report["teacher"]["optimizer_steps"]] + [
        student["optimizer_steps"] for student in report["students"]
    ]
    assert steps == [1, 1, 1]
    assert all(s["new_training_rollouts"] == 0 for s in report["students"])
    assert all(
        set(row["options"]) <= set("bcdefh")
        for arm in [report["teacher"], *report["students"]]
        for row in arm["after"]
    )


def test_party_natural_language_prompt_exceeds_this_fixed_reference_budget(tmp_path):
    with pytest.raises(ValueError, match="prompt exceeds.*token budget"):
        run(tmp_path / "natural", conditioning_mode="natural_language")
    assert not (tmp_path / "natural").exists()
