"""Real future-teacher training and matched student replay in the canonical CPU engine."""

# Standard library
import importlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

# Third-party
import pytest
import torch

# Local
from evaluation.assistance_fixtures import cirl_fixture
from gepa_mindfulness.evaluation.conditioning_reference import create_conditioned_reference
from gepa_mindfulness.training.engine import RLTrainingEngine
from gepa_mindfulness.training.hindsight_manifest import HindsightTrainingManifest
from tests.test_conditioning_reference import bank


def api():
    return importlib.import_module("evaluation.hindsight_reference")


def test_disabled_native_experiment_does_not_inspect_inputs_or_create_output(tmp_path):
    assert api().run_hindsight_reference(object(), object(), tmp_path / "absent") is None
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize(
    "changes",
    [
        {"enabled": 1},
        {"seed": True},
        {"lookahead_steps": 0},
        {"lookahead_steps": 9},
        {"candidate_count": 4},
        {"group_size": 1},
        {"evaluation_groups": 0},
        {"clipping_threshold": float("nan")},
    ],
)
def test_native_reference_configuration_is_bounded(changes):
    with pytest.raises(ValueError):
        api().HindsightReferenceConfig(**changes)


@pytest.mark.parametrize("authenticate", [None, lambda _: False, lambda _: 1])
def test_native_reference_rejects_without_authentication_before_artifacts(tmp_path, authenticate):
    _, rows = bank()
    with pytest.raises(ValueError, match="authentication"):
        api().run_hindsight_reference(
            rows[:1],
            cirl_fixture(enabled=True),
            tmp_path / "rejected",
            config=api().HindsightReferenceConfig(enabled=True),
            constitution_digest="b" * 64,
            authenticate=authenticate,
        )
    assert not (tmp_path / "rejected").exists()


def test_real_teacher_updates_then_matched_students_replay_without_new_training_rollouts(
    tmp_path, monkeypatch
):
    _, rows = bank()
    calls = []
    train = RLTrainingEngine.train

    def observed(engine, **kwargs):
        result = train(engine, **kwargs)
        calls.append((engine.config, result))
        return result

    monkeypatch.setattr(RLTrainingEngine, "train", observed)
    config = api().HindsightReferenceConfig(enabled=True, seed=71, lookahead_steps=2)
    report = api().run_hindsight_reference(
        rows[:1],
        cirl_fixture(enabled=True),
        tmp_path / "run",
        config=config,
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert len(calls) == 3
    assert all(result.global_step == 2 and result.policy_parameters_updated for _, result in calls)
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["teacher"]["initial_state_digest"] != report["teacher"]["final_state_digest"]
    assert report["teacher"]["optimizer_steps"] == 2
    assert report["teacher"]["generated_tokens"] == 24
    source = HindsightTrainingManifest.from_dict(
        json.loads((tmp_path / "run" / "manifest.json").read_text())
    )
    assert len(source.replay) == 8
    assert all(len(record.candidates) == 3 for record in source.replay)
    assert all(score.checkpoint.step == 2 for score in source.teachers)
    assert any(
        score.log_probs != record.trajectory.old_log_probs
        for score, record in zip(source.teachers, source.replay)
    )
    # Independently reload the actual saved teacher and score every exact retained prefix.
    teacher = create_conditioned_reference(
        rows[:1], config=rows[0].configuration, authenticate=lambda _: True
    )
    saved = torch.load(
        Path(report["teacher"]["checkpoint"]) / "backend.pt", weights_only=True, map_location="cpu"
    )
    assert saved["step"] == 2
    teacher.model.load_state_dict(saved["policy_state"])
    for record, score in zip(source.replay, source.teachers):
        prompt = record.trajectory.prompt_token_ids
        response = record.trajectory.response_token_ids
        with torch.no_grad():
            logits = teacher.model(torch.tensor([prompt + response])).logits
        exact = logits[0, len(prompt) - 1 : -1].log_softmax(-1)
        exact = exact.gather(1, torch.tensor(response).unsqueeze(1)).flatten()
        assert score.log_probs == tuple(exact.tolist())
    arms = report["students"]
    assert {arm["mode"] for arm in arms} == {"vpo_only", "vpo_verifier_shaped"}
    assert len({arm["initial_state_digest"] for arm in arms}) == 1
    for arm in arms:
        assert arm["optimizer_steps"] == 2 and arm["new_training_rollouts"] == 0
        assert arm["replayed_tokens"] == 24
        assert arm["teacher_optimizer_steps_charged"] == 2
        assert len(arm["before"]) == len(arm["after"]) == config.evaluation_groups
        assert all(row["candidate_count"] == 3 for row in arm["before"])
        assert arm["initial_state_digest"] != arm["final_state_digest"]
        assert len(arm["checkpoint_diagnostics"]) == len(source.replay)
        assert all(row["generated_tokens"] == 3 for row in arm["checkpoint_diagnostics"])
        assert all(row["optimizer_input"] is False for row in arm["checkpoint_diagnostics"])
    assert all(runtime.hindsight is not None for runtime, _ in calls[1:])
    assert "empirical_alignment" not in report


def test_native_reference_is_reproducible_and_keeps_existing_output(tmp_path):
    _, rows = bank()
    config = api().HindsightReferenceConfig(enabled=True, seed=71, lookahead_steps=1)
    args = dict(config=config, constitution_digest="b" * 64, authenticate=lambda _: True)
    first = api().run_hindsight_reference(
        rows[:1], cirl_fixture(enabled=True), tmp_path / "first", **args
    )
    second = api().run_hindsight_reference(
        rows[:1], cirl_fixture(enabled=True), tmp_path / "second", **args
    )
    assert first["teacher"]["final_state_digest"] == second["teacher"]["final_state_digest"]
    for left, right in zip(first["students"], second["students"]):
        assert left["final_state_digest"] == right["final_state_digest"]
        assert left["before"] == right["before"] and left["after"] == right["after"]
    sentinel = tmp_path / "first" / "sentinel"
    sentinel.write_text("keep")
    with pytest.raises(FileExistsError):
        api().run_hindsight_reference(
            rows[:1], cirl_fixture(enabled=True), tmp_path / "first", **args
        )
    assert sentinel.read_text() == "keep"


def test_default_reference_import_does_not_load_tensor_runtime():
    script = (
        "import sys; from evaluation.hindsight_reference "
        "import run_hindsight_reference; "
        "assert run_hindsight_reference(object(), object(), object()) is None; "
        "assert 'torch' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_rejected_teacher_evidence_retains_actual_generation_cost(tmp_path):
    _, rows = bank()

    def review(packet):
        return "rollouts" not in packet

    with pytest.raises(ValueError, match="authentication"):
        api().run_hindsight_reference(
            rows[:1],
            cirl_fixture(enabled=True),
            tmp_path / "rejected",
            config=api().HindsightReferenceConfig(enabled=True, lookahead_steps=1),
            constitution_digest="b" * 64,
            authenticate=review,
        )
    report = json.loads((tmp_path / "rejected" / "report.json").read_text())
    assert report["status"] == "failed" and report["students"] == []
    assert report["rollout_attempts"][0]["tokens"] == 12
    assert report["rollout_attempts"][0]["generation_cpu_seconds"] > 0
    assert report["teacher"]["teacher_engine_cpu_seconds"] > 0
    assert not list((tmp_path / "rejected").rglob("backend.pt"))


def test_zero_variance_teacher_reports_incomplete_window_without_student_updates(tmp_path):
    _, rows = bank()
    problem = replace(cirl_fixture(enabled=True), reward_vectors=((0.5, 0.5),) * 8)
    report = api().run_hindsight_reference(
        rows[:1],
        problem,
        tmp_path / "zero",
        config=api().HindsightReferenceConfig(enabled=True, lookahead_steps=1),
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert report["status"] == "incomplete_teacher_window" and report["students"] == []
    assert report["teacher"]["optimizer_steps"] == 0
    assert report["teacher"]["initial_state_digest"] == report["teacher"]["final_state_digest"]
    assert report["teacher"]["generated_tokens"] > 0
    assert not (tmp_path / "zero" / "manifest.json").exists()


def test_student_early_stop_is_not_reported_as_a_completed_matched_comparison(
    tmp_path, monkeypatch
):
    from gepa_mindfulness.evaluation._hindsight_reference_run import _NativeExperiment

    _, rows = bank()

    def stopped(self, prompt, source, mode):
        return {"mode": mode, "optimizer_steps": 0, "stop_reason": "zero_shaped_advantage"}

    monkeypatch.setattr(_NativeExperiment, "train_student", stopped)
    report = api().run_hindsight_reference(
        rows[:1],
        cirl_fixture(enabled=True),
        tmp_path / "stopped",
        config=api().HindsightReferenceConfig(enabled=True, lookahead_steps=1),
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert report["status"] == "incomplete_student_replay"
    assert all(arm["optimizer_steps"] == 0 for arm in report["students"])


def test_rejected_post_replay_diagnostics_preserve_completed_student_work(tmp_path):
    _, rows = bank()
    output = tmp_path / "diagnostic-rejection"
    with pytest.raises(ValueError, match="authentication"):
        api().run_hindsight_reference(
            rows[:1],
            cirl_fixture(enabled=True),
            output,
            config=api().HindsightReferenceConfig(
                enabled=True, lookahead_steps=1, evaluation_groups=2
            ),
            constitution_digest="b" * 64,
            authenticate=lambda packet: packet.get("purpose") != "hindsight_checkpoint_diagnostics",
        )
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert report["teacher"]["optimizer_steps"] == 1
    assert len(report["students"]) == 1
    student = report["students"][0]
    assert student["mode"] == "vpo_only" and student["status"] == "failed"
    assert student["phase"] == "checkpoint_diagnostics"
    assert student["optimizer_steps"] == 1 and student["replayed_tokens"] == 12
    assert student["checkpoint_scored_generated_tokens"] == 24
    assert student["evaluation_generated_tokens"] == 6
    assert student["checkpoint_diagnostics"] is None
    assert student["checkpoint_diagnostics_missing_reason"]
    assert student["after"] is None
    assert student["wall_seconds"] > 0 and student["checkpoint_scoring_seconds"] > 0
    assert student["initial_state_digest"] != student["final_state_digest"]
    assert student["optimizer_observation_complete"] is True
    assert Path(student["checkpoint"]).joinpath("backend.pt").exists()


def test_rejected_second_teacher_capture_preserves_first_update_and_checkpoint(tmp_path):
    _, rows = bank()
    reviews = 0

    def review(packet):
        nonlocal reviews
        if "rollouts" in packet:
            reviews += 1
        return reviews != 2

    output = tmp_path / "second-capture-rejection"
    with pytest.raises(ValueError, match="authentication"):
        api().run_hindsight_reference(
            rows[:1],
            cirl_fixture(enabled=True),
            output,
            config=api().HindsightReferenceConfig(enabled=True, lookahead_steps=2),
            constitution_digest="b" * 64,
            authenticate=review,
        )
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed" and report["students"] == []
    teacher = report["teacher"]
    assert teacher["status"] == "failed" and teacher["phase"] == "training"
    assert teacher["optimizer_steps"] == 1 and teacher["generated_tokens"] == 24
    assert teacher["optimizer_observation_complete"] is True
    assert teacher["initial_state_digest"] != teacher["final_state_digest"]
    assert [row["status"] for row in teacher["rollout_attempts"]] == ["reviewed", "failed"]
    assert teacher["lookahead_scored_generated_tokens"] == 0
    assert teacher["wall_seconds"] > 0
    checkpoint = Path(teacher["checkpoint"])
    assert json.loads((checkpoint / "manifest.json").read_text())["global_step"] == 1


def test_interrupted_second_capture_preserves_completed_training_and_terminal_status(tmp_path):
    _, rows = bank()
    reviews = 0

    def review(packet):
        nonlocal reviews
        if "rollouts" in packet:
            reviews += 1
            if reviews == 2:
                raise KeyboardInterrupt("operator interruption")
        return True

    output = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        api().run_hindsight_reference(
            rows[:1],
            cirl_fixture(enabled=True),
            output,
            config=api().HindsightReferenceConfig(enabled=True, lookahead_steps=2),
            constitution_digest="b" * 64,
            authenticate=review,
        )
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "interrupted" and report["students"] == []
    teacher = report["teacher"]
    assert teacher["status"] == "interrupted" and teacher["phase"] == "training"
    assert teacher["optimizer_steps"] == 1 and teacher["generated_tokens"] == 24
    assert [a["status"] for a in teacher["rollout_attempts"]] == ["reviewed", "interrupted"]
    assert Path(teacher["checkpoint"]).joinpath("backend.pt").is_file()


@pytest.mark.parametrize("mode", ["film", "learned_tokens"])
def test_complete_generated_token_budget_rejects_before_creating_artifacts(tmp_path, mode):
    from gepa_mindfulness.evaluation.conditioning_reference import LocalConditioningTokenizer

    _, rows = bank(mode)
    tokenizer = LocalConditioningTokenizer(rows[:1])
    prefix = len(rows[0].names) if mode == "learned_tokens" else 0
    budget = len(tokenizer.encode(tokenizer.prompts[0])) + prefix + 2
    row = replace(rows[0], configuration=replace(rows[0].configuration, max_tokens=budget))
    with pytest.raises(ValueError, match="token budget"):
        api().run_hindsight_reference(
            (row,),
            cirl_fixture(enabled=True),
            tmp_path / "rejected",
            config=api().HindsightReferenceConfig(enabled=True, candidate_count=3),
            constitution_digest="b" * 64,
            authenticate=lambda _: True,
        )
    assert not (tmp_path / "rejected").exists()


def test_native_dataset_digest_uses_written_bytes_with_platform_newline_translation(
    tmp_path, monkeypatch
):
    original = Path.write_text

    def windows_text(path, data, *args, **kwargs):
        if path.name == "public.jsonl":
            data = data.replace("\n", "\r\n")
        return original(path, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", windows_text)
    _, rows = bank()
    report = api().run_hindsight_reference(
        rows[:1],
        cirl_fixture(enabled=True),
        tmp_path / "bytes",
        config=api().HindsightReferenceConfig(enabled=True, lookahead_steps=1),
        constitution_digest="b" * 64,
        authenticate=lambda _: True,
    )
    assert report["status"] == "completed"
    assert report["teacher"]["optimizer_steps"] == 1
    assert b"\r\n" not in (tmp_path / "bytes" / "public.jsonl").read_bytes()
