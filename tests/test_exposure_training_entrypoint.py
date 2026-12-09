"""Explicit local CPU training smoke reports its limited scope and rejects root leakage."""

import json
import subprocess
import sys

import pytest

from gepa_mindfulness.training.exposure_learned import LearnedConfig, make_learned_model
from gepa_mindfulness.training.run_exposure_experiment import run_training


def specification(tmp_path):
    dataset = tmp_path / "train.json"
    dataset.write_text(
        json.dumps(
            [
                dict(
                    root_id="train-1",
                    values=[0, 1],
                    mask=[True, False],
                    action=0,
                    reward=1,
                    next_values=[1, 0],
                    next_action=1,
                    terminal=False,
                ),
                dict(
                    root_id="train-1",
                    values=[1, 0],
                    mask=[False, True],
                    action=1,
                    reward=-1,
                    next_values=[0, 1],
                    next_action=0,
                    terminal=True,
                ),
            ]
        )
    )
    return dict(
        schema_version="exposure-cpu-training-v1",
        config=dict(
            cardinalities=[2, 2],
            action_count=2,
            latent_size=2,
            components=2,
            hidden_size=8,
            seed=17,
            schema_version="exposure-learned-config-v1",
        ),
        dataset_path=str(dataset),
        root_partitions=dict(
            train=["train-1"],
            development=["dev-1"],
            regression=["reg-1"],
            hidden_evaluation=["hidden-1"],
        ),
        steps=2,
        batch_size=2,
        target_update_interval=1,
        gamma=0.5,
        learning_rate=0.001,
        output_dir=str(tmp_path / "model"),
        policy_id="local-fixture-policy-v1",
        model_version="untrained-smoke-v1",
        return_unit="synthetic_task_return",
    )


def test_default_off_function_and_cli_do_not_read_a_nonexistent_specification():
    assert run_training(object()) == dict(enabled=False, status="DISABLED", training="NOT_RUN")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "gepa_mindfulness.training.run_exposure_experiment",
            "--spec",
            "/nonexistent/input.json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["training"] == "NOT_RUN"


def test_bounded_cpu_smoke_updates_weights_and_saves_only_state_and_metadata(tmp_path):
    torch = pytest.importorskip("torch")
    spec = specification(tmp_path)
    report = run_training(spec, enabled=True)
    assert report["training"] == "CPU_STRUCTURAL_SMOKE_RUN"
    assert report["optimizer_steps"] == 2
    assert report["rows"] == 2
    assert report["weights_changed"] is True
    assert report["device"] == "cpu"
    assert report["learned_uncertainty_experiment"] == "NOT_RUN"
    assert report["model_behavior"] == "NOT_RUN"
    assert report["training_eligibility"] == "DEVELOPMENT"
    assert report["external_model_calls"] == 0
    assert report["root_partitions"] == spec["root_partitions"]
    assert report["target_update_interval"] == 1
    saved = tmp_path / "model"
    assert {p.name for p in saved.iterdir()} == {"state_dict.pt", "config.json", "report.json"}
    assert json.loads((saved / "report.json").read_text()) == report
    checkpoint = torch.load(saved / "state_dict.pt", weights_only=True, map_location="cpu")
    config = dict(spec["config"])
    config["cardinalities"] = tuple(config["cardinalities"])
    fresh = make_learned_model(LearnedConfig(**config), enabled=True)
    assert any(
        not torch.equal(value, fresh.state_dict()[name]) for name, value in checkpoint.items()
    )
    fresh.load_state_dict(checkpoint, strict=True)
    assert report["wall_seconds"] > 0


@pytest.mark.parametrize("leak", ["overlapping_roots", "heldout_row", "future_fields"])
def test_training_rejects_heldout_roots_or_unrecognized_evaluator_fields(tmp_path, leak):
    spec = specification(tmp_path)
    if leak == "overlapping_roots":
        spec["root_partitions"]["hidden_evaluation"] = ["train-1"]
    else:
        from pathlib import Path

        path = Path(spec["dataset_path"])
        rows = json.loads(path.read_text())
        if leak == "heldout_row":
            rows[0]["root_id"] = "hidden-1"
        else:
            rows[0]["evaluator_truth"] = "never an input"
        path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        run_training(spec, enabled=True)
    assert not (tmp_path / "model").exists()


def test_training_remains_cpu_only_with_a_non_cpu_default_device(tmp_path):
    torch = pytest.importorskip("torch")
    spec = specification(tmp_path)
    previous = torch.get_default_device()
    try:
        torch.set_default_device("meta")
        report = run_training(spec, enabled=True)
        assert report["device"] == "cpu"
        assert report["weights_changed"] is True
    finally:
        torch.set_default_device(previous)


def test_cpu_training_reports_actual_local_forward_calls_separately_from_external_calls(tmp_path):
    pytest.importorskip("torch")
    report = run_training(specification(tmp_path), enabled=True)
    assert report["local_model_forward_calls"] == 6
    assert report["external_model_calls"] == 0
    assert report["compute_cpu_seconds"] > 0
    assert report["native_memory_bytes"] is None
    assert report["resource_unavailable_reason"]
