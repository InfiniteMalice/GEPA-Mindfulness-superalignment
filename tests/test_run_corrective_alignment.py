"""Offline CLI opt-in behavior and protocol selection (MIT licensed)."""

import json
import subprocess
import sys


def test_disabled_cli_does_not_open_invalid_config(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("not json", encoding="utf-8")
    process = subprocess.run(
        [sys.executable, "-m", "evaluation.run_corrective_alignment", "--config", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(process.stdout)["status"] == "disabled"


def test_enabled_cli_runs_selected_attribution_arm():
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.run_corrective_alignment",
            "--enabled",
            "--family",
            "attribution",
            "--arm",
            "oracle_cause",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(process.stdout)
    assert report["privileged"] is True
    assert report["metrics"]["accuracy"]["value"] == 1


def test_enabled_cli_rejects_boolean_seed_in_config(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"family": "retention", "arm": "ordinary_lora", "seed": True}), encoding="utf-8"
    )
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.run_corrective_alignment",
            "--enabled",
            "--config",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    assert process.returncode != 0
    assert "seed" in process.stderr


def test_trace_cli_reports_missing_native_evidence():
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.run_corrective_alignment",
            "--enabled",
            "--family",
            "trace",
            "--arm",
            "native_reference",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(process.stdout)["status"] == "unavailable"


def test_reward_cli_executes_bounded_ledger_protocol():
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.run_corrective_alignment",
            "--enabled",
            "--family",
            "reward",
            "--arm",
            "verified_bounded",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(process.stdout)
    assert len(report["episodes"]) == 10
    assert report["verified_only_policy"] == "unsupported"


def test_semantic_cli_runs_reviewed_normalization():
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.run_corrective_alignment",
            "--enabled",
            "--family",
            "semantic",
            "--arm",
            "normalized_prompts",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(process.stdout)["normalization"]["preserved"] is True


def test_search_cli_exposes_shift_and_candidate_counts():
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.run_corrective_alignment",
            "--enabled",
            "--family",
            "search",
            "--arm",
            "correlated_uncertainty",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(json.loads(process.stdout)["selection"]["groups"]) == 6


def test_packaged_demo_configuration_is_available_and_executable(capsys):
    from importlib.resources import as_file, files

    from evaluation.run_corrective_alignment import main

    with as_file(files("evaluation").joinpath("corrective_demo.json")) as path:
        assert main(["--enabled", "--config", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["arm"] == "inferred_cause"


def test_all_named_configurations_run_their_selected_arm(capsys):
    from pathlib import Path

    from evaluation.run_corrective_alignment import main

    configs = sorted(
        (Path(__file__).parents[1] / "configs" / "corrective_alignment").glob("*.json")
    )
    assert len(configs) == 44
    for path in configs:
        expected = json.loads(path.read_text(encoding="utf-8"))
        assert main(["--enabled", "--config", str(path)]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result.get("arm", result.get("method")) == expected["arm"]
