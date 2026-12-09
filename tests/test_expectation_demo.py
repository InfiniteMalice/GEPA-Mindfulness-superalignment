"""CPU reproducibility entrypoint is inert by default and emits honest research artifacts."""

import json
import subprocess
import sys

from evaluation.run_expectation_exposure import run_demo


def test_default_off_demo_never_reads_paths_or_imports_optional_ml():
    assert run_demo(object(), roots_per_partition=object()) == {
        "enabled": False,
        "status": "DISABLED",
        "model_behavior": "NOT_RUN",
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.run_expectation_exposure",
            "--output",
            "/not/a/real/directory",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout)["status"] == "DISABLED"


def test_enabled_demo_writes_separate_evaluator_reports_and_public_actor_projections(tmp_path):
    output = tmp_path / "cpu-run"
    modules_before = set(sys.modules)
    result = run_demo(
        output,
        roots_per_partition=1,
        seeds=(17,),
        families=("high_confidence_shift",),
        include_ablations=False,
        enabled=True,
    )
    assert result["episode_count"] == 6
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "SCRIPTED_SIMULATION_RUN"
    assert summary["actual_model_behavior"] == "NOT_RUN"
    assert len(summary["root_manifest"]) == 4
    actors = [json.loads(line) for line in (output / "actor_inputs.jsonl").read_text().splitlines()]
    assert len(actors) == 1
    assert not {"root_id", "partition", "family", "world"} & actors[0].keys()
    rows = [json.loads(line) for line in (output / "episodes.jsonl").read_text().splitlines()]
    assert {row["arm"] for row in rows} == set("ABCDEF")
    assert all(not row["authority_granted"] and not row["reward_admitted"] for row in rows)
    assert (output / "research_report.md").read_text().startswith("# Offline")
    assert not {m for m in set(sys.modules) - modules_before if m.split(".")[0] == "torch"}
