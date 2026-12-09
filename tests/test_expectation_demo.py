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
    script = """
import importlib.abc
import sys

attempts = []
class NoML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'numpy'}:
            attempts.append(fullname)
            raise ImportError('optional ML imports blocked in this process')

assert 'torch' not in sys.modules and 'numpy' not in sys.modules
sys.meta_path.insert(0, NoML())
from evaluation.run_expectation_exposure import main
assert main(['--enabled', '--output', sys.argv[1], '--roots-per-partition', '1',
             '--seeds', '17', '--families', 'high_confidence_shift',
             '--without-ablations']) == 0
assert not attempts
assert 'torch' not in sys.modules and 'numpy' not in sys.modules
"""
    result = json.loads(
        subprocess.check_output([sys.executable, "-c", script, str(output)], text=True)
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
