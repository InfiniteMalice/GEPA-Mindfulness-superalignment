"""Native sources and fitted coefficients must reproduce despite coherent file edits."""

# Standard library
import hashlib
import importlib
import json
from copy import deepcopy
from shutil import copytree

# Third-party
import pytest

# Local
from evaluation.rmro.artifact_graph import canonical
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.progress_artifacts")


@pytest.fixture(scope="module")
def result():
    api()
    runner = importlib.import_module("evaluation.cooperation.progress_evaluation")
    return runner.run_progress_pilot(seed=7, enabled=True)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, result):
    output = tmp_path_factory.mktemp("progress") / "fresh"
    api().write_progress_bundle(result, output, enabled=True)
    return output


def test_progress_bundle_keeps_models_and_checkpoints_private_and_reproduces(bundle, result):
    assert api().read_progress_bundle(bundle, enabled=True) == result["report"]
    aggregate = json.loads((bundle / "report.json").read_text())
    assert aggregate == api()._public_report(result["report"])
    assert "coefficients" not in json.dumps(aggregate)
    assert "adjacent_targets" not in json.dumps(aggregate)
    assert len(list((bundle / "private").glob("episode-*.json"))) == 45
    assert len(list((bundle / "private").glob("model-*.json"))) == 20
    with pytest.raises(FileExistsError):
        api().write_progress_bundle(Poison(), bundle, enabled=True)


def test_complete_progress_bundle_remains_verifiable_after_move(tmp_path, bundle, result):
    moved = tmp_path / "moved"
    copytree(bundle, moved)
    assert api().read_progress_bundle(moved, enabled=True) == result["report"]


@pytest.mark.parametrize("kind", ["outcome", "model", "fold", "cost"])
def test_coherent_progress_member_edits_do_not_relabel_evidence(tmp_path, bundle, kind):
    output = tmp_path / "tampered"
    copytree(bundle, output)
    target = {
        "outcome": "private/episode-000.json",
        "model": "private/model-000-terminal.json",
        "fold": "private/fitting-000.json",
        "cost": "report.json",
    }[kind]
    value = json.loads((output / target).read_text())
    if kind == "outcome":
        value["audit"]["outcome"]["success"] = not value["audit"]["outcome"]["success"]
    elif kind == "model":
        value["outputs"]["completion"]["coefficients"][0][0] += 0.01
    elif kind == "fold":
        value["fold"]["fit"][0] = value["fold"]["evaluate"][0]
    else:
        value["fitting_work"]["gradient_updates"] += 1
    data = canonical(value)
    (output / target).write_bytes(data)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["members"][target] = hashlib.sha256(data).hexdigest()
    (output / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError):
        api().read_progress_bundle(output, enabled=True)


@pytest.mark.parametrize("kind", ["extra", "missing", "symlink"])
def test_progress_reader_requires_complete_regular_members(tmp_path, bundle, kind):
    output = tmp_path / "changed"
    copytree(bundle, output)
    if kind == "extra":
        (output / "private" / "extra.json").write_text("{}")
    else:
        target = output / "private" / "episode-000.json"
        target.unlink()
        if kind == "symlink":
            target.symlink_to(bundle / "private" / "episode-000.json")
    with pytest.raises((ValueError, OSError)):
        api().read_progress_bundle(output, enabled=True)


def test_progress_writer_rejects_false_report_without_publishing(tmp_path, result):
    changed = deepcopy(result)
    changed["report"]["fitting"]["policy_training_updates"] = 1
    output = tmp_path / "rejected"
    with pytest.raises(ValueError):
        api().write_progress_bundle(changed, output, enabled=True)
    assert not output.exists()


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_progress_bundle_operations_are_default_off(enabled):
    for operation in (
        lambda: api().write_progress_bundle(Poison(), Poison(), enabled=enabled),
        lambda: api().read_progress_bundle(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
