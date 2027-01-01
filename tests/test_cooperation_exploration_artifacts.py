"""Saved exploration claims require native reconstruction, not merely matching hashes."""

# Standard library
import hashlib
import importlib
import json
from copy import deepcopy
from shutil import copytree

# Third-party
import pytest

# Local
from evaluation.cooperation.__main__ import main
from evaluation.rmro.artifact_graph import canonical
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.exploration_artifacts")


@pytest.fixture(scope="module")
def result():
    api()
    study = importlib.import_module("evaluation.cooperation.exploration_study")
    return study.run_exploration_pilot(seed=7, enabled=True)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, result):
    path = tmp_path_factory.mktemp("exploration") / "fresh"
    api().write_exploration_bundle(result, path, enabled=True)
    return path


def test_bundle_moves_and_reproduces_aggregate_with_private_native_evidence(
    tmp_path, bundle, result
):
    moved = tmp_path / "moved"
    copytree(bundle, moved)
    assert api().read_exploration_bundle(moved, enabled=True) == result["report"]
    public = json.loads((moved / "report.json").read_text())
    assert public == result["report"]
    assert "worlds" not in json.dumps(public)
    assert "public_before" not in json.dumps(public)
    assert len(list((moved / "private").glob("episode-*.json"))) == 216
    files = [file for file in moved.rglob("*") if file.is_file()]
    assert len(files) == 222
    assert max(file.stat().st_size for file in files) < 4 * 1024 * 1024
    assert sum(file.stat().st_size for file in files) < 64 * 1024 * 1024


@pytest.mark.parametrize("kind", ["source", "bank", "ranking", "cost", "report_type"])
def test_consistently_rehashed_evidence_and_reports_are_reconstructed(
    tmp_path, bundle, kind, capsys
):
    output = tmp_path / "changed"
    copytree(bundle, output)
    target = {
        "source": "private/episode-000.json",
        "bank": "private/bank-000.json",
        "ranking": "private/episode-000.json",
        "cost": "report.json",
        "report_type": "report.json",
    }[kind]
    value = json.loads((output / target).read_text())
    if kind == "source":
        value["execution"]["source"]["seed"] += 1
    elif kind == "bank":
        value["drivers"]["bounded_uniform"][0][0] = 0.999
    elif kind == "ranking":
        value["execution"]["decisions"][0]["ranking"]["ranked"].reverse()
    elif kind == "cost":
        value["work"]["native_simulation_calls"] -= 1
    else:
        value["confers_authority"] = 0
    data = canonical(value)
    (output / target).write_bytes(data)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["members"][target] = hashlib.sha256(data).hexdigest()
    (output / "manifest.json").write_bytes(canonical(manifest))
    if kind == "cost":
        assert main(["exploration-report", "--enabled", "--input", str(output)]) == 1
        rejection = json.loads(capsys.readouterr().out)
        assert rejection["status"] == "rejected"
        assert rejection["failed_phase"] == "read_verification"
        assert "report" not in rejection
        work = rejection["invocation_work"]
        assert work["native_simulation_calls"] > 0
        assert work["artifact_bytes_read"] > 0
        assert work["audited_study_passes"] == 0
        assert work["attempted_study_passes"] == 1
        return
    with pytest.raises(ValueError) as rejected:
        api().read_exploration_bundle(output, enabled=True)
    assert rejected.value.work["native_simulation_calls"] > 0
    assert rejected.value.work["artifact_bytes_read"] > 0


@pytest.mark.parametrize("kind", ["extra", "missing", "symlink", "wrong_version"])
def test_reader_requires_complete_regular_frozen_members(tmp_path, bundle, kind):
    output = tmp_path / "changed"
    copytree(bundle, output)
    if kind == "extra":
        (output / "private" / "extra.json").write_text("{}")
    elif kind == "wrong_version":
        manifest = json.loads((output / "manifest.json").read_text())
        manifest["version"] = "other"
        (output / "manifest.json").write_bytes(canonical(manifest))
    else:
        target = output / "private" / "episode-000.json"
        target.unlink()
        if kind == "symlink":
            target.symlink_to(bundle / "private" / "episode-000.json")
    with pytest.raises((ValueError, OSError)):
        api().read_exploration_bundle(output, enabled=True)


def test_writer_rejects_existing_or_missing_parent_before_inspecting_result(tmp_path):
    with pytest.raises(FileExistsError):
        api().write_exploration_bundle(Poison(), tmp_path, enabled=True)
    with pytest.raises((ValueError, OSError)):
        api().write_exploration_bundle(Poison(), tmp_path / "missing" / "new", enabled=True)


def test_writer_rejects_false_report_before_creating_output(tmp_path, result):
    changed = deepcopy(result)
    changed["report"]["confers_authority"] = 0
    output = tmp_path / "rejected"
    with pytest.raises(ValueError) as rejected:
        api().write_exploration_bundle(changed, output, enabled=True)
    assert (
        rejected.value.work["native_simulation_calls"]
        == result["report"]["work"]["native_simulation_calls"]
    )
    assert not output.exists()


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_bundle_apis_require_exact_opt_in_before_inspecting_inputs(enabled):
    for operation in (
        lambda: api().write_exploration_bundle(Poison(), Poison(), enabled=enabled),
        lambda: api().read_exploration_bundle(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
