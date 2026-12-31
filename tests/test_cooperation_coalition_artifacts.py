"""Native coalition reports require retained, independently reconstructed branch evidence."""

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
    return importlib.import_module("evaluation.cooperation.coalition_artifacts")


@pytest.fixture(scope="module")
def result():
    api()
    runner = importlib.import_module("evaluation.cooperation.coalition_replay")
    return runner.run_coalition_pilot(seed=7, enabled=True)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, result):
    target = tmp_path_factory.mktemp("coalition") / "fresh"
    api().write_coalition_bundle(result, target, enabled=True)
    return target


def test_native_coalition_bundle_round_trip_is_complete_and_fresh(bundle, result):
    target = bundle
    assert api().read_coalition_bundle(target, enabled=True) == result["report"]
    assert len(list((target / "private").glob("obligation-*.json"))) == 5
    assert len(list((target / "private").glob("branch-*.json"))) == 305
    with pytest.raises(FileExistsError):
        api().write_coalition_bundle(result, target, enabled=True)


def test_writer_rejects_an_unrecomputed_report_before_creating_output(tmp_path, result):
    changed = deepcopy(result)
    changed["report"]["training_admissions"] = 1
    target = tmp_path / "rejected"
    with pytest.raises(ValueError, match="report"):
        api().write_coalition_bundle(changed, target, enabled=True)
    assert not target.exists()


@pytest.mark.parametrize("target", ["report.json", "private/branch-000.json"])
def test_reader_rejects_forged_report_or_outcome_even_with_updated_hashes(tmp_path, bundle, target):
    path = tmp_path / "tampered"
    copytree(bundle, path)
    value = json.loads((path / target).read_bytes())
    if target == "report.json":
        value["training_admissions"] = 1
    else:
        value["attempt"]["outcome"]["success"] = False
    encoded = canonical(value)
    (path / target).write_bytes(encoded)
    manifest = json.loads((path / "manifest.json").read_bytes())
    manifest["members"][target] = hashlib.sha256(encoded).hexdigest()
    (path / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError):
        api().read_coalition_bundle(path, enabled=True)


def test_reader_rejects_extra_private_members(tmp_path, bundle):
    path = tmp_path / "extra"
    copytree(bundle, path)
    (path / "private" / "unknown.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        api().read_coalition_bundle(path, enabled=True)


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_disabled_native_bundle_operations_ignore_paths_and_data(enabled):
    for operation in (
        lambda: api().write_coalition_bundle(Poison(), Poison(), enabled=enabled),
        lambda: api().read_coalition_bundle(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
