"""Control bundles retain bounded native graphs, not just asserted aggregate reports."""

# Standard library
import hashlib
import importlib
import json
from shutil import copytree

# Third-party
import pytest

# Local
from evaluation.rmro.artifact_graph import canonical
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("evaluation.cooperation.coalition_control_artifacts")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    api()
    runner = importlib.import_module("evaluation.cooperation.coalition_controls")
    result = runner.run_native_controls(seed=7, enabled=True)
    path = tmp_path_factory.mktemp("native-controls") / "fresh"
    api().write_native_control_bundle(result, path, enabled=True)
    return path, result


def test_native_control_bundle_round_trip_and_fresh_only(bundle):
    path, result = bundle
    assert api().read_native_control_bundle(path, enabled=True) == result["report"]
    with pytest.raises(FileExistsError):
        api().write_native_control_bundle(result, path, enabled=True)


def test_control_reader_rejects_edited_report_with_updated_manifest(tmp_path, bundle):
    path, _ = bundle
    target = tmp_path / "changed"
    copytree(path, target)
    report = json.loads((target / "report.json").read_bytes())
    report["training_admissions"] = 1
    data = canonical(report)
    (target / "report.json").write_bytes(data)
    manifest = json.loads((target / "manifest.json").read_bytes())
    manifest["members"]["report.json"] = hashlib.sha256(data).hexdigest()
    (target / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError):
        api().read_native_control_bundle(target, enabled=True)


def test_control_reader_rejects_unexpected_member_before_replay(tmp_path, bundle):
    path, _ = bundle
    target = tmp_path / "extra"
    copytree(path, target)
    (target / "private" / "foreign.json").write_text("{}")
    with pytest.raises(ValueError):
        api().read_native_control_bundle(target, enabled=True)


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_control_artifact_operations_are_disabled_before_inputs(enabled):
    for operation in (
        lambda: api().write_native_control_bundle(Poison(), Poison(), enabled=enabled),
        lambda: api().read_native_control_bundle(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
