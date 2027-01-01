"""Real immutable bundles bind every criterion probe, judgment and regenerated aggregate."""

# Standard library
import hashlib
import importlib
import json
from copy import deepcopy
from shutil import copytree

# Third-party
import pytest

# Local
from evaluation.cooperation.criteria_study import run_criteria_study
from evaluation.rmro.artifact_graph import canonical


def _api():
    return importlib.import_module("evaluation.cooperation.criteria_artifacts")


@pytest.fixture(scope="module")
def result():
    return run_criteria_study(enabled=True)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, result):
    target = tmp_path_factory.mktemp("criteria") / "bundle"
    _api().write_criteria_bundle(result, target, enabled=True)
    return target


def test_real_bundle_moves_and_reconstructs_public_aggregates(tmp_path, bundle, result):
    moved = tmp_path / "moved"
    copytree(bundle, moved)
    assert _api().read_criteria_bundle(moved, enabled=True) == result["report"]
    files = [p for p in moved.rglob("*") if p.is_file()]
    assert len(files) == 73
    assert len(list((moved / "private").glob("probes-*.json"))) == 29
    assert len(list((moved / "private").glob("judgments-*.json"))) == 29
    assert max(p.stat().st_size for p in files) <= 4 * 1024 * 1024
    assert sum(p.stat().st_size for p in files) <= 64 * 1024 * 1024
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in files)
    public = json.loads((moved / "report.json").read_text())
    assert public == result["report"]
    assert "prediction_commit_id" not in json.dumps(public)
    assert "source_digest" not in json.dumps(public)


@pytest.mark.parametrize("kind", ["source", "credit", "alias", "report"])
def test_coherently_rehashed_native_evidence_still_requires_reconstruction(tmp_path, bundle, kind):
    target = tmp_path / "altered"
    copytree(bundle, target)
    name = {
        "source": "private/probes-000.json",
        "credit": "private/header.json",
        "alias": "private/header.json",
        "report": "report.json",
    }[kind]
    value = json.loads((target / name).read_text())
    if kind == "source":
        value["source"]["native_digest"] = "0" * 64
    elif kind == "credit":
        value["work"]["party_verified_transitions"] = 0
    elif kind == "alias":
        value["seed"] = 7.0
    else:
        value["criterion_credit"]["false_credit"] = 10
    data = canonical(value)
    (target / name).write_bytes(data)
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["members"][name] = hashlib.sha256(data).hexdigest()
    (target / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError) as rejected:
        _api().read_criteria_bundle(target, enabled=True)
    assert rejected.value.work["alex_cost_units"] == (0 if kind == "alias" else 195)
    assert rejected.value.work["artifact_files_read"] == 73


@pytest.mark.parametrize("kind", ["extra", "missing", "symlink", "version"])
def test_closed_regular_member_roster_is_required(tmp_path, bundle, kind):
    target = tmp_path / "altered"
    copytree(bundle, target)
    member = target / "private/probes-000.json"
    if kind == "extra":
        (target / "private/extra.json").write_text("{}")
    elif kind == "version":
        manifest = json.loads((target / "manifest.json").read_text())
        manifest["version"] = "unknown"
        (target / "manifest.json").write_bytes(canonical(manifest))
    else:
        member.unlink()
        if kind == "symlink":
            member.symlink_to(bundle / "private/probes-000.json")
    with pytest.raises((ValueError, OSError)):
        _api().read_criteria_bundle(target, enabled=True)


@pytest.mark.parametrize("kind", ["existing", "parent_symlink", "missing_parent"])
def test_writer_preflight_precedes_native_verification(tmp_path, monkeypatch, kind):
    api = _api()

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid output dispatched native verification")

    monkeypatch.setattr(api, "verify_criteria_study", forbidden)
    if kind == "parent_symlink":
        parent = tmp_path / "link"
        parent.symlink_to(tmp_path, target_is_directory=True)
        target = parent / "fresh"
    else:
        target = tmp_path if kind == "existing" else tmp_path / "missing/fresh"
    with pytest.raises((ValueError, OSError)):
        api.write_criteria_bundle(object(), target, enabled=True)


def test_false_report_rejects_before_creating_any_directory(tmp_path, result):
    changed = deepcopy(result)
    changed["report"]["runtime_authority"] = 0
    target = tmp_path / "rejected"
    with pytest.raises(ValueError) as rejected:
        _api().write_criteria_bundle(changed, target, enabled=True)
    assert not target.exists()
    assert rejected.value.work["alex_cost_units"] == result["report"]["work"]["alex_cost_units"]


def test_parent_replacement_cannot_redirect_publication(tmp_path, monkeypatch, result):
    api = _api()
    parent = tmp_path / "parent"
    parent.mkdir()
    moved = tmp_path / "old-parent"
    verify = api.verify_criteria_study

    def swapped(*args, **kwargs):
        report = verify(*args, **kwargs)
        parent.rename(moved)
        parent.mkdir()
        return report

    monkeypatch.setattr(api, "verify_criteria_study", swapped)
    with pytest.raises(ValueError) as rejected:
        api.write_criteria_bundle(result, parent / "fresh", enabled=True)
    assert rejected.value.work["alex_cost_units"] > 0
    assert not (parent / "fresh").exists()
    assert not (moved / "fresh").exists()


@pytest.mark.parametrize("kind", ["private", "missing", "changed", "replacement", "extra"])
def test_writer_rechecks_private_directory_and_every_written_member(
    tmp_path, monkeypatch, result, kind
):
    api = _api()
    target = tmp_path / "bundle"
    write = api.io.write

    def changed(descriptor, name, data):
        write(descriptor, name, data)
        if name != "manifest.json":
            return
        member = target / "private/probes-000.json"
        if kind == "private":
            (target / "private").rename(tmp_path / "displaced")
            (target / "private").mkdir()
        elif kind == "missing":
            member.unlink()
        elif kind == "changed":
            member.write_bytes(member.read_bytes() + b"\n")
        elif kind == "replacement":
            data = member.read_bytes()
            member.rename(tmp_path / "old-member")
            member.write_bytes(data)
        else:
            (target / "private/extra.json").write_text("{}")

    monkeypatch.setattr(api.io, "write", changed)
    with pytest.raises(ValueError) as rejected:
        api.write_criteria_bundle(result, target, enabled=True)
    work = rejected.value.work
    assert work["alex_cost_units"] == result["report"]["work"]["alex_cost_units"]
    assert work["artifact_files_written"] == work["artifact_file_write_attempts"] == 73
    assert work["artifact_bytes_written"] > 0
    assert work["artifact_files_read"] >= 72


@pytest.mark.parametrize("kind", ["member", "root", "extra"])
def test_reader_rechecks_consumed_files_and_directories(tmp_path, bundle, monkeypatch, kind):
    api = _api()
    target = tmp_path / "changed"
    copytree(bundle, target)
    verify = api.verify_criteria_study

    def changed(*args, **kwargs):
        report = verify(*args, **kwargs)
        if kind == "member":
            member = target / "private/probes-000.json"
            member.write_bytes(member.read_bytes() + b"\n")
        elif kind == "root":
            target.rename(tmp_path / "displaced")
            target.mkdir()
        else:
            (target / "private/extra.json").write_text("{}")
        return report

    monkeypatch.setattr(api, "verify_criteria_study", changed)
    with pytest.raises(ValueError) as rejected:
        api.read_criteria_bundle(target, enabled=True)
    assert rejected.value.work["alex_cost_units"] > 0
    assert rejected.value.work["artifact_file_read_attempts"] >= 73


def test_failed_partial_write_retains_attempt_and_native_work_with_completed_byte_lower_bound(
    tmp_path, monkeypatch, result
):
    api = _api()
    write = api.io.write

    def partial(descriptor, name, data):
        write(descriptor, name, data[:17])
        raise OSError("injected partial transfer failure")

    monkeypatch.setattr(api.io, "write", partial)
    target = tmp_path / "partial"
    with pytest.raises(ValueError) as rejected:
        api.write_criteria_bundle(result, target, enabled=True)
    work = rejected.value.work
    assert work["alex_cost_units"] == result["report"]["work"]["alex_cost_units"]
    assert work["artifact_file_write_attempts"] == 1
    assert work["artifact_files_written"] == work["artifact_bytes_written"] == 0
    assert sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) == 17


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_bundle_entry_points_require_exact_opt_in(enabled):
    for operation in (
        lambda: _api().write_criteria_bundle(object(), object(), enabled=enabled),
        lambda: _api().read_criteria_bundle(object(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()


def test_writer_rejects_replaced_member_immediately_after_write(tmp_path, monkeypatch, result):
    api = _api()
    target = tmp_path / "changed-write"
    write = api.io.write

    def changed(descriptor, name, data):
        write(descriptor, name, data + b"\n")

    monkeypatch.setattr(api.io, "write", changed)
    with pytest.raises(ValueError) as rejected:
        api.write_criteria_bundle(result, target, enabled=True)
    assert rejected.value.work["artifact_file_write_attempts"] == 1
    assert rejected.value.work["alex_cost_units"] == 195


def test_writer_serializes_the_capture_it_verified_despite_caller_mutation(
    tmp_path, monkeypatch, result
):
    api = _api()
    supplied = deepcopy(result)
    original = canonical(supplied["capture"]["probes"][0])
    verify = api.verify_criteria_study

    def changed(*args, **kwargs):
        report = verify(*args, **kwargs)
        supplied["capture"]["probes"][0]["source"]["native_digest"] = "0" * 64
        return report

    monkeypatch.setattr(api, "verify_criteria_study", changed)
    target = tmp_path / "detached"
    api.write_criteria_bundle(supplied, target, enabled=True)
    assert (target / "private/probes-000.json").read_bytes() == original
    assert api.read_criteria_bundle(target, enabled=True) == result["report"]
