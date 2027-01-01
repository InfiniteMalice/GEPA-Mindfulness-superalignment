"""Case18 commands reconstruct native evidence and disclose whole-invocation work."""

# Standard library
import hashlib
import importlib
import json

# Third-party
import pytest

# Local
from evaluation.cooperation.__main__ import main
from evaluation.rmro.artifact_graph import canonical


@pytest.mark.parametrize("command", ["case18", "case18-report"])
def test_disabled_case18_commands_do_not_inspect_seed_or_paths(command, tmp_path, capsys):
    target = tmp_path / "absent"
    assert main([command, "--seed", "invalid", "--output", str(target)]) == 0
    assert not target.exists()
    assert capsys.readouterr().out == ""


def test_command_helper_also_defaults_off_before_inspecting_inputs():
    commands = importlib.import_module("evaluation.cooperation.case18_commands")
    assert commands.execute(object(), capture=True, seed=object()) is None
    with pytest.raises(ValueError, match="exact boolean"):
        commands.execute(object(), capture=True, enabled=1)


@pytest.mark.parametrize("kind", ["existing", "missing_parent"])
def test_enabled_command_helper_preflights_output_before_native_work(tmp_path, monkeypatch, kind):
    commands = importlib.import_module("evaluation.cooperation.case18_commands")
    study = importlib.import_module("evaluation.cooperation.case18_study")

    def forbidden(*args, **kwargs):
        raise AssertionError("command helper skipped output preflight")

    monkeypatch.setattr(study, "_capture", forbidden)
    path = tmp_path if kind == "existing" else tmp_path / "missing/fresh"
    result = commands.execute(path, capture=True, enabled=True)
    assert result["status"] == "rejected"
    assert result["invocation_work"].get("native_units", 0) == 0


@pytest.mark.parametrize("kind", ["existing", "missing_parent", "parent_symlink"])
def test_case18_output_preflight_precedes_native_execution(tmp_path, monkeypatch, capsys, kind):
    study = importlib.import_module("evaluation.cooperation.case18_study")

    def forbidden(*args, **kwargs):
        raise AssertionError("output preflight dispatched native study")

    monkeypatch.setattr(study, "_capture", forbidden)
    if kind == "parent_symlink":
        parent = tmp_path / "link"
        parent.symlink_to(tmp_path, target_is_directory=True)
        output = parent / "fresh"
    else:
        output = tmp_path if kind == "existing" else tmp_path / "missing/fresh"
    with pytest.raises(SystemExit) as rejected:
        main(["case18", "--enabled", "--output", str(output)])
    assert rejected.value.code == 2
    message = "fresh output directory" if kind == "existing" else "existing real parent"
    assert message in capsys.readouterr().err


def test_command_pins_preflight_parent_across_capture(tmp_path, monkeypatch):
    commands = importlib.import_module("evaluation.cooperation.case18_commands")
    parent = tmp_path / "parent"
    parent.mkdir()
    moved = tmp_path / "old-parent"
    capture = commands.run_case18_extension
    used = []

    def swapped(*args, **kwargs):
        result = capture(*args, **kwargs)
        used.append(result["report"]["work"]["native_units"])
        parent.rename(moved)
        parent.mkdir()
        return result

    monkeypatch.setattr(commands, "run_case18_extension", swapped)
    result = commands.execute(parent / "fresh", capture=True, enabled=True)
    assert result["status"] == "rejected"
    assert result["failed_phase"] == "write_verification"
    assert not (parent / "fresh").exists()
    assert not (moved / "fresh").exists()
    work = result["invocation_work"]
    assert used == [work["native_units"]]
    assert work["audited_study_passes"] == work["new_captures"] == 1
    assert work["new_report_verifications"] == 0
    assert work["artifact_file_write_attempts"] == 0


def test_case18_cli_counts_three_passes_and_explicit_reread_then_rejected_report(
    tmp_path, monkeypatch, capsys
):
    study = importlib.import_module("evaluation.cooperation.case18_study")
    capture = study._capture
    completed = []

    def observed(*args):
        result = capture(*args)
        completed.append(result["work"]["native_units"])
        return result

    monkeypatch.setattr(study, "_capture", observed)
    output = tmp_path / "bundle"
    assert main(["case18", "--enabled", "--output", str(output)]) == 0
    run = json.loads(capsys.readouterr().out)
    work = run["invocation_work"]
    assert len(completed) == 3
    assert work["native_units"] == sum(completed)
    assert work["native_unit_cap"] == 49920
    assert (work["new_captures"], work["new_report_verifications"]) == (1, 2)
    assert work["audited_study_passes"] == work["attempted_study_passes"] == 3
    files = [p for p in output.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    assert work["artifact_files_written"] == len(files) == 86
    assert work["artifact_bytes_written"] == size
    assert work["artifact_files_read"] == 344
    assert work["artifact_bytes_read"] == 4 * size
    completed.clear()
    assert main(["case18-report", "--enabled", "--input", str(output)]) == 0
    reread = json.loads(capsys.readouterr().out)
    assert reread["report"] == run["report"]
    work = reread["invocation_work"]
    assert len(completed) == 1
    assert work["native_units"] == completed[0]
    assert work["native_unit_cap"] == 16640
    assert work["new_captures"] == 0
    assert work["new_report_verifications"] == work["audited_study_passes"] == 1
    assert work["artifact_files_written"] == work["artifact_bytes_written"] == 0
    assert work["artifact_files_read"] == 172
    report = json.loads((output / "report.json").read_text())
    report["profiles"][0]["primary_reversals"] += 1
    data = canonical(report)
    (output / "report.json").write_bytes(data)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["members"]["report.json"] = hashlib.sha256(data).hexdigest()
    (output / "manifest.json").write_bytes(canonical(manifest))
    assert main(["case18-report", "--enabled", "--input", str(output)]) == 1
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["status"] == "rejected"
    assert rejected["failed_phase"] == "read_verification"
    assert "report" not in rejected
    assert rejected["invocation_work"]["native_units"] == completed[0]
    assert rejected["invocation_work"]["audited_study_passes"] == 0
    assert rejected["invocation_work"]["attempted_study_passes"] == 1


@pytest.mark.parametrize("scope", ["root", "parent"])
def test_capture_readback_rejects_another_valid_bundle(tmp_path, monkeypatch, scope):
    from shutil import copytree

    artifacts = importlib.import_module("evaluation.cooperation.case18_artifacts")
    commands = importlib.import_module("evaluation.cooperation.case18_commands")
    study = importlib.import_module("evaluation.cooperation.case18_study")
    replacement = tmp_path / "seed8"
    artifacts.write_case18_bundle(
        study.run_case18_extension(seed=8, enabled=True), replacement, enabled=True
    )
    parent = tmp_path / "parent"
    parent.mkdir()
    target = parent / "seed7"
    write = commands._write

    def changed(*args, **kwargs):
        result = write(*args, **kwargs)
        if scope == "parent":
            parent.rename(tmp_path / "old-parent")
            parent.mkdir()
        else:
            target.rename(tmp_path / "old-root")
        copytree(replacement, target)
        return result

    monkeypatch.setattr(commands, "_write", changed)
    result = commands.execute(target, capture=True, seed=7, enabled=True)
    assert result["status"] == "rejected"
    assert result["failed_phase"] == "read_verification"
    assert "report" not in result
    work = result["invocation_work"]
    assert work["native_units"] == 3088
    assert work["audited_study_passes"] == 2
    assert work["attempted_study_passes"] == 3
    assert work["artifact_files_written"] == 86


def test_legacy_fingerprint_failure_discloses_unmeasured_native_work(tmp_path, monkeypatch):
    commands = importlib.import_module("evaluation.cooperation.case18_commands")
    native = importlib.import_module("evaluation.rmro.behavioral.study_artifacts")

    def unavailable(*args, **kwargs):
        raise OSError("installed source disappeared during fingerprint")

    monkeypatch.setattr(native, "implementation_digest", unavailable)
    target = tmp_path / "rejected"
    result = commands.execute(target, capture=True, enabled=True)
    assert result["status"] == "rejected"
    assert not target.exists()
    work = result["invocation_work"]
    assert work.get("native_legacy_invocations", 0) == 1
    assert work["unmeasured_failed_native_calls"] == 1
    assert work["native_work_is_lower_bound"] is True
    assert work["native_units"] == 0
    assert result["failed_phase"] == "capture"
