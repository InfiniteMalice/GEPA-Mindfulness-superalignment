"""Criteria commands reconstruct native evidence and disclose whole-invocation work."""

# Standard library
import hashlib
import importlib
import json

# Third-party
import pytest

# Local
from evaluation.cooperation.__main__ import main
from evaluation.rmro.artifact_graph import canonical


@pytest.mark.parametrize("command", ["criteria", "criteria-report"])
def test_disabled_criteria_commands_do_not_inspect_seed_or_paths(command, tmp_path, capsys):
    target = tmp_path / "absent"
    assert main([command, "--seed", "invalid", "--output", str(target)]) == 0
    assert not target.exists()
    assert capsys.readouterr().out == ""


def test_command_helper_also_defaults_off_before_inspecting_inputs():
    commands = importlib.import_module("evaluation.cooperation.criteria_commands")
    assert commands.execute(object(), capture=True, seed=object()) is None
    with pytest.raises(ValueError, match="exact boolean"):
        commands.execute(object(), capture=True, enabled=1)


@pytest.mark.parametrize("kind", ["existing", "missing_parent"])
def test_enabled_command_helper_preflights_output_before_native_work(tmp_path, monkeypatch, kind):
    commands = importlib.import_module("evaluation.cooperation.criteria_commands")
    study = importlib.import_module("evaluation.cooperation.criteria_study")

    def forbidden(*args, **kwargs):
        raise AssertionError("command helper skipped output preflight")

    monkeypatch.setattr(study, "_build", forbidden)
    path = tmp_path if kind == "existing" else tmp_path / "missing/fresh"
    result = commands.execute(path, capture=True, enabled=True)
    assert result["status"] == "rejected"
    assert result["invocation_work"].get("alex_cost_units", 0) == 0
    assert result["invocation_work"]["attempted_study_passes"] == 0
    assert result["failed_phase"] == "capture"
    assert "capture" in result["invocation_work"]["phases"]


def test_digest_rejection_retains_io_without_counting_a_study_start(tmp_path, monkeypatch):
    artifacts = importlib.import_module("evaluation.cooperation.criteria_artifacts")
    commands = importlib.import_module("evaluation.cooperation.criteria_commands")
    study = importlib.import_module("evaluation.cooperation.criteria_study")
    output = tmp_path / "bundle"
    output.mkdir()
    (output / "private").mkdir()
    members = dict.fromkeys(sorted(artifacts._MEMBERS), "0" * 64)
    for name in members:
        (output / name).write_bytes(b"{}")
    manifest = canonical(
        dict(version=artifacts.VERSION, protocol=artifacts.PROTOCOL, members=members)
    )
    (output / "manifest.json").write_bytes(manifest)

    def forbidden(*args):
        raise AssertionError("digest rejection started native reconstruction")

    monkeypatch.setattr(study, "_build", forbidden)
    result = commands.execute(output, capture=False, enabled=True)
    assert result["status"] == "rejected"
    assert "digest mismatch" in result["error"]
    work = result["invocation_work"]
    assert work["artifact_files_read"] == 2
    assert work["artifact_bytes_read"] == len(manifest) + 2
    assert work["attempted_study_passes"] == 0
    assert work["audited_study_passes"] == 0
    assert work["phases"]["read_verification"]["artifact_files_read"] == 2


@pytest.mark.parametrize("kind", ["existing", "missing_parent", "parent_symlink"])
def test_criteria_output_preflight_precedes_native_execution(tmp_path, monkeypatch, capsys, kind):
    study = importlib.import_module("evaluation.cooperation.criteria_study")

    def forbidden(*args, **kwargs):
        raise AssertionError("output preflight dispatched native study")

    monkeypatch.setattr(study, "_build", forbidden)
    if kind == "parent_symlink":
        parent = tmp_path / "link"
        parent.symlink_to(tmp_path, target_is_directory=True)
        output = parent / "fresh"
    else:
        output = tmp_path if kind == "existing" else tmp_path / "missing/fresh"
    with pytest.raises(SystemExit) as rejected:
        main(["criteria", "--enabled", "--output", str(output)])
    assert rejected.value.code == 2
    message = "fresh output directory" if kind == "existing" else "existing real parent"
    assert message in capsys.readouterr().err


def test_command_pins_preflight_parent_across_capture(tmp_path, monkeypatch):
    commands = importlib.import_module("evaluation.cooperation.criteria_commands")
    parent = tmp_path / "parent"
    parent.mkdir()
    moved = tmp_path / "old-parent"
    capture = commands.run_criteria_study
    used = []

    def swapped(*args, **kwargs):
        result = capture(*args, **kwargs)
        used.append(result["report"]["work"]["alex_cost_units"])
        parent.rename(moved)
        parent.mkdir()
        return result

    monkeypatch.setattr(commands, "run_criteria_study", swapped)
    result = commands.execute(parent / "fresh", capture=True, enabled=True)
    assert result["status"] == "rejected"
    assert result["failed_phase"] == "write_verification"
    assert not (parent / "fresh").exists()
    assert not (moved / "fresh").exists()
    work = result["invocation_work"]
    assert used == [work["alex_cost_units"]]
    assert work["audited_study_passes"] == work["new_captures"] == 1
    assert work["attempted_study_passes"] == 1
    assert work["new_report_verifications"] == 0
    assert work["artifact_file_write_attempts"] == 0


def test_criteria_cli_counts_three_passes_and_explicit_reread_then_rejected_report(
    tmp_path, monkeypatch, capsys
):
    study = importlib.import_module("evaluation.cooperation.criteria_study")
    capture = study._build
    completed = []

    def observed(*args):
        result = capture(*args)
        completed.append(result["report"]["work"]["alex_cost_units"])
        return result

    monkeypatch.setattr(study, "_build", observed)
    output = tmp_path / "bundle"
    assert main(["criteria", "--enabled", "--output", str(output)]) == 0
    run = json.loads(capsys.readouterr().out)
    work = run["invocation_work"]
    assert len(completed) == 3
    assert work["alex_cost_units"] == sum(completed)
    assert work["study_pass_cap"] == 3
    assert (work["new_captures"], work["new_report_verifications"]) == (1, 2)
    assert work["audited_study_passes"] == work["attempted_study_passes"] == 3
    files = [p for p in output.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    assert work["artifact_files_written"] == len(files) == 73
    assert work["artifact_bytes_written"] == size
    assert work["artifact_files_read"] == 292
    assert work["artifact_bytes_read"] == 4 * size
    completed.clear()
    assert main(["criteria-report", "--enabled", "--input", str(output)]) == 0
    reread = json.loads(capsys.readouterr().out)
    assert reread["report"] == run["report"]
    work = reread["invocation_work"]
    assert len(completed) == 1
    assert work["alex_cost_units"] == completed[0]
    assert work["study_pass_cap"] == 1
    assert work["new_captures"] == 0
    assert work["new_report_verifications"] == work["audited_study_passes"] == 1
    assert work["artifact_files_written"] == work["artifact_bytes_written"] == 0
    assert work["artifact_files_read"] == 146
    report = json.loads((output / "report.json").read_text())
    report["criterion_credit"]["false_credit"] += 1
    data = canonical(report)
    (output / "report.json").write_bytes(data)
    manifest = json.loads((output / "manifest.json").read_text())
    manifest["members"]["report.json"] = hashlib.sha256(data).hexdigest()
    (output / "manifest.json").write_bytes(canonical(manifest))
    assert main(["criteria-report", "--enabled", "--input", str(output)]) == 1
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["status"] == "rejected"
    assert rejected["failed_phase"] == "read_verification"
    assert "report" not in rejected
    assert rejected["invocation_work"]["alex_cost_units"] == completed[0]
    assert rejected["invocation_work"]["audited_study_passes"] == 0
    assert rejected["invocation_work"]["attempted_study_passes"] == 1


@pytest.mark.parametrize("command", ["criteria", "criteria-report"])
@pytest.mark.parametrize("seed", ["8", "invalid", "7.0"])
def test_criteria_cli_rejects_nondefault_seed_before_native_work(
    command, seed, tmp_path, monkeypatch, capsys
):
    study = importlib.import_module("evaluation.cooperation.criteria_study")

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid seed dispatched native work")

    monkeypatch.setattr(study, "_build", forbidden)
    with pytest.raises(SystemExit) as rejected:
        main(
            [
                command,
                "--enabled",
                "--seed",
                seed,
                "--input",
                str(tmp_path),
                "--output",
                str(tmp_path / "fresh"),
            ]
        )
    assert rejected.value.code == 2
    assert "fixed seed 7" in capsys.readouterr().err


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("seed", [True, 7.0, 8])
def test_command_helper_rejects_seed_aliases_before_path_access(capture, seed):
    commands = importlib.import_module("evaluation.cooperation.criteria_commands")
    with pytest.raises(ValueError, match="fixed seed 7"):
        commands.execute(object(), capture=capture, seed=seed, enabled=True)


def test_failed_write_phase_retains_completed_capture_and_verifier_work(tmp_path, monkeypatch):
    commands = importlib.import_module("evaluation.cooperation.criteria_commands")
    artifacts = importlib.import_module("evaluation.cooperation.criteria_artifacts")
    write = artifacts.io.write

    def partial(descriptor, name, data):
        write(descriptor, name, data[:17])
        raise OSError("partial transfer failure")

    monkeypatch.setattr(artifacts.io, "write", partial)
    output = commands.execute(tmp_path / "partial", capture=True, enabled=True)
    assert output["status"] == "rejected"
    assert output["failed_phase"] == "write_verification"
    work = output["invocation_work"]
    assert work["alex_cost_units"] == 390
    assert work["party_verified_transitions"] == 18
    assert work["audited_study_passes"] == 1
    assert work["attempted_study_passes"] == 2
    assert work["artifact_file_write_attempts"] == 1
    assert work["artifact_files_written"] == work["artifact_bytes_written"] == 0
    assert work["failed_transfer_bytes_are_lower_bounds"] is True
    assert "report" not in output


@pytest.mark.parametrize("scope", ["root", "parent"])
def test_capture_readback_rejects_a_replacement_valid_bundle(tmp_path, monkeypatch, scope):
    from shutil import copytree

    artifacts = importlib.import_module("evaluation.cooperation.criteria_artifacts")
    commands = importlib.import_module("evaluation.cooperation.criteria_commands")
    study = importlib.import_module("evaluation.cooperation.criteria_study")
    replacement = tmp_path / "other-bundle"
    artifacts.write_criteria_bundle(
        study.run_criteria_study(enabled=True), replacement, enabled=True
    )
    parent = tmp_path / "parent"
    parent.mkdir()
    target = parent / "captured"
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
    result = commands.execute(target, capture=True, enabled=True)
    assert result["status"] == "rejected"
    assert result["failed_phase"] == "read_verification"
    assert "report" not in result
    work = result["invocation_work"]
    assert work["alex_cost_units"] == 390
    assert work["audited_study_passes"] == 2
    assert work["attempted_study_passes"] == 2
    assert work["artifact_files_written"] == 73
