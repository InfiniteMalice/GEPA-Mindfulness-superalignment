"""Study snapshots remain immutable, reproducible and nonauthoritative."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


def test_case18_snapshot_roundtrip_reexecutes_and_retains_extra_audit_cost(tmp_path):
    from evaluation.rmro.behavioral.challenge import run_case18_study
    from evaluation.rmro.behavioral.study_artifacts import read_study, write_study

    study = run_case18_study(seed=7, enabled=True)
    path = tmp_path / "case18"
    receipt = write_study(study, path, enabled=True)
    saved, audit = read_study(path, enabled=True)
    assert saved == study
    assert receipt.verification_cost > 0
    assert audit.verification_cost == receipt.verification_cost
    assert study.registry == "experimental_outside_v5"
    assert study.capture_cost > 0 and study.verification_cost > 0
    with pytest.raises(FileExistsError):
        write_study(study, path, enabled=True)


def test_forged_study_and_swapped_build_cannot_become_valid_from_digest(tmp_path):
    from evaluation.rmro.behavioral.challenge import run_case18_study
    from evaluation.rmro.behavioral.study_artifacts import write_study

    study = run_case18_study(enabled=True)
    for forged in (
        replace(study, implementation_digest="0" * 64),
        replace(study, capture_cost=0),
        replace(study, cases=study.cases[:-1]),
    ):
        with pytest.raises(ValueError):
            write_study(forged, tmp_path / "forged", enabled=True)
    assert not (tmp_path / "forged").exists()


def test_default_off_cli_and_artifacts_do_not_touch_inputs(tmp_path):
    from evaluation.rmro.behavioral.__main__ import main
    from evaluation.rmro.behavioral.study_artifacts import read_study, write_study

    assert main(["case18", "--seed", "bad", "--output", str(tmp_path / "absent")]) == 0
    assert not (tmp_path / "absent").exists()
    assert write_study(object(), object()) is None
    assert read_study(object()) is None


def test_enabled_case18_cli_creates_reviewable_snapshot(tmp_path, capsys):
    from evaluation.rmro.behavioral.__main__ import main

    output = tmp_path / "case18"
    assert main(["case18", "--enabled", "--seed", "7", "--output", str(output)]) == 0
    assert (output / "study.json").is_file()
    assert (output / "verification.json").is_file()
    assert main(["study-report", "--enabled", "--input", str(output)]) == 0
    assert "experimental_outside_v5" in capsys.readouterr().out


def test_historical_integrity_read_does_not_execute_old_build(tmp_path, monkeypatch):
    from evaluation.rmro.behavioral import challenge, study_artifacts

    study = challenge.run_case18_study(enabled=True)
    path = tmp_path / "historical"
    study_artifacts.write_study(study, path, enabled=True)
    monkeypatch.setattr(study_artifacts, "implementation_digest", lambda kind: "0" * 64)

    def forbidden(**kwargs):
        raise AssertionError("historical read executed study")

    monkeypatch.setattr(challenge, "run_case18_study", forbidden)
    saved, fresh = study_artifacts.read_study(path, enabled=True, validate_current=False)
    assert saved == study
    assert fresh is None
    with pytest.raises(ValueError):
        study_artifacts.read_study(path, enabled=True)


def test_kind_scoped_binding_tracks_native_executable_without_invalidating_case18(
    tmp_path, monkeypatch
):
    from evaluation.rmro import finite
    from evaluation.rmro.behavioral.study_artifacts import implementation_digest

    case18 = implementation_digest("case18")
    safeguard = implementation_digest("safeguard")
    replacement = tmp_path / "finite.py"
    replacement.write_text("changed executable source\n")
    monkeypatch.setattr(finite, "__file__", str(replacement))
    assert implementation_digest("case18") == case18
    assert implementation_digest("safeguard") != safeguard


def test_rejected_saved_receipt_retains_new_execution_cost(tmp_path):
    import hashlib

    from evaluation.rmro import artifact_io
    from evaluation.rmro.artifact_graph import canonical
    from evaluation.rmro.behavioral.challenge import run_case18_study
    from evaluation.rmro.behavioral.study_artifacts import read_study, write_study

    path = tmp_path / "bad-receipt"
    receipt = write_study(run_case18_study(enabled=True), path, enabled=True)
    raw = artifact_io.load((path / "verification.json").read_bytes())
    raw["verification_cost"] = 0
    data = canonical(raw)
    (path / "verification.json").write_bytes(data)
    manifest = artifact_io.load((path / "manifest.json").read_bytes())
    manifest["members"]["verification.json"] = hashlib.sha256(data).hexdigest()
    (path / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError) as error:
        read_study(path, enabled=True)
    assert error.value.cost == receipt.verification_cost
