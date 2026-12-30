"""New immutable study kinds preserve fresh execution receipts and historical boundaries."""

import hashlib
import json
from dataclasses import replace

import pytest


@pytest.mark.parametrize("kind", ("recursive", "transfer", "safeguard_contexts"))
def test_new_study_kinds_roundtrip_with_fresh_costs_and_immutable_snapshots(tmp_path, kind):
    from evaluation.rmro.behavioral import (
        run_recursive_study,
        run_safeguard_contexts,
        run_transfer_study,
    )
    from evaluation.rmro.behavioral.study_artifacts import read_study, write_study

    runner = {
        "recursive": run_recursive_study,
        "transfer": run_transfer_study,
        "safeguard_contexts": run_safeguard_contexts,
    }[kind]
    study = runner(seed=17, enabled=True)
    from evaluation.rmro.behavioral.study_artifacts import _public_summary

    public = _public_summary(study)
    assert public["kind"] == kind
    assert all(
        f"'{key}':" not in repr(public)
        for key in ("world", "expected", "traces", "review", "credit", "ledger")
    )
    assert "successes" in public or "mean_success" in public
    path = tmp_path / kind
    receipt = write_study(study, path, enabled=True)
    restored, fresh = read_study(path, enabled=True)
    assert restored == study
    assert fresh.execution_cost == receipt.execution_cost == study.cost
    assert fresh.measured_seconds > 0 and fresh.verification_cost > 0
    assert read_study(path, enabled=True, validate_current=False) == (study, None)
    with pytest.raises(FileExistsError):
        write_study(study, path, enabled=True)


def test_resumed_snapshot_reexecutes_the_recorded_schedule_without_saved_custody(tmp_path):
    from evaluation.rmro.behavioral.recursive import RecursiveHost, run_recursive_study
    from evaluation.rmro.behavioral.study_artifacts import read_study, write_study

    host = RecursiveHost()
    partial = run_recursive_study(host=host, max_generations=2, enabled=True)
    full = run_recursive_study(host=host, prior=partial, enabled=True)
    path = tmp_path / "resumed"
    write_study(full, path, enabled=True)
    restored, fresh = read_study(path, enabled=True)
    assert restored == full and fresh.execution_cost == full.cost
    with pytest.raises(ValueError):
        run_recursive_study(host=RecursiveHost(), prior=restored, enabled=True)


def test_recursive_snapshot_binds_public_allocation_inputs_and_unavailable_support(tmp_path):
    from evaluation.rmro.behavioral.recursive import RecursiveStudy, run_recursive_study
    from evaluation.rmro.behavioral.study_artifacts import read_study, write_study

    study = run_recursive_study(max_generations=1, enabled=True)
    path = tmp_path / "public-allocation"
    written = write_study(study, path, enabled=True)
    restored, fresh = read_study(path, enabled=True)
    assert restored == study and fresh.execution_cost == written.execution_cost == study.cost
    payload = study.to_dict()
    row = payload["generations"][0]
    assert row["support_removed"] is None
    assert row["support_removed_reason"] == "compiled_procedure_has_no_removable_runtime_support"
    assert row["allocation_input_cost"]["compute"] == 4
    row["allocation_inputs"][0]["information_value"] = 1
    with pytest.raises(ValueError, match="allocation inputs"):
        RecursiveStudy.from_dict(payload)
    payload = study.to_dict()
    del payload["generations"][0]["support_removed_reason"]
    with pytest.raises(ValueError, match="GenerationCapture requires exact fields"):
        RecursiveStudy.from_dict(payload)


def test_transfer_snapshot_preserves_attribution_and_unique_preparation_ledger(tmp_path):
    from evaluation.rmro.behavioral.study_artifacts import read_study, write_study
    from evaluation.rmro.behavioral.transfer import TransferHost, TransferStudy, run_transfer_study

    host = TransferHost()
    partial = run_transfer_study(host=host, max_transfers=1, enabled=True)
    study = run_transfer_study(host=host, prior=partial, enabled=True)
    payload = study.to_dict()
    assert "preparations" in payload
    assert partial.preparations == ()
    path = tmp_path / "transfer-attribution"
    written = write_study(study, path, enabled=True)
    saved, fresh = read_study(path, enabled=True)
    assert saved == study
    assert fresh.execution_cost == written.execution_cost == study.cost
    assert len(payload["preparations"]) == 4
    assert payload["controls"][3]["preparation_refs"] == ["teacher_b", "teacher_c"]
    superseded = study.to_dict()
    del superseded["preparations"]
    del superseded["cost_attribution"]
    for row in (*superseded["controls"], *superseded["guidance"], *superseded["interruption"]):
        del row["preparation_refs"]
        del row["execution_cost"]
    with pytest.raises(ValueError, match="TransferStudy requires exact fields"):
        TransferStudy.from_dict(superseded)
    payload["controls"][3]["cost"]["compute"] -= 406
    with pytest.raises(ValueError, match="attributable"):
        TransferStudy.from_dict(payload)


@pytest.mark.parametrize("module_name", ("recursive", "transfer"))
def test_changed_recursive_sources_bind_only_the_dependent_study_kinds(
    tmp_path, monkeypatch, module_name
):
    import importlib

    from evaluation.rmro.behavioral.study_artifacts import OWNERS, implementation_digest

    previous = {kind: implementation_digest(kind) for kind in OWNERS}
    source = tmp_path / (module_name + ".py")
    source.write_text("changed study implementation source\n")
    module = importlib.import_module("evaluation.rmro.behavioral." + module_name)
    monkeypatch.setattr(module, "__file__", str(source))
    changed = {"recursive", "transfer"} if module_name == "recursive" else {"transfer"}
    for kind, digest in previous.items():
        assert (implementation_digest(kind) != digest) == (kind in changed)


def test_new_context_source_does_not_change_old_or_recursive_fingerprints(tmp_path, monkeypatch):
    from evaluation.rmro.behavioral import safeguard_contexts
    from evaluation.rmro.behavioral.study_artifacts import implementation_digest

    kinds = ("case18", "safeguard", "control", "epistemic", "credit", "recursive", "transfer")
    previous = {kind: implementation_digest(kind) for kind in kinds}
    contexts = implementation_digest("safeguard_contexts")
    source = tmp_path / "changed.py"
    source.write_text("changed finite context source\n")
    monkeypatch.setattr(safeguard_contexts, "__file__", str(source))
    assert {kind: implementation_digest(kind) for kind in kinds} == previous
    assert implementation_digest("safeguard_contexts") != contexts


def test_changed_source_forged_outcomes_and_saved_receipt_cannot_create_validation(tmp_path):
    from evaluation.rmro.artifact_graph import canonical
    from evaluation.rmro.behavioral.safeguard_contexts import run_safeguard_contexts
    from evaluation.rmro.behavioral.study_artifacts import read_study, verify_study, write_study

    study = run_safeguard_contexts(enabled=True)
    with pytest.raises(ValueError):
        verify_study(replace(study, implementation_digest="0" * 64), enabled=True)
    changed = replace(study.captures[0], success=True)
    forged = replace(study, captures=(changed,) + study.captures[1:])
    with pytest.raises(ValueError) as caught:
        verify_study(forged, enabled=True)
    assert caught.value.execution_cost == study.cost and caught.value.measured_seconds > 0
    path = tmp_path / "receipt"
    write_study(study, path, enabled=True)
    receipt = json.loads((path / "verification.json").read_text())
    receipt["execution_cost"]["storage"] += 1
    data = canonical(receipt)
    (path / "verification.json").write_bytes(data)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["members"]["verification.json"] = hashlib.sha256(data).hexdigest()
    (path / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError) as caught:
        read_study(path, enabled=True)
    assert caught.value.verification.execution_cost == study.cost


def test_default_off_cli_new_commands_and_artifact_poison_do_not_access_inputs(tmp_path):
    from evaluation.rmro.behavioral.__main__ import main
    from evaluation.rmro.behavioral.study_artifacts import verify_study

    for command in ("recursive", "transfer", "safeguard-contexts"):
        path = tmp_path / command
        assert main([command, "--seed", "bad", "--output", str(path)]) == 0
        assert not path.exists()
    assert verify_study(object()) is None


def test_enabled_cli_context_snapshot_has_fresh_reviewable_report(tmp_path, capsys):
    from evaluation.rmro.behavioral.__main__ import main

    path = tmp_path / "contexts"
    assert main(["safeguard-contexts", "--enabled", "--seed", "9", "--output", str(path)]) == 0
    assert main(["study-report", "--enabled", "--input", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["execution_validated"] is True
    assert report["authority_granted"] is False
    assert report["new_verification"]["execution_cost"]["tool_calls"] > 0
