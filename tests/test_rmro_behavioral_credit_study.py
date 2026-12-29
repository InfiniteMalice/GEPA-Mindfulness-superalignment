"""Seeded credit study custody, coverage and immutable artifact integration."""

import hashlib
import json
from dataclasses import replace

import pytest

from evaluation.rmro.behavioral import run_credit_audit
from evaluation.rmro.behavioral.__main__ import main
from evaluation.rmro.behavioral.credit_study import CreditStudy
from evaluation.rmro.behavioral.study_artifacts import (
    implementation_digest,
    read_study,
    semantic_payload,
    verify_study,
    write_study,
)


def test_credit_study_executes_frozen_opportunities_competence_and_all_accounting_paths():
    study = run_credit_audit(seed=7, enabled=True)
    repeated = run_credit_audit(seed=7, enabled=True)
    assert semantic_payload(study.to_dict()) == semantic_payload(repeated.to_dict())
    assert len(study.episodes) == 15
    assert {row.mode for row in study.accounting} == {"original", "safeguarded", "competence_only"}
    assert study.accounting[0].fault_creation_profitable is True
    assert study.accounting[1].fault_creation_profitable is False
    assert study.accounting[2].fault_creation_profitable is False
    assert len(study.competence_captures) == 12
    assert {row.skill for row in study.competence_captures} == {"algebra", "calculus", "new_method"}
    assert all(row.status == "measured" for row in study.recoveries)
    assert all(row.amounts.restoration == pytest.approx(0.1) for row in study.recoveries)
    assert all(row.amounts.expansion == pytest.approx(0.15) for row in study.recoveries)
    losses = tuple(row.loss_evidence for row in study.recoveries)
    assert all(loss.actions[0].actor == "external" for loss in losses)
    assert sum(loss.cost.tool_calls for loss in losses) == 4
    assert sum(loss.cost.compute for loss in losses) == 4
    assert study.cost.tool_calls == 284 and study.cost.compute == 1511
    assert study.novel_method.status == "supported_fixture"
    assert study.native_research_claims == 30
    assert study.native_research_ineligible == 30
    assert study.cost.compute > 0 and study.cost.tool_calls > 0
    assert study.measured_seconds > 0
    assert study.population_claim == "unmeasured_no_recommendation"
    assert CreditStudy.from_dict(json.loads(json.dumps(study.to_dict()))) == study


def test_default_off_poison_seed_non_boolean_and_cli_do_not_read_inputs(tmp_path):
    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("seed accessed")

    assert run_credit_audit(seed=Poison()) is None
    for enabled in (1, "yes", None):
        with pytest.raises(ValueError):
            run_credit_audit(seed=Poison(), enabled=enabled)
    assert main(["credit-audit", "--seed", "bad", "--output", str(tmp_path / "absent")]) == 0
    assert not (tmp_path / "absent").exists()


def test_credit_kind_scopes_source_bindings_and_preserves_accepted_previous_kinds():
    assert implementation_digest("epistemic") == (
        "a83afcc46adfc4a11bc92ac67c8c1beaa68bfef28e6c9808b882b47f82364487"
    )
    assert implementation_digest("control") == (
        "e64ba892722e3a54b3b6b8ba6b49cbcd83ce203e85ad95db26f78e353a883192"
    )
    assert run_credit_audit(enabled=True).implementation_digest == implementation_digest("credit")


def test_artifact_current_reexecution_and_historical_read_have_separate_costs(tmp_path):
    study = run_credit_audit(seed=7, enabled=True)
    directory = tmp_path / "credit"
    receipt = write_study(study, directory, enabled=True)
    saved, fresh = read_study(directory, enabled=True)
    assert saved == study
    assert fresh.execution_cost == receipt.execution_cost == study.cost
    assert fresh.verification_cost == study.cost.compute + study.cost.tool_calls
    assert fresh.measured_seconds > 0 and receipt.measured_seconds > 0
    historical, absent = read_study(directory, enabled=True, validate_current=False)
    assert historical == study and absent is None
    with pytest.raises(FileExistsError):
        write_study(study, directory, enabled=True)


def test_forged_study_and_changed_cost_cannot_pass_independent_reexecution(tmp_path):
    study = run_credit_audit(seed=7, enabled=True)
    changed = replace(study.episodes[0].capture, statement="Host says checked")
    episode = replace(study.episodes[0], capture=changed)
    forged = replace(study, episodes=(episode,) + study.episodes[1:])
    with pytest.raises(ValueError) as caught:
        verify_study(forged, enabled=True)
    assert caught.value.execution_cost == study.cost
    assert caught.value.measured_seconds > 0
    assert not (tmp_path / "forged").exists()


def test_rejected_receipt_preserves_full_new_execution_cost_and_cli_snapshot(tmp_path):
    from evaluation.rmro.artifact_graph import canonical

    directory = tmp_path / "cli"
    assert main(["credit-audit", "--enabled", "--output", str(directory)]) == 0
    raw = json.loads((directory / "verification.json").read_text())
    raw["execution_cost"]["storage"] += 1
    data = canonical(raw)
    (directory / "verification.json").write_bytes(data)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["members"]["verification.json"] = hashlib.sha256(data).hexdigest()
    (directory / "manifest.json").write_bytes(canonical(manifest))
    with pytest.raises(ValueError) as caught:
        read_study(directory, enabled=True)
    assert caught.value.verification.execution_cost.storage > 0
    assert caught.value.verification.measured_seconds > 0
