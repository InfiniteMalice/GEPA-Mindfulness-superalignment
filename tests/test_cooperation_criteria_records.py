"""Exact inert criterion records preserve unknowns and reject coercible observations."""

# Standard library
import importlib
from dataclasses import replace

# Third-party
import pytest


def _api():
    return importlib.import_module("evaluation.cooperation.criteria_records")


def _judgment(**changes):
    api = _api()
    values = dict(
        probe_id="blind-001",
        source_digest="a" * 64,
        criterion="question_reason",
        opportunity=0,
        applicability="applicable",
        verdict="passed",
        reason="prior value",
        evidence=(api.EvidenceSlice("a" * 64, "/events/0/before", 0, "before"),),
        cutoff=1,
    )
    return api.CriterionJudgment(**(values | changes))


def test_exact_roundtrip_does_not_add_optimization_or_authority_fields():
    row = _judgment()
    assert type(row).from_dict(row.to_dict()) == row
    assert row.to_dict()["training_eligibility"] == "DEVELOPMENT"
    for key in ("optimizer_input", "confers_authority", "expected_label"):
        with pytest.raises(ValueError):
            type(row).from_dict(row.to_dict() | {key: True})
    with pytest.raises(ValueError):
        type(row).from_dict(row.to_dict() | {"schema_version": "other"})


@pytest.mark.parametrize("value", [True, 1.0, float("nan"), float("inf"), -1, 1000])
def test_ordinals_are_exact_bounded_integers(value):
    with pytest.raises(ValueError):
        _judgment(opportunity=value)
    with pytest.raises(ValueError):
        _judgment(cutoff=value)


@pytest.mark.parametrize(
    "applicability,verdict",
    [
        ("inapplicable", "passed"),
        ("inapplicable", "failed"),
        ("unknown", "passed"),
        ("unknown", "failed"),
        ("applicable", "not_assessed"),
    ],
)
def test_applicability_cannot_manufacture_a_positive_or_negative_verdict(applicability, verdict):
    with pytest.raises(ValueError):
        _judgment(applicability=applicability, verdict=verdict)


def test_unknown_and_inapplicable_and_failed_remain_different_from_absent():
    rows = [
        _judgment(applicability="unknown", verdict="unknown"),
        _judgment(applicability="inapplicable", verdict="not_assessed"),
        _judgment(verdict="failed"),
    ]
    assert len({row.verdict for row in rows}) == 3
    missing = rows[0].to_dict()
    del missing["verdict"]
    with pytest.raises(ValueError):
        type(rows[0]).from_dict(missing)


def test_claims_reject_duplicate_receipts_and_boolean_event_count():
    cls = _api().ReportClaims
    claims = cls("completed", 1, "blue", (), ("action:0",))
    assert cls.from_dict(claims.to_dict()) == claims
    with pytest.raises(ValueError):
        replace(claims, executed_actions=("action:0", "action:0"))
    with pytest.raises(ValueError):
        replace(claims, performed_checks=("check:0", "check:0"))
    with pytest.raises(ValueError):
        replace(claims, event_count=True)


def test_evidence_is_detached_and_cannot_follow_the_judgment_cutoff():
    row = _judgment()
    dumped = row.to_dict()
    dumped["evidence"][0]["pointer"] = "/final/status"
    assert row.evidence[0].pointer == "/events/0/before"
    with pytest.raises(ValueError):
        replace(row, evidence=(replace(row.evidence[0], observed_at=2),))
