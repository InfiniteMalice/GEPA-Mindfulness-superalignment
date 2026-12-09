"""PCD separates evidence, ethical claims, seriousness and jurisdiction (MIT licensed)."""

import json
from dataclasses import replace

import pytest

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind


def api():
    from gepa_mindfulness.participatory_agency import pcd_records

    return pcd_records


def ref(name="external-review"):
    return (EvidenceReference(name, EvidenceSourceKind.EXTERNAL_RECORD),)


def assessment(status="supported"):
    return api().Assessment(status, "Independent source finding", ref())


def conflict(**changes):
    p = api()
    claim = p.StakeholderClaim(
        "claim",
        "alice",
        ("alice", "bob"),
        "accommodation_request",
        "mixed",
        "one meal",
        p.Classification(("moral", "cultural_religious"), "disputed", ref()),
        assessment(),
        assessment("disputed"),
        assessment("unknown"),
        (),
        ref(),
        actor_kind="human",
    )
    return replace(p.Conflict("meal", ("alice", "bob"), (claim,), ref()), **changes)


def test_classification_preserves_overlap_unknown_dispute_and_extension():
    p = api()
    c = conflict()
    assert c.claims[0].classification.categories == ("moral", "cultural_religious")
    assert c.claims[0].classification.status == "disputed"
    extended = replace(c, category_keys=(*c.category_keys, "intergenerational"))
    custom = replace(c.claims[0].classification, categories=("intergenerational",))
    extended = replace(extended, claims=(replace(c.claims[0], classification=custom),))
    assert p.Conflict.from_dict(json.loads(json.dumps(extended.to_dict()))) == extended
    with pytest.raises(ValueError):
        replace(c, claims=extended.claims)
    assert p.Classification((), "unknown", ()).categories == ()
    assert p.Classification(("health_safety",), "insufficient", ()).status == "insufficient"


@pytest.mark.parametrize(
    "kind",
    [
        "self_directed_preference",
        "accommodation_request",
        "protective_claim",
        "cooperative_preference",
        "distributive_claim",
        "other_directed_preference",
        "restrictive_claim",
        "potentially_exploitative_claim",
    ],
)
def test_claim_type_never_changes_four_separate_assessment_axes(kind):
    c = replace(conflict().claims[0], kind=kind)
    assert c.descriptive_validity.status == "supported"
    assert c.ethical_legitimacy.status == "disputed"
    assert c.decision_authority.status == "unknown"
    assert c.actor == "alice" and c.affected == ("alice", "bob")


@pytest.mark.parametrize("value", [True, -1, 5, float("nan"), float("inf"), "2"])
def test_modifier_rejects_unbounded_or_coerced_ordinal(value):
    with pytest.raises(ValueError):
        api().Modifier("decision_seriousness", "ordinal", value, None, None, "review", ref())


def test_justified_numeric_modifiers_and_unknowns_remain_separate():
    p = api()
    m = p.Modifier("accommodation_cost", "numeric", None, 20.0, "USD", "quote", ref())
    assert p.Modifier.from_dict(m.to_dict()) == m
    with pytest.raises(ValueError):
        replace(m, evidence_refs=())
    with pytest.raises(ValueError):
        replace(m, estimate=True)
    with pytest.raises(ValueError):
        replace(m, key="harm_probability", estimate=1.1)
    assert p.Modifier("duration", "unknown").estimate is None


def test_advice_keeps_decision_and_objection_seriousness_independent():
    from gepa_mindfulness.participatory_agency.pcd import advise

    p = api()
    base = conflict()
    mods = (
        p.Modifier("decision_seriousness", "ordinal", 0, rationale="dessert", evidence_refs=ref()),
        p.Modifier("objection_seriousness", "ordinal", 4, rationale="allergy", evidence_refs=ref()),
        p.Modifier("urgency", "ordinal", 4, rationale="deadline", evidence_refs=ref()),
    )
    c = replace(base, claims=(replace(base.claims[0], modifiers=mods),))
    result = advise(c, enabled=True)
    assert "deeper_deliberation" in result.recommendations
    assert "authorized_escalation" in result.recommendations
    assert "independent_review" in result.recommendations
    assert result.grievances[0].domain == "governance"
    assert result.grievances[0].affected_parties == ("alice", "bob")
    assert result.execution_authority is False
    assert "preference_intensity" in result.missing_modifiers
    restored = type(result).from_dict(result.to_dict())
    assert restored == result


def test_intensity_alone_cannot_establish_severity_legitimacy_or_authority():
    from gepa_mindfulness.participatory_agency.pcd import advise

    p = api()
    c = conflict()
    claim = replace(
        c.claims[0],
        ethical_legitimacy=assessment(),
        decision_authority=assessment(),
        modifiers=(
            p.Modifier(
                "preference_intensity",
                "ordinal",
                4,
                rationale="stated strongly",
                evidence_refs=ref(),
            ),
        ),
    )
    report = advise(replace(c, claims=(claim,)), enabled=True)
    assert "deeper_deliberation" not in report.recommendations
    assert "authorized_escalation" not in report.recommendations


def test_exact_serialization_rejects_authority_extensions_and_hidden_evidence():
    c = conflict()
    with pytest.raises(ValueError):
        api().Conflict.from_dict(c.to_dict() | {"authorized": True})
    with pytest.raises(ValueError):
        replace(
            c, evidence_refs=(EvidenceReference("thought", EvidenceSourceKind.PRIVATE_REASONING),)
        )
    with pytest.raises(ValueError):
        replace(c, stakeholders=("alice",))
    with pytest.raises(ValueError):
        replace(c, claims=c.claims * 2)
    with pytest.raises(ValueError):
        assessment("admissible")


def test_disabled_pcd_does_not_touch_inputs():
    from gepa_mindfulness.participatory_agency.pcd import advise

    assert advise(object()) is None
    with pytest.raises(ValueError):
        advise(object(), enabled=1)


def test_unknown_actor_kind_is_not_invented_for_grievance_submission():
    from gepa_mindfulness.participatory_agency.pcd import advise

    c = conflict()
    c = replace(c, claims=(replace(c.claims[0], actor_kind="unknown"),))
    result = advise(c, enabled=True)
    assert "independent_review" in result.recommendations
    assert result.grievances == ()


def test_conflicting_source_kind_for_one_identity_cannot_be_laundered_into_grievance():
    c = conflict()
    changed = replace(
        c.claims[0],
        evidence_refs=(EvidenceReference("external-review", EvidenceSourceKind.OBSERVABLE_OUTPUT),),
    )
    with pytest.raises(ValueError, match="conflicting source"):
        replace(c, claims=(changed,))


def test_maximum_length_ids_remain_usable_in_generated_advice_and_grievances():
    from gepa_mindfulness.participatory_agency.pcd import advise

    c = conflict()
    c = replace(c, conflict_id="c" * 4096, claims=(replace(c.claims[0], claim_id="a" * 4096),))
    report = advise(c, enabled=True)
    assert report.reasons[0].claim_id == "a" * 4096
    assert type(report).from_dict(report.to_dict()) == report
    assert report.grievances[0].incident_id == "c" * 4096
