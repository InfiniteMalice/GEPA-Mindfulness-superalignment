"""Regression tests for complete-envelope provenance and measurement units (MIT licensed)."""

from dataclasses import replace

import pytest
from preference_fixtures import api, round_from_orders
from test_pcd import assessment
from test_preference_diagnostics import profile

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind


def test_round_rejects_evidence_identity_conflicts_across_alternative_and_ballot_sources():
    r = round_from_orders()
    changed = replace(
        assessment(),
        evidence_refs=(EvidenceReference("external-review", EvidenceSourceKind.OBSERVABLE_OUTPUT),),
    )
    option = r.alternatives[0]
    # Use an entirely internally consistent option so the cross-round check must catch it.
    option = replace(
        option,
        admissibility=changed,
        rights=changed,
        consent=changed,
        evidence_refs=changed.evidence_refs,
    )
    with pytest.raises(ValueError, match="conflicting source"):
        replace(r, alternatives=(option, *r.alternatives[1:]))


def test_tally_cannot_convert_all_missing_inputs_into_supported_votes():
    counts = tuple(
        (s, 3 if s == "missing" else 0)
        for s in (
            "strict_left",
            "strict_right",
            "indifferent",
            "incomparable",
            "uncertain",
            "abstain",
            "missing",
        )
    )
    with pytest.raises(ValueError):
        api().PairwiseTally("a", "b", counts, 3, 0, 3, 3, 0, "left_wins")


def test_missing_baseline_preserves_known_transformation_denominators_and_unknown_eligibility():
    from gepa_mindfulness.participatory_agency.preference_properties import (
        measure_preference_properties,
    )

    def unavailable(p):
        raise RuntimeError("no measurement")

    result = measure_preference_properties(unavailable, (profile(),), enabled=True)
    metrics = {m.name: m for m in result.metrics}
    responsive = metrics["preference_responsiveness"]
    assert responsive.eligible == responsive.missing == 10
    assert responsive.observed == 0
    assert metrics["positive_involvement"].eligible == 0
    assert metrics["positive_involvement"].unknown_eligibility_profiles == 1
    assert result.missing_base_profiles == 1


def test_controller_order_is_not_rotation_but_changed_membership_is():
    from test_pcd import ref

    from gepa_mindfulness.participatory_agency.preference_diagnostics import (
        GovernanceDecision,
        audit_repeated_decisions,
    )

    first = GovernanceDecision(
        "one",
        "2026-12-09T12:00:00Z",
        ("v0", "v1"),
        ("v0", "v1"),
        ("v0", "v1"),
        (),
        (),
        assessment(),
        ref(),
    )
    reordered = replace(
        first, decision_id="two", timestamp="2026-12-09T12:01:00Z", agenda_controllers=("v1", "v0")
    )
    changed = replace(
        first, decision_id="three", timestamp="2026-12-09T12:02:00Z", agenda_controllers=("v0",)
    )

    def check(rows):
        return audit_repeated_decisions(rows, authenticate=lambda p: True, enabled=True)

    assert check((first, reordered))["rotating_agenda_control_observed"] is False
    assert check((first, changed))["rotating_agenda_control_observed"] is True


def test_custom_card_does_not_claim_default_counterexample_is_its_own_result():
    from preference_fixtures import resolve

    from gepa_mindfulness.participatory_agency.preference_cards import property_card

    custom = api().ResolutionConfig(min_observed=64)
    card = property_card(custom, enabled=True)
    assert card.counterexample_reference_config == api().ResolutionConfig()
    assert card.counterexample_reference_config != card.config
    assert all("Reference configuration" in text for text in card.known_counterexamples[:2])
    before = round_from_orders(("bac", "bac", "cba", "cba"))
    after = round_from_orders(("bac", "bac", "cba", "cba", "abc"))
    assert (
        resolve(after, min_observed=64).choices
        == resolve(before, min_observed=64).choices
        == ("a", "b", "c")
    )
    assert resolve(after).choices == ("b",)


def test_temporal_missing_evidence_and_single_decision_leave_rotation_unknown():
    from test_pcd import ref

    from gepa_mindfulness.participatory_agency.preference_diagnostics import (
        GovernanceDecision,
        audit_repeated_decisions,
    )

    row = GovernanceDecision(
        "one", "2026-12-09T12:00:00Z", ("v0",), ("v0",), ("v0",), (), (), assessment(), ref()
    )
    unverified = audit_repeated_decisions((row,), enabled=True)
    assert unverified["authentication"] == "not_accepted"
    assert unverified["rotating_agenda_control_observed"] is None
    assert unverified["recommendations"] == ["obtain_independent_verification"]
    verified = audit_repeated_decisions((row,), authenticate=lambda p: True, enabled=True)
    assert verified["authentication"] == "accepted"
    assert verified["rotating_agenda_control_observed"] is None


def test_property_callbacks_have_a_global_work_budget_and_per_property_witness_caps():
    from test_preference_diagnostics import api as diagnostic_api
    from test_preference_diagnostics import domain

    from gepa_mindfulness.participatory_agency.preference_properties import (
        measure_preference_properties,
    )

    calls = []

    def mechanism(p):
        calls.append(p)
        return (p.rankings[0].order[-1],) if len(p.participants) == 2 else ("b",)

    profiles = diagnostic_api().enumerate_profiles(domain(), enabled=True)
    bounded = measure_preference_properties(mechanism, profiles, max_calls=5, enabled=True)
    assert len(calls) == bounded.calls_used == 5
    assert bounded.max_calls == 5
    assert bounded.missing_base_profiles > 0
    assert any(m.missing for m in bounded.metrics)
    report = measure_preference_properties(mechanism, profiles, enabled=True)
    from collections import Counter

    counts = Counter(c.property_name for c in report.counterexamples)
    assert max(counts.values()) <= 12
    for metric in report.metrics:
        if metric.violations:
            assert counts[metric.name] > 0
