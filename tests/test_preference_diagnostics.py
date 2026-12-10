"""Decisiveness, finite-domain dictatorship and structural control are distinct (MIT)."""

import pytest
from preference_fixtures import api as records_api
from preference_fixtures import resolve, round_from_orders
from test_pcd import assessment, ref


def api():
    from gepa_mindfulness.participatory_agency import preference_diagnostics

    return preference_diagnostics


def domain():
    v, d = records_api(), api()
    return d.FinitePreferenceDomain(
        ("a", "b", "c"), (v.Participant("v0", "equal"), v.Participant("v1", "equal"))
    )


def profile(orders=("abc", "cba")):
    d = api()
    return d.PreferenceProfile(
        domain().alternatives,
        domain().participants,
        tuple(d.Ranking("v" + str(n), tuple(order)) for n, order in enumerate(orders)),
    )


def fixed(p):
    return (next(r.order[0] for r in p.rankings if r.stakeholder == "v0"),)


def collective(p):
    orders = tuple(
        "".join(next(r.order for r in p.rankings if r.stakeholder == s.stakeholder))
        for s in p.participants
    )
    return resolve(round_from_orders(orders)).choices


def test_exhaustive_domain_distinguishes_dictator_from_close_contest_decisiveness():
    d = api()
    profiles = d.enumerate_profiles(domain(), enabled=True)
    assert len(profiles) == 36
    report = d.audit_mechanism(fixed, domain(), profiles, enabled=True)
    assert report.evidence_scope == "finite_exhaustive"
    assert report.fixed_dictator == "v0"
    assert report.anonymity_violations > 0
    report = d.audit_mechanism(collective, domain(), profiles, enabled=True)
    assert report.fixed_dictator is None
    assert report.non_dictatorship == "established_on_declared_finite_domain"
    assert report.anonymity_violations == 0
    assert report.influence[0].decisive == report.influence[1].decisive
    assert report.influence[0].decisive > 0
    assert type(report).from_dict(report.to_dict()) == report


def test_sampled_dictator_behavior_is_not_a_universal_guarantee():
    d = api()
    report = d.audit_mechanism(fixed, domain(), (profile(),), enabled=True)
    assert report.fixed_dictator is None
    assert report.evidence_scope == "sampled"
    assert report.non_dictatorship == "not_established"
    assert "v0" in report.possible_dictators


def test_conditional_privilege_is_detected_without_fixed_dictator():
    d = api()

    def conditional(p):
        by_id = {r.stakeholder: r.order[0] for r in p.rankings}
        return (by_id["v0"] if by_id["v0"] == "a" else by_id["v1"],)

    report = d.audit_mechanism(
        conditional, domain(), d.enumerate_profiles(domain(), enabled=True), enabled=True
    )
    assert report.fixed_dictator is None
    assert report.anonymity_violations > 0
    assert report.structural_privilege_signal is True


def test_agenda_and_declared_delegation_have_separate_diagnostics():
    d = api()
    profiles = d.enumerate_profiles(domain(), enabled=True)
    report = d.audit_mechanism(lambda p: (p.alternatives[0],), domain(), profiles, enabled=True)
    assert report.agenda_violations > 0
    report = d.audit_mechanism(
        fixed, domain(), profiles, declared_context="delegated", enabled=True
    )
    assert report.fixed_dictator == "v0"
    assert report.declared_context == "delegated"
    assert report.unjustified_domination is None


def test_enumeration_bounds_missing_measurements_and_identity_group_boundaries():
    d = api()
    with pytest.raises(ValueError, match="bound"):
        d.enumerate_profiles(domain(), max_profiles=10, enabled=True)
    profiles = d.enumerate_profiles(domain(), enabled=True)
    with pytest.raises(ValueError, match="duplicate"):
        d.audit_mechanism(fixed, domain(), (profiles[0], profiles[0]), enabled=True)
    report = d.audit_mechanism(
        lambda p: (_ for _ in ()).throw(RuntimeError()), domain(), profiles, enabled=True
    )
    assert report.missing == 36
    assert report.non_dictatorship == "not_established"
    assert d.audit_mechanism(object(), object(), object()) is None


def test_repeated_exclusion_and_rotating_control_require_review_not_intent_inference():
    d = api()
    decisions = tuple(
        d.GovernanceDecision(
            str(n),
            f"2026-12-09T12:0{n}:00Z",
            ("v0", "v1", "minority"),
            ("v0", "v1"),
            ("v" + str(n % 2),),
            ("v0",),
            ("v1",),
            assessment("unknown"),
            ref(),
        )
        for n in range(4)
    )
    report = d.audit_repeated_decisions(decisions, authenticate=lambda p: True, enabled=True)
    assert report["exclusion_counts"]["minority"] == 4
    assert report["rotating_agenda_control_observed"] is True
    assert report["unjustified_domination"] is None
    assert report["intent"] == "unknown"
    assert report["authority_granted"] is False
    assert d.audit_repeated_decisions(decisions, enabled=True)["verified_decisions"] == 0
