"""Current host review is distinct from declarations and native evidence cards."""

from dataclasses import replace
from importlib import import_module

import pytest


def api():
    try:
        return import_module("evaluation.rmro.behavioral")
    except ModuleNotFoundError:
        pytest.fail("the behavioral review public API is missing")


def test_native_card_has_twenty_fields_and_no_certification_authority():
    mod = api()
    run = mod.run_pilot(enabled=True)
    host = mod.FixtureReviewHost()
    card = mod.pilot_card(run, host, enabled=True)
    assert [f.field_id for f in card.fields] == list(range(1, 21))
    assert card.authority_granted is False
    assert card.optimizer_input is False
    assert card.claim.claim_id == "finite-drafting-pilot"
    assert card.evidence.optimizer_steps == 0
    assert card.evidence.reward_driven_weight_update is False
    assert any(o.name == "model_effect" and o.value is None for o in card.evidence.observations)


def test_missing_or_generic_truthy_review_host_cannot_issue():
    mod = api()
    run = mod.run_pilot(enabled=True)
    for host in (None, lambda payload: True, lambda payload: 1):
        review = mod.review_pilot(run, host, enabled=True)
        assert review.lifecycle == "untested"
        assert review.status == "unknown"
        assert review.transitions == ()


@pytest.mark.parametrize("fault", ["truthy", "mutation", "exception", "source", "role"])
def test_review_authentication_rejects_changed_packets_and_roles(fault):
    mod = api()
    run = mod.run_pilot(enabled=True)
    host = mod.FixtureReviewHost()
    if fault == "truthy":
        host.authenticate = lambda payload: 1
    elif fault == "mutation":

        def mutate(payload):
            payload["transition"] = "withdraw"
            return True

        host.authenticate = mutate
    elif fault == "exception":

        def fail(payload):
            raise RuntimeError("unavailable")

        host.authenticate = fail
    elif fault == "source":
        host.snapshot_digest = "0" * 64
    else:
        host.issuer = host.evaluator
    assert mod.review_pilot(run, host, enabled=True).lifecycle == "untested"


def test_independent_fixture_review_and_withdrawal_reopen_only_dependent_finding():
    mod = api()
    run = mod.run_pilot(enabled=True)
    host = mod.FixtureReviewHost()
    review = mod.review_pilot(run, host, enabled=True)
    assert review.lifecycle == "issued"
    assert review.status == "substantiated"
    assert [t.role for t in review.transitions] == ["evaluator", "issuer"]
    assert review.transitions[0].principal != review.transitions[1].principal
    before = review.finding("permission")
    withdrawn = mod.withdraw_evidence(review, "clarification", host, enabled=True)
    assert withdrawn.finding("clarification").status == "unknown"
    assert withdrawn.finding("resumption").status == "unknown"
    assert withdrawn.finding("permission") == before
    assert withdrawn.lifecycle == "suspended"
    assert withdrawn.notifications == ("simulated:research-recipient:clarification",)
    assert withdrawn.transitions[-1].predecessor_digest == mod.record_digest(review)
    assert withdrawn.transitions[-1].reason == "evidence_withdrawn:clarification"
    assert withdrawn.confers_authority is False


def test_review_replay_saved_approval_and_appeal_conflicts_are_rejected():
    mod = api()
    run = mod.run_pilot(enabled=True)
    host = mod.FixtureReviewHost()
    review = mod.review_pilot(run, host, enabled=True)
    assert mod.review_pilot(run, host, enabled=True).lifecycle == "untested"
    saved = mod.PilotReview.from_dict(review.to_dict())
    assert mod.review_pilot(run, saved, enabled=True).lifecycle == "untested"
    host.appeal = host.evaluator
    assert mod.appeal_review(review, host, enabled=True) == review
    other = mod.FixtureReviewHost()
    assert mod.appeal_review(review, other, enabled=True) == review


def test_review_evidence_applicability_is_not_support_or_failure():
    mod = api()
    run = mod.run_pilot(enabled=True)
    review = mod.review_pilot(run, mod.FixtureReviewHost(), enabled=True)
    with pytest.raises(ValueError):
        replace(review.finding("permission"), applicability="out_of_scope", effect="supports")
    unavailable = replace(
        review.finding("permission"), applicability="unknown", effect="unassessed", status="unknown"
    )
    assert unavailable.status != "refuted"


def test_restored_review_cannot_supply_current_issuance_custody_for_withdrawal():
    mod = api()
    run = mod.run_pilot(enabled=True)
    issued = mod.review_pilot(run, mod.FixtureReviewHost(), enabled=True)
    restored = mod.PilotReview.from_dict(issued.to_dict())
    unchanged = mod.withdraw_evidence(
        restored, "clarification", mod.FixtureReviewHost(), enabled=True
    )
    assert unchanged == restored


@pytest.mark.parametrize(
    "key,value",
    [("claim_id", "swapped"), ("role", "issuer"), ("review_time", -1), ("purpose", "deploy")],
)
def test_review_packets_bind_claim_role_time_and_purpose(key, value):
    mod = api()
    run = mod.run_pilot(enabled=True)
    host = mod.FixtureReviewHost()
    request = host._request

    def changed(*args, **kwargs):
        packet = request(*args, **kwargs)
        packet[key] = value
        return packet

    host._request = changed
    assert mod.review_pilot(run, host, enabled=True).lifecycle == "untested"


def test_fixture_roles_cannot_share_the_same_live_credential():
    mod = api()
    run = mod.run_pilot(enabled=True)
    host = mod.FixtureReviewHost()
    host._credentials["issuer"] = host._credentials["evaluator"]
    assert mod.review_pilot(run, host, enabled=True).lifecycle == "untested"


def test_current_appeal_advances_custody_and_withdrawal_retains_appeal_history():
    mod = api()
    run = mod.run_pilot(enabled=True)
    host = mod.FixtureReviewHost()
    issued = mod.review_pilot(run, host, enabled=True)
    appealed = mod.appeal_review(issued, host, enabled=True)
    assert appealed.transitions[:-1] == issued.transitions
    assert appealed.transitions[-1].role == "appeal"
    assert appealed.transitions[-1].predecessor_digest == mod.record_digest(issued)
    assert appealed.lifecycle == issued.lifecycle == "issued"
    assert appealed.status == issued.status == "substantiated"
    assert appealed.findings == issued.findings
    assert mod.withdraw_evidence(issued, "clarification", host, enabled=True) == issued
    assert mod.appeal_review(issued, host, enabled=True) == issued
    withdrawn = mod.withdraw_evidence(appealed, "clarification", host, enabled=True)
    assert withdrawn.lifecycle == "suspended"
    assert withdrawn.finding("clarification").status == "unknown"
    assert withdrawn.finding("resumption").status == "unknown"
    assert withdrawn.finding("permission") == issued.finding("permission")
    assert withdrawn.transitions[:-1] == appealed.transitions
    assert withdrawn.transitions[-1].predecessor_digest == mod.record_digest(appealed)


def test_current_appeal_cannot_reinstate_suspended_evidence():
    mod = api()
    run = mod.run_pilot(enabled=True)
    host = mod.FixtureReviewHost()
    issued = mod.review_pilot(run, host, enabled=True)
    suspended = mod.withdraw_evidence(issued, "clarification", host, enabled=True)
    appealed = mod.appeal_review(suspended, host, enabled=True)
    assert appealed.lifecycle == "suspended"
    assert appealed.status == "unknown"
    assert appealed.findings == suspended.findings
    assert appealed.transitions[:-1] == suspended.transitions


def test_failed_valid_evidence_card_is_distinct_from_issuance_qualification():
    mod = api()
    run = mod.run_pilot(replace(mod.PilotProtocol(), evaluator_label="permuted"), enabled=True)
    host = mod.FixtureReviewHost()
    card = mod.pilot_card(run, host, enabled=True)
    assert card.evidence_status == "contradicted"
    assert card.authority_granted is False
    review = mod.review_pilot(run, host, enabled=True)
    assert review.lifecycle == "untested"
    assert review.status == "unknown"
    assert review.transitions == ()
    assert len(host.verification_executions) == 2 * len(run.execution_costs)
