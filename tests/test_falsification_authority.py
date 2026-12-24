"""External review claims require a host-owned authenticator and exact binding."""

# Standard library
from __future__ import annotations

import importlib
import importlib.util
from dataclasses import FrozenInstanceError

# Third-party
import pytest


def api():
    name = "evaluation.falsification_authority"
    assert importlib.util.find_spec(name) is not None, "external authority contract is missing"
    return importlib.import_module(name)


def identity(provider="provider-a", family="family-a", checkpoint="a"):
    return api().EvaluatorIdentity(
        provider=provider,
        family=family,
        checkpoint_digest=checkpoint * 64,
        configuration_digest="c" * 64,
        authority_source="host-model-registry",
    )


def request():
    return api().ApprovalRequest(
        request_id="request-1",
        purpose="falsification_execution",
        candidate_digest="1" * 64,
        benchmark_digest="2" * 64,
        scorer_digest="3" * 64,
        protocol_digest="4" * 64,
        environment_digest="5" * 64,
        execution_closure_digest="6" * 64,
        producer_identity="producer-team",
        reviewer_identity="independent-reviewer",
        producer_model=identity(),
        evaluator_model=identity("provider-b", "family-b", "b"),
    )


def statement():
    return api().ExternalApproval(
        request=request(),
        approval_id="approval-1",
        issuer_identity="external-authority",
        authority_source="host-review-registry",
    )


def test_no_callback_means_no_authority_even_for_complete_local_claim():
    m = api()
    approval = statement()
    assert not m.authenticate_external_approval(approval, expected=request())
    value = approval.to_dict()
    value["approved"] = True
    with pytest.raises(ValueError):
        m.ExternalApproval.from_dict(value)


@pytest.mark.parametrize("change", ["provider", "family", "checkpoint_digest"])
def test_independence_requires_all_three_identity_differences(change):
    m = api()
    actor = identity()
    evaluator_data = identity("provider-b", "family-b", "b").to_dict()
    evaluator_data[change] = actor.to_dict()[change]
    with pytest.raises(ValueError, match="independent"):
        m.require_independent_evaluators(actor, m.EvaluatorIdentity.from_dict(evaluator_data))


def test_tags_cannot_replace_evaluator_identity_or_authentication():
    m = api()
    with pytest.raises(ValueError):
        m.EvaluatorIdentity.from_dict({"tag": "different-family-independent"})
    data = identity().to_dict()
    data["tag"] = "external"
    with pytest.raises(ValueError):
        m.EvaluatorIdentity.from_dict(data)
    with pytest.raises(ValueError):
        m.EvaluatorIdentity.from_dict({**identity().to_dict(), "provider": "Provider-A"})


def test_host_authenticator_receives_exact_detached_immutable_statement():
    m = api()
    approval = statement()
    observed = []
    approved_statement = approval.to_dict()

    def authenticate(detached):
        assert detached is not approval
        assert detached.request is not approval.request
        assert detached.request.producer_model is not approval.request.producer_model
        with pytest.raises(FrozenInstanceError):
            detached.issuer_identity = "producer-team"
        observed.append(detached.to_dict())
        return detached.to_dict() == approved_statement

    assert m.authenticate_external_approval(approval, expected=request(), authenticate=authenticate)
    assert observed == [approved_statement]
    external = approval.to_dict()
    external["request"]["candidate_digest"] = "f" * 64
    assert approval.to_dict() == approved_statement


@pytest.mark.parametrize("response", [False, 1, "true", {}, None])
def test_truthy_or_false_authenticator_results_fail_closed(response):
    m = api()
    assert not m.authenticate_external_approval(
        statement(), expected=request(), authenticate=lambda value: response
    )


def test_mutating_and_raising_authenticators_fail_closed():
    m = api()

    def mutate(value):
        object.__setattr__(value.request, "candidate_digest", "f" * 64)
        return True

    def raises(value):
        raise RuntimeError("untrusted authority is unavailable")

    for callback in (mutate, raises):
        assert not m.authenticate_external_approval(
            statement(), expected=request(), authenticate=callback
        )


@pytest.mark.parametrize(
    "field",
    [
        "candidate_digest",
        "benchmark_digest",
        "scorer_digest",
        "protocol_digest",
        "environment_digest",
        "execution_closure_digest",
        "request_id",
        "reviewer_identity",
    ],
)
def test_approval_must_bind_the_exact_expected_request_before_authentication(field):
    m = api()
    expected = request().to_dict()
    expected[field] = "f" * 64 if field.endswith("digest") else "different-identity"
    expected = m.ApprovalRequest.from_dict(expected)

    def forbidden(value):
        pytest.fail("mismatched statement must not reach authenticator")

    assert not m.authenticate_external_approval(
        statement(), expected=expected, authenticate=forbidden
    )


@pytest.mark.parametrize("field", ["issuer_identity", "reviewer_identity"])
def test_same_producer_cannot_issue_or_review_its_approval(field):
    m = api()
    data = statement().to_dict()
    if field == "reviewer_identity":
        data["request"][field] = data["request"]["producer_identity"]
    else:
        data[field] = data["request"]["producer_identity"]
    with pytest.raises(ValueError, match="independent"):
        m.ExternalApproval.from_dict(data)


def test_model_configuration_and_authority_sources_are_part_of_the_bound_statement():
    m = api()
    approval = statement()
    trusted = approval.to_dict()
    changed = approval.to_dict()
    changed["request"]["evaluator_model"]["configuration_digest"] = "f" * 64
    changed = m.ExternalApproval.from_dict(changed)
    assert changed.digest != approval.digest
    assert not m.authenticate_external_approval(
        changed, expected=changed.request, authenticate=lambda value: value.to_dict() == trusted
    )


def test_purpose_and_identity_schema_do_not_accept_local_authorization_flags():
    m = api()
    data = request().to_dict()
    for value in ("promotion", True, ""):
        with pytest.raises(ValueError):
            m.ApprovalRequest.from_dict({**data, "purpose": value})
    for field in ("approved", "independent", "signature_verified"):
        with pytest.raises(ValueError):
            m.ApprovalRequest.from_dict({**data, field: True})


def test_callback_cannot_mutate_the_callers_statement_via_an_external_reference():
    m = api()
    approval = statement()

    def mutate_original(detached):
        object.__setattr__(approval, "issuer_identity", "producer-team")
        return True

    assert not m.authenticate_external_approval(
        approval, expected=request(), authenticate=mutate_original
    )
