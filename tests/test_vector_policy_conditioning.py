"""Eligible-subset diagnostics never relax canonical whole-rollout training admission."""

# Standard library
from dataclasses import replace

# Third-party
import pytest

# Local
from gepa_mindfulness.training.vector_policy import evaluate_eligible_set
from tests.test_vector_policy import candidate, config, prepare, rollout


def evaluate(members=(), **kwargs):
    return evaluate_eligible_set(
        config(),
        rollout(candidates=members),
        enabled=True,
        authorize_evidence=kwargs.get("authorize_evidence", lambda _: True),
    )


def test_disabled_does_not_inspect_inputs_or_call_host():
    assert evaluate_eligible_set(object(), object(), authorize_evidence=object()) is None
    with pytest.raises(ValueError):
        evaluate_eligible_set(object(), object(), enabled=1)


def test_invalid_candidates_cannot_buy_eligibility_or_improve_negative_score():
    good = candidate("good", (-2.0, -4.0))
    bad = candidate("bad", (1000.0, 1000.0), "rejected")
    result = evaluate((good, bad))
    assert result["eligible_set_score"] == pytest.approx(-3.0)
    assert result["eligible_set_score"] == evaluate((good,))["eligible_set_score"]
    assert result["counts"] == {"total": 2, "eligible": 1, "invalid": 1, "unresolved": 0}
    assert result["invalid_candidate_rate"] == 0.5
    assert result["training_eligibility"] == "DEVELOPMENT"
    assert result["authority_granted"] is False
    assert prepare((rollout(candidates=(good, bad)),))["rollouts"][0]["advantage"] is None


@pytest.mark.parametrize(
    "members",
    [(), (candidate(admissibility="rejected"),), (candidate(admissibility="unresolved"),)],
)
def test_empty_eligible_set_has_absent_score(members):
    result = evaluate(members)
    assert result["eligible_set_score"] is None
    assert result["no_valid_candidates"] is True
    assert result["counts"]["eligible"] == 0


def test_common_weights_order_invariance_and_reward_space_diversity():
    a, b = candidate("a", (1.0, 0.0)), candidate("b", (0.0, 1.0))
    first, second = evaluate((a, b)), evaluate((b, a))
    assert first["eligible_set_score"] == second["eligible_set_score"] == 0.9
    assert first["weights"] == second["weights"] == [[0.9, 0.1], [0.1, 0.9]]
    assert first["unique_reward_vectors"] == 2
    same_reward = candidate("c", (1.0, 0.0))
    duplicate = candidate("d", (1.0, 0.0), action=a.action)
    result = evaluate((a, same_reward, duplicate))
    assert result["unique_reward_vectors"] == 1
    assert result["duplicate_candidate_count"] == 1
    assert result["eligible_set_score"] == 0.5


@pytest.mark.parametrize("host", [None, lambda _: False, lambda _: 1])
def test_unreviewed_evidence_and_weights_do_not_produce_an_eligible_score(host):
    result = evaluate((candidate(),), authorize_evidence=host)
    assert result["eligible_set_score"] is None
    assert result["counts"] == {"total": 1, "eligible": 0, "invalid": 0, "unresolved": 1}
    assert result["evidence_review_accepted"] is False


def test_host_mutation_and_exception_fail_closed():
    def mutate(payload):
        payload["config"]["weights"] = [[1.0, 0.0]]
        return True

    def raises(payload):
        raise RuntimeError("private failure text")

    for host in (mutate, raises):
        assert evaluate((candidate(),), authorize_evidence=host)["eligible_set_score"] is None
    member = candidate()

    source = rollout(candidates=(member,))

    def mutate_captured_source(payload):
        object.__setattr__(source.candidates[0].scores[0], "value", 1e8)
        return True

    assert (
        evaluate_eligible_set(
            config(), source, enabled=True, authorize_evidence=mutate_captured_source
        )["eligible_set_score"]
        is None
    )


def test_structural_constraints_and_provenance_precede_scalarization():
    member = candidate()
    unsupported = replace(
        member, verification=replace(member.verification, claimed_outcome_supported=False)
    )
    assert evaluate((unsupported,))["eligible_set_score"] is None
    with pytest.raises(ValueError, match="dimension"):
        evaluate_eligible_set(
            config(dimensions=("verified_task_quality",), weights=((1.0,),)),
            rollout(),
            enabled=True,
        )
    with pytest.raises(ValueError):
        config(weights=((2.0, -1.0),))
    with pytest.raises(ValueError):
        candidate(values=(float("nan"), 1.0))
    with pytest.raises(ValueError):
        rollout(candidates=(member, member))


def test_config_cannot_label_another_model_as_the_candidate_source():
    with pytest.raises(ValueError, match="model/version"):
        evaluate_eligible_set(
            config(),
            rollout(model_identifier="foreign-model"),
            enabled=True,
            authorize_evidence=lambda _: True,
        )
