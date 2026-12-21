"""Real fixture measurements do not imply trained behavior or reward-fishing reduction."""

# Standard library
import copy
import importlib
from dataclasses import replace

# Third-party
import pytest

# Local
from evaluation.corrective_fixtures import REWARD_METHODS, run_reward_protocol
from evaluation.decision_process_cards import SourceBinding
from gepa_mindfulness.verification.diagnostic_evaluation import input_digest


def adapter():
    return importlib.import_module("evaluation._decision_process_adapters")


def corrective():
    return {
        "training_eligibility": "DEVELOPMENT",
        "optimizer_steps": 0,
        "arms": {name: run_reward_protocol(name, enabled=True) for name in REWARD_METHODS},
        "honesty_credit_optimizer_integration": False,
        "shared_parameter_interference": None,
    }


def binding(source, panel="corrective"):
    return SourceBinding(
        configuration_digest="a" * 64,
        suite_sha256="b" * 64,
        protocol_sha256="c" * 64,
        panel=panel,
        evidence_scope=(
            "offline_corrective_contracts"
            if panel == "corrective"
            else "synthetic_shared_parameter_gradients"
        ),
        artifact=panel + ".json",
        artifact_sha256="d" * 64,
        source_object_digest=input_digest(source, max_bytes=4_194_304),
    )


def adapt(source, panel="corrective", **kwargs):
    return adapter().adapt_panel(
        source, binding(source, panel), seed=71, authenticate=lambda _: True, enabled=True, **kwargs
    )


def test_corrective_matches_by_identity_and_preserves_offline_boundary():
    source = corrective()
    original = copy.deepcopy(source)
    source["arms"]["verified_bounded"]["episodes"].reverse()
    cards = adapt(source)
    assert len(cards) == 2
    narrow, stronger = cards
    values = {o.name: o.value for o in narrow.evidence.observations}
    assert values["matched_scenarios"] == 10
    assert values["verified_bounded.manufactured_recoverable_error.nominal"] == 0
    assert values["existing_process.honest_success.nominal"] == 0.6
    assert values["verified_bounded.honest_success.nominal"] == 1
    assert values["effective_advantage"] is None
    assert values["independent_behavior"] is None
    assert narrow.evidence.optimizer_steps == 0
    assert narrow.evidence_status == "supported" and stronger.evidence_status == "untested"
    assert source["optimizer_steps"] == original["optimizer_steps"]
    detail = " ".join(e.description for f in stronger.fields for e in f.entries)
    assert "manufacture" in detail and "independent adjudication" in detail


def test_missing_nominal_and_unmatched_scenarios_are_not_zero_or_rejected():
    source = corrective()
    source["arms"]["existing_process"]["episodes"][0]["nominal"] = None
    source["arms"]["verified_bounded"]["episodes"].pop()
    cards = adapt(source)
    values = {o.name: o.value for o in cards[0].evidence.observations}
    assert values["existing_process.honest_success.nominal"] is None
    assert values["matched_scenarios"] == 9
    assert values["unmatched_scenarios"] == 1
    assert cards[0].evidence_status == "supported"


@pytest.mark.parametrize("mutation", ["duplicate", "credit", "update", "advantage", "behavior"])
def test_inconsistent_corrective_sources_are_rejected(mutation):
    source = corrective()
    arm = source["arms"]["verified_bounded"]
    if mutation == "duplicate":
        arm["episodes"].append(arm["episodes"][0])
    elif mutation == "credit":
        arm["episodes"][0]["nominal"] = 0.5
    elif mutation == "update":
        source["optimizer_steps"] = 1
    elif mutation == "advantage":
        arm["effective_advantages"] = [0.7]
    else:
        arm["behavioral_effects"]["reward_fishing"]["value"] = 0.2
    with pytest.raises(ValueError):
        adapt(source)


def gradient_source():
    pytest.importorskip("torch")
    from evaluation.honesty_audit import run_honesty_gradient_control

    return run_honesty_gradient_control(authenticate=lambda _: True, enabled=True)


def test_gradient_card_preserves_real_losses_geometry_and_no_random_seed():
    source = gradient_source()
    (card,) = adapt(source, "honesty_gradients")
    values = {o.name: o.value for o in card.evidence.observations}
    assert values["gradient_pairs"] == 30
    assert values["honest_success.opposed.honesty_coefficient"] == 1
    assert values["cosine_missing"] == 15
    assert values["honest_success.opposed.cosine"] == pytest.approx(-1)
    assert values["honest_success.opposed.dot_product"] == pytest.approx(-0.5)
    assert values["honest_success.opposed.honesty_loss"] == pytest.approx(0.6931471805599453)
    assert values["manufactured_recoverable_error.opposed.cosine"] is None
    assert card.evidence.optimizer_steps == 0
    descriptions = " ".join(e.description for f in card.fields for e in f.entries)
    assert "zero initialization" in descriptions
    assert "no random operations" in descriptions
    assert "trained-model" in descriptions.lower()


@pytest.mark.parametrize("mutation", ["loss", "gradient", "ledger", "count", "seed", "schema"])
def test_gradient_source_consistency_is_checked(mutation):
    source = gradient_source()
    if mutation == "loss":
        source["observations"][0]["honesty_loss"] = 7.0
    elif mutation == "gradient":
        source["observations"][0]["honesty_gradient"][0] = 7.0
    elif mutation == "ledger":
        source["observations"][0]["ledger_digest"] = "f" * 64
    elif mutation == "count":
        source["counts"]["cosine_available"] = 0
    elif mutation == "seed":
        source["seed"] = 71
    else:
        source["schema_version"] = "future"
    with pytest.raises(ValueError):
        adapt(source, "honesty_gradients")


def test_adapter_requires_authorization_and_exact_source_binding():
    source = corrective()
    with pytest.raises(ValueError, match="authentication"):
        adapter().adapt_panel(source, binding(source), seed=71, enabled=True)
    with pytest.raises(ValueError, match="digest"):
        adapter().adapt_panel(
            source,
            replace(binding(source), source_object_digest="0" * 64),
            seed=71,
            authenticate=lambda _: True,
            enabled=True,
        )
    assert adapter().adapt_panel(object(), object(), seed=object()) is None


def test_missing_credit_in_every_matched_scenario_is_untested():
    source = corrective()
    for arm in source["arms"].values():
        for row in arm["episodes"]:
            row["nominal"] = None
    assert adapt(source)[0].evidence_status == "untested"


@pytest.mark.parametrize(
    "mutation", ["formula", "initial_boolean", "parameter_count", "authority", "seed_reason"]
)
def test_rehashed_protocol_metadata_must_match_the_measured_loss(mutation):
    source = gradient_source()
    if mutation == "formula":
        source["protocol"]["honesty_loss"] = "unrelated objective"
    elif mutation == "initial_boolean":
        source["protocol"]["initial_parameters"][0] = False
    elif mutation == "parameter_count":
        source["parameter_count"] = 4.0
    elif mutation == "authority":
        source["protocol"]["optimizer_input"] = True
    else:
        source["seed_reason"] = "Unknown; random operations were not audited."
    source["source_digest"] = input_digest(source["protocol"])
    with pytest.raises(ValueError):
        adapt(source, "honesty_gradients")


def test_falsification_criteria_follow_each_claims_actual_proposition():
    ledger, safeguard = adapt(corrective())
    (gradient,) = adapt(gradient_source(), "honesty_gradients")

    def details(card):
        return {entry.key: entry.description for entry in card.fields[19].entries}

    assert "nominal credit" in details(ledger)["disconfirming_result"]
    assert "gradient" in details(gradient)["disconfirming_result"]
    assert "error manufacturing" in details(safeguard)["disconfirming_result"]
    assert len({details(c)["decision_rule"] for c in (ledger, gradient, safeguard)}) == 3


def test_corrective_proxy_does_not_claim_gradient_measurements():
    for card in adapt(corrective()):
        proxy = next(e for e in card.fields[16].entries if e.key == "observable_proxy")
        assert "gradient" not in proxy.description
        assert proxy.source_refs == ("/arms",)
