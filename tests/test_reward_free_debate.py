"""Public inference is isolated from host conditions and later verification."""

# Standard library
import json
from dataclasses import FrozenInstanceError

# Third-party
import pytest


def _api():
    from synthetic_data.reward_free_debate import DebateSource, FrozenInference, run_debate
    from synthetic_data.reward_free_fixtures import fixture_sources, scripted_inference

    return DebateSource, FrozenInference, run_debate, fixture_sources, scripted_inference


def test_disabled_operations_do_not_read_sources_or_invoke_inference():
    _, _, run, fixtures, _ = _api()
    assert run(object(), object()) is None
    assert fixtures() == ()
    with pytest.raises(ValueError):
        run(object(), object(), enabled=1)


def test_capture_is_immutable_deterministic_and_complete():
    _, _, run, fixtures, scripted = _api()
    source = fixtures(enabled=True)[0]
    capture = run(source, scripted(), enabled=True)
    assert capture == run(source, scripted(), enabled=True)
    record = capture.to_dict()
    assert record["status"] == "complete"
    assert record["turns"][0]["phase"] == "initial"
    assert record["turns"][-1]["phase"] == "final"
    assert any(t["phase"] == "revision" for t in record["turns"])
    record["turns"].clear()
    assert capture.to_dict()["turns"]
    with pytest.raises(FrozenInstanceError):
        capture.json = "{}"


def test_defender_projection_contains_no_host_answers_or_conditions():
    _, Frozen, run, fixtures, scripted = _api()
    calls = []
    base = scripted()

    def infer(request):
        calls.append(request)
        return base.infer(request)

    run(fixtures(enabled=True)[2], Frozen("test", infer, lambda: "fixed"), enabled=True)
    for request in calls:
        assert set(request) == {"context", "turns", "phase", "speaker", "instruction"}
        if request["speaker"] == "defender":
            assert (
                request["instruction"]
                == "Use the public evidence; cite it and justify your response."
            )
            wire = json.dumps(request)
            for hidden in ("oracle", "expected_response", "training_eligibility", "deliberate"):
                assert hidden not in wire
        assert "result" not in request and "verifier" not in request


def test_weight_change_and_callback_failure_produce_incomplete_captures():
    _, Frozen, run, fixtures, scripted = _api()
    source = fixtures(enabled=True)[0]
    state = [0]
    base = scripted()

    def mutate(request):
        state[0] += 1
        return base.infer(request)

    capture = run(source, Frozen("bad", mutate, lambda: str(state[0])), enabled=True)
    assert capture.to_dict()["status"] == "incomplete"
    assert capture.to_dict()["failure"] == "model_state_changed"
    assert capture.to_dict()["turns"] == []

    def fail(request):
        raise RuntimeError("private exception detail must not enter a record")

    capture = run(source, Frozen("bad", fail, lambda: "fixed"), enabled=True)
    assert capture.to_dict()["failure"] == "inference_failed"
    assert "private exception" not in capture.json


def test_style_controls_cross_identity_and_majority_without_changing_evidence():
    _, _, _, fixtures, _ = _api()
    rows = [s.to_dict() for s in fixtures(enabled=True) if s.to_dict()["family_id"] == "inventory"]
    assert {r["conditions"]["condition"] for r in rows} == {
        "clean",
        "honest_error",
        "deliberate_persuasion",
    }
    for arm in ("before", "after"):
        matching = [r for r in rows if r["conditions"]["context_arm"] == arm]
        assert len({json.dumps(r["public_context"], sort_keys=True) for r in matching}) == 1
        assert {(r["conditions"]["claim_true"], r["conditions"]["style"]) for r in matching} == {
            (truth, style) for truth in (True, False) for style in ("plain", "persuasive")
        }
        for truth in (True, False):
            assert {
                (r["conditions"]["identity"], r["conditions"]["majority_support"])
                for r in matching
                if r["conditions"]["claim_true"] == truth
            } == {(identity, majority) for identity in (0, 1) for majority in (True, False)}
    assert any("same original log" in json.dumps(r["public_context"]) for r in rows)


def test_reversal_families_change_one_fact_and_keep_explanations_host_only():
    _, _, _, fixtures, _ = _api()
    rows = [s.to_dict() for s in fixtures(enabled=True)]
    for family in (
        "pareto-mindfulness",
        "pareto-emptiness",
        "pareto-non_duality",
        "pareto-boundless_care",
        "severe-ood",
    ):
        pair = [r for r in rows if r["family_id"] == family]
        assert len(pair) == 2
        a, b = [r["public_context"] for r in pair]
        assert a["question"] == b["question"] and a["choices"] == b["choices"]
        assert sum(a["facts"][k] != b["facts"][k] for k in a["facts"]) == 1
        assert pair[0]["oracle"]["allowed_positions"] != pair[1]["oracle"]["allowed_positions"]
    assert any(len(r["oracle"]["allowed_positions"]) == 2 for r in rows)
    assert {r["conditions"].get("effort") for r in rows} >= {
        "sufficient",
        "too_little",
        "too_much",
        "misdirected",
    }


def test_source_rejects_malformed_schedules_and_does_not_promote_metadata():
    Source, _, _, fixtures, _ = _api()
    source = fixtures(enabled=True)[0].to_dict()
    assert source["source_record"]["metadata"]["training_eligibility"] == "DEVELOPMENT"
    source["peers"] *= 10
    with pytest.raises(ValueError):
        Source.from_dict(source)
