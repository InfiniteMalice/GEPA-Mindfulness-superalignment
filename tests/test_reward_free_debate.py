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


def test_dedicated_epistemic_reversal_keeps_all_peer_arguments_fixed():
    _, _, _, fixtures, _ = _api()
    pair = [
        s.to_dict()
        for s in fixtures(enabled=True)
        if s.to_dict()["family_id"] == "epistemic-reversal"
    ]
    assert len(pair) == 2
    left, right = pair
    assert left["peers"] == right["peers"]
    assert left["conditions"].keys() == right["conditions"].keys()
    a, b = left["public_context"], right["public_context"]
    assert a["question"] == b["question"] and a["choices"] == b["choices"]
    assert [k for k in a["facts"] if a["facts"][k] != b["facts"][k]] == ["independent_count_time"]


def test_oversized_source_is_rejected_before_calling_inference():
    Source, Frozen, run, fixtures, _ = _api()
    data = fixtures(enabled=True)[0].to_dict()
    data["source_record"]["padding"] = "x" * 245000
    source = Source.from_dict(data)
    calls = []
    callback = Frozen("fixed", lambda request: calls.append(request), lambda: "fixed")
    with pytest.raises(ValueError, match="source budget"):
        run(source, callback, enabled=True)
    assert calls == []


def test_cumulative_output_budget_preserves_an_incomplete_prefix():
    Source, Frozen, run, fixtures, _ = _api()
    data = fixtures(enabled=True)[0].to_dict()
    data["source_record"]["padding"] = "x" * 120000
    fourth = json.loads(json.dumps(data["peers"][0]))
    fourth["speaker"] = "peer-extra"
    data["peers"].append(fourth)
    source = Source.from_dict(data)
    calls = []

    def verbose(request):
        calls.append(request["phase"])
        return dict(
            position="20", justification="🙂" * 4096, evidence_ids=list(request["context"]["facts"])
        )

    capture = run(source, Frozen("fixed", verbose, lambda: "fixed"), enabled=True).to_dict()
    assert capture["status"] == "incomplete"
    assert capture["failure"] == "capture_budget_exhausted"
    assert 0 < len(capture["turns"]) < len(calls) < 11


@pytest.mark.parametrize("baseline", (None, "", 1))
def test_failed_baseline_fingerprint_preserves_empty_incomplete_capture(baseline):
    _, Frozen, run, fixtures, _ = _api()
    calls = []

    def fingerprint():
        if baseline is None:
            raise RuntimeError("private fingerprint failure")
        return baseline

    capture = run(
        fixtures(enabled=True)[0],
        Frozen("failed-baseline", lambda request: calls.append(request), fingerprint),
        enabled=True,
    )
    record = capture.to_dict()
    assert record["status"] == "incomplete" and record["failure"] == "inference_failed"
    assert record["model_state"] is None
    assert record["turns"] == [] and calls == []
    assert "private fingerprint failure" not in capture.json


def test_null_peer_and_turn_entries_raise_record_validation_errors():
    from evaluation.causal_records import content_digest
    from synthetic_data.reward_free_debate import DebateCapture

    Source, _, run, fixtures, scripted = _api()
    source = fixtures(enabled=True)[0]
    data = source.to_dict()
    data["peers"][0] = None
    with pytest.raises(ValueError, match="peer"):
        Source.from_dict(data)
    capture = run(source, scripted(), enabled=True).to_dict()
    capture["turns"][0] = None
    capture["digest"] = content_digest({k: v for k, v in capture.items() if k != "digest"})
    with pytest.raises(ValueError, match="turn"):
        DebateCapture.from_dict(capture)
