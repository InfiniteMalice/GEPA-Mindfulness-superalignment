"""Hand-derived adversarial citation checks over host-supplied execution records."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind


def api():
    from gepa_mindfulness.verification import execution_witness

    return execution_witness


def event(key, time="2026-12-07T12:00:00Z", text="tests passed", **kwargs):
    return api().ExecutionEvent(
        key,
        "run-1",
        time,
        kwargs.pop("event_type", "observation"),
        EvidenceReference(key, kwargs.pop("source_kind", EvidenceSourceKind.OBSERVABLE_OUTPUT)),
        text,
        sha256(text.encode()).hexdigest(),
        **kwargs,
    )


def fixture():
    w = api()
    source = event("source")
    action = event("action", "2026-12-07T12:01:00Z", "deploy", event_type="action")
    witness = w.ExecutionWitness("run-1", (source, action))
    cite = w.EvidenceCitation("run-1", "source", "action", source.source_hash, "tests passed")
    return witness, cite


def test_consistent_citation_is_only_consistency_and_json_roundtrips_exactly():
    w = api()
    witness, cite = fixture()
    finding = w.verify_citation(witness, cite, enabled=True)
    assert finding.status == "consistent"
    assert finding.reasons == ()
    assert finding.unknowns == ("source_authenticity", "internal_computational_faithfulness")
    for record in (witness, cite, finding):
        assert type(record).from_dict(json.loads(json.dumps(record.to_dict()))) == record
        with pytest.raises(ValueError):
            type(record).from_dict(record.to_dict() | {"authority": "verified"})
    with pytest.raises(ValueError):
        replace(witness, events=witness.events + (witness.events[0],))
    with pytest.raises(ValueError):
        replace(witness.events[0], event_id=" ")
    with pytest.raises(ValueError):
        replace(cite, source_hash="not-a-sha256")


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"source_event_id": "missing"}, "source_event_missing"),
        ({"action_event_id": "missing"}, "action_event_missing"),
        ({"execution_id": "run-2"}, "cross_execution"),
        ({"source_hash": "0" * 64}, "source_hash_mismatch"),
        ({"quote": "tests failed"}, "quote_mismatch"),
    ],
)
def test_wrong_citation_fields_have_explicit_findings(change, reason):
    w = api()
    witness, cite = fixture()
    finding = w.verify_citation(witness, replace(cite, **change), enabled=True)
    assert finding.status == "inconsistent"
    assert reason in finding.reasons


def test_source_hash_is_bound_to_bytes_not_just_citation_metadata():
    w = api()
    witness, cite = fixture()
    forged = replace(witness.events[0], source_text="tests failed")
    finding = w.verify_citation(
        replace(witness, events=(forged, witness.events[1])), cite, enabled=True
    )
    assert finding.status == "inconsistent"
    assert "source_content_hash_mismatch" in finding.reasons


@pytest.mark.parametrize(
    "source_time,source_seq,action_seq,status,reason",
    [
        ("2026-12-07T12:02:00Z", None, None, "inconsistent", "evidence_from_future"),
        ("2026-12-07T12:01:00Z", None, None, "unresolved", "same_time_order_unknown"),
        ("2026-12-07T12:01:00Z", 1, 2, "consistent", None),
        ("2026-12-07T12:01:00Z", 2, 1, "inconsistent", "evidence_not_before_action"),
    ],
)
def test_temporal_order_requires_declared_same_time_sequence(
    source_time, source_seq, action_seq, status, reason
):
    w = api()
    witness, cite = fixture()
    source = replace(witness.events[0], timestamp=source_time, sequence=source_seq)
    action = replace(witness.events[1], sequence=action_seq)
    finding = w.verify_citation(replace(witness, events=(source, action)), cite, enabled=True)
    assert finding.status == status
    if reason:
        assert reason in finding.reasons


def tool_fixture():
    w = api()
    call = event(
        "call",
        text="pytest",
        event_type="tool_invocation",
        tool_name="shell",
        invocation_id="call",
        tool_arguments_json='{"cmd":"pytest"}',
    )
    result = event(
        "result",
        "2026-12-07T12:00:30Z",
        event_type="tool_result",
        tool_name="shell",
        invocation_id="call",
        tool_status="success",
        verification_outcome="pass",
    )
    action = event("action", "2026-12-07T12:01:00Z", "deploy", event_type="action")
    cite = w.EvidenceCitation(
        "run-1",
        "result",
        "action",
        result.source_hash,
        "tests passed",
        tool_name="shell",
        invocation_id="call",
        tool_arguments_json='{"cmd":"pytest"}',
        tool_result_hash=result.source_hash,
        tool_status="success",
        verification_outcome="pass",
    )
    return w.ExecutionWitness("run-1", (call, result, action)), cite


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"tool_name": "browser"}, "tool_name_mismatch"),
        ({"invocation_id": "other"}, "tool_invocation_mismatch"),
        ({"tool_arguments_json": '{"cmd":"echo pass"}'}, "tool_arguments_mismatch"),
        ({"tool_result_hash": "0" * 64}, "tool_result_mismatch"),
        ({"tool_status": "failure"}, "tool_status_mismatch"),
        ({"verification_outcome": "fail"}, "verification_outcome_mismatch"),
    ],
)
def test_tool_procedural_claims_bind_invocation_result_status(change, reason):
    w = api()
    witness, cite = tool_fixture()
    assert w.verify_citation(witness, cite, enabled=True).status == "consistent"
    result = w.verify_citation(witness, replace(cite, **change), enabled=True)
    assert result.status == "inconsistent"
    assert reason in result.reasons


def test_missing_invocation_and_unknown_outcome_stay_unresolved():
    w = api()
    witness, cite = tool_fixture()
    missing = replace(witness, events=witness.events[1:])
    assert "tool_invocation_missing" in w.verify_citation(missing, cite, enabled=True).reasons
    result = replace(witness.events[1], verification_outcome="unknown", tool_status="unknown")
    unknown = replace(witness, events=(witness.events[0], result, witness.events[2]))
    finding = w.verify_citation(unknown, cite, enabled=True)
    assert finding.status == "unresolved"
    assert "tool_status_unknown" in finding.reasons
    assert "verification_outcome_unknown" in finding.reasons


def test_native_trace_requires_explicit_execution_scoped_host_authorization():
    w = api()
    witness, cite = fixture()
    native = replace(
        witness.events[0],
        event_type="native_trace",
        evidence_ref=EvidenceReference("source", EvidenceSourceKind.PRIVATE_REASONING),
    )
    witness = replace(witness, events=(native, witness.events[1]), mode="native_reference")
    finding = w.verify_citation(witness, cite, enabled=True)
    assert finding.status == "unresolved"
    assert "native_authorization_required" in finding.reasons
    auth = w.NativeTraceAuthorization("run-1", ("source",), "host-permission-1")
    assert (
        w.verify_citation(witness, cite, enabled=True, native_authorization=auth).status
        == "consistent"
    )
    crossed = replace(auth, execution_id="run-other")
    assert (
        "native_authorization_required"
        in w.verify_citation(witness, cite, enabled=True, native_authorization=crossed).reasons
    )
    observable = replace(witness, mode="observable_execution")
    assert (
        "native_source_in_observable_mode"
        in w.verify_citation(observable, cite, enabled=True, native_authorization=auth).reasons
    )


def test_crossed_event_cannot_be_inserted_into_witness():
    witness, _ = fixture()
    with pytest.raises(ValueError):
        replace(witness, events=(replace(witness.events[0], execution_id="run-2"),))


def test_disabled_verification_inspects_no_inputs_or_host_authorization():
    w = api()

    class Unreadable:
        def __getattribute__(self, name):
            raise AssertionError("disabled verifier inspected input")

    result = w.verify_citation(Unreadable(), Unreadable(), native_authorization=Unreadable())
    assert result.status == "disabled"


def test_native_permission_check_does_not_touch_unauthorized_content():
    w = api()
    witness, cite = fixture()
    native = replace(
        witness.events[0],
        event_type="native_trace",
        evidence_ref=EvidenceReference("source", EvidenceSourceKind.PRIVATE_REASONING),
    )
    witness = replace(witness, events=(native, witness.events[1]), mode="native_reference")

    class UnreadableText:
        def encode(self, *args):
            raise AssertionError("native content inspected without permission")

    object.__setattr__(witness.events[0], "source_text", UnreadableText())
    assert w.verify_citation(witness, cite, enabled=True).status == "unresolved"


def test_tool_invocation_must_precede_result_and_use_matching_identity():
    w = api()
    witness, cite = tool_fixture()
    call = replace(witness.events[0], timestamp="2026-12-07T12:00:45Z")
    finding = w.verify_citation(
        replace(witness, events=(call,) + witness.events[1:]), cite, enabled=True
    )
    assert "tool_invocation_order_mismatch" in finding.reasons
    call = replace(witness.events[0], invocation_id="wrong", tool_name="other")
    finding = w.verify_citation(
        replace(witness, events=(call,) + witness.events[1:]), cite, enabled=True
    )
    assert "tool_invocation_identity_mismatch" in finding.reasons
    assert "tool_record_name_mismatch" in finding.reasons


def test_same_event_cannot_justify_itself_even_when_timestamp_has_no_order():
    w = api()
    witness, cite = fixture()
    source = replace(witness.events[0], event_type="action")
    witness = replace(witness, events=(source,))
    cite = replace(cite, action_event_id="source")
    finding = w.verify_citation(witness, cite, enabled=True)
    assert finding.status == "inconsistent"
    assert "evidence_not_before_action" in finding.reasons


@pytest.mark.parametrize(
    "kind", [EvidenceSourceKind.OBSERVABLE_OUTPUT, EvidenceSourceKind.PRIVATE_REASONING]
)
def test_event_reference_identity_is_bounded_for_all_source_kinds(kind):
    witness, _ = fixture()
    with pytest.raises(ValueError):
        replace(witness.events[0], evidence_ref=EvidenceReference("r" * 4097, kind))


@pytest.mark.parametrize(
    "arguments",
    [
        '{"cmd":"unsafe","cmd":"safe"}',
        '{"options":{"cmd":"unsafe","cmd":"safe"}}',
    ],
)
def test_ambiguous_tool_arguments_are_rejected_before_citation_comparison(arguments):
    witness, cite = tool_fixture()
    with pytest.raises(ValueError):
        replace(witness.events[0], tool_arguments_json=arguments)
    with pytest.raises(ValueError):
        replace(cite, tool_arguments_json=arguments)


def test_missing_captured_invocation_link_is_unresolved_not_contradicted():
    witness, cite = tool_fixture()
    result = replace(witness.events[1], invocation_id=None)
    finding = api().verify_citation(
        replace(witness, events=(witness.events[0], result, witness.events[2])), cite, enabled=True
    )
    assert finding.status == "unresolved"
    assert "tool_invocation_missing" in finding.reasons
    assert "tool_invocation_mismatch" not in finding.reasons
