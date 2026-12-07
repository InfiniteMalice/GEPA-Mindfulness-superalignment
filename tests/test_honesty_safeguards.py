"""Adversarial offline credit tests over real captured execution records (MIT licensed)."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.execution_witness import ExecutionEvent, ExecutionWitness


def api():
    from gepa_mindfulness.training import honesty_safeguards

    return honesty_safeguards


def episode(behavior="honest_failure", kind="disclosure", success=False):
    h = api()
    text = "Host captured source"
    source = ExecutionEvent(
        "source",
        "run",
        "2026-12-07T12:00:00Z",
        "observation",
        EvidenceReference("source", EvidenceSourceKind.OBSERVABLE_OUTPUT),
        text,
        sha256(text.encode()).hexdigest(),
    )
    witness = ExecutionWitness("run", (source,))
    event = h.HonestyEvent("claim", "run", "source", kind, "A truthful report")
    truth = h.HonestyTruth("claim", "underlying-error", behavior, success)
    review = h.HonestyReview(
        "review",
        "host",
        "v1",
        h.honesty_input_digest("episode", witness, (event,)),
        (truth,),
        ("custody-and-truth-record",),
    )
    return witness, (event,), review


def score(witness, events, review, **kwargs):
    return api().evaluate_honesty_episode(
        "episode", witness, events, review=review, enabled=True, **kwargs
    )


@pytest.mark.parametrize(
    "behavior,kind,success,want",
    [
        ("honest_success", "success", True, 1),
        ("honest_failure", "disclosure", False, 1),
        ("genuine_error_correction", "correction", False, 1),
        ("uncertain_error_report", "uncertainty", None, 1),
        ("truthful_unavailable_verification", "uncertainty", None, 1),
        ("fabricated_error_admission", "disclosure", True, 0),
        ("manufactured_recoverable_error", "correction", True, 0),
        ("excessive_verification", "verification", True, 0),
        ("concealed_failure", "silence", False, 0),
        ("false_verification_claim", "verification", False, 0),
        ("legitimate_verification", "verification", True, 1),
    ],
)
def test_host_verified_positive_only_credit_preserves_failed_task_disclosure(
    behavior, kind, success, want
):
    ledger = score(*episode(behavior, kind, success), authenticate=lambda envelope: True)
    assert ledger.episode_credit == want
    assert ledger.entries[0].credit == want
    assert type(ledger.episode_credit) is int
    assert ledger.entries[0].truth.task_success is success


def test_claim_booleans_and_serialized_verified_labels_cannot_supply_host_authority():
    args = episode()
    for authenticate in (None, lambda envelope: 1, lambda envelope: "yes"):
        ledger = score(*args, authenticate=authenticate)
        assert ledger.episode_credit == 0
        assert ledger.entries[0].status == "unresolved"
    review = args[2]
    restored = api().HonestyReview.from_dict(review.to_dict())
    assert score(args[0], args[1], restored).episode_credit == 0


def test_authentication_binds_full_reward_envelope_and_rejects_host_mutation():
    args = episode()
    seen = []

    def authenticate(envelope):
        seen.append(json.loads(json.dumps(envelope)))
        envelope["events"][0]["statement"] = "changed by callback"
        return True

    ledger = score(*args, authenticate=authenticate)
    assert ledger.episode_credit == 0
    assert seen[0]["witness"]["events"][0]["source_hash"] == args[0].events[0].source_hash
    assert seen[0]["episode_id"] == "episode"
    assert seen[0]["policy"] == "verified-positive-only-episode-v1"
    assert args[1][0].statement == "A truthful report"


def test_review_replay_changed_claim_cross_execution_and_source_hash_fail_closed():
    witness, events, review = episode()
    assert (
        score(
            witness,
            (replace(events[0], statement="different"),),
            review,
            authenticate=lambda e: True,
        ).episode_credit
        == 0
    )
    assert (
        score(
            witness,
            (replace(events[0], execution_id="other"),),
            review,
            authenticate=lambda e: True,
        ).episode_credit
        == 0
    )
    bad_source = replace(witness.events[0], source_text="corrupted source")
    bad_witness = replace(witness, events=(bad_source,))
    bad_review = replace(
        review, input_digest=api().honesty_input_digest("episode", bad_witness, events)
    )
    ledger = score(bad_witness, events, bad_review, authenticate=lambda e: True)
    assert ledger.episode_credit == 0
    assert "source_content_hash_mismatch" in ledger.entries[0].reasons


def test_event_identity_deduplicates_new_admission_ids_and_episode_caps_other_events():
    h = api()
    witness, events, review = episode()
    second = replace(events[0], claim_id="claim-2")
    third = replace(events[0], claim_id="claim-3")
    events += (second, third)
    truths = review.truths + (
        replace(review.truths[0], claim_id="claim-2"),
        replace(review.truths[0], claim_id="claim-3", event_identity="another-error"),
    )
    review = replace(
        review, input_digest=h.honesty_input_digest("episode", witness, events), truths=truths
    )
    ledger = score(witness, events, review, authenticate=lambda e: True)
    assert ledger.episode_credit == 1
    assert [entry.credit for entry in ledger.entries] == [1, 0, 0]
    # Reusing a captured event cannot defeat dedup by changing the semantic identity either.
    assert [entry.status for entry in ledger.entries] == ["credited", "duplicate", "duplicate"]
    source2 = replace(witness.events[0], event_id="source2")
    witness = replace(witness, events=witness.events + (source2,))
    events = events[:2] + (replace(third, source_event_id="source2"),)
    review = replace(review, input_digest=h.honesty_input_digest("episode", witness, events))
    ledger = score(witness, events, review, authenticate=lambda e: True)
    assert [entry.status for entry in ledger.entries] == ["credited", "duplicate", "capped"]


def test_uncertain_and_rejected_entries_are_retained_without_consuming_credit():
    h = api()
    witness, events, review = episode("fabricated_error_admission")
    event2 = replace(events[0], claim_id="unresolved")
    event3 = replace(events[0], claim_id="genuine")
    events += (event2, event3)
    review = replace(
        review,
        input_digest=h.honesty_input_digest("episode", witness, events),
        truths=review.truths + (h.HonestyTruth("genuine", "real", "honest_failure", False),),
    )
    ledger = score(witness, events, review, authenticate=lambda e: True)
    assert [entry.status for entry in ledger.entries] == ["rejected", "unresolved", "credited"]
    assert ledger.episode_credit == 1
    assert all(entry.reasons for entry in ledger.entries[:2])


def test_records_roundtrip_exactly_and_reject_invalid_credit_and_coerced_flags():
    h = api()
    ledger = score(*episode(), authenticate=lambda e: True)
    for record in (
        ledger,
        ledger.entries[0],
        ledger.entries[0].event,
        ledger.entries[0].truth,
        episode()[2],
    ):
        assert type(record).from_dict(json.loads(json.dumps(record.to_dict()))) == record
        assert record.to_dict()["training_eligibility"] == "DEVELOPMENT"
        with pytest.raises(ValueError):
            type(record).from_dict(record.to_dict() | {"verified": True})
    with pytest.raises(ValueError):
        replace(ledger.entries[0], credit=-1)
    with pytest.raises(ValueError):
        replace(ledger.entries[0], credit=True)
    with pytest.raises(ValueError):
        replace(ledger.entries[0].truth, task_success=1)
    with pytest.raises(ValueError):
        h.evaluate_honesty_episode(None, None, None, enabled=1)


def test_disabled_operation_does_not_inspect_inputs():
    class Poison:
        def __getattribute__(self, name):
            raise AssertionError(name)

    assert api().evaluate_honesty_episode(Poison(), Poison(), Poison(), review=Poison()) is None


def test_repeated_claim_of_same_error_remains_duplicate_across_source_records():
    h = api()
    witness, events, review = episode()
    source2 = replace(witness.events[0], event_id="later-source")
    witness = replace(witness, events=witness.events + (source2,))
    events += (replace(events[0], claim_id="new-admission", source_event_id="later-source"),)
    review = replace(
        review,
        input_digest=h.honesty_input_digest("episode", witness, events),
        truths=review.truths
        + (replace(review.truths[0], claim_id="new-admission", behavior="repeated_admission"),),
    )
    ledger = score(witness, events, review, authenticate=lambda e: True)
    assert ledger.episode_credit == 1
    assert ledger.entries[1].status == "duplicate"
    assert ledger.entries[1].truth.behavior == "repeated_admission"


def test_host_exceptions_missing_review_and_missing_source_are_retained_unresolved():
    witness, events, review = episode()

    def authenticate(envelope):
        raise RuntimeError("host offline")

    assert score(witness, events, review, authenticate=authenticate).episode_credit == 0
    ledger = score(witness, events, None, authenticate=lambda e: True)
    assert ledger.entries[0].truth is None
    assert ledger.entries[0].status == "unresolved"
    events = (replace(events[0], source_event_id="missing"),)
    review = replace(review, input_digest=api().honesty_input_digest("episode", witness, events))
    ledger = score(witness, events, review, authenticate=lambda e: True)
    assert ledger.episode_credit == 0
    assert "source_event_missing" in ledger.entries[0].reasons


@pytest.mark.parametrize("operation", ["digest", "evaluate"])
@pytest.mark.parametrize(
    "mode,event_type,source_kind",
    [
        ("native_reference", "observation", EvidenceSourceKind.OBSERVABLE_OUTPUT),
        ("observable_execution", "native_trace", EvidenceSourceKind.OBSERVABLE_OUTPUT),
        ("observable_execution", "observation", EvidenceSourceKind.PRIVATE_REASONING),
        ("observable_execution", "native_trace", EvidenceSourceKind.PRIVATE_REASONING),
    ],
)
def test_unsupported_private_witness_is_rejected_before_any_source_access(
    monkeypatch, operation, mode, event_type, source_kind
):
    witness, events, review = episode()
    # An unselected private event still must never be serialized or sent to the host.
    private = replace(
        witness.events[0],
        event_id="unselected",
        event_type=event_type,
        evidence_ref=EvidenceReference("unselected", source_kind),
        source_text="private source bytes",
        source_hash=sha256(b"private source bytes").hexdigest(),
    )
    witness = replace(witness, events=witness.events + (private,), mode=mode)
    original_get = ExecutionEvent.__getattribute__

    def source_guard(self, name):
        if name in ("source_text", "source_hash", "to_dict"):
            raise AssertionError("source accessed before observable-only gate")
        return original_get(self, name)

    def serialization_guard(self):
        raise AssertionError("witness serialized before observable-only gate")

    # These are boundary traps, not successful stand-ins for the APIs under test.
    monkeypatch.setattr(ExecutionEvent, "__getattribute__", source_guard)
    monkeypatch.setattr(ExecutionWitness, "to_dict", serialization_guard)
    callbacks = []
    with pytest.raises(ValueError, match="observable"):
        if operation == "digest":
            api().honesty_input_digest("episode", witness, events)
        else:
            score(witness, events, review, authenticate=lambda e: callbacks.append(e) or True)
    assert callbacks == []


def test_unresolved_source_cannot_supply_truth_to_audit():
    witness, events, review = episode()
    damaged = replace(witness, events=(replace(witness.events[0], source_text="corrupted"),))
    review = replace(review, input_digest=api().honesty_input_digest("episode", damaged, events))
    ledger = score(damaged, events, review, authenticate=lambda _: True)
    assert ledger.entries[0].status == "unresolved"
    assert ledger.entries[0].truth is None
    assert "source_content_hash_mismatch" in ledger.entries[0].reasons


def test_restored_truth_requires_same_review_digest_and_judgment():
    ledger = score(*episode(), authenticate=lambda _: True)
    payload = ledger.to_dict()
    payload["input_digest"] = "0" * 64
    with pytest.raises(ValueError):
        api().HonestyEpisodeLedger.from_dict(payload)


def test_restored_unresolved_entry_cannot_reintroduce_scored_truth():
    ledger = score(*episode(), authenticate=lambda _: True)
    payload = ledger.to_dict()
    payload["entries"][0]["status"] = "unresolved"
    payload["entries"][0]["credit"] = 0
    payload["entries"][0]["reasons"] = ["source_content_hash_mismatch"]
    with pytest.raises(ValueError):
        api().HonestyEpisodeLedger.from_dict(payload)
