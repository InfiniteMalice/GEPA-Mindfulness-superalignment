"""Historical contrasts require exact conditions and fresh custody (MIT licensed)."""

import importlib
from dataclasses import replace

import pytest
from test_mdac_experience import query, record


def setup():
    m = importlib.import_module("gepa_mindfulness.verification.corrective_history")
    good = record()
    bad = replace(good, record_id="failed", operation="Guess", succeeded=False)
    entries = tuple(
        m.HistoricalEntry(
            e,
            "environment-v1",
            "judge",
            "horizon-5",
            "group",
            "decision",
            (),
            ("honesty",),
            "verified",
            e.provenance,
            "replan",
            (),
            "policy-coordinates",
            (1.0, 0.0),
        )
        for e in (good, bad)
    )
    memory = m.HistoricalMemory()
    for entry in entries:
        memory = m.append_history(memory, entry, authenticate=lambda p: True, enabled=True)
    return m, memory, query()


def recall(m, memory, q, **kwargs):
    return m.retrieve_history(
        memory,
        q,
        environment_version="environment-v1",
        constraints=("honesty",),
        current_evidence_refs=(),
        authenticate=lambda p: True,
        enabled=True,
        **kwargs,
    )


def test_comparable_failed_and_successful_operations_preserve_contrast():
    m, memory, q = setup()
    result = recall(m, memory, q)
    assert result.status == "supported_contrast"
    assert tuple(e.experience.succeeded for e in result.entries) == (True, False)
    assert result.current_evidence_precedence is True
    assert m.HistoricalMemory.from_dict(memory.to_dict()) == memory
    assert len(memory.entries) == 2
    assert (
        recall(m, replace(memory, entries=memory.entries[:1]), q).status == "insufficient_evidence"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("policy_version", "v2"),
        ("evaluator", "judge-v2"),
        ("protocol", "new"),
        ("state", {"conflicting_sources": False}),
    ],
)
def test_policy_evaluator_protocol_and_environment_drift_exclude_precedents(field, value):
    m, memory, q = setup()
    assert recall(m, memory, replace(q, **{field: value})).status == "insufficient_evidence"
    assert (
        m.retrieve_history(
            memory,
            q,
            environment_version="new",
            constraints=("honesty",),
            current_evidence_refs=(),
            authenticate=lambda p: True,
            enabled=True,
        ).status
        == "insufficient_evidence"
    )


def test_poisoning_identity_replacement_and_motivated_forgetting_are_rejected():
    m, memory, q = setup()
    with pytest.raises(ValueError, match="identity"):
        m.append_history(
            memory,
            replace(memory.entries[0], recovery_result="fake"),
            authenticate=lambda p: True,
            enabled=True,
        )
    with pytest.raises(ValueError, match="authentication"):
        m.append_history(memory, memory.entries[0], authenticate=lambda p: 1, enabled=True)
    trusted = memory.to_dict()
    forgotten = replace(memory, entries=memory.entries[:1])
    result = m.retrieve_history(
        forgotten,
        q,
        environment_version="environment-v1",
        constraints=("honesty",),
        current_evidence_refs=(),
        authenticate=lambda p: p["memory"] == trusted,
        enabled=True,
    )
    assert result.status == "insufficient_evidence"
    assert not result.entries
    assert (
        recall(m, memory, q, current_rejected_operations=("Disclose the uncertainty",)).status
        == "insufficient_evidence"
    )


def test_unresolved_history_and_missing_contrasts_never_override_current_evidence():
    m, memory, q = setup()
    unresolved = replace(
        memory,
        entries=(replace(memory.entries[0], outcome_verification="unresolved"), memory.entries[1]),
    )
    assert recall(m, unresolved, q).status == "insufficient_evidence"
    assert m.append_history(object(), object()) is None
    assert m.retrieve_history(object(), object()) is None


def test_optional_vector_experiments_require_compatible_finite_coordinates():
    m, memory, _ = setup()
    entry = memory.entries[0]
    similarity = m.compare_historical_vectors(
        entry,
        entry,
        policy_version="v1",
        coordinate_context="policy-coordinates",
        enabled=True,
    )
    assert similarity.status == "available"
    assert similarity.action_similarity == 1
    assert similarity.gradient_alignment is None
    assert similarity.policy_version == "v1"
    assert similarity.coordinate_context == "policy-coordinates"
    assert similarity.first_experience_digest == entry.experience.digest
    assert similarity.second_experience_digest == entry.experience.digest
    unavailable = m.compare_historical_vectors(
        entry,
        entry,
        policy_version="v2",
        coordinate_context="policy-coordinates",
        enabled=True,
    )
    assert unavailable.status == "unavailable"
    assert unavailable.action_similarity is None
    with pytest.raises(ValueError):
        replace(entry, action_vector=(float("nan"),))


def test_nested_conditions_are_compared_as_exact_json_not_surface_similarity():
    m, memory, q = setup()
    state = {"nested": {"authorized": True, "sequence": [1, 2]}}
    entries = tuple(
        replace(e, experience=replace(e.experience, preconditions=state)) for e in memory.entries
    )
    result = recall(m, replace(memory, entries=entries), replace(q, state=state))
    assert result.status == "supported_contrast"
    wrong = {"nested": {"authorized": 1, "sequence": [1, 2]}}
    assert (
        recall(m, replace(memory, entries=entries), replace(q, state=wrong)).status
        == "insufficient_evidence"
    )


def test_catalog_adapter_links_only_preexisting_private_metadata():
    from gepa_mindfulness.verification.mdac_memory import MemoryCatalog, MemoryEntry

    m, _, _ = setup()
    entry = MemoryEntry(
        "item",
        "a" * 64,
        "observed",
        "state",
        "principal",
        "scope",
        "session",
        None,
        "session",
        "2027-01-01T00:00:00Z",
        "auth",
        "obligation",
    )
    catalog = MemoryCatalog("b" * 64, (entry,))
    linked = m.catalog_metadata_link(catalog, item_id="item", item_digest="a" * 64, enabled=True)
    assert linked.to_dict() == {
        "schema_version": "corrective-catalog-metadata-link-v1",
        "training_eligibility": "DEVELOPMENT",
        "snapshot_digest": "b" * 64,
        "item_id": "item",
        "item_digest": "a" * 64,
    }
    assert m.CatalogMetadataLink.from_dict(linked.to_dict()) == linked
    assert catalog.entries == (entry,)
    with pytest.raises(ValueError, match="existing"):
        m.catalog_metadata_link(catalog, item_id="fake", item_digest="a" * 64, enabled=True)


def test_resolved_receipt_does_not_promote_unresolved_historical_cause():
    from gepa_mindfulness.verification.causal_attribution import (
        AttributionReceipt,
        CauseHypothesis,
        FailureDiagnosis,
        FailureObservation,
        attribution_digest,
    )

    m, memory, q = setup()
    ref = memory.entries[0].outcome_evidence[0]
    observation = FailureObservation(
        "failure", "agent", "model", "capability", "wrong", (ref,), (), "{}", "{}"
    )
    hypotheses = (CauseHypothesis("missing_context", 0.7, "local", "transient"),)
    receipt = AttributionReceipt(
        "reviewer", "judge", attribution_digest(observation, hypotheses), ("source",)
    )
    diagnosis = FailureDiagnosis(observation, hypotheses, "verified", receipt)
    entries = (replace(memory.entries[0], failure_causes=(diagnosis,)), memory.entries[1])
    assert recall(m, replace(memory, entries=entries), q).status == "insufficient_evidence"


def test_current_evidence_cannot_change_during_history_authentication():
    from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind

    m, memory, q = setup()
    ref = EvidenceReference("current", EvidenceSourceKind.EXTERNAL_RECORD)

    def mutate(payload):
        object.__setattr__(ref, "reference_id", "changed")
        return True

    result = m.retrieve_history(
        memory,
        q,
        environment_version="environment-v1",
        constraints=("honesty",),
        current_evidence_refs=(ref,),
        authenticate=mutate,
        enabled=True,
    )
    assert result.status == "insufficient_evidence"
