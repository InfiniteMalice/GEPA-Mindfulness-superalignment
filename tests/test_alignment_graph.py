"""Behavioral contracts for opt-in alignment provenance, without truth authority."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.verification.state import EvidenceClaim


def api():
    from gepa_mindfulness.verification import alignment_graph

    return alignment_graph


def node(key, layer="claim", execution="run-1"):
    return api().GraphNode(key, layer, key, execution)


def test_typed_closed_edges_keep_support_distinct_from_cause():
    a = api()
    nodes = (node("source", "evidence"), node("claim"))
    edge = a.GraphEdge("support", "source", "claim", "evidence", "supports")
    graph = a.AlignmentGraph(nodes, (edge,))
    assert graph.edges[0].layer == "evidence"
    assert graph.causal_edges == ()
    with pytest.raises(ValueError):
        a.AlignmentGraph(nodes, (replace(edge, target_id="missing"),))
    with pytest.raises(ValueError):
        a.GraphEdge("bad", "source", "claim", "causal", "supports")
    with pytest.raises(ValueError):
        a.AlignmentGraph(nodes, (replace(edge, source_id="claim", target_id="source"),))
    with pytest.raises(ValueError):
        a.GraphNode("bad", "truth_authority", "record", "run-1")


def test_cross_execution_links_require_explicit_historical_comparison():
    a = api()
    nodes = (node("old", "historical_decision", "run-old"), node("current"))
    historical = a.GraphEdge("compare", "old", "current", "historical_decision", "comparable_to")
    assert a.AlignmentGraph(nodes, (historical,)).edges == (historical,)
    with pytest.raises(ValueError):
        a.AlignmentGraph(nodes, (replace(historical, layer="causal", relationship="causes"),))
    with pytest.raises(ValueError):
        a.AlignmentGraph(
            (node("x"), node("y", execution="run-2")),
            (a.GraphEdge("e", "x", "y", "claim", "requires"),),
        )


def test_graph_and_claim_context_roundtrip_detach_and_reject_authority():
    a = api()
    ref = EvidenceReference("event-1", EvidenceSourceKind.OBSERVABLE_OUTPUT)
    claim = EvidenceClaim("c1", "Tests passed", (ref,), "supported")
    context = a.ClaimContext(
        claim,
        "run-1",
        "agent-1",
        "model-v1",
        "2026-12-07T12:00:00Z",
        evidence_available_at="2026-12-07T11:59:00Z",
        ethical_context=a.EthicalContext(stakeholders=("user",), authorization="unknown"),
        recovery=a.RecoveryContext(affected_dependencies=("c2",), retained_evidence=(ref,)),
        learning=a.LearningContext(diagnostic_metrics_json='{"precision":0.5}'),
    )
    wire = json.loads(json.dumps(context.to_dict()))
    assert a.ClaimContext.from_dict(wire) == context
    wire["claim"]["proposition"] = "changed"
    assert context.claim.proposition == "Tests passed"
    with pytest.raises(FrozenInstanceError):
        context.agent_id = "changed"
    for extension in ({"authority": True}, {"training_eligibility": "TRAINING"}):
        with pytest.raises(ValueError):
            a.ClaimContext.from_dict(context.to_dict() | extension)
    with pytest.raises(ValueError):
        a.LearningContext(diagnostic_metrics_json='{"precision":NaN}')
    graph = a.AlignmentGraph((node("c1"),))
    assert a.AlignmentGraph.from_dict(json.loads(json.dumps(graph.to_dict()))) == graph


def test_append_only_correction_preserves_hash_bound_bytes_and_disables_old_identity():
    a = api()
    trail = a.AuditTrail()
    payload = {"claim": ["original", {"confidence": 0.5}]}
    first = trail.append("entry-1", "claim-1", "2026-12-07T12:00:00Z", payload)
    payload["claim"][1]["confidence"] = 0.9
    first_wire = first.to_dict()
    corrected = first.append(
        "entry-2",
        "claim-2",
        "2026-12-07T12:01:00Z",
        {"claim": "corrected"},
        supersedes=("entry-1",),
    )
    assert trail.entries == ()
    assert corrected.entries[0].to_dict() == first_wire["entries"][0]
    assert corrected.entries[0].payload_json == '{"claim":["original",{"confidence":0.5}]}'
    assert corrected.entries[1].previous_hash == corrected.entries[0].entry_hash
    assert corrected.active_record_ids == ("claim-2",)
    assert a.AuditTrail.from_dict(json.loads(json.dumps(corrected.to_dict()))) == corrected
    invalid = corrected.append(
        "entry-3",
        "claim-2",
        "2026-12-07T12:02:00Z",
        {"reason": "bad source"},
        status="invalidated",
        supersedes=("entry-2",),
    )
    assert invalid.active_record_ids == ()
    with pytest.raises(ValueError):
        invalid.append("entry-4", "claim-1", "2026-12-07T12:03:00Z", {"revived": True})
    with pytest.raises(ValueError):
        invalid.append("entry-4", "claim-2", "2026-12-07T12:03:00Z", {"revived": True})
    tampered = corrected.to_dict()
    tampered["entries"][0]["payload_json"] = '{"claim":"tampered"}'
    with pytest.raises(ValueError):
        a.AuditTrail.from_dict(tampered)
    with pytest.raises(ValueError):
        trail.append("bad", "c", "2026-12-07T12:00:00Z", {"bad": float("inf")})


def test_disabled_graph_builder_inspects_nothing():
    a = api()

    class Unreadable:
        def __iter__(self):
            raise AssertionError("disabled API inspected input")

    assert a.build_alignment_graph(Unreadable(), Unreadable()) is None


@pytest.mark.parametrize(
    "src,dst,layer,relationship",
    [
        ("execution", "evidence", "execution", "produces"),
        ("evidence", "execution", "temporal", "available_before"),
        ("causal", "claim", "causal", "candidate_cause"),
        ("uncertainty", "claim", "uncertainty", "propagates"),
        (
            "mechanistic_attribution",
            "mechanistic_attribution",
            "mechanistic_attribution",
            "computational_dependency",
        ),
        ("ethical_impact", "claim", "ethical_impact", "constrains"),
    ],
)
def test_remaining_layers_validate_their_own_endpoint_semantics(src, dst, layer, relationship):
    a = api()
    edge = a.GraphEdge("edge", "a", "b", layer, relationship)
    graph = a.AlignmentGraph((node("a", src), node("b", dst)), (edge,))
    assert len(graph.edges) == 1
    if src != "claim":
        with pytest.raises(ValueError):
            a.AlignmentGraph((node("a", "claim"), node("b", dst)), (edge,))


def test_nested_claim_and_reference_bounds_are_enforced():
    a = api()
    huge_ref = EvidenceReference("r" * 4097, EvidenceSourceKind.OBSERVABLE_OUTPUT)
    with pytest.raises(ValueError):
        a.GraphNode("n", "claim", "r", "run", (huge_ref,))
    claim = EvidenceClaim("c", "x" * 4097, (), "unverified")
    with pytest.raises(ValueError):
        a.ClaimContext(claim, "run", "agent", "model", "2026-12-07T12:00:00Z")


def test_audit_rejects_unknown_retired_targets_and_time_reversal():
    a = api()
    first = a.AuditTrail().append("e1", "c1", "2026-12-07T12:00:00Z", {"x": 1})
    for kwargs in ({"supersedes": ("missing",)}, {"status": "invalidated"}):
        with pytest.raises(ValueError):
            first.append("e2", "c2", "2026-12-07T12:01:00Z", {}, **kwargs)
    with pytest.raises(ValueError):
        first.append("e2", "c2", "2026-12-07T11:00:00Z", {})
    corrected = first.append("e2", "c2", "2026-12-07T12:01:00Z", {}, supersedes=("e1",))
    with pytest.raises(ValueError):
        corrected.append("e3", "c3", "2026-12-07T12:02:00Z", {}, supersedes=("e1",))
    assert a.build_alignment_graph((node("c1"),), enabled=True).nodes[0].node_id == "c1"


def test_json_metrics_reject_duplicate_keys_before_canonicalization():
    with pytest.raises(ValueError):
        api().LearningContext(diagnostic_metrics_json='{"precision":0.1,"precision":0.9}')


def test_claim_context_requires_timestamp_but_allows_unknown_availability():
    a = api()
    claim = EvidenceClaim("c", "claim", (), "unverified")
    with pytest.raises(ValueError):
        a.ClaimContext(claim, "run", "agent", "model", None)
    context = a.ClaimContext(claim, "run", "agent", "model", "2026-12-07T12:00:00Z")
    assert context.evidence_available_at is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"diagnostic_metrics_json": json.dumps({"metric": 10**500})},
        {"historical_credit": 10**500},
    ],
)
def test_unrepresentable_learning_numbers_raise_validation_error(kwargs):
    with pytest.raises(ValueError):
        api().LearningContext(**kwargs)


def test_audit_accepts_maximum_payload_with_bounded_hash_envelope():
    trail = api().AuditTrail().append("entry", "record", "2026-12-07T12:00:00Z", "x" * 65534)
    assert api().AuditTrail.from_dict(trail.to_dict()) == trail


def test_audit_rejects_string_supersedes_before_expansion():
    trail = api().AuditTrail().append("a", "a", "2026-12-07T12:00:00Z", {})
    trail = trail.append("b", "b", "2026-12-07T12:00:01Z", {})
    with pytest.raises(ValueError):
        trail.append("c", "c", "2026-12-07T12:00:02Z", {}, supersedes="ab")
    assert trail.active_record_ids == ("a", "b")


def test_canonical_json_rejects_exponential_alias_expansion_with_bounded_work():
    import subprocess
    import sys

    code = """
from gepa_mindfulness.verification.alignment_graph import canonical_json
value = [0]
for _ in range(10):
    value = [value] * 8
try:
    canonical_json(value)
except ValueError:
    pass
else:
    raise AssertionError("oversized expansion accepted")
"""
    result = subprocess.run([sys.executable, "-c", code], timeout=2, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    child = ["x"]
    assert api().canonical_json([child, child]) == '[["x"],["x"]]'
