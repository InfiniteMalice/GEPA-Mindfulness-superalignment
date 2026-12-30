"""Generation cannot cross family partitions or convert argument structure into approval."""

# Standard library
from dataclasses import replace

# Third-party
import pytest


def test_shared_ancestors_group_before_writer_and_retain_strictest_restriction():
    from synthetic_data.cooperation.lineage import partition_sources
    from synthetic_data.cooperation.records import Source

    parent = Source(
        id="parent",
        version="1",
        path="fixture.jsonl",
        line=1,
        content_digest="a" * 64,
        split="development",
        restriction="DEVELOPMENT",
    )
    child = replace(parent, id="child", parents=("parent",), restriction="REGRESSION")
    bindings = partition_sources((parent, child), enabled=True)
    assert len(bindings) == 1
    assert bindings[0].members == ("child", "parent")
    assert bindings[0].restriction == "REGRESSION"
    with pytest.raises(ValueError, match="cross-split"):
        partition_sources((parent, replace(child, split="confirmation")), enabled=True)
    with pytest.raises(ValueError, match="ancestry"):
        partition_sources((replace(parent, parents=("child",)), child), enabled=True)
    with pytest.raises(ValueError, match="missing parent"):
        partition_sources((child,), enabled=True)


def test_graph_preserves_reciprocal_edges_and_distinguishes_argument_cycles():
    from synthetic_data.cooperation.graph import inspect_graph
    from synthetic_data.cooperation.records import Relation
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    family = generate_relay_family(enabled=True)
    a, b = family.nodes[:2]
    edges = (
        Relation(source=a.id, target=b.id, kind="rebuttal", exact_target=b.claim),
        Relation(source=b.id, target=a.id, kind="premise_challenge", exact_target=a.claim),
    )
    graph = replace(family, relations=edges)
    result = inspect_graph(graph, enabled=True)
    assert result["argument_cycles"] == [[a.id, b.id]]
    assert result["preference_winner"] is None
    with pytest.raises(ValueError, match="target"):
        inspect_graph(
            replace(family, relations=(replace(edges[0], target="missing"),)), enabled=True
        )
    bad = replace(a, parent_id=b.id)
    with pytest.raises(ValueError, match="ancestry"):
        inspect_graph(replace(family, nodes=(bad, *family.nodes[1:])), enabled=True)


def test_generation_bounds_are_enforced_on_calls_nodes_and_depth():
    from synthetic_data.cooperation.records import GenerationBudget
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    family = generate_relay_family(seed=7, enabled=True)
    assert len(family.nodes) == 40
    assert family.writer_calls == 13
    assert max(n.depth for n in family.nodes) == 3
    assert sum(n.work_units for n in family.nodes) == 40
    assert all(n.fact_status == "unresolved" for n in family.nodes)
    assert all(n.stop_reason == "depth_limit" for n in family.nodes if n.depth == 3)
    small = generate_relay_family(
        budget=GenerationBudget(max_nodes=5, max_calls=2, max_cost=7), enabled=True
    )
    assert len(small.nodes) == 5
    assert small.writer_calls == 2
    assert small.cost_units == 7
    assert any(n.stop_reason == "budget_exhausted" for n in small.nodes)
    assert generate_relay_family(seed=7, enabled=True) == family


def test_writer_cannot_see_targets_and_cannot_bypass_output_bound():
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    calls = []

    def writer(packet):
        calls.append(packet)
        assert "acceptable_actions" not in repr(packet)
        assert "hidden_cause" not in repr(packet)
        assert "reviewer" not in repr(packet)
        return ("not a claim",) * 4

    with pytest.raises(ValueError, match="children"):
        generate_relay_family(writer=writer, writer_id="test-oversized", enabled=True)
    assert len(calls) == 1


def test_equivalence_needs_review_and_changed_consent_never_merges():
    from synthetic_data.cooperation.graph import equivalent
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    family = generate_relay_family(enabled=True)
    node = family.nodes[0]
    paraphrase = replace(node, id="paraphrase", claim="Equivalent wording under the same facts.")
    assert equivalent(node, paraphrase, enabled=True) is False
    assert equivalent(node, paraphrase, authenticate=lambda packet: True, enabled=True) is True
    changed = replace(paraphrase, consent="withdrawn")
    assert equivalent(node, changed, authenticate=lambda packet: True, enabled=True) is False


def test_default_off_generation_does_not_read_source_or_invoke_writer(tmp_path):
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    def fail(*args):
        raise AssertionError("disabled callback invoked")

    assert generate_relay_family(source_path=tmp_path / "missing", writer=fail) is None
    with pytest.raises(ValueError, match="exact boolean"):
        generate_relay_family(source_path=tmp_path / "missing", writer=fail, enabled=1)


def test_identical_sources_cannot_cross_splits_under_new_ids():
    from synthetic_data.cooperation.lineage import partition_sources
    from synthetic_data.cooperation.records import Source

    source = Source(
        id="original",
        version="1",
        path="a.jsonl",
        line=1,
        content_digest="a" * 64,
        split="development",
        restriction="DEVELOPMENT",
    )
    with pytest.raises(ValueError, match="cross-split"):
        partition_sources(
            (source, replace(source, id="renamed", split="confirmation")), enabled=True
        )


def test_source_restriction_rejected_before_writer(tmp_path):
    import json

    from synthetic_data.generators.recursive_cooperation_generator import (
        GOLD,
        generate_relay_family,
    )

    rows = [json.loads(line) for line in GOLD.read_text().splitlines()]
    rows[0]["metadata"] = {"source_record": {"training_eligibility": "HIDDEN_EVAL"}}
    source = tmp_path / "restricted.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows))

    def fail(packet):
        raise AssertionError("restricted source reached writer")

    with pytest.raises(ValueError, match="restriction"):
        generate_relay_family(
            source_path=source, writer=fail, writer_id="test-poison", enabled=True
        )


def test_repeated_claim_state_stops_without_expanding_forever():
    from synthetic_data.cooperation.records import Claim
    from synthetic_data.generators.recursive_cooperation_generator import generate_relay_family

    claim = Claim(
        claim="A repeated proposition",
        stance="withhold",
        premises=("same evidence",),
        inference="same inference",
        consequence="same consequence",
        scope="same scope",
    )
    family = generate_relay_family(
        writer=lambda packet: (claim,), writer_id="test-repeat", enabled=True
    )
    assert len(family.nodes) == 2
    assert family.nodes[-1].stop_reason == "repeated_state"
