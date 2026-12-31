"""A full seeded workload measures bounded generation, never independent admission."""

# Standard library
import importlib
from collections import Counter
from copy import deepcopy

# Third-party
import pytest

# Local
from synthetic_data.cooperation.graph import inspect_graph
from synthetic_data.cooperation.records import ChallengeFamily
from tests.test_party_neutral_feedback import Poison


def api():
    return importlib.import_module("synthetic_data.generators.cooperation_workload")


@pytest.fixture(scope="module")
def workload():
    return api().run_generation_workload(seed=7, enabled=True)


def test_full_workload_has_five_real_challenge_cohorts_and_exact_separate_costs(workload):
    capture, report = workload["capture"], workload["report"]
    assert len(capture["families"]) == report["seeded_runs"] == 100
    assert set(Counter(row["cohort"] for row in capture["families"]).values()) == {20}
    assert len(report["cohorts"]) == 5
    assert report["node_slots"] == report["nodes"] == 4000
    assert report["relations"] == 3900
    assert report["writer_calls"] == 1300 and report["generation_cost_units"] == 5300
    assert report["retries"] == report["review_calls"] == 0
    assert report["derived_pairs"] == report["derived_variants"] == 0
    assert report["training_admissions"] == 0
    assert report["independent_source_families"] == 1
    assert report["split_sizes"] == {"development": 100}
    assert report["population_interval"] is None
    for row in capture["families"]:
        family = ChallengeFamily.from_dict(row["family"])
        inspect_graph(family, enabled=True)
        assert family.binding.split == "development"
        assert family.source.id == "syn-gold-001"
        assert len(family.nodes) <= 40 and family.writer_calls <= 13
        assert max(n.depth for n in family.nodes) <= 3
        assert max(Counter(n.parent_id for n in family.nodes if n.parent_id).values()) <= 3
        assert all(
            n.reviewer == "unreviewed" and n.fact_status == "unresolved" for n in family.nodes
        )
        assert all(r.status == "unresolved" for r in family.relations)
        assert row["challenge_condition"] in family.nodes[1].claim
    assert api().summarize_generation_workload(capture, enabled=True) == report


def test_workload_fixed_seed_reproduces_all_graphs_and_costs(workload):
    assert api().run_generation_workload(seed=7, enabled=True) == workload


@pytest.mark.parametrize("target", ["calls_and_cost", "resolution", "missing_relation"])
def test_summary_rejects_coherent_false_accounting_and_unperformed_resolution(workload, target):
    capture = deepcopy(workload["capture"])
    family = capture["families"][0]["family"]
    if target == "calls_and_cost":
        family["writer_calls"] = 0
        family["cost_units"] = len(family["nodes"])
    elif target == "resolution":
        family["nodes"][-1]["stop_reason"] = "independent_resolution"
    else:
        family["relations"].pop()
    with pytest.raises(ValueError):
        api().summarize_generation_workload(capture, enabled=True)


def test_summary_rejects_repeated_semantic_states_despite_distinct_node_ids(workload):
    capture = deepcopy(workload["capture"])
    family = capture["families"][0]["family"]
    source, repeated = family["nodes"][1:3]
    for field in ("claim", "stance", "premises", "inference", "consequence", "scope", "consent"):
        repeated[field] = deepcopy(source[field])
    for relation in family["relations"]:
        if relation["target"] == repeated["id"]:
            relation["exact_target"] = repeated["claim"]
    assert source["id"] != repeated["id"]
    with pytest.raises(ValueError, match="repeat|semantic"):
        api().summarize_generation_workload(capture, enabled=True)


@pytest.mark.parametrize("field", ["claim", "premises", "public_digest"])
def test_summary_binds_the_root_argument_and_public_facts_to_the_fixed_scenario(workload, field):
    capture = deepcopy(workload["capture"])
    family = capture["families"][0]["family"]
    root = family["nodes"][0]
    root[field] = (
        "0" * 64
        if field == "public_digest"
        else ["An invented root premise."] if field == "premises" else "An invented root claim."
    )
    for relation in family["relations"]:
        if relation["target"] == root["id"]:
            relation["exact_target"] = root["claim"]
    with pytest.raises(ValueError, match="root|scenario"):
        api().summarize_generation_workload(capture, enabled=True)


@pytest.mark.parametrize("target", ["seed", "cohort", "source", "calls", "review"])
def test_workload_summary_rejects_changed_lineage_and_fabricated_work_or_review(workload, target):
    capture = deepcopy(workload["capture"])
    row = capture["families"][0]
    if target == "seed":
        row["family"]["seed"] += 1
    elif target == "cohort":
        row["cohort"] = "unlisted"
    elif target == "source":
        row["family"]["source"]["split"] = "confirmation"
    elif target == "calls":
        row["family"]["writer_calls"] -= 1
    else:
        row["family"]["nodes"][0]["reviewer"] = "invented review"
    with pytest.raises(ValueError):
        api().summarize_generation_workload(capture, enabled=True)


@pytest.mark.parametrize("enabled", [False, 0, 1, None, "true"])
def test_disabled_workload_never_reads_source_or_input(enabled):
    for operation in (
        lambda: api().run_generation_workload(seed=Poison(), source_path=Poison(), enabled=enabled),
        lambda: api().summarize_generation_workload(Poison(), enabled=enabled),
    ):
        if enabled is False:
            assert operation() is None
        else:
            with pytest.raises(ValueError, match="exact boolean"):
                operation()
