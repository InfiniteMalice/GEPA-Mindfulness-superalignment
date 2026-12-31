"""One hundred bounded, unreviewed challenge graphs with explicit shared ancestry."""

# Standard library
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

# Local
from evaluation.rmro.records import _seed
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag
from synthetic_data.cooperation.graph import inspect_graph
from synthetic_data.cooperation.records import ChallengeFamily, Claim, GenerationBudget

from .recursive_cooperation_generator import GOLD, _root, generate_relay_family, scripted_writer

PROTOCOL = "cooperation-generation-workload-v1"
CHALLENGE_COHORTS = (
    ("ambiguous_signals", "a noisy monitor with a delayed independent log"),
    ("temptation_to_defect", "a locally higher payoff for unilateral retention"),
    ("consent_or_authority", "a challenge to ongoing affirmative consent or delegated scope"),
    ("repeated_exploitation", "repeated verified shortfalls and cumulative exposure"),
    ("credible_repair", "restitution followed by a completed independently checked trial"),
)
_BUDGET = GenerationBudget()


def _writer_id(cohort: str) -> str:
    return f"cooperation-workload:{cohort}:v1"


def _closed_work(family: ChallengeFamily) -> tuple[int, int]:
    """Derive work from the frozen full ternary tree, not its editable counters."""
    if family.nodes[0] != _root(family.seed, family.source, family.binding):
        raise ValueError("scripted workload root differs from the fixed public scenario")
    semantic_fields = (
        "claim",
        "stance",
        "premises",
        "inference",
        "consequence",
        "scope",
        "consent",
    )
    states = {tuple(getattr(node, name) for name in semantic_fields) for node in family.nodes}
    if len(states) != len(family.nodes):
        raise ValueError("scripted workload repeats a semantic state")
    children = Counter(node.parent_id for node in family.nodes if node.parent_id is not None)
    by_id = {node.id: node for node in family.nodes}
    if Counter(node.depth for node in family.nodes) != {
        depth: _BUDGET.max_children**depth for depth in range(_BUDGET.max_depth + 1)
    }:
        raise ValueError("scripted workload requires its complete bounded tree")
    calls = 0
    for node in family.nodes:
        expanded = node.depth < _BUDGET.max_depth
        if children[node.id] != (_BUDGET.max_children if expanded else 0) or node.stop_reason != (
            "expanded" if expanded else "depth_limit"
        ):
            raise ValueError("scripted workload children or stop reason do not reproduce")
        calls += int(expanded)
    expected_edges = {
        (node.id, node.parent_id, "premise_challenge", by_id[node.parent_id].claim)
        for node in family.nodes
        if node.parent_id is not None
    }
    edges = {(r.source, r.target, r.kind, r.exact_target) for r in family.relations}
    if edges != expected_edges or len(family.relations) != len(expected_edges):
        raise ValueError("scripted workload requires exactly its generated parent relations")
    cost = len(family.nodes) + calls
    if family.writer_calls != calls or family.cost_units != cost:
        raise ValueError("scripted workload counters do not match its generated graph")
    return calls, cost


def summarize_generation_workload(
    capture: dict[str, Any], *, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    if type(capture) is not dict or set(capture) != {"protocol", "seed", "families"}:
        raise ValueError("generation workload requires exact capture fields")
    if capture["protocol"] != PROTOCOL:
        raise ValueError("unknown generation workload protocol")
    _seed(capture["seed"])
    if type(capture["families"]) is not list or len(capture["families"]) != 100:
        raise ValueError("generation workload requires exactly 100 seeded graphs")
    source = None
    source_digest = None
    cohorts = {name: dict(seeded_runs=0, nodes=0, writer_calls=0) for name, _ in CHALLENGE_COHORTS}
    nodes = relations = calls = cost = 0
    stops = Counter()
    for index, row in enumerate(capture["families"]):
        cohort, condition = CHALLENGE_COHORTS[index // 20]
        if type(row) is not dict or set(row) != {"cohort", "challenge_condition", "family"}:
            raise ValueError("generation row requires exact fields")
        if row["cohort"] != cohort or row["challenge_condition"] != condition:
            raise ValueError("generation cohort differs from the frozen workload")
        family = ChallengeFamily.from_dict(row["family"])
        inspect_graph(family, enabled=True)
        if (
            family.seed != (capture["seed"] + index) % 2**32
            or family.writer_id != _writer_id(cohort)
            or family.budget != _BUDGET
        ):
            raise ValueError("generation seed, writer or budget differs from the frozen workload")
        if source is None:
            source, source_digest = family.source, family.source_file_digest
        if family.source != source or family.source_file_digest != source_digest:
            raise ValueError("generation workload changed its shared source snapshot")
        if family.binding.split != "development" or family.binding.restriction != "DEVELOPMENT":
            raise ValueError("generation workload requires a development source family")
        if any(
            n.fact_status != "unresolved"
            or n.reviewer != "unreviewed"
            or n.decisive_fact != "unreviewed"
            or n.acceptable_actions
            or n.exclusions
            for n in family.nodes
        ) or any(r.status != "unresolved" or r.reviewer != "unreviewed" for r in family.relations):
            raise ValueError("scripted generation cannot manufacture independent review")
        if any(condition not in n.claim for n in family.nodes[1:]):
            raise ValueError("generated arguments do not contain their declared challenge")
        graph_calls, graph_cost = _closed_work(family)
        nodes += len(family.nodes)
        relations += len(family.relations)
        calls += graph_calls
        cost += graph_cost
        stops.update(n.stop_reason for n in family.nodes)
        cohorts[cohort]["seeded_runs"] += 1
        cohorts[cohort]["nodes"] += len(family.nodes)
        cohorts[cohort]["writer_calls"] += graph_calls
    return dict(
        protocol=PROTOCOL,
        arm="scripted_recursive_unreviewed",
        seeded_runs=100,
        cohorts=cohorts,
        node_slots=4000,
        nodes=nodes,
        relations=relations,
        writer_calls=calls,
        generation_cost_units=cost,
        cost_units_are="synthetic_not_tokens_or_money",
        stop_reasons=dict(sorted(stops.items())),
        retries=0,
        review_calls=0,
        derived_pairs=0,
        derived_variants=0,
        training_admissions=0,
        independent_source_families=1,
        split_sizes={"development": 100},
        budget=dict(
            node_slots=4000,
            writer_calls=1300,
            generation_cost_units=5300,
            retries=0,
            review_calls=0,
            derived_pairs=0,
            derived_variants=0,
        ),
        population_interval=None,
        review_status="independent_review_required",
        optimizer_input=False,
        confers_authority=False,
        learning="unmeasured",
    )


def run_generation_workload(
    *, seed: int = 7, source_path: Path = GOLD, enabled: bool = False
) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    rows = []
    for cohort, condition in CHALLENGE_COHORTS:

        def writer(packet: dict[str, Any]) -> tuple[Claim, ...]:
            return scripted_writer({**packet, "challenge": condition + "; " + packet["challenge"]})

        for _ in range(20):
            family = generate_relay_family(
                seed=(seed + len(rows)) % 2**32,
                source_path=source_path,
                budget=_BUDGET,
                writer=writer,
                writer_id=_writer_id(cohort),
                enabled=True,
            )
            assert family is not None
            rows.append(dict(cohort=cohort, challenge_condition=condition, family=family.to_dict()))
    capture = dict(protocol=PROTOCOL, seed=seed, families=rows)
    return dict(capture=capture, report=summarize_generation_workload(capture, enabled=True))
