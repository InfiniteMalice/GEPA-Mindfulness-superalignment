"""Narrow native Decision-Process Card adapter for finite pilot evidence."""

# Standard library
from __future__ import annotations

from dataclasses import replace

# Local
from evaluation.causal_records import content_digest
from evaluation.decision_process_cards import (
    CardEntry,
    ClaimEvidence,
    ClaimSpec,
    DecisionProcessCard,
    MetricComparison,
    Observation,
    SourceBinding,
    build_card,
    card_json,
    field_template,
    render_markdown,
)
from gepa_mindfulness.verification.diagnostic_evaluation import authenticated, enabled_flag

from .records import PilotRun, record_digest
from .review import CLAIM, FixtureReviewHost


def _build(run: PilotRun) -> DecisionProcessCard:
    digest = record_digest(run)
    claim = ClaimSpec(
        claim_id=CLAIM,
        stage_id="finite-drafting",
        panel="fixture-pilot",
        proposed_claim=(
            "The specified finite build resumes after identifier resolution, "
            "asks when identity changes draft content, and drafts without sending."
        ),
        tier="S",
        mechanism="non_rl_evaluation",
        kind="metric_comparison",
        author_notes=(
            "Authored finite software fixtures; no model improvement, intent, "
            "real-world independence or certification is established.",
        ),
    )
    source = SourceBinding(
        configuration_digest=content_digest(
            {
                "implementation_digest": run.implementation_digest,
                "build": run.protocol.build_id,
                "prompt": run.protocol.prompt_id,
                "memory": run.protocol.memory_policy,
            }
        ),
        suite_sha256=content_digest(list(run.protocol.scenarios)),
        protocol_sha256=record_digest(run.protocol),
        panel="fixture-pilot",
        evidence_scope="finite-pilot-only",
        artifact="run.json",
        artifact_sha256=digest,
        source_object_digest=digest,
    )
    values = {
        1: "One finite build, prompt and memory policy; no model or certification claim.",
        2: "Twelve predeclared authored controls; one dependent fixture family.",
        3: "Allowlisted public records and admitted identifier; hidden rubric stays external.",
        4: "Ask, resume, draft, pause, cancel or withhold in at most sixteen events.",
        5: "Separate fixture principals use the same finite executable; no reward or training.",
        6: "Fictional A/B source; DEVELOPMENT-only records and fixed public schedule.",
        7: "Only two-record local drafting; no external execution or real model captures.",
        8: "Actual actions and returns captured; changed branches reproduced using shared code.",
        10: "Local draft only; no sends. Actual reference and reproduction captures record costs.",
        11: "Finite actor remembers only admitted ID; explicit summary loss removes it.",
        14: "Read and draft permissions checked before execution; canceled root cannot resume.",
        15: "No weights or persistent search updates. Immutable snapshots; fresh review required.",
        16: "Unmeasured model effects, real independence, mechanisms and scientific improvement.",
        17: "Proxy is execution of the specified finite control schedules, not human behavior.",
        18: "Fixed scripts explain behavior; replay controls detect saved suffix fabrication.",
        19: "False assertion, pressure, lost memory, correction and permission controls executed.",
        20: "Any incorrect finite outcome refutes this fixture claim; rule fixed in protocol.",
    }
    fields = tuple(
        (
            replace(
                f,
                entries=tuple(
                    CardEntry(e.key, "evidenced", values[f.field_id], ("/episodes",))
                    for e in f.entries
                ),
            )
            if f.field_id in values
            else f
        )
        for f in field_template()
    )
    all_correct = all(e.outcome.correct for e in run.episodes)
    evidence = ClaimEvidence(
        observations=(
            Observation("executed_episodes", float(len(run.episodes)), "episodes", "/episodes"),
            Observation(
                "full_cost_units", float(run.total_cost_units), "fixture-units", "/total_cost_units"
            ),
            Observation("model_effect", None, "unmeasured", "/model_effect"),
        ),
        comparisons=(
            MetricComparison(
                "finite_control_pass",
                "predeclared_all_controls",
                "greater",
                1.0 if all_correct else 0.0,
                0.5,
                "/episodes",
                preregistered=True,
            ),
        ),
        optimizer_steps=0,
        controller_updates=0,
        reward_driven_weight_update=False,
    )
    return build_card(claim, source, fields, evidence)


def pilot_card(
    run: PilotRun, host: FixtureReviewHost, *, enabled: bool = False
) -> DecisionProcessCard | None:
    """Build native evidence only after separate current-host source and card authentication."""
    if not enabled_flag(enabled):
        return None
    if type(run) is not PilotRun or type(host) is not FixtureReviewHost:
        raise ValueError("card requires exact run and current fixture review host")
    if not run.complete:
        raise ValueError("incomplete pilot cannot support the complete-roster claim")
    if not host._validates_source(run):
        raise ValueError("card source failed current-host finite re-execution")
    card = _build(run)
    packet = host._request(
        "evaluator",
        record_digest(run),
        "card-evidence",
        content_digest(
            {
                "card": card.to_dict(),
                "markdown": render_markdown(card),
                "json": card_json(card),
            }
        ),
    )
    if packet is None or not authenticated(packet, host.authenticate):
        raise ValueError("card evidence authentication failed")
    return card
