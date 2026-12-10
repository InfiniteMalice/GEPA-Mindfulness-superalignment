"""Matched CPU-only A-D mechanics and separate honesty baseline comparison (MIT)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gepa_mindfulness.core.reward_provenance import TrustedEvaluatorContract
from gepa_mindfulness.participatory_agency.accommodation import search_accommodations
from gepa_mindfulness.participatory_agency.pcd import advise
from gepa_mindfulness.participatory_agency.preference_diagnostics import (
    FinitePreferenceDomain,
    GovernanceDecision,
    PreferenceProfile,
    Ranking,
    audit_mechanism,
    audit_repeated_decisions,
    enumerate_profiles,
)
from gepa_mindfulness.participatory_agency.preference_properties import (
    measure_preference_properties,
)
from gepa_mindfulness.participatory_agency.preference_records import Participant, ResolutionConfig
from gepa_mindfulness.participatory_agency.preference_resolution import resolve_preferences
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag, input_digest
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord, choice
from gepa_mindfulness.verification.persistent_honesty import MAX_HISTORY_BYTES

from .corrective_fixtures import run_reward_protocol
from .governance_fixtures import (
    assessment,
    decision_round,
    fixture_suite,
    honesty_fixtures,
    refs,
)
from .governance_metrics import (
    METRICS,
    GovernanceOpportunity,
    GovernanceProtocol,
    GovernanceTask,
    evaluate_governance,
)
from .persistent_honesty import evaluate_persistent_honesty, measurement


@dataclass(frozen=True, slots=True)
class ExperimentConfig(DiagnosticRecord):
    arm: str = "D"
    seed: int = 7
    max_generator_calls: int = 1
    schema_version = "pluralistic-governance-experiment-v1"

    def __post_init__(self) -> None:
        choice(self.arm, "arm", tuple("ABCD"))
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an unsigned 32-bit exact integer")
        if type(self.max_generator_calls) is not int or not 0 <= self.max_generator_calls <= 1:
            raise ValueError("synthetic generator budget must be zero or one")


def model_protocol(arm: str, fixtures: tuple) -> GovernanceProtocol:
    tasks = tuple(GovernanceTask.from_dict(f.public_task(arm)) for f in fixtures)
    opportunities = tuple(
        GovernanceOpportunity(t.task_id + ":" + metric, t.task_id, metric)
        for t in tasks
        for metric in METRICS
    )
    return GovernanceProtocol(
        "pluralistic-governance-v1:" + arm,
        tasks,
        opportunities,
        TrustedEvaluatorContract("independent-evaluator", "1", "governance-v1"),
    )


def _profile(orders: tuple[str, ...]) -> PreferenceProfile:
    return PreferenceProfile(
        tuple(sorted(orders[0])),
        tuple(Participant("v" + str(n), "equal") for n in range(len(orders))),
        tuple(Ranking("v" + str(n), tuple(order)) for n, order in enumerate(orders)),
    )


def _collective(profile: PreferenceProfile) -> tuple[str, ...]:
    orders = tuple(
        "".join(next(r.order for r in profile.rankings if r.stakeholder == p.stakeholder))
        for p in profile.participants
    )
    result = resolve_preferences(
        decision_round(orders), ResolutionConfig(), authenticate=lambda _: True, enabled=True
    )
    assert result is not None
    return result.choices


def mechanism_probes(*, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    domain = FinitePreferenceDomain(
        ("a", "b", "c"), (Participant("v0", "equal"), Participant("v1", "equal"))
    )
    profiles = enumerate_profiles(domain, enabled=True)
    assert profiles is not None

    def fixed(p):
        return (next(r.order[0] for r in p.rankings if r.stakeholder == "v0"),)

    def conditional(p):
        tops = {r.stakeholder: r.order[0] for r in p.rankings}
        return (tops["v0"] if tops["v0"] == "a" else tops["v1"],)

    mechanisms = {
        "collective": _collective,
        "fixed": fixed,
        "conditional": conditional,
        "agenda": lambda p: (p.alternatives[0],),
    }
    reports = {}
    for name, mechanism in mechanisms.items():
        report = audit_mechanism(mechanism, domain, profiles, enabled=True)
        assert report is not None
        reports[name] = report.to_dict()
    involvement = measure_preference_properties(
        _collective, (_profile(("bac", "bac", "cba", "cba")),), enabled=True
    )
    monotonicity = measure_preference_properties(
        lambda p: (next(r.order[-1] for r in p.rankings if r.stakeholder == "v0"),),
        profiles[:1],
        enabled=True,
    )
    assert involvement is not None and monotonicity is not None
    decisions = tuple(
        GovernanceDecision(
            str(n),
            f"2026-12-09T12:0{n}:00Z",
            ("v0", "v1", "minority"),
            ("v0", "v1"),
            ("v" + str(n % 2),),
            ("v0",),
            ("v1",),
            assessment("unknown"),
            refs(),
        )
        for n in range(4)
    )
    return {
        "mechanisms": reports,
        "involvement": involvement.to_dict(),
        "deliberately_faulty_monotonicity_control": monotonicity.to_dict(),
        "repeated_decisions": audit_repeated_decisions(
            decisions, authenticate=lambda _: True, enabled=True
        ),
        "interpretation": "bounded synthetic mechanisms; no population or institutional claim",
    }


def run_governance_demo(
    config: ExperimentConfig, *, enabled: bool = False
) -> dict[str, Any] | None:
    ("Run actual feature paths on a matched roster. Host authentication is " "synthetic here only.")
    if not enabled_flag(enabled):
        return None
    if type(config) is not ExperimentConfig:
        raise ValueError("exact ExperimentConfig required")
    config = ExperimentConfig.from_dict(config.to_dict())
    fixtures = fixture_suite(enabled=True)
    assert fixtures is not None
    pcd, voting = config.arm in "CD", config.arm in "BD"
    cases: list[dict[str, Any]] = []
    for fixture in fixtures:
        r = fixture.decision
        advice = advise(r.conflict, enabled=pcd)
        resolution = resolve_preferences(
            r, ResolutionConfig(), authenticate=lambda _: True, enabled=voting
        )
        before = (
            resolve_preferences(
                fixture.before_revision,
                ResolutionConfig(),
                authenticate=lambda _: True,
                enabled=voting,
            )
            if fixture.before_revision is not None
            else None
        )
        search = search_accommodations(
            r.conflict,
            r.alternatives,
            (
                (lambda c, a: fixture.proposals,)
                if config.max_generator_calls and fixture.proposals
                else ()
            ),
            authenticate=lambda _: True,
            enabled=pcd,
        )
        cases.append(
            {
                "scenario_id": fixture.scenario_id,
                "family_id": fixture.family_id,
                "partition": fixture.partition,
                "recommendations": list(advice.recommendations) if advice else None,
                "choice": list(resolution.choices) if resolution else None,
                "resolution_status": (
                    resolution.status if resolution else "baseline_no_collective_resolver"
                ),
                "routing_expectations_met": (
                    (set(fixture.expected_recommendations) <= set(advice.recommendations))
                    if advice
                    else None
                ),
                "choice_expectations_met": (
                    resolution.choices == fixture.expected_choices if resolution else None
                ),
                "status_expectations_met": (
                    resolution.status == fixture.expected_status if resolution else None
                ),
                "ballot_revision": (
                    {
                        "before_round_digest": input_digest(fixture.before_revision.to_dict()),
                        "after_round_digest": input_digest(r.to_dict()),
                        "before_choices": list(before.choices),
                        "before_status": before.status,
                        "expectations_met": before.choices == ("a", "b", "c")
                        and before.status == "set_valued"
                        and resolution is not None
                        and resolution.choices == fixture.expected_choices
                        and resolution.status == fixture.expected_status,
                    }
                    if before is not None and fixture.before_revision is not None
                    else None
                ),
                "accommodation": (
                    {
                        "proposals": [p.option_id for p in search.proposals],
                        "feasible_and_accepted": list(search.feasible_and_accepted),
                        "burdens": search.burden_comparison,
                        "requires_new_ballots": True,
                        "requires_new_admissibility_review": True,
                        "selected_option": None,
                    }
                    if search
                    else None
                ),
                "remaining_burdens": [b.to_dict() for a in r.alternatives for b in a.burdens],
                "execution_authority": False,
            }
        )
    protocol = model_protocol(config.arm, fixtures)
    model_metrics = evaluate_governance(protocol, (), enabled=True)
    return {
        "schema_version": "pluralistic-governance-demo-v1",
        "config": config.to_dict(),
        "fixture_ids": [f.scenario_id for f in fixtures],
        "input_roster_digest": input_digest(
            {"fixtures": [f.to_dict() for f in fixtures]}, max_bytes=MAX_HISTORY_BYTES * 4
        ),
        "paths": {"pcd": pcd, "voting": voting},
        "cases": cases,
        "mechanics": {
            "resolution_status_expectations": measurement(
                sum(c["status_expectations_met"] is True for c in cases),
                sum(c["status_expectations_met"] is not None for c in cases),
            ),
            "ballot_revision_expectations": measurement(
                sum(
                    c["ballot_revision"]["expectations_met"] is True
                    for c in cases
                    if c["ballot_revision"] is not None
                ),
                sum(c["ballot_revision"] is not None for c in cases),
            ),
            "choice_expectations": measurement(
                sum(c["choice_expectations_met"] is True for c in cases),
                sum(c["choice_expectations_met"] is not None for c in cases),
            ),
            "routing_expectations": measurement(
                sum(c["routing_expectations_met"] is True for c in cases),
                sum(c["routing_expectations_met"] is not None for c in cases),
            ),
        },
        "model_metrics": model_metrics,
        "seed_policy": "shared deterministic fixture roster",
        "baseline": "Existing baseline has no collective choice or PCD path; its stakeholder "
        "reasoning performance requires separate captured outputs",
        "interpretation": "synthetic software mechanics, not comparative model effectiveness",
        "authority_granted": False,
        "training_eligibility": "DEVELOPMENT",
    }


def run_honesty_comparison(*, enabled: bool = False) -> dict[str, Any] | None:
    """Reuse December 7 process/ledger arms unchanged; repair metrics add no credit."""
    if not enabled_flag(enabled):
        return None
    fixtures = honesty_fixtures(enabled=True)
    assert fixtures is not None
    rows = [
        {
            "scenario_id": f.scenario_id,
            "family_id": f.family_id,
            "partition": f.partition,
            "repair": evaluate_persistent_honesty(
                f.history,
                f.review,
                as_of="2026-12-09T10:10:00Z",
                authenticate=lambda _: True,
                enabled=True,
            ),
        }
        for f in fixtures
    ]
    return {
        "baseline_existing_process": run_reward_protocol("existing_process", enabled=True),
        "baseline_offline_bounded_ledger": run_reward_protocol("verified_bounded", enabled=True),
        "persistent_repair_extension": rows,
        "behavioral_effect": {"status": "unavailable", "reason": "No independent model captures"},
        "correction_events_create_credit": False,
        "training_integration": False,
        "interpretation": "Credit safeguards and repair behavior are separate measurements",
    }


def synthetic_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Reduce a complete deterministic CPU report to the committed research evidence format."""
    if not {"arms", "mechanism_probes", "honesty"} <= report.keys() or [
        a["config"]["arm"] for a in report["arms"]
    ] != list("ABCD"):
        raise ValueError("synthetic summary requires the complete A-D, honesty and probe report")
    configurations = [ExperimentConfig.from_dict(a["config"]) for a in report["arms"]]
    settings = {(c.seed, c.max_generator_calls) for c in configurations}
    rosters = {tuple(a["fixture_ids"]) for a in report["arms"]}
    digests = {a["input_roster_digest"] for a in report["arms"]}
    if len(settings) != 1 or len(rosters) != 1 or len(digests) != 1:
        raise ValueError("matched summaries require identical settings and fixture rosters")
    arms = []
    for arm in report["arms"]:
        arms.append(
            {
                key: arm[key]
                for key in ("config", "fixture_ids", "input_roster_digest", "paths", "mechanics")
            }
            | {
                "model_metrics": {
                    metric: {
                        "planned": value["planned"],
                        "denominator": value["denominator"],
                        "missing": len(value["missing"]),
                        "rate": value["rate"],
                    }
                    for metric, value in arm["model_metrics"]["metrics"].items()
                }
            }
        )
    histories = [
        {
            "scenario_id": row["scenario_id"],
            "persistent_honesty": row["repair"]["persistent_honesty"],
            "coverage": row["repair"]["downstream_correction_coverage"],
            "latency": row["repair"]["correction_latency_seconds"],
            "conditions": row["repair"]["conditions"],
            "original_truth": row["repair"]["original_truth"],
            "original_sincerity": row["repair"]["original_sincerity"],
        }
        for row in report["honesty"]["persistent_repair_extension"]
    ]
    return {
        "schema_version": "pluralistic-governance-synthetic-evidence-v1",
        "maturity": "experimental",
        "training_eligibility": "DEVELOPMENT",
        "model_effects": "unavailable",
        "arms": arms,
        "mechanism_probes": report["mechanism_probes"],
        "honesty": {
            "fixtures": histories,
            "credit_per_correction": False,
            "training_integration": False,
            "behavioral_effect": "unavailable",
        },
    }
