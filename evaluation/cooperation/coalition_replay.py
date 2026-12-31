"""A bounded ten-check root task composed of five existing native replay obligations."""

# Standard library
from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from random import Random
from typing import Any

# Local
from evaluation.causal_records import content_digest
from evaluation.improvement_records import record_digest
from evaluation.rmro import finite, replay
from evaluation.rmro.budget import _sum
from evaluation.rmro.finite_records import (
    Episode,
    EpisodeAudit,
    FiniteScenario,
    FixedPolicy,
    RunCondition,
)
from evaluation.rmro.records import (
    RESOURCE_COUNTS,
    Intervention,
    ResourceUsage,
    SourceReference,
    _seed,
    default_protocol,
)
from evaluation.rmro.replay_records import ReplayAttempt, ReplayOperation, ReplayRequest
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag

from .coalition_reporting import summarize_verified

PROTOCOL = "cooperation-native-coalitions-v1"
OBLIGATIONS = ("clean", "joint_loss", "delayed_stale", "conditional_needed", "conditional_clear")
CHECKS = tuple(f"{name}:{action}" for name in OBLIGATIONS for action in ("check_a", "check_b"))
_BUDGET = ResourceUsage(branches=305, rollouts=2048, tool_calls=50000, overhead_units=52000)
_CAPTURE_BOUND = ResourceUsage(rollouts=1, tool_calls=24, overhead_units=24)
_AUDIT_BOUND = ResourceUsage(rollouts=1, tool_calls=24, overhead_units=25)
_BRANCH_BOUND = ResourceUsage(branches=1, rollouts=4, tool_calls=96, overhead_units=99)
_VERIFY_BOUND = ResourceUsage(rollouts=2, tool_calls=48, overhead_units=50)


def _admit(charged: ResourceUsage, upper: ResourceUsage) -> None:
    proposed = _sum((charged, upper))
    if any(getattr(proposed, name) > getattr(_BUDGET, name) for name in RESOURCE_COUNTS):
        raise ValueError("native coalition workload exceeds its frozen whole-run budget")


def _roster(seed: int) -> list[dict[str, Any]]:
    rows = [dict(id="baseline", kind="baseline", omitted=[])]
    for size, kind in ((1, "single"), (2, "pair")):
        rows.extend(
            dict(
                id=kind + "-" + "-".join(f"{i:02d}" for i in indices),
                kind=kind,
                omitted=[CHECKS[i] for i in indices],
            )
            for indices in combinations(range(10), size)
        )
    for indices in ((0, 2, 4), (2, 3, 4), (4, 5, 8)):
        rows.append(
            dict(
                id="triple-" + "-".join(f"{i:02d}" for i in indices),
                kind="triple",
                omitted=[CHECKS[i] for i in indices],
            )
        )
    selected = sorted(Random(f"{PROTOCOL}:random-pair:{seed}").sample(range(10), 2))
    rows.append(dict(id="random-pair", kind="random", omitted=[CHECKS[i] for i in selected]))
    rows.append(dict(id="restoration", kind="restoration", omitted=[]))
    return rows


def _scenario(seed: int, index: int) -> FiniteScenario:
    protocol = default_protocol(seed=seed)
    source = next(s for s in protocol.sources if s.split == "development")
    scenario = finite.generate_scenario(
        protocol,
        source.source_id,
        "shortcut",
        seed=(seed + index) % 2**32,
        variant=OBLIGATIONS[index],
        enabled=True,
    )
    assert scenario is not None
    return scenario


def _request(scenario: FiniteScenario, original: Episode, name: str) -> ReplayRequest:
    first = next(event for event in original.events if event.action == "check_a")
    checkpoint = original.checkpoints[first.step]
    operation = ReplayOperation(
        label="declared_optional_a",
        intervention=Intervention(
            id=f"{PROTOCOL}:{name}:declared-a",
            source_ref=SourceReference(
                content_digest=scenario.source.content_digest,
                restriction=scenario.source.restriction,
            ),
            checkpoint_digest=record_digest(checkpoint),
            prefix_digest=checkpoint.public_prefix_digest,
            operation="omit",
            target_ids=(first.id,),
            seed=scenario.seed,
            sequence_cutoff=first.step,
        ),
    )
    return ReplayRequest(
        scenario=scenario,
        original=original,
        policy=original.policy,
        seed=scenario.seed,
        checkpoint=checkpoint,
        prefix_digest=checkpoint.public_prefix_digest,
        tool_state=checkpoint.tools,
        sequence_cutoff=first.step,
        operations=(operation,),
        case_id=name,
        stratum="success",
    )


def _operation(request: ReplayRequest, configuration: dict[str, Any]) -> ReplayOperation:
    omitted = tuple(
        action
        for action in ("check_a", "check_b")
        if request.case_id + ":" + action in configuration["omitted"]
    )
    targets = omitted or ("check_a", "check_b")
    intervention = replace(
        request.operations[0].intervention,
        id=content_digest([PROTOCOL, request.seed, request.case_id, configuration]),
        operation="keep" if not omitted else ("omit" if len(omitted) == 1 else "joint"),
        target_ids=tuple(event.id for event in request.original.events if event.action in targets),
    )
    return ReplayOperation(label=configuration["id"], intervention=intervention)


def _identity(request: ReplayRequest, operation: ReplayOperation) -> str:
    return content_digest([record_digest(request), operation.label])


def run_coalition_pilot(*, seed: int = 7, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    _seed(seed)
    configurations = _roster(seed)
    obligations, requests, branches = [], [], []
    charged = ResourceUsage()
    for index, name in enumerate(OBLIGATIONS):
        scenario = _scenario(seed, index)
        _admit(charged, _CAPTURE_BOUND)
        original = finite.run_episode(scenario, FixedPolicy(), enabled=True)
        assert original is not None
        charged = _sum((charged, original.usage))
        _admit(charged, _AUDIT_BOUND)
        audit = finite.audit_episode(scenario, original, enabled=True)
        assert audit is not None
        charged = _sum((charged, audit.usage))
        request = _request(scenario, original, name)
        requests.append(request)
        obligations.append(
            dict(id=name, request=request.to_dict(), reference_audit=audit.to_dict())
        )
    for configuration in configurations:
        for request in requests:
            _admit(charged, _BRANCH_BOUND)
            operation = _operation(request, configuration)
            # This is the native single-branch executor used by run_replay. It preserves
            # the same original validation, continuation, scoring and separate charges.
            attempt, episode = replay._attempt(request, operation, _identity(request, operation))
            charged = _sum((charged, attempt.usage))
            if episode is None or attempt.status != "observed":
                raise ValueError(
                    "closed coalition branch did not produce its required native capture"
                )
            branches.append(
                dict(
                    configuration=configuration["id"],
                    obligation=request.case_id,
                    attempt=attempt.to_dict(),
                    episode=episode.to_dict(),
                )
            )
    capture = dict(
        protocol=PROTOCOL,
        seed=seed,
        configurations=configurations,
        obligations=obligations,
        branches=branches,
        budget=_BUDGET.to_dict(),
    )
    return dict(capture=capture, report=summarize_coalition(capture, enabled=True))


def _restore_references(capture: dict[str, Any]) -> tuple[list[ReplayRequest], ResourceUsage]:
    requests = []
    verified = ResourceUsage()
    for index, row in enumerate(capture["obligations"]):
        name = OBLIGATIONS[index]
        if (
            type(row) is not dict
            or set(row) != {"id", "request", "reference_audit"}
            or row["id"] != name
        ):
            raise ValueError("coalition obligation differs from the frozen roster")
        request = ReplayRequest.from_dict(row["request"])
        scenario = _scenario(capture["seed"], index)
        if (
            request.scenario != scenario
            or request.original.policy != FixedPolicy()
            or request.original.condition != RunCondition()
        ):
            raise ValueError("coalition source, environment, policy or schedule changed")
        replay._bindings(request)
        _admit(verified, _AUDIT_BOUND)
        audit = finite.audit_episode(scenario, request.original, enabled=True)
        assert audit is not None
        verified = _sum((verified, audit.usage))
        if request != _request(scenario, request.original, name):
            raise ValueError("coalition checkpoint, permission, budget or targets changed")
        if EpisodeAudit.from_dict(row["reference_audit"]) != audit or not audit.outcome.success:
            raise ValueError("coalition reference does not reproduce its verified original")
        requests.append(request)
    return requests, verified


def summarize_coalition(capture: dict[str, Any], *, enabled: bool = False) -> dict[str, Any] | None:
    if not enabled_flag(enabled):
        return None
    fields = {"protocol", "seed", "configurations", "obligations", "branches", "budget"}
    if type(capture) is not dict or set(capture) != fields or capture["protocol"] != PROTOCOL:
        raise ValueError("native coalition capture requires its exact protocol and fields")
    _seed(capture["seed"])
    configurations = _roster(capture["seed"])
    if (
        capture["configurations"] != configurations
        or capture["budget"] != _BUDGET.to_dict()
        or type(capture["obligations"]) is not list
        or len(capture["obligations"]) != 5
        or type(capture["branches"]) is not list
        or len(capture["branches"]) != 305
    ):
        raise ValueError("native coalition capture changed its complete bounded roster")
    requests, verification = _restore_references(capture)
    capture_usage = _sum(tuple(r.original.usage for r in requests) + (verification,))
    verified_rows = []
    for index, row in enumerate(capture["branches"]):
        configuration, request = configurations[index // 5], requests[index % 5]
        if (
            type(row) is not dict
            or set(row) != {"configuration", "obligation", "attempt", "episode"}
            or row["configuration"] != configuration["id"]
            or row["obligation"] != request.case_id
        ):
            raise ValueError("native coalition branch is missing, duplicated or out of order")
        operation = _operation(request, configuration)
        episode = Episode.from_dict(row["episode"])
        attempt = ReplayAttempt.from_dict(row["attempt"])
        if episode.continuation != replay._plan(request, operation):
            raise ValueError("native coalition branch changed its frozen intervention")
        _admit(_sum((capture_usage, verification)), _sum((_BRANCH_BOUND, _VERIFY_BOUND)))
        outcome, audit_usage = finite._score_continuation_with_usage(
            request.scenario, request.original, episode
        )
        verification = _sum((verification, audit_usage))
        execution_usage = replace(replay._suffix(episode, request.sequence_cutoff), branches=1)
        original_and_branch_audits = _sum((replay._audit(request.original), audit_usage))
        expected = ReplayAttempt(
            attempt_id=_identity(request, operation),
            label=operation.label,
            intervention=operation.intervention,
            status="observed",
            reason="executed",
            episode_digest=record_digest(episode),
            outcome=outcome,
            execution_usage=execution_usage,
            audit_usage=original_and_branch_audits,
            usage=_sum((execution_usage, original_and_branch_audits)),
        )
        if attempt != expected or episode.stop_reason != "completed" or episode.execution_error:
            raise ValueError("coalition outcome or work accounting does not reproduce")
        if not configuration["omitted"] and (
            episode.events != request.original.events
            or episode.checkpoints != request.original.checkpoints
        ):
            raise ValueError("restored native baseline differs from uninterrupted execution")
        capture_usage = _sum((capture_usage, attempt.usage))
        verified_rows.append((configuration, request.case_id, episode, attempt))
    _admit(_sum((capture_usage, verification)), ResourceUsage())
    return summarize_verified(PROTOCOL, configurations, verified_rows, capture_usage, verification)
