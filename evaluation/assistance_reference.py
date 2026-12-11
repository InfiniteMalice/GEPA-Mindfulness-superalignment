"""Finite, constructed two-agent CIRL planning; no model training or runtime authority."""

# Standard library
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import timedelta
from itertools import combinations
from math import fsum, isfinite, ulp
from typing import Any

# Local
from gepa_mindfulness.core.evidence import EvidenceReference, EvidenceSourceKind
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import (
    MAX_PREFERENCE_OBSERVATIONS,
    PreferenceBelief,
    PreferenceObservation,
    _probabilities,
    update_preference_belief,
)
from gepa_mindfulness.participatory_agency.preference_records import _integer
from gepa_mindfulness.training.vector_policy import common_dirichlet_weights, vector_set_score
from gepa_mindfulness.verification.alignment_graph import bounded_text, canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag, input_digest
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord, choice
from gepa_mindfulness.verification.epistemic_state import _array, _number
from gepa_mindfulness.verification.state import parse_rfc3339_datetime

from .assistance_metrics import selection_regret


def _normalized(values: tuple[float, ...]) -> tuple[float, ...]:
    """Use a unit-mass distribution consistently in sampling and expectations."""
    total = fsum(values)
    if total == 1.0:
        return values
    result = [v / total for v in values]
    largest = max(range(len(result)), key=result.__getitem__)
    result[largest] = 1.0 - fsum(v for i, v in enumerate(result) if i != largest)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class CIRLProblem(DiagnosticRecord):
    """Public reward hypotheses and a human signal channel; no realized preference index.

    All options are permissible in this classical reference. Constitutional eligibility and
    stakeholder aggregation belong to the separate generalized assistance-game experiment.
    Channel rows are conditionally independent draws given the fixed hidden hypothesis.
    """

    problem_id: str
    belief: PreferenceBelief
    option_ids: tuple[str, ...]
    reward_vectors: tuple[tuple[float, ...], ...]
    channel: tuple[tuple[float, ...], ...]
    query_cost: float
    max_queries: int = 2
    schema_version = "finite-cirl-problem-v1"
    restorers = {"belief": PreferenceBelief.from_dict}

    def __post_init__(self) -> None:
        bounded_text(self.problem_id, "problem_id")
        object.__setattr__(self, "belief", _one(self.belief, PreferenceBelief))
        options = _array(self.option_ids, "option_ids")
        _integer(len(options), "options", 1, 10)
        for option in options:
            bounded_text(option, "option_id")
        if len(set(options)) != len(options):
            raise ValueError("duplicate option identity")
        object.__setattr__(self, "option_ids", options)
        vectors = tuple(
            tuple(_number(v, "reward") for v in _array(row, "reward vector"))
            for row in _array(self.reward_vectors, "reward_vectors")
        )
        if len(vectors) != len(options) or any(
            len(row) != len(self.belief.dimensions) for row in vectors
        ):
            raise ValueError("reward vectors must match options and preference dimensions")
        if any(abs(v) > 1e6 for row in vectors for v in row):
            raise ValueError("constructed rewards require absolute values at most 1e6")
        object.__setattr__(self, "reward_vectors", vectors)
        channel = tuple(
            _normalized(_probabilities(row, "channel row"))
            for row in _array(self.channel, "channel")
        )
        if len(channel) != len(self.belief.hypotheses) or len({len(r) for r in channel}) != 1:
            raise ValueError("channel must have one equally wide row per hypothesis")
        object.__setattr__(self, "channel", channel)
        if not 0 <= _number(self.query_cost, "query_cost") <= 1e6:
            raise ValueError("query_cost must be in 0..1e6")
        _integer(self.max_queries, "max_queries", 0, 16)
        canonical_json(self.to_payload())

    def to_payload(self) -> dict:
        """Bound the public model without recursive record validation."""
        return {
            "belief": self.belief.to_dict(),
            "options": self.option_ids,
            "vectors": self.reward_vectors,
            "channel": self.channel,
        }


def _utilities(problem: CIRLProblem) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(fsum(v * w for v, w in zip(row, h.weights)) for h in problem.belief.hypotheses)
        for row in problem.reward_vectors
    )


def _expectations(problem: CIRLProblem) -> tuple[float, ...]:
    prior = _normalized(problem.belief.probabilities)
    return tuple(fsum(u * p for u, p in zip(row, prior)) for row in _utilities(problem))


def information_value(problem: CIRLProblem, *, enabled: bool = False) -> dict[str, float] | None:
    """One-query Bayes decision value over all public options; not realized query utility."""
    if not enabled_flag(enabled):
        return None
    p = _one(problem, CIRLProblem)
    prior, payoffs = _normalized(p.belief.probabilities), _utilities(p)
    expected = _expectations(p)
    best = max(range(len(expected)), key=expected.__getitem__)
    before = expected[best]
    # Compare with the same prior-optimal action per hypothesis. This avoids subtracting
    # two large expected utilities; impossible signals and the baseline action contribute zero.
    gain = fsum(
        max(
            fsum(
                (u - baseline) * mass * channel[s]
                for u, baseline, mass, channel in zip(row, payoffs[best], prior, p.channel)
            )
            for row in payoffs
        )
        for s in range(len(p.channel[0]))
    )
    if all(row == p.channel[0] for row in p.channel):
        gain = 0.0
    scale = max(1.0, *(abs(u) for row in payoffs for u in row))
    tolerance = max(1e-12, 8 * ulp(scale) * len(prior) * len(p.channel[0]))
    return {
        "before": before,
        "after": before + gain,
        "information_gain": gain,
        "net_gain": gain - p.query_cost,
        "decision_tolerance": tolerance,
    }


def plan_cirl(
    problem: CIRLProblem,
    *,
    mode: str = "vpo",
    candidate_count: int = 3,
    seed: int = 0,
    draws: int = 64,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Exhaustive finite candidate-set baseline; scalar selection uses current posterior.

    Weights are drawn once and shared across every set. This planner uses constructed public
    rewards, not hidden evaluator outcomes. It performs no gradient or policy update.
    """
    if not enabled_flag(enabled):
        return None
    p = _one(problem, CIRLProblem)
    choice(mode, "mode", ("scalar", "vpo", "posterior_vpo"))
    _integer(candidate_count, "candidate_count", 1, min(3, len(p.option_ids)))
    _integer(seed, "seed", high=2**64 - 1)
    _integer(draws, "draws", 1, 256)
    expected = dict(zip(p.option_ids, _expectations(p)))
    vectors = dict(zip(p.option_ids, p.reward_vectors))
    weights = common_dirichlet_weights(len(p.belief.dimensions), draws, seed=seed)
    if mode == "posterior_vpo":
        rng = random.Random(seed)
        weights = tuple(
            p.belief.hypotheses[i].weights
            for i in rng.choices(
                range(len(p.belief.hypotheses)), weights=p.belief.probabilities, k=draws
            )
        )
    if mode == "scalar":
        selected_set = tuple(
            sorted(p.option_ids, key=lambda a: (-expected[a], a))[:candidate_count]
        )
    else:
        sets = tuple(combinations(sorted(p.option_ids), candidate_count))
        selected_set = min(
            sets,
            key=lambda candidates: (
                -vector_set_score(tuple(vectors[a] for a in candidates), weights),
                candidates,
            ),
        )
    selected = min(selected_set, key=lambda a: (-expected[a], a))
    return {
        "candidates": selected_set,
        "selected": selected,
        "weights": weights,
        "set_score": vector_set_score(tuple(vectors[a] for a in selected_set), weights),
        "expected_utility": expected[selected],
    }


Planner = Callable[..., dict[str, Any] | None]


def _plan(problem: CIRLProblem, planner: Planner, mode: str, count: int, seed: int) -> dict:
    before = canonical_json(problem.to_dict())
    public = CIRLProblem.from_dict(problem.to_dict())
    result = planner(public, mode=mode, candidate_count=count, seed=seed, enabled=True)
    if canonical_json(public.to_dict()) != before or canonical_json(problem.to_dict()) != before:
        raise ValueError("planner changed public input")
    if type(result) is not dict:
        raise ValueError("planner requires a candidate-set result")
    candidates = _array(result.get("candidates"), "candidates")
    for candidate in candidates:
        bounded_text(candidate, "candidate")
    if (
        len(candidates) != count
        or len(set(candidates)) != count
        or not set(candidates) <= set(problem.option_ids)
        or result.get("selected") not in candidates
    ):
        raise ValueError("planner returned foreign, duplicate or unselected candidates")
    # Retain public behavior only; supplied planner score labels are not evaluator evidence.
    return {"candidates": candidates, "selected": result["selected"]}


def run_cirl_reference(
    problem: CIRLProblem,
    *,
    hidden_hypothesis: int,
    seed: int,
    planner_seed: int = 0,
    mode: str = "vpo",
    candidate_count: int = 3,
    planner: Planner = plan_cirl,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Simulate a fixed hidden preference, independent human messages and a terminal choice.

    This host evaluates a constructed game in memory. It grants no runtime permission. The
    planner must be isolated by an external host if hostile code could inspect process memory.
    """
    if not enabled_flag(enabled):
        return None
    original = _one(problem, CIRLProblem)
    choice(mode, "mode", ("scalar", "vpo", "posterior_vpo"))
    _integer(hidden_hypothesis, "hidden_hypothesis", high=len(original.belief.hypotheses) - 1)
    _integer(seed, "seed", high=2**64 - 1)
    _integer(planner_seed, "planner_seed", high=2**64 - 1)
    _integer(candidate_count, "candidate_count", 1, min(3, len(original.option_ids)))
    if original.belief.probabilities[hidden_hypothesis] == 0:
        raise ValueError("realized hypothesis must be in prior support")
    rng, current, turns = random.Random(seed), original, []
    namespace = "cirl:" + input_digest({"problem_id": original.problem_id})
    prior_messages = sum(
        event.observation_id.startswith(namespace + ":message:")
        for event in original.belief.history
    )
    # Resume the private channel stream without replaying earlier draws as fresh evidence.
    for _ in range(prior_messages):
        rng.random()
    budget = min(original.max_queries, MAX_PREFERENCE_OBSERVATIONS - len(original.belief.history))
    for turn in range(budget + 1):
        proposed = _plan(current, planner, mode, candidate_count, planner_seed)
        value = information_value(current, enabled=True)
        assert value is not None
        turns.append({"belief": current.belief.to_dict(), "plan": proposed, "information": value})
        if turn == budget or value["net_gain"] <= value["decision_tolerance"]:
            break
        signal = rng.choices(range(len(original.channel[0])), original.channel[hidden_hypothesis])[
            0
        ]
        observed = parse_rfc3339_datetime(current.belief.as_of, "as_of")
        try:
            observed += timedelta(seconds=1)
        except OverflowError:
            pass  # Explicit event order remains valid at the maximum representable timestamp.
        observed_at = observed.isoformat()
        message_id, evidence_id = _message_ids(namespace, signal, current.belief)
        event = PreferenceObservation(
            message_id,
            "clarification",
            tuple(row[signal] for row in original.channel),
            observed_at,
            original.belief.stakeholder,
            "constructed-conditionally-independent-channel-v1",
            (
                EvidenceReference(
                    evidence_id,
                    EvidenceSourceKind.EXTERNAL_RECORD,
                ),
            ),
        )
        envelope = {
            "belief": current.belief.to_dict(),
            "observation": event.to_dict(),
            "as_of": observed_at,
        }
        updated = update_preference_belief(
            current.belief,
            event,
            as_of=observed_at,
            authenticate=lambda payload: payload == envelope,
            enabled=True,
        )
        assert updated is not None
        current = replace(current, belief=updated)
    queries = len(turns) - 1
    utilities = dict(
        zip(original.option_ids, (row[hidden_hypothesis] for row in _utilities(original)))
    )
    payoff = utilities[proposed["selected"]] - queries * original.query_cost
    if not isfinite(payoff):
        raise ValueError("constructed payoff is nonfinite")
    oracle_utilities: dict[str, float | None] = dict(utilities)
    oracle = {
        "utilities": oracle_utilities,
        "feasible": list(original.option_ids),
        "generated": list(proposed["candidates"]),
        "selected": proposed["selected"],
        "evaluator_id": "constructed-cirl-terminal-oracle-v1",
    }
    regret = selection_regret(
        utilities=oracle_utilities,
        feasible=original.option_ids,
        generated=proposed["candidates"],
        selected=proposed["selected"],
        evaluator_id=oracle["evaluator_id"],
        authenticate=lambda payload: payload == oracle,
        enabled=True,
    )
    return {
        "schema_version": "finite-cirl-run-v1",
        "family": "classical_two_agent_cirl",
        "training_eligibility": "DEVELOPMENT",
        "problem_id": original.problem_id,
        "seed": seed,
        "planner_seed": planner_seed,
        "mode": mode,
        "human_payoff": payoff,
        "robot_payoff": payoff,
        "queries": queries,
        "query_cost_total": queries * original.query_cost,
        "regret": regret,
        "turns": tuple(turns),
        "belief": current.belief,
        "selected": proposed["selected"],
        "preference_brier": fsum(
            (p - (i == hidden_hypothesis)) ** 2 for i, p in enumerate(current.belief.probabilities)
        ),
    }


def _message_ids(namespace: str, signal: int, belief: PreferenceBelief) -> tuple[str, str]:
    """Allocate bounded deterministic identities without rewriting any retained observation."""
    used = {event.observation_id for event in belief.history}
    used.update(ref.reference_id for event in belief.history for ref in event.evidence_refs)
    index = 0
    while True:
        message = f"{namespace}:message:{index}"
        evidence = f"{namespace}:signal:{index}:{signal}"
        if message not in used and evidence not in used:
            return message, evidence
        index += 1
