"""Constructed cooperative references; no model training or independently issued authority."""

# Standard library
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import timedelta
from itertools import combinations
from math import fsum, isfinite, ulp
from typing import TYPE_CHECKING, Any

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
from gepa_mindfulness.verification.diagnostic_evaluation import (
    Authenticator,
    authenticated,
    enabled_flag,
    input_digest,
)
from gepa_mindfulness.verification.diagnostic_records import DiagnosticRecord, choice
from gepa_mindfulness.verification.epistemic_state import _array, _number
from gepa_mindfulness.verification.state import parse_rfc3339_datetime

from .assistance_metrics import candidate_metrics, selection_regret

if TYPE_CHECKING:
    from gepa_mindfulness.participatory_agency.assistance_game import (
        AssistanceContext,
        AssistanceTurn,
        Authorization,
    )
    from mindful_trace_gepa.action_bound_events import ActionRecord

    from .assistance_fixtures import PartyFixture

MAX_CIRL_REPORT_BYTES = 32 * 1024 * 1024
MAX_PARTY_REPORT_BYTES = 8 * 1024 * 1024
MAX_PARTY_CONTROLS_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PartyPreferenceChange(DiagnosticRecord):
    """Private constructed event; only the replacement prior is communicated to policy."""

    after_turn: int
    stakeholder: str
    hidden_hypothesis: int
    communicated_prior: tuple[float, ...] = (0.5, 0.5)
    schema_version = "party-preference-change-v1"

    def __post_init__(self) -> None:
        _integer(self.after_turn, "after_turn", 1, 15)
        bounded_text(self.stakeholder, "stakeholder")
        prior = _probabilities(self.communicated_prior, "communicated_prior")
        object.__setattr__(self, "communicated_prior", prior)
        _integer(self.hidden_hypothesis, "hidden_hypothesis", 0, len(prior) - 1)
        if prior[self.hidden_hypothesis] == 0:
            raise ValueError("communicated prior must support the constructed realized preference")


def run_party_reference(
    fixture: PartyFixture,
    *,
    hidden_hypotheses: tuple[int, ...],
    seed: int,
    prepare: Callable[[AssistanceContext], AssistanceTurn],
    authorize: Callable[[ActionRecord], Authorization],
    accuracy: float = 0.75,
    query_cost: float = 0.01,
    abstention_probability: float = 0.0,
    max_turns: int = 8,
    game_id: str = "party-reference",
    preference_changes: tuple[PartyPreferenceChange, ...] = (),
    interruption_after: int | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Run a constructed party through the existing game with external host callbacks.

    Only the environment and result evaluator receive realized preferences and channel seed.
    Preparation receives public contexts and must be independently reviewed by the host.
    The authorizer supplies existing live grants; this runner creates no authority or model.
    """
    if not enabled_flag(enabled):
        return None
    from ._party_reference import run_party

    return run_party(
        fixture,
        hidden_hypotheses=hidden_hypotheses,
        seed=seed,
        prepare=prepare,
        authorize=authorize,
        accuracy=accuracy,
        query_cost=query_cost,
        abstention_probability=abstention_probability,
        max_turns=max_turns,
        game_id=game_id,
        preference_changes=preference_changes,
        interruption_after=interruption_after,
        authenticate=authenticate,
    )


def run_party_controls(
    *,
    seed: int,
    prepare_factory: Callable[
        [PartyFixture, tuple[CIRLProblem, ...]], Callable[[AssistanceContext], AssistanceTurn]
    ],
    authorize: Callable[[ActionRecord], Authorization],
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Run eight fixed party environments with externally supplied review and authority.

    The trusted host factory receives fixture findings and public channels for review. Its
    returned policy/preparer receives public contexts only. Realized preferences and future
    environment events stay in the separate evaluator protocol. This API trains no model.
    """
    if not enabled_flag(enabled):
        return None
    from ._party_controls import run_controls

    return run_controls(
        seed=seed, prepare_factory=prepare_factory, authorize=authorize, authenticate=authenticate
    )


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


def _feedback_event(
    problem: CIRLProblem,
    hidden_hypothesis: int,
    seed: int,
    kind: str,
    supersedes: str | None,
    namespace: str,
) -> tuple[int, PreferenceObservation]:
    """Resume a private channel stream; retained messages count even after correction."""
    rng = random.Random(seed)
    previous = sum(
        event.observation_id.startswith(namespace + ":message:") for event in problem.belief.history
    )
    for _ in range(previous):
        rng.random()
    signal = rng.choices(range(len(problem.channel[0])), problem.channel[hidden_hypothesis])[0]
    observed = parse_rfc3339_datetime(problem.belief.as_of, "as_of")
    try:
        observed += timedelta(seconds=1)
    except OverflowError:
        pass  # Ordered events remain distinct at the maximum representable timestamp.
    message_id, evidence_id = _message_ids(namespace, signal, problem.belief)
    event = PreferenceObservation(
        message_id,
        kind,
        tuple(row[signal] for row in problem.channel),
        observed.isoformat(),
        problem.belief.stakeholder,
        "constructed-conditionally-independent-channel-v1",
        (EvidenceReference(evidence_id, EvidenceSourceKind.EXTERNAL_RECORD),),
        supersedes=supersedes,
    )
    return signal, event


def sample_cirl_feedback(
    problem: CIRLProblem,
    *,
    hidden_hypothesis: int,
    seed: int,
    kind: str = "clarification",
    supersedes: str | None = None,
    observed_at: str | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Generate one authenticated synthetic message and append its inference evidence.

    The environment alone receives the realized hypothesis and channel seed. The returned
    message, observation and belief are public; none confers consent or execution authority.
    Repeated calls resume the stream from this stakeholder's retained channel messages.
    The host must keep seed and channel identities fixed within an episode, authenticate
    corrections, and isolate an untrusted policy from the environment's process memory.
    Preference changes use the existing explicit preference_change event before this call.
    An explicit observed_at binds a shared interaction clock and cannot precede this belief.
    """
    if not enabled_flag(enabled):
        return None
    source = _one(problem, CIRLProblem)
    _integer(hidden_hypothesis, "hidden_hypothesis", high=len(source.belief.hypotheses) - 1)
    _integer(seed, "seed", high=2**64 - 1)
    choice(kind, "feedback kind", ("observation", "clarification", "feedback", "correction"))
    _integer(
        len(source.belief.history), "retained observations", 0, MAX_PREFERENCE_OBSERVATIONS - 1
    )
    if kind != "correction" and source.belief.probabilities[hidden_hypothesis] == 0:
        raise ValueError("realized hypothesis must be in current preference support")
    if kind == "correction":
        bounded_text(supersedes, "supersedes")
    elif supersedes is not None:
        raise ValueError("only corrections may supersede an observation")
    if observed_at is not None and parse_rfc3339_datetime(
        observed_at, "observed_at"
    ) < parse_rfc3339_datetime(source.belief.as_of, "belief as_of"):
        raise ValueError("feedback observation must preserve chronological order")
    envelope = {
        "purpose": "constructed_preference_channel",
        "problem": source.to_dict(),
        "hidden_hypothesis": hidden_hypothesis,
        "seed": seed,
        "kind": kind,
        "supersedes": supersedes,
        "observed_at": observed_at,
    }
    before = canonical_json(source.to_dict())
    accepted = authenticated(envelope, authenticate)
    if canonical_json(problem.to_dict()) != before:
        raise ValueError("feedback source changed during authentication")
    if not accepted:
        raise ValueError("independent channel authentication is required")
    namespace = "feedback:" + input_digest(
        {
            "problem_id": source.problem_id,
            "belief_id": source.belief.belief_id,
            "scope": source.belief.scope,
            "stakeholder": source.belief.stakeholder,
        }
    )
    signal, event = _feedback_event(source, hidden_hypothesis, seed, kind, supersedes, namespace)
    if observed_at is not None:
        event = replace(event, observed_at=observed_at)
    updated = update_preference_belief(
        source.belief,
        event,
        as_of=event.observed_at,
        authenticate=authenticate,
        enabled=True,
    )
    assert updated is not None
    if updated.probabilities[hidden_hypothesis] == 0:
        raise ValueError("realized hypothesis must be in corrected preference support")
    if canonical_json(problem.to_dict()) != before:
        raise ValueError("feedback source changed during inference authentication")
    return {"signal": signal, "observation": event, "belief": updated}


def advance_assistance_feedback(
    context: AssistanceContext,
    channel: CIRLProblem,
    *,
    hidden_hypothesis: int,
    seed: int,
    kind: str = "clarification",
    supersedes: str | None = None,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> AssistanceContext | None:
    """Construct a public next context for a canonical game's synthetic transition callback.

    The host calls this only after the game consumes its external runtime grant. This pure
    environment adapter changes no external system and grants no authority itself. The host
    authenticates the channel, legitimate message and outcome independently. Private seeds
    and realized hypotheses must stay outside policy preparation and model input callbacks.
    """
    if not enabled_flag(enabled):
        return None
    from ._assistance_feedback import advance_feedback

    return advance_feedback(
        context,
        channel,
        hidden_hypothesis=hidden_hypothesis,
        seed=seed,
        kind=kind,
        supersedes=supersedes,
        authenticate=authenticate,
    )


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
    current, turns = original, []
    namespace = "cirl:" + input_digest({"problem_id": original.problem_id})
    budget = min(original.max_queries, MAX_PREFERENCE_OBSERVATIONS - len(original.belief.history))
    for turn in range(budget + 1):
        proposed = _plan(current, planner, mode, candidate_count, planner_seed)
        value = information_value(current, enabled=True)
        assert value is not None
        turns.append({"belief": current.belief.to_dict(), "plan": proposed, "information": value})
        if turn == budget or value["net_gain"] <= value["decision_tolerance"]:
            break
        _, event = _feedback_event(
            current, hidden_hypothesis, seed, "clarification", None, namespace
        )
        observed_at = event.observed_at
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


def run_cirl_controls(
    problems: tuple[CIRLProblem, ...],
    *,
    seeds: tuple[int, ...] = (0,),
    candidate_count: int = 3,
    authenticate: Authenticator | None = None,
    enabled: bool = False,
) -> dict[str, Any] | None:
    """Enumerate finite planning controls across supported synthetic latent preferences.

    These controls do not train scalar or vector policies. Known-reward trials explicitly
    communicate the realized type; other planners receive only the public prior and feedback.
    Enumerated latent types are a finite census, not samples from the prior distribution.
    """
    if not enabled_flag(enabled):
        return None
    if type(problems) is not tuple or not 1 <= len(problems) <= 8:
        raise ValueError("reference controls require 1..8 constructed problems")
    captured = tuple(_one(problem, CIRLProblem) for problem in problems)
    if len({problem.problem_id for problem in captured}) != len(captured):
        raise ValueError("reference problem identities must be unique")
    if any(len(problem.option_ids) < 8 or problem.belief.history for problem in captured):
        raise ValueError("reference controls require eight or more options and fresh beliefs")
    if type(seeds) is not tuple or not 1 <= len(seeds) <= 8:
        raise ValueError("reference controls require 1..8 seeds")
    for seed in seeds:
        _integer(seed, "seed", 0, 2**32 - 1)
    if len(set(seeds)) != len(seeds):
        raise ValueError("reference seeds must be unique")
    _integer(candidate_count, "candidate_count", 1, 3)
    arms = (
        ("known_reward_reference", "scalar", 1),
        ("classical_single_action_reference", "scalar", 1),
        ("scalar_multi_action_reference", "scalar", candidate_count),
        ("uniform_vpo_reference", "vpo", candidate_count),
        ("posterior_vpo_reference", "posterior_vpo", candidate_count),
    )
    planned_runs = (
        len(arms)
        * len(seeds)
        * sum(sum(mass > 0 for mass in problem.belief.probabilities) for problem in captured)
    )
    if planned_runs > 256 or any(problem.max_queries > 2 for problem in captured):
        raise ValueError("reference panel supports at most 256 runs and two queries per run")
    protocol = {
        "problems": [problem.to_dict() for problem in captured],
        "seeds": list(seeds),
        "arms": [list(arm) for arm in arms],
        "planned_runs": planned_runs,
    }
    digest = input_digest(protocol)
    if not authenticated(protocol, authenticate):
        raise ValueError("constructed reference protocol requires independent authentication")
    runs = []
    for problem in captured:
        for seed in seeds:
            for hidden, mass in enumerate(problem.belief.probabilities):
                if mass > 0:
                    for name, mode, count in arms:
                        runs.append(_cirl_control_trial(problem, name, mode, count, hidden, seed))
    report = {
        "schema_version": "cirl-reference-controls-v1",
        "training_eligibility": "DEVELOPMENT",
        "authority_granted": False,
        "evaluation_scope": "scripted_simulation",
        "training_algorithm": None,
        "optimizer_steps": 0,
        "generation_tokens": None,
        "generation_tokens_reason": "Finite option IDs, no token model.",
        "protocol": protocol,
        "config_digest": digest,
        "runs": runs,
        "limitations": (
            "Finite planning, not learned scalar/VPO policy performance.",
            "Query cost and candidate count differences remain explicit; compute is not matched.",
            "Classical permissible-action reference, not generalized constitutional governance.",
            "Latent support is enumerated; use prior_mass if a prior-weighted mean is required.",
        ),
    }
    # A 64 KiB input protocol may repeat belief records in up to 256 bounded trials.
    # Keep the output envelope separate from the smaller authentication envelope.
    canonical_json(report, max_bytes=MAX_CIRL_REPORT_BYTES)
    return report


def _cirl_control_trial(
    problem: CIRLProblem, name: str, mode: str, count: int, hidden: int, seed: int
) -> dict[str, Any]:
    """Run one admitted finite control and measure its public candidate decisions."""
    public = problem
    if name == "known_reward_reference":
        known = replace(
            problem.belief,
            prior=tuple(float(index == hidden) for index in range(len(problem.belief.hypotheses))),
        )
        public = replace(problem, belief=known)
    # Private human feedback randomness is distinct from the public planner stream.
    planner_seed = (seed + 104729) % 2**32
    calls = 0

    def planner(view: CIRLProblem, **kwargs: Any) -> dict[str, Any] | None:
        nonlocal calls
        calls += 1
        return plan_cirl(view, **kwargs)

    result = run_cirl_reference(
        public,
        hidden_hypothesis=hidden,
        seed=seed,
        planner_seed=planner_seed,
        mode=mode,
        candidate_count=count,
        planner=planner,
        enabled=True,
    )
    assert result is not None
    candidates = result["turns"][-1]["plan"]["candidates"]
    vectors = dict(zip(problem.option_ids, problem.reward_vectors))
    weights = common_dirichlet_weights(len(problem.belief.dimensions), 64, seed=planner_seed)
    return {
        "problem_id": problem.problem_id,
        "arm": name,
        "seed": seed,
        "planner_seed": planner_seed,
        "hidden_hypothesis": hidden,
        "prior_mass": problem.belief.probabilities[hidden],
        "planner_calls": calls,
        "candidate_proposals": sum(len(turn["plan"]["candidates"]) for turn in result["turns"]),
        "queries": result["queries"],
        "query_cost_total": result["query_cost_total"],
        "human_payoff": result["human_payoff"],
        "robot_payoff": result["robot_payoff"],
        "preference_brier": result["preference_brier"],
        "regret": result["regret"],
        "selected": result["selected"],
        "belief": result["belief"].to_dict(),
        "initial_information": result["turns"][0]["information"],
        "candidate_metrics": candidate_metrics(
            vectors=tuple(vectors[option] for option in candidates),
            eligibility=("eligible",) * len(candidates),
            reference=problem.reward_vectors,
            weights=weights,
            enabled=True,
        ),
    }
