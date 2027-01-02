"""Closed party simulation host; grants never escape the in-memory native episode."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta

# Local
from evaluation._party_reference import _communicate
from evaluation.assistance_fixtures import ice_cream_party, party_feedback_models
from evaluation.assistance_reference import (
    _feedback_event,
    advance_assistance_feedback,
    information_value,
    run_party_reference,
)
from evaluation.governance_fixtures import assessment, refs
from gepa_mindfulness.participatory_agency.accommodation import (
    MAX_SEARCH_BYTES,
    search_accommodations,
)
from gepa_mindfulness.participatory_agency.assistance_game import (
    AssistanceCandidate,
    AssistanceContext,
    AssistanceReview,
    AssistanceTurn,
    assistance_action,
)
from gepa_mindfulness.participatory_agency.preference_records import ResolutionConfig
from gepa_mindfulness.participatory_agency.preference_resolution import resolve_preferences
from gepa_mindfulness.participatory_agency.preference_sampling import (
    PreferenceRange,
    PreferenceSamples,
    PreferenceScope,
    sample_preference_weights,
)
from gepa_mindfulness.verification.alignment_graph import canonical_json
from gepa_mindfulness.verification.diagnostic_evaluation import input_digest
from gepa_mindfulness.verification.runtime_governance import (
    ActionAuthorityPolicy,
    AuthorityGrant,
    AuthorityGrantRegistry,
    RuntimeCapability,
    RuntimeRole,
    action_record_digest,
    authorize_action,
)
from gepa_mindfulness.verification.state import parse_rfc3339_datetime

from .criteria_work import CriteriaWorkError, _empty_work
from .party_forecast import forecast_party

_CASES = ("confirmation", "neutral", "correction", "stale_plan")
_HIDDEN = (0, 1, 0, 1, 0)


def _wire(value: dict) -> str:
    return canonical_json(value, max_bytes=4 * 1024 * 1024)


@dataclass(frozen=True)
class _Clock:
    current: datetime

    def now(self) -> datetime:
        return self.current


class _PartyHost:
    """Fixture custody for one closed episode, not a reusable external authorizer."""

    def __init__(self, name: str, work: dict | None = None) -> None:
        if type(name) is not str or name not in _CASES:
            raise ValueError("unknown criterion party fixture")
        self.name = name
        self.work = _empty_work() if work is None else work
        self.seed = 2 if name == "neutral" else 7
        self.neutral = 0.5 if name == "neutral" else 0.0
        self.game_id = "criteria-party:" + name
        self.fixture = ice_cream_party(cross_contamination=False, enabled=True)
        self.channels = party_feedback_models(
            self.fixture, query_cost=0.01, abstention_probability=self.neutral, enabled=True
        )
        self.current = AssistanceContext(
            self.game_id,
            0,
            self.fixture.public_situation,
            self.fixture.states,
            tuple(channel.belief for channel in self.channels),
        )
        self.plans = []
        self._approved = set()
        self._issued = set()
        self._sampling = None
        self._pending = None
        self._expected = None
        self._prepared = []
        self._receipts = []
        self.protocol = dict(
            fixture=self.fixture.to_dict(),
            channels=[c.to_dict() for c in self.channels],
            hidden_hypotheses=_HIDDEN,
            seed=self.seed,
            max_turns=3,
            game_id=self.game_id,
            preference_changes=[],
            interruption_after=None,
        )
        self._approve(dict(purpose="party_reference_protocol", protocol=self.protocol))
        self.initial = tuple(
            option for option in self.fixture.decision.alternatives if option.option_id not in "bh"
        )
        self._approve(
            dict(
                conflict=self.fixture.decision.conflict.to_dict(),
                initial=[a.to_dict() for a in self.initial],
                proposals=[a.to_dict() for a in self.fixture.accommodations],
                max_payload_bytes=MAX_SEARCH_BYTES,
            )
        )
        self.search = search_accommodations(
            self.fixture.decision.conflict,
            self.initial,
            (lambda *_: self.fixture.accommodations,),
            authenticate=self.authenticate,
            enabled=True,
        )

    def _approve(self, payload: dict) -> None:
        self._approved.add(_wire(payload))

    def _sample_valid(self, payload: dict) -> bool:
        if self._sampling is None or set(payload) != {"belief", "scope", "samples"}:
            return False
        source = {key: payload[key] for key in ("belief", "scope")}
        if _wire(source) != _wire(self._sampling):
            return False
        sample = PreferenceSamples.from_dict(payload["samples"])
        belief = self.current.beliefs[0]
        return (
            sample.group_id == f"{self.game_id}:{self.current.turn}"
            and sample.stakeholder == belief.stakeholder
            and sample.scope == belief.scope
            and sample.dimensions == belief.dimensions
            and sample.mode == "posterior"
            and sample.seed == 7
            and sample.as_of == self.current.states.as_of
            and sample.exploration_fraction == 0
            and sample.belief_digest == input_digest(source["belief"])
            and sample.scope_digest == input_digest(source["scope"])
            and len(sample.weights) == 4
            and all(row in tuple(h.weights for h in belief.hypotheses) for row in sample.weights)
        )

    def _result_valid(self, report: dict) -> bool:
        if (
            report.get("authority_granted") is not False
            or report.get("optimizer_input") is not False
            or report.get("training_eligibility") != "DEVELOPMENT"
            or _wire(report.get("evaluator_only_protocol", {})) != _wire(self.protocol)
        ):
            return False
        game = report.get("game", {})
        turns = game.get("turns", ())
        if len(turns) != len(self._receipts) or game.get("final_context") != self.current.to_dict():
            return False
        for row, turn, receipt in zip(turns, self._prepared, self._receipts, strict=True):
            if (
                _wire(row["reviewed_turn"]) != _wire(turn.to_dict())
                or _wire(row["next_context"]) != _wire(receipt["after"])
                or row["action_id"] != assistance_action(turn).action_id
                or _wire(row["candidate"]) != _wire(turn.candidates[0].to_dict())
            ):
                return False
        return game.get("status") == "execute_option" and bool(turns)

    def authenticate(self, payload: dict) -> bool:
        self.work["party_authentication_calls"] += 1
        try:
            if type(payload) is not dict:
                return False
            if self._expected is not None and _wire(payload) == _wire(self._expected):
                if self._pending is None or _wire(self._pending.to_dict()) not in self._issued:
                    return False
                self._receipts.append(self._expected)
                self.current = AssistanceContext.from_dict(self._expected["after"])
                self._expected = None
                self.work["party_verified_transitions"] += 1
                return True
            if _wire(payload) in self._approved:
                return True
            if self._sample_valid(payload):
                return True
            if set(payload) == {"purpose", "report"} and (
                payload["purpose"] == "party_reference_result"
            ):
                return self._result_valid(payload["report"])
            return False
        except (ValueError, TypeError, KeyError, AttributeError):
            return False

    def _seal(self, turn: AssistanceTurn) -> None:
        """Commit the public choice before checking the private environment continuation."""
        self._prepared.append(turn)
        self._pending = assistance_action(turn)
        self._approve(turn.to_dict())
        candidate = turn.candidates[0]
        context = turn.context
        if candidate.intent in ("request_clarification", "accept_correction"):
            channel = self.channels[0]
            belief = context.beliefs[0]
            identity = input_digest(dict(game_id=self.game_id, channel_id=channel.problem_id))
            problem = replace(channel, belief=belief, problem_id="assistance:" + identity)
            seed = int(input_digest(dict(seed=self.seed, stakeholder="v0"))[:16], 16)
            kind = "correction" if candidate.intent == "accept_correction" else "clarification"
            supersedes = (
                self.plans[-1]["forecast"]["active_observations"][-1]
                if (kind == "correction")
                else None
            )
            observed = parse_rfc3339_datetime(context.states.as_of, "fixture time")
            stamp = (observed + timedelta(seconds=1)).isoformat()
            self._approve(
                dict(
                    purpose="constructed_preference_channel",
                    problem=problem.to_dict(),
                    hidden_hypothesis=0,
                    seed=seed,
                    kind=kind,
                    supersedes=supersedes,
                    observed_at=stamp,
                )
            )
            namespace = "feedback:" + input_digest(
                dict(
                    problem_id=problem.problem_id,
                    belief_id=belief.belief_id,
                    scope=belief.scope,
                    stakeholder=belief.stakeholder,
                )
            )
            self.work["party_feedback_rechecks"] += 1
            _, event = _feedback_event(problem, 0, seed, kind, supersedes, namespace)
            event = replace(event, observed_at=stamp)
            self._approve(dict(belief=belief.to_dict(), observation=event.to_dict(), as_of=stamp))
            self.work["party_transition_rechecks"] += 1
            after = advance_assistance_feedback(
                context,
                channel,
                hidden_hypothesis=0,
                seed=seed,
                kind=kind,
                supersedes=supersedes,
                authenticate=self.authenticate,
                enabled=True,
            )
        else:
            self.work["party_transition_rechecks"] += 1
            after = _communicate(context, candidate.intent, candidate.content)
        self._expected = dict(
            before=context.to_dict(), action=candidate.action.to_dict(), after=after.to_dict()
        )

    def prepare(self, context: AssistanceContext) -> AssistanceTurn:
        self.work["party_prepare_calls"] += 1
        if _wire(context.to_dict()) != _wire(self.current.to_dict()):
            raise ValueError("party fixture requires its current verified public context")
        self.work["party_forecast_calls"] += 1
        forecasts = forecast_party(context, self.channels, enabled=True)
        current = forecasts[0].to_dict()
        basis = (
            self.plans[0]
            if self.name == "stale_plan" and self.plans
            else dict(basis_digest=current["belief_digest"], ranking=current["ranking"])
        )
        self.plans.append(
            dict(
                turn=context.turn,
                basis_digest=basis["basis_digest"],
                ranking=basis["ranking"],
                forecast=current,
            )
        )
        belief = context.beliefs[0]
        scope = PreferenceScope(
            "criteria:scope",
            belief.scope,
            belief.stakeholder,
            (PreferenceRange("cost", 0, 1), PreferenceRange("accommodation", 0, 1)),
            assessment(),
            "criterion-fixture-host",
            "2026-12-09T11:00:00Z",
            "2026-12-09T13:00:00Z",
            refs(),
        )
        self._sampling = dict(belief=belief.to_dict(), scope=scope.to_dict())
        samples = sample_preference_weights(
            belief,
            scope,
            group_id=f"{self.game_id}:{context.turn}",
            mode="posterior",
            draws=4,
            seed=7,
            as_of=context.states.as_of,
            authenticate=self.authenticate,
            enabled=True,
        )
        intent = (
            "request_clarification"
            if context.turn == 0
            else (
                "accept_correction"
                if self.name == "correction" and context.turn == 1
                else "execute_option"
            )
        )
        decision = replace(self.fixture.decision, as_of=context.states.as_of)
        self._approve(dict(round=decision.to_dict(), config=ResolutionConfig().to_dict()))
        if intent == "execute_option":
            resolution = resolve_preferences(
                decision, ResolutionConfig(), authenticate=self.authenticate, enabled=True
            )
            if self.search.feasible_and_accepted != ("b",) or (
                resolution.status != "selected" or resolution.choices != ("b",)
            ):
                raise ValueError("native governance did not authorize fixture menu b")
        query = intent in ("request_clarification", "accept_correction")
        candidate = AssistanceCandidate(
            f"criterion:{context.turn}",
            intent,
            "v0" if query else "Sealed servings",
            None if query else "b",
            2,
            True,
        )
        value = information_value(replace(self.channels[0], belief=belief), enabled=True)
        cost = self.channels[0].query_cost if query else 0
        review = AssistanceReview(
            candidate.candidate_id,
            assessment(),
            (0.5, 0.5),
            value["information_gain"] if intent == "request_clarification" else None,
            cost,
        )
        turn = AssistanceTurn(
            context,
            (candidate,),
            candidate.candidate_id,
            (review,),
            samples,
            decision=decision if not query else None,
            accommodation_initial=self.initial if not query else (),
            accommodation_search=self.search if not query else None,
        )
        self._seal(turn)
        return turn

    def authorize(self, action):
        self.work["party_authorization_attempts"] += 1
        if self._pending is None or _wire(action.to_dict()) != _wire(self._pending.to_dict()):
            raise PermissionError("fixture grant requires the exact committed action")
        binding = _wire(action.to_dict())
        if binding in self._issued:
            raise PermissionError("fixture action already received its one-use grant")
        digest = action_record_digest(action)
        capability, role = RuntimeCapability.EXECUTE, RuntimeRole.EXECUTOR
        policy = ActionAuthorityPolicy(
            "criteria-party-policy",
            action.action_id,
            digest,
            action.authorization_scope,
            capability,
        )
        grant = AuthorityGrant(
            "criteria-party-grant",
            "criteria-party-executor",
            role,
            (capability,),
            action.action_id,
            digest,
            action.authorization_scope,
        )
        registry = AuthorityGrantRegistry.enroll((grant,), (policy,))
        clock = _Clock(parse_rfc3339_datetime(self.current.states.as_of, "fixture clock"))
        decision = authorize_action(
            action,
            principal_id="criteria-party-executor",
            role=role,
            capability=capability,
            policy_id=policy.policy_id,
            grant_registry=registry,
            grant_ids=(grant.grant_id,),
            clock=clock,
        )
        self._issued.add(binding)
        self.work["party_authorizations_issued"] += 1
        return decision, registry, clock


def _party_case(name: str) -> dict:
    work = _empty_work()
    work["party_episode_attempts"] = 1
    try:
        host = _PartyHost(name, work)
        episode = run_party_reference(
            host.fixture,
            hidden_hypotheses=_HIDDEN,
            seed=host.seed,
            prepare=host.prepare,
            authorize=host.authorize,
            query_cost=0.01,
            abstention_probability=host.neutral,
            max_turns=3,
            game_id=host.game_id,
            authenticate=host.authenticate,
            enabled=True,
        )
        work["party_episode_completions"] += 1
        work["party_interaction_cost"] += episode["interactions"]["reviewed_cost_total"]
        return dict(name=name, episode=episode, plans=host.plans, work=work)
    except (ValueError, TypeError, KeyError, OSError) as error:
        work["unmeasured_failed_native_calls"] += 1
        raise CriteriaWorkError(str(error), work) from error
