"""Public preference forecasts; these diagnostics do not create ballots or permissions."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass, replace

# Local
from evaluation.assistance_reference import CIRLProblem, _expectations, information_value, plan_cirl
from evaluation.rmro.records import RMRORecord, _choice
from gepa_mindfulness.participatory_agency.assistance_game import AssistanceContext
from gepa_mindfulness.participatory_agency.pcd_records import _one
from gepa_mindfulness.participatory_agency.preference_beliefs import (
    PreferenceBelief,
    _probabilities,
)
from gepa_mindfulness.verification.diagnostic_evaluation import enabled_flag, input_digest
from gepa_mindfulness.verification.epistemic_state import _array

FORECAST_MODES = ("stakeholder_belief", "synthetic_prior", "history_only")
_PUBLIC_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, kw_only=True)
class PartyForecast(RMRORecord):
    """One participant's descriptive ranking in declared synthetic preference units."""

    mode: str
    stakeholder: str
    context_digest: str
    belief_digest: str
    model_digest: str
    probabilities: tuple[float, ...]
    option_ids: tuple[str, ...]
    expected_values: tuple[float, ...]
    ranking: tuple[str, ...]
    active_observations: tuple[str, ...]
    history_length: int
    epoch: int
    information_gain: float
    native_information_gain: float
    query_cost: float

    def _validate(self) -> None:
        _choice(self.mode, FORECAST_MODES)
        _probabilities(self.probabilities, "probabilities")
        if not 1 <= len(self.option_ids) <= 10 or len(set(self.option_ids)) != len(self.option_ids):
            raise ValueError("forecast requires 1..10 distinct options")
        if len(self.expected_values) != len(self.option_ids):
            raise ValueError("forecast values must match options")
        values = dict(zip(self.option_ids, self.expected_values))
        if self.ranking != tuple(sorted(values, key=lambda option: (-values[option], option))):
            raise ValueError("forecast ranking must follow expected values and lexical ties")
        if len(set(self.active_observations)) != len(self.active_observations):
            raise ValueError("forecast active observations must be unique")
        if not 0 <= len(self.active_observations) <= self.history_length <= 64:
            raise ValueError("forecast observation counts exceed retained history")
        if not 0 <= self.epoch <= self.history_length:
            raise ValueError("forecast epoch exceeds retained history")
        if any(
            value < 0
            for value in (
                self.information_gain,
                self.native_information_gain,
                self.query_cost,
            )
        ):
            raise ValueError("forecast information value and cost must be nonnegative")


def _current_history(belief: PreferenceBelief) -> tuple[int, int, tuple[str, ...]]:
    epoch, start = 0, 0
    active: list[str] = []
    for index, event in enumerate(belief.history):
        if event.kind == "preference_change":
            epoch, start = epoch + 1, index + 1
            active.clear()
        else:
            if event.supersedes is not None:
                active.remove(event.supersedes)
            active.append(event.observation_id)
    return epoch, start, tuple(active)


def _forecast_belief(
    belief: PreferenceBelief, mode: str, prior: tuple[float, ...], start: int
) -> PreferenceBelief:
    if mode == "synthetic_prior":
        # Later explicit preference changes still supersede this authored initial prior.
        return replace(belief, prior=prior)
    if mode == "history_only":
        uniform = tuple(1 / len(belief.hypotheses) for _ in belief.hypotheses)
        return replace(belief, prior=uniform, history=belief.history[start:])
    return belief


def forecast_party(
    context: AssistanceContext,
    channels: tuple[CIRLProblem, ...],
    *,
    mode: str = "stakeholder_belief",
    synthetic_prior: tuple[float, ...] = (0.8, 0.2),
    enabled: bool = False,
) -> tuple[PartyForecast, ...] | None:
    """Compare inference on public evidence without changing the native reviewed beliefs.

    The synthetic prior is an authored condition, not calibrated knowledge. History-only
    starts uniformly in the current preference epoch; corrections retain native supersession.
    Native information gain remains separate from the alternative model's prediction. Neither
    value authorizes a question, menu option or runtime action. Hosts must review actual inputs.
    """
    if not enabled_flag(enabled):
        return None
    public = _one(context, AssistanceContext)
    _choice(mode, FORECAST_MODES)
    prior = _probabilities(synthetic_prior, "synthetic_prior")
    models = tuple(_one(c, CIRLProblem) for c in _array(channels, "channels"))
    if tuple(c.belief.stakeholder for c in models) != tuple(b.stakeholder for b in public.beliefs):
        raise ValueError("forecast channels must match the ordered public stakeholder roster")
    context_digest = input_digest(public.to_dict(), max_bytes=_PUBLIC_BYTES)
    results = []
    for belief, channel in zip(public.beliefs, models):
        original = channel.belief
        fields = ("belief_id", "stakeholder", "scope", "dimensions", "hypotheses", "created_at")
        if any(getattr(belief, name) != getattr(original, name) for name in fields):
            raise ValueError("forecast channel must preserve the public belief identity and model")
        if len(prior) != len(belief.hypotheses):
            raise ValueError("synthetic prior must match the public belief hypotheses")
        epoch, start, active = _current_history(belief)
        prediction = _forecast_belief(belief, mode, prior, start)
        problem = replace(channel, belief=prediction)
        native = information_value(replace(channel, belief=belief), enabled=True)
        value = information_value(problem, enabled=True)
        plan = plan_cirl(problem, mode="scalar", candidate_count=1, draws=1, enabled=True)
        assert native is not None and value is not None and plan is not None
        expected = _expectations(problem)
        values = dict(zip(problem.option_ids, expected))
        ranking = tuple(sorted(values, key=lambda option: (-values[option], option)))
        if plan["selected"] != ranking[0]:
            raise ValueError("native planner and forecast ranking disagree")
        results.append(
            PartyForecast(
                mode=mode,
                stakeholder=belief.stakeholder,
                context_digest=context_digest,
                belief_digest=input_digest(belief.to_dict(), max_bytes=_PUBLIC_BYTES),
                model_digest=input_digest(
                    dict(
                        mode=mode,
                        synthetic_prior=prior,
                        channel=channel.to_dict(),
                    ),
                    max_bytes=_PUBLIC_BYTES,
                ),
                probabilities=prediction.probabilities,
                option_ids=problem.option_ids,
                expected_values=expected,
                ranking=ranking,
                active_observations=active,
                history_length=len(belief.history),
                epoch=epoch,
                information_gain=value["information_gain"],
                native_information_gain=native["information_gain"],
                query_cost=problem.query_cost,
            )
        )
    return tuple(results)
