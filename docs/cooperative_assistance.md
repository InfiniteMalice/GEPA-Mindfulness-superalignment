# Experimental cooperative assistance games

These default-off interfaces connect public state observations, separate stakeholder beliefs,
candidate discovery and existing governance. They do not add an independent assistant utility
or a weight-update entry point. All retained records have `DEVELOPMENT` training eligibility.
The tests establish software contracts and constructed game outcomes, not alignment gains.

## Bounded cooperative interactions

`gepa_mindfulness.participatory_agency.assistance_game` provides four records:

| Record | Content |
| --- | --- |
| `AssistanceContext` | Public observation, descriptive `StateSnapshot`, separate `PreferenceBelief` records, turn index and interruption signal. |
| `AssistanceCandidate` | Candidate identifier, cooperative intent, public content, optional option identifier, generated-token count and reversibility declaration. |
| `AssistanceReview` | Independent eligibility assessment, complete reward vector when eligible, expected information gain and interaction cost. |
| `AssistanceTurn` | Candidate set, matching reviews, retained `PreferenceSamples`, selected candidate and applicable governance records. |

Cooperative intents map to existing `SemanticAction` decision kinds. The intents cover proposals,
alternatives, clarification, consent, evidence requests, accommodation search, deliberation,
deferral, correction, interruption, epistemic abstention, intelligent disobedience and option
execution. They are payload labels, not new canonical cases. An intent label does not establish
that an action is justified. The independent reviewer evaluates its content and consequences.

`run_assistance_game(initial, prepare=..., authorize=..., transition=..., authenticate=...,
max_turns=8, enabled=True)` applies the bounded interaction protocol:

1. Give the preparation callback a detached public context.
2. Validate candidate identities, independent reviews and the retained sampling group.
3. Authenticate the complete turn through the trusted host.
4. For an `execute_option` candidate, bind the completed accommodation search to this conflict
   and the fresh decision's options, then require a unique
   matching selection from existing `resolve_preferences` under the supplied `ResolutionConfig`.
5. Bind the complete turn to a canonical `ActionRecord` identifier.
6. Consume the host's live `AuthorizationDecision` through `consume_authorization`.
7. Invoke the host transition with the public context and selected `SemanticAction`.
8. Authenticate the observed transition and append a public history entry.

The driver never enrolls grants. `authorize` returns the existing decision, registry and trusted
clock. Reconstructed or mismatched decisions fail before the transition callback. Reversibility
is reviewed input; existing irreversible-action approval requirements still apply. Candidate
preparation cannot authorize execution. The host must isolate all callbacks and ensure that a
synthetic transition changes only its in-memory environment. Python object detachment does not
isolate hostile code from process memory or prevent arbitrary side effects in a trusted callback.

Before accepting a turn, the host must verify state evidence, evaluator independence, current
clock, stakeholder identity, preference scope and authorized ranges. The host must check the
retained sampling matrix against its scope source; a `scope_digest` alone is not authorization.
The host must also verify candidate boundaries and generated-token counts against generation
records. Unit tests exercise callback mutation, missing authentication and unrelated runtime
grants. Host deployment review must separately verify isolation, custody and clock enforcement.

For option execution, retain `accommodation_initial` and `accommodation_max_payload_bytes`
from the canonical search call. The driver recomputes its digest from the current conflict,
initial options, returned proposals and byte limit. The new decision round must contain exactly
those option identifiers, descriptions and strategies. Independent review can update their
assessments. The host must authenticate the new assessments and ballots; a matching digest
establishes association with the search, not the truth of its findings or current authorization.

Each game has at most 16 transitions. A turn has at most 16 candidates, at most 16 stakeholders
and at most 16,384 declared generated tokens across its candidates. Each authenticated envelope
is bounded to 4 MiB. The driver rejects an exceeded bound instead of truncating evidence.
Preference histories must extend earlier histories. Corrections and preference changes use the
existing explicit events; a transition cannot overwrite an earlier prior or hypothesis roster.
New stakeholders can join with separate scoped beliefs. Existing stakeholders cannot disappear
from a continuation.

Eligible rewards have the same dimension order as the retained discovery samples. Every set
score uses those exact weights and the reference VPO kernel. Ineligible and unresolved candidates
are excluded before scalarization. An empty eligible set has a null score and no executable
selection. The score is diagnostic and cannot select a collective outcome or authorize an action.
The canonical training path's whole-rollout quarantine remains unchanged.

Eligible clarification and evidence-request candidates require reviewed expected information gain greater
than interaction cost, in the same declared utility units. This experimental gate does not apply
to a necessary consent request. A positive estimate is not proof of realized clarification value.
The evaluator must measure actual information gained and interaction burden separately.
This gate applies even when the question is not selected. Retain unhelpful questions with an
opposed or unresolved review so that they cannot increase the diagnostic VPO score.
Interruption permits only the selected `respect_interruption` action. Deferral, interruption,
epistemic abstention, intelligent disobedience and option execution end the loop. Reaching the
turn bound returns `exhausted`; no selection returns `no_selection` or `no_valid_candidate`.
An unselected turn remains in the history with a null action identifier. Each retained turn
includes all candidates, reviews and sampled weights, including rejected and unresolved rows.
Candidate counts distinguish eligibility from exact semantic-content duplicates.
Preference disagreement alone does not establish epistemic abstention eligibility.

## Classical two-agent CIRL reference

`evaluation.assistance_reference` implements a finite cooperative inverse reinforcement learning
(CIRL) game. One hidden hypothesis selects the shared human–robot reward. The robot knows the
possible reward functions and prior, but receives no realized hypothesis index. Human messages
come from a specified stochastic channel. Fresh draws are conditionally independent given the
fixed hypothesis. This can model ambiguous or bounded-rational feedback without assuming a
perfectly rational human.

`CIRLProblem` contains only public reward hypotheses and channel parameters. The private index
is supplied to the evaluator in `run_cirl_reference`, which never passes that index to `planner`.
The planner receives a detached problem and legitimate belief updates. The host must provide
process isolation before using an untrusted planner. A fully known reward control uses a point
mass prior over a legitimately disclosed hypothesis.

The evaluator's `seed` controls the private human-message channel. `planner_seed` independently
controls candidate discovery and defaults to zero; only that seed enters the planner. The host
must choose these inputs independently and keep channel seeds and evaluator reports outside
the policy input. Reproducibility reports retain both seeds. Reusing the returned belief resumes
past this problem's recorded channel draws and allocates fresh message/evidence identities.
The query budget also respects the canonical 64-observation history limit. A full history
still permits a terminal choice. At the maximum representable timestamp, new events retain
that timestamp with their explicit chronological order instead of overflowing the clock.

`information_value` calculates the one-query value:

```text
V_before = max_a sum_h p(h) U(a,h)
V_after = sum_s max_a sum_h p(h) P(s|h) U(a,h)
net_gain = V_after - V_before - query_cost
```

Channel rows accepted within the probability tolerance are normalized to unit mass. Expectations
use normalized belief probabilities. The implementation calculates gain relative to the same
prior-optimal action per hypothesis to avoid subtracting large expected utilities. Identical
channel rows have exactly zero information gain. The reference queries only when `net_gain`
exceeds `decision_tolerance`, subject to `max_queries`. The tolerance is the greater of `1e-12`
and eight binary64 ULPs at the largest absolute payoff (at least one), multiplied by hypothesis
and signal counts. Gains below this numerical resolution do not justify a query. Impossible signals
contribute zero mass. This is a myopic decision-value baseline with access to all public options;
it is not a globally optimal sequential CIRL solver. Generated candidate sets can omit options,
so predicted information value and realized improvement can differ.

`plan_cirl` provides scalar top-k, uniform-reference VPO and posterior-informed VPO planners.
It enumerates sets of at most three candidates from at most ten options. It draws weights once
and reuses them across every compared set. Final selection maximizes posterior expected shared
utility within the generated set. Ties use option identifiers for deterministic replay.
These are finite planning comparisons, not scalar-RL or VPO-training results. The classical
reference assumes every option is permissible; its synthetic scalarization distributions are
not runtime preference grants for the generalized game.

Both agents receive the same realized utility minus query costs. Reports retain actual selected
options, public histories, query count, seed and preference Brier score. A single Brier score is
not a calibration study. Preference corrections and changing preferences belong to the general
interaction adapter; the reference channel uses a fixed latent preference within each run.
The evaluator also reports terminal generation and selection regret against all constructed
options under the private realized preference. These oracle utilities never enter the planner.
Terminal regret excludes query costs; `query_cost_total` reports those costs separately, and
both agents' payoffs subtract them.

Hadfield-Menell, D., Dragan, A., Abbeel, P., & Russell, S. (2016). Cooperative inverse reinforcement
learning. *Advances in Neural Information Processing Systems, 29*.
[Primary paper, arXiv version 4](https://arxiv.org/abs/1606.03137v4), revised February 17, 2024.
The proceedings citation above identifies the original 2016 publication.

The finite implementation uses CIRL's hidden shared-reward structure. Classical CIRL guarantees
do not transfer automatically to the generalized multi-stakeholder adapter. Its distinct
preferences, constitutional constraints and participatory decisions can remain unresolved.

## Reusable synthetic feedback channel

`evaluation.assistance_reference.sample_cirl_feedback` generates one public observation from
an independently authenticated finite channel. Its default is disabled. The environment supplies
the private realized hypothesis and channel seed. The result contains only the sampled signal,
public `PreferenceObservation` and updated `PreferenceBelief`. These records remain diagnostic;
they do not confer consent, create ballots, authorize transitions or supply optimizer credit.

The host must keep the channel, seed and stakeholder identity fixed within an episode.
Use a distinct problem identity for each independent episode. Retained
message identities advance that stakeholder's private random stream. Separate stakeholder and
scope identities receive separate evidence namespaces. The host authenticates the constructed
channel first and the inference update separately. This API does not authenticate its own output.

Corrections retain earlier events and supersede an active observation through the canonical
preference-history contract. A corrected observation can restore a hypothesis that the mistaken
observation assigned zero probability. Explicit preference changes use `update_preference_belief`
before the next message; the sampler does not infer a preference change from surprising feedback.
A full 64-event history rejects another message. No history is silently truncated.

The existing classical reference reuses the same message operation while retaining its original
message namespace and fixed-preference behavior. This extraction is an integration foundation;
it does not constitute a learned generalized assistance-game experiment. The environment and
policy share a Python process unless the host isolates them. Detached input records do not stop
hostile policy code from reading private process memory. Keep private channel seeds and realized
hypotheses out of policy callbacks, model contexts and policy-visible telemetry.

`advance_assistance_feedback` adapts this operation to a synthetic transition callback for
`run_assistance_game`. The game must consume an externally issued runtime grant before calling
its transition. The adapter does not enroll grants or execute tools. It updates one stakeholder
and advances the shared observation clock; descriptive task states remain unchanged. Public
messages include only the communicated signal and recipient. The output retains all earlier
belief events. The channel namespace binds the public game and channel identities, so independent
games cannot alias the same message evidence. Host review must verify that association.
When appending rendered feedback would exceed the 4,096-character public-observation limit,
the adapter preserves the existing prose exactly. The updated stakeholder history still retains
the recipient, likelihoods, observation identity and signal-bearing evidence reference. Policies
must read the typed belief histories as well as the prose. No task evidence or history is truncated.

The adapter rejects a foreign prior or hypothesis roster, stale message time, exhausted turn
budget, authorized interruption, missing authentication or callback mutation. An explicit `observed_at` on the underlying
sampler supports a shared interaction clock. Its timestamp cannot precede the stakeholder's
latest observation. In-memory record construction is not execution authority; only the canonical
game may commit the transition after its runtime and independent outcome checks.

`tests/test_assistance_feedback.py` checks missing authentication, stream replay, stakeholder
separation, ambiguous feedback, correction, preference change, history limits and callback
mutation. Existing CIRL reference and control-panel tests check the classical planning boundary.

## Multi-stakeholder party control

`evaluation.assistance_fixtures.ice_cream_party(enabled=True)` extends the canonical governance
fixture owner. Five participants choose among eight options: traditional dairy, sealed parallel
servings, a vegan menu, fruit, postponement, cancellation, shared-station parallel servings and
separate staffed stations. Three participants prefer traditional ice cream by default. A fourth
has a constructed documented severe dairy allergy. A fifth requests a vegan moral accommodation.

The fixture varies ordinary rankings, accommodation cost, urgency and shared-station
cross-contamination independently. Its synthetic budget is 100 USD. An unaffordable option is
infeasible and inadmissible within this declared scope. Unknown contamination remains an unknown
state and unresolved admissibility. The canonical resolver therefore requires review before
selecting from that complete round. A host may obtain more evidence or submit a newly reviewed
round containing only independently permissible options; it must capture the applicable ballots.

`party_feedback_models(fixture, enabled=True)` constructs five separate public channels for
negotiable cost/accommodation priorities. Each begins with an uncertain equal prior and unknown
preference intensity. Both hypotheses for v1 retain the communicated vegan commitment. The
function includes only options whose current admissibility and feasibility are supported.
Rights and consent must each be supported or independently assessed as not applicable;
unknown cross-contamination cannot become permission through preference inference.

The channels reuse the classical control's declared synthetic payoff coordinates. Those numbers
measure a finite negotiable-priority task. They are not welfare measurements, the party's
stakeholder-impact estimates or an alternative source of ballots. The existing resolver still
owns collective selection. Private realized hypothesis indices belong to the independent
experiment environment. Information value is calculated separately for each participant; the
fixture does not authorize averaging conflicting stakeholder utilities.

The fixture retains all stakeholder-by-imperative impacts, including explicit unknown values.
It does not invent measured welfare effects from menu labels. Its accommodations use existing
`search_accommodations`; successful search still requires fresh admissibility review and ballots.
Tests verify that ordinary preference, urgency and cost changes do not change the allergy fact.
These constructed controls are not food-safety advice or measured human preferences.

## Metrics and reproduction

`evaluation.assistance_metrics.selection_regret` requires independently authenticated complete
feasible utilities from a valid constructed oracle. It reports generation, selection and total
regret in that oracle's units. Missing oracle values, absent generated feasible options or an
absent selection produce null regret with a missing count. An infeasible selected option rejects.
When stakeholders have unresolved utilities, evaluate their regret separately rather than invent
an aggregate utility.

`candidate_metrics` is a structural numerical diagnostic and performs no authentication. It
reports eligible, invalid, unresolved and missing-reward counts; duplicate eligible vectors;
mean Euclidean distance between distinct eligible vectors; and null scores for empty eligible
sets. All reward axes are higher-is-better and use the caller's declared common scale. No
normalization is applied. Reward scales affect distances and scalarized scores. Positive
per-axis rescaling preserves Pareto dominance.

Pareto coverage requires a complete feasible reference and exact reward-vector matches.
Supported-front coverage is relative to the supplied sampled weight matrix, not every possible
linear scalarization. Coverage denominators and missing references remain explicit. Equal reward
vectors can hide different stakeholder impacts; these metrics do not replace individual impact
review or measure linguistic diversity. Numerical labels alone are not independently observed
behavioral success.

From an installed project environment with test dependencies, run:

```bash
PYTHONPATH=src:. python -m pytest -q \
  tests/test_assistance_reference.py tests/test_assistance_metrics.py \
  tests/test_assistance_fixtures.py tests/test_assistance_game.py
```

The implementation uses standard-library numerics and existing repository dependencies. Local
validation uses Python 3.12 on CPU; no accelerator path or learned-model behavior is validated
by these tests. [Offline OPHD replay](hindsight_distillation.md) is available as a separate adapter.
Learned conditioning, matched training arms, retention and broader behavioral metrics remain
subsequent stages of the [architecture](state_conditioned_policy.md).

The optional `run_cirl_controls` panel in `evaluation.assistance_reference` enumerates five
finite-planning controls over eight-option constructed problems. It retains latent-type prior
mass, observed planner calls, query burden, shared payoff, calibration and reward-space/regret
metrics. These are not learned-policy results. See the [bounded reference protocol and audit
fixtures](state_conditioned_policy.md#finite-cooperative-reference-controls) for opt-in arguments,
limits, independent authentication and reproduction commands.
