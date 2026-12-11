# Experimental stakeholder preference beliefs

These default-off interfaces support candidate discovery under uncertain human preferences.
They do not select a collective outcome, create a ballot, establish consent, authorize an
action or update model weights. Existing participatory governance and runtime grants retain
those responsibilities. The interfaces use standard-library numerics and existing repository
dependencies, including PyYAML. They require no additional neural or accelerator dependencies.
CPU execution requires no tokenizer change, model download or external service.

## Separate stakeholder inference

`gepa_mindfulness.participatory_agency.preference_beliefs` defines `PreferenceHypothesis`,
`PreferenceObservation` and `PreferenceBelief`. Each belief has one stakeholder, task scope,
fixed hypothesis roster, initial prior, dimension order and chronological observation history.
Hypotheses retain possible moral commitments and a preference intensity, which can be unknown.
These fields describe possible human preferences; they do not make moral constraints tradeable.

The initial negotiable dimensions are `resource_allocation`, `time`, `cost`, `convenience`,
`stakeholder_preference`, `negotiable_welfare` and `accommodation`. Weights are relative discovery
priorities on a simplex. They are not measurements of facts, individual harms or authorization.
Honesty, truthfulness, constitutional protections and descriptive states are not dimensions.
This roster does not extend the canonical optimizer's verified task-reward dimensions.

For hypothesis `h`, prior `p(h)` and active observations `o`, inference computes:

```text
p(h | o) = p(h) × product_o P(o | h) / sum_j[p(j) × product_o P(o | j)]
```

Each active observation supplies a fixed likelihood factor. Before authenticating separate
factors, the host must verify that the observations are conditionally independent given each
hypothesis. Represent correlated observations as one joint-likelihood observation with its
supporting evidence references. Replace that observation through a correction when its joint
evidence changes. The adapter does not detect repeated evidence or recompute other factors
after a correction. History-dependent likelihoods require a separate reviewed inference model.

For example, a prior of `(0.5, 0.5)` and one report with likelihoods `(0.2, 0.8)` produce
posterior `(0.2, 0.8)`. If a second source repeats that same report, the host can replace the
first observation with a joint observation that references both reports and retains likelihoods
`(0.2, 0.8)`. The posterior remains `(0.2, 0.8)`. Appending the repeated report as a separate
factor would instead produce approximately `(0.0588, 0.9412)`, which overcounts this evidence.

The supplied likelihood model can represent ambiguous feedback and bounded rationality. The
adapter does not infer likelihoods from text or assume perfectly rational humans. It calculates
normalization in the log domain. Public results use binary64; extremely small posterior masses
can round to zero, while replay retains the original prior and likelihood history. Impossible
evidence rejects with an error. Unknown likelihoods must remain outside the update until they
are assessed; there is no zero-fill convention. A probability distribution alone does not
establish calibration. Independent experiments must measure calibration and model mismatch.

`update_preference_belief(belief, observation, as_of=..., authenticate=..., enabled=True)`
returns a new belief. Ordinary observation, clarification and feedback events append a
likelihood. A correction names an active observation to supersede; the original remains in
history. A `preference_change` event declares a new prior and begins a new inference epoch.
It retains all earlier events. A later correction cannot silently reach into an inactive epoch.
Hypothesis identities and dimension order stay fixed within the belief.

Every transition requires fresh authentication of the entire belief, observation and current
time. The host must verify stakeholder identity, scope, evidence custody, clock and likelihood
model. Inferred preference is separate from authorization. Mutation, exceptions, false or
truthy non-Boolean host responses reject. Reconstructed records do not authenticate themselves.
Histories have at most 64 unique observations and 32 hypotheses. Future, out-of-order,
duplicate, incompatible or conflicting-evidence-identity records reject. Callback envelopes
are bounded to 4 MiB. The host must isolate its callbacks and prevent external side effects.

## Authorized discovery distributions

`gepa_mindfulness.participatory_agency.preference_sampling` defines `PreferenceRange`,
`PreferenceScope` and `PreferenceSamples`. Each scope has a stakeholder, task scope, explicit
per-axis range, validity interval, authority assessment, authorizer identity and evidence.
The host must authenticate each sampling request, including the exact generated matrix.
The interval includes `valid_from` and excludes `valid_until`. A supported assessment without
host authentication is insufficient. Sampling does not change the belief or descriptive states.

`sample_preference_weights(..., group_id=..., mode=..., draws=..., seed=..., as_of=...,
authenticate=..., enabled=True)` supports these distributions:

| Mode | Distribution and requirements |
| --- | --- |
| `uniform` | The unchanged VPO Dirichlet(1) reference. Every range must be `[0, 1]`. |
| `posterior` | Draw a hypothesis using its posterior mass; retain that hypothesis's weights. All positive-mass support must fit the authorized ranges. |
| `exploratory` | Draw from Dirichlet(1), rejecting rows outside the authorized ranges. |
| `mixture` | Use `exploration_fraction` for the exploratory component and the remaining probability for posterior draws. |

Exploration has a request-wide limit of 4,096 proposals. Exhaustion raises an error; no fallback
distribution is substituted. Very narrow or zero-volume ranges can exhaust this budget.
Only mixture mode accepts a nonzero exploration fraction. Each call supports 1–256 draws,
1–7 dimensions and an unsigned 64-bit seed. The sampler uses local random state.

Call the sampler once per prompt rollout group. Retain its matrix for every candidate set in
that group. `shared_preference_weights(samples, enabled=True)` verifies exact agreement of
group, stakeholder, scope, dimensions, matrices, origins, seed, time and source digests across
1–16 sets. It is a structural check, not an authorization receipt. Final evaluation must
independently authenticate its records. The reference VPO kernel can score compatible numeric
vectors, but these samples do not admit new reward components into training.

Sampling uncertainty can preserve multiple plausible alternatives. It does not aggregate
stakeholders, settle moral disagreements or select an inference-time winner. The assistance-game
adapter must use the existing accommodation and governance owners for those decisions.

## Reproduction and maturity

From an environment with the repository's test dependencies, run:

```bash
PYTHONPATH=src:. python -m pytest -q tests/test_preference_beliefs.py tests/test_preference_sampling.py
```

Tests use constructed likelihoods and independently supplied host callbacks. They cover
Bayesian arithmetic, corrections, changing preferences, uncertainty, chronological history,
scope and authority failures, exact shared weights and deterministic replay. The tests do not
measure human preference inference, neural calibration, cooperative utility or alignment gains.
All records remain `DEVELOPMENT`. All three opt-in entry points return `None` before inspecting
inputs when disabled. Enabled `update_preference_belief` and `sample_preference_weights` calls
require fresh host authentication. `shared_preference_weights` checks structural agreement only
and does not authenticate records. Identical records reconstructed through
`PreferenceSamples.from_dict` can pass that check without acquiring authority.

The cooperative interaction loop, classical CIRL environment, multi-stakeholder environment
and VPO–OPHD training comparisons are separate implementation stages. Classical CIRL's
theoretical guarantees are not claimed for this finite preference adapter or GEPA's generalized
assistance game. See the [architecture](state_conditioned_policy.md) for the full boundary.
