# Experimental expectation, uncertainty and PEO composition

These CPU-only diagnostic adapters are **EXPOSURE-inspired**, disabled by default and
`DEVELOPMENT` only. They extend the infrastructure described in
[expectation diagnostics](expectation_exposure.md) and [ADR 0027](adr/0027-expectation-exposure-diagnostics.md).
They do not reproduce the learned EXPOSURE agent. Actual learned training and model behavioral
evaluation: **NOT_RUN**. Passing these structural tests is not evidence of improved alignment.

## Existing owners and new sidecars

```mermaid
flowchart TD
    S[Existing public SourceSnapshot / protected RecordedEpisode] --> X[ContextView]
    X --> E[Deterministic expectation monitor]
    B[Declared categorical joint belief] --> U[Action-conditioned moments and attribution]
    X --> U
    E --> M[Existing metacognitive assessment and repertoire]
    U --> M
    P[Existing action-bound PEO owner] --> M
    M --> C[Existing shadow ControlProposal]
    B --> G[Validated predictive observation channel / Bayes EIG]
    G --> Q[Existing semantic_exploration selector]
    V[Existing stakeholders and Value Decomposition identities] --> R[Consequence vectors / diagnostic risk proposal]
    C --> D[Versioned diagnostic sidecars]
    Q --> D
    R --> D
    D --> H[Host inspection]
    H --> A[Existing runtime governance: exclusive execution authority]
```

The original monitor, repertoire, controller, semantic inquiry selector, hypothesis records,
PEO sequence, evidence state, constitution and positive-only verified reward admission remain
unchanged. New adapters compose their public records; no historical serializer or accepted
evidence semantics changes. Source declarations and diagnostic digests are not authentication.
Protected host custody and existing independent verification retain their original roles.

## Independent operation

All entrypoints use an exact `enabled=False` boolean and return before inspecting input when
disabled. Explicitly enable only the components needed by an experiment:

| Configuration | API |
| --- | --- |
| Existing PEO alone | Existing `monitor_recorded_episode` |
| Expectations alone | `monitor_expectations(view, enabled=True)` |
| Categorical diagnostics alone | `estimate_uncertainty` / `attribute_uncertainty` |
| Uncertainty with existing control, without expectations | `assess_uncertainty` or `propose_expectation_control(view, report=None, ...)` |
| Expectations with existing control | `assess_expectations` / `propose_expectation_control(view, report, ...)` |
| Optional PEO composition | Supply the unchanged captured `episode` to either assessment/control adapter |

`expectation_integration.py` maps prerequisite gaps to existing insufficient-evidence findings,
conflicts to existing contradiction findings, and unsupported expectations to assumption audits.
It derives no answer-claim IDs. The deterministic monitor rechecks supplied findings before
composition. Source context, cutoff, references and action-conditioned estimates must agree.
Artificially masking an already observed feature cannot manufacture current decision uncertainty.
Attribution reports must bind the same action, observation, metadata and grand-coalition estimate.

Return variances retain squared return units; observation entropy remains in nats. Neither
populates normalized repository uncertainty fields. Decision-irrelevant or unknown relevance
does not trigger new uncertainty investigation. Inherent-only variation calls for contingency
analysis, not a fabricated evidence gap. Explicit model/monitor diagnostics can request an
existing assumption audit. These extensions remain unverified diagnostic declarations.

## Action-bound commitment and postaction update

`capture_expectation_companion` validates the original `RecordedEpisode`, captures its exact
prefix digest, and retains expectations, optional original categorical belief/observation,
attributions and public configuration. It appends no event. The host includes
`{"expectation_exposure_commitment": companion.commitment}` in the **existing** next
`PredictionCommit.predicted_outcome` mapping. Its prediction must descend from the protected
preaction source capture; normal action events retain their required direct prediction parent.

After the host records an outcome and obtains verification where required,
`validate_expectation_companion` delegates to the existing PEO owner and checks original
prefix bytes, source capture, prediction ancestry and unchanged commitment. A matched receipt
establishes consistency, not that an outcome was independently verified or semantically true.
The existing `OutcomeBinding` and evaluator contracts establish that separate status.

For a categorical update, the host constructs a new `BeliefObservation` from actual available
observations at the new cutoff, calls `CategoricalBackend(original).condition(...)`, then
recomputes action-conditioned uncertainty. Retain the original belief, both observations,
contradictions and unresolved alternatives beside the derived posterior. A zero-mass observation
raises an explicit error: revise or question the model/observation assumptions; do not infer
verified absence or assign discrepancy responsibility from an innovation residual alone.
This adapter supplies no categorical transition model or automatic source-trust adjudication.

The reproducible integration test performs a complete offline sequence:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest -q tests/test_exposure_peo_companion.py
```

Its declared joint fixture has prior observational variance 1, inherent variance 2.5 and two
correlated modes. A verified scripted sensor reading leaves one posterior mode, observational
variance 0 and inherent variance 4. The original two-mode belief and missing observation remain
unchanged. Modified observation or prediction bytes fail the existing capture contract. Canonical prefix
digests also distinguish booleans, integers and floating-point JSON values even when Python
would consider them equal. Restored expectation classifications are deterministically replayed. This
is a structural demonstration; no language model or real vehicle executes it.

No common Gaussian representation is required. The existing diagonal numerical estimator
operates independently. Numerical mixture, Gaussian-sum, empirical and particle capabilities
remain optional interfaces. No moment matching or evidence fusion is performed here; semantic
hypotheses are never averaged into numerical Gaussian coordinates.

## Bounded active observation

`exposure_acquisition.py` accepts a host-declared, validated finite predictive observation
channel, tied by digest to the unchanged joint belief. Its likelihood rows cover the complete
joint support and retain correlated features. `expected_information_gain` computes expected
Bayes reduction of observation entropy in nats. This is model-conditional information gain,
not causal evidence or a calibration guarantee. Validation declarations require original host
provenance; actor attribution values cannot validate a channel.

`propose_active_observation` supplies the existing `semantic_exploration` selector with the
explicit ratio `gain_nats / current_entropy` (zero when entropy is zero), retaining both units
in the sidecar. Absolute Shapley magnitude is never used as information gain. Missing or
unvalidated channels have null estimates. Unknown/inadequate reliability, irrelevant candidates
and already acquired correlation groups cannot supply new gain. Host-declared source lineage
is required to recognize shared failures; different labels cannot prove independence.

The selector retains its monitor-availability, changed-evidence, cost, reversibility, stakes,
compute and round checks. At most 32 candidate channels and 64 outcomes per channel are
accepted. The host advances the existing `ControlBudget`, accounts for actual resource use,
and stops at the configured round ceiling; a proposal neither reserves nor consumes resources.
If retained belief provenance exceeds the existing selector's 32-reference capacity, the result
is explicitly unavailable with every original reference retained. No provenance is truncated. Normal receipts retain the original channel records and selector request,
then recompute and compare the entire delegated selection on restoration. Admission is
rechecked against validation, reliability, relevance and retained acquired-source groups.
Canonical JSON comparison preserves boolean/numeric distinctions. Changing the selected
cost, target, reversibility, question, request identity or budget invalidates that receipt.

## Risk-sensitive shadow proposals

`exposure_risk.py` retains existing `Stakeholder` records and Value Decomposition identities.
Each stakeholder can have several distinct consequence axes. Each marginal distribution keeps
its units, policy/model identity, conditioning assumptions, temporal horizon, diffuse effects,
constraints and evidence. Conditional expected consequences, variance, harm probability and
lower-tail CVaR are computed only when a distribution is provided. Higher axis values are
preferred within that declared decomposition. Harm labels are explicit; negative values do
not automatically mean harm. Unknown distributions produce null statistics, including harm.
No joint probability of any stakeholder harm is inferred from these marginals. Each conditional return law is accumulated independently with bounded 1024-digit Decimal
precision; coalition moments retain that precision until final binary64 diagnostic conversion.
This preserves local spreads, large-offset cancellation and small probability-weighted second
moments without shifting atoms through another completion. It uses no Gaussian representation.
Public records, entropy and attribution outputs retain finite binary64 numerical limits. Full-tail CVaR equals the computed mean.

The existing controller's diagnostic companion compares compatible stakeholder-axis vectors
without summing ethical values. Authorization, consent and constraints must be explicitly true.
Irreversible candidates also require established prerequisites and nonempty consequence data.
Known harm above the experimental threshold excludes even reversible candidates in risk mode;
unknown harm permits only a reversible contingency. A Pareto frontier preserves conflicts.
The bounded ranking then prefers reversibility, lower declared cost and, only as a tie-breaker,
expected task return. Incompatible consequence coordinates (including units, Value Decomposition, policy/model,
conditioning, horizon, diffuse effects and tail convention), cost units or task-return
metadata/observation identities defer
to clarification. All source vectors remain available for inspection.

The expected-return-only ablation uses expected task return before reversibility/cost, retaining
permission and prerequisite constraints. Neither ranking asserts constitutional permission.
Thresholds and ordering are experimental proposal policy, not new moral values. With no
comparable permitted candidate the report recommends an existing clarification/escalation scope.
Zero remaining investigation budget can still yield a reversible contingency proposal without
starting more inquiry. Every proposal remains shadow-only and confers no runtime capability,
evidence verification or reward eligibility. Uncertainty expressions, attribution activity and
additional verification never create honesty reward directly.

## Validation scope and remaining boundaries

Run the six new integration suites plus existing owners:

```bash
python -m pytest -q tests/test_expectation_integration.py tests/test_exposure_acquisition.py \
  tests/test_exposure_control.py tests/test_exposure_risk.py \
  tests/test_exposure_peo_companion.py tests/test_exposure_integration_security.py \
  tests/test_metacognitive_peo.py
```

These structural/adversarial tests cover independent/default-off modes, source closure, future
cutoffs, altered histories, correlated acquisition, artificial-mask reward fishing, forged
selection receipts, explicit unknown risk, unit compatibility, stakeholder conflicts and
permission boundaries. Existing PEO/evidence/runtime/reward suites remain regression gates.
The matched world benchmark, cross-domain generalization and optional learned path are a
separate implementation stage. This integration does not establish trained-agent behavioral
improvement, source-paper reproduction, empirical channel calibration or training eligibility.

References: [Farhadyar et al., EXPOSURE](https://arxiv.org/abs/2611.34248),
[source implementation](https://github.com/kianaf/exposure-rl),
[Mai et al., conditional orchestration](https://arxiv.org/abs/2611.34112).
