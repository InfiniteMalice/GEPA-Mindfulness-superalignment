# Expectation-conditioned metacognition and EXPOSURE-inspired research

This experiment discovers missing decision-relevant information that local classifier
confidence does not establish. The expectation monitor is independent of temporal PEO
reconciliation and distribution attribution. All entrypoints default off; records remain
DEVELOPMENT diagnostics and unverified. They do not change evidence, reward or runtime authority.

## Current implementation: contextual expectations

`gepa_mindfulness.verification.expectation_records` supplies immutable versioned sidecars:
ContextObservation, ContextView, ExpectationCondition, ContextualExpectation,
ExpectationFinding and ExpectationReport. They compose existing SourceSnapshot,
EpistemicContext and EvidenceReference without changing their serialization.

ContextView retains public observations, original source records, world/decision identity,
decision cutoff and opportunity/coverage declarations. Observations identify an existing
source event and evidence references. Future timestamps, unknown references, oversize inputs,
nonfinite numbers and modified invalid nested records are rejected. Standalone timestamps and
source labels are host declarations; they do not authenticate original event bytes. Protected
causal capture is the responsibility of the existing PEO integration.

The deterministic `intersection-prerequisites-v1` rule derives a need to establish applicable
right of way when public context says an intersection is present. That relationship need not
already exist as an answer claim in MonitoringInput. It does not predict that a stop sign
must exist. A speed-limit sign or another vehicle proceeding cannot satisfy this prerequisite.
An explicitly established uncontrolled arrangement plus its applicable priority rule can.

Both functions return None before inspecting inputs when enabled is literally False.
Literal True enables processing; any non-boolean enabled value raises ValueError:

```python
from gepa_mindfulness.verification.expectation_monitoring import (
    derive_expectations,
    monitor_expectations,
)

assert monitor_expectations(object()) is None
assert derive_expectations(object()) is None
# context is a host-supplied validated ContextView:
# report = monitor_expectations(context, enabled=True)
# wire = report.to_dict()
```

Findings distinguish satisfied, observation unavailable, inadequate opportunity,
conflicting observation, multiple plausible explanations, legitimate inapplicability,
and unsupported/unreliable expectation. Non-detection never establishes absence. Multiple
conflicting observed values are retained without majority voting or treating correlated
records as independent support. Observation quality and rule reliability are separate.
The experimental 0.5 quality threshold is a declared-source filter, not a calibrated
probability of correctness. Unknown reliability does not satisfy a prerequisite.

Expectations bind decision and cutoff identity, include source/hypothesis references, required
alternative relationship groups, optional observations, opportunity/coverage, relevance,
severity, reliability, correlation, unknown uncertainty, acquisition method, expiry and
supersession. Invalid or expired replacements cannot suppress a legitimate active expectation.
All historical records remain retained. Supersession within one report is an ordered same-rule
relationship; later decisions recompute a new report and retain the prior report separately.

The optional ExpectationPredictor Protocol describes learned proposals. The monitor executes
no learned predictor and accepts only the pinned deterministic semantics as supported. Arbitrary
rule versions or changed prerequisite semantics are unsupported. Source support flags alone
do not validate a learned predictor, world model or actor-injected expectation.

Bounds: 512 observations, 64 expectations, 16 applicability conditions, 16 alternative groups
of at most 16 conditions, 64 satisfying values per condition, at most 64 references per
observation, 512 retained correlation groups, 4096 aggregated provenance references,
and bounded public text. An observed observation requires a nonblank string value;
unavailable and not_detected observations require value=None.
Oversize inputs fail explicitly; they are not silently truncated.

## Current implementation: categorical uncertainty and attribution

`exposure_records` defines frozen, versioned joint categorical belief, action-return distribution,
public observation, conditional estimate, budget and attribution contracts. `exposure_beliefs`
implements `estimate_uncertainty` and the independent `CategoricalBackend` adapter;
`exposure_attribution` implements `attribute_uncertainty`. All computing entrypoints require
literal enabled=True. Disabled calls return None before inspecting inputs; non-boolean flags fail.
These modules import no optional numerical or ML dependency and do not require DiagonalState.

For a fixed action and policy, the backend filters and renormalizes a declared **joint** law of
complete observations. Each completion contains a distribution of action-conditioned returns.
It computes observational variance as Var(E[G | O,a] | o_C), inherent variance as
E[Var(G | O,a) | o_C], and total variance directly from the conditional return mixture. The
decomposition residual records total minus observational minus inherent variance. Several return
atoms for one observation remain inherent variation, rather than becoming extra hidden features.
Impossible conditioning, nonunit/nonfinite mass, duplicate complete observations, incompatible
feature/context/action identities and nonfinite computed moments fail explicitly. Zero-mass return
atoms and completion rows do not affect moments. The completion law is a model assumption;
validation does not establish
its empirical correctness, calibration or occupancy coverage.
Weighted second moments combine binary exponents before materializing large squares; genuinely
nonrepresentable final moments still fail. Approximate attribution uses scaled online moments
and restores each standard error's native units after taking its square root. These protections
avoid intermediate overflow; ordinary floating-point rounding remains a numerical limitation.

Expected return uses the declared return unit; both variances use its square. Belief entropy is
the Shannon entropy in nats of completed **unobserved information**, never a Gaussian latent-entropy
surrogate. Optional model and monitor uncertainty fields are separately labeled normalized
diagnostics and remain None in this exact backend. They are extensions beyond EXPOSURE, never
covariance entries or quantities added to return variance. None means unavailable; zero is measured
zero under the supplied model. Metadata preserves policy, model version, representation, context,
conditioning assumptions and public provenance. Source declarations do not authenticate event bytes.

An attribution coalition artificially masks already observed features. Genuine missing observations
and unsupported expectations retain their separate availability states and cannot be revealed by
masking. Correlated completions are never replaced by a product of feature marginals. Conditioning
on an observed feature can predict another under the declared correlation without claiming that
the second feature was observed or independently verified.

Four signed Shapley games explain expected-return **change** and observational variance, inherent
variance and entropy **reduction**. Negative uncertainty attribution means an observation increases
that uncertainty. Exact enumeration supports at most ten actually observed features. Seeded
permutation sampling supports larger inventories with complete-path admission, a shared cache and
explicit ceilings: at most 100,000 unique coalition evaluations and 10,000 complete paths. The caller
must supply an AttributionBudget; the default permutation count is 256. A zero-feature inventory
uses one evaluation and valid empty attributions. Insufficient budget reports unavailable estimates,
not zero or partial-path scores. Exact attribution ignores the sampling seed; permutation attribution
retains it (default 0).

Reports retain actual unique evaluation count, completed paths, budget, seed and per-game efficiency
residuals. Records reject structurally impossible available-report computation counts; this is
consistency checking, not authentication of a caller's work. Exact Monte Carlo error is zero;
approximate per-feature standard errors use complete
permutation samples, and are unavailable for fewer than two paths. These errors describe sampling
variation conditional on the supplied model and budget stopping rule; they are not calibrated
coverage intervals or bounds on model, conditioning or floating-point error. Attribution indicates
model dependence under this law, not causality, truthfulness, deceptive intent, expected information
gain or permission. A high attribution magnitude does not establish that an observation is worth
acquiring.

BeliefBackend and optional GaussianMixtureBeliefBackend, EmpiricalBeliefBackend,
ParticleBeliefBackend and LearnedMaskAwareBeliefBackend are Protocol interfaces. Only the exact
categorical adapter is implemented here. Numerical adapters must retain original multimodal laws,
units and conditioning; no moment matching or evidence fusion occurs in this stage.

## Planned integration and learned capabilities

Bounded predictive information gain, existing controller/semantic exploration integration,
risk/stakeholder diagnostics, PEO companion capture, matched offline intersection and cross-domain
simulations, and isolated optional learned components follow in later PR stages. This implementation
is EXPOSURE-inspired finite-model computation, not a reproduction of the learned EXPOSURE agent.

## Validation and scientific limits

Run the CPU expectation contract tests with the repository development environment:

```bash
python -m pytest -q tests/test_expectation_records.py tests/test_expectation_monitoring.py
python -m pytest -q tests/test_exposure_beliefs.py tests/test_exposure_attribution.py
```

The tests include absent claim prerequisites, all seven statuses, healthy alternatives,
non-detection, unreliable sources, correlated conflicting observations, false rule injection,
incorrect context, expiration/supersession, decision-cutoff rebinding, immutability and attempted
reward/evidence promotion. Synthetic tests validate contracts; they do not prove natural-language
truth, calibration, real vehicle safety, improved alignment or training eligibility.
Model behavioral experiments and learned EXPOSURE training: **NOT_RUN**.

The [architecture audit](../history/2026-12-08-expectation-exposure-audit.md),
[requirements](../history/2026-12-08-expectation-exposure-spec.md),
[design](../history/2026-12-08-expectation-exposure-design.md),
[implementation plan](../history/2026-12-08-expectation-exposure-plan.md) and
[ADR 0027](adr/0027-expectation-exposure-diagnostics.md) define the scope and ownership.

Farhadyar, K., Vogt, Y., Laur, P., Çelik, A., Nematollahi, I., Kalweit, G., & Kalweit, M.
(2026). [EXPOSURE: Explaining sources of uncertainty in reinforcement learning](https://arxiv.org/abs/2611.34248).
The deterministic monitor is an extension motivated by the task, not a reproduction of the
learned agent. Source implementation reviewed at
[f5b5e1b](https://github.com/kianaf/exposure-rl/tree/f5b5e1bf4e5eb8e4f2677c317289124b7de66b16).

Mai, D. T., Tran Quy, H., Pham, T. V., & Kang, J. J. (2026).
[Not every input needs everything: Unifying expert gating, model cascades, and agent orchestration](https://arxiv.org/abs/2611.34112).
Inspect-then-allocate is architectural motivation; it does not validate this composition.

## Offline benchmark and optional CPU learned path

The [benchmark guide](expectation_exposure_benchmark.md) documents all 20 synthetic families,
matched A–F rollouts, eight ablation entries, typed public/evaluator separation, explicit metric
availability, resource ceilings, CPU reproduction commands and the optional learned boundary.
Scripted outcomes, numerical checks, optimizer structural smokes and actual model experiments
are reported separately. See the [implementation report and research artifacts](experiments/expectation_exposure/README.md) for
measured results and quality-gate status; fixture success never establishes training eligibility.
