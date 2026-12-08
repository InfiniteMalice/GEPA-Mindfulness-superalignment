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

## Planned companion capabilities

The approved design includes exact categorical conditional return uncertainty, signed Shapley
attribution, bounded predictive information gain, existing controller/semantic exploration
integration, risk/stakeholder diagnostics, PEO companion capture, matched offline intersection
and cross-domain simulations, and isolated optional learned components. These are later PR
stages; this initial contract/monitor PR does not claim to implement them.

Return variance, observation entropy, model uncertainty and monitor uncertainty have different
estimands and units. A future categorical belief must preserve the joint conditioning distribution;
it must not silently assume feature independence or encode semantic categories as Gaussians.
Attribution indicates model dependence, not causality, truth, deceptive intent or permission.

## Validation and scientific limits

Run the CPU expectation contract tests with the repository development environment:

```bash
python -m pytest -q tests/test_expectation_records.py tests/test_expectation_monitoring.py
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
