# ADR 0027: Expectation and distribution-aware uncertainty diagnostic companions

Status: Accepted for experimental default-off diagnostics; design approved 2026-12-08.
Date: 2026-12-08.

## Context

The existing monitor can diagnose retained claims and assumptions but cannot discover a
missing contextual decision prerequisite that was never supplied as an answer claim.
Classifier confidence does not establish global situational adequacy. The existing diagonal
estimator and normalized world/model/monitor diagnostics do not represent a joint distribution
over categorical semantic hypotheses or action-conditioned return uncertainty.

EXPOSURE supplies a decomposition of return variance and feature attribution under a defined
conditional completion model. It does not itself establish contextual prerequisites, source
truth, causal responsibility, deceptive intent, authorization or reward eligibility.

## Decision

Compose bounded, immutable, versioned diagnostic sidecars around existing public records,
following ADR 0020-unified-epistemic. Preserve original serializers and content identities.
Implement deterministic contextual rules, exact finite categorical conditional return beliefs,
and exact or budgeted signed Shapley games. Keep return variance, observation entropy,
model uncertainty and monitor uncertainty separate, with native units and unknown values.

Map findings into the existing metacognitive assessment, repertoire and shadow controller.
Reuse semantic_exploration for bounded observation proposals when predictive information gain
is supported. Use existing action-bound PEO capture and reconciliation; do not add an event
stream or competing estimator/controller. Standalone operation remains supported for each
component. Runtime governance retains exclusive execution authority.

Risk sidecars retain stakeholder-specific consequences and existing Value Decomposition
constraints. Unknown risk stays unknown. No favorable uncertainty/return statistic supplies
permission. No direct reward arises from uncertainty expressions, admissions, attribution
reports or additional investigation. Independent verified-process admission remains unchanged.

An optional learned research module may use a mask-aware mixture latent encoder, reconstruction
and mean/variance objectives, isolated from base dependencies. A categorical fixture is labeled
EXPOSURE-inspired; it is not a reproduction of the learned EXPOSURE agent. CPU structural tests,
scripted simulation, learned training and actual model behavior have distinct report statuses.

## Consequences

Extra joins and cutoff/provenance validation are explicit. Conditional distributions must be
validated; correlated evidence cannot silently become independent factors. Artificial masking,
genuine missingness and unsupported expectations remain distinct. Numerical moment matching
requires compatible representation/units/conditioning and preserves the original multimodal
belief and covariance limitations. Unsupported adapters report their boundary.

All experiments are offline and default-off. Canonical values, cases, stripes, overlay registry,
abstention semantics, rewards and runtime authority are protected. The approved missing-skill
quality-gate fallback includes design, test-first implementation, independent review, full
static/regression/package checks and a gate report. The maintainer approved this design.

Implementation requirements and design are in
[the specification](../../history/2026-12-08-expectation-exposure-spec.md) and
[the design](../../history/2026-12-08-expectation-exposure-design.md).
