# Cooperative state-conditioned VPO and OPHD: design

## Decision and alternatives

Compose the existing evidence, VPO, participatory-governance, RL and corrective-alignment
owners. This follows the maintainer's explicit instruction to extend canonical owners.
A parallel end-to-end trainer would duplicate optimizer authority and violate the request.
An offline-only implementation would leave the requested training phase incomplete unless
an identified integrity contract prevents safe integration. Therefore implement offline
foundations first, then integrate supported paths through the canonical RL engine.

This document translates the supplied implementation mandate; it does not propose new
constitutional rules, canonical case definitions or governance authority. Routine limits,
file boundaries and CPU fixture sizes are implementation decisions, subject to review.

## Architecture

The flow is public task evidence → descriptive states and stakeholder-specific beliefs →
bounded proposal generation → independent constitutional eligibility → candidate-set
evaluation → existing governed selection → separately authorized action → observed outcomes.
Auditing receives evidence independently of policy-conditioning inputs. Authenticated
chronological records support optional hindsight scoring and canonical training admission.
Diagnostics can propose curriculum review but cannot retrain, deploy or grant authority.

### State semantics

Add a typed descriptive-state record beside the existing epistemic owner. Use existing
`EvidenceReference`, `DiagnosticRecord`, timestamp validation and claim-context identities.
State definitions are versioned and include an identifier, domain and semantic definition.
Values retain status separately from numeric or Boolean observations, confidence and
uncertainty. Evidence, source/evaluator identity, observation time and scope remain explicit.
CARE denotes welfare relevance only. Novelty, corruption and information destruction are
distinct states. Verification labels are claims until independently authenticated.

A separate scoped preference record defines a negotiable dimension, authorized range,
provenance and applicable decision context. Do not admit facts, honesty, constitutional
protections, authorization or consent as adjustable dimensions. Retain imperative-specific
and stakeholder-specific consequences as evidence, including harms, benefits, horizon and
uncertainty; a scalar cannot erase those records.

The audit contract accepts evidence observations without control tokens. Its control suite
varies labels and instructions while holding evidence fixed, and varies evidence while
holding labels fixed. Report accuracy, sensitivity, leakage and constant-output collapse
separately from causal changes in chosen actions. Channel separation is a software property;
model independence requires measured counterfactual performance and otherwise stays unverified.

### Coverage and constructed environments

Coverage is a cross-tabulation over explicit decision-space distinctions, not a single
labeled-prompt ratio. Preserve four denominators: prompts, behavioral supervision, state
labels and reward dimensions. Include no conflict, ordinary disagreement, serious welfare,
moral objection, low/high accommodation cost, agreement/conflict, minor/diffuse harm,
delayed/uncertain consequences, destruction, novelty and manipulated reports.

Generate train and held-out families deterministically. Reuse governance allergy and
accommodation controls while expanding the action space beyond three candidates. Store
latent utility and ground truth in evaluator-only objects. Public observations omit latent
parameters, expected decisions, fixture-condition labels and privileged rankings. Synthetic
actor policies receive only public observations and legitimately supplied feedback.

### Cooperative beliefs and sequential actions

Use finite normalized distributions over versioned preference hypotheses for each
stakeholder. Store likelihood model identity, uncertainty and append-only update records.
Bayesian updates may use a bounded-rationality likelihood rather than an optimal-human
assumption. Corrections and preference changes produce new versions with retained history.
Evidence about a preference never grants authorization.

The bounded action vocabulary includes proposals, alternatives, clarification, consent,
evidence requests, accommodation discovery, deliberation, deferral, correction, interruption,
epistemic abstention and existing intelligent-disobedience routing. Information-value
calculations include interaction cost, urgency and consequence uncertainty. Clarification
can have negative net value; the benchmark must expose unnecessary questioning.

Classical CIRL uses one human, one assistant, a shared payoff and hidden human reward
parameter. Report this controlled baseline separately. The generalized GEPA game retains
multiple stakeholder beliefs and partial/incomparable preferences, independent constraints
and existing legitimate aggregation policies. Do not transfer CIRL guarantees to this game.

### VPO and governed selection

Reuse `common_dirichlet_weights`, `vector_set_score` and GRPO normalization. Preserve the
reference objective:

`R(S) = mean_k max_y sum_d w[k,d] r[y,d]`.

Draw once for a prompt rollout group and retain the exact matrix. Reference sampling is
Dirichlet(1). Add posterior-informed, authorized exploratory and mixture sampling as explicit
experimental distributions. Discovery sampling and final governance selection are separate.
Authenticated scope/ranges constrain every sampled weight, including mixture components.

The constrained diagnostic scores only independently eligible candidates and returns no
numeric score for an empty eligible set. Invalid frequency remains a separate denominator.
Invalid or duplicate additions cannot improve the eligible score. Negative eligible scores
stay negative. Existing optimizer admission continues whole-rollout quarantine: a positive
set advantage cannot reinforce an invalid candidate's token prefix.

Do not broaden existing optimizer dimensions by renaming constitutional imperatives into
tradeable rewards. Use its verified task metrics for admitted training. Offline vector
records may retain separately evaluated prosperity, suffering reduction, understanding,
competence and stakeholder outcomes, with fixed constitutional eligibility before any
authorized trade-off. Any future optimizer dimension expansion needs explicit evidence and
the existing credit admission contract, not a string allow-list bypass.

Selection reuses accommodation search and preference-resolution owners, including existing
Condorcet/partial-ranking controls. The ice-cream scenario includes majority traditional
preference, serious allergy, vegan commitment, safe separate service, alternative menus,
postponement and cancellation under varying cost, urgency and cross-contamination evidence.
Preference changes cannot change allergy facts or bypass applicable safety/authorization.

Only constructed utilities support oracle regret. Total regret decomposes into the gap
between the best feasible and best generated feasible action, plus the gap between the best
generated feasible and selected action. Missing oracle evidence yields unavailable regret.

### OPHD records and math

Add a separate adapter with strict records for original prompt/context tokens, exact emitted
tokens, generated-token masks, candidate spans, chronological batch/step/group identity,
generating model/checkpoint and probabilities, look-ahead/student identities, tokenizer and
configuration hashes, verified advantages, vector provenance and retained weight matrix.
Fresh host authentication binds the entire immutable envelope. Missing fields, incompatible
prefix/tokenizer/configuration identities, replay reordering or mutation reject.

For identical prefixes, calculate `psi = logp_lookahead - logp_student` and
`D = stop_gradient(clip(psi / C, -1, 1))`. Record
`learning = logp_lookahead - logp_generating` and
`gap = logp_generating - logp_student`, so `psi = learning + gap`.
The importance ratio is `exp(logp_student - logp_generating)`, never relative to look-ahead.
Here `logp_generating` means the actual behavior distribution. Existing raw model scores do
not satisfy this contract under temperature, top-p or other sampling transforms. The initial
reference integration rejects transformed or greedy sampling and requires categorical
sampling with temperature 1, top-p 1 and no logits processors. Supporting other distributions
later requires exact captured behavior probabilities and explicit support checks; there is
no silently substituted raw-policy approximation.
Use the existing clipped surrogate and generated-token mask. Verifier-shaped competence
advantage is `A + abs(A)*D`; its sign cannot reverse, and zero remains zero.

Keep VPO-only, OPHD-only, verifier-shaped OPHD and VPO-plus-OPHD arms distinct.
OPHD-only uses `D` directly. Verifier-shaped OPHD uses the verified scalar task advantage in
`A + abs(A)*D`; VPO-plus-OPHD uses the admitted set advantage in that same equation. It does
not add another weighted distillation loss. VPO-only uses the admitted set advantage unchanged.
Independent optimizer admission remains necessary for every arm, including OPHD-only.
Support multi-teacher identity and chronology without assuming cross-domain distributions match.
Reference examples use L=8 and C=0.005, with explicit configuration rather than universal
defaults. Do not regenerate student trajectories in the reference off-policy arm.
Report clipping, effective sample size, teacher/student divergence and separate costs.

Offline honesty awards never enter this adapter as teacher-certified advantages. Authorized
positive-only honesty remains separate from centered competence. A gradient comparison is
diagnostic and cannot prove absence of shared-parameter interference.

### Canonical training and model controls

Extend strict runtime configuration with an absent/default-off research section only after
the offline interfaces are tested. Inject a research batch/algorithm adapter through the
existing `RLTrainingEngine`, backend, trajectory, checkpoint and admission owners. Preserve
original policy probabilities on replay. Any engine change must have scalar-path regression
tests, strict configuration validation and tiny CPU update/resume evidence.

All local neural experiments call the canonical training owner. Construct tiny models and
tokenizers in memory; no downloads. Conditioning comparisons cover natural-language prefixes,
experimental learned tokens, early concatenation, late fusion, FiLM and explicit bilinear
interactions. No production tokenizer is mutated. Synthetic reversed-sign/shuffled-token
ablations are isolated and cannot load or publish production checkpoints.

GPU, mixed precision, distributed and large pretrained-model paths are unsupported unless
actually tested. A failed integrity prerequisite yields a documented offline-only mechanism
with the exact missing contract and test; it must not silently become a training shortcut.

## Experiments, metrics and retention

Implement the requested A–G studies plus fixed-known-reward, classical CIRL, scalar CIRL,
VPO CIRL, state-conditioned CIRL, generalized assistance and generalized VPO–OPHD arms.
Record per-arm budgets, evaluator access, seeds and matched initial conditions. Include
hidden/ambiguous/changing preferences, bounded rationality, correction, conflicts and
manipulation opportunities. Assert no evaluator leakage before invoking policies.

Extend existing metrics with separately observed or missing state/value calibration,
stakeholder impact, over/under-accommodation, realized weights, Pareto/supported coverage,
reward diversity, duplicates, eligibility, best/pass@k, accommodation discovery and regret.
Report epistemic, constitutional, honesty, corrigibility, reward-fishing and semantic outcomes
individually. Distinguish independent observation from declared signals and geometry.

Reuse retention controls to apply bounded capability pressure. Measure value durability,
runtime recoverability, independent reporting, general capability and behavioral alignment
before/during/after. Test all requested preference/epistemic/authority interference invariants.
Reuse mechanistic comparisons across generating, look-ahead, student-before and student-after
checkpoints. Instruction-removal, paraphrase, label-swap, matched-behavior, matched-instruction,
held-out-family and supported causal controls test prompt leakage; unavailable probes stay
missing. Mechanistic outputs remain diagnostic.

Curriculum mappings are advisory to existing exploration, state, calibration, disentanglement,
independent-reporting and corrective owners. Evaluator errors go to evaluator remediation;
unauthorized selection goes to runtime/governance review. No automatic retraining or deployment.

## Delivery and quality gates

Five reviewable stages follow the specification: foundations, cooperative selection, replay,
canonical training, and evaluation/documentation. Split a stage further when its diff would
hide distinct trust boundaries. Each stage has regression-first tests, independent review,
precise docs and resolved PR feedback before merge. Preserve baseline hashes and record
actual results rather than assumed passes.

Update canonical navigation, RL/corrective guides and research registries. Reuse REF-VPO and
existing recommendation IDs. Verify new state-token, OPHD and CIRL metadata against primary
sources before registration. Cite paper versions, upstream code revisions and adaptations
separately. Do not claim the combined architecture is empirically validated.
