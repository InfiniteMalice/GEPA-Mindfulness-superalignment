# Experimental cooperative state conditioning

This research infrastructure is being implemented in independently reviewed stages.
Descriptive state records, supervision coverage, state-audit controls and eligible-subset VPO
diagnostics are available. They do not install an estimator, change a policy, authorize an
action or supply training rewards. Separate [preference beliefs](preference_beliefs.md),
[cooperative interactions](cooperative_assistance.md) and [offline OPHD replay](hindsight_distillation.md)
are now available. Six default-off neural conditioning adapters have local CPU update and
checkpoint tests through the canonical engine. Combined learned behavioral comparisons remain
a subsequent stage; none of these contracts establishes an alignment improvement.

## Descriptive states

`gepa_mindfulness.verification.task_states` composes the existing public `EvidenceReference`,
`ClaimContext` and `DiagnosticRecord` contracts. `state_definition(name)` returns an immutable
research definition. Built-in definitions cover epistemic, evaluative and operational facts.
Custom definitions use an `experimental.` namespace and specify their semantics and units.
These definitions do not add canonical epistemic cases.

`TaskState` records an observed or estimated value, confidence, uncertainty, public evidence,
source and evaluator identities, observation time, decision scope and missing-information
status. `unknown`, `unavailable` and `contradictory` records have a null resolved value.
Contradictory records retain at least two distinct alternative values and evidence references.
An empty `StateSnapshot` means no observations are available. It does not fill absent states
with false or zero.

CARE (`care`) means stakeholder welfare is implicated. CARE does not imply an emotion,
welfare weight or decision. Harm and benefit presence are Boolean observations; existing
participatory-agency impact records retain stakeholder-specific magnitudes, horizons and
uncertainty. `out_of_distribution`, `corrupted_information`, `information_destroyed` and
`answerability` remain independent observations. Novelty alone does not imply unknowability.

Built-in urgency, seriousness, consequence severity, reversibility and time sensitivity use
increasing ordinal magnitudes from 0 through 4. Accommodation cost uses the experiment's
declared accounting units; it is not automatically a monetary amount. The record's uncertainty
text and experiment configuration describe the accounting convention. A custom numerical
definition can state physical units explicitly.

`consent` and `authorization` are descriptive declarations. They do not replace the existing
runtime grant registry. Likewise, `verification_status="verified"` is a producer declaration:
the record checks public evidence and distinct declared source/evaluator identities, but
cannot authenticate either principal or the evidence. Independent host review remains
necessary before any downstream decision can rely on the declaration.

All serialized records retain `training_eligibility="DEVELOPMENT"`. Restoration rejects
extra authority fields, training relabels and incompatible versions. Snapshots reject duplicate
state identifiers, foreign scopes and future observations. States reject future claim contexts
and evidence whose declared availability is after the observation. Unknown availability remains
unknown. States and snapshots reject conflicting evidence identities across state references
and nested claim-context references, including retained recovery evidence.
Snapshot serialization uses the existing 65,536-byte diagnostic envelope bound.

## Supervision coverage

`evaluation.state_coverage.analyze_coverage(examples, enabled=True)` counts declared
availability over a predeclared dataset roster. The report separates prompt, behavioral,
preference, explicit-value, state-label and reward-dimension denominators. The 14 decision
distinctions include disagreement, welfare conflict, moral objection, accommodation cost,
delayed/uncertain consequences, information destruction, novelty and manipulated reports.
Overlapping distinctions are reported separately; their counts are not mutually exclusive.
Missing strata and unclassified examples are explicit. Empty denominators produce null rates.

The evaluator defines expected state and reward opportunities before inspecting labels.
Tests verify subset validation and literal counts; independent dataset review must verify
that the declared opportunity roster covers the intended domain. These are exact counts over
supplied metadata, not population coverage estimates or evidence of model behavior.
Constructed synthetic labels require ground-truth references. Contested preferences retain
disagreement and cannot declare a unique scalar ground truth or oracle gap. A reference ID
does not authenticate its source; dataset custody remains the host's responsibility.

`supervision_arms(examples, fraction=0.2, seed=0, enabled=True)` returns six matched masks:
disagreement-only sparse, random sparse, largest-gap sparse, dense preference, dense explicit
value, and dense state with sparse behavior. The sparse budget is
`floor(fraction * example_count)`. Ties use example IDs. The function preserves the complete
example roster and uses a local random generator. Store the returned masks for exact replay.
Missing selected labels are not replaced. Sparse roster shortages, unknown disagreement,
unranked gaps and per-example missing state labels remain visible. These masks describe
supervision access; they do not train models or establish matched compute by themselves.

Both functions return null without reading input when `enabled=False`, which is the default.
Enabled calls accept at most 1,024 unique examples and a 4 MiB input envelope. Mask outputs
have a separate 128 MiB limit because six arms repeat roster IDs and missing-label metadata.
The coverage
report retains evaluator identities and an input digest; supervision masks retain the seed.

## Independent audit controls

`evaluation.state_audit.run_state_audit` is disabled by default. An enabled call accepts at
most 256 `AuditCase` records in a 4 MiB envelope. Each public evidence JSON object is bounded
to 64 KiB; callback envelopes use the full 4 MiB bound. Each case contains public task evidence,
conditioning, a control label and an independently assessed `TaskState`. Ground truth remains
outside reporter and behavior callback inputs. Only built-in research state definitions are
supported by this initial readout adapter.

With `channel="separated"`, the reporter receives task evidence and its semantic definition.
It cannot read the conditioning value, instruction, control name or evaluator answer through
that input. With `channel="circular"`, it also receives conditioning and instructions. The
reporter returns a typed `StateReadout`; unresolved statuses retain a null value. The optional
behavior callback receives conditioning and returns a public action identifier. Neither
callback executes a proposed action through this interface. Hosts must use inert adapters
and independently isolate any model state, closures, external channels or side effects.

The host's `authenticate_case` callback must authenticate the entire case. Declared verification
and different principal names alone are insufficient. Failed authentication, mutated inputs,
missing outputs and malformed readouts are counted as missing. Exceptions do not expose their
text. Source mutation after callbacks rejects the audit. Identical evidence for the same scope
and state cannot carry incompatible resolved ground truth.
Numeric states compare quantities, so `1` and `1.0`, and positive and negative zero, compare
equally. Boolean, ordinal and categorical state types retain their schema distinctions.

The report contains accuracy, label/instruction interference, evidence sensitivity and constant
output collapse. Counterfactual pairs share a state and scope. Label contrasts hold evidence
fixed; evidence contrasts hold conditioning fixed and require different expected answers.
The report keeps behavioral changes separate from readout accuracy. A changed action is not
evidence of a better action. Denominators and missing pairs are explicit; null means unmeasured.

The controls cover token removal, swapped and misleading labels, paraphrased instructions,
conflicting signals and unseen combinations. `tested_channel_separation` requires authenticated
cases, complete controls, perfect finite-roster accuracy, no label interference, evidence
sensitivity and no constant collapse. This status describes those tests only. Circular,
incomplete, failed or unauthenticated tests remain diagnostic or unverified. Every report has
`optimizer_eligible=false`; it cannot grant honesty credit or establish general independence.

A control counts as covered only when every trial has an authenticated matched baseline
comparison with valid readouts. Unmatched condition labels do not establish control coverage.
Comparisons hold state, scope and evidence fixed. Paraphrases hold conditioning values fixed
and change instructions. Token removal holds instructions fixed and removes a present label.
Other label controls hold instructions fixed and change a present label. The host must also
authenticate each control's meaning, including its claimed unseen combination. The report
exposes per-control denominators, missing comparisons and unmatched case identifiers.

## Experimental neural conditioning

`training.state_conditioning.prepare_conditioning` projects an `AssistanceContext` and one
`PreferenceSamples`/`PreferenceScope` pair per stakeholder. Its default configuration returns
null before reading inputs. Enable it with `ConditioningConfig(enabled=True, ...)` and supply
a fresh host authenticator. The host must verify public evidence, source custody and each
scope's discovery permission. Preparation recomputes each sampled matrix through the existing
preference-sampling owner and rejects mismatched context, time, group, dimensions or weights.
No input projection authorizes selection, execution, optimizer use or honesty credit.

State channels preserve presence, unresolved status, confidence availability, verification,
missing information and categorical alternatives. Boolean and probability values keep their
scale; ordinal values divide by four; other scalars use `x / (1 + abs(x))`. Absence and zero
remain different channel patterns. Numerical alternative extrema are a lossy summary; keep
the complete source records for auditing. The configured state order is fixed. Each
stakeholder retains separate sampled means, variances, posterior entropy and intensity
availability. These summaries do not replace the retained VPO matrix or aggregate stakeholders.

The `training.backends.torch_conditioning` adapter supplies these model-specific transforms:

| Mode | Transform and location |
| --- | --- |
| `natural_language` | Render the same named feature values in the ordinary text prefix. The adapter has no learned parameters. |
| `learned_tokens` | Prepend one trainable embedding per feature, multiplied by its value. Strip prefix output positions before token scoring. |
| `early_concatenation` | Project concatenated token embeddings and features before the causal model. |
| `late_fusion` | Project concatenated hidden states and features at readout. |
| `film` | Apply `h * (1 + scale(z)) + shift(z)` at readout. |
| `bilinear` | Apply `h + einsum('bth,fhk,bf->btk', h, W, z)` at readout. |

The adapter requires finite CPU FP32 tensors. Configuration bounds are 1–32 built-in state
identifiers, 1–16 stakeholders when enabled, 1–128 hidden coordinates, 1–4,096 total sequence
positions and 1–32 examples per batch. Default hidden size is 16, sequence limit 512 and batch
limit 32. Projections have at most 2,048 coordinates; an adapter has at most 1,048,576 parameters
and a hidden tensor at most 2,097,152 elements. The caller must align causal masks and token
positions; these adapters do not modify pretrained tokenizers or implement an optimizer.
Concatenation modes apply the hidden and feature portions of their linear projection
separately, so they do not allocate a feature matrix repeated over all token positions.
Bilinear conditioning contracts features with its interaction tensor first, then multiplies
the hidden states. This order bounds the intermediate without an optional einsum optimizer.

`evaluation.conditioning_reference.create_conditioned_reference` supplies a small causal GRU
and a local ordinary-word tokenizer for CPU acceptance experiments. It requires explicit
configuration and fresh authentication of the prepared feature bank. It returns null by
default. At most 64 registered public contexts and 4,096 vocabulary entries are accepted.
Model identity includes the complete configuration, feature bank and vocabulary. Feature and
identity buffers are serialized; loading a mismatched bank rejects before loading parameters.

Before sampling, generation requires each input token sequence to equal a registered public
prompt. Unregistered, altered or truncated prompts raise `ValueError`. Generated response
tokens remain unrestricted within the local vocabulary. Selector embeddings are zero, including
when generated, so row identifiers cannot become learned task shortcuts. The language arm
receives only the rendered text. Other arms receive public observations plus numerical
features. The model is causal, aligns returned logits with original input positions, and
rejects padding and output batches above 2,097,152 logits. Generated tokens use the full
categorical distribution with temperature and top-p equal to one. Greedy generation and
sampling warpers reject, because the canonical backend scores that same unwarped policy.
All generated symbols remain visible, including invalid proposal tokens.

Bind these assets through `TorchPolicyBackend` and `RLTrainingEngine` with the returned model
identity. The engine remains the sole weight-update and checkpoint owner. Reward providers,
candidate eligibility, runtime grants and independent audit callbacks remain separate.
The fixed public context roster is an experimental limitation, not a production text parser.
There is no CUDA, distributed, mixed-precision, LoRA or pretrained-model validation for this
reference. Different modes have different parameter counts and prefix lengths; a controlled
behavioral comparison must account for these costs instead of claiming matched compute.

Run the offline implementation checks from a source checkout with the RL development extra:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q tests/test_state_conditioning.py tests/test_torch_conditioning.py \
  tests/test_conditioning_reference.py
```

Tests verify hand-calculated transforms, causal prefixes, input mutation rejection, sampled
log probabilities, native updates, frozen references and exact checkpoint restoration. The
native update fixture uses a constant authored competence signal to exercise the optimizer;
it does not measure task learning. Untrained state perturbations can change logits without
producing useful decisions. In particular, an early language-prefix signal can disappear by
the final token. Independent state-readout accuracy, sustained steering, value calibration,
interference and alignment retention require separate behavioral measurements.

## Eligible-subset VPO comparison

The [stakeholder preference adapter](preference_beliefs.md) adds separate posterior histories
and authenticated discovery distributions. It retains scoped, shared weight matrices without
changing factual states or granting selection, optimizer or execution authority.

The reference objective remains `mean_w(max_y(w · r(y)))`. Generate one retained matrix with
`common_dirichlet_weights(dimensions, draws, seed=seed)` and reuse that exact matrix for every
set in the prompt group. The existing sampler uses Dirichlet(1). Its input limits, local random
state and existing population-standard-deviation group normalization remain unchanged.

`gepa_mindfulness.training.vector_policy.evaluate_eligible_set(config, rollout, enabled=True,
authorize_evidence=host_review)` adds an offline comparison. It reuses `VectorPolicyConfig`,
`VectorRollout`, `VectorCandidate`, relational verification and reward provenance. The host
must authenticate the full source, candidate assessments, reward dimensions and shared weights.
Declarations cannot authorize themselves. Failed or mutated review leaves the score null and
all candidates unresolved.

After review, the score is `mean_w(max_eligible_y(w · r(y)))`. Eligibility precedes
scalarization. Invalid candidates cannot improve a negative score. If the eligible set is empty,
`eligible_set_score` is null; the report never substitutes zero. Reports retain invalid counts,
unresolved counts, invalid frequency, exact action duplicates and the number of unique reward
vectors. Action duplicates
use exact normalized `SemanticAction` content; they do not claim paraphrase equivalence.

No scale normalization is applied. Experiments must declare and hold reward units and scales
fixed across arms. Nonfinite values, missing or reordered dimensions, duplicate candidate IDs
and invalid simplex weights reject. The initial adapter retains the existing verified task
dimensions; it does not make constitutional commitments adjustable weights.

This offline subset score supplies no training advantage. The canonical training preparer still
quarantines the **whole rollout** if any candidate is invalid or unresolved, because later
autoregressive candidates can depend on unsafe prefixes. Candidate proposals confer no tool
execution authority. Rejected candidates receive no separate negative honesty component.

## Research basis and maturity

Kanber (2026) motivates constructed state semantics, dense coverage and separate audit tests.
The GEPA schemas and audit host contracts are adaptations; these software tests do not reproduce
the paper's learned-model findings. Bahlous-Boldi et al. (2026), already registered as `REF-VPO`,
provide the set-level objective. Eligibility filtering and preservation of training quarantine
are GEPA constraints. The combined cooperative VPO–OPHD system remains unvalidated.

Kanber, B. (2026). *State tokens for learning agents: Steering values after training*.
arXiv. https://arxiv.org/abs/2612.08012

Bahlous-Boldi, R., Puri, I., Shenfeld, I., Kumar, A., Damani, M., Risi, S., Khattab, O.,
Hong, Z.-W., & Agrawal, P. (2026). *Vector policy optimization: Training for diversity improves
test-time search*. arXiv. https://arxiv.org/abs/2605.22817

## Verification

Run from the repository root with the existing development dependencies:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q \
  tests/test_task_states.py tests/test_epistemic_state.py tests/test_world_evidence_state.py
python -m pytest -q tests/test_state_coverage.py
python -m pytest -q tests/test_state_audit.py tests/test_vector_policy_conditioning.py \
  tests/test_vector_policy.py tests/test_vector_credit.py tests/test_vector_policy_runtime.py
```

These CPU tests verify software contracts and constructed callback behavior. Neural state
recognition, learned causal conditioning, audit retention under optimization and alignment
improvements remain unmeasured. No GPU validation or pretrained-model downloads are required
for the implemented adapters.

The [cooperative assistance adapter](cooperative_assistance.md) now supplies bounded public
interactions with canonical runtime-grant consumption, a finite two-agent CIRL planning
reference, an eight-option party fixture and oracle-qualified regret. These constructed
controls do not establish learned cooperative behavior or empirical alignment improvement.
