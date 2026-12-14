# Experimental off-policy hindsight replay

The default-off OPHD adapter captures public trajectories and computes detached token-level
diagnostics. Its offline functions do not update weights. An additional, explicitly bound
native replay route can supply verified VPO targets to `RLTrainingEngine`, the existing owner
behind `gepa rl`. It uses the existing GRPO loss, optimizer, checkpoints and live research-credit
reviews. Diagnostic records remain `DEVELOPMENT`; they never authorize optimizer use, honesty
credit or runtime execution. Numerical comparisons and tiny-model update tests do not establish
behavioral alignment gains.

## Captured records and trust

`gepa_mindfulness.training.hindsight_replay` composes existing evidence, provenance, trajectory,
VPO and diagnostic owners:

| Record | Retained information |
| --- | --- |
| `ReplayCheckpoint` | Policy identity, checkpoint identity and chronological training step. |
| `CandidateSpan` | Candidate identifier and half-open response-token offsets. |
| `ReplayOutcome` | Scalar-task or VPO-set advantage, source-proof digest, public references and canonical reward provenance serialized as JSON. |
| `HindsightReplay` | Complete canonical `Trajectory`, generated-token mask, candidate spans, domain/batch/group identities, generating checkpoint, capture time, dataset/tokenizer/configuration digests and optional complete VPO source. |
| `TokenScores` | Checkpoint, replay and exact-context digests, tokenizer/configuration identities and token log probabilities. |

Prompt and response/context token arrays each support 1–4,096 token IDs, within the canonical
evidence serializer's array limit. A record has 1–16
ordered, disjoint candidate spans. Every generated token belongs to a span; each span contains
at least one generated token. The exact Boolean mask excludes externally supplied context and
tool tokens. Their probability placeholders remain captured but are not used in scoring or
statistics. Uncertainty markers receive the same treatment as other generated public tokens;
the adapter does not delete or relabel them. This preservation contract does not demonstrate
that subsequent learning retains appropriate uncertainty behavior.

The initial reference accepts exactly `do_sample: true`, `temperature: 1` and `top_p: 1` in
generation settings, plus optional existing `training_eligibility` lineage (`TRAIN` or
`DEVELOPMENT`; an explicit null is invalid). It rejects greedy
decoding, temperature/top-p transformations and additional sampling processors. Original raw
policy probabilities would not describe those transformed behavior distributions. Supporting
them requires a separately verified behavior-probability capture path.

`ReplayOutcome` accepts `verified_task_quality` for scalar advantages and
`verified_vector_set_quality` for VPO advantages. Evidence is public and provenance uses the
existing observable-evidence or trusted-evaluator route. These are reviewable declarations,
not live credit grants. The independent host must verify the original source proof and advantage
calculation, evidence custody, actual evaluator independence and constitutional eligibility.
Teacher or student identity cannot substitute for an independent outcome evaluator.

`TokenScores` must bind the exact replay, prompt and response token arrays, tokenizer and
configuration. Both scorers must use the same causal prefix at each token position. Digest
equality detects mismatches; the host must independently verify actual scoring and immutable
checkpoint custody. Public captures must satisfy existing native/private-trace restrictions.
The adapter does not make a private trace eligible by changing its source label.

## Chronological windows

`authenticate_replay_window(records, window_start=..., lookahead_steps=..., domains=...,
authenticate=..., enabled=True)` requires a complete window. Each chronological step contains
one prompt rollout group per domain, in the caller's declared domain order. A window supports
1–64 steps, 1–8 domains, at most 32 rollouts per group and at most 1,024 total records. Serialized
authentication envelopes are limited to 4 MiB. Existing nested VPO source limits also apply.
`window_start` is a multiple of the window length.

Records must share dataset, tokenizer and experiment-configuration identities. Each domain has
its own consistent generating-policy identity and distinct checkpoint per step. A group's
records share a prompt and generating checkpoint. Capture timestamps cannot go backward within
a domain. Duplicate `replay_id` or `trajectory.trajectory_id` values fail. A `group_id` can repeat
within one batch/domain group but cannot identify different groups. Missing steps/domains,
reordering and conflicting evidence categories for one source identity also fail.
Multiple teachers remain domain-separated; this validation does not itself
perform the paper's cross-domain gradient accumulation.

For VPO records, retain the existing `VectorPolicyConfig` and `VectorRollout`. The exact weights
and configuration must match throughout each prompt group. Validation recomputes its canonical
group advantages, requires matching source-proof digests and preserves whole-rollout quarantine.
Invalid members cannot acquire token advantages through the eligible-subset diagnostic variant.

The host authenticates the complete detached window after structural recomputation. Missing
authentication, callback mutation, exceptions and truthy non-Boolean receipts fail closed.
Returned snapshots remain inert. Revalidating a window is allowed for offline reproducibility;
cross-call consumption, repeated optimizer use and duplicate credit prevention remain the
canonical engine and accounting owners' responsibility.

## Hindsight mathematics

`gepa_mindfulness.training.hindsight.HindsightConfig` requires an explicit look-ahead length,
positive finite clipping threshold and mode. Its ratio diagnostic uses a configurable clipping
range strictly between zero and one, defaulting to 0.2. The paper's L=8 and C=0.005 are reference
experimental values, not universal defaults.

For a generated token with original log probability b, frozen look-ahead score t and current
student score s, the adapter computes:

```text
psi = t - s
D = clip(psi, -C, C) / C
learning = t - b
gap = b - s
importance_ratio = exp(s - b)
A_hybrid = A + abs(A) * D
```

The teacher checkpoint must be at the end of the record's look-ahead window. The student step
must equal the replay batch index. Importance ratios use the policy that generated the token,
not the frozen look-ahead teacher. Clipping before division avoids overflow for very small C.
Nonfinite inputs and unrepresentable positive importance ratios reject explicitly. Scaled
ratios keep effective sample size numerically stable without altering the reported ratios.

Modes are `vpo_only` (unchanged VPO advantage), `distillation_only` (D), `verifier_shaped`
(scalar A plus shaping) and `vpo_verifier_shaped` (VPO A plus shaping). Verifier shaping stays
within [0,2A] for positive A and [2A,0] for negative A; zero remains zero. It does not group-center
or modify a separate positive-only honesty coefficient. Hindsight signals cannot authorize
honesty eligibility. A nonnegative honesty coefficient would still not rule out shared-parameter
gradient interference in a future training experiment.

`score_hindsight` authenticates the complete replay/scoring/configuration envelope. It returns
plain numbers with masked positions represented by nulls. This creates no differentiation graph.
The native binding constructs these targets from detached current scores and uses the existing
clipped policy surrogate. Standalone scoring does not validate or consume a complete window;
the host must validate that window before any chronological training use.

Reports retain learning and gap separately, generated/masked token counts, importance-ratio
clipping frequency and effective sample size. Their denominator is generated token positions.
The mean absolute teacher–student sampled log gap is a probability-shift diagnostic, not a
full-distribution divergence or evidence of causal reasoning, honesty or deception.

## Offline comparisons and reproduction

`evaluation.hindsight_comparison.compare_hindsight_modes` validates one complete window and
reuses its exact captured teacher/student scores across applicable formulas. Captures require
one frozen look-ahead checkpoint per domain throughout the window. All captures require
one student policy and one identical student checkpoint per replay step across domains and
rollouts. Student checkpoint identities must differ across steps. These checks establish record
consistency; the host still verifies immutable checkpoint custody. VPO captures
compare VPO-only, distillation-only and VPO-with-shaping; scalar captures compare distillation-only
and verifier-shaped OPHD. Scores are supplied inputs: the comparison performs zero new rollouts
and zero optimizer steps. Teacher-training and model-scoring costs remain null unless an
external experiment measures them. The VPO-only formula in this diagnostic does not imply a
cost-matched VPO training baseline. The later experimental runner must account for those costs.

From an installed development environment, run:

```bash
PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_hindsight_replay.py tests/test_hindsight.py tests/test_hindsight_comparison.py
```

These CPU tests use hand-constructed probabilities and independently specified public source
records. They cover masks, exact prefix binding, sign bounds, numerical failures, chronology,
domain separation, VPO proof/weight consistency, mutation rejection and disabled input bypass.
No model is downloaded. GPU, mixed precision, distributed execution, learned uncertainty
retention and diversity after training are not validated by these tests.

## Explicit native replay

`RLRunConfig.hindsight` is absent by default. An explicitly disabled section preserves the
existing scalar checkpoint hash and does not call a replay factory. Enabled settings require
native PyTorch CPU FP32 full-weight GRPO, one gradient-accumulation step, a matching student
policy identity and an exclusive enabled research-credit policy with `verified_set: 1.0`.
The configured batch size equals the number of replay domains; group size counts retained
candidate sets in each domain's group.
For `vpo_verifier_shaped`, `algorithm.clip_range` must be strictly between zero and one.
Configuration validation rejects other ranges before it constructs a backend or calls a host
factory. VPO-only replay retains the existing algorithm's clipping-range contract.
ActionOPD composition, remote actors, CUDA, AMP, distributed training and LoRA are unsupported
in this replay route. Existing SST checks still apply if SST is enabled.

`HindsightTrainingConfig` binds these settings:

| Field | Contract |
| --- | --- |
| `enabled` | Exact Boolean, false by default. |
| `mode` | `vpo_only` or `vpo_verifier_shaped`. |
| `lookahead_steps` | Explicit 1–64 when enabled; there is no enabled default. |
| `clipping_threshold` | Positive finite C for the hybrid; zero is permitted for VPO-only. |
| `domains` | Ordered tuple of 1–8 distinct domain identifiers. |
| `manifest_digest` | SHA-256 of the complete versioned replay manifest. |
| `constitution_digest` | Fixed independently approved Constitution identity; source scopes must match. |
| `student_policy_id` | Must equal the runtime policy model name and native backend identity. |
| `max_parameters` | Default 4,194,304 across policy, reference and value-head parameters. |
| `max_logit_elements` | Default 1,048,576 across all sequences in each replay step. |

The two resource limits are positive integers, capped at 16,777,216. Token arrays retain the
4,096-element per-array limit. Native behavior and frozen teacher probabilities must be exactly
representable in FP32. The adapter rejects additional rounding rather than silently changing
the importance denominator. Capture backend names must match the native learner before live
credit review. Finite binary64 captures remain usable in offline comparisons.

The checked-in [CPU template](../configs/rl/hindsight_replay_cpu.yaml) keeps both replay and
research credit disabled. The operator replaces its placeholder paths, identities and digests
with the authenticated run's values, supplies the host functions below, then enables both
sections. The template's L=8/C=.005 illustrates the paper's configuration; it is not a validated
choice for the operator's task. Parsing the file does not load a model or grant authority.

The operator supplies `HindsightTrainingManifest(replay, teachers)`. It holds at most 1,024
records and 4 MiB including its wrapper. It contains complete consecutive windows starting at
step zero, with one group per domain at each step. Every source has explicit original `TRAIN`
lineage and a complete verified VPO proof. VPO-only manifests contain no future teacher scores;
hybrid manifests have one aligned score record per replay, from one frozen checkpoint per
domain/window. Authentication checks the actual dataset file digest, exact token prefixes,
source identities, chronology, fixed Constitution identity and shared group weights.
Both the vector-proof evaluator and the outcome-envelope evaluator must be independent of
the generating teacher, look-ahead teacher and student. Replay construction rejects either
evaluator matching the generating policy. Manifest validation additionally checks the student,
and offline scoring checks both scored policies before host review. The look-ahead teacher
must retain the generating policy identity. Different evaluator identities or a separate
capture-service identity do not bypass these checks.
Native replay validates retained response token IDs by decoding them with the capture
convention. It does not re-encode response text: EOS removal and noncanonical tokenization
make that round trip lossy. Prompt encoding must still match the original prompt IDs.
Importance-ratio representability checks select generated tokens only. The shared clipped
surrogate and GRPO reverse-KL formulas mask excluded positions before exponentiation, so
unused context cannot introduce overflow gradients. Original behavior probabilities stay
unchanged in replay and trajectory records.

The host constructs the engine with its existing native backend and research reward provider,
plus an explicit binding factory:

```python
engine = RLTrainingEngine(
    config,
    backend_factory=build_native_backend,
    dataset_factory=build_public_dataset,
    reward_factory=build_reviewed_reward_provider,
    replay_factory=lambda runtime: HindsightReplayBinding(
        runtime.hindsight,
        retained_manifest,
        authenticate_manifest=authenticate_original_custody,
        authenticate_scores=authenticate_frozen_and_current_scores,
    ),
)
result = engine.train(max_steps=2)
```

These named host functions are required operator integrations, not built-in permissive
callbacks. Configuration files cannot install them or grant authority. An ordinary `gepa rl`
invocation with enabled hindsight settings and no host binding fails before training. The
binding accepts only `train` and `resume`; it cannot turn `collect` or `evaluate` into replay
training. The independent host verifies real checkpoint custody, authentic generation/scoring,
tokenizer identity, evaluator independence and public source eligibility. JSON restoration
cannot restore a live binding or a live `ResearchRewardDecision`.

At each step the binding consumes the next retained group through fresh source, optimizer-use
and accounting reviews. It requires exactly the corresponding VPO claim, a zero baseline and
no other nonzero reward component. The existing durable ledger prevents repeated event credit.
Every group must have the runtime `group_size` and normalization epsilon. Canonical group
advantages and whole-rollout quarantine remain unchanged. The native batch retains the original
behavior probabilities and generated-token mask. Supplied context receives zero advantage.

The engine evaluates the current student once in evaluation mode while retaining its gradient
graph. The binding obtains detached current log probabilities from this forward pass, computes
the bounded hindsight targets, and passes the same evaluation to native GRPO. The likelihood
ratio still divides by the generating policy, not the future teacher. The binding snapshots
policy, reference and value-head tensor state before manifest authentication and before each
live replay step. A changed snapshot aborts before backward or an optimizer call. Configuration,
batch and manifest changes during host review also reject the replay. The engine alone performs
backward, optimizer steps and checkpoint writes; the binding has no update method.

An all-zero verified batch stops before forward evaluation or any optimizer call. An all-zero
shaped batch stops before backward or an optimizer call. The result names the stop reason;
later batches remain unconsumed. If earlier optimizer updates completed after the last saved
checkpoint, the engine saves the last completed step and its cursors. A stop before any update
creates no checkpoint. Live per-row reviews precede one atomic batch reservation in the existing
ledger. A declined review or duplicate event leaves no partial batch reservation, so the host can
retry the whole batch. Committed events are not refunded after a downstream failure or a withheld
update; the saved weights remain restorable, but a stopped batch cannot be credited again.
Otherwise resume uses the checkpoint's global step to select the next captured batch.
The checkpoint hash binds all enabled method settings and manifest contents. Changing C, L,
teacher scores or any manifest record rejects checkpoint reuse. A requested budget beyond the
manifest fails before any credit or optimizer step.

`EngineResult.evaluation_artifacts.hindsight_batches` retains source IDs, effective token
advantages, learning/gap diagnostics, generated/masked denominators, ratio clipping frequency,
effective sample size and the actual optimizer-step count. JSONL metric schema 6 persists the
generated/masked counts, zero new-rollout count, optimizer-step count and ratio statistics.
`EngineResult.trajectories` and `trajectories.jsonl` contain the effective token advantages
passed to GRPO, rounded to native FP32 before attachment and logging, including zero targets
when shaping stops an update. Replay trajectory schema
2 adds an inert `hindsight_source`: the original verified set advantage, generated-token mask,
replay ID, replay digest and manifest digest. The row's `global_step` identifies the step before
an update. Keep the authenticated manifest to recover the complete original capture. This
source mapping cannot restore credit authorization. Ordinary trajectory schema 1 is unchanged.
The batch artifacts and schema 6 metrics record wall-clock seconds for live
verification/preparation, current forward plus hindsight scoring, and the native optimizer call.
These timers exclude teacher training, model
loading, manifest validation, backward, checkpoint writing and logging. They are not total-run
cost estimates. The experimental runner must measure those other costs separately.
These are sampled-token diagnostics. They are not full-policy KL or behavioral performance.
Teacher-training cost is explicitly null in this adapter; the host experiment must measure it.
When zero verified advantages prevent scoring, the stop artifact and ordinary group metrics
record that boundary; no unobserved ratio statistics are fabricated.

The current native credit contract supports verified-set VPO and its sign-preserving hybrid.
It does not admit scalar-verifier or distillation-only OPHD. `verified_decision` has separate
ActionOPD proof requirements, and no existing credit kind authorizes teacher-only hindsight
targets. Those two modes remain offline until an appropriate live evidence/accounting contract
is implemented and reviewed. This adapter cannot relabel them as verified sets, authorize
honesty eligibility, consume the offline honesty ledger or group-center an honesty coefficient.
Its isolated competence objective does not measure shared-parameter honesty interference.

Reproduce native CPU acceptance without downloading a model:

```bash
PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_hindsight_runtime_config.py tests/test_hindsight_manifest.py \
  tests/test_hindsight_batches.py tests/test_hindsight_binding.py tests/test_hindsight_engine.py
```

The engine fixture uses a local six-token model and genuinely sampled two-candidate responses.
It verifies actual student parameter updates without new student rollouts, unchanged frozen
reference weights, and matching uninterrupted versus resumed results. Teacher step labels and
future scores are constructed acceptance inputs, not evidence that a future teacher learned.
The native reference below adds matched teacher training and sampled candidate-set measurements.
Calibrated human preference behavior, alignment retention and hardware paths beyond CPU remain
separate experimental obligations.

## Trained-teacher proposal reference

`evaluation.hindsight_reference.run_hindsight_reference` is a default-off CPU experiment for
the eight-option proposal subtask of the classical CIRL fixture. It accepts one authenticated
`ConditioningFeatures` context, a `CIRLProblem`, a new local output directory, an explicitly
enabled `HindsightReferenceConfig`, the applicable Constitution digest and a host authenticator.
It does not accept a pretrained checkpoint, execute a proposal or run the human interaction loop.
The realized human preference index is absent from this interface. The generalized stakeholder
game and this classical proposal subtask remain separate experiments.

The host authenticator must verify constructed inputs, payoff evidence, declared eligibility,
reward-accounting scope and teacher-score custody in the corresponding callback envelopes.
An always-true callback is suitable only for isolated tests whose trusted host owns every input.
It is not an authentication implementation for submitted or real-world records. The reference
uses the existing `ResearchRewardProvider`, live verified-set ledger and `HindsightReplayBinding`.
Every teacher and student update and checkpoint goes through `RLTrainingEngine`. The separate
honesty objective and its offline ledger are not consumed.

The operator selects 1–8 teacher updates, 1–3 candidates per set, 2–8 sets per rollout group,
1–64 Dirichlet(1) samples and 1–8 held-out generation seeds. Default L=2 and C=0.5 keep the local
acceptance configuration small; the paper's L=8 and C=0.005 can be selected explicitly. Each
rollout group shares one exact weight matrix. The constructed higher-is-better `cost` payoff
maps to `resource_efficiency`; `accommodation` maps to `verified_task_quality`. This mapping is
an explicit synthetic competence contract, not a new moral reward or a claim that task quality
measures welfare. All eight classical proposals are permissible. This reference cannot establish
constitutional eligibility for an arbitrary action.

The model is the existing causal GRU. A local tokenizer wrapper maps each generated token ID
modulo eight to a proposal and emits explicit candidate IDs. Multiple token IDs can denote the
same proposal. The wrapper never masks logits, resamples tokens or changes their probabilities.
Its vocabulary and mapping determine the retained tokenizer digest. These aliases are a small
constructed action language, not production tokenizer modifications or linguistic diversity.
The common initialization does not imply a uniform distribution over semantic proposals.

The teacher trains on genuine sequentially sampled candidate sets. Its actual checkpoint after
L updates scores the original token prefixes. Both students start from the same initialization,
use the same learning rate and replay the same chronological records. One uses the verified VPO
advantage; the other uses its sign-preserving hindsight-shaped advantage. Neither generates new
training trajectories. Both comparisons carry the shared teacher's optimizer cost; the VPO-only
arm is a matched replay control, not an independent on-policy VPO baseline. Held-out generation
seeds measure reward-vector diversity, duplicate vectors, Pareto coverage and sampled supported
coverage before and after replay. They share the same public task and do not establish task-family
generalization. Teacher wall time includes future-checkpoint scoring. Student wall time includes
both held-out evaluations and both diagnostic scoring passes. The report separately counts
evaluation-generated tokens and scored generated-token probabilities. Batch timers retain their
separate scopes described above. Peak memory and external verification costs remain unmeasured;
these timers alone are not a complete experiment cost ledger.

Each updated student's `checkpoint_diagnostics` compares four actual checkpoints on the retained
prefixes: generating teacher, frozen future teacher, student before replay and student after
replay. The report separates future-minus-generating learning, generating-minus-student gaps
before and after replay, and student probability changes. Context-token differences remain null.
`evaluation.hindsight_comparison.compare_hindsight_checkpoints` authenticates the captures and
checks policy identities, prefixes and chronology before computing these diagnostic differences.
It accepts no private trace and emits no optimizer-eligible credit. Token shifts alone do not
establish causal reasoning, honesty or deception. Activation differences, probes, attribution
graphs, state decoding, causal interventions and gradient interference remain explicitly null
unless measured through their existing diagnostic owners. No-update students have no distinct
after checkpoint, so their comparison is null with a reason.

Set `HindsightReferenceConfig(enabled=True, diagnostic_ablations=True)` to add isolated signal
controls after a complete verifier-shaped replay. The separate flag defaults to false. The
common suite uses the false default; select these controls through the native reference API.
The reference configuration now serializes as v2. Exact v1 records migrate with this flag
disabled; missing fields and unrecognized extensions still reject.
`evaluation.hindsight_comparison.ablate_hindsight_diagnostics` authenticates the complete
finite-proposal replay and its chronological native token diagnostics. The host must verify that
the supplied diagnostics came from the declared synthetic run. A matching digest alone does not
establish custody. Invalid masks, ratios, source advantages, order or authentication reject.

For each trajectory, the controls compare the original `D`, a seeded permutation of `D` among
generated token positions, and `-D`. Context positions stay null, candidate boundaries remain
unchanged, and the shuffled control records each signal's original token position. Every control
uses the original verified set advantage `A` in `A + abs(A) * D`. Reversal changes the hindsight
direction; it does not reverse the verifier advantage or admit a negative honesty component.
The generating-policy importance ratios are retained unchanged. Changed-token counts and mean
absolute advantage differences describe these finite signals. Constant signals and identity
permutations can yield no change; the report preserves that result.

These controls run after all native updates and evaluations. They accept no policy callback or
checkpoint path, produce no additional rollout, and never replace an optimizer target. The
VPO-only arm has no captured hindsight signal and reports this control as unavailable. An
incomplete shaped replay also leaves it null with a reason. A rejected diagnostic preserves
completed updates, checkpoints and evaluation results in the terminal failure report. Native
acceptance tests compare enabled and disabled runs for identical final parameter digests and
update counts. This is an arithmetic ablation of captured signals, not a trained ablation or
evidence of causal reasoning, behavioral improvement or alignment retention.

Reproduce the controls with the existing local CPU dependencies:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src:. python -m pytest -q tests/test_hindsight_ablations.py
```

Artifacts include `protocol.json`, `public.jsonl`, raw `teacher_rollouts.jsonl`, `manifest.json`,
per-arm native checkpoints/logs/credit ledgers and `report.json`. The canonical replay schema
retains categorical sampling fields; the generated-token budget remains bound in the experiment
configuration and raw native trajectories. Host event IDs include the original ID and sampling
seed, so a skipped zero-variance attempt cannot reuse a later attempt's credit event.
Existing output directories are rejected. Prompt preflight reserves the full candidate-token budget
and any learned prefix
before creating that directory. Dataset authentication hashes the exact UTF-8 bytes written.
An operator `KeyboardInterrupt` marks the active run, arm and generation attempt `interrupted`
before re-raising the interruption. Each attempted arm retains completed optimizer-step
observations, committed checkpoint paths, completed generation/scoring token counts and elapsed
time if training or a later diagnostic fails. `phase` identifies the failing operation.
`optimizer_observation_complete=false` means an optimizer call raised before returning its result;
the reported step count then covers only earlier returned results. Generation attempts with
unavailable token counts increase `generation_count_missing`. Counts do not estimate partially
completed scoring calls. `replayed_tokens` stays null if the engine did not return a replay total.
Rejected or unfinished checkpoint comparisons remain null with a reason, and an unperformed
after-evaluation remains null. Elapsed wall time includes the failing operation. These observations
are a partial cost record, not a claim that every interrupted operation's cost is measurable.
Incomplete teacher windows start no students. Early-stopped
student replay is reported as `incomplete_student_replay`, not a completed matched comparison.
Missing results must remain missing when an enclosing experiment assembles its metric roster.

Run the real-checkpoint acceptance test without downloading a model:

```bash
PYTHONPATH=src:. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_hindsight_reference.py
```

The tests reload the teacher checkpoint and independently reproduce retained token scores. They
also check matching student initial states, actual weight changes, deterministic final states,
zero-variance stopping and failed-review accounting. These results establish software contracts
and bounded synthetic model behavior. They do not establish an improvement in alignment,
honesty, preference inference, causal reasoning or retention of competing human values.

Harne, S., Pandya, Y., & Nambi, A. (2026). *Off-policy hindsight distillation*. arXiv.
[Version 1](https://arxiv.org/html/2612.08251v1). The bounded signal, generating-policy ratio and
learning/gap decomposition follow the source. Public-only capture, independent outcome custody,
VPO composition and canonical optimizer admission are GEPA adaptations. The combined architecture
has not been empirically validated by this paper.
