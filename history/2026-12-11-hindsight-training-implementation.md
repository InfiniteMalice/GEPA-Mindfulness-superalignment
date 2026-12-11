# Canonical VPO–OPHD replay implementation detail

This refines Stage 4 of the cooperative VPO–OPHD plan. Use `superpowers:executing-plans`
and `repo-quality-gate`, with regression-first implementation and one independent review
of the complete stage. The user authorized implementation and reviewed PR merges. Preparation
can proceed on the reviewed Stage 3 tree; this stage must not merge before Stage 3.

## Scope and unchanged contracts

Integrate captured VPO-only and VPO-with-verifier-shaped OPHD batches through
`RLTrainingEngine`, the owner behind `gepa rl`. Reuse native GRPO, its clipped surrogate,
`Trajectory`, `PreparedBatch`, native checkpoint/resume and existing live research credit.
Do not add an optimizer loop or a CLI that updates weights independently. The existing
`vector_policy_runtime` protected trial remains available and unchanged.

The initial lane is explicitly enabled CPU FP32 full-weight PyTorch with native GRPO,
one gradient accumulation step, no actor service, no ActionOPD composition and no mixed or
distributed execution. Native checkpoint and SST contracts remain in force. Do not modify
default scalar configuration hashes or frozen fixtures. Absent or disabled replay settings
must not inspect host replay objects or change generation, scoring, batching or updates.

Scalar verifier-shaped and distillation-only OPHD remain available in the offline adapter.
The current live credit owner has no independently authorized hindsight-only credit kind.
Its `verified_decision` path has ActionOPD-specific proof requirements, while `verified_set`
requires a complete independently verified VPO source. This stage must not relabel teacher
agreement or scalar replay declarations as either credit kind. Document this exact admission
limit and exercise rejection. A future scalar integration must satisfy an existing appropriate
live accounting contract or receive a separately reviewed extension.

Neural conditioning and the matched A–G runners remain separate Stage 4/5 changes. This
stage supplies the canonical update route they can reuse; arithmetic alone is not behavioral
alignment evidence.

## Files and interfaces

Create `gepa_mindfulness/training/hindsight_runtime.py` for immutable runtime settings and
an explicitly supplied host replay binding. Keep offline mathematics in `hindsight.py` and
capture/window validation in `hindsight_replay.py`. Split native preparation into
`hindsight_batches.py` if needed to keep the module focused.

`HindsightTrainingConfig` is absent by default in `RLRunConfig`. Explicit enabled settings
bind mode, L, C, ordered domains, a complete manifest digest, fixed constitution digest,
student policy identity and
bounded model/logit budgets. Require L in 1..64; require finite positive C for hybrid scoring.
L=8/C=.005 remain reference examples. The initial two modes are `vpo_only` and
`vpo_verifier_shaped`; reject every unknown field, mode, incompatible runtime and non-Boolean
enable flag. A disabled section is omitted from canonical checkpoint identity, like existing
research settings. An enabled section, including the manifest digest, affects that identity.

`HindsightTrainingManifest` contains exact `HindsightReplay` captures and, only for the hybrid,
frozen `TokenScores`. Its export remains DEVELOPMENT. Bound the complete serialized manifest
to 4 MiB and 1,024 records. Require complete consecutive look-ahead windows starting at zero,
the configured domain order, one frozen teacher per domain/window, exact score bindings,
global replay/trajectory uniqueness and consistent evidence categories. Require explicit
TRAIN on the original captured trajectory; do not relabel the diagnostic wrapper. Require
every admitted record to have a verified VPO outcome and its complete vector source. Preserve
whole-rollout quarantine, shared weights, canonical advantages and original token arrays.

`HindsightReplayBinding` composes the manifest, independent authentication callbacks and the
existing `ResearchRewardProvider`. It is supplied explicitly to the engine through a new
optional factory; configuration alone cannot construct live authority or load arbitrary code.
The engine rejects an enabled method without its matching host binding. No host binding is
called on the disabled path. All callbacks receive detached, bounded, mutation-checked public
envelopes. Host authentication covers actual checkpoint custody, tokenizer/config identity,
source capture, original sampling probabilities, evaluator independence and supplied scores.

## Engine route and admission

Validate the live provider's exact configured policy, dataset snapshot digest and exclusive
`verified_set` coefficient. Before the first forward pass, bind the manifest to the runtime
settings and native backend. Require actual CPU FP32/full training and native GRPO settings;
check token vocabulary, prompt/response tokenizer round trips, aggregate logits and parameter
budgets. Source records must not contain held-out or native/private-trace material.

For each chronological replay step, retrieve its domain groups from the manifest instead of
calling `generation_backend.generate`. Every record retains its original behavior-policy
probabilities and public prefixes. Group identities, candidate boundaries and sampled weights
remain unchanged. The normal scalar branch retains its current code path.

Freshly score each exact original source through `ResearchRewardProvider`. Require live
`ResearchRewardDecision` objects bound to those exact targets and the configured policy;
reject copied JSON, foreign targets, nonzero baseline rewards, multiple credit claims, other
credit kinds or vector proofs that differ from the retained source. Existing durable event
accounting prevents cross-call reuse. Never group-center a separate honesty coefficient;
this initial isolated lane admits no honesty component or offline honesty ledger.

Prepare a `TrajectoryBatch` with retained generated-token masks and canonical VPO advantages.
Evaluate the actual current student once. Build current `TokenScores` from detached values
of that evaluation, using its actual policy checksum and chronological engine step. Hybrid
scoring authenticates the exact source/frozen/current/configuration envelope and calls
`score_hindsight`; VPO-only uses the verified set advantage unchanged and needs no future
teacher scores. Construct detached token targets, then pass the same current evaluation and
prepared mask to native GRPO. This prevents a second stochastic forward pass from changing
the numerator used for shaping. The denominator remains the original generating policy.

The engine owns backward, optimizer step, logging and checkpoint creation. Log source IDs,
effective advantages, clipping/ESS, generated and replayed token counts, and measured scoring
time without making those diagnostics optimizer authority. Report unavailable teacher-training
cost explicitly. Equal domain means are not silently substituted for token-weighted loss;
the initial native loss uses its existing mean over retained generated-token positions.

An entirely zero-advantage replay step must stop with an explicit no-update result before an
optimizer call, rather than applying weight decay or retained optimizer momentum. Later records
remain unconsumed. Do not silently skip chronology or claim a completed window in that case.
For mixed groups, zero-advantage groups remain recorded and contribute no policy target.
Rejected or incomplete groups fail before updates. No refund or new credit is minted for a
failed/unused admitted event.

Resume uses the existing global step and checkpoint configuration identity to choose the next
captured step. Resume must bind the same manifest and preserve frozen reference parameters.
Changing the manifest, teacher scores, C, L, domains or enabled mode must reject checkpoint
reuse. A request beyond the captured step budget must fail before replay or an optimizer step.

## Regression-first implementation sequence

1. Add configuration tests for absent/disabled compatibility, exact default hash, round trip,
   enabled hash changes, incompatible methods/runtime and unknown fields. Run them RED, then
   add settings, mapping/legacy translation and checkpoint identity support; run GREEN.
2. Add manifest/binding tests for complete multi-domain windows, missing/duplicate/held-out
   records, wrong teacher prefixes/checkpoints, mutation, authentication failure and byte
   budgets. Run RED, then implement bounded host binding with existing validators; run GREEN.
3. Add live-admission tests for exact proofs, zero baselines, durable duplicate accounting,
   whole-set quarantine, unrelated credit and honesty exclusion. Run RED, then implement
   native batch preparation over the existing provider; run GREEN with credit regressions.
4. Add tiny CPU engine tests using local model/tokenizer helpers: no generation calls, actual
   changed policy checksum, unchanged reference, true off-policy ratio, sign-preserving detached
   targets, generated/context masks, zero-variance no-update, chronological multi-step replay
   and interrupted/resumed equivalence. Run RED, wire the narrow engine branch, run GREEN with
   scalar PPO/GRPO, ActionOPD, VPO and checkpoint acceptance tests.
5. Update the ADR, RL guide and hindsight guide with host setup, exact admission limits,
   formulas, bounded runtime, no-update/resume behavior and reproducible CPU tests. Add a
   disabled configuration example without an executable authority callback.
6. Run full regression, Ruff, Black, changed and exact CI Mypy, wheel/sdist and installed-wheel
   enabled/default-off smoke. Inspect the full diff and protected baseline hashes. Request one
   independent review; reproduce and fix all findings, then publish and resolve every external
   review comment. Merge only after all required checks pass and Stage 3 has merged.

Review focus: source-to-credit binding, immutable checkpoint and token identity, duplicate
consumption after restart, all-zero chronology, and source mutation between forward and loss.
These tests establish software behavior on tiny local models. They do not establish model
honesty, deception detection, constitutional adherence or empirical alignment improvement.
## Independent review corrections

The stage review identified four pre-publication gaps. Reject both vector and outcome
evaluators that share the student identity before manifest authentication. Validate the
bounded native backend and snapshot all serialized policy, reference and value tensors before
the first host callback. Reject hybrid clipping ranges outside `(0, 1)` in configuration
validation, before any live credit use. Persist shaped trajectories, including no-update zero
targets, with a separate closed source mapping that retains verified advantages and masks.
Use a versioned extension of the existing trajectory log rather than a parallel log sink.

Regressions cover distinct outcome and vector evaluators, policy/reference/value parameters
and buffers, resume rollback, rejected configuration, exact optimizer/log target equality,
zero-shaped logs, and unchanged scalar logging. The initial full-suite run was interrupted
after 2,547 passes to apply the review fixes; it is not a completed validation run.

## Pull-request review corrections

PR #879 identified three additional boundaries. Shared replay validation now rejects vector
or outcome evaluators matching the generating/future teacher or current student, including
capture-service wrappers. Native replay compares decoded retained response tokens instead of
requiring a lossy text re-encoding. Importance-ratio checks select generated positions only;
the canonical clipped surrogate and GRPO reverse-KL mask context before exponentiation to
prevent excluded overflow gradients. Regression tests cover each rejection/acceptance boundary,
unchanged original probabilities, finite native gradients, and unchanged scalar PPO/GRPO cases.

## Atomic admission and completed-update persistence

The remaining PR review findings require four local corrections. The canonical credit
provider will prepare and review a bounded batch before the existing ledger reserves every
event in one SQLite transaction. Any declined review or duplicate event leaves the entire
batch unreserved. Existing committed reservations remain permanent; no refund or authority
token is introduced. The single-row provider and receipt schemas remain compatible. Replay
advances its cursor only after successful admission. Tests cover declines at each review
layer, retry, foreign reservations, and same-batch duplicate events.

Native admission will reject capture/backend mismatches before live credit review. Native
token targets will be rounded to FP32 before attachment and logging while verified source
advantages retain their original precision. On a zero-advantage stop after an update, the
engine saves the last completed step with its completed cursors unless already checkpointed.
A stop before any update creates no checkpoint. CPU tests cover both zero-stop causes,
checkpoint restoration, no duplicate save, and exact loss/log target equality.
