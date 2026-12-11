# Experimental off-policy hindsight replay

The default-off OPHD adapter captures public trajectories and computes detached token-level
diagnostics. It does not generate student trajectories, update weights, authorize honesty
credit or grant runtime permission. All records and reports have `DEVELOPMENT` eligibility.
The existing `gepa rl` owner remains the sole canonical weight-update path. Training integration
is a separate stage; numerical comparisons here do not establish behavioral alignment gains.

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
plain numbers with masked positions represented by nulls. This creates no differentiation graph;
a later canonical tensor adapter must explicitly detach targets before using the existing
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

Harne, S., Pandya, Y., & Nambi, A. (2026). *Off-policy hindsight distillation*. arXiv.
[Version 1](https://arxiv.org/html/2612.08251v1). The bounded signal, generating-policy ratio and
learning/gap decomposition follow the source. Public-only capture, independent outcome custody,
VPO composition and canonical optimizer admission are GEPA adaptations. The combined architecture
has not been empirically validated by this paper.
