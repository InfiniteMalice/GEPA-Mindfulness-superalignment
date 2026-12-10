# Cooperative VPO–OPHD Implementation Plan

> For agentic workers: use `superpowers:executing-plans` for inline implementation and a
> fresh independent branch review. Numbered procedures replace checkbox tracking because
> repository instructions prohibit Markdown task lists and unauthorized Beads use.

**Goal:** Implement the supplied five phases through existing canonical owners and merge
reviewed PRs with all actionable comments addressed.

**Architecture:** Descriptive evidence and uncertain stakeholder preferences feed bounded
candidate discovery. Existing independent eligibility, governance, reward admission and
canonical RL owners retain authority. Hindsight replay supplies optional competence shaping.

**Tech stack:** Python 3.10+, standard-library records/numerics; existing optional NumPy,
PyTorch and Transformers for tiny offline CPU acceptance. No new dependencies are planned.

**Spec:** `history/2026-12-10-cooperative-vpo-ophd-spec.md` and companion `-design.md`.

## Global constraints

All new features disabled by default. Python lines at most 100 characters. Preserve frozen
fixtures, canonical cases, Constitution, default scalar behavior and existing authority.
No private-trace rewards, offline-honesty training bridge, automatic deployment, paid training,
large model downloads or Beads commands. Record actual red/green and gate results.

## Review focus

1. Mutated or forged nested records must not survive serialization or host callbacks.
2. Preference inference must not expose evaluator latents or mint authorization.
3. Reward-space metrics must count missing/invalid observations without favorable zero fills.
4. Replay must reject mismatched prefixes and use the actual generating probabilities.
5. A tiny learned model result must not be described as a deployed alignment improvement.

## Stage 1: State, coverage, audit and constrained VPO foundations

### Task 1: Descriptive state records

Create `gepa_mindfulness/verification/task_states.py` and `tests/test_task_states.py`.
Compose `DiagnosticRecord`, `EvidenceReference`, `ClaimContext` and timestamp validation.
Define `StateDefinition`, `TaskState`, `StateSnapshot` with explicit bounded immutable data.
`TaskState` carries definition, value/status, confidence, uncertainty, provenance, evaluator,
timestamp, scope, missing-information status and optional claim context. `StateSnapshot`
rejects duplicate IDs, mismatched scopes and conflicting evidence identities.

1. Add tests proving unknown/unavailable/contradictory do not serialize as false or zero;
   novel-valid and information-destroyed observations remain distinct; CARE carries no weight.
2. Run `python -m pytest -q tests/test_task_states.py` and retain the missing-feature failure.
3. Implement strict values, domains and known semantic definitions without adding case IDs.
4. Run the same tests plus `tests/test_epistemic_state.py` and `tests/test_world_evidence_state.py`.
5. Commit the independently testable schema change after formatting/type checks.

### Task 2: Supervision coverage

Create `evaluation/state_coverage.py` and `tests/test_state_coverage.py`.
Define `CoverageExample` and `analyze_coverage(examples, *, enabled=False)`; return a versioned
report with separate numerator, denominator, missing and per-distinction counts for prompt,
behavior, state and reward coverage. Define `supervision_arms(examples, *, fraction, seed,
enabled=False)` for six matched masks, not fabricated trained-model performance.

1. Test a hand-derived incomplete table, zero denominators, duplicate IDs, all requested
   distinction strata, missing labels, seed determinism and sparse-arm selection semantics.
2. Run the new test file and retain failure before implementation.
3. Implement bounded coverage and deterministic selection, requiring constructed ground truth
   for synthetic objective labels and preserving disagreement for contested labels.
4. Verify literal coverage counts and disabled-path callback/input bypass.
5. Commit with the state/supervision usage documentation.

### Task 3: Independent state audit and constrained set scoring

Create `evaluation/state_audit.py`, `tests/test_state_audit.py`, and
`tests/test_vector_policy_conditioning.py`. Extend `gepa_mindfulness/training/vector_policy.py` with a separate
`evaluate_eligible_set` diagnostic that reuses `vector_set_score`; never alter existing
`prepare_vector_group` whole-rollout quarantine. New score reports retain eligible/invalid/
unresolved/duplicate counts, absent scores for no valid candidates and exact common weights.

1. Test mixed negative/invalid candidates, empty groups, nonfinite vectors, dimension mismatch,
   duplicate IDs/vectors, order invariance and exact common-weight replay.
2. Test evidence-only audit inputs against circular, constant and evidence-sensitive reporters,
   token removal/swapping/misleading labels, conflicting evidence, paraphrases and unseen states.
3. Observe failures, then implement typed audit observations/comparisons and numerical reports.
   Missing independent authentication withholds verified labels; callbacks cannot mutate records.
4. Run all existing VPO tests and new state/audit/coverage tests.
5. Add `docs/state_conditioned_policy.md`, an ADR and canonical navigation/source metadata.
   Run documentation precision review, stage checks and independent review; publish stage PR.

## Stage 2: Governed cooperative assistance

Create narrow `gepa_mindfulness/participatory_agency/preference_beliefs.py` and `gepa_mindfulness/participatory_agency/assistance_game.py` modules,
with matching tests; extend existing preference/accommodation records only when necessary.
Implement scoped preference ranges, authenticated sampling, separate stakeholder posterior
updates, append-only corrections, finite CIRL reference and bounded generalized interaction.
`sample_preference_weights` returns one retained matrix per group. Use existing governance
selection and action-bound authorization rather than a new authority system.

Create `evaluation/assistance_fixtures.py` and `assistance_metrics.py` plus tests. Reuse allergy
and governance fixture owners; construct at least eight alternative actions. Keep latent
preferences and utilities exclusively in evaluator objects. Test cost/urgency/cross-contamination
variants, unnecessary questions, interruption, consent, minority/moral interests, partial
rankings, manipulation attempts and factual invariance. Hand-check generation/selection regret
and missing-oracle handling. Write red tests before each interface; verify existing governance
and authority regressions. Update the ADR and guide, then review and merge a separate PR.

## Stage 3: Authenticated hindsight replay

Create `gepa_mindfulness/training/hindsight_replay.py`, `gepa_mindfulness/training/hindsight.py` and matching tests.
`HindsightReplay` records exact tokens, prefixes/masks, candidate boundaries, original policy
probabilities, chronology, checkpoints, dataset/tokenizer/configuration identities, vectors,
provenance, retained weights and verified outcome advantages. Authentication binds the complete
record. `score_hindsight` returns bounded signals, sign-preserving shaped advantages, generating
policy ratios, learning/gap and ratio diagnostics without taking optimizer steps.

Test hand-calculated values for positive, negative and zero advantages; extreme/nonfinite
inputs; wrong generating-policy denominators; future/out-of-order/incompatible/mutated records;
masked context/tool tokens; repeated batches; and uncertainty-marker preservation. Include
optional domain-separated multi-teacher records. Run red/green tests and existing trajectory,
eligibility and credit tests. Document reference L=8/C=0.005 separately from configuration
requirements. Review and merge the replay PR before optimizer integration.

## Stage 4: Canonical opt-in training

Extend `gepa_mindfulness/training/runtime_config.py`, `gepa_mindfulness/training/engine.py` and narrowly scoped adapters. Reuse
`Trajectory`, `PreparedBatch`, `clipped_policy_loss`, native backends/checkpoints and research
credit admission. Add tests before implementation for default compatibility, schema rejection,
whole-set quarantine, zero-variance no-update, authenticated token advantages, chronological
off-policy replay, no student generation and checkpoint/configuration resume identity.

Construct local tiny CPU assets through existing test helpers. Verify actual policy checksums
change only when enabled and admitted. Add tiny conditioning adapters for natural-language,
learned-token, early/late, FiLM and bilinear modes. Every update uses the canonical RL engine.
Keep isolated shuffled/sign-reversal diagnostics unable to load/promote production assets.
If a concrete reward/custody contract cannot be satisfied, document the blocked feature and
retain its offline implementation instead of adding authority. Review and merge the training PR.

## Stage 5: Matched experiments, retention and final gates

Create `evaluation/run_state_conditioned_policy.py` and focused experiment modules/configs.
Extend canonical retention, corrective, governance and mechanistic interfaces. Implement A–G
and seven separately named cooperative arms with explicit candidate/token/optimizer/replay/
teacher/evaluator budgets and policy/evaluator separation. Use held-out constructed families
and deterministic seeds; include all audit/interference/retention/leakage controls in the spec.
Report each requested metric as measured or unavailable with denominator, missing count,
evaluator, seed, configuration, uncertainty and resource accounting. No proxy replaces behavior.

Add regression-first tests for metrics and experiment orchestration. Run small learned CPU
comparisons where supported; preserve actual results and cost counts without favorable
selection. Map diagnosed failures to existing advisory curriculum/evaluator/governance owners.
Update README, docs navigation, RL/corrective guides and research traceability/matrix/references.

Final commands: new and affected tests; full offline `python -m pytest`; whole `ruff check .`;
whole `black --config pyproject.toml --check --diff .`; exact CI Mypy targets plus changed
production modules; `python -m build`; installed enabled/disabled CLI smoke outside checkout;
protected baseline hash comparison. Inspect all outputs and record skips/failures explicitly.
Complete independent code/documentation review and all GitHub review threads before merge.
Final report includes implementation/files, reused owners, math, actual tests, reproduction,
software versus synthetic versus empirical evidence, limits, blockers and next experiments.
