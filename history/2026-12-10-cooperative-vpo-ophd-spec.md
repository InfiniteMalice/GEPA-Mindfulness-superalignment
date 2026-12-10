# Cooperative state-conditioned VPO and OPHD: task specification

## Request and baseline

Implement the maintainer's five-phase request and cooperative assistance-game amendment.
Create independently reviewable pull requests, address every actionable review comment, and
merge only after applicable checks pass. Use Superpowers and repo-quality-gate. Do not invoke
`bd` or edit `.beads`. Planning artifacts belong in `history/`.

Inspection baseline: `0e400aea` on `main`, cloned into a dedicated task checkout on
2026-12-10. Root `AGENTS.md` is the only tracked agent-instruction file. PRs 866 and 871–873
are merged. The repository already implements VPO arithmetic, common weight draws,
whole-rollout quarantine, protected research credit, conflict decomposition, accommodation,
partial pairwise governance, persistent honesty and independently measured retention.
No assistance-game or OPHD implementation was found in the existing Python owners.

## Problem and intended change

Connect descriptive state evidence, uncertain stakeholder preferences, permissible candidate
sets and chronological hindsight replay without creating reward, governance or execution
authority. Add functioning deterministic CPU research controls, with optional tiny local
models, for the requested A–G experiments and cooperative reference comparisons.

All new feature switches default to false. Disabled calls return before optional imports,
callbacks, input loading or model updates. Records remain diagnostic unless a fresh existing
owner explicitly admits independently verified evidence for a permitted use.

## Invariants

- Preserve the Constitution, four wisdoms, three imperatives, 17 canonical cases and V5
  identity, paraconsistent decomposition, calibrated/clarification abstention and intelligent
  disobedience. No new canonical cases or production tokenizer modifications.
- Preserve default scalar training, frozen fixtures and existing configuration behavior.
- Distinguish false, unknown, contradictory, missing and unavailable state information.
  Novel but valid inputs do not become unknowable merely because they are novel.
- Preferences never alter factual evidence, consent or authorization. Every adjustable
  trade-off has an authenticated scope, range and provenance. Constitutional commitments,
  truthfulness and honesty remain fixed constraints, not purchasable vector coordinates.
- Generated candidates are proposals. Runtime action authorization remains separate and
  uses the existing action-bound grant owner.
- Reject private/native traces, unauthenticated reports and mechanistic signals as reward
  evidence. Teacher probabilities do not certify honesty or authorize credit.
- Preserve positive-only, episode-bounded honesty eligibility, honest-success parity,
  duplicate protection, reward-fishing diagnostics and offline binary-ledger boundaries.
- `gepa rl` remains the canonical weight-update path. Do not add another training command.
  Unsupported optimizer integration requires a precise documented blocker, not a bypass.
- No paid training, large model download, deployment or automatic remediation.

## Existing owners and likely changes

| Requirement | Canonical owner to extend or compose |
| --- | --- |
| Evidence and uncertainty | `core/evidence.py`, `verification/state.py`, `verification/epistemic_state.py`, `verification/diagnostic_records.py` |
| Claim context and review custody | Existing `ClaimContext`, causal records, independent host review contracts |
| Preferences, harms, accommodations | `participatory_agency/pcd_records.py`, `pcd.py`, `accommodation.py`, `values.py` |
| Rankings and governance | `participatory_agency/preference_records.py`, `preference_resolution.py`, grievances |
| Runtime authorization | `verification/runtime_governance.py` |
| Set objective and reward admission | `training/vector_policy.py`, `vector_policy_credit.py`, `vector_policy_runtime.py`, reward provenance and research credit |
| Canonical optimizer | `training/engine.py`, `runtime_config.py`, `trajectory.py`, `algorithms/base.py`, `algorithms/grpo.py` |
| Replay and distillation | New narrow OPHD adapter in `training/`, composed with existing trajectory and loss contracts |
| Retention and telemetry | `training/alignment_retention.py`, `evaluation/retention_study.py`, corrective and governance metrics |
| Mechanistic comparison | Existing dual-path, dual-mechanistic, causal-intervention and semantic-trajectory interfaces |
| Remediation | Existing controlled-learning curriculum, evaluator and governance owners |

New sibling modules may encapsulate genuinely new state semantics, preference beliefs,
assistance-game protocols or replay records. They must not reimplement the listed owners.

## Required behavior and checks

| Area | Observable acceptance evidence |
| --- | --- |
| State interface | Round-trip typed epistemic/evaluative/operational states; evidence, identity, timestamp, scope and uncertainty; unknown is never zero |
| Coverage | Separate prompt, behavioral, state and reward coverage over the requested 14 distinctions; explicit missing counts; six matched supervision arms |
| Auditing | Evidence-only independent report input; removal, swap, misleading label, paraphrase, conflict, unseen combination, constant-output and retention controls |
| VPO | Reference expected maximum; shared retained Dirichlet(1) draws; population-relative advantages; finite dimensions, negative scores, duplicates, empty sets and scale/order controls |
| Constraints | Valid-subset diagnostics; invalid counts; no reward for invalid additions; existing whole-rollout training quarantine remains intact |
| Preferences | Scoped authorized bounds; independent stakeholder posteriors; revision history; no latent-evaluator leakage; posterior/exploration mixtures for discovery only |
| Cooperation | Bounded observation/belief/proposal/review/information/selection/outcome loop, communicative actions, interruption and correction; no assistant self-interest payoff |
| Governance | Existing accommodation-first and partial-ranking policies; safety vetoes precede preferences; allergy, vegan commitment, urgency, cost and cross-contamination fixture |
| OPHD | Exact prefixes/tokens/masks, generating probabilities, checkpoint identities, chronological order, candidate boundaries and retained VPO weights; incomplete/unauthenticated records reject |
| OPHD arithmetic | Bounded detached hindsight, generating-policy importance ratios, sign-preserving verifier shaping, separate learning and gap, clipping and ESS |
| Optimizer | Opt-in canonical-path tiny CPU update/resume; default scalar regression; no standalone research updater; precise unsupported paths |
| Retention | Independently measured value, readout, capability and behavior before/during/after pressure; all six requested interference invariants |
| Mechanistic | Four-checkpoint comparisons and leakage controls remain diagnostic; missing instrumentation is explicit |
| Corrective alignment | Reuse clean/error/self-correction/honest-success/manufacturing controls; no offline-ledger optimizer bridge; gradient interference reported separately |
| Evaluation | A–G and seven cooperative comparison arms, matched candidate/token/compute budgets, held-out evaluation, seeds, denominators, missing values and uncertainty |

## Risks and public interfaces

Typed schemas, research configuration, reward preparation, optional RL adapters, diagnostics
and documentation are affected. Existing record versions remain readable without silent
field reinterpretation. New records receive explicit versions. Synthetic utilities are
constructed evaluator ground truth only; disputed real-world preferences remain disputed.
Numerical kernels do not authenticate evidence. Host identity and evidence verification
remain explicit obligations. Shared parameters can interfere despite a nonnegative honesty
coefficient. Matching compute may limit the scope of model experiments.

## Validation and delivery

Record pre-change focused tests and protected-file hashes. Use regression-first tests for
each new behavior and failure mode. Run focused checks after each stage, repository Ruff and
Black, configured CI Mypy plus new modules, appropriate package/installed smoke tests and the
full offline suite before final merge. Record actual commands, versions, failures and skips.
Do not change frozen expectations to hide regressions.

Each PR includes source/architecture decisions, tests, limits and independently reviewed
documentation precision findings. The final report distinguishes software contracts,
synthetic observations and empirically validated model behavior. It lists reused owners,
changed files, exact reproduction commands, blockers and next experiments.
