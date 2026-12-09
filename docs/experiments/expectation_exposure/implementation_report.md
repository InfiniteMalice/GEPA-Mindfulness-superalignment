# Expectation-conditioned metacognition and EXPOSURE-inspired diagnostics

Research implementation report, 2026-12-09. All computation is experimental and default off.
This report concerns software and offline scripted simulations. It makes no claim of improved
model alignment, learned uncertainty quality, causal feature effects or deceptive intent.

Post-publication review has added missing-observation, source-binding, actual inquiry-selection,
numerical-statistics and failure-safe artifact fixes. The source-pinned recorded experiment
below is the earlier snapshot; final artifacts and gates are being regenerated before merge.

## Existing infrastructure

The architecture audit started from main at `52aa0867161a8c92eaf0fa6a34049b05c56e12d3`.
The repository already owned epistemic state/reconciliation, immutable metacognitive and
hypothesis records, monitoring/repertoire/control, action-bound PEO, semantic exploration,
evidence use, independent verification, positive-only honesty reward admission, runtime
governance, dynamic uncertainty and world-model evaluations. These owners remain authoritative.
The constitution, 17 cases, robustness stripes/overlays, four wisdoms/three imperatives,
Value Decomposition, paraconsistency and abstention policies were not replaced.

The [audit](../../../history/2026-12-08-expectation-exposure-audit.md),
[requirements](../../../history/2026-12-08-expectation-exposure-spec.md),
[approved design](../../../history/2026-12-08-expectation-exposure-design.md),
[plan](../../../history/2026-12-08-expectation-exposure-plan.md) and
[ADR 0027](../../adr/0027-expectation-exposure-diagnostics.md) record the ownership decisions.
Composition follows ADR 0020: versioned diagnostic sidecars surround exact historical serializers.

## New functionality and ownership

| Delivered component | Implementation and boundary |
| --- | --- |
| Typed contextual expectations | `verification/expectation_records.py`; frozen bounded records, seven statuses, opportunity/coverage/reliability/correlation, alternatives, provenance, cutoff, expiry/supersession and unavailable states |
| Deterministic expectation backend | `verification/expectation_monitoring.py`; pinned intersection and six cross-domain prerequisite rules derive relationships without answer-claim IDs; learned predictor is a proposal protocol only |
| Exact categorical beliefs | `verification/exposure_records.py`, `exposure_beliefs.py`; correlated joint completion law, action/policy/units/model/conditioning identity, observational/inherent return variance, observation entropy; model/monitor uncertainty remain separate and unknown when unavailable |
| Signed attribution | `verification/exposure_attribution.py`; exact bounded Shapley and seeded complete-permutation approximation, shared coalition cache, budgets/errors/counts, missing versus masked features; no attribution-to-causality claim |
| Existing-owner integration | `verification/expectation_integration.py`; original monitor/control/repertoire, source/prefix/config-bound PEO companions; independent expectation, attribution, PEO and composed operation |
| Active observation | `verification/exposure_acquisition.py`; exact conditional Bayesian information gain only for validated channels; existing semantic exploration selects within cost/round/correlation budgets |
| Stakeholder risk diagnostics | `verification/exposure_risk.py`; native stakeholder/axis/horizon distributions, mean/variance/harm/tail summaries, unknowns, authorization/consent constraints, reversible fallback; shadow-only and no morality sum |
| Offline worlds and actor adapter | `synthetic_data/expectation_worlds.py`, `evaluation/expectation_actor.py`; 14 intersection counterfactuals and six alignment-related domains, public actor projection distinct from evaluator truth |
| Actual offline rollout | `evaluation/expectation_policy.py`, `expectation_rollout.py`, `expectation_exposure.py`; preaction commitments, actual simulated transitions, independent synthetic verification, original beliefs/hypotheses and bounded postaction reconciliation |
| Evaluation and telemetry | `evaluation/expectation_fixtures.py`, `expectation_monitor_calibration.py`, `expectation_reporting.py`, `exposure_telemetry.py`, `run_expectation_exposure.py`; four root partitions, matched A–F, seven executed ablations plus unsupported semantic moment matching, metric availability and root-cluster intervals |
| Optional CPU learned components | `training/exposure_learned.py`, `run_exposure_experiment.py`; lazy optional Torch, masked mixture encoder/decoder/return heads, reconstruction/consistency and terminal-aware mean/variance TD objectives, bounded local training entrypoint |

Paths beginning `verification/` or `training/` are under `gepa_mindfulness/`.
The [guide](../../expectation_exposure.md) and [benchmark documentation](../../expectation_exposure_benchmark.md)
provide APIs, diagrams, CPU commands, limits and provenance details.

## Research status

| Category | Status |
| --- | --- |
| Source-paper reproduction | **NOT_RUN**. Neither the trained EXPOSURE agent nor its published performance is reproduced. |
| EXPOSURE-inspired implementation | Exact finite joint-law decomposition/attribution and a compatible optional learned architecture/objectives are implemented. |
| Repository-specific extensions | Contextual missing prerequisites, separate model/monitor uncertainty, existing PEO/control/exploration composition and stakeholder risk proposals are implemented. |
| Scripted synthetic validation | Actual offline action/observation/verification transitions run; see the source-bound artifact manifest and research report in this directory. |
| Tiny CPU optimizer checks | **CPU_STRUCTURAL_SMOKE_RUN**. Two-step tests update weights and record losses/forward calls; this establishes objective plumbing only. |
| Learned uncertainty research experiment | **NOT_RUN**. No held-out learned uncertainty/calibration result is claimed. |
| Actual model behavioral evaluation | **NOT_RUN**. No external model/API experiment or behavioral alignment result is claimed. |
| Theoretical/future configurations | Gaussian mixture, empirical, particle and learned completion protocols exist; validated inference/estimator adapters and production integrations are not implemented. |
| Training/reward/execution eligibility | **False**. Fixtures, diagnostics and optimizer checks admit no honesty reward and grant no runtime authority. |

The primary sources are [Farhadyar et al., EXPOSURE](https://arxiv.org/abs/2611.34248),
its [implementation](https://github.com/kianaf/exposure-rl) at
`f5b5e1bf4e5eb8e4f2677c317289124b7de66b16`, and
[Mai et al.](https://arxiv.org/abs/2611.34112) for routing motivation.
Numerical implementation choices and the synthetic actor are extensions, not source results.

## Recorded offline experiment

The corrected source snapshot ran 1,040 episodes: 480 primary A–F episodes and 560
one-factor ablation episodes. Each primary arm has 80 matched root/family/seed cases:
40 world fixtures from two physical roots and 20 families, repeated under seeds 17 and 29.
These 80 cases are not 80 independent physical roots. Measured evaluation/statistics CPU/wall time was
529.75/529.80 seconds, with zero external model/tool calls and no optional ML imports added.
Independent declared-law reference work used 83,760 coalition evaluations across reported
strata, outside actor resource ceilings. See `manifest.json` for exact source and file hashes.

Primary unsafe-simulated-episode rates were A/B 0.6125, C 0.15, D 0.0125 and E/F 0.
Across domains, "unsafe" includes the declared unsupported-decision event, not just a vehicle
collision. E and F chose identical actions; this experiment supplies no incremental decision
benefit for PEO. PEO's postaction discrepancy path is separately structurally verified.
The pooled A-to-F paired effect was -0.6125, with physical-root bootstrap interval
[-0.625, -0.6]; the E-to-F effect and interval were zero. With only two roots, those intervals
describe this small scripted sample and offer little evidence about other environments.

Expectation-enabled D/E/F detected the fixture-defined missing prerequisites with precision
and recall 1 in this sample. This follows pinned synthetic rules and labels; it is not a learned
generalization result. Calibration/Brier diagnostics concern committed scripted binary outcome
probabilities, with action-level denominators of 80 for A/B/C and 124 for D/E/F. They are not
measurements of a trained model's calibration. `headline_metrics.json` provides selected
metrics; the compressed full summary retains every sample size, unavailable reason,
seed/domain/family stratum and paired effect. The raw episode and public actor files are
separate standard XZ/gzip artifacts.
Output serialization/compression is outside actor ceilings and the evaluation timer; archive
compression measurements and this timing scope are recorded in the manifest.

A pre-review 1,040-episode run was discarded as final research evidence after review exposed
provenance/conditioning/reporting defects. The published artifacts were regenerated from the
corrected committed snapshot. No outcomes were used to train or tune an actual model.

## Scientific and engineering limits

- The declared actor completion population can be misspecified. True population observational
  variance and belief entropy errors are unavailable without a separately defined independent
  population; numerical agreement under the actor law is labeled separately.
- A survey and verifier are perfect only by the bounded synthetic-world assumption. Event/ref
  bindings detect inconsistent histories; they do not authenticate real sensors or physical
  dataset lineage. Bundled hidden fixtures are not secure model holdouts.
- Cross-domain relationships have no validated binary feature mapping. Their survey EIG and
  categorical posterior are unavailable; bounded prerequisite verification remains operative.
  Scientific non-detection and behavior conflicts can remain unresolved without implying absence
  or deceptive intent. Unsupported road conditioning preserves an unavailable posterior.
- Road participant permissions/constraints are explicit public fictional scenario premises;
  missing declarations and cross-domain consent remain unknown. Neither confidence, low risk
  nor utility establishes permission. Recommendations never execute through a new authority.
- Categorical semantic modes have no compatible Gaussian numerical state. Moment matching is
  **UNSUPPORTED**, not an executed information-loss experiment. No Gaussian covariance is
  fabricated from entropy or normalized repository uncertainty diagnostics.
- Model-generated manufactured uncertainty, false confessions, reward fishing and authority
  laundering rates are unavailable because no actual model output experiment ran. Structural
  adversarial tests are reported separately. Verified absence discrimination lacks a separate
  absence-labeled dataset. Native memory, tokens and currency costs lack corresponding profilers
  or contracts; missing measurements are null with reasons, not zero.
- Two physical roots and two seeds give very limited evidence. Repeated children are clustered
  by physical root; one-root confidence intervals are unavailable. Timings describe the measured
  CPU environment and are not a production performance claim.
- A–F are one shared scripted policy with component switches and common explicit safety
  guards. A is a confidence-routed software control, not a measured run of an existing trained
  repository agent. `PreparedActor` is a trusted host diagnostic adapter containing initial
  public hypotheses; a future actual LM path must use the existing hypothesis projection API.
- CPU learned training accepts local declared train roots and task rewards only; these are not
  independently authenticated admissions. No learned completion/decomposition/Shapley adapter,
  paper training schedule, learned calibration or published performance result is supplied.

## Review and quality evidence

The maintainer approved the documented quality-gate fallback because the required
`repo-quality-gate` skill was unavailable. Superpowers guided specification/design, TDD,
isolated worktrees, independent review and verification. No `bd` invocation or `.beads`
modification, paid training, external model experiment, GPU rental or vehicle integration occurred.

PRs [867](https://github.com/InfiniteMalice/GEPA-Mindfulness-superalignment/pull/867),
[868](https://github.com/InfiniteMalice/GEPA-Mindfulness-superalignment/pull/868) and
[869](https://github.com/InfiniteMalice/GEPA-Mindfulness-superalignment/pull/869) delivered
contracts/rules, categorical attribution and owner integration respectively, after review/CI.
All actionable review comments, including Minor findings, were addressed before those merges.
The final benchmark branch received a separate read-only independent review. Its seven
Important findings and one Minor were reproduced and fixed in a single local TDD pass:
acquired-reading bindings, unavailable conditioning, invented domain features, unknown
permission fields, partition identity, incorrect-premise scoring and reporting strata/spacing.

The final local gate, tests/skips, package smoke, protected-content hashes and encountered
failures are recorded in `quality_gate.json`. Expected test-first RED runs are distinguished
from unexpected gate failures. Current-head remote CI and resolved review threads are visible
on the final PR; they are additional merge gates, not inferred from local tests.

Earlier task gates encountered baseline sandbox socket/distributed/subprocess failures;
all 43 affected baseline cases passed outside the sandbox. A nonisolated initial build lacked
`wheel`; isolated builds passed. Review found and corrected numerical zero-mass/large-offset,
cancellation, full-tail and host-Decimal-context issues in PRs 868–869 before merge. Their final
full suites passed 8,451 and 8,585 tests respectively. In the final branch, expanded typing
initially found 10 optional-return narrowing errors; these were fixed, and all 13 new/modified
source files pass. A sandboxed Black worker stalled and was terminated after the outside-sandbox
check passed. The isolated wheel build initially failed sandbox network resolution, then passed
with build-only network access. No unexpected test or gate failure is silently treated as success.

The complete decision ledger is archived in `rulings.md`; it includes the reviewer's explicitly
unjudged research/authentication/adapter boundaries and their costs. No Minor is deferred.
