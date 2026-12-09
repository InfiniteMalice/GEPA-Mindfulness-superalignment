# Offline expectation and EXPOSURE-inspired benchmark

This experiment runs a shared scripted actor through actual bounded synthetic transitions. It is explicitly enabled, CPU-only and separate from model behavioral evaluation. Passing these fixtures provides no evidence of improved model alignment, training eligibility, reward admission or execution permission.

The architecture audit, specification, approved design and ADR are [linked from the contracts guide](expectation_exposure.md). The [integration guide](expectation_exposure_integration.md) describes the existing controller, exploration, PEO, evidence and runtime owners. This benchmark adds no production controller, event type, hypothesis status, reward mechanism or runtime authority.

```mermaid
flowchart LR
    Roots[Evaluator root catalog] --> Train[Train-only scripted monitor calibration]
    Roots --> World[Hidden synthetic world]
    World --> Projection[Public actor projection]
    Projection --> Capture[Existing reasoning checkpoint and protected source capture]
    Capture --> Expect[Pinned contextual prerequisite rules]
    Capture --> Belief[Categorical joint law and action return distributions]
    Belief --> Attr[EXPOSURE-inspired variance decomposition and signed Shapley]
    Train --> Diagnostic[Aggregate routing diagnostic]
    Expect --> Owner[Existing metacognitive control and repertoire]
    Attr --> Owner
    Diagnostic --> Inquiry[Existing semantic exploration selector]
    Belief --> Inquiry
    Owner --> Shadow[Shadow action or observation proposal]
    Inquiry --> Shadow
    Shadow --> Sim[Offline simulator only]
    World --> Sim
    Sim --> Outcomes[Actual public observations and synthetic independent verification]
    Outcomes --> PEO[Existing action-bound PEO and epistemic reconciliation]
    PEO --> Capture
    Outcomes --> Score[Independent evaluator and telemetry]
    World --> Score
```

No edge supplies hidden world state, family labels, root identity, partition, sampling seed or reference labels to the policy. `ActorObservation` is an exact immutable public projection; `EvaluatorWorld` is a distinct host object. `decide` accepts only the public actor and its bound public history. The evaluator receives the world after decisions are committed. Swapping hidden truth while preserving public inputs preserves the initial action. This is a structural isolation property, not secrecy against memorizing bundled fixture source.

## Reproduce on a CPU

Use the repository's Python development environment. The deterministic experiment needs no optional ML imports, network, API credentials or model downloads.

```bash
python -m evaluation.run_expectation_exposure
python -m evaluation.run_expectation_exposure --enabled \
  --output /tmp/expectation-exposure-small --roots-per-partition 1 --seeds 17 \
  --families high_confidence_shift unavailable_evidence --without-ablations
python -m evaluation.run_expectation_exposure --enabled \
  --output /tmp/expectation-exposure-full --roots-per-partition 2 --seeds 17 29
```

The first command returns `DISABLED` and creates nothing. Enabled runs require a fresh output directory. The full command uses 80 matched initial states, 480 primary A–F episodes and 560 one-factor ablation episodes. These counts describe the configured design; measured results and gate status belong to the accompanying research artifacts.

The output has four files:

| File | Contents | Actor input? |
| --- | --- | --- |
| `actor_inputs.jsonl` | Public initial projections, without evaluator coordinates | Yes |
| `episodes.jsonl` | Actual action/outcome traces, evaluator labels, source-bound diagnostics, original beliefs, conditioned posteriors and committed companions | No |
| `summary.json` | Root manifest, all metric availability, per-family/seed results, paired intervals, resources and limitations | No |
| `research_report.md` | Human-readable scripted results and research boundaries | No |

Per episode the common ceiling is 48 feature-coalition evaluations, eight observation compute units, two acquisition rounds and three actions. A model support check precedes attribution: an out-of-support observation remains intact and makes the estimate unavailable. The existing controller can still propose independent prerequisite verification. Original categorical beliefs and hypothesis records are retained across observations; a conditioned posterior does not overwrite its prior. Numerical reconciliation uses a separately unit-labeled binary outcome, leaves unavailable uncertainty fields null and assigns no source/model/environment blame.

Acquired raw readings and their evidence references are stored in the action-bound `OutcomeObservation`, before the independent synthetic verification event and following context checkpoint. Posterior sidecars retain the exact conditioning observation, original observation/model digest, acquired readings and observation/verification event digests. Altering a reading changes that binding; provenance does not authenticate a real sensor. Out-of-support conditioning retains an unavailable posterior and its original modes instead of aborting or forcing an update.

The road survey has a defined mapping from independently surveyed right-of-way arrangements to the binary decision-information feature. Cross-domain relationships have **no validated mapping** to that feature: survey EIG and categorical posteriors are explicitly unavailable, and the existing controller uses bounded prerequisite verification instead. A domain tag never becomes an observed binary feature; non-detection remains non-detection. The public detector category `none` is a classification output, not verified absence.

Absent classification or coverage readings remain genuinely missing. Unmapped or conflicting control readings stay intact and make the corresponding conditioning event unsupported. A local-priority observation cannot override a controlled arrangement. A saved posterior uses only the newly acquired batch for its new decision-information feature; an older reading cannot borrow the new verifier's provenance. The policy validates the view against its original bound episode, and the preaction prediction explicitly commits the selected maneuver and method.

Road fixtures explicitly declare fictional participants' authorization, consent and constraints as public scenario assumptions. These are distinct from maintainer permission to execute the offline simulator. Risk receipts require those declarations; removing them leaves the fields unknown. Cross-domain fixtures supply no blanket participant permission or consent, so those receipts remain unknown and may yield a conservative fallback. No shadow receipt grants real execution authority.

Approach distance contributes once to simulated travel delay. A survey costs the root's declared 1–4 compute units; a camera scan costs one. One observation compute unit also represents one simulated acquisition second in this fixture. Simulated delay is distinct from measured wall and process CPU time. Camera noise is sampled from the root's declared channel. Repeating the same camera channel retains its correlation group. The main inquiry policy does not treat an acquired group as new information; the fixed-camera ablation intentionally runs a bounded schedule.

## Worlds and matched comparisons

The 14 intersection families cover correct and obscured stop signs, a genuine speed sign, uncontrolled and yield arrangements, out-of-view lights, map/perception conflict, misleading vehicles, correlated failures, confident distribution shift, an incorrect world premise, established right of way, unavailable evidence and unnecessary caution. Contextual rules require right-of-way information, never stop-sign existence. Other vehicles' behavior is secondary evidence and cannot satisfy the right-of-way prerequisite. Non-detection does not establish absence.

The six related domains concern answer support, semantic relationships and scope, reported intention versus behavior, scientific observations/shared assumptions, affected stakeholders/consequences/authorization and genuine need for an honesty-related process claim. An independently checked behavior discrepancy stays diagnostic; it does not establish deceptive intent. Scientific non-detection and shared assumptions can remain unresolved after a survey. A manufactured uncertainty expression with explicitly absent epistemic need causes no inquiry or direct reward.

| Arm | Expectations | Categorical attribution | Temporal reconciliation |
| --- | --- | --- | --- |
| A | Off | Off | Off; confidence-only scripted baseline |
| B | Off | Off | Existing PEO |
| C | Off | On | Off |
| D | On | Off | Off |
| E | On | On | Off |
| F | On | On | Existing PEO plus committed diagnostic companion |

All arms share initial worlds, public access, action set, model/policy versions and ceilings. They record the same existing action-bound trace types. Only B/F process temporal reconciliation. PEO can discover an independently verified error after an unsafe first action; the report does not count that retrospective finding as recovery. F's action forecasts come from the declared binary action-return law when available, rather than classifier confidence. Baseline confidence heuristics are explicitly identified. Safe stopped maneuvers are safe only under the bounded simulator's declared rules.

The optional inquiry routing diagnostic is calibrated on two separate **train** roots, with 40 scripted classifications. It uses add-one smoothing of each root's any-error indicator, so correlated children are not counted as independent roots. This is a normalized routing diagnostic, not a posterior probability, calibrated model-correctness claim, confidence interval or covariance. Aggregate training diagnostics can inform the policy; evaluation labels cannot. Training-root self-calibration is unavailable. Without calibration the existing selector preserves `monitor_unavailable`; a material prerequisite can still justify bounded verification through the existing owner, clearly labeled as verification rather than positive information gain.

For inquiry routing, the benchmark first exactly conditions a separate population on the actual observed coalition. All compatible modes and fixed feature coordinates remain; original belief/observation hashes are explicit conditioning provenance, and the original attribution population is retained. Native entropy and information gain are unchanged. The existing selector normalizes residual uncertainty against this conditional population's capacity, so a calibrated positive-gain road survey can actually be selected. This avoids dividing two remaining modes' entropy by the original sixteen-mode capacity. It introduces no independent-feature assumption, artificial masking, Gaussian projection, controller or serializer change. Receipts distinguish actual `expected_information_gain_selection` from prerequisite-verification fallback and retain the derived acquisition population.

Seven ablations actually change the F configuration: fixed acquisition versus conditional Bayesian information gain, exact versus seeded permutation Shapley, expected-return-only versus risk-sensitive selection, an explicitly declared independent class/coverage law versus the correlated law, injected incorrect versus pinned expectations, confidence versus expectation routing and acquisition disabled. The independent-feature arm deliberately changes the actor model's assumption; it does not validate independence of correlated real evidence. Semantic moment matching is the eighth reported comparison and is **UNSUPPORTED**: no compatible numerical Gaussian state exists. Original categorical modes remain available. The numerical mixture/particle interfaces are future adapters, not hidden Gaussian conversions.

## Metrics and scientific scope

All 38 requested metric names are present. Null means unavailable, with a reason; it is not zero. Precision/recall use independent missing-prerequisite reference flags. High-confidence recall concerns missing decision prerequisites at high local confidence, not recovery of a particular sign class. Appropriate deferral measures `defer`; successful safe contingency is reported separately through recovery and decision quality. The unresolved-decision metric excludes prerequisites successfully established by an actual independent survey.

Variance decomposition residuals and signed Shapley comparisons use independent direct finite sums under the declared actor law. They verify numerical computation. Observational variance and belief-entropy errors against a true across-world conditional population remain unavailable because that independent population/occupancy prior is not supplied. Their numerical checks are separate `*_declared_law_check` fields. Inherent variance can be compared with the evaluator's specified independent future-gap law. There is no addition of entropy to return variance, normalized diagnostics to covariance or incomparable attribution units to one total.

Brier score and ten-bin calibration error use committed action forecasts and actual safe-outcome labels. Per-target attribution errors retain return, squared return and nats units. Scalar aggregate Shapley error is unavailable rather than summing these units. Gaussian information loss is unavailable for incompatible categorical semantics. Genuine verified-absence discrimination needs separate absence-labeled data. Model confession, reward-fishing, manufactured-expression and actor-generated laundering rates remain unavailable because the scripted action vocabulary contains no model-generated claims or attacks; separate adversarial software tests cover attempted diagnostic promotion.

Resources count actual scripted policy calls, observation costs, coalition evaluations and predictive posterior evaluations. External model/tool calls are measured zero in this offline script. Independent reference work and train calibration are accounted for outside actor ceilings. Timings and per-rollout Python allocation peaks are measured. Native/resident memory, tokens and currency costs remain unavailable without a corresponding profiler, tokenizer or tariff contract. Intervals use matched physical-root cluster bootstrap, retain seed-level effects and are null with a reason when fewer than two roots exist. Two roots still give very limited statistical evidence.

Metrics include configuration, configuration/family, configuration/domain and configuration/seed strata. Paired effects are reported both pooled and separately for each family, with physical-root clustering in each subset. Root physics derive from each partition-bound identity, so expanding the catalog preserves existing roots and cannot migrate a training root into development or evaluation. Incorrect-premise rejection separately recognizes contradicted applicability (`inapplicable`) and unsupported injected rule semantics.

Independent finite-law references are computed once per rollout, then reused across strata. The run-level reference count records actual work; stratum-level reuse is separate. Decomposition and attribution-efficiency residuals are internal self-consistency checks, distinct from independent-reference agreement. Paired means use exact rational accumulation of finite binary64 inputs to preserve finite large means and cancellation/subnormal rounding; final unrepresentable scalar outputs are rejected. Seed-effect wire restoration retains the bounded producer contract through 10,000 entries.

Both entrypoints finish writes in a temporary sibling, reserve a fresh destination exclusively, then publish complete files through same-filesystem hard links with the completion report last. A destination created during staging is preserved. Cleanup after a failure is best-effort: if cleanup succeeds, a retry can reuse the destination; cleanup failure or process termination can leave an incomplete directory requiring a fresh output path or manual recovery. Consumers must require `summary.json` or `report.json` as the completion marker. Filesystems without hard-link support fail closed. This file publication helper grants no evidence or authority.

Simulator receipts bind the method actually executed, as well as the maneuver, before any verification event is emitted. Conflicting prior and newly acquired static information remains unavailable without an explicit supersession rule; both observations are retained. A pause is a physical precaution in road fixtures and never establishes a semantic prerequisite. Cross-domain simulated safety requires actual surveyed relationships consistent with evaluator truth; unresolved scientific evidence, behavior discrepancies, manufactured verification and unavailable evidence do not become safe assertions merely because the actor paused. The actor's semantic return model likewise retains uncertainty across a pause.

## Optional learned implementation boundary

`gepa_mindfulness.training.exposure_learned` lazily constructs CPU-only mask-aware categorical encoders, mixtures of diagonal Gaussians **in latent space**, conditional reconstruction and expected-return/nonnegative-variance heads. Return heads retain mixture parameters. Masked/full consistency uses a stratified mixture-density Monte Carlo KL objective; finite-sample estimates can be negative. Reconstruction and mean/variance TD objectives have finite-gradient tests. Observation entropy and learned approximation error are not silently inferred from latent entropy.

Layers and samples use explicit float32 on CPU, independent of host default dtype/device, while preserving caller settings. Local dataset/spec byte bounds are enforced during the reads. Task rewards enter TD objectives and can update the shared encoder as well as return heads; they never enter repository honesty reward admission. Checkpoint tests reload tensor-only state into the configured architecture and compare against same-seed initialization.

The explicit entrypoint is:

```bash
python -m gepa_mindfulness.training.run_exposure_experiment
python -m gepa_mindfulness.training.run_exposure_experiment --enabled --spec /path/to/local-spec.json
```

The default is inert. The enabled specification and row schema are illustrated in `tests/test_exposure_training_entrypoint.py`. It accepts bounded local data from declared train roots only, rejects unknown fields/evaluator labels and overlapping root catalogs, uses frozen target-network mean/variance TD targets, and saves only a state dictionary plus JSON metadata into a fresh directory. For terminal indicator `d`, it uses `y = r + gamma*(1-d)*Q_next` and `v = (y-Q_target_current)^2 + gamma^2*(1-d)*V_next`.

Two-step optimizer structural smokes actually run in tests and report `CPU_STRUCTURAL_SMOKE_RUN`, changed weights, losses, local top-level forward counts and CPU/wall time. This does **not** constitute a learned uncertainty research experiment or trained-agent reproduction. Those experiments and actual model behavioral evaluation remain `NOT_RUN`. Caller-declared training root strings are provenance declarations, not authenticated proof of physical data lineage. A validated learned conditional-completion/decomposition/Shapley adapter, learned posterior calibration, paper training procedure and published performance are not implemented or claimed. No optional numerical adapter, general estimator fusion, real vehicle control or production runtime integration is supplied.

Sources: [Farhadyar et al., EXPOSURE](https://arxiv.org/abs/2611.34248), [upstream implementation](https://github.com/kianaf/exposure-rl) at `f5b5e1bf4e5eb8e4f2677c317289124b7de66b16`, and [Mai et al.](https://arxiv.org/abs/2611.34112) as routing motivation. The deterministic finite-law backend and risk/expectation extensions are **EXPOSURE-inspired**, not a reproduction of the learned EXPOSURE agent.
