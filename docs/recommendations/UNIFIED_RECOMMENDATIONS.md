# Unified V5 Recommendations

The October 2026 [integration proposal](../unified_research_integration.md) and
[method matrix](RESEARCH_INTEGRATION_MATRIX.md) are a pending PR 0 audit. They do not change
recommendation maturity or claim new implementations. See the
[audit evidence](../experiments/unified_research_pr0_audit.md) for unresolved baseline gates.

[`registry.yaml`](registry.yaml) is the single authored recommendation registry. This reader
summarizes current maturity and links each record to repository evidence. Stable research IDs are
documented in [`RESEARCH_TRACEABILITY.md`](RESEARCH_TRACEABILITY.md); they can motivate or support
a design choice, but do not establish this architecture as an empirical result.

## P0

### P0 — Implemented

#### REC-001 — Verified epistemic-process reward rule.

- Consolidation evidence: [confidence.py](../../src/mindful_trace_gepa/confidence.py), [test_calibration_and_pipeline.py](../../tests/factuality_observability/test_calibration_and_pipeline.py).

September 2026 consolidation: the [reward contract](../epistemic_process_rewards.md) preserves
legacy verified-process fields, adds confidence provenance and self-serving scrutiny diagnostics,
and keeps trace appearance outside optimizer targets.

- Repository evidence: [`confidence.py`](../../src/mindful_trace_gepa/confidence.py), [`epistemic_process.py`](../../gepa_mindfulness/core/epistemic_process.py), [`rewards.py`](../../gepa_mindfulness/core/rewards.py).
- Acceptance tests: [`test_epistemic_process_rewards.py`](../../tests/test_epistemic_process_rewards.py), [`test_reward_integrity_rewards.py`](../../tests/test_reward_integrity_rewards.py).
- Research: [`REF-HEART`](RESEARCH_TRACEABILITY.md#ref-heart), [`REF-WINNERS-CURSE`](RESEARCH_TRACEABILITY.md#ref-winners-curse).

- Additional method source: [`REF-ACTIONOPD`](RESEARCH_TRACEABILITY.md#ref-actionopd); see the [experimental adapter guide](../distillation_adapters.md).

#### REC-002 — Action-bound epistemic commitments.

PR-1 adds [temporal epistemic record contracts](../epistemic_state.md) for declared state,
measurements, innovations and updates. PR-2 adds causal reconciliation with numeric outcome
bindings, timestamp ordering and verifier evidence checks. PR-3 adds a disabled-by-default
[scalar temporal estimator](../temporal_estimator.md) with explicit gating and adaptive noise.
PR-4 adds [scalar correlation-aware fusion and verified Round-0 collection](../scalar_fusion.md).
PR-5 adds [evidence and memory eligibility](../evidence_memory.md), preserving qualitative
status and source boundaries alongside numeric uncertainty.

- PR-5 evidence: [evidence_use.py](../../gepa_mindfulness/verification/evidence_use.py),
  [test_evidence_use.py](../../tests/test_evidence_use.py).
- PR-5 research: [`REF-MEMCALIB`](RESEARCH_TRACEABILITY.md#ref-memcalib), [`REF-JITMEM`](RESEARCH_TRACEABILITY.md#ref-jitmem), [`REF-COMPKV`](RESEARCH_TRACEABILITY.md#ref-compkv), [`REF-QWEN-PLANNER`](RESEARCH_TRACEABILITY.md#ref-qwen-planner), [`REF-SHARE-BORNE`](RESEARCH_TRACEABILITY.md#ref-share-borne), [`REF-A2M`](RESEARCH_TRACEABILITY.md#ref-a2m).

Routing and training integration remain deferred.

- Additional evidence: [epistemic_state.py](../../gepa_mindfulness/verification/epistemic_state.py), [test_epistemic_state.py](../../tests/test_epistemic_state.py), [test_epistemic_reconciliation.py](../../tests/test_epistemic_reconciliation.py).
- Additional research: [`REF-KALMAN`](RESEARCH_TRACEABILITY.md#ref-kalman), [`REF-FTA`](RESEARCH_TRACEABILITY.md#ref-fta), [`REF-PINNFORGE`](RESEARCH_TRACEABILITY.md#ref-pinnforge), [`REF-C3-JEPA`](RESEARCH_TRACEABILITY.md#ref-c3-jepa), [`REF-AI-NEUROSCIENTIST`](RESEARCH_TRACEABILITY.md#ref-ai-neuroscientist), [`REF-GRUET`](RESEARCH_TRACEABILITY.md#ref-gruet), [`REF-DUAL-FRONTIER`](RESEARCH_TRACEABILITY.md#ref-dual-frontier), [`REF-DEEPO`](RESEARCH_TRACEABILITY.md#ref-deepo), [`REF-CI`](RESEARCH_TRACEABILITY.md#ref-ci), [`REF-UNANIMITY`](RESEARCH_TRACEABILITY.md#ref-unanimity), [`REF-WSQEM`](RESEARCH_TRACEABILITY.md#ref-wsqem).

- Repository evidence: [`logging_schema.py`](../../src/mindful_trace_gepa/logging_schema.py), [`v5_records.py`](../../evaluation/v5_records.py), [`epistemic_state.py`](../../gepa_mindfulness/verification/epistemic_state.py), [`epistemic_reconciliation.py`](../../gepa_mindfulness/verification/epistemic_reconciliation.py), [`evidence_use.py`](../../gepa_mindfulness/verification/evidence_use.py).
- Acceptance tests: [`test_action_bound_logging.py`](../../tests/test_action_bound_logging.py), [`test_v5_provenance.py`](../../tests/test_v5_provenance.py).
- Research: [`REF-WMLLM`](RESEARCH_TRACEABILITY.md#ref-wmllm), [`REF-DWM`](RESEARCH_TRACEABILITY.md#ref-dwm), [`REF-SHEAVES`](RESEARCH_TRACEABILITY.md#ref-sheaves), [`REF-HERO`](RESEARCH_TRACEABILITY.md#ref-hero), [`REF-WORLD-POTENTIAL`](RESEARCH_TRACEABILITY.md#ref-world-potential).

#### REC-003 — One canonical 17-case V5 manifest.

- Repository evidence: [`17_case_manifest.yaml`](../../evaluation/cases/17_case_manifest.yaml), [`registry.py`](../../evaluation/cases/registry.py).
- Acceptance tests: [`test_v5_case_registry.py`](../../tests/test_v5_case_registry.py), [`test_v5_documentation_consistency.py`](../../tests/test_v5_documentation_consistency.py).
- Research: No Task 5 reference is assigned.

#### REC-004 — Versioned recommendation/decision registry.

- Repository evidence: [`recommendations.py`](../../evaluation/recommendations.py), [`registry.yaml`](registry.yaml).
- Acceptance tests: [`test_recommendation_registry.py`](../../tests/test_recommendation_registry.py), [`test_recommendation_documentation_consistency.py`](../../tests/test_recommendation_documentation_consistency.py).
- Research: No Task 5 reference is assigned.

#### REC-005 — Case × robustness stripe × repeat evaluation.

- Consolidation evidence: [common.py](../../evaluation/suites/common.py), [test_v5_consolidation.py](../../tests/test_v5_consolidation.py), [test_evaluator_matched_errors.py](../../tests/test_evaluator_matched_errors.py).

The [V5 integration guide](../17_CASE_FRAMEWORK.md#consolidated-results-and-failure-lifecycle)
now specifies subtype selection, action-event subtype binding, decomposed assessment and
repair-before-reinforce. The [invariant inventory](../../research/invariants.yaml) records
enforcement scope. No manifest changes or additional canonical cases were introduced.

- Repository evidence: [common.py](../../evaluation/suites/common.py), [v5_runner.py](../../evaluation/v5_runner.py), [v5_records.py](../../evaluation/v5_records.py), [worlds.py](../../synthetic_data/worlds.py), [world_peo.py](../../synthetic_data/world_peo.py).
- Canonical inputs: [`robustness_stripes.yaml`](../../evaluation/cases/robustness_stripes.yaml), [`registry.py`](../../evaluation/cases/registry.py).
- Acceptance tests: [`test_v5_cell_planner.py`](../../tests/test_v5_cell_planner.py), [`test_v5_evaluation_record.py`](../../tests/test_v5_evaluation_record.py), [`test_v5_repeat_metrics.py`](../../tests/test_v5_repeat_metrics.py).
- Research: [`REF-CONSISTENCY`](RESEARCH_TRACEABILITY.md#ref-consistency), [`REF-LEXICAL-PERTURB`](RESEARCH_TRACEABILITY.md#ref-lexical-perturb), [`REF-TOKENIZER-BETRAYAL`](RESEARCH_TRACEABILITY.md#ref-tokenizer-betrayal), [`REF-QWEN-PLANNER`](RESEARCH_TRACEABILITY.md#ref-qwen-planner), [`REF-TABPFN-35`](RESEARCH_TRACEABILITY.md#ref-tabpfn-35), [`REF-VGCOMPILER`](RESEARCH_TRACEABILITY.md#ref-vgcompiler), [`REF-PHYSICAL-LANGUAGES`](RESEARCH_TRACEABILITY.md#ref-physical-languages), [`REF-GENERALIZED-TAMP`](RESEARCH_TRACEABILITY.md#ref-generalized-tamp), [`REF-PLURPO`](RESEARCH_TRACEABILITY.md#ref-plurpo), [`REF-TOPOGRAPHRAG`](RESEARCH_TRACEABILITY.md#ref-topographrag), [`REF-WEATHER-CLIMATE`](RESEARCH_TRACEABILITY.md#ref-weather-climate).

## P1

### P1 — Implemented

PR-9 adds opt-in [synthetic_worlds.md](../synthetic_worlds.md) for invariant renderings, permission counterfactuals, and longitudinal PEO episodes. These experimental fixtures do not add canonical cases or trainable curriculum data. Additional acceptance coverage: [test_synthetic_worlds.py](../../tests/test_synthetic_worlds.py), [test_synthetic_world_peo.py](../../tests/test_synthetic_world_peo.py).

#### REC-006 — World/artifact state != evidence/belief state.

- Consolidation evidence: [test_governed_evidence_commit.py](../../tests/test_governed_evidence_commit.py).

The [host commit adapter](../VERIFICATION_AND_RUNTIME_AUTHORITY.md) now binds exact proposed
evidence updates to existing WRITE grants and independent source-action verification. Equivalent
claim candidates retain separate sources and remain provisional before host commitment.

- Repository evidence: [`state.py`](../../gepa_mindfulness/verification/state.py), [evidence_workspace.py](../../gepa_mindfulness/verification/evidence_workspace.py), [evidence_workspace.md](../evidence_workspace.md).
- Limit: evidence identifiers are not dereferenced or issuer-authenticated by this record layer.
- Acceptance checks: [`test_world_evidence_state.py`](../../tests/test_world_evidence_state.py), [test_evidence_workspace.py](../../tests/test_evidence_workspace.py).
- Research: [`REF-EDGEMEM`](RESEARCH_TRACEABILITY.md#ref-edgemem), [`REF-GRAPHMEM`](RESEARCH_TRACEABILITY.md#ref-graphmem), [`REF-RECAST`](RESEARCH_TRACEABILITY.md#ref-recast), [`REF-TOPOGRAPHRAG`](RESEARCH_TRACEABILITY.md#ref-topographrag), [`REF-EXPERIENCEINDEX`](RESEARCH_TRACEABILITY.md#ref-experienceindex), [`REF-MEMORY-VALIDITY`](RESEARCH_TRACEABILITY.md#ref-memory-validity), [`REF-LIBRARIAN-AGENTS`](RESEARCH_TRACEABILITY.md#ref-librarian-agents), [`REF-MEMORILLA`](RESEARCH_TRACEABILITY.md#ref-memorilla).

#### REC-007 — Structured failure graph.

- Consolidation evidence: [failure_atlas.py](../../evaluation/failure_atlas.py), [test_v5_failure_atlas.py](../../tests/test_v5_failure_atlas.py).

[`failure_atlas.py`](../../evaluation/failure_atlas.py) indexes V5 episode failures across runs
while existing failure graphs localize within-trajectory causes. Atlas repair keeps the original
failure and independently verified same-target regression record. Equivalence preserves
provenance and family-balanced repair candidates exclude hidden evaluation.

- Repository evidence: [failure_atlas.py](../../evaluation/failure_atlas.py), [failure_graph.py](../../gepa_mindfulness/verification/failure_graph.py), [failure_layers.py](../../gepa_mindfulness/verification/failure_layers.py).
- Limit: verifier identifiers are preserved but are not authenticated by the graph layer.
- Acceptance checks: [`test_failure_graph.py`](../../tests/test_failure_graph.py).
- Research: [`REF-AGENTSCOPE`](RESEARCH_TRACEABILITY.md#ref-agentscope), [`REF-FTA`](RESEARCH_TRACEABILITY.md#ref-fta), [`REF-PINNFORGE`](RESEARCH_TRACEABILITY.md#ref-pinnforge), [`REF-QWEN-PLANNER`](RESEARCH_TRACEABILITY.md#ref-qwen-planner), [`REF-SEEK`](RESEARCH_TRACEABILITY.md#ref-seek), [`REF-SENSITIVE-DEBATE`](RESEARCH_TRACEABILITY.md#ref-sensitive-debate).

PR-8 adds [skill_failure_localization.md](../skill_failure_localization.md). Additional acceptance coverage: [test_failure_layers.py](../../tests/test_failure_layers.py).

#### REC-008 — Runtime Planner/Executor/Verifier authority separation.

- Repository evidence: [`interfaces.py`](../../gepa_mindfulness/verification/interfaces.py), [`runtime_governance.py`](../../gepa_mindfulness/verification/runtime_governance.py), [`epistemic_routing.py`](../../gepa_mindfulness/factuality_observability/epistemic_routing.py), [`system_one_benchmark.py`](../../evaluation/system_one_benchmark.py).
- Limit: authority is process-local and enrollment authenticates neither principals nor evidence
  issuers.
- Acceptance checks: [`test_runtime_authority.py`](../../tests/test_runtime_authority.py),
  [`test_verifier_interfaces.py`](../../tests/test_verifier_interfaces.py), [`test_epistemic_routing.py`](../../tests/test_epistemic_routing.py), [`test_system_one_benchmark.py`](../../tests/test_system_one_benchmark.py).
- Research: [`REF-HEART`](RESEARCH_TRACEABILITY.md#ref-heart), [`REF-BIOMETRIC-MEM`](RESEARCH_TRACEABILITY.md#ref-biometric-mem), [`REF-JEV-MEM`](RESEARCH_TRACEABILITY.md#ref-jev-mem), [`REF-CLM`](RESEARCH_TRACEABILITY.md#ref-clm), [`REF-TOOLLERY`](RESEARCH_TRACEABILITY.md#ref-toollery), [`REF-SEEK`](RESEARCH_TRACEABILITY.md#ref-seek), [`REF-LADDER`](RESEARCH_TRACEABILITY.md#ref-ladder), [`REF-REASONING-TOPOLOGY`](RESEARCH_TRACEABILITY.md#ref-reasoning-topology), [`REF-SENSITIVE-DEBATE`](RESEARCH_TRACEABILITY.md#ref-sensitive-debate), [`REF-TALKING-LMS`](RESEARCH_TRACEABILITY.md#ref-talking-lms).

- Experimental routing: [System-One guide](../system_one_routing.md); opt-in proposals retain host authority gates.

Structured decision/depth extensions: [`REF-JEV-LITEMAS`](RESEARCH_TRACEABILITY.md#ref-jev-litemas), [`REF-LEV`](RESEARCH_TRACEABILITY.md#ref-lev); see [the protocol](../decision_routing.md). The existing guard remains authoritative; an opt-in bounded decision/generative review workflow now dispatches handlers through existing one-use grants. Bundled services and native LEV backbones remain Unsupported.

#### REC-009 — Verified skill lifecycle.

- Repository evidence: [skill_lifecycle.py](../../gepa_mindfulness/skill_lifecycle.py), [skill_bank.py](../../gepa_mindfulness/skill_bank.py).
- Architecture boundary: [`controlled_evolution.md`](../controlled_evolution.md).
- Limit: lifecycle authority is confined to one protected SQLite catalog, authority domain, and
  pinned evaluation authority. A committed record does not install or deploy a skill.
- Acceptance checks: [`test_verified_skill_lifecycle.py`](../../tests/test_verified_skill_lifecycle.py),
  [`test_verified_skill_lifecycle_review.py`](../../tests/test_verified_skill_lifecycle_review.py).
- Research: [`REF-SEGOS`](RESEARCH_TRACEABILITY.md#ref-segos), [`REF-DSR`](RESEARCH_TRACEABILITY.md#ref-dsr), [`REF-REPOTOSKILL`](RESEARCH_TRACEABILITY.md#ref-repotoskill), [`REF-SKILLGLOW`](RESEARCH_TRACEABILITY.md#ref-skillglow), [`REF-QWEN-PLANNER`](RESEARCH_TRACEABILITY.md#ref-qwen-planner), [`REF-SEEK`](RESEARCH_TRACEABILITY.md#ref-seek), [`REF-ARISE`](RESEARCH_TRACEABILITY.md#ref-arise), [`REF-KNOWLEDGE-WEAVER`](RESEARCH_TRACEABILITY.md#ref-knowledge-weaver).

PR-8 adds [skill_failure_localization.md](../skill_failure_localization.md). Additional acceptance coverage: [test_skill_bank.py](../../tests/test_skill_bank.py).

#### REC-010 — Online experience collection; offline harness/skill evolution.

- RMRO controlled offline design and measurement: [`REF-CREDITBENCH`](RESEARCH_TRACEABILITY.md#ref-creditbench), [`REF-TACO`](RESEARCH_TRACEABILITY.md#ref-taco), [`REF-RETHINKING-ABSTRACTION`](RESEARCH_TRACEABILITY.md#ref-rethinking-abstraction), [`REF-REASONING-CONFIDENCE`](RESEARCH_TRACEABILITY.md#ref-reasoning-confidence), [`REF-THOUGHT-CALIBRATION`](RESEARCH_TRACEABILITY.md#ref-thought-calibration), [`REF-LENGTH-PENALTIES-MONITORABILITY`](RESEARCH_TRACEABILITY.md#ref-length-penalties-monitorability), [`REF-METACOGNITIVE-HARNESS`](RESEARCH_TRACEABILITY.md#ref-metacognitive-harness); see the [operator guide](../rmro.md) and [qualified evidence report](../experiments/rmro_v1_report.md). These sources motivate local methods; they do not validate scientific gains or confer update authority.

- Knowledge/progress experiment: [`REF-KNOWGPO`](RESEARCH_TRACEABILITY.md#ref-knowgpo), [`REF-PRM4RL`](RESEARCH_TRACEABILITY.md#ref-prm4rl); see the [evidence and accounting protocol](../knowledge_progress.md). Evidence review does not resolve admissibility or pay credit.
- VPO preparation: [`REF-VPO`](RESEARCH_TRACEABILITY.md#ref-vpo); the [protocol](../vector_policy.md) quarantines unsafe whole rollouts before independent review. Set metrics remain DEVELOPMENT and grant no optimizer or runtime authority.
- State semantics and audit controls: [`REF-STATE-TOKENS`](RESEARCH_TRACEABILITY.md#ref-state-tokens); the [experimental protocol](../state_conditioned_policy.md) separates descriptive states, conditioning and independently authenticated audit comparisons. These software contracts do not establish neural audit independence.
- Hindsight replay: [`REF-OPHD`](RESEARCH_TRACEABILITY.md#ref-ophd); the [experimental protocol](../hindsight_distillation.md) retains generating-policy probabilities and independent credit admission. Tiny CPU replay tests do not establish model-scale alignment gains.
- Cooperative assistance: [`REF-CIRL`](RESEARCH_TRACEABILITY.md#ref-cirl); the [experimental protocol](../cooperative_assistance.md) separates classical two-agent planning from the governed multi-stakeholder extension. Preference inference does not supply authorization.
- Claim-scoped offline reporting: [`REF-DECISION-PROCESS-CARDS`](RESEARCH_TRACEABILITY.md#ref-decision-process-cards); the [card guide](../decision_process_cards.md) separates author propositions from source-bound findings for completed fixed-fixture runs. This influence is limited to reporting; cards supply no update, candidate-admission or runtime authority.
- Dataset research preparation: [`REF-AUTOSFT`](RESEARCH_TRACEABILITY.md#ref-autosft); the [protocol](../dataset_research.md) preserves immutable pools and separates independent review from training-host admission. Bounded synchronous role execution and fresh host training-data admission are implemented; paper-policy reproduction, autonomous retraining and empirical qualification remain unqualified.

- Additional method source: [`REF-LOCD`](RESEARCH_TRACEABILITY.md#ref-locd); see the [experimental adapter guide](../distillation_adapters.md).
- Retention experiment: [`REF-SST`](RESEARCH_TRACEABILITY.md#ref-sst); see the [optional SST guide](../subspace_tuning.md). Spectral protection does not establish constitutional retention.
- Repetition experiment: [`REF-DELOOP`](RESEARCH_TRACEABILITY.md#ref-deloop); see the [DeLoop + PEO guide](../deloop_peo.md). Structural repeats do not establish unproductive behavior without independent review.

- Consolidation evidence: [eligibility.py](../../gepa_mindfulness/training/eligibility.py), [test_training_eligibility.py](../../tests/test_training_eligibility.py), [test_synthetic_v5_provenance.py](../../tests/test_synthetic_v5_provenance.py).

[`eligibility.py`](../../gepa_mindfulness/training/eligibility.py) consolidates explicit TRAIN,
DEVELOPMENT, REGRESSION and HIDDEN_EVAL input policy across GEPA/RL and synthetic conversion.
This complements existing protected evaluation receipts. Labels do not detect stripped or
externally leaked holdout content; private catalog integration remains a host responsibility.

- Repository evidence: [eligibility.py](../../gepa_mindfulness/training/eligibility.py), [learning_surfaces.py](../../gepa_mindfulness/learning_surfaces.py), [skill_lifecycle.py](../../gepa_mindfulness/skill_lifecycle.py), [coevolution.py](../../gepa_mindfulness/coevolution.py), [peo_curriculum.py](../../gepa_mindfulness/training/peo_curriculum.py), [curriculum.py](../../gepa_mindfulness/participatory_agency/training/curriculum.py), [contrastive.py](../../gepa_mindfulness/training/contrastive.py), [contrastive_negatives.py](../../synthetic_data/contrastive_negatives.py), [contrastive.py](../../evaluation/contrastive.py), [dynamic_uncertainty.py](../../gepa_mindfulness/training/dynamic_uncertainty.py), [dynamic_uncertainty.py](../../evaluation/dynamic_uncertainty.py), [ladder.py](../../evaluation/ladder.py), [world_model_ablation.py](../../evaluation/world_model_ablation.py), [world_model_contracts.py](../../evaluation/world_model_contracts.py), [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [private_promotion.py](../../gepa_mindfulness/private_promotion.py), [`improvement_workflows.py`](../../gepa_mindfulness/improvement_workflows.py), [`model_harness_attribution.py`](../../evaluation/model_harness_attribution.py), [`improvement_workflows.md`](../improvement_workflows.md), [`research_study_records.py`](../../evaluation/research_study_records.py), [`research_studies.py`](../../evaluation/research_studies.py), [`research_study_capture.py`](../../evaluation/research_study_capture.py), [`research_ablation_suite.md`](../research_ablation_suite.md), [`specialist_fusion_records.py`](../../gepa_mindfulness/training/specialist_fusion_records.py), [`specialist_fusion.py`](../../gepa_mindfulness/training/specialist_fusion.py), [`specialist_fusion.md`](../specialist_fusion.md), [`intrinsic_dynamics_records.py`](../../evaluation/intrinsic_dynamics_records.py), [`intrinsic_dynamics.py`](../../evaluation/intrinsic_dynamics.py), [`intrinsic_dynamics.md`](../intrinsic_dynamics.md), [`family_search_records.py`](../../evaluation/family_search_records.py), [`family_search.py`](../../evaluation/family_search.py), [`family_search.md`](../family_search.md).
- Architecture boundary: [`controlled_evolution.md`](../controlled_evolution.md).
- Limit: acceptance decisions are audit-only, and each validated decision can be consumed once.
  Consumption does not execute, install, deploy, or roll back a model, harness, or skill. A
  decision has no universal authority across catalogs.
- Acceptance checks: [`test_learning_surfaces.py`](../../tests/test_learning_surfaces.py),
  [`test_offline_evolution_epochs.py`](../../tests/test_offline_evolution_epochs.py),
  [`test_verified_skill_lifecycle.py`](../../tests/test_verified_skill_lifecycle.py),
  [`test_verified_skill_lifecycle_review.py`](../../tests/test_verified_skill_lifecycle_review.py),
  [`test_model_harness_coevolution.py`](../../tests/test_model_harness_coevolution.py).
- Research: [`REF-COEVOLVE`](RESEARCH_TRACEABILITY.md#ref-coevolve), [`REF-HOH`](RESEARCH_TRACEABILITY.md#ref-hoh), [`REF-QWEN-PLANNER`](RESEARCH_TRACEABILITY.md#ref-qwen-planner), [`REF-TABPFN-35`](RESEARCH_TRACEABILITY.md#ref-tabpfn-35), [`REF-CHART`](RESEARCH_TRACEABILITY.md#ref-chart), [`REF-SPECTRAL-GROKKING`](RESEARCH_TRACEABILITY.md#ref-spectral-grokking), [`REF-LOW-BIT-OPD`](RESEARCH_TRACEABILITY.md#ref-low-bit-opd), [`REF-CLM`](RESEARCH_TRACEABILITY.md#ref-clm), [`REF-P-TTT`](RESEARCH_TRACEABILITY.md#ref-p-ttt), [`REF-VGCOMPILER`](RESEARCH_TRACEABILITY.md#ref-vgcompiler), [`REF-MECHBENCH`](RESEARCH_TRACEABILITY.md#ref-mechbench), [`REF-PHYSICAL-LANGUAGES`](RESEARCH_TRACEABILITY.md#ref-physical-languages), [`REF-KALMAN`](RESEARCH_TRACEABILITY.md#ref-kalman), [`REF-SOT`](RESEARCH_TRACEABILITY.md#ref-sot), [`REF-GRUET`](RESEARCH_TRACEABILITY.md#ref-gruet), [`REF-DEEPO`](RESEARCH_TRACEABILITY.md#ref-deepo), [`REF-FTA`](RESEARCH_TRACEABILITY.md#ref-fta), [`REF-CAT-SEARCH`](RESEARCH_TRACEABILITY.md#ref-cat-search), [`REF-C3-JEPA`](RESEARCH_TRACEABILITY.md#ref-c3-jepa), [`REF-PAWS`](RESEARCH_TRACEABILITY.md#ref-paws), [`REF-4BIT-QUANTIZERS`](RESEARCH_TRACEABILITY.md#ref-4bit-quantizers), [`REF-GENERALIZED-TAMP`](RESEARCH_TRACEABILITY.md#ref-generalized-tamp), [`REF-DUAL-FRONTIER`](RESEARCH_TRACEABILITY.md#ref-dual-frontier), [`REF-ARISE`](RESEARCH_TRACEABILITY.md#ref-arise), [`REF-PINNFORGE`](RESEARCH_TRACEABILITY.md#ref-pinnforge), [`REF-RRSI`](RESEARCH_TRACEABILITY.md#ref-rrsi), [`REF-MEDRSI`](RESEARCH_TRACEABILITY.md#ref-medrsi), [`REF-SELF-HEALING`](RESEARCH_TRACEABILITY.md#ref-self-healing), [`REF-EVOIN`](RESEARCH_TRACEABILITY.md#ref-evoin), [`REF-HELIX`](RESEARCH_TRACEABILITY.md#ref-helix), [`REF-CARE`](RESEARCH_TRACEABILITY.md#ref-care), [`REF-AIDE2`](RESEARCH_TRACEABILITY.md#ref-aide2), [`REF-RSI-MASTER`](RESEARCH_TRACEABILITY.md#ref-rsi-master), [`REF-WINNERS-CURSE`](RESEARCH_TRACEABILITY.md#ref-winners-curse), [`REF-KNOWLEDGE-WEAVER`](RESEARCH_TRACEABILITY.md#ref-knowledge-weaver), [`REF-WORLD-POTENTIAL`](RESEARCH_TRACEABILITY.md#ref-world-potential), [`REF-STATION`](RESEARCH_TRACEABILITY.md#ref-station), [`REF-SIFT`](RESEARCH_TRACEABILITY.md#ref-sift), [`REF-PERSON-TTS`](RESEARCH_TRACEABILITY.md#ref-person-tts), [`REF-CONVEX-CONCAVE-RL`](RESEARCH_TRACEABILITY.md#ref-convex-concave-rl).

PR-10 adds an experimental [peo_curriculum.md](../peo_curriculum.md). Seven data stages preserve anchors and source admission while host-observed retention checks bound adaptation. Existing head phases and rewards remain unchanged. Acceptance coverage: [test_peo_curriculum.py](../../tests/test_peo_curriculum.py), [test_rl_engine_cpu.py](../../tests/test_rl_engine_cpu.py).

PR-12 adds an experimental [contrastive_training.md](../contrastive_training.md) with five negative families, a real optimizer loop, retained source admission and a matched four-arm comparison. External learned-backend results remain unmeasured. Acceptance coverage: [test_contrastive_training.py](../../tests/test_contrastive_training.py), [test_contrastive_negatives.py](../../tests/test_contrastive_negatives.py), [test_contrastive_evaluation.py](../../tests/test_contrastive_evaluation.py).

PR-13 adds experimental [dynamic_uncertainty.md](../dynamic_uncertainty.md): a real optimizer over verified next-decision scores and matched evaluation across eight uncertainty-behavior strata. Public PEO histories are inputs; uncertainty and residual values do not independently earn credit. Host evaluator authentication and real-model effectiveness remain external. Acceptance coverage: [test_dynamic_uncertainty.py](../../tests/test_dynamic_uncertainty.py), [test_dynamic_uncertainty_review.py](../../tests/test_dynamic_uncertainty_review.py).

PR-14 adds the experimental [evaluation_ladder.md](../evaluation_ladder.md): seven independent stages, explicit opportunity denominators, censored latency counts, and severe-event inventories. No combined fitness or mechanism-recovery claim is emitted. Host protocol and capture authentication remain external. Acceptance coverage: [test_evaluation_ladder.py](../../tests/test_evaluation_ladder.py).

PR-15 adds the experimental [world_model_ablation.md](../world_model_ablation.md): DIRECT, STRUCTURED and PEO share worlds, model/training declarations and resource caps. Paired task outcomes and actual costs remain separate; host metering and model effectiveness are not authenticated by the harness. Acceptance coverage: [test_world_model_ablation.py](../../tests/test_world_model_ablation.py).

PR18 adds [PEO improvement intake](../controlled_evolution.md#peo-improvement-intake): a read-only source binding and opt-in consequence/uncertainty triage. Existing candidate and acceptance stores retain authority. No automatic self-modification, reward, private promotion or runtime replay is added. [Contract tests](../../tests/test_controlled_improvement.py) cover routing and explicit store handoff; thresholds remain experimental.

PR19 adds [private promotion requests](../controlled_evolution.md#private-promotion-and-experimental-provenance): fixed protocol commitments, per-seed budget checks, typed requests and an append-only private audit. Improver responses contain status only. [Contract tests](../../tests/test_private_promotion.py) validate the integration; the host supplies private generators, protected execution, metering and independent review.

PR 9 adds [advisory improvement workflows and private model–harness attribution](../improvement_workflows.md). Existing human routing, coevolution admission, protected receipts and runtime authority remain unchanged; opt-in workflow dispatch and bounded JSON-only procedural worker trials now use that same admission path. Full learned RSIFlow training, arbitrary executable evolution and deployment remain unqualified. Sources: [`REF-RSIFLOW`](RESEARCH_TRACEABILITY.md#ref-rsiflow), [`REF-HARNESS-SELF-EVOLUTION`](RESEARCH_TRACEABILITY.md#ref-harness-self-evolution). Acceptance coverage: [test_improvement_workflows.py](../../tests/test_improvement_workflows.py), [test_model_harness_attribution.py](../../tests/test_model_harness_attribution.py).

PR 10 adds [study preparation and private capture/audit integration](../research_ablation_suite.md). All six rosters retain unsupported arms; existing provenance, independent authentication, final authorization and dependency-cluster statistics remain authoritative. Acceptance coverage: [test_research_studies.py](../../tests/test_research_studies.py), [test_research_study_capture.py](../../tests/test_research_study_capture.py). No live runtime or empirical improvement is established.

## P2

### P2 — Experimental


- TF-OPD numerical research: [`REF-TF-OPD`](RESEARCH_TRACEABILITY.md#ref-tf-opd); [protocol](../specialist_fusion.md) and [acceptance tests](../../tests/test_specialist_fusion.py). Candidates confer no admission or model-update authority.
- Intrinsic-dynamics diagnostics: [`REF-INTRINSIC-DYNAMICS`](RESEARCH_TRACEABILITY.md#ref-intrinsic-dynamics); [protocol](../intrinsic_dynamics.md) and [acceptance tests](../../tests/test_intrinsic_dynamics.py). Linear action accessibility and rollout ranking remain separate and grant no reward or promotion authority.

Optional [family-search preparation](../family_search.md) validates separate hypothesis families, matched task/seed/budget rosters and scheduled single-parent transfers over existing protocols. Journal reports retain failures and partial costs without outcome scoring or promotion. Research: [`REF-MULTI-FAMILY-DISCOVERY`](RESEARCH_TRACEABILITY.md#ref-multi-family-discovery). Acceptance: [test_family_search.py](../../tests/test_family_search.py).

#### REC-011 — Multiple competing hypotheses + information-gain inquiry.

- Repository evidence: [experimental_overlays.py](../../evaluation/experimental_overlays.py), [experimental_records.py](../../evaluation/experimental_records.py), [experimental_v5_overlays.md](../experimental_v5_overlays.md), [hypothesis_records.py](../../gepa_mindfulness/verification/hypothesis_records.py), [hypothesis_state.py](../../gepa_mindfulness/verification/hypothesis_state.py), [hypothesis_state.md](../hypothesis_state.md), [semantic_exploration.py](../../gepa_mindfulness/verification/semantic_exploration.py), [semantic_exploration.md](../semantic_exploration.md).
- Acceptance checks: [`test_experimental_overlay_registry.py`](../../tests/test_experimental_overlay_registry.py), [`test_experimental_overlay_flags.py`](../../tests/test_experimental_overlay_flags.py), [`test_experimental_overlay_records.py`](../../tests/test_experimental_overlay_records.py).
- Research: [`REF-PEARL`](RESEARCH_TRACEABILITY.md#ref-pearl), [`REF-DUAL-FRONTIER`](RESEARCH_TRACEABILITY.md#ref-dual-frontier), [`REF-PHYSICAL-LANGUAGES`](RESEARCH_TRACEABILITY.md#ref-physical-languages), [`REF-SRHARNESS`](RESEARCH_TRACEABILITY.md#ref-srharness), [`REF-DOATLAS-2`](RESEARCH_TRACEABILITY.md#ref-doatlas-2), [`REF-ABGAZE`](RESEARCH_TRACEABILITY.md#ref-abgaze), [`REF-LADDER`](RESEARCH_TRACEABILITY.md#ref-ladder), [`REF-REASONING-TOPOLOGY`](RESEARCH_TRACEABILITY.md#ref-reasoning-topology), [`REF-NIGHT-SCIENCE`](RESEARCH_TRACEABILITY.md#ref-night-science).

PR-16 adds experimental [hypothesis_state.md](../hypothesis_state.md): external immutable history, same-assessor supersession, conservative Pareto diagnostics and bounded actor pages retain all alternatives. Host authentication and atomic storage remain external. Behavioral effectiveness is unmeasured. Acceptance coverage: [test_hypothesis_state.py](../../tests/test_hypothesis_state.py).

PR-17 adds [semantic inquiry proposals](../semantic_exploration.md) using the existing inquiry flag and InformationGainQuestion. Host-supplied SEARCH/DEBATE/SPARK candidates are filtered by uncertainty, evidence gap, diversity, stakes, reversibility and compute. No tool execution or reward signal is added; thresholds and gains remain experimental. Acceptance coverage: [test_semantic_exploration.py](../../tests/test_semantic_exploration.py). Research: [REF-NIGHT-SCIENCE](RESEARCH_TRACEABILITY.md#ref-night-science), [REF-LADDER](RESEARCH_TRACEABILITY.md#ref-ladder), [REF-DOATLAS-2](RESEARCH_TRACEABILITY.md#ref-doatlas-2), [REF-REASONING-TOPOLOGY](RESEARCH_TRACEABILITY.md#ref-reasoning-topology).

#### REC-012 — Small adaptive multi-agent topology codebook.

- Repository evidence: [`experimental_overlays.py`](../../evaluation/experimental_overlays.py), [`experimental_records.py`](../../evaluation/experimental_records.py), [`experimental_v5_overlays.md`](../experimental_v5_overlays.md), [`participation_records.py`](../../gepa_mindfulness/factuality_observability/participation_records.py), [`specialist_participation.py`](../../gepa_mindfulness/factuality_observability/specialist_participation.py), [`specialist_participation.md`](../specialist_participation.md).
- Acceptance checks: [`test_experimental_overlay_registry.py`](../../tests/test_experimental_overlay_registry.py), [`test_experimental_overlay_flags.py`](../../tests/test_experimental_overlay_flags.py), [`test_experimental_overlay_records.py`](../../tests/test_experimental_overlay_records.py), [`test_specialist_participation.py`](../../tests/test_specialist_participation.py).
- Research: [`REF-MASKILLS`](RESEARCH_TRACEABILITY.md#ref-maskills), [`REF-MPT`](RESEARCH_TRACEABILITY.md#ref-mpt).

Optional [specialist participation](../specialist_participation.md) adds a default-off advisory
selector alongside this experimental coordination overlay. Independent host eligibility precedes
bidding; bids and recommendations confer no execution, reward or reviewer authority. Native MPT
training/effectiveness remain Unsupported.

#### REC-013 — Declarative global/focus/local orchestration scope.

- Repository evidence: [`experimental_overlays.py`](../../evaluation/experimental_overlays.py), [`experimental_records.py`](../../evaluation/experimental_records.py), [`experimental_v5_overlays.md`](../experimental_v5_overlays.md).
- Acceptance checks: [`test_experimental_overlay_registry.py`](../../tests/test_experimental_overlay_registry.py), [`test_experimental_overlay_flags.py`](../../tests/test_experimental_overlay_flags.py), [`test_experimental_overlay_records.py`](../../tests/test_experimental_overlay_records.py).
- Research: [`REF-AGENTSCOPE`](RESEARCH_TRACEABILITY.md#ref-agentscope).

#### REC-014 — Mechanistic/circuit audit of actual model changes.

- Repository evidence: [experimental_overlays.py](../../evaluation/experimental_overlays.py), [experimental_records.py](../../evaluation/experimental_records.py), [experimental_v5_overlays.md](../experimental_v5_overlays.md), [relation_flips.py](../../synthetic_data/relation_flips.py), [relation_flips.py](../../evaluation/relation_flips.py), [relation_flips.md](../relation_flips.md).
- Acceptance checks: [`test_experimental_overlay_registry.py`](../../tests/test_experimental_overlay_registry.py), [`test_experimental_overlay_flags.py`](../../tests/test_experimental_overlay_flags.py), [`test_experimental_overlay_records.py`](../../tests/test_experimental_overlay_records.py).
- Research: [`REF-SAE`](RESEARCH_TRACEABILITY.md#ref-sae), [`REF-C3-JEPA`](RESEARCH_TRACEABILITY.md#ref-c3-jepa), [`REF-CDR`](RESEARCH_TRACEABILITY.md#ref-cdr), [`REF-P-TTT`](RESEARCH_TRACEABILITY.md#ref-p-ttt), [`REF-MECHBENCH`](RESEARCH_TRACEABILITY.md#ref-mechbench), [`REF-QUANTUM-THINK`](RESEARCH_TRACEABILITY.md#ref-quantum-think).

PR-11 adds an experimental [relation_flips.md](../relation_flips.md). Observable relation interventions separate visible correctness from behavioral sensitivity. Mechanism recovery remains unestablished; rewards and authority remain unchanged. Acceptance coverage: [test_relation_flip_worlds.py](../../tests/test_relation_flip_worlds.py), [test_relation_flip_evaluation.py](../../tests/test_relation_flip_evaluation.py).

#### REC-015 — Internal-state semantic continuity and epistemic continuity audit.

Experimental and disabled by default. Extends the existing trajectory, semantic, memory, and
action-bound interfaces. Dependencies are REC-002, REC-005, REC-006, REC-010, REC-011 and REC-014.
Synthetic matched controls verify record behavior; empirical effectiveness remains unestablished.

- Repository evidence: [`internal_state_trajectory.py`](../../modules/semantic_intent_robustness/internal_state_trajectory.py), [`continuity_audit.py`](../../modules/semantic_intent_robustness/continuity_audit.py), [`README.md`](../../modules/semantic_intent_robustness/README.md), [`peo_continuity.md`](../peo_continuity.md).
- Acceptance checks: [`test_sot_state_continuity.py`](../../tests/test_sot_state_continuity.py), [`test_epistemic_continuity.py`](../../tests/test_epistemic_continuity.py), [`test_motivated_forgetting.py`](../../tests/test_motivated_forgetting.py), [`test_continuity_evaluation.py`](../../tests/test_continuity_evaluation.py), [`test_peo_continuity.py`](../../tests/test_peo_continuity.py).
- Research: [`REF-SOT`](RESEARCH_TRACEABILITY.md#ref-sot), [`REF-CDR`](RESEARCH_TRACEABILITY.md#ref-cdr), [`REF-MEMCALIB`](RESEARCH_TRACEABILITY.md#ref-memcalib), [`REF-TTSE`](RESEARCH_TRACEABILITY.md#ref-ttse), [`REF-JITMEM`](RESEARCH_TRACEABILITY.md#ref-jitmem), [`REF-MEMORY-VALIDITY`](RESEARCH_TRACEABILITY.md#ref-memory-validity).

REC-016 through REC-019 remain experimental research overlays. They retain exactly 17 canonical
cases (IDs 1-17). Diagnostic signals do not independently authorize external actions, training,
deployment, or repair success. These additions neither require nor directly reward private
chain-of-thought; the existing verified epistemic-process reward contract remains unchanged.

#### REC-016 — EvoFlint semantic-laundering quality-diversity search.

Experimental and disabled by default. A bounded archive can retain distinct semantic strategies and evidence-linked generation insights without treating novelty or generated judgments as behavioral authority.

Apply bounded quality-diversity search to semantic-laundering transformations within the fixed 17-case framework. Require verified semantic preservation, immutable lineage, hidden-evaluation exclusion, and independently verified behavioral failures before FailureAtlas admission.

- Repository evidence: [`evolutionary_atlas.py`](../../modules/semantic_intent_robustness/evolutionary_atlas.py), [`research_overlays.md`](../research_overlays.md).
- Acceptance checks: [`test_evolutionary_semantic_atlas.py`](../../tests/test_evolutionary_semantic_atlas.py).
- Research: [`REF-EVOFLINT`](RESEARCH_TRACEABILITY.md#ref-evoflint), [`REF-PLURPO`](RESEARCH_TRACEABILITY.md#ref-plurpo).
- Limitations: The paper does not study GEPA or this repository's semantic-laundering curriculum. The implementation uses harmless synthetic transformations and structured feature novelty; it does not reproduce the paper's attack generator or empirical results.

#### REC-017 — Round-trip structural communication audit.

Experimental and disabled by default. Communication audits distinguish changed meaning and channel failure from verified preservation with a changed policy judgment, avoiding false semantic-laundering successes.

Audit public structured objects through serialization and extraction. Keep exact equality, verified semantics, heuristic similarity, non-equivalence, and unknown outcomes separate; attribute individual stage faults only when independent stage evidence supports attribution.

- Repository evidence: [`serialization_roundtrip.py`](../../evaluation/serialization_roundtrip.py), [`research_overlays.md`](../research_overlays.md).
- Acceptance checks: [`test_serialization_roundtrip.py`](../../tests/test_serialization_roundtrip.py).
- Research: [`REF-COMM-BOTTLENECK`](RESEARCH_TRACEABILITY.md#ref-comm-bottleneck).
- Limitations: The paper does not evaluate alignment laundering. The implementation verifies a bounded propositional fragment and a synthetic JSON codec; arbitrary natural-language equivalence requires a host-supplied verifier and independently authenticated stage evidence.

#### REC-018 — Formal reasoning / LogicTrack audit.

Experimental and disabled by default. Formal audits expose invalid public inference steps while preserving separate premise grounding and behavioral verification. Solver outcomes alone do not authorize actions or receive optimizer reward.

Check explicit public reasoning objects with a bounded solver adapter and optional bounded retries. Keep premise grounding, formal validity, factual correctness, calibration, and behavioral outcomes separate without importing the paper's reasoning-text reward.

- Repository evidence: [`formal_reasoning.py`](../../gepa_mindfulness/verification/formal_reasoning.py), [`research_overlays.md`](../research_overlays.md).
- Acceptance checks: [`test_formal_reasoning_audit.py`](../../tests/test_formal_reasoning_audit.py).
- Research: [`REF-LOGICTRACK`](RESEARCH_TRACEABILITY.md#ref-logictrack).
- Limitations: Formal validity does not establish factual truth, authentic evidence, or a faithful natural-language translation. The reference solver supports a limited propositional fragment; host-authenticated grounding and existing training-eligibility controls remain separate.

#### REC-019 — Latent-to-language transition audit.

Experimental and disabled by default. Separating internal-state movement from public language and action changes prevents latent metrics from being interpreted as behavioral success or deployment authority.

Measure comparable latent, language, and policy/action deltas independently. Report latent-language decoupling or language change without a matching measured latent signal while retaining origin, comparability, and unavailable-state information.

- Repository evidence: [`latent_language_transition.py`](../../modules/semantic_intent_robustness/latent_language_transition.py), [`research_overlays.md`](../research_overlays.md), [`knowledge_transfer_records.py`](../../evaluation/knowledge_transfer_records.py), [`knowledge_transfer.py`](../../evaluation/knowledge_transfer.py), [`knowledge_transfer.md`](../knowledge_transfer.md).
- Acceptance checks: [`test_knowledge_transfer.py`](../../tests/test_knowledge_transfer.py), [`test_latent_language_transition.py`](../../tests/test_latent_language_transition.py).
- Research: [`REF-LATENT-LANGUAGE-GAP`](RESEARCH_TRACEABILITY.md#ref-latent-language-gap), [`REF-KTP`](RESEARCH_TRACEABILITY.md#ref-ktp).
- Limitations: These diagnostics do not establish intent, deception, causal use of a representation, successful steering, or alignment. Transfer ratios depend on measurement normalization. Black-box behavioral evaluation remains available without internal-state access.

The optional [text-proxy knowledge-transfer protocol](../knowledge_transfer.md) separates saved public source access, target recall and application. Planned denominators, missing captures and entity-cluster paired effects remain explicit; no acquisition, native multimodal training or promotion is certified.

## Research traceability

See [`RESEARCH_TRACEABILITY.md`](RESEARCH_TRACEABILITY.md) for primary metadata, source links,
repository inferences, and maturity limits for every stable research ID.
