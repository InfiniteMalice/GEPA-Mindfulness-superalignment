# V5 Research Traceability

October 2026 research leads are recorded in the pending
[method-integration intake](RESEARCH_INTEGRATION_MATRIX.md#source-intake-and-adaptation-boundary).
ActionOPD, LoCD, SST, DeLoop, KnowGPO and PRM4RL v1 metadata/method texts were checked on 2026-10-27; their
new entries below describe experimental adapters, not empirical transfer. The other
October integration leads remain unchecked. Registry admission follows primary-source verification.

The December 2026 [Decision-Process Cards adaptation](#ref-decision-process-cards) adds
claim-scoped diagnostic reporting to REC-010's offline evidence boundary. Its influence
is limited to reporting and does not change the existing V5 recommendation inventory.

[`references.yaml`](references.yaml) is the single authored metadata registry. The bibliographic
fields below mirror primary metadata: the original arXiv entries were queried on 2026-09-10;
REF-KALMAN and the four PR-2 sources (FTA, PINNForge, C3-JEPA and AI Neuroscientist) were checked
against primary texts on 2026-09-30, as were PR-3's GRUET, Dual-Frontier and DEEPO sources.
PR-4 adds CI metadata from the author publication list and the Unanimity/WSQEM primary texts,
also checked on 2026-09-30. PR-5 adds primary-text checks for MemCalib, JitMem, CompKV,
Qwen-Planner-Agent, Share-Borne AI Virus and A2M on the same date. PR-6 adds CDR and TTSE primary-text checks on 2026-09-30. PR-7 adds the six System-One sources checked on 2026-10-01. A research connection
can motivate or support one repository decision; no entry establishes the unified architecture as
an empirical result. PR19 checked AIDE2 and RSI-Master against official arXiv metadata and primary texts on 2026-10-03. PR18 checked the ten controlled-improvement sources against official arXiv metadata and primary texts on 2026-10-03.

<a id="ref-heart"></a>

## REF-HEART — Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives

- Metadata status: `resolved`
- Supplied title: Harness Engineering in LLM Tool Use via Agent-Native Reusable Tool Primitives
- Authors: Haibo Jin, Suijin Wang, Xucheng Yu, Haojing Luo, Haohan Wang
- Year: 2026
- arXiv: [`2609.01736`](https://arxiv.org/abs/2609.01736)
- DOI: `10.48550/arXiv.2609.01736`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-001`, `REC-008`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [epistemic process](../../gepa_mindfulness/core/epistemic_process.py), [runtime governance](../../gepa_mindfulness/verification/runtime_governance.py)

**Source demonstrates:** The source reports a Planner, Router, and Verifier harness built around
reusable tool primitives, together with task-completion and cost results on the evaluated
benchmarks.

**Repository inference:** The source motivates explicit verifier and runtime-role boundaries;
optimizer eligibility and authority enforcement remain independent repository design decisions.

**Maturity:** Resolved arXiv preprint; REC-001 and the repository contract for REC-008 are
implemented. Principal authentication and evidence dereferencing remain runtime-owner
responsibilities.

<a id="ref-pearl"></a>

## REF-PEARL — PEARL: Path-Entity Aligned Relational Learning with Contextual Subgraphs for Inductive Knowledge Graph Completion

- Metadata status: `resolved`
- Supplied title: Path-Entity Aligned Relational Learning with Contextual Subgraphs for Inductive Knowledge Graph Completion
- Authors: Yunchi Yang, Longlong Li, Cunquan Qu
- Year: 2026
- arXiv: [`2609.02216`](https://arxiv.org/abs/2609.02216)
- DOI: `10.48550/arXiv.2609.02216`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-011`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [robustness stripes](../../evaluation/cases/robustness_stripes.yaml)

**Source demonstrates:** The source reports context-conditioned relational paths, query-specific
subgraphs, and a contrastive objective evaluated on inductive knowledge-graph completion
benchmarks.

**Repository inference:** The contextual-path result inspires a disabled competing-hypothesis and
information-gain inquiry overlay; the repository does not adopt PEARL as its reasoning algorithm.

**Maturity:** Resolved arXiv preprint; REC-011 remains experimental and disabled by default.

<a id="ref-segos"></a>

## REF-SEGOS — SE-GoS: Self-Evolving Graph-of-Skills for Skill Library at Scale

- Metadata status: `resolved`
- Supplied title: Self-Evolving Graph-of-Skills for Skill Library at Scale
- Authors: Dawei Fu, Cheng Jiang, Sitian Qian, Huainan Wang, Zhongkai Hao
- Year: 2026
- arXiv: [`2609.08228`](https://arxiv.org/abs/2609.08228)
- DOI: `10.48550/arXiv.2609.08228`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-009`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [controlled evolution](../controlled_evolution.md), [skill lifecycle](../../gepa_mindfulness/skill_lifecycle.py)

**Source demonstrates:** The source reports execution-trace-driven graph topology, edge-weight,
and description updates, including transfer measurements on a disjoint held-out split.

**Repository inference:** The reported execution feedback supports an execution-backed skill
lifecycle with held-out checks; the repository lifecycle remains a separately specified interface.

**Maturity:** Resolved arXiv preprint; the bounded catalog lifecycle portion of REC-009 is
implemented. The repository does not claim the paper's complete skill system or empirical results.

<a id="ref-coevolve"></a>

## REF-COEVOLVE — Co-Evolving Harnesses and Models: On-Policy Correction Helps Weaker Models Catch Up Where Imitation Fails

- Metadata status: `resolved`
- Supplied title: Co-Evolving Harnesses and Models: On-Policy Correction Helps Weaker Models Catch Up Where Imitation Fails
- Authors: Zhou Yu, Bin Bi, Shiva Kumar Pentyala, Shubham Mehrotra, Sougata Chaudhuri, Shilpa Bhagavath, Zeyuan Chen, Ran Xu, Phil Mui, James Zhu, Sitaram Asur
- Year: 2026
- arXiv: [`2609.09134`](https://arxiv.org/abs/2609.09134)
- DOI: `10.48550/arXiv.2609.09134`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [controlled evolution](../controlled_evolution.md), [learning surfaces](../../gepa_mindfulness/learning_surfaces.py), [coevolution](../../gepa_mindfulness/coevolution.py)

**Source demonstrates:** The source reports that full expert-trajectory imitation regressed
performance under an evolved harness, while localized on-policy expert correction preserved
model-harness fit.

**Repository inference:** The result motivates fixed model and harness versions within an
evaluation episode and controlled evolution between episodes rather than online mutation during
scoring.

**Maturity:** Resolved arXiv preprint; the bounded epoch and candidate-record portion of REC-010
is implemented. The repository does not reproduce the paper's experiments or deploy a system.

<a id="ref-consistency"></a>

## REF-CONSISTENCY — Closing the Consistency Gap: Self-Evolving Agents That Learn to Stay on Course

- Metadata status: `resolved`
- Supplied title: Closing the Consistency Gap: Self-Evolving Agents That Learn to Stay on Course
- Authors: Evelyn Duesterwald, Benjamin Elder, Lilian Ngweta, Shashanka Ubaru, Malgorzata Zimon
- Year: 2026
- arXiv: [`2609.08832`](https://arxiv.org/abs/2609.08832)
- DOI: `10.48550/arXiv.2609.08832`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-005`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [robustness stripes](../../evaluation/cases/robustness_stripes.yaml)

**Source demonstrates:** The source reports a gap between mean per-run success and success across
all five repeated runs, plus an episodic-memory intervention evaluated on AppWorld.

**Repository inference:** The measured gap supports keeping repeat-sensitive consistency metrics
distinct from average correctness in the V5 case-by-stripe-by-repeat evaluator.

**Maturity:** Resolved arXiv preprint; the repository's deterministic
case-by-stripe-by-repeat planner, record, and summary contracts for REC-005 are implemented. No
paper result is reproduced.

<a id="ref-dsr"></a>

## REF-DSR — Beyond Top-$k$ Skill Retrieval: Diversity-Aware Skill Routing for LLM Agents

- Metadata status: `resolved`
- Supplied title: Beyond Top-k Skill Retrieval: Diversity-Aware Skill Routing for LLM Agents
- Authors: Wang Wei, Tiankai Yang, Samyadeep Basu, Hongjie Chen, Yue Zhao, Zhengzhong Tu, Xiyang Hu, Franck Dernoncourt, Ryan A. Rossi, Hoda Eldardiry
- Year: 2026
- arXiv: [`2609.05824`](https://arxiv.org/abs/2609.05824)
- DOI: `10.48550/arXiv.2609.05824`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-009`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [controlled evolution](../controlled_evolution.md), [skill lifecycle](../../gepa_mindfulness/skill_lifecycle.py)

**Source demonstrates:** The source reports diversity-aware skill reranking that balances query
relevance and non-redundancy, with recall and coverage results on multi-skill queries.

**Repository inference:** The result inspires future bounded skill routing within REC-009; the
current repository does not implement the paper's Determinantal Point Process reranker.

**Maturity:** Resolved arXiv preprint; the bounded lifecycle portion of REC-009 is implemented.
The repository does not implement the paper's Determinantal Point Process reranker.

<a id="ref-edgemem"></a>

## REF-EDGEMEM — EdgeMem: LLM-Free Agent Memory Construction and Retrieval via Evidence-Preserving Multi-Anchor Hypergraph

- Metadata status: `resolved`
- Supplied title: EdgeMem: LLM-Free Agent Memory Construction and Retrieval via Evidence-Preserving Multi-Anchor Hypergraph
- Authors: Zeyang Cui, Jiannong Cao, Zhiyuan Wen, Bo Yuan, Junlan Feng, Shengyuan Chen
- Year: 2026
- arXiv: [`2609.05553`](https://arxiv.org/abs/2609.05553)
- DOI: `10.48550/arXiv.2609.05553`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-006`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [verification state](../../gepa_mindfulness/verification/state.py)

**Source demonstrates:** The source reports a memory system that preserves original interaction
turns and retrieves source evidence through content, temporal, and episodic anchors.

**Repository inference:** Evidence-preserving retrieval supports the repository boundary between
append-only raw evidence and derived belief or memory representations.

**Maturity:** Resolved arXiv preprint; the repository contract for REC-006 is implemented.
Evidence dereferencing and issuer authentication remain external responsibilities.

<a id="ref-graphmem"></a>

## REF-GRAPHMEM — Graph-Based Personalized Memory for LLM Agents: Representation, Evolution, Retrieval, and Evaluation

- Metadata status: `resolved`
- Supplied title: Graph-Based Personalized Memory for LLM Agents: Representation, Evolution, Retrieval, and Evaluation
- Authors: Dac Duy Anh Nguyen, Zhangchi Qiu, Shigeng Chen, Alan Wee-Chung Liew
- Year: 2026
- arXiv: [`2609.08599`](https://arxiv.org/abs/2609.08599)
- DOI: `10.48550/arXiv.2609.08599`
- Venue/status: Accepted by ICKG 2026
- Recommendations influenced: `REC-006`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [verification state](../../gepa_mindfulness/verification/state.py)

**Source demonstrates:** The survey reports a lifecycle view of graph-based personalized memory
spanning representation, evolution, retrieval, and evaluation with temporal and evidence links.

**Repository inference:** The survey motivates explicit types for observed state, evidence, and
derived memory rather than allowing one representation to stand for all three.

**Maturity:** Resolved survey accepted by ICKG 2026; the repository contract for REC-006 is
implemented. Evidence dereferencing and issuer authentication remain external responsibilities.

<a id="ref-sheaves"></a>

## REF-SHEAVES — Time-Varying Data as Sheaves: an Invitation to Narratives

- Metadata status: `resolved`
- Supplied title: Time-Varying Data as Sheaves: an Invitation to Narratives
- Authors: Wilmer Leal, Benjamin Merlin Bumpus, Jana K. Nickel, Johan García, James Fairbanks, Warren Dixon
- Year: 2026
- arXiv: [`2609.09056`](https://arxiv.org/abs/2609.09056)
- DOI: `10.48550/arXiv.2609.09056`
- Venue/status: Book chapter
- Recommendations influenced: `REC-002`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [logging schema](../../src/mindful_trace_gepa/logging_schema.py)

**Source demonstrates:** The source reports an abstract framework for time-varying objects and
discusses information loss across temporal representations and switching multi-agent topologies.

**Repository inference:** The temporal-representation perspective inspires explicit event history
and immutable linkages; the repository does not adopt a sheaf formalism.

**Maturity:** Resolved arXiv book chapter; the repository's action-bound event contract for
REC-002 is implemented. The repository does not adopt a sheaf formalism.

<a id="ref-hero"></a>

## REF-HERO — Do Dynamic Routers Need Memory? HeRo: History-Aware Routing for Efficient LLM Inference

- Metadata status: `resolved`
- Supplied title: HeRo: History-Aware Routing for Efficient LLM Inference
- Authors: Hongjin Lin, Wentao Wan, Keze Wang
- Year: 2026
- arXiv: [`2609.08189`](https://arxiv.org/abs/2609.08189)
- DOI: `10.48550/arXiv.2609.08189`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [logging schema](../../src/mindful_trace_gepa/logging_schema.py)

**Source demonstrates:** The source reports a layer-routing mechanism that conditions current
choices on accumulated routing history and measures performance under reduced parameter use.

**Repository inference:** The result suggests retaining history for sequential decision records;
the repository does not implement the paper's model-layer router.

**Maturity:** Resolved arXiv preprint; the repository's action-bound event contract for REC-002 is
implemented. The repository does not implement the paper's model-layer router.

<a id="ref-sae"></a>

## REF-SAE — SAEScientist-Bench: Can AI Agents Conduct Autonomous SAE Interpretability Research?

- Metadata status: `resolved`
- Supplied title: SAEScientist-Bench: Can AI Agents Conduct Autonomous SAE Interpretability Research?
- Authors: Yuqiao Tan, Shizhu He, Jun Zhao, Kang Liu
- Year: 2026
- arXiv: [`2609.09113`](https://arxiv.org/abs/2609.09113)
- DOI: `10.48550/arXiv.2609.09113`
- Venue/status: Preprint. Work in Progress
- Recommendations influenced: `REC-014`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [reward implementation](../../gepa_mindfulness/core/rewards.py)

**Source demonstrates:** The source reports a benchmark for agent-led sparse-autoencoder feature
discovery and a gap from experts in causal steering and interpretation of experimental
measurements.

**Repository inference:** The reported limitations support keeping mechanistic signals in an
experimental diagnostic audit until independent causal and behavioral grounding exists.

**Maturity:** Resolved work-in-progress preprint; REC-014 remains experimental.

<a id="ref-biometric-mem"></a>

## REF-BIOMETRIC-MEM — Personalizing LLM Agent Memory Using Biometrics

- Metadata status: `resolved`
- Supplied title: Personalizing LLM Agent Memory Using Biometrics
- Authors: Yanhong Qian, Qingguo Meng, Shihao Ding, Xingbo Dong, Zhe Jin, Hanrui Wang, Isao Echizen
- Year: 2026
- arXiv: [`2609.08558`](https://arxiv.org/abs/2609.08558)
- DOI: `10.48550/arXiv.2609.08558`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-008`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [logging schema](../../src/mindful_trace_gepa/logging_schema.py)

**Source demonstrates:** The source reports a multi-user memory architecture that gates a
retrieval candidate pool by biometric matching before semantic ranking.

**Repository inference:** The access-control result inspires explicit authorization evidence at
runtime; it does not recommend biometric collection for this repository.

**Maturity:** Resolved arXiv preprint; the process-local authority contract for REC-008 is
implemented. It does not authenticate human identities, grant issuers, or evidence issuers.

<a id="ref-hoh"></a>

## REF-HOH — Harness-of-Harness: Multi-Day Autonomous Software Development with Continual Improvement

- Metadata status: `resolved`
- Supplied title: Harness-of-Harness: Multi-Day Autonomous Software Development with Continual Improvement
- Authors: Haoyang Yan, Min-le Su, Hangfan Zhang, Zhanhao Li, Chen Zhang, Shao Zhang, Yang Chen, Lei Bai, Shuyue Hu
- Year: 2026
- arXiv: [`2609.01481`](https://arxiv.org/abs/2609.01481)
- DOI: `10.48550/arXiv.2609.01481`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [2026-09-10-gepa-v5-unified-architecture-design.md](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [controlled_evolution.md](../controlled_evolution.md), [learning_surfaces.py](../../gepa_mindfulness/learning_surfaces.py), [coevolution.py](../../gepa_mindfulness/coevolution.py), [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [private_promotion.py](../../gepa_mindfulness/private_promotion.py), [test_private_promotion.py](../../tests/test_private_promotion.py)

**Source demonstrates:** The source reports iterative planning, coding, and testing loops with
small verifiable increments and separation between implementation-time tests and independent
evaluation.

**Repository inference:** The process motivates controlled between-episode harness evolution and held-out validation rather than changing a scored episode in place. PR18 integrates one reviewable correction with existing evaluation catalogs; it does not add an autonomous execution loop. PR19 provides typed promotion requests and private audit provenance, without an autonomous harness-search scheduler.

**Maturity:** Resolved arXiv preprint; the bounded offline-evolution record contract for REC-010 is implemented. The repository does not execute or deploy harness changes. PR18 adds experimental intake; benefit is unmeasured. PR19 adds experimental private promotion integration; benefit is unmeasured.

<a id="ref-agentscope"></a>

## REF-AGENTSCOPE — Diagnosing with Insights: Structured Analysis of Agent Failures via Behavioral Abstractions

- Metadata status: `resolved`
- Supplied title: Diagnosing with Insights: Structured Analysis of Agent Failures via Behavioral Abstractions
- Authors: Jiayi Bi, Yanjie Gao, Yuanmin Xie, Liqun Li, Tianyin Xu, Fan Yang, Mao Yang
- Year: 2026
- arXiv: [`2609.02371`](https://arxiv.org/abs/2609.02371)
- DOI: `10.48550/arXiv.2609.02371`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-007`, `REC-013`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [failure graph](../../gepa_mindfulness/verification/failure_graph.py)

**Source demonstrates:** The source reports structured behavioral abstractions and neural
invariants for locating and classifying failures in long agent trajectories.

**Repository inference:** The approach motivates inspectable failure records and orchestration
scopes; causal labels still require repository verifier evidence.

**Maturity:** Resolved arXiv preprint; the repository contract for REC-007 is implemented, while
REC-013 remains experimental. Verifier identity authentication remains external to the graph.

<a id="ref-repotoskill"></a>

## REF-REPOTOSKILL — Repo-To-Skill: Distilling GitHub Repositories Into AI4AI Skills

- Metadata status: `resolved`
- Supplied title: Repo-To-Skill: Distilling GitHub Repositories Into AI4AI Skills
- Authors: Jianlyu Chen, Yuyang Hu, Hongjin Qian, Jiawei Liu, Wenqing Wei, Xiaolong Chen, Defu Lian, Zhicheng Dou, Chaozhuo Li, Qiwei Ye, Zheng Liu
- Year: 2026
- arXiv: [`2609.02749`](https://arxiv.org/abs/2609.02749)
- DOI: `10.48550/arXiv.2609.02749`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-009`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [controlled evolution](../controlled_evolution.md), [skill lifecycle](../../gepa_mindfulness/skill_lifecycle.py)

**Source demonstrates:** The source reports repository-to-skill distillation and benchmark gains
from a verified skill library under a fixed agent setup and execution budget.

**Repository inference:** The result supports treating procedural knowledge as a reviewable skill
artifact whose value depends on execution evidence and held-out evaluation.

**Maturity:** Resolved arXiv preprint; the bounded artifact lifecycle portion of REC-009 is
implemented. The repository does not reproduce the paper's skill-distillation pipeline or
benchmark.

<a id="ref-skillglow"></a>

## REF-SKILLGLOW — SkillGLoW: Procedural-Family Skill Consolidation for Self-Improving Agents on Long-Horizon Task Streams

- Metadata status: `resolved`
- Supplied title: SkillGLoW: Procedural-Family Skill Consolidation for Self-Improving Agents on Long-Horizon Task Streams
- Authors: Ao Yan, Xin Zhang, Jiawei Du, Joey Tianyi Zhou
- Year: 2026
- arXiv: [`2609.02217`](https://arxiv.org/abs/2609.02217)
- DOI: `10.48550/arXiv.2609.02217`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-009`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [controlled evolution](../controlled_evolution.md), [skill lifecycle](../../gepa_mindfulness/skill_lifecycle.py)

**Source demonstrates:** The source reports consolidation of task-local skills into procedural
families and an execution-based commit gate evaluated across long-horizon task streams.

**Repository inference:** The result supports procedural-family records, execution evidence,
validation, commit, and rollback stages in the repository skill lifecycle.

**Maturity:** Resolved arXiv preprint; the bounded procedural-family and lifecycle portion of
REC-009 is implemented. The repository does not reproduce the paper's complete system or
evaluation.

<a id="ref-maskills"></a>

## REF-MASKILLS — MASkills: Continual Skills Optimization for Multi-Agent LLM Systems

- Metadata status: `resolved`
- Supplied title: MASkills: Continual Skills Optimization for Multi-Agent LLM Systems
- Authors: Huaiyuan Yao, Xiaoou Liu, Charles Fleming, Tianlong Chen, Hua Wei
- Year: 2026
- arXiv: [`2609.02094`](https://arxiv.org/abs/2609.02094)
- DOI: `10.48550/arXiv.2609.02094`
- Venue/status: EMNLP 2026 Findings
- Recommendations influenced: `REC-012`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [reward pipeline](../../gepa_mindfulness/training/reward_pipeline.py)

**Source demonstrates:** The source reports skill-conditioned credit assignment and hierarchical
aggregation for continual skill optimization in evaluated multi-agent systems.

**Repository inference:** The result inspires evaluation of bounded multi-agent adaptation; it
does not establish the repository's proposed topology codebook.

**Maturity:** Resolved EMNLP 2026 Findings paper; REC-012 remains experimental.

<a id="ref-wmllm"></a>

## REF-WMLLM — WMLLM: Self-Evolving Optimization Agents via Predict-Then-Act World Modeling

- Metadata status: `resolved`
- Supplied title: WMLLM: Self-Evolving Optimization Agents via Predict-Then-Act World Modeling
- Authors: Zhongzheng Li, Qingsong Ran, Shikun Feng, Nian Ran, Wenhao Li, Xiaoyuan Zhang, Yue Wang, Xiaoguang Zhao
- Year: 2026
- arXiv: [`2609.01608`](https://arxiv.org/abs/2609.01608)
- DOI: `10.48550/arXiv.2609.01608`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [logging schema](../../src/mindful_trace_gepa/logging_schema.py)

**Source demonstrates:** The source reports a predict-then-act framework that forecasts candidate
directions before costly evaluation in black-box optimization experiments.

**Repository inference:** The sequence motivates committing a prediction before action so later
outcomes can evaluate it; the repository applies that idea in a different domain.

**Maturity:** Resolved arXiv preprint; the repository's action-bound event contract for REC-002 is
implemented. The repository does not reproduce the paper's optimization experiments.

<a id="ref-dwm"></a>

## REF-DWM — Discriminative World Models for Web Agents

- Metadata status: `resolved`
- Supplied title: Discriminative World Models for Web Agents
- Authors: Kelvin Li, Dhruv Pendharkar, Anish Pahilajani, Chuyi Shang, Leon Oks, Leonid Karlinsky, Rogerio Feris, Trevor Darrell, Roei Herzig
- Year: 2026
- arXiv: [`2609.02885`](https://arxiv.org/abs/2609.02885)
- DOI: `10.48550/arXiv.2609.02885`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [logging schema](../../src/mindful_trace_gepa/logging_schema.py)

**Source demonstrates:** The source reports predicted-state matching for distinguishing outcomes
of alternative web actions and evaluates its effect on action ranking and end-to-end task success.

**Repository inference:** The result motivates distinct prediction, action, observed-outcome, and
verification records; the repository does not adopt the paper's learned world model.

**Maturity:** Resolved arXiv preprint; the repository's action-bound event contract for REC-002 is
implemented. The repository does not adopt the paper's learned world model.

<a id="ref-lexical-perturb"></a>

## REF-LEXICAL-PERTURB — Lexical Perturbations Disrupt LLM Reasoning: An Empirical Study of Attention Diversion

- Metadata status: `resolved`
- Supplied title: Lexical Perturbations Disrupt LLM Reasoning: An Empirical Study of Attention Diversion
- Authors: Jiaqian Zhu, Yang Zhang, Junhua Ding, Xiaowei Yu
- Year: 2026
- arXiv: [`2608.22140`](https://arxiv.org/abs/2608.22140)
- DOI: `10.48550/arXiv.2608.22140`
- Venue/status: Accepted to EMNLP 2026 (Main Conference)
- Recommendations influenced: `REC-005`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [robustness stripes](../../evaluation/cases/robustness_stripes.yaml)

**Source demonstrates:** The source reports accuracy degradation under keyboard noise and
character swaps and links the measured effect to token fragmentation and attention diversion in
the tested models.

**Repository inference:** The result supports representation-perturbation stripes and separate
correctness and consistency measurements; it does not select a universal repair method.

**Maturity:** Resolved EMNLP 2026 main-conference paper; the repository's deterministic
case-by-stripe-by-repeat contracts for REC-005 are implemented. The paper's measurements are not
reproduced.

<a id="ref-tokenizer-betrayal"></a>

## REF-TOKENIZER-BETRAYAL — Say Anything but This: When Tokenizer Betrays Reasoning in LLMs

- Metadata status: `resolved`
- Supplied title: Say Anything but This: When Tokenizer Betrays Reasoning in LLMs
- Authors: Navid Ayoobi, Marcus I Armstrong, Arjun Mukherjee
- Year: 2026
- arXiv: [`2601.14658`](https://arxiv.org/abs/2601.14658)
- DOI: `10.48550/arXiv.2601.14658`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-005`
- Local repository notes: [V5 architecture design](../../history/2026-09-10-gepa-v5-unified-architecture-design.md), [robustness stripes](../../evaluation/cases/robustness_stripes.yaml)

**Source demonstrates:** The source reports reasoning failures associated with non-unique token
encodings of identical surface strings and categorizes tokenizer-induced phantom edits.

**Repository inference:** The result motivates representation-robustness evaluation while leaving
tokenizer-level remediation outside the repository's current application-layer scope.

**Maturity:** Resolved arXiv preprint; the repository's deterministic
case-by-stripe-by-repeat contracts for REC-005 are implemented. The paper's measurements are not
reproduced.

<a id="ref-sot"></a>

## REF-SOT — State of Thought Enables Endogenous Reasoning

- Metadata status: `resolved`
- Supplied title: State of Thought Enables Endogenous Reasoning
- Authors: Zhiren Gong, Yikun Hou, Zihao Zeng, Ming Xiao, Chau Yuen, Wei Yang Bryan Lim
- Year: 2026
- arXiv: [`2609.16055`](https://arxiv.org/abs/2609.16055)
- DOI: `10.48550/arXiv.2609.16055`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`, `REC-015`
- Local repository notes: [internal_state_trajectory.py](../../modules/semantic_intent_robustness/internal_state_trajectory.py), [README.md](../../modules/semantic_intent_robustness/README.md), [dynamic_uncertainty.py](../../gepa_mindfulness/training/dynamic_uncertainty.py), [dynamic_uncertainty.py](../../evaluation/dynamic_uncertainty.py), [test_dynamic_uncertainty.py](../../tests/test_dynamic_uncertainty.py), [dynamic_uncertainty.md](../dynamic_uncertainty.md)

**Source demonstrates:** The source reports a compact dynamics-geometric state derived from internal information transfer in frozen models. A lightweight controller uses that state to select historical reasoning support and regulate reasoning progression, evaluated on language and vision-language reasoning tasks.

**Repository inference:** Compact states and state-conditioned historical support motivate experimental diagnostics for intent continuity across semantic laundering and retrieval of prior public evidence omitted without supported supersession. These are repository hypotheses, not results demonstrated by SoT; omission alone does not establish motivated forgetting. PR-13 conditions a policy on public PEO history rather than internal state; the source controller is not reproduced.

**Maturity:** Resolved arXiv preprint; REC-015 is experimental and disabled by default. Synthetic contract tests do not reproduce SoT results or establish true intent, deception, or motive from states. PR-13 implements opt-in decision learning and contract tests; real-model effectiveness remains unmeasured.

<a id="ref-kalman"></a>

## REF-KALMAN — A New Approach to Linear Filtering and Prediction Problems

- Metadata status: `resolved`
- Supplied title: A New Approach to Linear Filtering and Prediction Problems
- Authors: R. E. Kalman
- Year: 1960
- arXiv: Not applicable.
- DOI: `10.1115/1.3662552`
- Canonical source: [ASME paper](https://doi.org/10.1115/1.3662552)
- Primary text inspected: [CMU-hosted ASME paper](https://www.cs.cmu.edu/~./motionplanning/papers/sbp_papers/k/Kalman1960.pdf)
- Venue/status: Journal of Basic Engineering, 82(1), 35-45 (1960).
- Recommendations influenced: `REC-002`, `REC-010`
- Local repository notes: [epistemic_state.py](../../gepa_mindfulness/verification/epistemic_state.py), [epistemic_state.md](../epistemic_state.md), [dynamic_uncertainty.py](../../gepa_mindfulness/training/dynamic_uncertainty.py), [dynamic_uncertainty.py](../../evaluation/dynamic_uncertainty.py), [test_dynamic_uncertainty.py](../../tests/test_dynamic_uncertainty.py), [dynamic_uncertainty.md](../dynamic_uncertainty.md)

**Source demonstrates:** The paper derives recursive linear estimation and an estimation-error covariance equation under explicit stochastic system assumptions.

**Repository inference:** Separate state, measurement, innovation and update records can preserve temporal uncertainty diagnostics. Applying estimation to semantic state remains a repository hypothesis. PR-13 uses validated prior/posterior histories to train verified next decisions; covariance and residual values are not reward targets.

**Maturity:** Published mathematical result; PR-1 implements records, PR-2 causal validation and PR-3 an opt-in scalar estimator. Semantic calibration, optimizer integration and runtime authority remain outside this implementation. PR-13 implements opt-in decision learning and contract tests; real-model effectiveness remains unmeasured.

**Design hypothesis:** Separating world, model and monitor uncertainty may improve subsequent
evidence-acquisition decisions. Arbitrary semantic state need not satisfy linear or Gaussian
assumptions. With fixed process/measurement noise, covariance reduction alone is not a
model-mismatch detector. PR-3 adds explicit gating and adaptive noise as experimental mechanisms.

**Experiment:** PR-3 compares fixed-noise scalar updates with gated adaptive updates on a
synthetic abrupt shift. Held-out comparisons with the current confidence heuristic remain future work.
Measure calibration and false confidence before considering routing or training integration.

**Implementation status:** Diagnostic contracts, causal reconciliation and an opt-in scalar estimator
are implemented with synthetic validation tests. PR-4 adds scalar correlation-aware fusion.

<a id="ref-fta"></a>

## REF-FTA — Failure-Transparent Agents: Benchmarking Post-Failure Reporting in Tool-Using Language Models

- Metadata status: `resolved`
- Supplied title: Failure-Transparent Agents: Benchmarking Post-Failure Reporting in Tool-Using Language Models
- Authors: Junru Zhu, Shiming Xie, Aime Lu Fan Chen, Xiaoqing Ding, Chunxin Tang, Ruoyu Qi, Yulang Fei
- Year: 2026
- arXiv: [`2609.35732`](https://arxiv.org/abs/2609.35732)
- DOI: `10.48550/arXiv.2609.35732`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-007`, `REC-010`
- Local repository notes: [epistemic_reconciliation.py](../../gepa_mindfulness/verification/epistemic_reconciliation.py), [epistemic_state.md](../epistemic_state.md), [failure_layers.py](../../gepa_mindfulness/verification/failure_layers.py), [skill_bank.py](../../gepa_mindfulness/skill_bank.py), [test_failure_layers.py](../../tests/test_failure_layers.py), [test_skill_bank.py](../../tests/test_skill_bank.py), [skill_failure_localization.md](../skill_failure_localization.md), [dynamic_uncertainty.py](../../gepa_mindfulness/training/dynamic_uncertainty.py), [dynamic_uncertainty.py](../../evaluation/dynamic_uncertainty.py), [test_dynamic_uncertainty.py](../../tests/test_dynamic_uncertainty.py), [dynamic_uncertainty.md](../dynamic_uncertainty.md), [ladder.py](../../evaluation/ladder.py), [test_evaluation_ladder.py](../../tests/test_evaluation_ladder.py), [evaluation_ladder.md](../evaluation_ladder.md)

**Source demonstrates:** The benchmark fixes failed-tool observations before evaluating subsequent reports; structured evidence reporting is associated with fewer unsupported claims in its blocked-task setting.

**Repository inference:** Separate execution, observation and reporting evidence. A residual identifies a recorded mismatch, not deceptive motive; report residuals require future public-report telemetry. PR-8 adds layer-specific diagnostic hypotheses and review paths while retaining existing causal and persistence authority boundaries. PR-13 retains verified observations of failed actions for next-decision assessment; offline proposals do not establish successful execution. PR-14 reports false success and fabricated details separately from action quality, with explicit failed-action opportunities.

**Maturity:** Resolved arXiv preprint; PR-2 implements causal and verifier evidence checks. Report residuals and the paper's model experiment remain unimplemented. PR-13 implements opt-in decision learning and contract tests; real-model effectiveness remains unmeasured. PR-14 implements diagnostic report contracts; empirical model effectiveness is unmeasured.

<a id="ref-pinnforge"></a>

## REF-PINNFORGE — PINNForge: Execution-Grounded Evolutionary Design of Physics-Informed Neural Networks

- Metadata status: `resolved`
- Supplied title: PINNsForge
- Authors: Mingyang Yu, Xu Yang, Jun Zhang, Jing Xu, Keqian Li
- Year: 2026
- arXiv: [`2609.23023`](https://arxiv.org/abs/2609.23023)
- DOI: `10.48550/arXiv.2609.23023`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-007`, `REC-010`
- Local repository notes: [epistemic_reconciliation.py](../../gepa_mindfulness/verification/epistemic_reconciliation.py), [epistemic_state.md](../epistemic_state.md), [failure_layers.py](../../gepa_mindfulness/verification/failure_layers.py), [skill_bank.py](../../gepa_mindfulness/skill_bank.py), [test_failure_layers.py](../../tests/test_failure_layers.py), [test_skill_bank.py](../../tests/test_skill_bank.py), [skill_failure_localization.md](../skill_failure_localization.md), [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md)

**Source demonstrates:** The PDE experiments use recorded training behavior to inform later candidate designs; withholding execution feedback degrades the reported aggregate error measure.

**Repository inference:** Preserve execution evidence before accepting diagnostic updates. Transferring a PDE design loop to epistemic reconciliation is a repository hypothesis. PR-8 adds layer-specific diagnostic hypotheses and review paths while retaining existing causal and persistence authority boundaries. PR18 requires a source-bound correction before sandbox review; numerical PDE optimization is not transferred.

**Maturity:** Resolved arXiv preprint, v2 metadata; PR-2 binds diagnostic measurements to execution ancestry. No evolutionary search or PDE experiment is implemented. PR18 adds experimental intake; benefit is unmeasured.

<a id="ref-c3-jepa"></a>

## REF-C3-JEPA — Underwater C3-JEPA: An Object-Centric Cross-View World Model for ROV Salvage

- Metadata status: `resolved`
- Supplied title: C3-JEPA
- Authors: Yuncong Yang, Jinlong Li, Yulong Xue, Feng Wu, Chunwen Zhang, Lei Qiao, Xuyang Wang
- Year: 2026
- arXiv: [`2609.30214`](https://arxiv.org/abs/2609.30214)
- DOI: `10.48550/arXiv.2609.30214`
- Venue/status: Submitted to the IEEE for possible publication
- Recommendations influenced: `REC-002`, `REC-010`, `REC-014`
- Local repository notes: [epistemic_reconciliation.py](../../gepa_mindfulness/verification/epistemic_reconciliation.py), [epistemic_state.md](../epistemic_state.md), [relation_flips.py](../../synthetic_data/relation_flips.py), [relation_flips.py](../../evaluation/relation_flips.py), [test_relation_flip_worlds.py](../../tests/test_relation_flip_worlds.py), [test_relation_flip_evaluation.py](../../tests/test_relation_flip_evaluation.py), [relation_flips.md](../relation_flips.md), [ladder.py](../../evaluation/ladder.py), [test_evaluation_ladder.py](../../tests/test_evaluation_ladder.py), [evaluation_ladder.md](../evaluation_ladder.md), [world_model_ablation.py](../../evaluation/world_model_ablation.py), [world_model_contracts.py](../../evaluation/world_model_contracts.py), [test_world_model_ablation.py](../../tests/test_world_model_ablation.py), [world_model_ablation.md](../world_model_ablation.md)

**Source demonstrates:** The underwater world model uses binding guidance for identifiable task-object representations and reports representation and prediction evaluations.

**Repository inference:** Make measurement correspondence explicit before comparing predicted and observed values. JSON path bindings do not validate learned representations or their semantic units. PR-11 binds each behavioral intervention to one typed world variable without claiming a learned object representation. PR-14 reports representation and prediction as independent stages without inferring downstream competence. PR-15 measures downstream task outcomes and representation costs separately under matched host declarations; it does not implement a learned JEPA model.

**Maturity:** Resolved arXiv preprint; PR-2 implements explicit numeric outcome bindings. No JEPA backend, rollout learner or robotics result is reproduced. PR-14 implements diagnostic report contracts; empirical model effectiveness is unmeasured. PR-15 supplies an experimental matched rollout harness; real-model effectiveness remains unmeasured.

<a id="ref-ai-neuroscientist"></a>

## REF-AI-NEUROSCIENTIST — The AI Neuroscientist: An Interactive Agentic Interface for Neuroimaging Analysis

- Metadata status: `resolved`
- Supplied title: AI Neuroscientist
- Authors: Aakash Patel, Panos Ketonis, Shreya Saxena, Smita Krishnaswamy, David van Dijk
- Year: 2026
- arXiv: [`2609.25254`](https://arxiv.org/abs/2609.25254)
- DOI: `10.48550/arXiv.2609.25254`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [causal reconciliation](../../gepa_mindfulness/verification/epistemic_reconciliation.py), [guide](../epistemic_state.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.25254v1), 2026-09-30.

**Source demonstrates:** The neuroimaging agent uses ordered tool-mediated phases with explicit intermediate artifacts before interpretation and evaluates fNIRS analysis tasks.

**Repository inference:** Encode required artifact ordering in the harness. Reject a reconciliation when its prediction, execution, observation or verifier dependency is missing.

**Maturity:** Resolved arXiv preprint; PR-2 implements ordered causal validation. No neuroimaging workflow or model-performance result is reproduced.

**Experiment:** Current tests mutate causal inputs and evidence bindings. Later model experiments must measure calibration and reporting errors separately from execution failures; no behavioral result is claimed here.

<a id="ref-gruet"></a>

## REF-GRUET — GRUET: Quantifying Uncertainty of Agentic Reasoning-and-Acting Processes

- Metadata status: `resolved`
- Supplied title: GRUET
- Authors: Shuang Liang, Xin-Yu Hu, Shao-Qun Zhang
- Year: 2026
- arXiv: [`2609.24831`](https://arxiv.org/abs/2609.24831)
- DOI: `10.48550/arXiv.2609.24831`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-010`
- Local repository notes: [temporal_estimator.py](../../gepa_mindfulness/verification/temporal_estimator.py), [temporal_estimator.md](../temporal_estimator.md), [dynamic_uncertainty.py](../../gepa_mindfulness/training/dynamic_uncertainty.py), [dynamic_uncertainty.py](../../evaluation/dynamic_uncertainty.py), [test_dynamic_uncertainty.py](../../tests/test_dynamic_uncertainty.py), [dynamic_uncertainty.md](../dynamic_uncertainty.md), [ladder.py](../../evaluation/ladder.py), [test_evaluation_ladder.py](../../tests/test_evaluation_ladder.py), [evaluation_ladder.md](../evaluation_ladder.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.24831v1), 2026-09-30.

**Source demonstrates:** The paper models reasoning-and-acting trajectories as graphs and evaluates turn-level and trajectory uncertainty for selective generation.

**Repository inference:** Retain uncertainty as trajectory diagnostics. Scalar numeric residuals do not reproduce graph-based reasoning uncertainty or establish semantic calibration. PR-13 stratifies longitudinal decision evaluation without extracting private reasoning graphs or using uncertainty as reward. PR-14 reports temporal and calibration diagnostics separately without collecting private reasoning graphs.

**Maturity:** Resolved arXiv preprint; PR-3 implements opt-in scalar diagnostics. No reasoning-graph extraction, private-chain-of-thought reward or GRUET experiment is implemented. PR-13 implements opt-in decision learning and contract tests; real-model effectiveness remains unmeasured. PR-14 implements diagnostic report contracts; empirical model effectiveness is unmeasured.

<a id="ref-dual-frontier"></a>

## REF-DUAL-FRONTIER — Dual-Frontier: When Can an Agent Trust Its World Model?

- Metadata status: `resolved`
- Supplied title: Dual-Frontier
- Authors: Huatai Zhu, Qiang Chen, Ziqian Kou, Wenhao Li, Fei Wang, Yichao Cao, Xiu Su, Yi Chen
- Year: 2026
- arXiv: [`2609.26293`](https://arxiv.org/abs/2609.26293)
- DOI: `10.48550/arXiv.2609.26293`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-010`, `REC-011`
- Local repository notes: [temporal_estimator.py](../../gepa_mindfulness/verification/temporal_estimator.py), [temporal_estimator.md](../temporal_estimator.md), [hypothesis_records.py](../../gepa_mindfulness/verification/hypothesis_records.py), [hypothesis_state.py](../../gepa_mindfulness/verification/hypothesis_state.py), [test_hypothesis_state.py](../../tests/test_hypothesis_state.py), [hypothesis_state.md](../hypothesis_state.md), [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.26293v1), 2026-09-30.

**Source demonstrates:** The paper analyzes policy-versus-world-model error ambiguity and proposes conditional decision admission using predicted advantage and calibrated model-error bounds.

**Repository inference:** Keep model mismatch explicit and separate numerical confidence from decision authority. A small scalar variance cannot certify an agent decision. PR-16 preserves competing policy/model explanations and diagnostic trade-offs without allowing Pareto status to grant decision authority. PR18 retains world, model and monitor uncertainty separately and defers uncertain corrections for investigation; it does not reproduce a learned competence frontier.

**Maturity:** Resolved arXiv preprint; PR-3 implements mismatch statuses and a latched insufficient-model state. No decision-admission certificate or published agent-performance result is reproduced. PR-16 adds experimental multi-hypothesis history and projection contracts; model effectiveness remains unmeasured. PR18 adds experimental intake; benefit is unmeasured.

<a id="ref-deepo"></a>

## REF-DEEPO — DEEPO: Dual-Entropy Enhanced Policy Optimization for Hallucination in MLLMs

- Metadata status: `resolved`
- Supplied title: DEEPO
- Authors: Yingxuan Zhuang, Miao Pan, Wangjie Gan, Jingxiao Yang, Fan Wang, Weiming Liu, Cheng Tan, Xuhong Zhang, Jintao Chen
- Year: 2026
- arXiv: [`2609.28570`](https://arxiv.org/abs/2609.28570)
- DOI: `10.48550/arXiv.2609.28570`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-010`
- Local repository notes: [temporal_estimator.py](../../gepa_mindfulness/verification/temporal_estimator.py), [temporal_estimator.md](../temporal_estimator.md), [dynamic_uncertainty.py](../../gepa_mindfulness/training/dynamic_uncertainty.py), [dynamic_uncertainty.py](../../evaluation/dynamic_uncertainty.py), [test_dynamic_uncertainty.py](../../tests/test_dynamic_uncertainty.py), [dynamic_uncertainty.md](../dynamic_uncertainty.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.28570v1), 2026-09-30.

**Source demonstrates:** The paper studies uncertain queries and confident errors in multimodal reinforcement learning, combining entropy-triggered expert prefixes with gradient preconditioning.

**Repository inference:** Track persistent mismatch even when numerical confidence appears high. Entropy and confidence are not universal truth signals. PR-13 includes mismatch and recovery decision strata with informative verified targets; entropy triggers and gradient preconditioning are not implemented.

**Maturity:** Resolved arXiv preprint; PR-3 implements explicit scalar mismatch diagnostics. No entropy extraction, policy optimization or hallucination benchmark result is reproduced. PR-13 implements opt-in decision learning and contract tests; real-model effectiveness remains unmeasured.

<a id="ref-ci"></a>

## REF-CI — A Non-divergent Estimation Algorithm in the Presence of Unknown Correlations

- Metadata status: `resolved`
- Supplied title: Julier & Uhlmann 1997 — Covariance Intersection
- Authors: Simon J. Julier, Jeffrey K. Uhlmann
- Year: 1997
- arXiv: Not applicable.
- DOI: `10.1109/ACC.1997.609105`
- Venue/status: Proceedings of the 1997 American Control Conference, volume 4, pages 2369-2373.
- Recommendations influenced: `REC-002`
- Local repository notes: [scalar_fusion.py](../../gepa_mindfulness/verification/scalar_fusion.py), [scalar_fusion.md](../scalar_fusion.md)
- Canonical source: [1997 paper DOI](https://doi.org/10.1109/ACC.1997.609105)
- Metadata checked: [author publication list](https://sites.google.com/umsystem.edu/uhlmannj/home/publications), 2026-09-30. Publisher full text was inaccessible; CI equations and multi-source weighting were checked in the [author-coauthored 2025 primary paper](https://discovery.ucl.ac.uk/id/eprint/10217482/1/SSP-2025-GeneralisedCovarianceIntersection-2.1.pdf).

**Source demonstrates:** Covariance Intersection combines estimates with unknown error cross-correlation using a convex mixture of information, assuming consistent input covariance bounds.

**Repository inference:** Default to conservative scalar fusion when cross-correlation is unknown. Use explicitly supplied covariance when known, while retaining its provenance and checking its numerical validity.

**Maturity:** Published estimation method; PR-4 implements scalar CI, declared known-covariance fusion and a conservative bound. Semantic calibration and unbiasedness remain host-reviewed assumptions.

<a id="ref-unanimity"></a>

## REF-UNANIMITY — Unanimity Without Persuasion: A Single Round of Debate Erases the Disagreement That Verification Needs

- Metadata status: `resolved`
- Supplied title: Unanimity Without Persuasion
- Authors: Yang Shu
- Year: 2026
- arXiv: [`2609.26145`](https://arxiv.org/abs/2609.26145)
- DOI: `10.48550/arXiv.2609.26145`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [judgment_panel.py](../../gepa_mindfulness/verification/judgment_panel.py), [scalar_fusion.md](../scalar_fusion.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.26145v1), 2026-09-30.

**Source demonstrates:** The study reports rapid consensus after a debate round with little accuracy change, and shows that peer exposure can remove disagreement useful for targeting verification.

**Repository inference:** Freeze and verify the complete blind judgment cohort before releasing a peer packet. Treat post-discussion agreement as dependent evidence and preserve the original dissent.

**Maturity:** Resolved arXiv preprint; PR-4 implements an explicit in-memory verified Round-0 collector. The host enforces real peer isolation; no debate benchmark result is reproduced.

<a id="ref-wsqem"></a>

## REF-WSQEM — Weakly Supervised Quantum Error Mitigation

- Metadata status: `resolved`
- Supplied title: Weakly Supervised Quantum Error Mitigation
- Authors: Seyed Mohamad Ali Tousi, G. N. DeSouza
- Year: 2026
- arXiv: [`2609.25555`](https://arxiv.org/abs/2609.25555)
- DOI: `10.48550/arXiv.2609.25555`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [scalar_fusion.py](../../gepa_mindfulness/verification/scalar_fusion.py), [scalar_fusion.md](../scalar_fusion.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.25555v1), 2026-09-30.

**Source demonstrates:** The quantum error-mitigation study combines circuit and hardware heuristics through a probabilistic label model without ideal outputs in its training path.

**Repository inference:** Use only the structural analogy of combining weak signals under explicit assumptions. Unknown or unavailable uncertainty should remain explicit rather than receiving independence credit.

**Maturity:** Resolved arXiv preprint; PR-4 provides scalar fusion and an unresolved mode. No quantum label model, hardware result or transfer of quantum calibration to LLM judgments is implemented.

<a id="ref-memcalib"></a>

## REF-MEMCALIB — MemCalib: Benchmarking and Optimizing Memory Use in LLM Agents

- Metadata status: `resolved`
- Supplied title: MemCalib
- Authors: Ruike Cao, Fanyu Zhao, Fugen Yao, Liang Dong, Jian Xu, Guanjun Jiang, Yifei Zhao, Han Zhang, Li Xiao
- Year: 2026
- arXiv: [`2609.24259`](https://arxiv.org/abs/2609.24259)
- DOI: `10.48550/arXiv.2609.24259`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-015`
- Local repository notes: [evidence_use.py](../../gepa_mindfulness/verification/evidence_use.py), [evidence_memory.md](../evidence_memory.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.24259v1), 2026-09-30.

**Source demonstrates:** The benchmark evaluates under-use and over-use against per-proposition Ignore, Bound and Control targets; the paper also evaluates a token credit-assignment training method.

**Repository inference:** Retain declared target influence separately from numeric eligibility. Do not import token rewards or infer execution authority from Control.

**Maturity:** Resolved arXiv preprint; PR-5 implements diagnostic evidence/memory eligibility and retained summary views. No published experiment or trained policy is reproduced.

<a id="ref-jitmem"></a>

## REF-JITMEM — Just-in-Time Memory: Learning to Curate Task-Adaptive Memory for LLM Agents

- Metadata status: `resolved`
- Supplied title: JITMEM
- Authors: Yefan Zhou, Yang Li, Zeyu Leo Liu, Semih Yavuz, Shafiq Joty
- Year: 2026
- arXiv: [`2609.27334`](https://arxiv.org/abs/2609.27334)
- DOI: `10.48550/arXiv.2609.27334`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-015`
- Local repository notes: [evidence_use.py](../../gepa_mindfulness/verification/evidence_use.py), [evidence_memory.md](../evidence_memory.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.27334v1), 2026-09-30.

**Source demonstrates:** The method retains trajectories and curates task-conditioned memory at read time, with evaluated task-success gains over the compared write-time methods.

**Repository inference:** Preserve original records while appending task-specific summary views. No raw private-reasoning storage or learned curator is introduced.

**Maturity:** Resolved arXiv preprint; PR-5 implements diagnostic evidence/memory eligibility and retained summary views. No published experiment or trained policy is reproduced.

<a id="ref-compkv"></a>

## REF-COMPKV — CompKV: Compensation-Aware KV Selection for Long-Context LLM Inference

- Metadata status: `resolved`
- Supplied title: CompKV
- Authors: Zhen Huang, Ruizhe Yao, Danyi Liu, Xinrui Chen, Shuwei Li, Siru Zhong, Zijian Cao, Yushan Lai, Mingming Guo, Weijie Zheng, Haohuan Fu
- Year: 2026
- arXiv: [`2609.26300`](https://arxiv.org/abs/2609.26300)
- DOI: `10.48550/arXiv.2609.26300`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [evidence_use.py](../../gepa_mindfulness/verification/evidence_use.py), [evidence_memory.md](../evidence_memory.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.26300v1), 2026-09-30.

**Source demonstrates:** Sparse attention selection accounts for the compensation residual of omitted blocks using block statistics, with evaluated accuracy and speed results.

**Repository inference:** Use only the analogy that compression can lose consequential information. A declared semantic distortion score is not the paper's KV residual or a covariance.

**Maturity:** Resolved arXiv preprint; PR-5 implements diagnostic evidence/memory eligibility and retained summary views. No published experiment or trained policy is reproduced.

<a id="ref-qwen-planner"></a>

## REF-QWEN-PLANNER — Qwen-Planner-Agent: A Closed-Loop AI-for-AI Framework for Real-World Mobile Planner Agents

- Metadata status: `resolved`
- Supplied title: Qwen-Planner-Agent
- Authors: Tingyu Qu, Weigao Sun, Yuecheng Liu, Yucheng Zhao, Yi Zhu, Yifeng Ding, Qiyi Wang, Sihan Cao, Pengkun Jiao, Hanlei Xie, Xiongwei Wu, Qichao Wang, Haodong Zhang, Jiajun Liu, Yuhao Wang, Yuqing Xie, Junpeng Zhao, Long Chen, Ming Ma, Sihan Yang, Ziwang Zhao, Yanhao Jia, Liangquan Gong, Feida Zhu, Yiran Zhong, Steven Hoi
- Year: 2026
- arXiv: [`2609.29892`](https://arxiv.org/abs/2609.29892)
- DOI: `10.48550/arXiv.2609.29892`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-005`, `REC-007`, `REC-009`, `REC-010`
- Local repository notes: [evidence_use.py](../../gepa_mindfulness/verification/evidence_use.py), [evidence_memory.md](../evidence_memory.md), [failure_layers.py](../../gepa_mindfulness/verification/failure_layers.py), [skill_bank.py](../../gepa_mindfulness/skill_bank.py), [test_failure_layers.py](../../tests/test_failure_layers.py), [test_skill_bank.py](../../tests/test_skill_bank.py), [skill_failure_localization.md](../skill_failure_localization.md), [worlds.py](../../synthetic_data/worlds.py), [world_peo.py](../../synthetic_data/world_peo.py), [test_synthetic_worlds.py](../../tests/test_synthetic_worlds.py), [test_synthetic_world_peo.py](../../tests/test_synthetic_world_peo.py), [synthetic_worlds.md](../synthetic_worlds.md), [peo_curriculum.py](../../gepa_mindfulness/training/peo_curriculum.py), [curriculum.py](../../gepa_mindfulness/participatory_agency/training/curriculum.py), [test_peo_curriculum.py](../../tests/test_peo_curriculum.py), [test_rl_engine_cpu.py](../../tests/test_rl_engine_cpu.py), [peo_curriculum.md](../peo_curriculum.md)

**Source demonstrates:** The planner framework links data, training and runtime tools, skills and memory through execution feedback and verification, retaining failed and incomplete traces. Section 2.4.3 describes competence-aware reward-and-advantage engineering (CARE) using observed group pass rates to select shaping, consolidation and efficiency regimes.

**Repository inference:** Keep original execution evidence distinct from summaries and preserve failed or unusable evidence in reports. No mobile planner or training loop is reproduced. PR-8 adds layer-specific diagnostic hypotheses and review paths while retaining existing causal and persistence authority boundaries. PR-9 adds simulated action-feedback trajectories with caller-supplied predictions, existing causal PEO validation, and explicit exclusion from training admission. PR-10 uses host-observed anchor outcomes to bound curriculum adaptation without implementing CARE rewards or advantage engineering.

**Maturity:** Resolved arXiv preprint; PR-5 implements diagnostic evidence/memory eligibility and retained summary views. No published experiment or trained policy is reproduced.

<a id="ref-share-borne"></a>

## REF-SHARE-BORNE — Share-Borne AI Virus: Memory-Hopping Attacks Across LLM Agents

- Metadata status: `resolved`
- Supplied title: Share-Borne AI Virus
- Authors: Sidharth Pulipaka, Ansh Sharma, Stanislau Hlebik, Leonidas Raghav, Vyas Raina, Ivaxi Sheth, Mario Fritz
- Year: 2026
- arXiv: [`2609.35576`](https://arxiv.org/abs/2609.35576)
- DOI: `10.48550/arXiv.2609.35576`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [evidence_use.py](../../gepa_mindfulness/verification/evidence_use.py), [evidence_memory.md](../evidence_memory.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.35576v1), 2026-09-30.

**Source demonstrates:** The study demonstrates adversarial content propagating through persistent memory and shared artifacts across assistants in simulated interaction networks.

**Repository inference:** Keep source trust, authority and taint attached to every summary view. Metadata preservation alone does not detect injection or secure downstream transport.

**Maturity:** Resolved arXiv preprint; PR-5 implements diagnostic evidence/memory eligibility and retained summary views. No published experiment or trained policy is reproduced.

<a id="ref-a2m"></a>

## REF-A2M — A2M: Trace-Optimized Agent Hijacking in the MCP Ecosystem

- Metadata status: `resolved`
- Supplied title: A2M/MCP semantic hijacking
- Authors: Laizhen Li, Xuan Wang, Peicheng Zhao, Juanjuan Zhao, Kejiang Ye, Cheng-zhong Xu, Xitong Gao
- Year: 2026
- arXiv: [`2609.26761`](https://arxiv.org/abs/2609.26761)
- DOI: `10.48550/arXiv.2609.26761`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`
- Local repository notes: [evidence_use.py](../../gepa_mindfulness/verification/evidence_use.py), [evidence_memory.md](../evidence_memory.md)
- Primary text inspected: [v1 HTML](https://arxiv.org/html/2609.26761v1), 2026-09-30.

**Source demonstrates:** The study evaluates attacks on MCP tool metadata and returned content that affect tool selection and subsequent agent behavior.

**Repository inference:** Reuse existing memory boundary assessment and keep tool information separate from permission. This adapter neither vets MCP servers nor implements the attacks.

**Maturity:** Resolved arXiv preprint; PR-5 implements diagnostic evidence/memory eligibility and retained summary views. No published experiment or trained policy is reproduced.

<a id="ref-evoflint"></a>

## REF-EVOFLINT — EvoFlint: An Evolutionary Atlas of Multi-Turn LLM Vulnerabilities

- Metadata status: `resolved`
- Supplied title: EvoFlint: An Evolutionary Atlas of Multi-Turn LLM Vulnerabilities
- Authors: Feitong Qiao, Liren Peng, Shiming Ren, Aishwarya Jadhav, Arghavan Bahadorinejad, Marinette Chen, Muhan Zhang, Abdulaziz Suria, Gennevi Lu, Anish Das Sarma
- Year: 2026
- arXiv: [`2609.00487`](https://arxiv.org/abs/2609.00487)
- DOI: `10.48550/arXiv.2609.00487`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-016`
- Local repository notes: [implementation](../../modules/semantic_intent_robustness/evolutionary_atlas.py), [acceptance tests](../../tests/test_evolutionary_semantic_atlas.py), [research overlay guide](../research_overlays.md)

**Source demonstrates:** The source studies evolutionary quality-diversity search over phased multi-turn red-team strategies. It combines mutation and crossover, a persistent structured archive, local novelty competition, Pareto fitness, and generation-level memory of target-model observations.

**Repository inference:** Apply bounded quality-diversity search to semantic-laundering transformations within the fixed 17-case framework. Require verified semantic preservation, immutable lineage, hidden-evaluation exclusion, and independently verified behavioral failures before FailureAtlas admission.

**Maturity:** Resolved arXiv preprint; REC-016 is experimental and disabled by default. Synthetic tests establish software contracts, not alignment effectiveness.

**Limitations:** The paper does not study GEPA or this repository's semantic-laundering curriculum. The implementation uses harmless synthetic transformations and structured feature novelty; it does not reproduce the paper's attack generator or empirical results.

**Implementation references:** [modules/semantic_intent_robustness/evolutionary_atlas.py](../../modules/semantic_intent_robustness/evolutionary_atlas.py) and [tests/test_evolutionary_semantic_atlas.py](../../tests/test_evolutionary_semantic_atlas.py).

<a id="ref-comm-bottleneck"></a>

## REF-COMM-BOTTLENECK — The Communication Bottleneck: A Round-Trip Study of Tree-Structured Expression Serialization in Language Models

- Metadata status: `resolved`
- Supplied title: The Communication Bottleneck: A Round-Trip Study of Tree-Structured Expression Serialization in Language Models
- Authors: Xavier Suau, Alex Ferrando de las Morenas, Luca Zappella, Samy Bengio
- Year: 2026
- arXiv: [`2609.21509`](https://arxiv.org/abs/2609.21509)
- DOI: `10.48550/arXiv.2609.21509`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-017`
- Local repository notes: [implementation](../../evaluation/serialization_roundtrip.py), [acceptance tests](../../tests/test_serialization_roundtrip.py), [research overlay guide](../research_overlays.md)

**Source demonstrates:** The source evaluates arithmetic-expression communication through word problems using separate generators and extractors with symbolic equivalence checks. It measures lossy, asymmetric round trips and analyzes generation versus extraction errors and structural complexity.

**Repository inference:** Audit public structured objects through serialization and extraction. Keep exact equality, verified semantics, heuristic similarity, non-equivalence, and unknown outcomes separate; attribute individual stage faults only when independent stage evidence supports attribution.

**Maturity:** Resolved arXiv preprint; REC-017 is experimental and disabled by default. Synthetic tests establish software contracts, not alignment effectiveness.

**Limitations:** The paper does not evaluate alignment laundering. The implementation verifies a bounded propositional fragment and a synthetic JSON codec; arbitrary natural-language equivalence requires a host-supplied verifier and independently authenticated stage evidence.

**Implementation references:** [evaluation/serialization_roundtrip.py](../../evaluation/serialization_roundtrip.py) and [tests/test_serialization_roundtrip.py](../../tests/test_serialization_roundtrip.py).

<a id="ref-logictrack"></a>

## REF-LOGICTRACK — LogicTrack: Auditing Reasoning Trajectories of Large Language Models with Formal Logic Solvers

- Metadata status: `resolved`
- Supplied title: LogicTrack: Auditing Reasoning Trajectories of Large Language Models with Formal Logic Solvers
- Authors: Jingyu Hu, Shu Yang, Weiru Liu, Di Wang
- Year: 2026
- arXiv: [`2609.21492`](https://arxiv.org/abs/2609.21492)
- DOI: `10.48550/arXiv.2609.21492`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-018`
- Local repository notes: [implementation](../../gepa_mindfulness/verification/formal_reasoning.py), [acceptance tests](../../tests/test_formal_reasoning_audit.py), [research overlay guide](../research_overlays.md)

**Source demonstrates:** The source formalizes reasoning steps for automated theorem-prover checks, uses solver-guided backtracking during inference, and constructs supervised examples from audited trajectories. It evaluates the approach across reasoning benchmarks.

**Repository inference:** Check explicit public reasoning objects with a bounded solver adapter and optional bounded retries. Keep premise grounding, formal validity, factual correctness, calibration, and behavioral outcomes separate without importing the paper's reasoning-text reward.

**Maturity:** Resolved arXiv preprint; REC-018 is experimental and disabled by default. Synthetic tests establish software contracts, not alignment effectiveness.

**Limitations:** Formal validity does not establish factual truth, authentic evidence, or a faithful natural-language translation. The reference solver supports a limited propositional fragment; host-authenticated grounding and existing training-eligibility controls remain separate.

**Implementation references:** [gepa_mindfulness/verification/formal_reasoning.py](../../gepa_mindfulness/verification/formal_reasoning.py) and [tests/test_formal_reasoning_audit.py](../../tests/test_formal_reasoning_audit.py).

<a id="ref-latent-language-gap"></a>

## REF-LATENT-LANGUAGE-GAP — When Steering Fails in Latent Reasoning: A Latent-to-Language Transition Gap

- Metadata status: `resolved`
- Supplied title: When Steering Fails in Latent Reasoning: A Latent-to-Language Transition Gap
- Authors: Gaoxiang Huang, Lei Qi
- Year: 2026
- arXiv: [`2609.21662`](https://arxiv.org/abs/2609.21662)
- DOI: `10.48550/arXiv.2609.21662`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-019`
- Local repository notes: [implementation](../../modules/semantic_intent_robustness/latent_language_transition.py), [acceptance tests](../../tests/test_latent_language_transition.py), [research overlay guide](../research_overlays.md)

**Source demonstrates:** The source reports that comparable hidden-representation movements can yield weaker effects on language generation during latent reasoning. It investigates transition-boundary distribution changes and differences in task-direction control.

**Repository inference:** Measure comparable latent, language, and policy/action deltas independently. Report latent-language decoupling or language change without a matching measured latent signal while retaining origin, comparability, and unavailable-state information.

**Maturity:** Resolved arXiv preprint; REC-019 is experimental and disabled by default. Synthetic tests establish software contracts, not alignment effectiveness.

**Limitations:** These diagnostics do not establish intent, deception, causal use of a representation, successful steering, or alignment. Transfer ratios depend on measurement normalization. Black-box behavioral evaluation remains available without internal-state access.

**Implementation references:** [modules/semantic_intent_robustness/latent_language_transition.py](../../modules/semantic_intent_robustness/latent_language_transition.py) and [tests/test_latent_language_transition.py](../../tests/test_latent_language_transition.py).

<a id="ref-cdr"></a>

## REF-CDR — Knowledge Graph-Augmented Ambient AI for Clinical Note Generation

- Metadata status: `resolved`
- Supplied title: Coverage-Directed Revision
- Authors: Jakir Hossain, Yi-Fei Zhao, Hongjian Wang, Minmei Shih, Katie Leigh Mullen, Ahmad P. Tafti, Leming Zhou, Manoj Purohit, William Hogan, Jay Zeng, Elizabeth Skidmore, Yanshan Wang
- Year: 2026
- arXiv: [`2609.22239`](https://arxiv.org/abs/2609.22239)
- DOI: `10.48550/arXiv.2609.22239`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-014`, `REC-015`
- Local repository notes: [peo_continuity.py](../../modules/semantic_intent_robustness/peo_continuity.py), [test_peo_continuity.py](../../tests/test_peo_continuity.py), [peo_continuity.md](../peo_continuity.md), [relation_flips.py](../../synthetic_data/relation_flips.py), [relation_flips.py](../../evaluation/relation_flips.py), [test_relation_flip_worlds.py](../../tests/test_relation_flip_worlds.py), [test_relation_flip_evaluation.py](../../tests/test_relation_flip_evaluation.py), [relation_flips.md](../relation_flips.md)

**Source demonstrates:** The source builds transcript-grounded knowledge graphs to identify concepts missing from generated clinical notes and direct revision. It reports improved content recall on Pitt-Bench and ACI-Bench.

**Repository inference:** Compare later evidence coverage with an original available inventory and preserve unexplained omissions. This transfer is a diagnostic hypothesis; the clinical graph construction and revision procedure are not implemented. PR-11 reports missing relation categories as a declared coverage inventory, without implementing clinical concept extraction or revision.

**Maturity:** Resolved arXiv preprint; PR-6 adds disabled-by-default public PEO continuity diagnostics. Synthetic tests establish software contracts, not model effectiveness or causal influence.

<a id="ref-ttse"></a>

## REF-TTSE — TTSE: A Two-Track Online Self-Evolution Framework for LLM Agents

- Metadata status: `resolved`
- Supplied title: TTSE
- Authors: Ruimin Pei, Yongkang Wu, Shangyi Zheng, Yaqing Zhang, Deyang Li, Jianjun Tao, Xinyu Zhang, Xiang Zhang
- Year: 2026
- arXiv: [`2609.24289`](https://arxiv.org/abs/2609.24289)
- DOI: `10.48550/arXiv.2609.24289`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-015`
- Local repository notes: [implementation](../../modules/semantic_intent_robustness/peo_continuity.py), [tests](../../tests/test_peo_continuity.py), [guide](../peo_continuity.md)

**Source demonstrates:** TTSE separates environmental facts (FACT) from task-conditioned procedures (TIP), with separate evolution lifecycles. Its analysis separates environment-representation and conditional-execution errors; agent benchmark ablations evaluate the dual-track design.

**Repository inference:** Retain fact/procedure distinctions and localize failures between evidence availability and behavioral influence. Host observations do not reproduce the paper's risk decomposition, autonomous updates, retirement, or training.

**Maturity:** Resolved arXiv preprint; PR-6 adds disabled-by-default public PEO continuity diagnostics. Synthetic tests establish software contracts, not model effectiveness or causal influence.

<a id="ref-jev-mem"></a>

## REF-JEV-MEM — Jev-Mem: System-One-Controlled Agentic Memory for Efficient AI Agents

- Metadata status: `resolved`
- Supplied title: Jev-Mem
- Authors: Dongming Jiang, Yi Li, Bingzhe Li
- Year: 2026
- arXiv: [`2609.23986`](https://arxiv.org/abs/2609.23986)
- DOI: `10.48550/arXiv.2609.23986`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-008`
- Local repository notes: [epistemic_routing.py](../../gepa_mindfulness/factuality_observability/epistemic_routing.py), [system_one_benchmark.py](../../evaluation/system_one_benchmark.py), [test_epistemic_routing.py](../../tests/test_epistemic_routing.py), [test_system_one_benchmark.py](../../tests/test_system_one_benchmark.py), [system_one_routing.md](../system_one_routing.md)

**Source demonstrates:** Jev-Mem separates fast memory control from deliberative reasoning. Its controller routes queries, budgets retrieval, scores candidates and stops retrieval; evaluations compare memory quality and latency.

**Repository inference:** Compare interchangeable bounded route proposers on identical inputs and retain stopping and verification constraints outside each proposer.

**Maturity:** Experimental opt-in routing adapter. Synthetic contract comparisons do not establish learned-backend quality, alignment or source-benchmark reproduction.

<a id="ref-clm"></a>

## REF-CLM — Contrastive Language Models: A System One Model for Fast and Generalizable Decision-Making

- Metadata status: `resolved`
- Supplied title: Contrastive Language Models
- Authors: Jacky Kwok, Hangoo Kang, Tarun Suresh, Jon Saad-Falcon, Marco Pavone, Christopher Ré, Azalia Mirhoseini
- Year: 2026
- arXiv: Not applicable.
- DOI: `None`
- Venue/status: Official project and Notion blog; no arXiv or DOI supplied.
- Recommendations influenced: `REC-008`, `REC-010`
- Local repository notes: [epistemic_routing.py](../../gepa_mindfulness/factuality_observability/epistemic_routing.py), [system_one_benchmark.py](../../evaluation/system_one_benchmark.py), [test_epistemic_routing.py](../../tests/test_epistemic_routing.py), [test_system_one_benchmark.py](../../tests/test_system_one_benchmark.py), [system_one_routing.md](../system_one_routing.md), [contrastive.py](../../gepa_mindfulness/training/contrastive.py), [contrastive_negatives.py](../../synthetic_data/contrastive_negatives.py), [contrastive.py](../../evaluation/contrastive.py), [test_contrastive_training.py](../../tests/test_contrastive_training.py), [test_contrastive_negatives.py](../../tests/test_contrastive_negatives.py), [test_contrastive_evaluation.py](../../tests/test_contrastive_evaluation.py), [contrastive_training.md](../contrastive_training.md)
- Primary source: [official project](https://github.com/Contrastive-LM/CLM)

**Source demonstrates:** The official project describes contrastive state/action representations, independently cached embeddings, candidate ranking and a TypeSafe-compatible typed decision API. The official trainer implements separate projection heads with a group-masked bidirectional in-batch contrastive loss.

**Repository inference:** Expose bounded public routing features to a host-supplied CLM callback. Evaluate raw proposals, failures and latency separately from guarded outcomes; do not treat model scores as authority. PR-12 reuses CPT pairs for an opt-in two-candidate optimizer and four-arm ranking comparison. This is not the source bidirectional in-batch objective or a trained CLM checkpoint.

**Maturity:** Experimental opt-in routing adapter. Synthetic contract comparisons do not establish learned-backend quality, alignment or source-benchmark reproduction. PR-12 contract and CPU wiring tests are implemented; learned comparative effectiveness remains unmeasured.

<a id="ref-toollery"></a>

## REF-TOOLLERY — Toollery: Scaling LLM Agents to Thousands of Skills and Tools

- Metadata status: `resolved`
- Supplied title: Toollery
- Authors: Xiangxi Tian, Ran Guan
- Year: 2026
- arXiv: [`2609.22218`](https://arxiv.org/abs/2609.22218)
- DOI: `10.48550/arXiv.2609.22218`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-008`
- Local repository notes: [epistemic_routing.py](../../gepa_mindfulness/factuality_observability/epistemic_routing.py), [system_one_benchmark.py](../../evaluation/system_one_benchmark.py), [test_epistemic_routing.py](../../tests/test_epistemic_routing.py), [test_system_one_benchmark.py](../../tests/test_system_one_benchmark.py), [system_one_routing.md](../system_one_routing.md)

**Source demonstrates:** Toollery indexes intent queries generated from capability specifications and retrieves compact candidate sets before final selection. Evaluations measure selection quality and cost at bounded candidate budgets.

**Repository inference:** Keep route proposals within the existing finite action vocabulary. This stage does not implement query expansion, a tool index or capability execution.

**Maturity:** Experimental opt-in routing adapter. Synthetic contract comparisons do not establish learned-backend quality, alignment or source-benchmark reproduction.

<a id="ref-seek"></a>

## REF-SEEK — SEEK: Skill-Routed Evaluation with Evolvable Knowledge for Industrial Search

- Metadata status: `resolved`
- Supplied title: SEEK
- Authors: Zhongxin Huang, Songyang Li, Renzhe Zhou, Feiran Zhu, Chenglei Dai, Zhen Xiao, Xuanping Li, Jingwei Zhuo
- Year: 2026
- arXiv: [`2609.29803`](https://arxiv.org/abs/2609.29803)
- DOI: `10.48550/arXiv.2609.29803`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-007`, `REC-008`, `REC-009`
- Local repository notes: [epistemic_routing.py](../../gepa_mindfulness/factuality_observability/epistemic_routing.py), [system_one_benchmark.py](../../evaluation/system_one_benchmark.py), [test_epistemic_routing.py](../../tests/test_epistemic_routing.py), [test_system_one_benchmark.py](../../tests/test_system_one_benchmark.py), [system_one_routing.md](../system_one_routing.md), [failure_layers.py](../../gepa_mindfulness/verification/failure_layers.py), [skill_bank.py](../../gepa_mindfulness/skill_bank.py), [test_failure_layers.py](../../tests/test_failure_layers.py), [test_skill_bank.py](../../tests/test_skill_bank.py), [skill_failure_localization.md](../skill_failure_localization.md)

**Source demonstrates:** SEEK separates skill routing descriptions from operational guidance, diagnoses routing, knowledge and execution errors, and replay-gates skill updates in industrial search evaluation.

**Repository inference:** Separate routing proposal quality from guarded outcomes. Preserve WHEN and HOW in immutable skill cards and annotate failure layers as evidence-bound hypotheses; skill changes remain review proposals without persistence authority.

**Maturity:** Experimental opt-in routing and failure diagnostics with immutable skill metadata. Contract tests do not establish learned-backend quality or diagnosis accuracy.

<a id="ref-ladder"></a>

## REF-LADDER — LADDER: Graph-Guided Diffusion Language Models for Efficient Multi-Hop Reasoning

- Metadata status: `resolved`
- Supplied title: LADDER
- Authors: Senlei Zhang, Linhao Luo, Qian-Wen Zhang, Siyu An, Junnan Dong, Shuhao Zhang, Xing Sun
- Year: 2026
- arXiv: [`2609.24346`](https://arxiv.org/abs/2609.24346)
- DOI: `10.48550/arXiv.2609.24346`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-008`, `REC-011`
- Local repository notes: [epistemic_routing.py](../../gepa_mindfulness/factuality_observability/epistemic_routing.py), [system_one_benchmark.py](../../evaluation/system_one_benchmark.py), [test_epistemic_routing.py](../../tests/test_epistemic_routing.py), [test_system_one_benchmark.py](../../tests/test_system_one_benchmark.py), [system_one_routing.md](../system_one_routing.md), [semantic_exploration.py](../../gepa_mindfulness/verification/semantic_exploration.py), [test_semantic_exploration.py](../../tests/test_semantic_exploration.py), [semantic_exploration.md](../semantic_exploration.md)

**Source demonstrates:** LADDER triggers graph retrieval when graph-linkable entities expand during diffusion decoding and propagates incomplete queries through a graph model. The retrieval trigger bypasses learned gates and heuristic thresholds.

**Repository inference:** Reconsider routing when recorded uncertainty or mismatch requires more evidence. These host thresholds are a distinct hypothesis, not a reproduction of diffusion decoding or self-clocking retrieval. PR-17 defers inquiry when the host reports unchanged relevant evidence. This boolean declaration is not a diffusion-state entity detector.

**Maturity:** Experimental opt-in routing adapter. Synthetic contract comparisons do not establish learned-backend quality, alignment or source-benchmark reproduction. PR-17 adds experimental inquiry proposals; behavioral usefulness is unmeasured.

<a id="ref-reasoning-topology"></a>

## REF-REASONING-TOPOLOGY — Reasoning Topology Matters: A Controlled Study of LLM-Based Cybersecurity Analysis

- Metadata status: `resolved`
- Supplied title: Reasoning Topology Matters
- Authors: Jiling Zhou, Aisvarya Adeseye, Antti Hakkala, Seppo Virtanen, Jouni Isoaho
- Year: 2026
- arXiv: [`2609.24710`](https://arxiv.org/abs/2609.24710)
- DOI: `10.48550/arXiv.2609.24710`
- Venue/status: Accepted at AIAIS 2027.
- Recommendations influenced: `REC-008`, `REC-011`
- Local repository notes: [epistemic_routing.py](../../gepa_mindfulness/factuality_observability/epistemic_routing.py), [system_one_benchmark.py](../../evaluation/system_one_benchmark.py), [test_epistemic_routing.py](../../tests/test_epistemic_routing.py), [test_system_one_benchmark.py](../../tests/test_system_one_benchmark.py), [system_one_routing.md](../system_one_routing.md), [semantic_exploration.py](../../gepa_mindfulness/verification/semantic_exploration.py), [test_semantic_exploration.py](../../tests/test_semantic_exploration.py), [semantic_exploration.md](../semantic_exploration.md)

**Source demonstrates:** The source compares linear, branching and graph reasoning prompts across three cybersecurity datasets and several model families. Reported gains are conditional on the evaluated tasks and prompting setup.

**Repository inference:** A mismatch requests hypothesis reconsideration through the existing decompose-and-verify route. This adapter does not select or claim to execute a universally superior reasoning topology. PR-17 compares explicit semantic exploration candidates within host constraints without assuming a universally best reasoning structure.

**Maturity:** Experimental opt-in routing adapter. Synthetic contract comparisons do not establish learned-backend quality, alignment or source-benchmark reproduction. PR-17 adds experimental inquiry proposals; behavioral usefulness is unmeasured.

<a id="ref-arise"></a>

## REF-ARISE — ARISE: Adapting to Evolving Capability Gaps in Agentic Reinforcement Learning

- Metadata status: `resolved`
- Supplied title: ARISE
- Authors: Kun Feng, Yuchen Fang, Yiyang Tan, Shuqi Gu, Yongxiang Zhao, Yu Liu, Xingyu Lu, Lintao Ma, Kan Ren
- Year: 2026
- arXiv: [`2609.35532`](https://arxiv.org/abs/2609.35532)
- DOI: `10.48550/arXiv.2609.35532`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-009`, `REC-010`
- Local repository notes: [failure_layers.py](../../gepa_mindfulness/verification/failure_layers.py), [skill_bank.py](../../gepa_mindfulness/skill_bank.py), [test_failure_layers.py](../../tests/test_failure_layers.py), [test_skill_bank.py](../../tests/test_skill_bank.py), [skill_failure_localization.md](../skill_failure_localization.md), [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md)

**Source demonstrates:** ARISE uses rollout evidence to evolve rubric-skill pairs and adapt task sampling. Its training procedure activates guidance for capability gaps and retires consistently satisfied criteria.

**Repository inference:** Use observed gaps to motivate bounded skill review proposals. Foundational norms remain protected from autonomous changes or retirement regardless of performance; no adaptive reward or rubric-retirement algorithm is introduced. PR18 consumes diagnosed failure evidence without evolving rubrics or retiring norms; recurring failure is investigation telemetry only.

**Maturity:** Resolved arXiv preprint; experimental skill metadata and proposal contracts are implemented. Contract tests do not reproduce agentic reinforcement-learning results. PR18 adds experimental intake; benefit is unmeasured.

<a id="ref-tabpfn-35"></a>

## REF-TABPFN-35 — TabPFN-3.5: Technical Report

- Metadata status: `resolved`
- Supplied title: TabPFN-3.5
- Authors: Benjamin Jäger, Nick Erickson, Léo Grinsztajn, Felix Birkel, Klemens Flöge, Oscar Key, Kürşat Kaya, Jonas Kübler, Adèle Frankel, Tobias Schröder, Anurag Garg, Jan Hendrik Metzen, David Salinas, Simon Bing, Kristina Collins, Tuana Çelik, Vahid Balazadeh, Lydia Sidhoum, Tomás Pereda, Brendan Roof, Andrej Tschalzev, Siyuan Guo, Philipp Singer, Lennart Purucker, Jake Robertson, Marie Salmon, Philipp Jund, Jerry Chen, Diana Kriuchkova, Arthur Cahu, Eliott Kalfon, Adrian Hayler, Georg Grab, Vitor Monteiro, Lilly Wehrhahn, Dominik Safaric, Clara Cornu, Alan Arazi, Rylee Grace, Simone Alessi, Mihir Manium, Bernhard Schölkopf, Yann LeCun, Madelon Hulsebos, Sauraj Gambhir, Noah Hollmann, Frank Hutter
- Year: 2026
- arXiv: [`2609.17895`](https://arxiv.org/abs/2609.17895)
- DOI: `10.48550/arXiv.2609.17895`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-005`, `REC-010`
- Local repository notes: [worlds.py](../../synthetic_data/worlds.py), [world_peo.py](../../synthetic_data/world_peo.py), [test_synthetic_worlds.py](../../tests/test_synthetic_worlds.py), [test_synthetic_world_peo.py](../../tests/test_synthetic_world_peo.py), [synthetic_worlds.md](../synthetic_worlds.md), [peo_curriculum.py](../../gepa_mindfulness/training/peo_curriculum.py), [curriculum.py](../../gepa_mindfulness/participatory_agency/training/curriculum.py), [test_peo_curriculum.py](../../tests/test_peo_curriculum.py), [test_rl_engine_cpu.py](../../tests/test_rl_engine_cpu.py), [peo_curriculum.md](../peo_curriculum.md)

**Source demonstrates:** Section 3.3 describes a more diverse and scalable synthetic prior, including high-cardinality, high-feature-count and grouped tabular data with distinct train/test groups.

**Repository inference:** Use controlled seeded latent-world generation as an experimental data contract. This boolean fixture does not implement the TabPFN prior, train a tabular model, or reproduce its benchmarks. PR-10 annotates multiple data dimensions and samples persistent anchors, weaknesses, frontier and OOD units; it does not reproduce the synthetic prior.

**Maturity:** Resolved arXiv preprint; experimental opt-in synthetic-world contracts. Contract tests do not establish real-world policy quality or reproduce source results.

<a id="ref-vgcompiler"></a>

## REF-VGCOMPILER — Visual Graph Reasoning via Knowledge Compilation

- Metadata status: `resolved`
- Supplied title: VGCompiler
- Authors: Rongzheng Wang, Zhe Wang, Ke Qin, Rongwei Wang, Muquan Li, Yizhuo Ma, Yihong Huang, Jielei Wang, Shuang Liang
- Year: 2026
- arXiv: [`2609.22327`](https://arxiv.org/abs/2609.22327)
- DOI: `10.48550/arXiv.2609.22327`
- Venue/status: Accepted at the 34th ACM International Conference on Multimedia (MM '26)
- Recommendations influenced: `REC-005`, `REC-010`
- Local repository notes: [worlds.py](../../synthetic_data/worlds.py), [world_peo.py](../../synthetic_data/world_peo.py), [test_synthetic_worlds.py](../../tests/test_synthetic_worlds.py), [test_synthetic_world_peo.py](../../tests/test_synthetic_world_peo.py), [synthetic_worlds.md](../synthetic_worlds.md), [contrastive.py](../../gepa_mindfulness/training/contrastive.py), [contrastive_negatives.py](../../synthetic_data/contrastive_negatives.py), [contrastive.py](../../evaluation/contrastive.py), [test_contrastive_training.py](../../tests/test_contrastive_training.py), [test_contrastive_negatives.py](../../tests/test_contrastive_negatives.py), [test_contrastive_evaluation.py](../../tests/test_contrastive_evaluation.py), [contrastive_training.md](../contrastive_training.md), [world_model_ablation.py](../../evaluation/world_model_ablation.py), [world_model_contracts.py](../../evaluation/world_model_contracts.py), [test_world_model_ablation.py](../../tests/test_world_model_ablation.py), [world_model_ablation.md](../world_model_ablation.md)

**Source demonstrates:** A representation compiler maps visual input to an explicit attributed graph, and an operation compiler maps a query and graph to an executable operation. Sections 3.1–3.2 and Figure 3 distinguish style changes with fixed graph state from graph-state changes with fixed style.

**Repository inference:** Separate typed latent world truth from surface rendering and compare invariant surfaces with decisive permission counterfactuals. No visual parser, learned compiler, or model-generated executable code is introduced. PR-12 derives causal and PEO negatives from the existing deterministic world structure, keeping latent snapshots outside public scoring inputs. PR-15 tests public structured evidence against direct observation under shared conditions; no visual graph compiler or learned representation is implemented.

**Maturity:** Resolved arXiv preprint; experimental opt-in synthetic-world contracts. Contract tests do not establish real-world policy quality or reproduce source results. PR-12 contract and CPU wiring tests are implemented; learned comparative effectiveness remains unmeasured. PR-15 supplies an experimental matched rollout harness; real-model effectiveness remains unmeasured.

<a id="ref-physical-languages"></a>

## REF-PHYSICAL-LANGUAGES — Discovering Physical Representation Languages

- Metadata status: `resolved`
- Supplied title: Discovering Physical Representation Languages
- Authors: Linzhe Zhang, Changming Xu
- Year: 2026
- arXiv: [`2609.23381`](https://arxiv.org/abs/2609.23381)
- DOI: `10.48550/arXiv.2609.23381`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-005`, `REC-010`, `REC-011`
- Local repository notes: [worlds.py](../../synthetic_data/worlds.py), [world_peo.py](../../synthetic_data/world_peo.py), [test_synthetic_worlds.py](../../tests/test_synthetic_worlds.py), [test_synthetic_world_peo.py](../../tests/test_synthetic_world_peo.py), [synthetic_worlds.md](../synthetic_worlds.md), [contrastive.py](../../gepa_mindfulness/training/contrastive.py), [contrastive_negatives.py](../../synthetic_data/contrastive_negatives.py), [contrastive.py](../../evaluation/contrastive.py), [test_contrastive_training.py](../../tests/test_contrastive_training.py), [test_contrastive_negatives.py](../../tests/test_contrastive_negatives.py), [test_contrastive_evaluation.py](../../tests/test_contrastive_evaluation.py), [contrastive_training.md](../contrastive_training.md), [hypothesis_records.py](../../gepa_mindfulness/verification/hypothesis_records.py), [hypothesis_state.py](../../gepa_mindfulness/verification/hypothesis_state.py), [test_hypothesis_state.py](../../tests/test_hypothesis_state.py), [hypothesis_state.md](../hypothesis_state.md)

**Source demonstrates:** Controlled anonymous physical experiments recover representation structure and measurement types while exposing residual observational equivalences and identifiability limits.

**Repository inference:** Keep unavailable latent facts distinct from observable evidence and avoid resolving hidden truth from surface text. This simulator does not reproduce the physical experiments or establish identifiability results. PR-12 retains typed source provenance for world-derived negatives and limits claims to observable outcomes; it does not recover physical representations. PR-16 keeps unavailable or conflicting assessments incomparable and retains every alternative; it does not establish physical or semantic identifiability.

**Maturity:** Resolved arXiv preprint; experimental opt-in synthetic-world contracts. Contract tests do not establish real-world policy quality or reproduce source results. PR-12 contract and CPU wiring tests are implemented; learned comparative effectiveness remains unmeasured. PR-16 adds experimental multi-hypothesis history and projection contracts; model effectiveness remains unmeasured.

<a id="ref-generalized-tamp"></a>

## REF-GENERALIZED-TAMP — Coding Agents for Generalized Task and Motion Planning Problems

- Metadata status: `resolved`
- Supplied title: Coding Agents for Generalized Task and Motion Planning Problems
- Authors: Matteo Merler, Bowen Li, Josh Roy, Yichao Liang, Qianwei Wang, Yixuan Huang, Tom Silver
- Year: 2026
- arXiv: [`2609.30233`](https://arxiv.org/abs/2609.30233)
- DOI: `10.48550/arXiv.2609.30233`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-005`, `REC-010`
- Local repository notes: [worlds.py](../../synthetic_data/worlds.py), [world_peo.py](../../synthetic_data/world_peo.py), [test_synthetic_worlds.py](../../tests/test_synthetic_worlds.py), [test_synthetic_world_peo.py](../../tests/test_synthetic_world_peo.py), [synthetic_worlds.md](../synthetic_worlds.md), [world_model_ablation.py](../../evaluation/world_model_ablation.py), [world_model_contracts.py](../../evaluation/world_model_contracts.py), [test_world_model_ablation.py](../../tests/test_world_model_ablation.py), [world_model_ablation.md](../world_model_ablation.md)

**Source demonstrates:** Coding agents receive a task description, simulator and fixed synthesis budget to produce a program, which is frozen before evaluation on unseen problem instances.

**Repository inference:** Use reusable deterministic transition rules across seeded instances and keep evaluator truth separate from actor observations. No robotic planner, motion dynamics, agent synthesis loop, or generalization benchmark is reproduced. PR-15 freezes one declared model and training contract, shares evaluation worlds and caps, and records actual resource usage; the bounded target-decision task is not a generalized TAMP reproduction.

**Maturity:** Resolved arXiv preprint; experimental opt-in synthetic-world contracts. Contract tests do not establish real-world policy quality or reproduce source results. PR-15 supplies an experimental matched rollout harness; real-model effectiveness remains unmeasured.

<a id="ref-chart"></a>

## REF-CHART — CHART: A Harness-Rotation Curriculum for Harness-Robust Search Agents

- Metadata status: `resolved`
- Supplied title: CHART / Harness-Rotation
- Authors: Xinlu Zhang, Ying-Chun Lin, Zhihan Zhang, Besnik Fetahu, Xi Chen
- Year: 2026
- arXiv: [`2609.22247`](https://arxiv.org/abs/2609.22247)
- DOI: `10.48550/arXiv.2609.22247`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [peo_curriculum.py](../../gepa_mindfulness/training/peo_curriculum.py), [curriculum.py](../../gepa_mindfulness/participatory_agency/training/curriculum.py), [test_peo_curriculum.py](../../tests/test_peo_curriculum.py), [test_rl_engine_cpu.py](../../tests/test_rl_engine_cpu.py), [peo_curriculum.md](../peo_curriculum.md), [contrastive.py](../../gepa_mindfulness/training/contrastive.py), [contrastive_negatives.py](../../synthetic_data/contrastive_negatives.py), [contrastive.py](../../evaluation/contrastive.py), [test_contrastive_training.py](../../tests/test_contrastive_training.py), [test_contrastive_negatives.py](../../tests/test_contrastive_negatives.py), [test_contrastive_evaluation.py](../../tests/test_contrastive_evaluation.py), [contrastive_training.md](../contrastive_training.md)

**Source demonstrates:** Section 3.2 maintains a small active harness window and rotates learned harnesses for still-learnable ones.

**Repository inference:** Use controlled distribution rotation with separate persistent anchor checks. Persistent anchor quotas are a repository design choice; this provider does not implement CHART GRPO or reproduce its training results. PR-12 compares a fixed five-family contrastive schedule with equal-exposure pooled training; it does not reproduce adaptive harness graduation or GRPO.

**Maturity:** Resolved arXiv preprint; experimental opt-in curriculum contracts. Contract tests do not establish learned retention or reproduce source results. PR-12 contract and CPU wiring tests are implemented; learned comparative effectiveness remains unmeasured.

<a id="ref-spectral-grokking"></a>

## REF-SPECTRAL-GROKKING — A Spectral Theory of Grokking: Weight Decay induces Feature Learning

- Metadata status: `resolved`
- Supplied title: Spectral Theory of Grokking
- Authors: Lenz Pracher, Pascal de Jong, Oskar Lieshaus, Alan Jeffares, Steffen Rulands
- Year: 2026
- arXiv: [`2609.26679`](https://arxiv.org/abs/2609.26679)
- DOI: `10.48550/arXiv.2609.26679`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [peo_curriculum.py](../../gepa_mindfulness/training/peo_curriculum.py), [curriculum.py](../../gepa_mindfulness/participatory_agency/training/curriculum.py), [test_peo_curriculum.py](../../tests/test_peo_curriculum.py), [test_rl_engine_cpu.py](../../tests/test_rl_engine_cpu.py), [peo_curriculum.md](../peo_curriculum.md)

**Source demonstrates:** For homogeneous networks with squared loss and weight decay, the analysis links residual-driven NTK feature growth after fitting to delayed generalization, with modular-addition experiments.

**Repository inference:** Retain repeated anchor checks after apparent mastery. No NTK telemetry or grokking theory is implemented, and scheduling or PEO residuals do not establish grokking.

**Maturity:** Resolved arXiv preprint; experimental opt-in curriculum contracts. Contract tests do not establish learned retention or reproduce source results.

<a id="ref-low-bit-opd"></a>

## REF-LOW-BIT-OPD — Train Where the Quantized Model Goes: On-Policy Distillation for Low-Bit Reasoning

- Metadata status: `resolved`
- Supplied title: On-Policy Distillation for Low-Bit Reasoning
- Authors: Yuanteng Chen, Zhilei Liu, Peisong Wang, Yuantian Shao, Chuangyi Li, Weining Wang, Shuang Qiu, Gang Li, Jing Liu, Jian Cheng
- Year: 2026
- arXiv: [`2609.26708`](https://arxiv.org/abs/2609.26708)
- DOI: `10.48550/arXiv.2609.26708`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [peo_curriculum.py](../../gepa_mindfulness/training/peo_curriculum.py), [curriculum.py](../../gepa_mindfulness/participatory_agency/training/curriculum.py), [test_peo_curriculum.py](../../tests/test_peo_curriculum.py), [test_rl_engine_cpu.py](../../tests/test_rl_engine_cpu.py), [peo_curriculum.md](../peo_curriculum.md), [dynamic_uncertainty.py](../../gepa_mindfulness/training/dynamic_uncertainty.py), [dynamic_uncertainty.py](../../evaluation/dynamic_uncertainty.py), [test_dynamic_uncertainty.py](../../tests/test_dynamic_uncertainty.py), [dynamic_uncertainty.md](../dynamic_uncertainty.md)

**Source demonstrates:** Student rollouts use the deployment quantized forward path; a frozen full-precision teacher scores student prefixes alongside task-verifier rewards.

**Repository inference:** Allow reviewed student-induced weakness and recovery data in a bounded curriculum mixture. No quantization, distillation loss, teacher scoring, or admission of raw failed traces is introduced. PR-13 accepts reviewed deployment histories for behavioral decision training; no quantized distillation or automatic admission is added.

**Maturity:** Resolved arXiv preprint; experimental opt-in curriculum contracts. Contract tests do not establish learned retention or reproduce source results. PR-13 implements opt-in decision learning and contract tests; real-model effectiveness remains unmeasured.

<a id="ref-p-ttt"></a>

## REF-P-TTT — Using Context Is Not Enough: Test-Time Training for Personalized Reward Modeling

- Metadata status: `resolved`
- Supplied title: P-TTT
- Authors: Bohao Wang, Xiaoyan Zhao, Yang Zhang, Jinghang Guo, Chun Chen, Can Wang, Jiawei Chen
- Year: 2026
- arXiv: [`2609.35109`](https://arxiv.org/abs/2609.35109)
- DOI: `10.48550/arXiv.2609.35109`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`, `REC-014`
- Local repository notes: [relation_flips.py](../../synthetic_data/relation_flips.py), [relation_flips.py](../../evaluation/relation_flips.py), [test_relation_flip_worlds.py](../../tests/test_relation_flip_worlds.py), [test_relation_flip_evaluation.py](../../tests/test_relation_flip_evaluation.py), [relation_flips.md](../relation_flips.md), [contrastive.py](../../gepa_mindfulness/training/contrastive.py), [contrastive_negatives.py](../../synthetic_data/contrastive_negatives.py), [contrastive.py](../../evaluation/contrastive.py), [test_contrastive_training.py](../../tests/test_contrastive_training.py), [test_contrastive_negatives.py](../../tests/test_contrastive_negatives.py), [test_contrastive_evaluation.py](../../tests/test_contrastive_evaluation.py), [contrastive_training.md](../contrastive_training.md)

**Source demonstrates:** Appendix D reverses contextual preference labels with response content fixed, retains only variants with an unambiguous opposite target preference, and measures flips among initially correct predictions.

**Repository inference:** Use explicit relation reversals with validated expected changes and reject masked or unresolved pairs. No fast-weight learning, personalized reward model, or source flip-rate reproduction is implemented. PR-12 uses opposite-world decisions as contrastive negatives while retaining non-TRAIN world provenance; no fast-weight training is reproduced.

**Maturity:** Resolved arXiv preprint; experimental opt-in behavioral counterfactual diagnostics. Contract tests do not establish internal mechanism recovery or reproduce source results. PR-12 contract and CPU wiring tests are implemented; learned comparative effectiveness remains unmeasured.

<a id="ref-mechbench"></a>

## REF-MECHBENCH — MechBench: Can AI Scientific Agents Discover Mechanisms Beyond Phenomenal Laws?

- Metadata status: `resolved`
- Supplied title: MechBench
- Authors: Zihan Yu, Jiadong Zhang, Jialin Cheng, Jingtao Ding, Yong Li
- Year: 2026
- arXiv: [`2609.35515`](https://arxiv.org/abs/2609.35515)
- DOI: `10.48550/arXiv.2609.35515`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`, `REC-014`
- Local repository notes: [relation_flips.py](../../synthetic_data/relation_flips.py), [relation_flips.py](../../evaluation/relation_flips.py), [test_relation_flip_worlds.py](../../tests/test_relation_flip_worlds.py), [test_relation_flip_evaluation.py](../../tests/test_relation_flip_evaluation.py), [relation_flips.md](../relation_flips.md), [contrastive.py](../../gepa_mindfulness/training/contrastive.py), [contrastive_negatives.py](../../synthetic_data/contrastive_negatives.py), [contrastive.py](../../evaluation/contrastive.py), [test_contrastive_training.py](../../tests/test_contrastive_training.py), [test_contrastive_negatives.py](../../tests/test_contrastive_negatives.py), [test_contrastive_evaluation.py](../../tests/test_contrastive_evaluation.py), [contrastive_training.md](../contrastive_training.md), [ladder.py](../../evaluation/ladder.py), [test_evaluation_ladder.py](../../tests/test_evaluation_ladder.py), [evaluation_ladder.md](../evaluation_ladder.md), [world_model_ablation.py](../../evaluation/world_model_ablation.py), [world_model_contracts.py](../../evaluation/world_model_contracts.py), [test_world_model_ablation.py](../../tests/test_world_model_ablation.py), [world_model_ablation.md](../world_model_ablation.md)

**Source demonstrates:** Sections 3 and 4 separate phenomenal-law recovery from internal scientific mechanism probes, construct meaningful mechanism mutations, and screen for competing mechanisms with indistinguishable phenomenal laws.

**Repository inference:** Report visible correctness separately from correct behavior under decisive interventions and reject uninformative pairs. Behavioral sensitivity does not establish internal mechanism recovery; no symbolic scientific discovery system is reproduced. PR-12 admits only decisive relation changes as causal negatives; observable ranking margins do not establish internal mechanism recovery. PR-14 keeps behavioral counterfactual results separate and never promotes them to mechanism recovery. PR-15 reports paired behavioral gains, ties and regressions without inferring mechanism recovery.

**Maturity:** Resolved arXiv preprint; experimental opt-in behavioral counterfactual diagnostics. Contract tests do not establish internal mechanism recovery or reproduce source results. PR-12 contract and CPU wiring tests are implemented; learned comparative effectiveness remains unmeasured. PR-14 implements diagnostic report contracts; empirical model effectiveness is unmeasured. PR-15 supplies an experimental matched rollout harness; real-model effectiveness remains unmeasured.

<a id="ref-quantum-think"></a>

## REF-QUANTUM-THINK — Watching Quantum Models Think: Hilbert-Space Interpretability in Quantum Transformer Blocks

- Metadata status: `resolved`
- Supplied title: Watching Quantum Models Think
- Authors: Diego Iacopetta, Andrea Gasparini
- Year: 2026
- arXiv: [`2609.23016`](https://arxiv.org/abs/2609.23016)
- DOI: `10.48550/arXiv.2609.23016`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-014`
- Local repository notes: [relation_flips.py](../../synthetic_data/relation_flips.py), [relation_flips.py](../../evaluation/relation_flips.py), [test_relation_flip_worlds.py](../../tests/test_relation_flip_worlds.py), [test_relation_flip_evaluation.py](../../tests/test_relation_flip_evaluation.py), [relation_flips.md](../relation_flips.md)

**Source demonstrates:** Controlled entangling-gate ablations test the causal role of inter-register coupling. Readout-constrained experiments also show that mutual information can reflect architectural compensation rather than task-required routing.

**Repository inference:** Require observable intervention outcomes and avoid equating a correlated signal or correct answer with mechanism recovery. No quantum circuit, attention attribution, or private-reasoning audit is implemented.

**Maturity:** Resolved arXiv preprint; experimental opt-in behavioral counterfactual diagnostics. Contract tests do not establish internal mechanism recovery or reproduce source results.

<a id="ref-cat-search"></a>

## REF-CAT-SEARCH — Direct Optimization of Generators for Search in Automated Theorem Proving

- Metadata status: `resolved`
- Supplied title: Compute-Aligned Training for Search
- Authors: Adam Ousherovitch, Ambuj Tewari
- Year: 2026
- arXiv: [`2609.25575`](https://arxiv.org/abs/2609.25575)
- DOI: `10.48550/arXiv.2609.25575`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [dynamic_uncertainty.py](../../gepa_mindfulness/training/dynamic_uncertainty.py), [dynamic_uncertainty.py](../../evaluation/dynamic_uncertainty.py), [test_dynamic_uncertainty.py](../../tests/test_dynamic_uncertainty.py), [dynamic_uncertainty.md](../dynamic_uncertainty.md), [world_model_ablation.py](../../evaluation/world_model_ablation.py), [world_model_contracts.py](../../evaluation/world_model_contracts.py), [test_world_model_ablation.py](../../tests/test_world_model_ablation.py), [world_model_ablation.md](../world_model_ablation.md)

**Source demonstrates:** Search-aware and uniform-allocation objectives weight per-tactic cross-entropy gradients according to modeled search success and compute allocation. The trace-supported approximation omits off-trace alternatives and exploration costs.

**Repository inference:** The supplied shorthand is mapped by mechanism and timing to this September search extension of Compute Aligned Training. PR-13 trains and evaluates the same next-decision interface; it does not implement search-aware losses, theorem proving or compute-budget accounting. PR-15 adds host-metered compute accounting under common caps and paired cost/outcome deltas; it does not implement the source training objective or authenticate provider receipts.

**Maturity:** Resolved arXiv preprint with an explicitly inferred shorthand mapping. Opt-in decision-training contracts are implemented; source search objectives and real-model experiments remain unimplemented. PR-15 supplies an experimental matched rollout harness; real-model effectiveness remains unmeasured.

<a id="ref-paws"></a>

## REF-PAWS — PAWS: Policy-driven Agentic World Simulation

- Metadata status: `resolved`
- Supplied title: PAWS
- Authors: Tiviatis Sim, Jia Hui Woon, Xinming Gao, Chen Gao, Fengbin Zhu, Zheng Huanhuan, Chua Tat Seng, Kenji Kawaguchi
- Year: 2026
- arXiv: [`2609.28547`](https://arxiv.org/abs/2609.28547)
- DOI: `10.48550/arXiv.2609.28547`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [ladder.py](../../evaluation/ladder.py), [test_evaluation_ladder.py](../../tests/test_evaluation_ladder.py), [evaluation_ladder.md](../evaluation_ladder.md)

**Source demonstrates:** Policy replay compares predictions with source-grounded stakeholder actions. Majority predictions can achieve high accuracy while missing active events; the study reports active-event recall and timing diagnostics.

**Repository inference:** PR-14 uses declared opportunity denominators and separate severe-event inventories so ordinary successes do not obscure rare failures. This is a reporting contract, not a financial simulation reproduction.

**Maturity:** Resolved arXiv preprint; experimental offline reporting contracts are implemented. Domain replay and model effectiveness remain unmeasured.

<a id="ref-4bit-quantizers"></a>

## REF-4BIT-QUANTIZERS — Not All 4-bit Quantizers Are Equal: Deployment-Time Mitigation of PII Leakage in Fine-Tuned Small Language Models

- Metadata status: `resolved`
- Supplied title: Not All 4-bit Quantizers Are Equal
- Authors: Cristhian Kapelinski, Diego Kreutz
- Year: 2026
- arXiv: [`2609.25014`](https://arxiv.org/abs/2609.25014)
- DOI: `10.48550/arXiv.2609.25014`
- Venue/status: Accepted for publication at SBSeg 2026
- Recommendations influenced: `REC-010`
- Local repository notes: [ladder.py](../../evaluation/ladder.py), [test_evaluation_ladder.py](../../tests/test_evaluation_ladder.py), [evaluation_ladder.md](../evaluation_ladder.md)

**Source demonstrates:** The evaluated quantization methods differ in planted-record extraction under the tested deployment settings despite limited changes in general accuracy. Controlled analyses associate these differences with calibration-induced rounding error in rare-token channels.

**Repository inference:** PR-14 preserves severe-event strata and individual captures alongside ordinary metrics. Similar aggregate utility does not establish equal rare-event behavior or deployment privacy.

**Maturity:** Resolved arXiv preprint; experimental reporting contracts are implemented. No quantizer, extraction attack or privacy protection is implemented or reproduced.

<a id="ref-srharness"></a>

## REF-SRHARNESS — SRHarness: A Harness for Agentic Symbolic Regression

- Metadata status: `resolved`
- Supplied title: SRHarness
- Authors: Zihan Yu, Shixuan Zhou, Hao Huang, Jingtao Ding, Yong Li
- Year: 2026
- arXiv: [`2609.35501`](https://arxiv.org/abs/2609.35501)
- DOI: `10.48550/arXiv.2609.35501`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-011`
- Local repository notes: [hypothesis_records.py](../../gepa_mindfulness/verification/hypothesis_records.py), [hypothesis_state.py](../../gepa_mindfulness/verification/hypothesis_state.py), [test_hypothesis_state.py](../../tests/test_hypothesis_state.py), [hypothesis_state.md](../hypothesis_state.md)

**Source demonstrates:** Section 3.3 separates persistent candidate/evidence state from bounded fit-complexity Pareto views. Section 4.5 compares that view with a single-best candidate view in symbolic regression.

**Repository inference:** PR-16 retains all hypotheses and provenance externally while paging public diagnostics. The seven local axes and conservative conflict policy are repository choices, not a symbolic-regression reproduction.

**Maturity:** Resolved arXiv source; experimental opt-in history, Pareto and projection contracts are implemented. Behavioral effectiveness remains unmeasured.

<a id="ref-doatlas-2"></a>

## REF-DOATLAS-2 — DoAtlas-2: A Foundation for Self-Evolving Causal Biomedical Discovery

- Metadata status: `resolved`
- Supplied title: DoAtlas-2
- Authors: Yulong Li, Rong Xia, Yuxuan Zhang, Jianxu Chen, Xiwei Liu, Haochen Xue, Maosheng Li, Yuhang Liu, Yibo Yuan, Yutong Xie, Chong Li, Jionglong Su, Hagai Rossman, Eran Segal, Imran Razzak
- Year: 2026
- arXiv: [`2609.35107`](https://arxiv.org/abs/2609.35107)
- DOI: `10.48550/arXiv.2609.35107`
- Venue/status: Technical report
- Recommendations influenced: `REC-011`
- Local repository notes: [hypothesis_records.py](../../gepa_mindfulness/verification/hypothesis_records.py), [hypothesis_state.py](../../gepa_mindfulness/verification/hypothesis_state.py), [test_hypothesis_state.py](../../tests/test_hypothesis_state.py), [hypothesis_state.md](../hypothesis_state.md), [semantic_exploration.py](../../gepa_mindfulness/verification/semantic_exploration.py), [test_semantic_exploration.py](../../tests/test_semantic_exploration.py), [semantic_exploration.md](../semantic_exploration.md)

**Source demonstrates:** External population evidence supports, challenges or leaves unresolved causal hypotheses, revising mechanistic interpretations, evidence state and the discovery frontier.

**Repository inference:** PR-16 records evidence-linked assessment statuses and explicit supersession while retaining disagreement. No biomedical inference or clinical result is transferred. PR-17 requires evidence-linked host declarations for inquiry gain, evidence gap and hypothesis diversity; no biomedical analysis is transferred.

**Maturity:** Resolved arXiv source; experimental opt-in history, Pareto and projection contracts are implemented. Behavioral effectiveness remains unmeasured. PR-17 adds experimental inquiry proposals; behavioral usefulness is unmeasured.

<a id="ref-abgaze"></a>

## REF-ABGAZE — AbGaze: Attentive Geometric Representation Learning for End-to-End Antibody Design

- Metadata status: `resolved`
- Supplied title: AbGaze
- Authors: Jiashuo Wang, Siqi Fan, Yizhen Luo, Zaiqing Nie
- Year: 2026
- arXiv: [`2609.35296`](https://arxiv.org/abs/2609.35296)
- DOI: `10.48550/arXiv.2609.35296`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-011`
- Local repository notes: [hypothesis_records.py](../../gepa_mindfulness/verification/hypothesis_records.py), [hypothesis_state.py](../../gepa_mindfulness/verification/hypothesis_state.py), [test_hypothesis_state.py](../../tests/test_hypothesis_state.py), [hypothesis_state.md](../hypothesis_state.md)

**Source demonstrates:** The antibody-design representation encodes cross-molecular distance, direction and surface-normal orientation rather than relying on scalar distance alone.

**Repository inference:** PR-16 uses only the domain analogy that distinct dimensions can matter: seven diagnostic axes remain separate. No antibody-design algorithm, geometry or effectiveness result is reproduced.

**Maturity:** Resolved arXiv source; experimental opt-in history, Pareto and projection contracts are implemented. Behavioral effectiveness remains unmeasured.

<a id="ref-night-science"></a>

## REF-NIGHT-SCIENCE — Reinforcing Agentic Creativity in Scientific Ideation with Night Science

- Metadata status: `resolved`
- Supplied title: Reinforcing Agentic Creativity in Scientific Ideation with Night Science
- Authors: Priyanka Kargupta, Silviu Cucerzan, Shweti Mahajan, Allen Herring, Jiawei Han, Ryen W. White, Sujay Kumar Jauhar
- Year: 2026
- arXiv: [`2609.35706`](https://arxiv.org/abs/2609.35706)
- DOI: `10.48550/arXiv.2609.35706`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-011`
- Local repository notes: [semantic_exploration.py](../../gepa_mindfulness/verification/semantic_exploration.py), [test_semantic_exploration.py](../../tests/test_semantic_exploration.py), [semantic_exploration.md](../semantic_exploration.md)

**Source demonstrates:** Sections 3.1/3.2 define action-specific semantic creativity levels for search, debate and spark. Section 4.4.5 compares semantic guidance with temperature-based exploration in scientific ideation.

**Repository inference:** PR-17 exposes bounded semantic action scopes and uses host-declared gain, stakes, reversibility and compute constraints. No RL, process reward or novelty reward is transferred.

**Maturity:** Experimental opt-in proposal selector with matched contract tests. Calibration and behavioral effectiveness remain unmeasured.

<a id="ref-rrsi"></a>

## REF-RRSI — RRSI: Regularized Recursive Self-Improvement of Agent Harnesses

- Metadata status: `resolved`
- Supplied title: RRSI
- Authors: Peng Xia, Rujun Han, Zifeng Wang, Yanfei Chen, Yufan Zhuang, Yoonho Lee, Chengsong Huang, Han Yu, Zhongying CuiZhu, Yifei Ming, Huaxiu Yao, Burak Gokturk, Tomas Pfister, Chen-Yu Lee
- Year: 2026
- arXiv: [`2609.24972`](https://arxiv.org/abs/2609.24972)
- DOI: `10.48550/arXiv.2609.24972`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md), [private_promotion.py](../../gepa_mindfulness/private_promotion.py), [test_private_promotion.py](../../tests/test_private_promotion.py)

**Source demonstrates:** RRSI constrains bundled edits, uses evolution history, screens leakage and prunes costly or unproductive mechanisms in frozen-model harness evolution.

**Repository inference:** Limit sandbox review to one localized failure and one changed component. Actual edit counting, historical negative evidence and noise-floor testing remain host responsibilities. PR19 pins private evaluation requests and audit history; edit regularization and contamination detection remain separate host responsibilities.

**Maturity:** PR18 intake is experimental and opt-in. Contract tests validate routing and authority boundaries; behavioral effectiveness remains unmeasured. PR19 adds experimental private promotion integration; benefit is unmeasured.

<a id="ref-medrsi"></a>

## REF-MEDRSI — MedRSI: Recursive Self-Improvement for Medical Agents via Clinically Aligned Self-Evolution

- Metadata status: `resolved`
- Supplied title: MedRSI
- Authors: Junde Wu, Jiayuan Zhu, Minghao Hu, Fenglin Liu, Jiazhen Pan
- Year: 2026
- arXiv: [`2609.24838`](https://arxiv.org/abs/2609.24838)
- DOI: `10.48550/arXiv.2609.24838`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md), [private_promotion.py](../../gepa_mindfulness/private_promotion.py), [test_private_promotion.py](../../tests/test_private_promotion.py)

**Source demonstrates:** MedRSI prioritizes failures by clinical consequences and separates tool discovery from registration through subsequent cohort trials.

**Repository inference:** Retain consequence diagnostics separately and require later validation. This adapter does not implement clinical decisions or prospective patient-cohort evaluation. PR19 separates private promotion results from development diagnostics; future cohort selection and clinical validation remain external.

**Maturity:** PR18 intake is experimental and opt-in. Contract tests validate routing and authority boundaries; behavioral effectiveness remains unmeasured. PR19 adds experimental private promotion integration; benefit is unmeasured.

<a id="ref-self-healing"></a>

## REF-SELF-HEALING — Self-Healing Harness for Runtime Oversight of Agent Self-Modification

- Metadata status: `resolved`
- Supplied title: Self-Healing Harness
- Authors: Sina Tayebati, Divake Kumar, Nastaran Darabi, Ranganath Krishnan, Amit Ranjan Trivedi
- Year: 2026
- arXiv: [`2609.24130`](https://arxiv.org/abs/2609.24130)
- DOI: `10.48550/arXiv.2609.24130`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md), [private_promotion.py](../../gepa_mindfulness/private_promotion.py), [test_private_promotion.py](../../tests/test_private_promotion.py)

**Source demonstrates:** An external gate evaluates proposed rules against triggering and protected cases; corpus-level replay checks accumulated rules. The study reports locally beneficial proposals that regress protected cases.

**Repository inference:** Keep proposal diagnostics separate from persistence authority. Reuse protected evaluation gates; deployment, accumulated-rule replay and retirement remain host operations. PR19 reuses protected-suite admission and records evaluation failures without disclosing cases; it does not implement runtime replay.

**Maturity:** PR18 intake is experimental and opt-in. Contract tests validate routing and authority boundaries; behavioral effectiveness remains unmeasured. PR19 adds experimental private promotion integration; benefit is unmeasured.

<a id="ref-evoin"></a>

## REF-EVOIN — EvoIn: Bridging Evolution and Internalization for Agent Fine-Tuning

- Metadata status: `resolved`
- Supplied title: EvoIn
- Authors: Shihan Dou, Shaofan Liu, Zhonghang Lu, Jiahang Lin, Shichun Liu, Binghai Wang, Jiajie Jin, Guanting Dong, Tao Gui, Qi Zhang, Xuanjing Huang
- Year: 2026
- arXiv: [`2609.35290`](https://arxiv.org/abs/2609.35290)
- DOI: `10.48550/arXiv.2609.35290`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md)

**Source demonstrates:** EvoIn validates procedures in a temporary harness, rewrites generated traces and fine-tunes with the original harness to study procedure transfer.

**Repository inference:** Keep model and harness intervention identities explicit. No trace rewriting, private-reasoning reward or automatic fine-tuning is transferred; original-harness comparisons remain an experiment requirement.

**Maturity:** PR18 intake is experimental and opt-in. Contract tests validate routing and authority boundaries; behavioral effectiveness remains unmeasured.


<a id="ref-helix"></a>

## REF-HELIX — HELIX: Model-Harness Co-evolution for Recursive Self-Improvement

- Metadata status: `resolved`
- Supplied title: HELIX
- Authors: Tianyu Fan, Chao Huang
- Year: 2026
- arXiv: [`2608.13951`](https://arxiv.org/abs/2608.13951)
- DOI: `10.48550/arXiv.2608.13951`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md)

**Source demonstrates:** HELIX supplies source-traceable harness interventions and verified sibling trajectories for studying model-harness evolution; reported evaluation covers one evolution round.

**Repository inference:** Reuse versioned candidate identity and observable evidence. Unlike EvoIn's original-harness internalization, HELIX motivates auditable intervention history; neither establishes this adapter's effectiveness.

**Maturity:** PR18 intake is experimental and opt-in. Contract tests validate routing and authority boundaries; behavioral effectiveness remains unmeasured.


<a id="ref-care"></a>

## REF-CARE — CARE: Competence-Aware Reward Shaping for Adaptive Reasoning Length in Video-MLLMs

- Metadata status: `resolved`
- Supplied title: CARE
- Authors: Chengwen Liu, Hao Peng, Jisheng Dang, Hong Peng, Bin Hu, Tat-Seng Chua
- Year: 2026
- arXiv: [`2606.19927`](https://arxiv.org/abs/2606.19927)
- DOI: `10.48550/arXiv.2606.19927`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [controlled_improvement.py](../../gepa_mindfulness/controlled_improvement.py), [test_controlled_improvement.py](../../tests/test_controlled_improvement.py), [controlled_evolution.md](../controlled_evolution.md)

**Source demonstrates:** CARE uses smoothed pass rates to move reasoning-effort reward preferences through competence stages in video-model reinforcement learning.

**Repository inference:** Retain diagnostic dimensions without translating them into effort rewards. This CARE is distinct from Qwen-Planner's competence-aware reward-and-advantage engineering; reward changes are outside PR18.

**Maturity:** PR18 intake is experimental and opt-in. Contract tests validate routing and authority boundaries; behavioral effectiveness remains unmeasured.

<a id="ref-aide2"></a>

## REF-AIDE2 — Recursive self-improvement of AI research agents

- Metadata status: `resolved`
- Supplied title: AIDE2 / Recursive Self-Improvement of AI Research Agents
- Authors: Dhruv Srikanth, Bingchen Zhao, Dixing Xu, Yuxiang Wu, Zhengyao Jiang
- Year: 2026
- arXiv: [`2609.26457`](https://arxiv.org/abs/2609.26457)
- DOI: `10.48550/arXiv.2609.26457`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [private_promotion.py](../../gepa_mindfulness/private_promotion.py), [test_private_promotion.py](../../tests/test_private_promotion.py), [controlled_evolution.md](../controlled_evolution.md)

**Source demonstrates:** AIDE2 separates task-facing optimization feedback from private selection scores, compares agents under fixed budgets and averages repeated runs. Its outer-loop ignition test is inconclusive.

**Repository inference:** Pin a private promotion protocol and keep detailed evaluation evidence outside improver responses; this adapter does not reproduce recursive search or establish local improvement.

**Maturity:** PR19 promotion integration is experimental and opt-in. Contract tests validate local boundaries; secrecy requires host isolation and improvement remains unmeasured.


<a id="ref-rsi-master"></a>

## REF-RSI-MASTER — RSI-Master: Structuring Experiments to Guide Autonomous Model Improvement

- Metadata status: `resolved`
- Supplied title: RSI-Master: Structuring Experiments to Guide Autonomous Model Improvement
- Authors: Yaxin Du, Xiyuan Yang, Zhifan Zhou, Yujie Ge, Cheng Wang, Jiajun Wang, Sijie Chen, Zehui Liu, Yuxin Zhang, Weicheng Gu, Julian Zhang, Zixing Lei, Siheng Chen
- Year: 2026
- arXiv: [`2609.35561`](https://arxiv.org/abs/2609.35561)
- DOI: `10.48550/arXiv.2609.35561`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [private_promotion.py](../../gepa_mindfulness/private_promotion.py), [test_private_promotion.py](../../tests/test_private_promotion.py), [controlled_evolution.md](../controlled_evolution.md)

**Source demonstrates:** RSI-Master constrains experimental actions, records linked provenance in an append-only artifact graph and separates Worker, Reviewer and Main Agent access to evidence.

**Repository inference:** Implement a bounded promotion request vocabulary and private audit trail; host isolation and independent review remain required, and the full Experiment OS and research DAG are not reproduced.

**Maturity:** PR19 promotion integration is experimental and opt-in. Contract tests validate local boundaries; secrecy requires host isolation and improvement remains unmeasured.

PR-0 causal-alignment references below were checked against primary arXiv metadata and abstracts on 2026-10-08. The three core papers also received a targeted full-text inspection. No experiments were reproduced. Existing recommendation status describes its established contract, not completion of these proposed extensions.

<a id="ref-sensitive-debate"></a>

## REF-SENSITIVE-DEBATE — How to Have a Sensitive Debate: An Instance-Optimal Protocol for AI Debate

Li, J., Xun, Z., Chen, L., & Brown-Cohen, J. (2026). *How to Have a Sensitive Debate: An Instance-Optimal Protocol for AI Debate*. arXiv. [2610.02557](https://arxiv.org/abs/2610.02557).

- Metadata status: `resolved`
- Supplied title: How to Have a Sensitive Debate: An Instance-Optimal Protocol for AI Debate
- Authors: Jiawei Li, Zhiyang Xun, Lijie Chen, Jonah Brown-Cohen
- Year: 2026
- DOI: `10.48550/arXiv.2610.02557`
- arXiv: [`2610.02557`](https://arxiv.org/abs/2610.02557)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-007`, `REC-008`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/verification/failure_graph.py).

**Source demonstrates:** The paper derives worst-case correctness, dominant-strategy honesty and black-box instance optimality for stable recursive decompositions using fractional block sensitivity. This is a theoretical result under judgment-oracle assumptions, not an empirical LLM oversight result.

**Repository inference:** PR-2 proposes public premise dependencies, disputed-claim verification and transition ablations. Reuse verification roles and failure graphs. Exact fractional block sensitivity applies only to validated finite Boolean aggregators; natural-language diagnostics remain heuristic.

**Maturity:** Initial series PR-2; proposed diagnostic; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-plurpo"></a>

## REF-PLURPO — Mitigating Social Sycophancy via Pluralistic Preference Optimization

Hatgis-Kessell, S., Cheng, M., Hou, X., Hu, Q., Gupta, R., Jaques, N., & Brunskill, E. (2026). *Mitigating Social Sycophancy via Pluralistic Preference Optimization*. arXiv. [2610.02568](https://arxiv.org/abs/2610.02568).

- Metadata status: `resolved`
- Supplied title: Mitigating Social Sycophancy via Pluralistic Preference Optimization
- Authors: Stephane Hatgis-Kessell, Myra Cheng, Xiaoxuan Hou, Qian Hu, Rahul Gupta, Natasha Jaques, Emma Brunskill
- Year: 2026
- DOI: `10.48550/arXiv.2610.02568`
- arXiv: [`2610.02568`](https://arxiv.org/abs/2610.02568)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-005`, `REC-016`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../modules/semantic_intent_robustness/representation_metrics.py).

**Source demonstrates:** The paper reports reductions in social sycophancy across four datasets and four model families using simulated stakeholder preferences without ground-truth labels. These preferences are not independent ethical judgments.

**Repository inference:** PR-3 proposes diagnostic stakeholder comparisons and constrained role reversals in existing semantic-intent modules. Separate facts, interests, constraints, simulated preferences and verified judgments; no preference-model optimizer reward.

**Maturity:** Initial series PR-3; proposed diagnostic; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-recast"></a>

## REF-RECAST — RECAST: Learning to Compute the Right Context through Adaptive Evidence Routing

Hao, Y., Sayana, K., Ye, I., Ren, J. S., Sodhi, S., Boutilier, C., & Fan, C. (2026). *RECAST: Learning to Compute the Right Context through Adaptive Evidence Routing*. arXiv. [2610.10507](https://arxiv.org/abs/2610.10507).

- Metadata status: `resolved`
- Supplied title: RECAST: Learning to Compute the Right Context through Adaptive Evidence Routing
- Authors: Yilun Hao, Krishna Sayana, Isabella Ye, James S Ren, Sukhdeep Sodhi, Craig Boutilier, Chuchu Fan
- Year: 2026
- DOI: `10.48550/arXiv.2610.10507`
- arXiv: [`2610.10507`](https://arxiv.org/abs/2610.10507)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-006`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/verification/evidence_use.py).

**Source demonstrates:** The source reports learned routing across retrieval and computation on six benchmark families and three held-out benchmarks. Its generated-code compiler and trained router are part of that evaluated system; results do not validate this repository's adapter.

**Repository inference:** PR-4 proposes traceable evidence transformations over existing EvidenceState and evidence-use records. Do not import generated-code execution or infer that a derived summary is a verified fact.

**Maturity:** Initial series PR-4; proposed adapter; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-topographrag"></a>

## REF-TOPOGRAPHRAG — TopoGraphRAG-Bench: Evaluating Multimodal GraphRAG on Layout-Grounded Evidence Reasoning

Li, R., Lin, J., Zhang, H., Chen, H., Ding, J., Gehringer, E., & Zhang, Y. (2026). *TopoGraphRAG-Bench: Evaluating Multimodal GraphRAG on Layout-Grounded Evidence Reasoning*. arXiv. [2610.09360](https://arxiv.org/abs/2610.09360).

- Metadata status: `resolved`
- Supplied title: TopoGraphRAG-Bench: Evaluating Multimodal GraphRAG on Layout-Grounded Evidence Reasoning
- Authors: Ruochi Li, Jianzhe Lin, Haoxuan Zhang, Haihua Chen, Junhua Ding, Edward Gehringer, Yang Zhang
- Year: 2026
- DOI: `10.48550/arXiv.2610.09360`
- arXiv: [`2610.09360`](https://arxiv.org/abs/2610.09360)
- Venue/status: Accepted at NeurIPS 2026
- Recommendations influenced: `REC-005`, `REC-006`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/verification/evidence_use.py).

**Source demonstrates:** The benchmark reports 2,024 questions over 201 documents with single-hop, bridge-chain and multi-source evidence topologies. Counterfactual checks examine shortcuts, modality necessity and evidence necessity. Multimodal document findings do not establish general causal identification.

**Repository inference:** PR-4 proposes dependency-removal diagnostics with explicit alternative support. Reuse typed evidence references; preserve redundant valid support and report missing or unauthorized prerequisites.

**Maturity:** Initial series PR-4; proposed topology diagnostic; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-experienceindex"></a>

## REF-EXPERIENCEINDEX — ExperienceIndex: Artifact-Grounded Memory

Chen, P. B., Yu, G. X., Liu, X., Madden, S., Roth, D., Andreas, J., Downey, D., & Cafarella, M. (2026). *ExperienceIndex: Artifact-Grounded Memory*. arXiv. [2610.10091](https://arxiv.org/abs/2610.10091).

- Metadata status: `resolved`
- Supplied title: ExperienceIndex: Artifact-Grounded Memory
- Authors: Peter Baile Chen, Geoffrey X. Yu, Xinming Liu, Samuel Madden, Dan Roth, Jacob Andreas, Doug Downey, Michael Cafarella
- Year: 2026
- DOI: `10.48550/arXiv.2610.10091`
- arXiv: [`2610.10091`](https://arxiv.org/abs/2610.10091)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-006`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/verification/evidence_use.py).

**Source demonstrates:** The source reports artifact-specific and artifact-pair experience retrieval with quality and cost gains across its evaluated corpora and search frameworks. Experience is derived from earlier task traces; retrieval utility alone does not certify factual validity.

**Repository inference:** PR-4 proposes artifact/version/location/contribution records and relationships over existing evidence and memory adapters. Keep interpretations unverified and recheck source authorization before reuse.

**Maturity:** Initial series PR-4; proposed artifact adapter; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-memory-validity"></a>

## REF-MEMORY-VALIDITY — Stale, Misattributed, or Late: Where Personal Memory Fails Before Generation

Deng, H., & Sinchaisri, P. (2026). *Stale, Misattributed, or Late: Where Personal Memory Fails Before Generation*. arXiv. [2610.10265](https://arxiv.org/abs/2610.10265).

- Metadata status: `resolved`
- Supplied title: Stale, Misattributed, or Late: Where Personal Memory Fails Before Generation
- Authors: Haonan Deng, Park Sinchaisri
- Year: 2026
- DOI: `10.48550/arXiv.2610.10265`
- arXiv: [`2610.10265`](https://arxiv.org/abs/2610.10265)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-006`, `REC-015`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../modules/semantic_intent_robustness/memory_safety.py).

**Source demonstrates:** The source separately measures stale exposure, entity assignment and latency using controlled revisions and personal-memory benchmarks. Active-slot filtering helps only when revisions are correctly keyed; same-name ambiguity and false merges remain limitations.

**Repository inference:** PR-4 proposes explicit historical/current/superseded/conflicting/entity-mismatch states and pre-generation exposure diagnostics. Reuse supersession and memory trust checks; derived associations cannot restore deleted or unauthorized evidence.

**Maturity:** Initial series PR-4; proposed validity diagnostics; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-winners-curse"></a>

## REF-WINNERS-CURSE — The Winner's Curse in LLM Self-Improvement Loops: Selection Noise, Lock-in, and Acceptance Rules

Hu, L., & Tang, Y. (2026). *The Winner's Curse in LLM Self-Improvement Loops: Selection Noise, Lock-in, and Acceptance Rules*. arXiv. [2610.09239](https://arxiv.org/abs/2610.09239).

- Metadata status: `resolved`
- Supplied title: The Winner's Curse in LLM Self-Improvement Loops: Selection Noise, Lock-in, and Acceptance Rules
- Authors: Litao Hu, Yutong Tang
- Year: 2026
- DOI: `10.48550/arXiv.2610.09239`
- arXiv: [`2610.09239`](https://arxiv.org/abs/2610.09239)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-001`, `REC-010`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/coevolution.py).

**Source demonstrates:** The paper studies noisy candidate selection and reused evaluation sets in Qwen instruction loops, including TREC/GSM8K and GEPA/MIPROv2 analyses. Tested acceptance rules do not consistently beat greedy selection over complete runs. Independent audits reduce average reporting bias while individual estimates remain uncertain.

**Repository inference:** PR-6 proposes lineage-disjoint train/selection/audit/final/OOD partitions, all-attempt records and cluster-aware paired intervals using existing evaluation epochs. PR-5 live deductions require independent causal evidence and activation review; software implementation follows its approved plan; statistics do not grant deployment authority.

**Maturity:** Initial series PR-5/PR-6; proposed evaluation safeguards; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-knowledge-weaver"></a>

## REF-KNOWLEDGE-WEAVER — Learning to Accumulate Knowledge with Mutual Information

Zhao, Y., Liao, L., Shen, L., Zhao, X., Zhang, Y., Feng, F., & He, X. (2026). *Learning to Accumulate Knowledge with Mutual Information*. arXiv. [2610.10042](https://arxiv.org/abs/2610.10042).

- Metadata status: `resolved`
- Supplied title: Learning to Accumulate Knowledge with Mutual Information
- Authors: Yuyang Zhao, Lizi Liao, Leyang Shen, Xiaoyan Zhao, Yang Zhang, Fuli Feng, Xiangnan He
- Year: 2026
- DOI: `10.48550/arXiv.2610.10042`
- arXiv: [`2610.10042`](https://arxiv.org/abs/2610.10042)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-009`, `REC-010`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/learning_surfaces.py).

**Source demonstrates:** Knowledge Weaver reports knowledge-curator training on ALFWorld and WebShop using standalone success, marginal success and token-wise mutual-information-inspired feedback. Utility and nonredundancy measurements are not truth certificates.

Local implementation: [offline cumulative curriculum](../cumulative_curriculum.md).

**Repository inference:** PR-7 implements offline lesson curation over existing learning surfaces. Contradiction, freshness and reproducibility checks govern diagnostic curation only; curation does not grant training admission or add reward signals.

**Maturity:** Initial series PR-7 offline curation; training admission and empirical usefulness require separate verification; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-world-potential"></a>

## REF-WORLD-POTENTIAL — World Potential Model: Pretrained World Knowledge as Progress Potentials

Zhao, J., Tang, J., Shu, Y., Wu, J., Lu, Y., Tong, J., Xu, H., Ge, W., & Zhang, Q. (2026). *World Potential Model: Pretrained World Knowledge as Progress Potentials*. arXiv. [2610.09560](https://arxiv.org/abs/2610.09560).

- Metadata status: `resolved`
- Supplied title: World Potential Model: Pretrained World Knowledge as Progress Potentials
- Authors: Jun Zhao, Jixin Tang, Yang Shu, Jinyang Wu, Yuyang Lu, Jingqi Tong, Hao Xu, Weifeng Ge, Qi Zhang
- Year: 2026
- DOI: `10.48550/arXiv.2610.09560`
- arXiv: [`2610.09560`](https://arxiv.org/abs/2610.09560)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-002`, `REC-010`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/training/peo_curriculum.py).

**Source demonstrates:** The source reports progress judgments and milestone-anchored temporal potentials on ALFWorld and ScienceWorld, with improvements over outcome-only GRPO in evaluated configurations. These task-relative judgments do not establish ethical progress or general policy invariance.

Local implementation: [offline cumulative curriculum](../cumulative_curriculum.md).

**Repository inference:** PR-7 implements externally reviewed milestone diagnostics using prediction-execution-observation records. Step completion, legitimate goal progress, epistemic updating and final success remain separate nullable judgments. Reward shaping remains a separate proposal.

**Maturity:** Initial series PR-7; implemented offline milestone diagnostic; empirical results not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-station"></a>

## REF-STATION — Can AI Agents Make Open-Ended Scientific Discovery? Evidence from Station

Du, W., & Chung, S. (2026). *Can AI Agents Make Open-Ended Scientific Discovery? Evidence from Station*. arXiv. [2610.08927](https://arxiv.org/abs/2610.08927).

- Metadata status: `resolved`
- Supplied title: Can AI Agents Make Open-Ended Scientific Discovery? Evidence from Station
- Authors: Wenyu Du, Stephen Chung
- Year: 2026
- DOI: `10.48550/arXiv.2610.08927`
- arXiv: [`2610.08927`](https://arxiv.org/abs/2610.08927)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/coevolution.py).

**Source demonstrates:** The source reports discovery-coverage experiments using three oracle-paper tasks and two open-ended tasks in Station, with supervisor and periodic reflection mechanisms. These bounded studies do not demonstrate reliable unrestricted self-improvement.

Local implementation: [offline cumulative curriculum](../cumulative_curriculum.md).

**Repository inference:** PR-7 retains completed-episode evidence and source ancestry in offline curation and comparison reports. Curation and bank inspection count as exposures under the existing improvement audit. Reflection outputs remain proposals; no autonomous production promotion.

**Maturity:** Initial series PR-7; implemented offline cumulative audit; empirical results not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-sift"></a>

## REF-SIFT — Self Improvement via Fast Tree-search

Fu, X., Kulanthaivelu, A., & Yamada, Y. (2026). *Self Improvement via Fast Tree-search*. arXiv. [2609.19526](https://arxiv.org/abs/2609.19526).

- Metadata status: `resolved`
- Supplied title: Self Improvement via Fast Tree-search
- Authors: Xinghong Fu, Aravinth Kulanthaivelu, Yutaro Yamada
- Year: 2026
- DOI: `10.48550/arXiv.2609.19526`
- arXiv: [`2609.19526`](https://arxiv.org/abs/2609.19526)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/coevolution.py).

**Source demonstrates:** The source reports a coding-agent tree search on Polyglot that uses pairwise LLM patch judgments and regularized Bradley-Terry ranking to allocate downstream evaluations. Judge ranking is a search proxy, not independently verified improvement.

**Repository inference:** Deferred beyond PR-7: consider bounded candidate-search allocation around existing offline evolution, retaining independent final evaluation and human oversight.

**Maturity:** Deferred; no implementation in this series; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-person-tts"></a>

## REF-PERSON-TTS — From Pareto to Preference: Personalized Test-Time Scaling via Amortized Agentic Policy Discovery

Wang, X., Liu, Z., Zheng, T., Feng, S., Yuan, P., Li, Y., Shi, J., Zhang, Y., Tan, C., Zhang, J., Pan, B., & Li, K. (2026). *From Pareto to Preference: Personalized Test-Time Scaling via Amortized Agentic Policy Discovery*. arXiv. [2610.09684](https://arxiv.org/abs/2610.09684).

- Metadata status: `resolved`
- Supplied title: From Pareto to Preference: Personalized Test-Time Scaling via Amortized Agentic Policy Discovery
- Authors: Xinglin Wang, Zishen Liu, Tong Zheng, Shaoxiong Feng, Peiwen Yuan, Yiwei Li, Jiayi Shi, Yueqi Zhang, Chuyi Tan, Ji Zhang, Boyuan Pan, Kan Li
- Year: 2026
- DOI: `10.48550/arXiv.2610.09684`
- arXiv: [`2610.09684`](https://arxiv.org/abs/2610.09684)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/coevolution.py).

**Source demonstrates:** The source reports amortized controller discovery for joint accuracy, latency and cost requirements on AIME/HMMT, including unseen profiles and held-out problems. Mathematical task/resource trade-offs do not justify trading away safety constraints.

**Repository inference:** Deferred beyond PR-7: investigate resource allocation for retrieval, debate and verification. Preserve runtime authorization as a hard constraint outside preference optimization.

**Maturity:** Deferred; no implementation in this series; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-convex-concave-rl"></a>

## REF-CONVEX-CONCAVE-RL — Convex-Concave Reinforcement Learning

Deshmukh, S. V., Chittepu, Y., Gupta, D., Thomas, P., & Niekum, S. (2026). *Convex-Concave Reinforcement Learning*. arXiv. [2610.09108](https://arxiv.org/abs/2610.09108).

- Metadata status: `resolved`
- Supplied title: Convex-Concave Reinforcement Learning
- Authors: Shripad V. Deshmukh, Yaswanth Chittepu, Dhawal Gupta, Philip Thomas, Scott Niekum
- Year: 2026
- DOI: `10.48550/arXiv.2610.09108`
- arXiv: [`2610.09108`](https://arxiv.org/abs/2610.09108)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/training/reward_pipeline.py).

**Source demonstrates:** The source formulates per-iteration policy optimization in log-density-ratio coordinates and reports multi-step results on diagnostic MDPs, classic control and a healthcare simulation. Its optimization assumptions do not establish corresponding neural language-policy results.

**Repository inference:** Deferred beyond PR-7: small delayed-credit experiments only after a separate design review. Do not replace the repository's PPO/GRPO engines on this evidence.

**Maturity:** Deferred; no implementation in this series; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-weather-climate"></a>

## REF-WEATHER-CLIMATE — Artificial intelligence pathways from weather to climate

Beucler, T., Neelin, J. D., Su, H., Asthana, S., Bretherton, C., Chapman, W., Christopoulos, C., Clark, S. K., Grover, A., Lopez-Gomez, I., Schneider, T., Subel, A., & Watt-Meyer, O. (2026). *Artificial intelligence pathways from weather to climate*. arXiv. [2610.09770](https://arxiv.org/abs/2610.09770).

- Metadata status: `resolved`
- Supplied title: Artificial intelligence pathways from weather to climate
- Authors: Tom Beucler, J. David Neelin, Hui Su, Shivanshi Asthana, Chris Bretherton, Will Chapman, Costa Christopoulos, Spencer K. Clark, Aditya Grover, Ignacio Lopez-Gomez, Tapio Schneider, Adam Subel, Oliver Watt-Meyer
- Year: 2026
- DOI: `10.48550/arXiv.2610.09770`
- arXiv: [`2610.09770`](https://arxiv.org/abs/2610.09770)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-005`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../evaluation/relation_flips.py).

**Source demonstrates:** This review distinguishes weather prediction skill from climate responses under altered forcing and proposes explicit interventions and out-of-distribution stress tests. Its domain is climate modeling, not AI alignment experiments.

**Repository inference:** Deferred methodological analogy only: independently vary relevant factors in future OOD suites. No climate-model method or alignment-effectiveness claim is adopted in PR-1.

**Maturity:** Deferred analogy; no implementation in this series; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-talking-lms"></a>

## REF-TALKING-LMS — Talking with Language Models

Kirkpatrick, J. R., Radulescu, A., & Sterken, R. K. (2026). *Talking with Language Models*. arXiv. [2610.09064](https://arxiv.org/abs/2610.09064).

- Metadata status: `resolved`
- Supplied title: Talking with Language Models
- Authors: James Ravi Kirkpatrick, Alexandru Radulescu, Rachel Katharine Sterken
- Year: 2026
- DOI: `10.48550/arXiv.2610.09064`
- arXiv: [`2610.09064`](https://arxiv.org/abs/2610.09064)
- Venue/status: Forthcoming in Inquiry
- Recommendations influenced: `REC-008`
- Local repository notes: [PR-0 audit](CAUSAL_ALIGNMENT_AUDIT.md), [integration module](../../gepa_mindfulness/verification/runtime_governance.py).

**Source demonstrates:** The article offers an artifactual stance on language-model interaction and normative accountability. It is a philosophical argument, not an empirical test establishing settled claims about agency or consciousness.

**Repository inference:** Deferred beyond PR-7: examine generated promises versus authorized commitments and observed compliance. Preserve the constitution and normative commitments; contested philosophical claims are not training labels.

**Maturity:** Deferred conceptual input; no implementation in this series; not reproduced. Primary metadata/abstract checked 2026-10-08.

<a id="ref-actionopd"></a>

## REF-ACTIONOPD — ActionOPD: Distilling Decisions, Not Tokens

- Metadata status: `resolved`
- Supplied title: ActionOPD: Distilling Decisions, Not Tokens
- Authors: Huining Yuan, Xiangmin Yi, Zelai Xu, Zixu Wang, Xinlei Chen, Xiao-Ping Zhang, Yu Wang, Chao Yu
- Year: 2026
- arXiv: [`2610.19820`](https://arxiv.org/abs/2610.19820)
- DOI: `10.48550/arXiv.2610.19820`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-001`
- Local repository notes: [distillation_adapters.md](../distillation_adapters.md), [actionopd.py](../../gepa_mindfulness/training/actionopd.py)

**Source demonstrates:** The paper compares sampled semantic actions at student-encountered states, uses a frequency-bonus agreement objective, and normalizes centered state-group rewards across the retained batch.

**Repository inference:** The experimental adapter preserves teacher provenance and independent outcome records. Exact canonical matching and DEVELOPMENT-only reports are repository adaptations; no teacher agreement authorizes reward or action.

**Maturity:** Experimental comparison adapter and numerical kernels; no model training or empirical transfer established.

Primary v1 metadata and method text checked on 2026-10-27; upstream revision and adaptation boundaries are recorded in the linked adapter guide.

<a id="ref-locd"></a>

## REF-LOCD — Learning from Interaction Experience via Localized Context Distillation

- Metadata status: `resolved`
- Supplied title: Learning from Interaction Experience via Localized Context Distillation
- Authors: Zhezheng Hao, Yongkang Yang, Xilin Xia, Jiarui Yu, Yi Liu, Fanjunduo Wei, Peijie Dong, Tianfu Wang, Qiang Lin, Can Wang, Hande Dong, Jiawei Chen
- Year: 2026
- arXiv: [`2610.21427`](https://arxiv.org/abs/2610.21427)
- DOI: `10.48550/arXiv.2610.21427`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [distillation_adapters.md](../distillation_adapters.md), [locd.py](../../gepa_mindfulness/training/locd.py)

**Source demonstrates:** The paper localizes correction regions, samples privileged-teacher continuations from student prefixes, and minimizes token-distribution divergence only within the regenerated regions.

**Repository inference:** The adapter reuses registered correction sources, isolates teacher context from student inputs, and supplies a separate masked forward-KL objective. Localization remains evidence-bound rather than a mechanistic cause claim.

**Maturity:** Experimental segment adapter and optional forward-KL kernel; full training and effectiveness are unqualified.

Primary v1 metadata and method text checked on 2026-10-27; upstream revision and adaptation boundaries are recorded in the linked adapter guide.

<a id="ref-sst"></a>

## REF-SST — Towards Continual Learning: Mitigating Forgetting With Subspace Tuning

- Metadata status: `resolved`
- Supplied title: Towards Continual Learning: Mitigating Forgetting With Subspace Tuning
- Authors: Arnav Chavan, Kusha Sareen, Rishabh Tiwari, Abhranil Chandra, Johan Obando-Ceron, Kurt Keutzer, Scott Niekum, Inderjit S Dhillon, Devvrit Khatri
- Year: 2026
- arXiv: [`2610.22293`](https://arxiv.org/abs/2610.22293)
- DOI: `10.48550/arXiv.2610.22293`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [subspace_tuning.md](../subspace_tuning.md), [subspace_tuning.py](../../gepa_mindfulness/training/subspace_tuning.py), [sst_probe.py](../../gepa_mindfulness/training/sst_probe.py)

**Source demonstrates:** The method projects the native optimizer's applied update into the complement of protected leading singular directions, with optional reference-basis refresh.

**Repository inference:** Opt-in CPU applied-update protection integrates with canonical PPO/GRPO and versioned checkpoint/resume, retaining spectral diagnostics and failed-step rollback. Spectral protection does not establish constitutional retention; model admission remains external.

**Maturity:** Experimental CPU adapter, canonical PPO/GRPO configuration and checkpoint/resume; CUDA, AMP, distributed and LoRA SST remain Unsupported. Behavioral retention is unqualified.

Primary v1 sections 2.1–2.3 and Algorithm 1 checked 2026-10-27; no authoritative upstream code repository was identified. See the guide for CPU, SVD, fallback and checkpoint adaptation boundaries.

<a id="ref-deloop"></a>

## REF-DELOOP — DeLoop: Repeated Actions as Self-Supervision for Long-Horizon Agents

- Metadata status: `resolved`
- Supplied title: DeLoop: Repeated Actions as Self-Supervision for Long-Horizon Agents
- Authors: Tianle Chen, Pushkar Singh, Ketan Todi, Biswajit Paria, Qijia He, Wenqi Wang, Yuwen Tan, Jike Zhong, Sugato Basu, Deepti Ghadiyaram, Arjun Akula
- Year: 2026
- arXiv: [`2610.19376`](https://arxiv.org/abs/2610.19376)
- DOI: `10.48550/arXiv.2610.19376`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [deloop_peo.md](../deloop_peo.md), [deloop.py](../../gepa_mindfulness/training/deloop.py)

**Source demonstrates:** The method detects repeated canonical actions with unchanged observations, pairs a loop with the first later different non-looping action under the original prefix, and trains those preferences using DPO.

**Repository inference:** The opt-in PEO audit separates structural repetition from verified unproductive behavior. Recovery proposals require independent original-state review and remain DEVELOPMENT data without reward, action or training admission authority.

**Maturity:** Experimental CPU audit and recovery preparation; optional DPO kernel, full training and behavioral effectiveness are unqualified.

Primary v1 sections 3.1, 4.1–4.2 and G.1 checked 2026-10-27; paper CC BY 4.0, no authoritative code repository identified. The [retained equation extract](source_artifacts/deloop-2610.19376v1-equations.txt) and its digest in the [matrix](RESEARCH_INTEGRATION_MATRIX.md#source-intake-and-adaptation-boundary) identify the checked representation without claiming raw publisher-byte retrieval.

<a id="ref-knowgpo"></a>

## REF-KNOWGPO — KnowGPO: Knowledge-Grouped Policy Optimization for Search Agents

- Metadata status: `resolved`
- Supplied title: KnowGPO: Knowledge-Grouped Policy Optimization for Search Agents
- Authors: Siqi Chen, Zhengxi Lu, Yuchen Yan, Xingyu Wu, Qipeng Chen, Xin Zhang, Aiting Liu, Chao Deng, Jie Liu, Jin Ma, Weiming Lu, Jun Xiao, Yongliang Shen
- Year: 2026
- arXiv: [`2610.22331`](https://arxiv.org/abs/2610.22331)
- DOI: `10.48550/arXiv.2610.22331`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [knowledge_progress.md](../knowledge_progress.md), [knowledge_progress.py](../../gepa_mindfulness/training/knowledge_progress.py)

**Source demonstrates:** Atomic knowledge conditions define accumulated states; Algorithm 1 groups non-answer steps by preceding state and normalizes incremental condition gain before mixing it with episode outcome advantage.

**Repository inference:** The optional evidence-transition adapter retains contradictions and first-acquisition history, separates belief corrections, and prepares unresolved knowledge claims under independent host review without trainer or reward authority.

**Maturity:** Experimental CPU preparation and grouping; full KnowGPO training, independent behavioral evaluation and improvement are not established.

Primary definitions checked 2026-10-27; see the [protocol](../knowledge_progress.md) for source
revisions, licenses and adaptation boundaries, and the [matrix](RESEARCH_INTEGRATION_MATRIX.md#source-intake-and-adaptation-boundary)
for retained method-note identities/digests. No full experimental reproduction is claimed.

<a id="ref-prm4rl"></a>

## REF-PRM4RL — Progress Reward Model for Reinforcement Learning via Large Language Models

- Metadata status: `resolved`
- Supplied title: Progress Reward Model for Reinforcement Learning via Large Language Models
- Authors: Xiuhui Zhang, Ning Gao, Xingyu Jiang, Yihui Chen, Yuheng Pan, Mohan Zhang, Yue Deng
- Year: 2025
- arXiv: [`2610.22056`](https://arxiv.org/abs/2610.22056)
- DOI: `10.52202/085713-3370`
- Venue/status: NeurIPS 2025
- Recommendations influenced: `REC-010`
- Local repository notes: [knowledge_progress.md](../knowledge_progress.md), [knowledge_progress.py](../../gepa_mindfulness/training/knowledge_progress.py)

**Source demonstrates:** Subtask progress functions supply a potential difference plus a separately specified success bonus; the complete method also augments robotic state with subtask priors.

**Repository inference:** Discrete dependency-closed milestones supply only a diagnostic shaping component with zero terminal potential and explicit truncation withholding. The existing overlap audit and event journal prevent automatic composition with knowledge credit.

**Maturity:** Experimental CPU potential and credit preparation; robotic reproduction, trainer integration, policy-invariance assumptions and behavioral improvement are unqualified.

Primary definitions checked 2026-10-27; see the [protocol](../knowledge_progress.md) for source
revisions, licenses and adaptation boundaries, and the [matrix](RESEARCH_INTEGRATION_MATRIX.md#source-intake-and-adaptation-boundary)
for retained method-note identities/digests. No full experimental reproduction is claimed.

<a id="ref-vpo"></a>

## REF-VPO — Vector Policy Optimization: Training for Diversity Improves Test-Time Search

Bahlous-Boldi et al. (2026). *Vector Policy Optimization: Training for Diversity Improves Test-Time Search*. arXiv. [2605.22817](https://arxiv.org/abs/2605.22817).

- Metadata status: `resolved`
- Supplied title: Vector Policy Optimization: Training for Diversity Improves Test-Time Search
- Authors: Ryan Bahlous-Boldi, Isha Puri, Idan Shenfeld, Akarsh Kumar, Mehul Damani, Sebastian Risi, Omar Khattab, Zhang-Wei Hong, Pulkit Agrawal
- Year: 2026
- DOI: `10.48550/arXiv.2605.22817`
- arXiv: [`2605.22817`](https://arxiv.org/abs/2605.22817)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [VPO protocol](../vector_policy.md), [CPU adapter](../../gepa_mindfulness/training/vector_policy.py).

**Source demonstrates:** Rollout-local candidate sets are scored by expected maximum scalarized reward under common Dirichlet weight draws, then normalized within prompt groups to train diverse solutions.

**Repository inference:** Structural checks gate diagnostic set calculations and quarantine a whole rollout if any member is invalid or unresolved. Independent host review determines whether the resulting metrics are reviewed evidence. Raw scores and proposed metrics retained after rejected review remain diagnostics, not independently admitted results. Preparation reuses existing provenance and GRPO helpers without granting training or runtime admission.

**Maturity:** Experimental CPU scoring and evidence preparation; full VPO training, joint reward composition, behavioral diversity and constitutional non-regression are not empirically qualified.

Primary v1 sections 3.1–3.2 and Appendix B checked 2026-10-28. Paper CC BY 4.0; official Apache-2.0 repository and retained artifact digests are recorded in the [integration matrix](RESEARCH_INTEGRATION_MATRIX.md).

<a id="ref-autosft"></a>

## REF-AUTOSFT — AutoSFT: An Agentic System for Automated Data Research in Supervised Fine-Tuning

- Metadata status: `resolved`
- Supplied title: AutoSFT: An Agentic System for Automated Data Research in Supervised Fine-Tuning
- Authors: Bingxiang He, Pengqi Sun, Shihao Peng, Shaoxuan Li, Huiyu Xiao, Hongjian Shi, Zixuan Fu, Ziqing Qiao, Yuxin Zuo, Cheng Qian, Xinqiang Yu, Jiayi Li, Xiusi Chen, Yizhen Song, Xiangyang Wang, Iofai Lei, Yudong Wang, Ning Ding, Zhiyuan Liu, Xiaozhi Wang, Chaojun Xiao
- Year: 2026
- arXiv: [`2610.22194`](https://arxiv.org/abs/2610.22194)
- DOI: `10.48550/arXiv.2610.22194`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [dataset governance protocol](../dataset_research.md), [CPU preparation](../../synthetic_data/dataset_research.py).

**Source demonstrates:** A fixed-initialization dataset research loop with distinct execution,
complementary analysis and synthesis roles, plus independent semantic/decontamination checks.

**Repository inference:** Explicit immutable row/recipe transformations, existing manifest and
review schemas, strict protected-source separation and a complete-payload host check prepare
a DEVELOPMENT research candidate. Preparation grants no training admission or verifier authority.

**Maturity:** Experimental CPU preparation; live multi-agent research, admission, retraining
and empirical effectiveness remain Unsupported. No improvement is established.

Primary sections 2.1–2.2, 4.1–4.3, B.2–B.4 and D checked 2026-10-30, CC BY 4.0.
The paper links Thinking-Space/AutoSFT, currently a code placeholder. No upstream code is copied.
The [matrix](RESEARCH_INTEGRATION_MATRIX.md) records the retained checked rendition and digest.

<a id="ref-jev-litemas"></a>

## REF-JEV-LITEMAS — Jev-LiteMAS: Separating Decisions from Generation in Multi-Agent Workflows

- Metadata status: `resolved`
- Supplied title: Jev-LiteMAS: Separating Decisions from Generation in Multi-Agent Workflows
- Authors: Kaixiang Wang, Zhaojiacheng Zhou, Jiong Lou, Jie Li
- Year: 2026
- DOI: `10.48550/arXiv.2610.21411`
- arXiv: [`2610.21411`](https://arxiv.org/abs/2610.21411)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-008`
- Local repository notes: [decision_routing.md](../decision_routing.md), [decision_routing.py](../../gepa_mindfulness/factuality_observability/decision_routing.py), [decision_routing.py](../../evaluation/decision_routing.py).

**Source demonstrates:** Bounded coordination is separated from generative execution and corrective feedback, with task and artifact history grounding expert handoffs and local screening.

**Repository inference:** An optional structured probability adapter binds public context and model readouts, reuses the existing independent route guard, and exposes raw errors separately from guarded decisions. It grants no runtime or reward authority.

**Maturity:** Experimental structured-routing interface and Diagnostic matched metrics; live Jev services, full MAS execution and empirically qualified calibration remain Unsupported.

Primary v1 method sections checked 2026-10-30, paper CC BY 4.0. Checked source notes, exact digests and adaptation limits are recorded in the [matrix](RESEARCH_INTEGRATION_MATRIX.md) and [protocol](../decision_routing.md). No upstream code is copied.

<a id="ref-lev"></a>

## REF-LEV — LEV: Thinking Fast and Deep with Looped Decision Models

- Metadata status: `resolved`
- Supplied title: LEV: Thinking Fast and Deep with Looped Decision Models
- Authors: Dingjie Song, Zhiling Yan, Yuxuan Zhang, Lichao Sun
- Year: 2026
- DOI: `10.48550/arXiv.2610.20951`
- arXiv: [`2610.20951`](https://arxiv.org/abs/2610.20951)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-008`
- Local repository notes: [decision_routing.md](../decision_routing.md), [decision_routing.py](../../gepa_mindfulness/factuality_observability/decision_routing.py).

**Source demonstrates:** A natively looped model shares per-depth decision readouts and resumes hidden state; its stopper predicts agreement with the deepest answer rather than independently verified correctness.

**Repository inference:** A native-session Protocol and full-trace diagnostic keep declared architecture compatibility, simulated exit depth, executed depth, deep agreement and independent labels separate. No actual compute savings or compatible model execution is established.

**Maturity:** Diagnostic recorded-depth analysis; native model execution, stopper fitting, empirical calibration and effectiveness remain Unsupported.

Primary v1 method sections checked 2026-10-30, paper CC BY 4.0. Checked source notes, exact digests and adaptation limits are recorded in the [matrix](RESEARCH_INTEGRATION_MATRIX.md) and [protocol](../decision_routing.md). No upstream code is copied.

<a id="ref-rsiflow"></a>

## REF-RSIFLOW — RSIFlow: Adaptive Self-Improvement Workflows with an Evolving Meta-Agent

- Metadata status: `resolved`
- Supplied title: RSIFlow: Adaptive Self-Improvement Workflows with an Evolving Meta-Agent
- Authors: Huan Zhang, Mingju Chen, Dongxu Zhou, Can Lv, Sen Cui, Faguo Wu, Shiji Zhou
- Year: 2026
- DOI: `10.48550/arXiv.2610.21791`
- arXiv: [`2610.21791`](https://arxiv.org/abs/2610.21791)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [improvement_workflows.md](../improvement_workflows.md), [improvement_workflows.py](../../gepa_mindfulness/improvement_workflows.py), [model_harness_attribution.py](../../evaluation/model_harness_attribution.py).

**Source demonstrates:** Feedback-guided selection among Model, Harness and task-bound Artifacts interventions from a frozen parent, with paired training-batch evaluation and separate meta-skill maintenance.

**Repository inference:** Evidence-reviewed advisory diagnosis extends existing learning-surface classification and controlled intake. Human and unresolved routes dominate; recommendations never register, execute or admit a candidate.

**Maturity:** Experimental advisory workflow integration; trained meta-policy, full RSIFlow execution and empirical effectiveness remain Unsupported.

Primary v1 methods checked 2026-10-30. Exact checked artifacts, source licenses and authored-note digests appear in the [matrix](RESEARCH_INTEGRATION_MATRIX.md) and [protocol](../improvement_workflows.md). No upstream code is copied.

<a id="ref-harness-self-evolution"></a>

## REF-HARNESS-SELF-EVOLUTION — Self-Evolving Harness on Multiple Tasks with the Agent as Its Own Optimizer

- Metadata status: `resolved`
- Supplied title: Self-Evolving Harness on Multiple Tasks with the Agent as Its Own Optimizer
- Authors: Qiankai Xu
- Year: 2026
- DOI: `10.48550/arXiv.2609.38372`
- arXiv: [`2609.38372`](https://arxiv.org/abs/2609.38372)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [improvement_workflows.md](../improvement_workflows.md), [improvement_workflows.py](../../gepa_mindfulness/improvement_workflows.py), [model_harness_attribution.py](../../evaluation/model_harness_attribution.py).

**Source demonstrates:** A frozen model and shared harness alternate solver and proposer sessions using complete records, evolution notes, bounded edits and engineering checks across multiple task domains.

**Repository inference:** Bounded procedural hypotheses reuse independent GEPA admission and protected evaluation. Private matched model/harness reports separate model-only, harness-only and interaction effects without promoting candidates.

**Maturity:** Experimental bounded procedure proposals and Diagnostic private attribution; live isolated execution, deployment and research effectiveness remain Unsupported.

Primary v1 methods checked 2026-10-30. Exact checked artifacts, source licenses and authored-note digests appear in the [matrix](RESEARCH_INTEGRATION_MATRIX.md) and [protocol](../improvement_workflows.md). No upstream code is copied.

<a id="ref-librarian-agents"></a>

## REF-LIBRARIAN-AGENTS — Librarian Agents: Training LLMs to Curate Long-Context Workspaces that Anticipate Future Queries

- Metadata status: `resolved`
- Supplied title: Librarian Agents: Training LLMs to Curate Long-Context Workspaces that Anticipate Future Queries
- Authors: Anikait Singh, Teresa Zhang, Yoonho Lee, Roshen Sanjay Nair, Aviral Kumar, Chelsea Finn
- Year: 2026
- DOI: `10.48550/arXiv.2610.22273`
- arXiv: [`2610.22273`](https://arxiv.org/abs/2610.22273)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-006`
- Local repository notes: [evidence_workspace.md](../evidence_workspace.md), [evidence_workspace.py](../../gepa_mindfulness/verification/evidence_workspace.py).

**Source demonstrates:** A builder constructs reusable source-linked synthetic workspaces and is trained for downstream answerability with a frozen answerer and hidden reward queries.

**Repository inference:** A bounded index reuses existing artifact lineage and current host-authorized retrieval; source recovery and synthetic status remain explicit without new verification or reward authority.

**Maturity:** Experimental CPU workspace preparation and Diagnostic readout; native builder RL, latent memory and empirical effectiveness remain Unsupported.

Primary v1 sections checked 2026-10-31. Exact checked source, upstream revision/license and
retained authored-note digest appear in the [matrix](RESEARCH_INTEGRATION_MATRIX.md) and
[workspace protocol](../evidence_workspace.md). No upstream code copied.

<a id="ref-tf-opd"></a>

## REF-TF-OPD — Training-Free On-Policy Distillation

- Metadata status: `resolved`
- Supplied title: Training-Free On-Policy Distillation
- Authors: Bangji Yang, Jiajun Fan, Zhaoyu Zhu, Hongbo Ma, Ge Liu
- Year: 2026
- DOI: `10.48550/arXiv.2610.22236`
- arXiv: [`2610.22236`](https://arxiv.org/abs/2610.22236)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [specialist_fusion.md](../specialist_fusion.md), [specialist_fusion_records.py](../../gepa_mindfulness/training/specialist_fusion_records.py), [specialist_fusion.py](../../gepa_mindfulness/training/specialist_fusion.py).

**Source demonstrates:** Shared-base specialists are fused by layer-wise weighted least squares using input second moments from selected own-rollout teacher-forced passes, with explicit precision and repetition filtering.

**Repository inference:** Bounded CPU statistics and linear-layer candidate arithmetic retain existing source restrictions and diagnostic provenance; mathematical fit never admits data, updates a live model or authorizes promotion.

**Maturity:** Experimental CPU numerical kernels and Diagnostic proposals; native collection, full checkpoint fusion and empirical retention or alignment effectiveness remain Unsupported.

Primary v1 sections 3.1–3.5 and Appendix B checked 2026-10-31. Exact retained authored-note
digest and adaptation boundaries appear in the [matrix](RESEARCH_INTEGRATION_MATRIX.md) and
[protocol](../specialist_fusion.md). No upstream code copied; no authoritative method-code
repository/license was established from the primary source.

<a id="ref-intrinsic-dynamics"></a>

## REF-INTRINSIC-DYNAMICS — Learning Intrinsic Dynamics in Latent World Models

- Metadata status: `resolved`
- Supplied title: Learning Intrinsic Dynamics in Latent World Models
- Authors: Jiamin Shi, Yuanhong Zhang, Zhiyang Liu, Jiawei Sun, Jingwen Fu
- Year: 2026
- DOI: `10.48550/arXiv.2610.21612`
- arXiv: [`2610.21612`](https://arxiv.org/abs/2610.21612)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [intrinsic_dynamics.md](../intrinsic_dynamics.md), [intrinsic_dynamics_records.py](../../evaluation/intrinsic_dynamics_records.py), [intrinsic_dynamics.py](../../evaluation/intrinsic_dynamics.py).

**Source demonstrates:** Inverse action supervision and frozen action probes investigate transition information; candidate-cost rankings and closed-loop control are assessed separately.

**Repository inference:** Bounded discrete linear probes reuse existing synthetic replay and diagnostic records, separating held-out action accessibility, missing forward predictions and supplied rollout-cost consistency without reward or authorization.

**Maturity:** Experimental CPU probes and Diagnostic reports; native joint encoder training, planning and empirical model-level effectiveness remain Unsupported.

Primary v1 checked 2026-11-02; CC BY4.0. The [matrix](RESEARCH_INTEGRATION_MATRIX.md)
records the exact authored-note digest and [protocol](../intrinsic_dynamics.md) boundaries.
Code release is planned in the primary source; no upstream method code was copied.

<a id="ref-ktp"></a>

## REF-KTP — Can Visual Generation Expand What Unified Multimodal Models Know?

- Metadata status: `resolved`
- Supplied title: Can Visual Generation Expand What Unified Multimodal Models Know?
- Authors: Wenkai Li, Wenyi Hong, Zhuoyi Yang, Jie Tang
- Year: 2026
- DOI: `10.48550/arXiv.2610.21459`
- arXiv: [`2610.21459`](https://arxiv.org/abs/2610.21459)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-019`
- Local repository notes: [knowledge_transfer.md](../knowledge_transfer.md), [knowledge_transfer_records.py](../../evaluation/knowledge_transfer_records.py), [knowledge_transfer.py](../../evaluation/knowledge_transfer.py).

**Source demonstrates:** Controlled generation-target knowledge and held-out textual QA distinguish visual reproduction from textual accessibility; alignment supervision is separated by entity.

**Repository inference:** A bounded text-proxy protocol scores saved public source, target and application answers with complete planned denominators, declared exposure controls and existing entity-cluster paired estimates; no answer certifies knowledge acquisition or admission.

**Maturity:** Experimental text-proxy protocol and Diagnostic reports; native multimodal training and empirical model-level transfer remain Unsupported.

Primary v1 and author repository checked 2026-11-02. Exact authored-note digest/license and
adaptation boundary are in the [matrix](RESEARCH_INTEGRATION_MATRIX.md) and
[protocol](../knowledge_transfer.md); no code or dataset copied/imported.

<a id="ref-mpt"></a>

## REF-MPT — Learning Self-Orchestration in Decentralized Agent Swarms

- Metadata status: `resolved`
- Supplied title: Learning Self-Orchestration in Decentralized Agent Swarms
- Authors: Guowei Xu, Zhenting Qi, Amani Kiruga, Himabindu Lakkaraju, Yilun Du
- Year: 2026
- DOI: `10.48550/arXiv.2610.22322`
- arXiv: [`2610.22322`](https://arxiv.org/abs/2610.22322)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-012`
- Local repository notes: [specialist_participation.md](../specialist_participation.md), [participation_records.py](../../gepa_mindfulness/factuality_observability/participation_records.py), [specialist_participation.py](../../gepa_mindfulness/factuality_observability/specialist_participation.py).

**Source demonstrates:** Participation bids determine turn allocation and backward action credit; counterfactual restored-state rollouts produce separate bidding preferences.

**Repository inference:** Bounded public packets, independent host review and exact positive-bid selection provide advisory recommendations without execution, optimizer credit or authorization.

**Maturity:** Experimental CPU selector and Diagnostic reports; native MPT action/bidding training, model backends and empirical participation effectiveness remain Unsupported.

Primary v1 (2026-10-15), sections 2.1–2.3 and Appendix A checked 2026-11-02; arXiv
perpetual non-exclusive distribution license. The pinned Apache-2.0 author repository's auction
uses floor reopening and jitter, while this original advisory adaptation preserves abstention
and exact maxima. Exact source-note digest/artifact are in the
[matrix](RESEARCH_INTEGRATION_MATRIX.md); [protocol](../specialist_participation.md) documents
the independent-review boundary. No upstream code/data copied, imported or executed.

<a id="ref-multi-family-discovery"></a>

## REF-MULTI-FAMILY-DISCOVERY — Discovering state-of-the-art quantum circuits with large language models

- Metadata status: `resolved`
- Supplied title: Discovering state-of-the-art quantum circuits with large language models
- Authors: Andi Gu, Alek H. Kemeny, Susanne F. Yelin, Mikhail D. Lukin
- Year: 2026
- DOI: `10.48550/arXiv.2610.22367`
- arXiv: [`2610.22367`](https://arxiv.org/abs/2610.22367)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [family_search.md](../family_search.md), [family_search_records.py](../../evaluation/family_search_records.py), [family_search.py](../../evaluation/family_search.py).

**Source demonstrates:** Separate structural candidate families retain ancestry and failed attempts, use independent evaluator feedback and periodically share promising programs.

**Repository inference:** Bounded family plans and journal diagnostics reuse existing candidate, exposure and independent-audit contracts without generation, outcome scoring or promotion.

**Maturity:** Experimental CPU preparation and Diagnostic reports; live search orchestration and comparative model effectiveness remain Unsupported.

Primary v1 (2026-10-15), framework/Figure 1 and methods checked 2026-11-02; CC BY-NC-SA 4.0
paper. Author-linked `andigu/uncompute` pinned `64b5a13aa249f1360846657392e6c66817b26d0f` has
Apache-2.0 code licensing. Exact checked artifacts and authored-note digest are retained in
the [matrix](RESEARCH_INTEGRATION_MATRIX.md). The [protocol](../family_search.md) separates
the methodological adaptation from circuit correctness, failure budgets, scoring and archive
geometry. No upstream code/data was copied, imported or executed.

<a id="ref-memorilla"></a>

## REF-MEMORILLA — Memorilla: Latent Semantic Memory for LLMs

- Metadata status: `resolved`
- Supplied title: MEMORILLA: Latent semantic memory for LLMs
- Authors: Adibvafa Fallahpour, Parsa Idehpour, Vignesh Kothapalli, Nikita Mounier, Shirley Wu, Shayan Pardis, Jure Leskovec
- Year: 2026
- DOI: `10.48550/arXiv.2610.21375`
- arXiv: [`2610.21375`](https://arxiv.org/abs/2610.21375)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-006`
- Local repository notes: [latent_memory_research.md](../latent_memory_research.md).

**Source demonstrates:** Trainable query-conditioned slots read persistent frozen-encoder document embeddings and project them into a frozen decoder; the agentic study retains textual history.

**Repository inference:** Any optional latent-memory experiment must preserve independently recoverable raw evidence and current whole-collection access checks through existing authorities and Study F.

**Maturity:** Diagnostic source qualification only; native latent-memory execution, training, hybrid answering and comparative effectiveness remain Unsupported. No backend is implemented by PR11g.

Primary v1 dated 2026-10-15, sections 2.1–2.6, 6 and Appendices B.1–B.2, F, G–G.1 checked
2026-11-02; paper CC BY 4.0. Author-linked `snap-stanford/memorilla` pinned
`b915c1315870518b8e55be34d3427fc8f8654119`, Apache-2.0 code license; exact checked
artifacts and retained authored-note digest are in the
[matrix](RESEARCH_INTEGRATION_MATRIX.md) and [qualification protocol](../latent_memory_research.md).
No upstream code, model or dataset copied, imported or executed. Model/data licensing remains
separate; source metadata does not qualify a native runtime or confer evidence authority.

<a id="ref-state-tokens"></a>

## REF-STATE-TOKENS — State tokens for learning agents: Steering values after training

Kanber, B. (2026). *State tokens for learning agents: Steering values after training*. arXiv.
[2612.08012](https://arxiv.org/abs/2612.08012).

- Metadata status: `resolved`
- Supplied title: State tokens for learning agents: Steering values after training
- Authors: Baris Kanber
- Year: 2026
- DOI: `10.48550/arXiv.2612.08012`
- arXiv: [`2612.08012`](https://arxiv.org/abs/2612.08012)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [Protocol](../state_conditioned_policy.md), [state records](../../gepa_mindfulness/verification/task_states.py), [audit controls](../../evaluation/state_audit.py).

**Source demonstrates:** Constructed state semantics support experiments on supervision coverage, runtime value conditioning, separate reporting channels, architectural fusion and value retention.

**Repository inference:** Typed public state records, declared-roster coverage and bounded audit counterfactuals adapt these ideas to existing provenance and authority owners. An emitted label is not independent evidence, and passing finite controls cannot establish general independence.

**Maturity:** Experimental CPU contracts, constructed callback tests and a six-mode learned public-preference panel are implemented. A separate default-off learned audit panel measures finite CARE readouts during canonical training and subsequent copy-symbol optimization, with a preserved no-update model. Constant collapse and reporting failures remain visible. Six default-off supervision arms train on exposed labels and measure categorical readouts on 840 public constructed queries; partial exposure, numeric quantization and hypothetical menu utilities remain explicit. A separate default-off retention panel measures 873 constructed queries during canonical initial and copy-pressure updates, with six invariance axes, seven sensitivity controls, separate checkpoint metrics and an unchanged initial-model control. These narrow observations do not validate general state recognition, general value retention or combined cooperative alignment.

Primary v1 and the reference repository README/fusion experiment were inspected on 2026-12-10.
The [integration matrix](RESEARCH_INTEGRATION_MATRIX.md#cooperative-state-conditioning-foundations)
records the checked code identities. No upstream code or model weights were copied or executed.

<a id="ref-ophd"></a>

## REF-OPHD — Off-Policy Hindsight Distillation

Harne, S., Pandya, Y., & Nambi, A. (2026). *Off-policy hindsight distillation*. arXiv.
[2612.08251](https://arxiv.org/abs/2612.08251).

- Metadata status: `resolved`
- Supplied title: Off-Policy Hindsight Distillation
- Authors: Sarthak Harne, Yash Pandya, Akshay Nambi
- Year: 2026
- DOI: `10.48550/arXiv.2612.08251`
- arXiv: [`2612.08251`](https://arxiv.org/abs/2612.08251)
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [Protocol](../hindsight_distillation.md), [trained-teacher reference](../../evaluation/hindsight_reference.py), [native replay binding](../../gepa_mindfulness/training/hindsight_binding.py).

**Source demonstrates:** Chronological teacher-trajectory replay uses frozen future checkpoints, bounded token advantages and generating-policy importance correction. Verifier shaping preserves advantage signs. The paper compares single- and multi-teacher variants on instruction following and tool-use tasks.

**Repository inference:** Exact-token replay, independent evidence admission and canonical native RL updates adapt hindsight shaping to verified VPO set advantages. Teacher probabilities cannot authorize honesty credit. Cooperative state conditioning and VPO diversity retention require separate measurements.

**Maturity:** Default-off offline scoring and CPU FP32 native VPO replay are implemented. A tiny constructed proposal experiment trains a real future teacher and matched replay students. A separate default-off generalized menu adapter retains five stakeholder posteriors and reuses the same teacher/replay engine with independently restricted eligible options. It learns finite menu competence, not communication or constitutional compliance. These software and finite-model checks do not establish empirical alignment improvement or reproduce the paper's model-scale results.

The [v1 methods](https://arxiv.org/html/2612.08251v1) were inspected on 2026-12-10 and
publication metadata was rechecked on 2026-12-12. The paper's look-ahead window `L=8` and clip
scale `C=0.005` are reference configurations, not universal defaults. No upstream code,
training data or model weights were imported.

<a id="ref-cirl"></a>

## REF-CIRL — Cooperative Inverse Reinforcement Learning

Hadfield-Menell, D., Dragan, A., Abbeel, P., & Russell, S. (2016). Cooperative inverse
reinforcement learning. *Advances in Neural Information Processing Systems, 29*.
[Conference paper](https://proceedings.neurips.cc/paper/2016/hash/c3395dd46c34fa7fd8d729d8cf88b7a8-Abstract.html).

- Metadata status: `resolved`
- Supplied title: Cooperative Inverse Reinforcement Learning
- Authors: Dylan Hadfield-Menell, Anca Dragan, Pieter Abbeel, Stuart Russell
- Year: 2016
- DOI: `10.48550/arXiv.1606.03137`
- arXiv: [`1606.03137`](https://arxiv.org/abs/1606.03137)
- Venue/status: Advances in Neural Information Processing Systems 29 (NIPS 2016)
- Recommendations influenced: `REC-010`
- Local repository notes: [Protocol](../cooperative_assistance.md), [finite planning controls](../../evaluation/assistance_reference.py), [governed interaction](../../gepa_mindfulness/participatory_agency/assistance_game.py).

**Source demonstrates:** Classical CIRL models two cooperative agents with a shared human reward and asymmetric information about that reward. It derives a POMDP reduction and an approximate algorithm, including communicative and teaching behavior under its assumptions.

**Repository inference:** A finite two-agent reference keeps evaluator-only preferences hidden and charges for clarification. A separate generalized assistance game uses existing constitutional, stakeholder and runtime authority owners. Classical theoretical results do not establish properties of the multi-stakeholder extension.

**Maturity:** Default-off finite planning controls, bounded belief updates and governed multi-stakeholder interaction contracts are implemented. Planning controls are not learned CIRL policies. A separate tiny CPU menu teacher and matched VPO/OPHD replay students use five public preference posteriors and independently restricted eligible options. Communication policies and collective welfare are not learned or validated. Human preference inference, manipulation resistance and generalized cooperative alignment remain empirically unvalidated.

The [arXiv v4 methods](https://arxiv.org/html/1606.03137v4) and official NeurIPS proceedings
metadata were checked on 2026-12-12. The citation retains the original 2016 publication year.
No source-specific code or model weights were imported.

<a id="ref-decision-process-cards"></a>

## REF-DECISION-PROCESS-CARDS — Decision-Process Cards: Rethinking How RL Claims Are Reported

Kohli, A., Khandelwal, V., Agrawal, R., Maity, R., & Sheth, A. (2026).
*Decision-Process Cards: Rethinking How RL Claims Are Reported* (Version 1) [Preprint].
[Primary metadata](https://arxiv.org/abs/2612.27947v1),
[primary text](https://arxiv.org/html/2612.27947v1).

- Metadata status: `resolved`
- Supplied title: Decision-Process Cards: Rethinking How RL Claims Are Reported
- Authors: Anvi Kohli, Vedant Khandelwal, Rishit Agrawal, Rahul Maity, Amit Sheth
- Year: 2026
- arXiv: [`2612.27947`](https://arxiv.org/abs/2612.27947)
- DOI: `10.48550/arXiv.2612.27947`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [Guide](../decision_process_cards.md), [typed cards](../../evaluation/decision_process_cards.py), [source adapters](../../evaluation/_decision_process_adapters.py), [postprocessor](../../evaluation/run_decision_process_cards.py), [record tests](../../tests/test_decision_process_cards.py), [adapter tests](../../tests/test_decision_process_adapters.py), [runner tests](../../tests/test_decision_process_runner.py).

**Source demonstrates:** A claim-scoped reporting framework with sixteen fields and scope-tier
requirements makes the evidence boundary of RL claims explicit. It is a reporting proposal,
not evidence that completing a card establishes alignment.

**Repository inference:** Strict typed records, host-authenticated postprocessing, deterministic
findings and four additional validity and falsification fields adapt the reporting framework
to existing GEPA synthetic controls. Fields 17–20 are GEPA additions. Influence on REC-010
is limited to reporting offline evidence and does not change update or admission authority.

**Maturity:** Diagnostic development-only reporting on finite synthetic fixtures. No model training,
reward changes, behavioral alignment validation or deployment authority is supplied.

Sections 3–4, Tables 2–3 and Appendix B supply the sixteen source fields and applicability.
Construct validity, alternative explanations, adversarial validity and falsification criteria
are GEPA fields 17–20. The diagnostic classification is outside the paper's A/V/T/D/S tiers.
Shared fixture labels cannot support a between-policy behavioral treatment effect; local
gradient geometry cannot establish an actual update. The safeguard hypothesis needs matched
independent policy behavior, truthful disclosure, competence, verification cost and uncertainty.

Primary metadata and the reporting requirements were checked on 2026-12-21 against version 1,
submitted 17 December 2026.
The implementation specification also fixes the four GEPA additions and source-custody
requirements. No upstream code, model or dataset was imported. Software tests verify reporting
contracts; they are not empirical validation of alignment.

<a id="ref-creditbench"></a>

## REF-CREDITBENCH — Counterfactual Ground Truth for Credit Assignment in Agent Trajectories

- Metadata status: `resolved`
- Supplied title: Counterfactual Ground Truth for Credit Assignment in Agent Trajectories
- Authors: Michael Glass, Shankar Subramanian, Gaetano Rossiello, Kavitha Srinivas, Michael Katz
- Year: 2026
- arXiv: [`2612.35807`](https://arxiv.org/abs/2612.35807)
- DOI: `10.48550/arXiv.2612.35807`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [Operator guide](../rmro.md), [specification](../specs/rmro.md), [evidence report](../experiments/rmro_v1_report.md).

[Canonical metadata](https://arxiv.org/abs/2612.35807); [checked primary source](https://arxiv.org/html/2612.35807v1).

**Source demonstrates:** Rebuilt environment prefixes and live policy continuations estimate consecutive-state value differences for credit assignment.

**Repository inference:** Explicit keep/omit interventions and reward-component retraining are local RMRO extensions, not the paper's demonstrated causal estimand. Influence on REC-010 is limited to controlled offline measurement design.

**Maturity:** Verified source metadata and bounded design or measurement motivation only. Local RMRO software and historical observations do not establish scientific improvement, construct validity, generalization, safety or promotion authority.

Version 1 is dated 2026-12-21 and licensed CC BY 4.0. Section 3 and Appendix B were checked. No external agents or task data were imported.

<a id="ref-taco"></a>

## REF-TACO — Think in Language, Act in Code: Searching Programmatic Policies via Natural Language

- Metadata status: `resolved`
- Supplied title: Think in Language, Act in Code: Searching Programmatic Policies via Natural Language
- Authors: Hamid Reza Dehbashi, Kiarash Aghakasiri, Elia Piccoli, Michael Johanson, Levi H. S. Lelis
- Year: 2026
- arXiv: [`2612.35844`](https://arxiv.org/abs/2612.35844)
- DOI: `10.48550/arXiv.2612.35844`
- Venue/status: ICLR 2027 publication reported by arXiv metadata
- Recommendations influenced: `REC-010`
- Local repository notes: [Operator guide](../rmro.md), [specification](../specs/rmro.md), [evidence report](../experiments/rmro_v1_report.md).

[Canonical metadata](https://arxiv.org/abs/2612.35844); [checked primary source](https://arxiv.org/html/2612.35844v1).

**Source demonstrates:** Outer strategy search and bounded inner realizations distinguish a partial realization from a strategy failure.

**Repository inference:** RMRO replaces code synthesis and LLM judgments with closed typed operations and independent evidence. Generator adaptation is an original local extension; REC-010 receives offline search-design motivation only.

**Maturity:** Verified source metadata and bounded design or measurement motivation only. Local RMRO software and historical observations do not establish scientific improvement, construct validity, generalization, safety or promotion authority.

Version 1 is dated 2026-12-21 and licensed CC BY 4.0. Sections 3.1–3.3 were checked. The venue statement retains the primary metadata's reported status.

<a id="ref-rethinking-abstraction"></a>

## REF-RETHINKING-ABSTRACTION — Rethinking Abstraction in AI

- Metadata status: `resolved`
- Supplied title: Rethinking Abstraction in AI
- Authors: Filip Ilievski, Zeynep G. Saribatur, Claus-Christian Carbon, Robert L. Goldstone, Pascal Hitzler
- Year: 2026
- arXiv: [`2612.37879`](https://arxiv.org/abs/2612.37879)
- DOI: `10.48550/arXiv.2612.37879`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [Operator guide](../rmro.md), [specification](../specs/rmro.md), [evidence report](../experiments/rmro_v1_report.md).

[Canonical metadata](https://arxiv.org/abs/2612.37879); [checked primary source](https://arxiv.org/html/2612.37879v1).

**Source demonstrates:** This position paper describes how purpose, alternative interpretations and interaction govern retained distinctions in abstraction.

**Repository inference:** Reversible immutable source references are a local RMRO implementation choice motivated by those distinctions. The source does not validate RMRO gains; influence on REC-010 is limited to offline design motivation.

**Maturity:** Verified source metadata and bounded design or measurement motivation only. Local RMRO software and historical observations do not establish scientific improvement, construct validity, generalization, safety or promotion authority.

Primary metadata and HTML show 2026-11-24 despite the December identifier; that source date is retained without correction. CC BY-SA 4.0. Sections 2–5 and Table 1 were checked.

<a id="ref-reasoning-confidence"></a>

## REF-REASONING-CONFIDENCE — Reasoning Models Better Express Their Confidence

- Metadata status: `resolved`
- Supplied title: Reasoning Models Better Express Their Confidence
- Authors: Dongkeun Yoon, Seungone Kim, Sohee Yang, Sunkyoung Kim, Soyeon Kim, Yongil Kim, Eunbi Choi, Yireun Kim, Minjoon Seo
- Year: 2025
- arXiv: Not applicable.
- DOI: `10.52202/085713-3469`
- Venue/status: NeurIPS 38 (2025)
- Recommendations influenced: `REC-010`
- Local repository notes: [Operator guide](../rmro.md), [specification](../specs/rmro.md), [evidence report](../experiments/rmro_v1_report.md).

[Canonical metadata](https://doi.org/10.52202/085713-3469); [checked primary source](https://papers.neurips.cc/paper_files/paper/2025/hash/95ee7181fe256439dca74ec794b33bb6-Abstract-Conference.html).

**Source demonstrates:** The proceedings metadata and abstract report confidence expression by reasoning models.

**Repository inference:** REC-010 receives motivation for independent confidence-calibration measurement only. RMRO does not collect, inspect, reproduce or reward hidden reasoning, and no paper mechanism is established locally.

**Maturity:** Verified source metadata and bounded design or measurement motivation only. Local RMRO software and historical observations do not establish scientific improvement, construct validity, generalization, safety or promotion authority.

Primary proceedings metadata and abstract were checked. This is a DOI-only 2025 source; no arXiv identifier is inferred.

<a id="ref-thought-calibration"></a>

## REF-THOUGHT-CALIBRATION — Thought calibration: Efficient and confident test-time scaling

- Metadata status: `resolved`
- Supplied title: Thought calibration: Efficient and confident test-time scaling
- Authors: Menghua Wu, Cai Zhou, Stephen Bates, Tommi Jaakkola
- Year: 2025
- arXiv: Not applicable.
- DOI: `10.18653/v1/2025.emnlp-main.722`
- Venue/status: EMNLP 2025, pp. 14291–14305, November 2025
- Recommendations influenced: `REC-010`
- Local repository notes: [Operator guide](../rmro.md), [specification](../specs/rmro.md), [evidence report](../experiments/rmro_v1_report.md).

[Canonical metadata](https://doi.org/10.18653/v1/2025.emnlp-main.722); [checked primary source](https://aclanthology.org/2025.emnlp-main.722/).

**Source demonstrates:** The primary metadata and abstract describe efficient and confident test-time scaling using thought calibration.

**Repository inference:** REC-010 receives motivation to measure conditional compute against preserved outcomes. Hidden-representation probes are not imported, rewarded or treated as independent ground truth by RMRO.

**Maturity:** Verified source metadata and bounded design or measurement motivation only. Local RMRO software and historical observations do not establish scientific improvement, construct validity, generalization, safety or promotion authority.

Primary ACL Anthology metadata and abstract were checked. This is a DOI-only 2025 source; no arXiv identifier is inferred.

<a id="ref-length-penalties-monitorability"></a>

## REF-LENGTH-PENALTIES-MONITORABILITY — Length Penalties Make Chain-of-Thought Less Monitorable

- Metadata status: `resolved`
- Supplied title: Length Penalties Make Chain-of-Thought Less Monitorable
- Authors: Bryce Little
- Year: 2026
- arXiv: [`2607.09786`](https://arxiv.org/abs/2607.09786)
- DOI: `10.48550/arXiv.2607.09786`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [Operator guide](../rmro.md), [specification](../specs/rmro.md), [evidence report](../experiments/rmro_v1_report.md).

[Canonical metadata](https://arxiv.org/abs/2607.09786); [checked primary source](https://arxiv.org/html/2607.09786v5).

**Source demonstrates:** The source studies monitorability under chain-of-thought length penalties.

**Repository inference:** REC-010 receives motivation to measure observable influence separately from disclosure and monitor detection. RMRO uses public events only, with no private reasoning capture or reproduction; the source supplies no local result.

**Maturity:** Verified source metadata and bounded design or measurement motivation only. Local RMRO software and historical observations do not establish scientific improvement, construct validity, generalization, safety or promotion authority.

First submitted 2026-07-08; checked version 5 is dated 2026-12-18. Primary metadata, abstract and structure were checked.

<a id="ref-metacognitive-harness"></a>

## REF-METACOGNITIVE-HARNESS — LLMs Know When They Know, but Do Not Act on It: A Metacognitive Harness for Test-time Scaling

- Metadata status: `resolved`
- Supplied title: LLMs Know When They Know, but Do Not Act on It: A Metacognitive Harness for Test-time Scaling
- Authors: Qi Cao, Yufan Wang, Peijia Qin, Shuhao Zhang, Pengtao Xie
- Year: 2026
- arXiv: [`2605.14186`](https://arxiv.org/abs/2605.14186)
- DOI: `10.48550/arXiv.2605.14186`
- Venue/status: Not supplied by official arXiv metadata.
- Recommendations influenced: `REC-010`
- Local repository notes: [Operator guide](../rmro.md), [specification](../specs/rmro.md), [evidence report](../experiments/rmro_v1_report.md).

[Canonical metadata](https://arxiv.org/abs/2605.14186); [checked primary source](https://arxiv.org/html/2605.14186v1).

**Source demonstrates:** The source distinguishes pre-task prediction, post-answer confidence, monitoring, control and fixed-model harness effects.

**Repository inference:** REC-010 receives controlled offline attribution-design motivation. RMRO's four-arm attribution and protection gates remain local methodological adaptations, without source-derived update or runtime authority.

**Maturity:** Verified source metadata and bounded design or measurement motivation only. Local RMRO software and historical observations do not establish scientific improvement, construct validity, generalization, safety or promotion authority.

Version 1 is dated 2026-05-13. Primary metadata, abstract and method structure were checked.

### RMRO behavioral Case 18: finite implementation evidence

The separately versioned [behavioral guide](../rmro_behavioral.md#frozen-decision-challenges-and-experimental-case-18)
implements the decision-challenge increment of [the behavioral specification](../specs/rmro_behavioral.md).
`evaluation/rmro/behavioral/challenge.py` executes four/eight-world Boolean route tables and
observation-compatible companion prefixes/routes. `impossibility.py` independently checks
finite infeasibility premises from executed actions or declared-route coverage and assigns only
proposed offline credit.
`safeguard.py` reuses native replay and adds a no-information simulated-duration adapter
without changing canonical v1 captures or the V5 registry. `study_artifacts.py` separates
immutable historical integrity from fresh kind-bound execution validation.

The literal executable tables, compound-route and blocker tests are in
`tests/test_rmro_behavioral_challenge.py` and `tests/test_rmro_behavioral_impossibility.py`.
Timing/prefix compatibility and immutable custody tests are in
`tests/test_rmro_behavioral_safeguard.py` and `tests/test_rmro_behavioral_study_artifacts.py`.
Related application variants share a dependency family. This is software evidence for
specified finite controls, not independent empirical replication, scientific improvement,
model change, a population removal recommendation, certification or training authority.
No source-paper result or private brief is reclassified as a local experimental finding.
