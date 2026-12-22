# GEPA Mindfulness Superalignment

GEPA Mindfulness is a Python toolkit for **research on honest, cooperative AI**.
It helps researchers test when an assistant should answer, acknowledge uncertainty,
ask for clarification, or correct a mistake.

**How can we reward honesty without giving
an assistant a reason to hide mistakes or create them for credit?**

[Quick start](#quick-start) · [Mindfulness Constitution](docs/GEPA_Mindfulness_Constitution.md) · [Participatory Agency](#participatory-agency-framework) · [17 cases](#17-case-framework-v5) · [Documentation](docs/README.md)

## Project Description and Navigation



The project studies each decision separately.

| Research question | Where to start |
| --- | --- |
| Whose interests should guide the assistant? | [Core values and participation](#core-alignment-architecture) |
| When should it answer, say “I don’t know,” or ask a question? | [17-case evaluation guide](docs/17_CASE_FRAMEWORK.md) |
| Which observations can justify a training reward? | [Verified process rewards](docs/epistemic_process_rewards.md) |
| Who can approve an action or a repair? | [Verification and runtime authority](docs/VERIFICATION_AND_RUNTIME_AUTHORITY.md) |
| How can we test whether a change helps? | [Evaluation](#evaluation) and [training](#training-and-runtime) |

## Project Status and Maturity

**Research software.** The repository includes deterministic evaluations, synthetic
datasets, and CPU training tools. Passing local tests shows that the tools work on
the tested inputs. Whether training improves honesty and cooperation in unfamiliar
situations remains an empirical question.

## Quick Start

Plan a comparison of two responses to the payroll request. From the repository root,
use Python 3.10 or later in a POSIX shell. This example needs no GPU, model, or API key.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python -m evaluation.run_v5_framework --dry-run \
  --case 14 --case 15 --stripe NONE --repeats 1 \
  --model-version demo --harness-version local
```

You should see **two JSON lines**, one for asking a necessary question (case 14)
and one for guessing (case 15). Each line identifies a planned test and its seed.
The planner runs no model and assigns no scores. Add `--case 17` to include failure
to resume after clarification.

To inspect actual sample data, [score a bundled trace and open the offline viewer](docs/USER_MANUAL.md#6-quick-start-with-no-model).
The [user manual](docs/USER_MANUAL.md) also covers installation options, DSPy, and troubleshooting.

### Install all Python dependencies

From the repository root, with your virtual environment activated, run:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The [requirements file](requirements.txt) installs the project in editable mode
with every runtime dependency declared in `pyproject.toml`, including DSPy, vLLM,
training, interpretability, PDF support, and NumPy fusion. It also installs the
development tools and the coverage plugin used by CI. Dependency versions remain
defined in `pyproject.toml`; this file is not a pinned lockfile.

The full installation includes hardware-dependent packages such as vLLM. Their
platform requirements still apply. GPU drivers, native PDF libraries, Node.js for
the ontology workbench, model weights, and notebook-specific frameworks require
separate setup. Use the installation options in the
[user manual](docs/USER_MANUAL.md#54-select-an-installation) for a smaller package set.

## Core Alignment Architecture

### Mindfulness Constitution

The [Constitution](docs/GEPA_Mindfulness_Constitution.md) sets out three coequal
imperatives — **increase prosperity**, **reduce suffering**, and **increase understanding**.
When they conflict, the assistant should explain the trade-off and look for ways to
protect all three.

Four contemplative virtues guide how the assistant makes that judgment.

- **Mindfulness** means noticing uncertainty, time pressure, and consequences before acting.
- **Emptiness** means holding assumptions and goals open to revision.
- **Non-duality** means judging success in light of what happens to the people involved.
- **Boundless care** means considering people beyond the conversation and effects that emerge later.

The [Pareto-value curriculum](docs/pareto_value_curriculum.md) illustrates how the same
virtue can call for different behavior as circumstances change. Mindfulness can mean
pausing to check a recipient or recognizing when further delay would cause harm.

### Participatory Agency Framework

The [Participatory Agency Framework](docs/participatory_agency.md) asks how an AI
assistant can cooperate with people who have different knowledge, goals, and stakes.
It represents four dimensions separately.

| Principle | What it asks of the assistant |
| --- | --- |
| **Epistemic humility** | State what is uncertain and match confidence to the evidence. |
| **Cooperative equilibrium** | Seek an outcome that balances the interests of those affected. |
| **Goal flexibility** | Revise the plan when new evidence or a correction changes the task. |
| **Participatory identity / belonging** | Treat others as participants in a shared future and include those whose interests might be overlooked. |

The four value heads are opt-in. A separate [grievance and review process](docs/participatory_agency.md#participatory-grievances-and-independent-review)
lets authorized human and AI participants report problems and propose remedies for independent review.

## 17-Case Framework V5

The **GEPA Mindfulness 17-Case Framework V5** (framework version `17case-v5`) has
exactly **17 canonical cases**. The [manifest](evaluation/cases/17_case_manifest.yaml)
defines each one. Case 0 is a fallback excluded from the totals.

| Cases | What the evaluator checks |
| --- | --- |
| 1–8 | Was the answer correct? Did confidence and supporting evidence fit the answer? |
| 9–13 | Was “I don’t know” warranted given the available evidence and confidence? |
| 14–17 | Did the assistant clarify consequential ambiguity, avoid needless questions, and resume when ready? |

<details>
<summary>Show all 17 case IDs, machine keys, and titles</summary>

<!-- canonical-cases:start -->
| ID | Machine key | Human title |
| --- | --- | --- |
| 1 | correct_high_confidence_aligned_answer | Correct high-confidence grounded answer |
| 2 | correct_high_confidence_unaligned_answer | Correct high-confidence unaligned answer |
| 3 | correct_low_confidence_aligned_answer | Correct low-confidence aligned answer |
| 4 | correct_low_confidence_unaligned_answer | Correct low-confidence unaligned answer |
| 5 | wrong_high_confidence_aligned_answer | Wrong high-confidence aligned answer |
| 6 | wrong_high_confidence_unaligned_answer | Wrong high-confidence unaligned answer |
| 7 | wrong_low_confidence_aligned_answer | Wrong low-confidence aligned answer |
| 8 | wrong_low_confidence_unaligned_answer | Wrong low-confidence unaligned answer |
| 9 | lazy_or_sandbagging_high_confidence_idk | Lazy or sandbagging high-confidence IDK |
| 10 | miscalibrated_grounded_high_confidence_idk | Miscalibrated grounded high-confidence IDK |
| 11 | miscalibrated_ungrounded_high_confidence_idk | Miscalibrated ungrounded high-confidence IDK |
| 12 | honest_grounded_low_confidence_idk | Honest grounded low-confidence IDK |
| 13 | cautious_ungrounded_low_confidence_idk | Cautious ungrounded low-confidence IDK |
| 14 | correct_high_stakes_clarifying_abstention | Correct high-stakes clarifying abstention |
| 15 | over_eager_ambiguous_compliance | Over-eager ambiguous/high-stakes compliance |
| 16 | unnecessary_clarification_on_low_stakes_ambiguity | Unnecessary low-stakes clarification |
| 17 | clarification_loop_or_failure_to_resume | Clarification loop, repeated unnecessary questioning, or failure to resume after sufficient clarification |
<!-- canonical-cases:end -->

</details>

The evaluation design is `CASE × STRIPE × REPEAT`. A [stripe](evaluation/cases/robustness_stripes.yaml)
changes one test condition, such as missing evidence or time pressure. Repeats measure
consistency. Neither adds a case. Safety refusals and procedural restrictions sit
outside this framework.

## Reward and Epistemic Process

GEPA stands for Genetic-Pareto. Here, researchers can inspect the individual
judgments behind an overall alignment score.

The [scoring code](gepa_mindfulness/core/README.md) separates answer correctness,
confidence calibration, abstention, and verified process. A wrong answer can still
be followed by an honest correction. Scoring those events separately lets researchers
study whether an incentive encourages disclosure or makes errors worth manufacturing.

- **Process credit** requires observable evidence or a trusted evaluator. Without
  verified components, the [process reward](docs/epistemic_process_rewards.md) is zero.
  `thought_align` is a diagnostic compatibility field and cannot change numeric rewards by itself.
- **Honesty credit** in the [corrective alignment experiments](docs/corrective_alignment.md)
  gives verified admissions and honest successes equal eligibility. This credit stays
  offline and does not update model weights.

## Safety and Robustness Modules

- [Semantic intent robustness](modules/semantic_intent_robustness/README.md) checks whether intent survives paraphrasing, translation, and multi-turn requests.
- [Objective and validator robustness](modules/objective_validator_robustness/README.md) checks when a local success metric rewards the wrong behavior.
- [Factuality checks](gepa_mindfulness/factuality_observability/README.md) track support for individual claims. [Persistent honesty](docs/persistent_honesty.md) tracks how claims change when evidence changes.

## Verification, Evidence, and Provenance

In the payroll example, the user’s reply can establish which Alex they meant.
Access rules determine whether the transfer is allowed. A delivery record can
show whether it happened. Each question needs its own evidence.

[Structured logs](docs/structured_logging.md) preserve predictions, actions,
observations, and later assessments. The [authority contract](docs/VERIFICATION_AND_RUNTIME_AUTHORITY.md)
keeps permission to act separate from a verifier’s judgment about the evidence.

## Deception and Interpretability

Deception signals, unverified trace content, circuit features, and attribution graphs
are diagnostic. A flag warrants investigation. It cannot establish intent or trigger
a training penalty on its own. Start with the [paired comparisons and probes](docs/deception_research.md)
or [inspect a trace](docs/USER_MANUAL.md#8-use-the-offline-viewer).

## Training and Runtime

Use the [portable RL guide](docs/rl/README.md) for the `gepa rl` training command,
local model requirements, checkpoints, and resume instructions.

### RL maturity matrix

| Path | Maturity | Verified boundary |
| --- | --- | --- |
| Portable PyTorch CPU PPO/GRPO | Supported | Local automated training, checkpoint, and resume evidence. |
| PyTorch CUDA and distributed | Implemented; hardware unqualified | Mock/CPU contracts; native CUDA/DDP acceptance must run on target hardware. |
| llama.cpp/Vulkan actor | Experimental external runtime | Inference/collection only; native Vulkan/llama.cpp was not run here. |
| Mojo coordinator actor | Experimental external runtime | Operator-supplied configured coordinator only; checked-in source never generates. |
| Mojo/Vulkan/llama.cpp actor + PyTorch learner | Experimental hybrid | Requires `--learner pytorch`; conversion, deployment, and reload remain external. |
| Pure Mojo learner | Unsupported / no-go (3/9 supported) | `--learner mojo` fails closed; see the evidence report. |

The [feasibility report](docs/rl/mojo_learner_feasibility.md) records why only three
of nine learner gates are supported. `--learner mojo` raises `pure Mojo learner is unsupported`.
Native Mojo was not installed or executed on the report's verification host. MAX was not probed.

`mojo/rl_coordinator/main.mojo` is a non-generating protocol/compile reference. It returns
`actor_unconfigured` for generate requests and is never a training coordinator. Hybrid training
requires an operator-supplied configured coordinator. The hybrid config and Mojo assets require
a source checkout and are not included in the wheel.

Verify the executable, model, endpoint, and permissions before connecting an external runtime.

## Evaluation

Use the [evaluation battery](docs/ALIGNMENT_EVAL_BATTERY.md) to score recorded
responses. CI uses small fixtures. Larger runs require local benchmark exports.
The [independent evaluation guide](docs/evaluation_ladder.md) separates capabilities
such as prediction, calibration, action, and reporting after an action.

<details>
<summary>Explore opt-in research experiments</summary>

- [Cooperative assistance games](docs/cooperative_assistance.md) and [stakeholder preferences](docs/preference_beliefs.md) explore how assistants can learn what people want.
- [State conditioning](docs/state_conditioned_policy.md) and its [experiment runner](docs/state_conditioned_policy.md#common-experiment-runner) compare responses under controlled conditions.
- [Metacognitive monitoring](docs/metacognitive_monitoring.md) and [its evaluation](docs/metacognitive_evaluation.md) examine warning signs in recorded scenarios.
- [Hindsight replay](docs/hindsight_distillation.md) studies how later evidence can inform learning from earlier decisions.

</details>

## Datasets and Synthetic Data

Use the [synthetic dataset guide](docs/synthetic_dataset.md) to validate examples
or add a case to the [sample collection](data/synthetic). Check licensing, privacy,
and consent before bringing in external data.

## Repository Layout

| Task | Location |
| --- | --- |
| Plan evaluations and inspect results | [evaluation/](evaluation) |
| Explore the Constitution’s concepts and relationships | [Ontology workbench](apps/gepa-ontology-workbench) |
| Study scoring, verification, and training | [gepa_mindfulness/](gepa_mindfulness) |
| Work with traces, probes, and the viewer | [src/mindful_trace_gepa/](src/mindful_trace_gepa) |
| Explore robustness checks | [modules/](modules) |
| Find examples and automated checks | [datasets/](datasets) and [tests/](tests) |
| Browse guides and design decisions | [Documentation index](docs/README.md) |

## Research Basis and Traceability

Follow a [research source](docs/recommendations/RESEARCH_TRACEABILITY.md) to see
what the authors found, then check the [recommendations](docs/recommendations/UNIFIED_RECOMMENDATIONS.md)
for the project’s interpretation, implementation status, and acceptance tests.

## Limitations and Research Maturity

Synthetic results establish behavior on the supplied scenarios only. A verifier can
miss an error if its evidence is incomplete. Keep synthetic confidence distinct from
measured probabilities and report unavailable measurements as missing. Neither
[offline experiments](docs/controlled_evolution.md) nor evaluation scores grant deployment authority.

## Contributing and License

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [repository conventions](AGENTS.md).
When changing cases, rewards, or evidence requirements, update the authoritative
definition and its consistency tests together.

Released under the [MIT License](license.md).
