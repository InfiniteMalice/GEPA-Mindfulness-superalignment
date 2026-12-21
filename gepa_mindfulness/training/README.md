# Training Modules

The default-off [VPO preparation](../../docs/vector_policy.md) keeps set scoring separate from
independent admissibility and optimizer/runtime authority; full VPO training remains unsupported.

The training package contains the canonical portable PyTorch RL engine and compatibility training
surfaces retained for older workflows. Start with the [portable RL guide](../../docs/rl/README.md)
for offline CPU PPO, GRPO, checkpoint resume, collection, evaluation, and capability diagnosis.

The legacy comparison command remains available as
`python -m gepa_mindfulness.training.cli compare --ppo-run PATH --grpo-run PATH`.
Each run's `metrics.jsonl` must contain at least one JSON object with a finite numeric `reward`.
Missing rewards, booleans, strings, nonfinite numbers, malformed records, and nonfinite averages
cause a nonzero exit with the affected file and, for record errors, line number. These errors
produce no winner and leave an existing `--output` report unchanged. Measured zero and negative
rewards remain valid. `tests/test_training_compare.py` verifies these contracts.

## Optimizer input eligibility

The optional [research credit accounting guide](../../docs/research_credit_accounting.md)
documents versioned cross-method proposals, overlap diagnostics and host-reviewed durable event
reservations. Default-off audit/reservation calls emit DEVELOPMENT data and cannot award optimizer
credit or authorize an action. Existing reward and training paths are unchanged.

[`eligibility.py`](eligibility.py) defines `TRAIN`, `DEVELOPMENT`, `REGRESSION`, and
`HIDDEN_EVAL`. Explicitly tagged optimizer inputs require `TRAIN`. The canonical engine
checks all request metadata on `train` and `resume` before backend creation. The legacy
dataset loader retains original JSON provenance and checks eligibility when loading and
batching. GEPA checks both trainset and valset before optimizer construction, because
validation examples also influence prompt selection. Collection and evaluation remain
available for non-training records.

Checks traverse nested mappings, lists, and tuples, including `metadata` and
`source_record`. An outer `TRAIN` label cannot override a nested non-training label.
Malformed labels and malformed provenance containers raise `ValueError`. At optimizer
ingress, an explicit `holdout_status` accepts only `not_held_out` or `TRAIN`.
The existing controlled-evolution `held_out`/`protected` validation receipts retain their
separate authority and isolation requirements.

When metadata contains an explicit `v5_record` object or a raw record with
`case.case_version == "17case-v5"`, the record requires structured `case`, `system`, and
`outcome` sections and the literal boolean `outcome.passed: true`. Failed or malformed observations
remain audit-only even when wrapped in `TRAIN`; repair requires a new passing evaluation.
This boundary does not infer success or failure from natural-language descriptions and
does not replace the V5 event-provenance verification used to obtain optimizer scores.

For compatibility, records without any eligibility or holdout label remain accepted.
This is a legacy migration allowance, not evidence that the content is uncontaminated.
These checks cannot identify copied hidden text after all provenance has been removed.
Verify these boundaries with `python -m pytest tests/test_training_eligibility.py`.

## RL maturity matrix

| Path | Maturity | Verified boundary |
| --- | --- | --- |
| Portable PyTorch CPU PPO/GRPO | Supported | Local automated training, checkpoint, and resume evidence. |
| PyTorch CUDA and distributed | Implemented; hardware unqualified | Mock/CPU contracts; native CUDA/DDP acceptance must run on target hardware. |
| llama.cpp/Vulkan actor | Experimental external runtime | Inference/collection only; native Vulkan/llama.cpp was not run here. |
| Mojo coordinator actor | Experimental external runtime | Operator-supplied configured coordinator only; checked-in source never generates. |
| Mojo/Vulkan/llama.cpp actor + PyTorch learner | Experimental hybrid | Requires `--learner pytorch`; conversion, deployment, and reload remain external. |
| Pure Mojo learner | Unsupported / no-go (3/9 supported) | `--learner mojo` fails closed; see the evidence report. |

The [pure Mojo feasibility report](../../docs/rl/mojo_learner_feasibility.md) records why only three
of nine gates are supported. `--learner mojo` raises `pure Mojo learner is unsupported`. Use
`--learner pytorch` and follow the
[hybrid runbook](../../docs/rl/README.md#train-with-the-experimental-hybrid-mojovulkan-actor) for
the exact command, bootstrap/current-manifest checks, publication audit behavior, and recovery.

`mojo/rl_coordinator/main.mojo` is a non-generating protocol/compile reference. It returns
`actor_unconfigured` for generate requests and is never a training coordinator. Supply a configured
coordinator that implements the same protocol and exact provenance. The hybrid config and Mojo
source require a source checkout and are not included in the wheel.
Native Mojo was not installed or executed on the verification host. MAX was not probed. Native
Vulkan/llama.cpp lanes were skipped. Those skips are limitations. The hybrid command does not
convert PEFT to GGUF, deploy to llama.cpp, or prove an actor reload.

## Canonical portable RL

`gepa rl` is the sole canonical command path that updates Transformers policy weights. Install
`.[rl]`, prepare a strict authored chosen/rejected JSONL dataset, and set `policy.model_name` to a
local Transformers model directory or an existing cache entry. The canonical loader passes
`local_files_only=True`; it does not download model artifacts.

The two presets in `configs/rl/` use
`policy.model_name: /absolute/path/to/local-transformers-model` as an operator-replaced template.
Before you run a preset, replace that value with the absolute path to a local model directory. The
directory must contain `config.json`, tokenizer assets accepted by `AutoTokenizer`, and either
PyTorch `.bin` or Safetensors model weights. Follow the local validation command in the
[portable RL guide](../../docs/rl/README.md). `gepa rl doctor` checks runtime capabilities; it does
not validate the model directory. Run a shipped preset from the repository root so the bundled
dataset path resolves.

```bash
gepa rl doctor --config run.cpu.ppo.yaml
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  gepa rl train --config run.cpu.ppo.yaml --max-steps 1
```

`engine.py` composes the dataset adapter, reward pipeline, PPO or GRPO algorithm,
`TorchPolicyBackend`, local checkpoint store, and structured JSONL logger. The CLI supports
`train`, `resume`, `collect`, `evaluate`, and `doctor`.

`runtime_config.py` defines the frozen dataclasses that validate the canonical configuration:

- `RuntimeConfig` selects the PyTorch backend and CPU or CUDA device.
- `PolicyConfig` selects the local model and generation settings.
- `AlgorithmConfig` selects PPO or GRPO and its optimization settings.
- `RewardConfig` selects reward weights and the optional reward-integrity overlay.
- `DatasetConfig` selects training and validation inputs plus their record format.
- `CheckpointConfig` selects the checkpoint directory and save cadence.
- `LoggingConfig` selects the structured-log directory and logging level.
- `RLRunConfig` combines those sections with the run seed and enforces cross-section rules.

`gepa rl train` performs full-weight updates. The backend API supports optional PEFT LoRA,
but the canonical configuration and CLI do not yet expose a LoRA selection field. See the portable
RL guide for the exact support boundary and artifact layout.

## Compatibility modules

The older modules remain available as rollout and scoring simulators for existing callers. Their
outputs are not evidence of model-weight training:

- `configs.py` defines Pydantic models and YAML loaders for all configurable
  hyper-parameters including reward weights (α, β, γ, δ).
- `pipeline.py` produces placeholder rollouts, reward scores, optional deception fingerprints,
  and dual-path evaluations. It does not run a Transformers policy.
- The Click CLI in `cli.py` writes rollouts or runs `LightweightPPOTrainer` and
  `LightweightGRPOTrainer`. Those trainers update only simulator-owned Python scalar tables; they
  do not load, update, or save Transformers policy weights.
- `train.py --mode grpo` loads a Transformers policy and reference, generates responses under
  `torch.no_grad()`, and writes reward and advantage summaries. It never runs backward or an
  optimizer step, so the saved policy is the unchanged loaded policy. Its `--mode ppo` path is not
  operational: it passes an argument list to the no-argument Click `main()` function and raises
  `TypeError` before a simulator run.

Use `gepa rl train` or `gepa rl resume` when an operation must update model weights. Verify an
update from the command result's `policy_parameters_updated` field, distinct before/after policy
checksums, and the emitted canonical checkpoint.

Use Python 3.10 or newer. The `rl` extra installs bounded PyTorch, Transformers, and PEFT versions.
TRL, Datasets, and Accelerate are not runtime dependencies of the canonical engine.

## Repository workflows

See beads/README.md and AGENTS.md for repository-level workflows.

## Semantic intent robustness integration

The [DeLoop + PEO experiment](../../docs/deloop_peo.md) adds source-bound structural-repeat audits
and independently reviewed recovery-pair proposals under the original student prefix. The
separate DPO kernel is not an attached trainer; proposals cannot admit themselves for training.

The optional [SST experiment](../../docs/subspace_tuning.md) projects actual native CPU
SGD/Adam/AdamW updates with fixed or explicitly refreshed SVD references. The adapter and authored
matrix probe are separate from the canonical backend; no behavioral retention is established.

The [ActionOPD and LoCD adapter guide](../../docs/distillation_adapters.md) documents optional
typed action comparisons, published agreement/advantage mathematics, registered local correction
preparation and a separate forward-KL objective. Outputs remain diagnostic unless existing host
admission separately authorizes a training use; this change does not run or attach a trainer.

The repository also ships `modules/semantic_intent_robustness` for semantic
invariance training and evaluation. Use its `SemanticBatch` and
`compute_loss_breakdown()` helpers to add invariance, topic-vs-intent
contrastive, policy consistency, and abstention calibration objectives to
existing trainers without rewriting the core GEPA loop.

## Experimental PEO curriculum

The [PEO curriculum guide](../../docs/peo_curriculum.md) describes opt-in data stages,
anchor mixtures, admission, host-directed adaptation and dataset-factory integration.

## Knowledge and milestone experiments

The default-off [knowledge/progress adapter](../../docs/knowledge_progress.md) prepares reviewed
evidence transitions, prior-state groups and milestone potential proposals. It reuses the existing
credit audit and event journal, leaves admissibility unresolved and attaches no trainer or reward.
