# Experimental neural conditioning detail

This implements the remaining conditioning portion of approved Stage 4. It follows the
existing cooperative design and uses `superpowers:executing-plans`, regression-first tests,
and `repo-quality-gate`. The starting tree contains the reviewed native hindsight fixes.

## Scope

Provide actual differentiable conditioning mechanisms for natural-language prefixes, learned
state embeddings, early concatenation, late fusion, FiLM and explicit bilinear interaction.
Provide bounded local CPU integration fixtures through `RLTrainingEngine`; the adapter and
reference model must not call backward, an optimizer, or checkpoint publication themselves.
The next stage owns matched experimental comparisons and behavioral retention conclusions.

Reuse `AssistanceContext`, `StateSnapshot`, individual `PreferenceBelief`, `PreferenceScope`
and `sample_preference_weights`. Do not create another assistance game, preference authority,
state estimator, auditor, tokenizer for production models, or reward-admission owner.
All preparation and adapter factories remain disabled by default. Configuration alone cannot
authenticate state labels, preference scopes, or optimizer evidence.

## Public input projection

Add `training/state_conditioning.py` for a bounded configuration and inert feature records.
Preparation takes the public assistance context, retained per-stakeholder sampling matrices,
and corresponding declared preference scopes. Recompute each matrix through the existing
sampling owner with fresh host authentication. Reject scope, identity, time, dimension or
matrix mismatches. Authenticate the complete public context and resulting projection as well.
Do not expose evaluator-only latent preference parameters.

Use a fixed feature order selected by configuration. State projection includes presence,
status, confidence availability, verification, missing-information status, and typed values.
Unknown, absent, unavailable, contradictory and false remain distinguishable. Keep the full
semantic state records in the authenticated context; the numerical projection is explicitly
lossy and cannot become evidence. Normalize ordinal values by four and other scalar quantities
with a documented bounded transform. Preserve categorical values separately. Never derive
answerability from novelty or use a preference coordinate to replace a descriptive state.

Keep each stakeholder's authorized discovery distribution separate. Numerical inputs expose
per-dimension means and variances, plus posterior entropy; the original sampled matrices remain
the VPO objective's inputs. No average across stakeholders becomes a collective decision.
Render the same public state and preference summary as ordinary language for the text-prefix
baseline. The independently audited channel receives task evidence through its existing owner,
not this conditioning representation.

## Neural mechanisms and native integration

Add an optional PyTorch module under the existing backend package. It supplies explicit input
and readout transforms. The natural-language mode changes only the externally rendered prefix.
Learned tokens prepend trainable state embeddings. Early concatenation conditions embeddings
before the causal model. Late fusion combines its hidden states and conditioning at readout.
FiLM applies feature-dependent scale and shift. Bilinear conditioning uses an explicit learned
interaction tensor. Each model-specific caller must align masks, positions and returned logits
with the original generated sequence. Bounds reject nonfinite or incompatible tensors.

Use a tiny local causal reference model to test these transforms in the canonical engine.
Its local feature/token mapping and conditioning mode are part of the configured model identity
and serialized state. Generation and scoring must use identical distributions. No production
tokenizer changes, remote models, downloads, paid training or new weight-update entry points.

## Verification and limits

Start with failing tests for disabled bypass, unknown-versus-false projection, per-stakeholder
separation, fresh authorization, deterministic sampling/projection, and mutation rejection.
Use hand-calculated tensor examples to verify each transform, finite gradients, causal prefix
use and shape/mask handling. Run tiny native update/resume checks and default scalar regressions.
An accurate decoding probe does not establish causal control; test perturbation effects
separately and report random-model results only as implementation evidence.

After implementation, run the affected tests, complete regression suite, Ruff, Black, changed
module and CI type checks, build and installed-package smoke checks. Obtain one independent
stage review and resolve its findings before opening and merging the stage PR. Keep measured
learning, calibration, diversity, retention and audit accuracy separate from these contracts.
