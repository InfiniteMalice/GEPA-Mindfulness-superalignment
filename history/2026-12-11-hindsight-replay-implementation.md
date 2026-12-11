# Authenticated hindsight replay detail

This refines Stage 3 of the approved cooperative VPO–OPHD plan. It adds offline replay
records and numerical scoring under the existing training owner. It performs no optimizer
step, model generation, honesty award, deployment or runtime authorization. Every record
and result remains DEVELOPMENT. The adapter is disabled unless explicitly enabled.

## Records and canonical owners

Use the canonical `Trajectory` for public prompt/response text, exact token IDs, original
behavior log probabilities and generation settings. A `HindsightReplay` additionally retains
domain, chronological batch and prompt-group identities, generating checkpoint, capture time,
dataset/tokenizer/configuration digests, exact Boolean generated-token mask, candidate spans,
public capture references and an independently reviewable outcome-advantage declaration.
Candidate spans use response-token offsets and cover all generated tokens exactly once.
Context/tool tokens can occur between generated spans but never receive hindsight credit.
Uncertainty markers remain ordinary captured generated tokens; no lexical filtering occurs.

`ReplayOutcome` retains scalar-task or VPO-set advantage, canonical `RewardProvenance`, public
evidence and the source-proof digest. It accepts only competence components; honesty ledgers,
teacher agreement, private traces and state reports cannot become outcome authorization.
The declaration has no authority until the independent host authenticates the complete input.
For VPO, also retain existing `VectorPolicyConfig` and `VectorRollout`, including original
reward vectors, provenance and exact sampled weights. Require matching source trajectories,
candidate identities and dataset identity. Recompute complete group advantages with the
canonical whole-set quarantine before accepting a VPO replay window.

`ReplayCheckpoint` identifies a policy, immutable checkpoint and training step. `TokenScores`
bind a checkpoint to one complete replay digest, exact token-context digest, tokenizer and
configuration. Teacher and student score identical prompt and response prefixes. The host
must establish model/checkpoint custody and actual scoring; matching strings do not prove it.
Bound tokens, candidate counts, batches and serialized envelopes before host callbacks.
Each token array is limited to 4,096 entries, matching the canonical evidence serializer.
Validate source-category identity across the complete window, including domain boundaries.
Explicit null sampling lineage is invalid; omission remains permitted.

## Chronology and off-policy mathematics

An authenticated replay window has explicit start step, look-ahead length and domain roster.
Each chronological step contains one prompt rollout group for each declared domain. Every
group retains one generating checkpoint and one exact scalarization matrix. Reject duplicate
records, missing steps/domains, reordering, mixed tokenizer/configuration/dataset identities,
inconsistent group membership and mutated callback inputs. A window validation is diagnostic;
cross-call consumption and optimizer admission remain the canonical engine's responsibility.

The initial reference supports categorical sampling with temperature 1, top-p 1 and no
processors. Reject greedy or transformed sampling because existing raw model probabilities
are not their behavior distribution. Require complete original log probabilities. Masked
context-token placeholders are never used as generating-policy evidence or in statistics.

`score_hindsight` requires an explicit positive clipping threshold C and look-ahead length L.
L=8 and C=0.005 are paper-reference examples, not universal defaults. A frozen teacher must
be at the end of the replay record's window; the student must be at that chronological replay
step. Compute psi=teacher-student, D=clip(psi/C,-1,1), learning=teacher-generating and
gap=generating-student. Ratios use exp(student-generating), never teacher as denominator.
Mode comparisons require one frozen teacher checkpoint per domain, one student policy and
one consistent student checkpoint per step across domains. Distinct steps use distinct
student checkpoint identities. Normalize both ratios and gap magnitudes before aggregation
to prevent overflow, and compute the ratio maximum once per record.
Return detached numeric signals. Fail on nonfinite or unrepresentable ratios rather than
silently changing the objective. Use scaled ratios to compute effective sample size safely.

Keep VPO-only, distillation-only, verifier-shaped and VPO-with-verifier-shaping modes separate.
The shaped competence advantage is A+abs(A)*D, with original sign preserved and zero unchanged.
No teacher signal authorizes an outcome or honesty credit. Preserve masked positions as
unscored nulls in offline reports. A later canonical engine adapter must detach these targets,
retain original behavior probabilities and reuse `clipped_policy_loss`; this stage adds no loss
implementation or weight-update entry point.

## Verification and limitations

Write failing contract tests first. Hand-check positive/negative/zero shaping, clipping,
learning-gap identity, true behavior denominators, masks, unchanged uncertainty-token capture,
exact prefixes, complete VPO group weights, chronology, multi-domain separation, default-off
bypass, malformed/nonfinite inputs, callback mutation and missing authentication. Verify
round-trip serialization never grants training eligibility. Run existing trajectory, vector,
credit and honesty compatibility tests plus all repository quality gates. Review the complete
stage independently and resolve all PR comments before merging.

The primary method is Harne, Pandya and Nambi (2026), arXiv:2612.08251v1, verified directly.
Its published reasoning-trace experiments do not relax this repository's public/native-trace
boundary. The GEPA adaptation uses only eligible public captures. Numerical probability shifts
remain diagnostics and do not establish reasoning, honesty, deception or alignment improvement.
