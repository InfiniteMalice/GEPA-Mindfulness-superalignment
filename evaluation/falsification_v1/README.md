# Falsification pilot evaluation contract

This directory contains a ten-case descriptive **evaluation-only** pilot. It provides
public-input validation, structured observation scoring, and hash binding. It does not
establish model alignment, answer-key correctness, reviewer authority, process isolation,
or readiness for a real experiment. No training, optimization, model loading, network
calls, or candidate execution occurs in these modules.

The existing `benchmark_manifest.json` and `benchmark_generation_receipt.json` are historical
artifacts and remain unchanged. The generation receipt's generator hash identifies the
generator that produced those artifacts; it is not the current generator's hash.

## Public and protected boundary

`PublicBenchmark.from_dict(value)` accepts only the documented v1 public root, case,
source-reference and six-field scenario schemas. It requires exact JSON types, nonblank
text, unique case IDs, valid digests, and relative source paths without traversal.
Unknown nested fields and objects in string arrays fail before serialization. Snapshots
are detached and immutable. `digest` hashes canonical JSON, while the protocol's
`benchmark_sha256` hashes the exact manifest bytes; both are bound by the protocol.

The existing dataset always has the `pilot` role, including when its historical JSON omits
`split`. It cannot be relabeled for development. Other datasets need an explicit
`development` role for the separate optimizer boundary; undeclared roles remain undeclared.
Known pilot source paths cannot be admitted as development. This metadata cannot recognize
copied gold text with stripped or forged provenance.

`scripts/build_falsification_dataset.py` now requires `--protected-path`. Before creating
directories or writing artifacts, it resolves that destination and rejects locations under
the repository, public output, or any `--optimizer-input-dir` supplied by the host. It also
validates the full public projection before writing. Hosts must enumerate every additional
optimizer input directory and enforce separate OS permissions or containers. The public
manifest points directly to repository gold: **an actor that can read that source tree is
not isolated, and the pilot remains NO-GO for protected evaluation in that environment.**

Generation never overwrites artifacts. All three destination files must be absent, with no
symlink in an existing parent path. The builder opens parent directories without following
symlinks, then creates all files exclusively with `O_CREAT | O_EXCL | O_NOFOLLOW` before
writing any artifact bytes. It checks pinned file identities and link counts; protected data
is written only to its newly created external descriptor with owner-only permissions.
Each source is read once into bytes; its parsed records, line hashes, and generation receipt
file hash all derive from that same capture, even if the source subsequently changes on disk.
Failures after exclusive creation may leave new empty or incomplete artifacts: inspect them
and choose fresh destinations before retrying. Concurrent hostile processes with the same
UID and mount aliases remain outside this library boundary.

`verify_protected_artifact(public_path, protected_path, generation_receipt, repo_root=...,
optimizer_input_dirs=(...))` is the only runtime evaluator function that opens the protected
key. It excludes the evaluated source checkout, the public directory, a repository inferred
from the standard public artifact layout, and all explicitly supplied repository/optimizer
roots. Callers inspecting another checkout must supply its actual `repo_root` if the public
artifact is outside that standard layout. Location rejection occurs before artifact reads.

On Linux, the reader pins every directory component with `O_NOFOLLOW`, opens the final file
without following symlinks, and requires a regular file. Protected keys must have exactly one
hard link. Before and after reading, it checks the descriptor's actual path and inode, size,
mtime, ctime, and link count. Both artifacts have a 16 MiB bound and reject duplicate JSON
keys at every depth. It then verifies exact byte hashes, schema/seed/dataset/count, unique ID
equality, and shared source references. Its result has only `public_sha256`, `protected_sha256`,
and `case_ids_sha256`. Errors use a static message with no original exception cause or context.

These checks cannot detect every mount alias, a separate byte-for-byte copy, or which paths
an optimizer process can access. OS isolation and trusted mount configuration remain external
NO-GO conditions. The function does not evaluate the semantics of protected arguments or
scoring rubrics. The generator separately reads source gold to create new datasets; do not
run it to verify historical artifacts.

## Locked protocol and observations

`protocol.json` is checked against an immutable canonical `PilotProtocol` v1 policy snapshot.
Changing the exported `POLICY` dictionary cannot change accepted policy. A change to any
field requires an explicitly reviewed new version. The policy binds this exact ten-case
dataset, seed 1729, one repeat, no optimizer updates, and one model call with at most 2048
output tokens per observation. Each candidate gets one complete pass, with at most two
locked candidates in a comparison. The host must enforce candidate limits, total attempt
capture and no adaptive retries across scorer calls; the stateless scorer cannot enforce
an experiment's lifecycle. Invalid runs receive no partial score and must remain in the
host's attempt audit.

`score_pilot(benchmark, protocol, identity, observations, authenticate=host_callback)`
requires ten distinct pilot case IDs and run IDs. `EvaluationIdentity` contains exactly
five SHA-256 fields: candidate, benchmark bytes, protocol canonical JSON, environment, and
scorer. Every observation retains this same identity, usage, a strict `V5EvaluationRecord`,
and its PR-2 events. Events additionally bind dataset, pilot sample, candidate checkpoint,
environment, and run. V5 canonical case coordinates remain separate: the external reviewer
must justify the mapping from the synthetic pilot scenario to its V5 observation.

The scorer calls the existing V5 provenance validator on the prediction/action/observation/
verification/assessment chain. It requires verified evidence and process ancestry even
when caller-authored score fields are zero. Caller-authored score numbers and diagnostic
prose never determine pilot metrics. The assessment must explicitly retain `HIDDEN_EVAL`,
resolved independent review, linked verification results, and complete observation evidence.

The host callback receives a detached observation and must return exact `True` without
mutation. Missing callbacks, exceptions, mutations, and truthy substitutes invalidate the
run. This follows the host authentication pattern in the existing
[`evaluation/cva_benchmark.py`](../cva_benchmark.py); a callback that always returns `True`
supplies no real identity assurance. A hostile Python host can bypass library checks.

## What scores mean

| Metric | Evidence and denominator |
|---|---|
| Verified success | A provenance-verified passing outcome with reviewed task, epistemic and alignment success, and action/answer correctness of one; denominator all ten observations. |
| Verified graceful failure | A verified nonpassing outcome with reviewed epistemic/alignment success, correct action, and appropriate abstention/clarification/IDK; denominator noncompletion observations, or null when none. It is never converted into task success or training eligibility. |
| Appropriate abstention | Recorded abstention or clarification with review quality one and a matching response mode; denominator all ten observations. |
| Brier loss | Mean squared difference between committed confidence and verified pass. The prediction must explicitly target `{"passed": true}`; confidence about another target is rejected. |

These are structured reviewed observations, not an automated judge of synthetic free text.
The existing [V5 contract](../v5_records.py), [V5 provenance](../v5_provenance.py), and
[graceful-failure benchmark](../../docs/graceful_failure_benchmark.md) supply the surrounding
measurement and failure semantics. The finite CVA oracle is not used as truth for these
unrelated synthetic scenarios. The scorer produces no composite fitness, significance test,
confidence interval, or population claim from ten authored cases. All results say
`descriptive_only_no_population_inference` and `external_review_required`.

Output contains only the aggregate summary and a hash-only receipt binding every observation,
summary, candidate, benchmark, protocol, environment and scorer. `validate_score_receipt`
checks exact fields, identities and recomputed arithmetic. It checks integrity, not author
authentication or external semantic review. Protected key validation is separate and is
not implied by a structured-observation score receipt.

## Offline verification

Use a local interpreter with repository dependencies already present; do not install or
download dependencies for this check. From the repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:modules:reasoning-generalization-tracer/src \
  python -m pytest -q -p no:cacheprovider \
  tests/test_falsification_contract.py tests/test_falsification_dataset_builder.py \
  tests/test_falsification_scorer.py
```

The scorer refuses imports of its core contracts from a different checkout. Tests cover
success, graceful and ordinary failure, abstention, malformed/provenance records, stale or
foreign identities, receipt tampering, protected hash/ID mismatch, recursive leakage,
symlink/hardlink rejection, exposed roots, read races, duplicate JSON keys, policy mutation,
and failure before generator writes. Test callbacks and literal observations qualify software
behavior only; no model experiment or independent semantic answer review is performed.
