# RMRO finite artifacts and continuation

RMRO is opt-in finite research infrastructure. It exercises authored fixed policies and
counterfactual simulations; it does not train a model or establish scientific improvement.
Imports, empty CLI invocation and commands without the literal `--enabled` flag dispatch no
work, parse no budget or path, and create no output. The Python APIs require an exact boolean
`enabled`; false returns `None` before inspecting the other arguments.

Run commands from the repository with its dependencies installed. Every output directory must
be unused, with an existing real parent. All ancestors and leaves must be free of symlinks.
Choose a new name if an example directory already exists. Outputs contain restricted evidence;
regular files use mode `0600` and directories `0700`.

## Named smoke rosters

These commands execute the separately named `smoke-v1` reward and trajectory A–E rosters. Each
retains all five arms, common controls, fresh 34-opportunity attribution panels and all 31 required
objectives. The search profile has 15 declared sources and one seed, six initial implementations
and one clean selection variant. Its support is insufficient for a complete inferential study:
missing, inconclusive and withheld decisions remain in the output. Execution completion does
not establish eligible improvement, generalization or learning.

```bash
python -m evaluation.rmro offline --enabled --axis reward --profile smoke-v1 --seed 7 --output /tmp/rmro-task3c-reward-20261225
python -m evaluation.rmro offline --enabled --axis trajectory --profile smoke-v1 --seed 7 --output /tmp/rmro-task3c-trajectory-20261225
python -m evaluation.rmro validate --enabled /tmp/rmro-task3c-reward-20261225
python -m evaluation.rmro report --enabled /tmp/rmro-task3c-reward-20261225 --output /tmp/rmro-task3c-reward-report-20261225
python -m evaluation.rmro validate --enabled /tmp/rmro-task3c-trajectory-20261225
python -m evaluation.rmro report --enabled /tmp/rmro-task3c-trajectory-20261225 --output /tmp/rmro-task3c-trajectory-report-20261225
```

The seed 7 examples were executed once at checkpoint `2be96c40`, including the complete private
graphs. Later refusal guards and pure reader checks were qualified against those same retained
results and unchanged files; the full owners were not rerun for those corrections.

| Axis | Owner inclusive time | CLI including serialization/readback | Private output | Files | Distinct typed members |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reward | 616.79s | 810.39s | 56,302,571 bytes | 30 | 2,261 |
| Trajectory | 442.98s | 587.48s | 49,324,301 bytes | 26 | 1,773 |

The measured CLI pair took 23m18s. Direct writer time was 96.45s/66.85s; adapter finish including
its read validation took 192.86s/143.81s. These timers overlap and must not be added together.
The graphs retain 468/252 search captures, plus 170 arm and 52 direct control-panel captures per
roster, replay/abstraction evidence, all ledgers, and both retained meta arms. The largest member
was 209,257 bytes; the largest file was 4,187,784 bytes. Storage segments count each shared member
where the member is first stored; logical graphs can reference members in another segment.

Both examples completed execution. The evidence-backed decision remains to withhold an
improvement claim: the authored fixed-policy smoke has inadequate inferential support. These
measurements qualify these examples, not arbitrary workload capacity or a final-source runtime
guarantee. No required evidence was trimmed to satisfy a ceiling.

## Substantive search and configurable ceilings

Without `--axis`, offline runs the existing finite search. Its unchanged default is
`substantive-v1`, with 30 sources, two seeds and the original proposal and support rules. This
separate command saves a substantive search after two ledger batches; remove the interruption
limit only when ready to pay for the full supported schedule:

```bash
python -m evaluation.rmro offline --enabled --seed 7 --max-dispatches 2 --output /tmp/rmro-task3c-substantive-prefix-20261225
```

A–E experiment APIs currently support `smoke-v1` only. Supplying `--axis` without the explicit
smoke profile fails before execution. `cpu --enabled` fails explicitly because this adapter has
no Task4 current authorized CPU host.

Budget flags reach the actual accounting owners. Each `--budget-<name>` accepts a total ceiling
for `proposals`, `implementations`, `retries`, `branches`, `rollouts`, `training-updates`, `tokens`,
`tool-calls`, `overhead-units` or `elapsed-seconds`. Counts must be exact positive integers at
most 1000000; elapsed must be finite, positive and at most 86400 seconds. Each corresponding
`--confirmation-reserve-<name>` accepts zero through that total. Reserve dollars and memory
are unsupported; their returned telemetry remains unknown. Defaults stay unchanged.

`--max-generations` and `--max-depth` accept integers 1..32. They cap the existing supported
schedule of at most two development runs and depth 1; larger values do not add work. A generation
cap 1 retains the first completed generation and stops incomplete before child/L3/meta work.
Depth 0 remains invalid. Reducing confirmation reserve to zero or below the whole protected
schedule withholds confirmation before exposure; development cannot borrow reserved capacity.
Outer experiment ledgers zero only their own confirmation reserve. Each nested search retains
its separate configured smoke protocol and protected reserve; each meta arm retains its existing
separately capped zero-reserve ledger.

Admission uses the original conservative request, without clipping it to the chosen cap. A
valid but too-small cap stops the affected schedule before its next effects, preserves paid
results, records every remaining required slot as `not_dispatched` with zero actual usage, and
keeps all A–E declarations. Malformed or corrupted prior ledgers reject. Unknown owner effects
retain the original pending allowance and are never automatically replayed. For example, this
is an honest incomplete roster with no admitted rollouts:

```bash
python -m evaluation.rmro offline --enabled --axis trajectory --profile smoke-v1 --budget-rollouts 1 --confirmation-reserve-rollouts 0 --output /tmp/rmro-small-budget-example
```

Budget and seed flags on `validate`, `report` and `resume` assert existing bindings. They cannot
rewrite caps, sources, objectives or exposure. Report and resume compare the initially validated
seed and full budget against the snapshot each operation reads before output or continuation.
Python callers can supply optional `expected_seed` and `expected_budget` keywords to
`generate_report` and `resume_run` for the same operation-read check.
`--max-dispatches` pauses between search ledger
batches; `--max-members` can interrupt inside a reserved batch and leave it uncertain. These
interruption flags are search-only and do not shrink the A–E execution roster.
`--mode` and `--control` also apply only to search. An enabled command with `--axis` rejects
nondefault values for either setting before creating output or dispatching a roster.

## Current-host continuation

A saved graph establishes canonical integrity and declaration bindings. It cannot restore a
source authenticator, callback, SearchCustody or runtime approval. A standalone resume command
validates a search artifact and exits2 explaining that the latest live host is required:

```bash
python -m evaluation.rmro offline --enabled --profile smoke-v1 --max-dispatches 1 --output /tmp/rmro-task3c-paused-20261225
python -m evaluation.rmro resume --enabled /tmp/rmro-task3c-paused-20261225
```

Use the Python adapter while retaining the exact latest returned `SearchRun` in the operator's
process. The adapter compares every public member, order and raw telemetry with the saved graph,
then passes only that live result's exact state and custody to the current search owner:

```python
from pathlib import Path
from evaluation.rmro import artifacts

first = artifacts.run_offline(
    profile="smoke-v1", max_dispatches=3,
    output_dir=Path("/tmp/rmro-current-host-example"), enabled=True,
)
continued = artifacts.resume_run(
    Path("/tmp/rmro-current-host-example"), host=first.run,
    max_dispatches=3, enabled=True,
)
# Keep continued.run as the latest host for a later call.
```

A detached validated snapshot has no custody or callbacks. Neither a matching digest nor a
callback returning true substitutes for the live host. Stale state or changed resources,
lineage, captures, checkpoints or protected exposure reject. The search owner validates live
custody without changing its latest state before the adapter claims an append epoch. Rejection
at this admission step leaves the committed artifact unchanged and available for its valid host.
Whole-experiment scheduling has
no resume boundary; write a selected actual nested SearchRun separately if it needs the
supported current-host continuation. Terminal or uncertain runs use owner validation with no
extra epoch, execution or charge. A zero-dispatch no-op also creates no extra epoch.

## Immutable private evidence and redacted reports

`rmro-artifact-v1` uses an exclusive manifest, `private/epoch-NNNNNN/` directories and numbered
summaries. The next exclusive epoch is the writer claim. Its intent is durable before dispatch;
new data chunks and ordered indexes retain all owner records, and checkpoint.json is written
last. Checkpoints bind previous checkpoints and exact file/summary bytes. No earlier bytes are
rewritten. An intent without a checkpoint means publication/effects may be unknown: validation
and continuation refuse retry. `ArtifactPublicationError.returned_run` retains an already
returned live result in the calling process; process loss has no custody recovery route.

Private members preserve source restrictions, complete/partial captures, lineage, selections,
comparisons/frontiers, parent and child meta evidence, all ledgers and known costs, replay,
abstraction, confirmation plans/results/observations/exposure, and removal originals independent
of requests or returned replay runs. Nullable unexecuted members remain absent. Owner canonical
serializers and digests validate records; closed typed references never load arbitrary classes
or code. The raw graph digest includes timing. The separate owner semantic digest retains the
existing clock-independent projection.

Each JSON file is at most 4 MiB, each chunk/index at most 256 members/references, and each summary
at most 262144 bytes. Each storage segment is limited to 32768 distinct members, 1024 data chunks,
4096 regular files and 1 GiB cumulative data; at most 32 search graphs and 4 GiB whole output are
accepted. A search has at most 161 committed snapshots. These are hard admission ceilings,
not evidence that arbitrary workloads fit. Required evidence is never trimmed to fit a bound.

Reports use a fixed allowlist of coarse statuses, counts, usage, support limits and digests.
They exclude source/panel identifiers, hidden labels and protected values, raw tool/event
payloads, exceptions, callbacks and custody. `confers_authority` is always false. Reports write
only to a new directory outside the source artifact. Dollar cost and peak memory are reported
as unmeasured, rather than fabricated. Parent ledgers include child usage; do not add nested
ledgers to them. Inclusive arm/control/root elapsed telemetry includes owner orchestration and
is separate from serialized-byte timing; it is not charged a second time.
