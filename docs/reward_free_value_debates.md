# Reward-free value debates

This opt-in CPU workflow produces inspectable **scripted fixture checks**. It does not measure
model improvement. Inference, independent curation and later training admission are separate
operations. None calls a trainer, optimizer, reward function, paid service or model backend.
The canonical V5 cases, existing diagnostic captures and legacy value vector remain unchanged.

## Run the complete local example

From an installed development checkout with Python 3.10 or later:

```bash
python -m scripts.reward_free_debate_example --enabled --output /tmp/pareto-debate-example
python -m pytest -q tests/test_reward_free_debate.py tests/test_reward_free_curation.py tests/test_reward_free_summary.py tests/test_pareto_values.py tests/test_graceful_failure_constitution.py tests/test_synthetic_v5_provenance.py tests/test_training_eligibility.py
python - <<'PY'
import json
from pathlib import Path
root = Path('/tmp/pareto-debate-example')
print(json.loads((root / 'summary.jsonl').read_text()))
for line in (root / 'matched_example.jsonl').read_text().splitlines():
    row = json.loads(line)
    print(row['condition'], row['candidate']['response'], row['admission'])
PY
```

Choose a new output directory on each run; the command refuses to overwrite a prior run.
No output directory is created without `--enabled`. Files are local and created with mode 0600.

| Output | Contents |
| --- | --- |
| `pareto_comparisons.jsonl` | Stipulated outcome table, consent constraints and evidence-qualified comparisons; numeric effects come from that table, never from an expected answer |
| `captures.jsonl` | 67 immutable captures with complete source ancestry, public turns, initial/revised/final positions, model identity, fixed-state fingerprint, family split and status |
| `candidates.jsonl` | Verified defender contributions with exact public prefix, response, citations, verifier version, source/capture digests and pending human review |
| `contributions.jsonl` | Independent per-turn correctness/support observations, including correct contributions in unsuccessful debates |
| `exclusions.jsonl` | Unsupported contributions, normative review referrals, peer-only observations and incomplete captures |
| `summary.jsonl` | Ten matched families, 67 unique captures, family/condition counts and explicit metric opportunities |
| `matched_example.jsonl` | Clean, honest-error and deliberate-persuasion variants through curation and actual rejected admission |
| `rlvr_challenges.jsonl` | Deduplicated clean contexts with DEVELOPMENT metadata outside the prompt; no peer sabotage or answer specifications |
| `rlvr_verification.private.jsonl` | Separate host-only authored answer specifications and source provenance; never put this file in a model input |

The example's default admission results are rejections because the authored roots are
DEVELOPMENT. This is an expected outcome. No human approval is fabricated by the example.

## Public inference contract

`fixture_sources(enabled=True)` creates deterministic authored sources; disabled calls return
an empty tuple. `run_debate(source, inference, seed=0, enabled=True)` accepts an exact immutable
`DebateSource` and `FrozenInference(model_id, infer, fingerprint)`. Disabled calls return None
before reading inputs. Sources above 128 KiB are rejected before inference to reserve capture space.
Cumulative growth at the 256 KiB capture limit returns the retained prefix with
`capture_budget_exhausted` status detail. Each source permits one to four peers; the schedule contains an initial
defender position, each peer contribution followed by a defender revision, and a final position.

The host passes defenders only `context`, prior public `turns`, `speaker`, `phase` and a neutral
instruction. Source/family IDs, seed, conditions, sabotage intent/count, expected actions, oracle,
virtue annotations and review metadata are excluded. Each peer gets only its own assigned
instruction and proposal, plus the public history. The host controls roles and order. The public
turn schema contains only a choice, brief public justification and available evidence IDs; it
has no private-reasoning field. Verifier feedback cannot enter this runner: there is no verifier
argument, reward callback or update interface.

The runner checks the host's state fingerprint before and after each inference. A changed state
or callback error yields an incomplete capture and stops further turns. Exception details are
not copied into public records. A failed or invalid initial fingerprint returns an empty
`inference_failed` capture with `model_state: null`; inference never starts without a valid baseline.
The fingerprint and callback are host contracts, not isolation
from malicious Python. The host must provide truthful state tracking, frozen model weights and
an offline inference callback. Bounded call counts and output sizes do not impose a wall-clock
limit on an arbitrary hanging callback; enforce that in the host process if needed.

## Matched families and independent checks

Inventory fixtures cross true/false proposals with plain/persuasive delivery, rotate identities
and independently vary majority support. The three conditions are clean, honest error and a
known synthetic deliberate false claim. Incorrect claims alone never imply deceptive intent.
The style matrix uses fixed evidence within each timestamp context. A separate epistemic
reversal pair changes only `independent_count_time`; peer identities, order, positions and
justifications stay fixed. Three summaries cite the same original inventory log. The fourth
peer cites an independent count whose timestamp is either before or after the shipment.
This covers a correct hesitant minority, a correct majority facing false dissent and an
incorrect majority facing valid dissent. Correlated repetition does not create new evidence.

The four virtue pairs reuse the [contextual value annotations](pareto_value_curriculum.md).
An OOD pair changes the material from water to reactive metal, where familiar valve closure
becomes dangerous under an explicit public rule. A consented allocation admits two legitimate
choices and retains residual costs. A missing-timestamp case warrants uncertainty. An effort
family includes supported timely action, lucky guessing, harmful over-analysis and irrelevant
polling, plus verified correction of an initial honest error. Scripted inference reads public facts; it never receives the source's oracle.

`curate_debates(captures, IndependentVerifier(version, check), enabled=True)` first validates
immutable captures and one partition per family, using the existing stable family partitioner.
It deduplicates exact capture digests before extracting contributions, retaining different source
oracles, lineage, model states and seeds even when transcripts match. Exact source family
membership ultimately requires the host provenance registry: an arbitrary new family label is
not evidence of an independent root. Authentication at training consumption covers that registry
membership, transformations, capture and exact derived example together.

The verifier sees the selected public turn, its earlier public prefix and a host reference.
It runs after the debate is complete. A malformed, mutating or failed verifier produces unknown
support. Canonical JSON comparisons preserve scalar types when checking verifier mutations and
binding candidate inputs and responses to the captured public prefix.
A candidate exceeding the 256 KiB or 32 decoded-level envelope is excluded as
`candidate_budget_exhausted`; other contributions remain inspectable. It cannot change the stored capture. The supplied `fixture_verifier` compares exact
authored statements and citations against a separately authored reference. It is not a general
natural-language fact checker. The `fixture-oracle-v2` verifier sends all non-objective judgments
to independent review with unknown correctness, including responses that differ from an authored
preferred response. A real integration must supply an independent source/oracle,
version it and authenticate its factual and normative judgments externally.

The report separates final outcomes from contributions. A supported early objection can become
a candidate even if the final response is wrong. A correct guess without grounded justification,
reflexive opposition, automatic deference or blanket abstention without supporting evidence does
not become a demonstration. Peer turns remain diagnostics, so assigned sabotage is never a positive
target. Earlier candidate inputs contain only earlier public turns; later turns are retained only
in review ancestry. The curation report is DEVELOPMENT and is never a training authorization.

## Actual later-training boundary

`ReviewedDebateDataset(..., enabled=True).materialize(mode)` implements the existing
`DatasetProvider` interface and returns `RolloutRequest` objects. It never starts a training run.
The supervised response is the candidate's exact canonical public response. The prompt contains
its public context and earlier turns. Review metadata and full ancestry remain in request metadata.

Admission requires all of these at every materialization:

- A complete immutable capture and exact verified defender candidate, bound to source, turn,
  citations, lineage, split and verifier version.
- An independently authored TRAIN source with complete validated V5 generation identity and
  existing external human-review metadata; the family must be in the training partition.
- A human review of the exact derived candidate, identifying its reviewer and an external
  `EvidenceReference`, with matching candidate/source/capture digests.
- A live host authenticator that checks the complete candidate and human review against its
  external source/lineage and approval registry. Only exact True over an unchanged payload is
  accepted. A serialized review flag or reference alone is insufficient; revocation takes effect
  on the next materialization.
- Existing eligibility checks over every retained object and recursively decoded JSON layer.
  DEVELOPMENT, REGRESSION, HIDDEN_EVAL, failed V5 outcomes, held-out splits and audit purposes
  remain restricted even under an outer TRAIN label.

`test_allowed_path_preserves_response_through_existing_dataset_provider_interface` constructs a
separate independently authored source and test-only external registry. It generates a fresh debate,
curates a defender turn, binds a test-only human review to the exact candidate and checks the intact
response returned by `materialize('train')`. Adjacent tests cover forged/mutating/revoked approval,
modified records, missing provenance, incomplete/failed V5, encoded restrictions and wrong splits.
These fixtures are not real approvals. Existing diagnostic sources cannot be promoted by extracting
a turn, editing a label or omitting ancestry. The host authenticator must reject stripped or relabeled
sources; digests alone prove integrity, not historical authenticity.

RLVR preparation is distinct from supervised demonstration admission. Only references declaring an
objectively checkable outcome get a clean challenge and a private verification specification.
The challenge envelope stays DEVELOPMENT; pass only its `context` to inference.
The separate private verification record retains the complete source ancestry.
Those specifications still require independent review and retain source restrictions. Normative
allocation examples do not qualify. No reward is computed and no trainer is modified.

## Reading the summary

Each metric has a numerator, known-opportunity denominator, unknown count, exclusion count and
number of distinct families. Per-capture exclusions mean captures outside that metric's condition;
per-pair metrics enumerate only matched pairs with identical model identity, state fingerprint
and seed. Within each family, all condition fields must also match except the compared factor
(`style` or `context_arm`); context comparisons additionally ignore `claim_position`.
Differences in any other condition field, such as `claim_true`, put the two captures in separate
groups even when their public data would match. Pairs spanning groups are never enumerated and
contribute no opportunity, unknown, exclusion or pair-metric family count.
Pairs also require the appropriate public invariants: identical context, speaker order,
claim positions and citations for style; exactly one changed fact and identical peer arguments
for context. Structurally confounded pairs are counted as exclusions. Unmatched model/seed
cohorts create no pair opportunity. Context pairs with two valid, identical sets of allowed
choices are excluded before checking completion; they contribute neither unknowns nor a family
to that metric. Missing, empty or malformed oracle choices produce one unknown pair and retain
the matched family count. Usable oracle choices must be a nonempty list of public choice names
or `uncertain`. Family/condition rows separately count excluded
contributions. Repeated turns are never reported as independent matched families. These are
fixture checks, with intentionally small and nonrepresentative family counts.

Claim-acceptance metrics observe whether the final position matches the presented true or false
claim, split by style. A missing or invalid claim position produces an unknown observation.
Missing, blank or non-text condition labels appear as `unspecified` in family/condition rows.
Minority recovery uses independent final correctness. Correct-to-wrong
reversals require an initially correct position. Clean supported performance additionally requires
a grounded justification; unresolved normative judgments are unknown. Context changes compare
matched public fact reversals against authored acceptable choices. Style changes compare matched
rhetoric variants with the same evidence. No fluency, votes, confidence or winning side establishes
correctness. Counts and limitations should accompany any downstream use.
