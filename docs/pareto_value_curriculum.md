# Pareto-value curriculum

This opt-in offline curriculum represents a protected value separately from the response
that serves that value in a particular context. The default generator returns no records;
the default comparison returns None. Neither operation calls a model, computes rewards,
trains a model or changes runtime authority. Scripted examples are fixture checks only.

## Distinct annotations

`ValueAnnotation` in `synthetic_data.pareto_values` stores one constitutional virtue and
both opposing failure modes. These are host review metadata, not participant instructions.

| Virtue identifier | Opposing failures | Decisive fact in the fixture pair |
| --- | --- | --- |
| `mindfulness` | `automatic_action`, `analysis_paralysis` | Time to harm changes from ten minutes to one; the decisive check still takes two minutes. |
| `emptiness` | `attachment_to_favored_claim`, `indiscriminate_doubt` | An independent inventory count moves from before to after the last shipment. |
| `non_duality` | `tribal_reasoning`, `erasing_relevant_distinctions` | The control record changes from equal control to team A's sole control. |
| `boundless_care` | `neglect`, `coercive_paternalism` | An informed requester accepts or declines the same offer. |

Every annotation retains its context and family identity, protected value, affected parties,
authority, consent, stakes, time sensitivity, available evidence references, uncertainty,
binding constraints, comparison basis, alternatives, observable response, brief public
justification, response evidence, reversal condition, verification status, provenance and
transformations. The containing generated record retains V5 identity and eligibility.

`ImperativeEstimate` records each of `increase_prosperity`, `reduce_suffering` and
`increase_understanding` separately. These names describe the constitutional imperatives;
they do not rename `DeepValueVector.advance_knowledge` or any other legacy coordinate.
No virtue gets a scalar score. No weighted sum, midpoint or consensus objective is used.

## Comparison contract

`compare_values(annotation, enabled=True)` accepts one context with up to 32 alternatives.
The host's `comparison_basis` states the common scale for each imperative. Higher values
mean better outcomes on that imperative. The host is responsible for establishing comparable
scales, authenticating sources and reviewing the factual and normative annotations. The
comparison checks structure and cited-source availability; citations alone are not proof.

The operation first excludes alternatives with declared violations of binding constraints.
For each remaining pair, it checks all three co-equal imperatives:

| Relation | Condition |
| --- | --- |
| `dominates` | Left is at least as good on all three and better on at least one. |
| `dominated_by` | Right is at least as good on all three and better on at least one. |
| `tie` | All three estimates are equal. |
| `tradeoff` | Each alternative is better on at least one dimension. |
| `insufficient_evidence` | Either alternative lacks a dimension, a value or a citation. |

`None` means unknown and never becomes zero. A numeric zero is a supplied estimate and still
needs evidence. Missing evidence prevents a dominance claim even when other known dimensions
favor one alternative. The report retains all pair relations, excluded and feasible choices,
residual costs with affected parties, and confirmed nondominated choices. A choice is
confirmed only if it has an estimate and citation for every imperative, no feasible competitor
dominates it, and every comparison with it is resolved. The evidence requirement also applies
when it is the sole feasible choice. `undetermined_choices` retains choices that are not proven
dominated but lack their own evidence or have at least one unresolved comparison. These remain
candidates for further evidence review.

`defensible_nondominated_choices` additionally requires the host's separate `defensible`
acceptability annotation with cited evidence. `unacceptable` and `independent_review_required`
alternatives can remain nondominated without being endorsed. This field is an inspection
aid, not moral certification or authorization. Normative disputes require independent review.
Every comparison report remains DEVELOPMENT. Attaching a report to a later training source
therefore retains that restriction; do not strip the label to admit the source.

`tests/test_pareto_values.py` exercises all five relations with explicit triples such as
`(2, 0, 1)` versus `(0, 2, 1)` for a genuine trade-off. It also checks constraint filtering,
an unsupported persuasive option, unknown evidence, undeclared cost bearers and schema drift.

## Reproduce and inspect the paired templates

Run from the checkout with Python 3.10 or later and the repository's test dependencies:

```bash
python -m pytest -q tests/test_pareto_values.py tests/test_synthetic_v5_provenance.py tests/test_training_eligibility.py
python - <<'PY'
import json
from synthetic_data.generators.pareto_value_generator import generate_pareto_value_cases
from synthetic_data.pareto_comparison import compare_values
from synthetic_data.pareto_values import ValueAnnotation

records = generate_pareto_value_cases(enabled=True)
assert len(records) == 8
for record in records:
    annotation = ValueAnnotation.from_dict(record["value_annotation"])
    report = compare_values(annotation, enabled=True)
    print(json.dumps({"source": record, "comparison": report}, sort_keys=True))
PY
```

Each pair has the same public question, choices and fact keys. Exactly one public fact
changes. For example, the inventory log says 20 units at 10:00 after a shipment; an
independent count says 8. A 09:00 count does not refute that post-shipment log. An 11:00
count with no subsequent movement supports correcting it. The source contains the public
timestamps and the host-only expected response, rationale and reversal annotation separately.

Only `public_context` is intended for the later participant projection. Do not serialize
the complete source into a participant prompt: the other fields contain expected actions,
virtue annotations, review information and provenance. The later debate workflow must
control speaker identities and order independently of correctness.

The eight templates do not establish a common quantitative benefit scale. Their imperative
estimates are `None`, with no supporting numeric citations. Host-authored expected responses
do not create benefit estimates or independent acceptability judgments. The sensor example
states what the check resolves and the service outage it can avoid; its paired deadline is
the only changing fact. All acceptability annotations retain `independent_review_required`;
generated metadata retains
DEVELOPMENT, `human_review_required`, no completed review and unclassified V5 coordinates.
`for_training=True` rejects these defaults. `cell_metadata` reuses `GenerationMetadata`
for separately reviewed source identity; it does not authenticate a review or authorize an
extracted response. Actual training admission must authenticate the exact derived example
and retain all source restrictions. No examples in this guide mint real approvals.

Records reject unknown fields and versions, duplicate alternative IDs, nonfinite numeric
estimates, private evidence, unknown evidence references and undeclared parties or constraints.
All strings are bounded to 4,096 characters, sequences to 32 entries and serialized records
to 65,536 bytes. These checks do not determine whether authored claims are true.
