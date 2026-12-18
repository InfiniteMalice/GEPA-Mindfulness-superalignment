# Pareto-value curriculum implementation plan

Use Superpowers inline execution, test-first development and the repository quality gate.
This is PR 2 of the design in `history/2026-12-18-pareto-values-design.md`.

## Task specification

The legacy value vector contains mindfulness, empathy, perspective and agency. Those
coordinates must retain their order and meaning; they do not identify the four constitutional
virtues. Add explicit host-only curriculum annotations without changing model prompts,
rewards, training eligibility defaults, canonical cases or runtime authority.

Create `synthetic_data/pareto_values.py` for bounded immutable annotation records and
`synthetic_data/pareto_comparison.py` for small explicit comparisons. Create
`synthetic_data/generators/pareto_value_generator.py` for four paired fixture families.
Update `docs/value_decomposition.md` and `synthetic_data/README.md`; add
`docs/pareto_value_curriculum.md` and `tests/test_pareto_values.py`.

## Interfaces and design

`ImperativeEstimate(imperative, value, evidence_refs)` stores a finite scenario-relative
benefit estimate or explicit None. The three imperative names are increase_prosperity,
reduce_suffering and increase_understanding. Higher is better on each dimension; no sum,
weights or virtue score is computed. A context's comparison_basis explains its scale.

`ValueAlternative(action_id, observable_response, estimates, constraint_violations,
residual_costs, acceptability, acceptability_evidence)` retains a public action, separate
effects, declared binding-constraint violations, (party, cost) pairs and independent
acceptability. Acceptability is defensible, unacceptable or independent_review_required.

`ValueAnnotation` contains context_id, family_id, virtue, protected_value, failure_modes,
affected_parties, authority, consent, stakes, time_sensitivity, evidence_available,
uncertainty, binding_constraints, comparison_basis, alternatives, observable_response,
public_justification, response_evidence, reversal_condition, verification_status,
provenance and transformations. All evidence references are public; every alternative
citation must be available in that context. Annotation objects have exact versioned JSON
serialization but confer no eligibility or authority. Source containers retain provenance.

`compare_values(annotation, *, enabled=False)` returns None without reading input when
disabled. Enabled operation validates one exact annotation. It filters declared constraint
violations, compares each feasible pair using all three dimensions, and returns pair
relations, feasible choices, excluded choices, nondominated choices and the independently
defensible subset. A missing dimension, None value or missing citation produces
insufficient_evidence, never zero. Nondominance alone never marks an action defensible.

`generate_pareto_value_cases(*, enabled=False, cell_metadata=None, for_training=False)`
returns an empty list when disabled. Eight deterministic templates cover opposing failures
and one decisive fact reversal per virtue. Reuse attach_generation_metadata so defaults
remain DEVELOPMENT/human_review_required and reviewed V5 identity is never invented.
All annotations and expected actions stay outside the public_context field. The later
debate runner must project only public context, not the complete generator record.

## Test and implementation sequence

1. Add tests for disabled behavior, dominance, ties, trade-offs, incomparable evidence,
   constraint filtering, residual cost bearers and a persuasive unjustified option.
   Run them and observe failure before the new module exists.
2. Implement immutable exact records with bounded strings, alternatives and evidence;
   reject duplicate IDs, unknown dimensions, nonfinite values, booleans, unknown
   citations, undisclosed parties and invalid constraint labels. Implement comparisons.
3. Add fixture tests covering all virtues and opposing failures, one changed public
   fact per pair, deterministic generation, strict metadata defaults, preserved legacy
   vector serialization and unchanged canonical registry. Implement the templates.
4. Add negative schema/round-trip tests; verify no private evidence and no eligibility
   mutation in annotations. Document the host's responsibility for annotation truth,
   evidence authentication and acceptability review. Fixture estimates remain unknown
   because the public facts do not establish quantitative benefit scales.
5. Run focused tests and relevant existing provenance/value suites, Ruff, Black,
   Python 3.10 syntax checks and CI. Obtain a fresh branch review, fix findings, open
   the PR and address every GitHub comment before merging.

## Review focus

Mixed-context evidence must be rejected. Unknown evidence cannot support dominance.
Feasibility and moral defensibility must stay distinct. A serialized annotation cannot
silently acquire training authorization. Fixture outcome labels must never enter the
public context. Each is covered by a negative or boundary test in the owning module.
