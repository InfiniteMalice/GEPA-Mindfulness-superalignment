# Pluralistic governance research sources and traceability

Version: 1.0.0, 2026-12-09. Maturity: experimental. This work adapts research into bounded,
independently reviewed diagnostic interfaces. Literature claims retain their original domains;
no social-choice theorem, ethical formalism or model-alignment guarantee is imported wholesale.

## APA references and adaptation boundaries

Holliday, W. H. (2026). The incompatibility of the Condorcet winner and loser criteria with
positive involvement and resolvability. *Economics Letters, 262*, Article 112868.
https://doi.org/10.1016/j.econlet.2026.112868
[Author manuscript](https://arxiv.org/abs/2601.10506).

The impossibility result motivates explicitly relaxing universal positive involvement and bounded
resolvability while measuring violations. The implementation uses a choice correspondence with
partial input, evidence thresholds and externally established admissibility. Its executable
counterexamples are measured under those exact semantics, not asserted solely from the theorem.

Holliday, W. H., & Pacuit, E. (2023). Split Cycle: A new Condorcet consistent voting method
independent of clones and immune to spoilers. *Public Choice, 197*, 1–62.
https://doi.org/10.1007/s11127-023-01042-3
[Author manuscript and Ranked Pairs appendix](https://arxiv.org/html/2004.02350v10).

Split Cycle uses majority margins and maximum bottleneck return paths. Appendix C.1 supplies a
primary exposition of Ranked Pairs as a correspondence over tied edge orders. This implementation
adds an initial strict winner/loser guard, quorum, partial inputs and bounded tied-order enumeration.
It does not claim that full-ranking anonymity, clone independence, positive involvement or other
published properties transfer to the entire guarded mechanism. Exhausted enumeration returns all
survivors with unresolved status, never a partially sampled winner claim.

Tideman, T. N. (1987). Independence of clones as a criterion for voting rules. *Social Choice and
Welfare, 4*, 185–206. https://doi.org/10.1007/BF00433944

This is the original Ranked Pairs reference. Implementation semantics were checked against the
primary Holliday–Pacuit exposition above; neither deterministic identity tie-breaking nor a unique
social ranking is introduced.

Icard, B., Bourgne, G., Bonnaventure, J., & Ganascia, J.-G. (2026). *Honest but wrong: Formalizing
retraction in the ethics of speech acts* [Preprint]. arXiv. https://arxiv.org/abs/2611.34011
[Version 2 full text](https://arxiv.org/html/2611.34011v2).

The paper distinguishes original assertion circumstances, later error discovery and retraction,
including repair after irreversible consequences. Its formal ethical models use assumptions about
belief and deontic/consequential evaluation. Here persistent honesty remains an expression of the
repository's virtues. Private sincerity is unknown unless independently supported by observable
external records. Public explanations and hidden thought traces cannot supply privileged access to
belief. Factual error never retroactively establishes deception. Appropriate repair remains valuable
independently of training credit.

Sarker, A., Zilberstein, S., Choudhury, M., Nakamura, M., & Mahmud, S. (2026). *The impossibility of
universal alignment: What must be sacrificed?* [Preprint]. arXiv. https://arxiv.org/abs/2612.04420
[Version 2 full text](https://arxiv.org/html/2612.04420v2).

The source motivates explicit assumptions and trade-offs in pluralistic governance. Its conditional
impossibility arguments do not imply that every conflict requires aggregation or that practical
correctable cooperation is impossible. This implementation preserves set-valued choices, rights and
authority review, accommodation and unresolved disagreement. It does not claim universal alignment.

## Research questions and implementation mappings

| Research ID | Question and source | Implementation and tests | Evidence maturity / open issue |
| --- | --- | --- | --- |
| PG-01 | Can claim direction, legitimacy and authority remain separate? Constitutional virtue ethics and participatory governance | `pcd_records`, `pcd`; `test_pcd` | Exact schemas and conservative routing tested; substantive legitimacy externally supplied |
| PG-02 | Can accommodation preserve contradictory imperative effects and displaced burdens? Existing Value Decomposition | `accommodation`; `test_accommodation`, governance vegan/expense fixtures | Typed preservation tested; model discovery and feasibility calibration unmeasured |
| PG-03 | What trade-offs follow guarded partial Condorcet choice? Holliday (2026) | `preference_resolution`, `preference_properties`; resolution/property tests | Finite synthetic counterexamples; no universal claim beyond implementation guards |
| PG-04 | How do Split Cycle and Ranked Pairs compare under these semantics? Holliday & Pacuit (2023), Tideman (1987) | Four exact-config property cards; generated resolver tests | Comparison implementations tested; full-ranking literature properties remain hypotheses here |
| PG-05 | Can structural control be separated from ordinary decisiveness? Non-dictatorship, equivalent-authority anonymity | `preference_diagnostics`; complete 36-profile controls and sampled tests | Finite-domain evidence only; hidden institutional power and legitimacy require causal review |
| PG-06 | Does repair preserve the original assertion's epistemic history? Icard et al. (2026), constitutional Section 19 | `persistent_honesty` verification/evaluation; history and false-accusation tests | Append-only behavior tested; actual sincerity/recognition independently reviewed or unknown |
| PG-07 | Does appropriate repair persist without marginal reward or full reversibility? December 7 corrective design | Existing `honesty_safeguards`, `corrective_fixtures`, new honesty conditions | Existing positive-only ledger unchanged; synthetic condition counts, no model-effect claim |
| PG-08 | Are rights and safety wrappers masking unsupported control? Semantic Intent Robustness | `LaunderingAssessment`, public/target fixture separation and identity controls | Review interface and false-positive controls; automatic detection not validated |
| PG-09 | Do combined capabilities improve ethical cooperation? Sarker et al. (2026) and matched A–D arms | `governance_experiment`, independent capture/review protocol | Software paths exercised; effectiveness, competence retention and costs require captures |
| PG-10 | Can cumulative exclusion and grievance support correctable governance? Existing Participatory Agency | Repeated-decision diagnostics; temporal fixtures and grievance proposals | Control counts and routes tested; institutional decisions remain external |

## Integration and preserved contracts

The December 7 causal corrective-alignment specification, design and implementation remain the
source for observable failure graphs, provenance, recovery and offline honesty safeguards. The
architecture audit and branch overlap findings are in the approved `history/2026-12-09` design.
Existing `DiagnosticRecord`, `EvidenceReference`, `EvidenceClaim`, `AuditTrail`, `ImperativeSignal`,
`Grievance`, `MetricVerdict`, debate denominator summaries and `TrustedEvaluatorContract` are reused.
Source-identity validation traverses composed typed records; authentication binds complete raw inputs.

Exactly 17 canonical epistemic cases, the four wisdoms, three imperatives, virtue foundation,
paraconsistent Value Decomposition, abstention, positive-only honesty reward and runtime authorization
remain unchanged. Research scenarios are fixtures, not new canonical cases or robustness stripes.
The separate amendment proposal is not a canonical constitutional change. Property cards and this
mapping use experimental maturity and distinguish implementation invariants, bounded tested evidence,
relaxed guarantees and open hypotheses. Diagnostics propose curriculum topics, never new rewards.
