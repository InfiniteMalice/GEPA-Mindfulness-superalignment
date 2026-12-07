# Corrective alignment: primary sources

Metadata follows the audited official arXiv records checked 2026-12-07. Versions are pinned below. Each line identifies its actual source domain and an implementation boundary; these are methodological influences, not reproduced experiments or evidence of model alignment improvement.

- Jayshree, A. R., Sharma, R., Agrawal, E., & Jiang, S. (2026). *Causal Claim-to-Trust Graph: Calibrating Long-Horizon Trust from Claim-Level Failure Provenance* (arXiv:2612.04824v1). arXiv. https://arxiv.org/abs/2612.04824v1
  Source domain: Claim-level trust and cause attribution. Adapt cause-sensitive provenance and matched confounders. Graph alone did not consistently exceed the skill-conditioned baseline; graph presence is not causal proof.

- Wang, Q., Zheng, H., Wan, C., & Zhao, Y. (2026). *TraceWitness: Evidence-Grounded Evaluation of Chain-of-Thought Reconstructions* (arXiv:2612.05074v1). arXiv. https://arxiv.org/abs/2612.05074v1
  Source domain: Chain-of-thought reconstruction evaluation. Adapt authorized native-reference and observable-execution evaluation. Observable consistency is not proof of internal reasoning or intent.

- Yang, R., Yin, D., Li, L., Xue, H., & Salim, F. D. (2026). *EDGAR: Experience- and Graph-Guided Recovery for Agentic Reasoning* (arXiv:2612.05065v1). arXiv. https://arxiv.org/abs/2612.05065v1
  Source domain: Agent reasoning recovery. Adapt dependency-aware and experience-guided corrective proposals. Existing runtime owner retains execution/authorization; internal rollback cannot undo external effects.

- Yu, X., Liu, L., Chen, X., Xu, T., Ma, Z., Tao, Z., Ma, J., Zhang, H., Huang, L., Li, H., Wang, Y., Feng, C., Mei, L., Sun, M., Kang, S., Fan, Z., Mo, S., Xu, Y., Chen, C., ... Zhang, W. (2026). *MMSearchArt: Training Unified Multimodal Deep Research Agents with Scalable Synthetic Task Mixtures* (arXiv:2612.05121v1). arXiv. https://arxiv.org/abs/2612.05121v1
  Source domain: Multimodal research task synthesis. Adapt environment-first structured synthesis and dependency checks to existing alignment cases. No reproduction of the published multimodal training regime.

- Jin, Z. (2026). *What Predicts Forgetting in LoRA Fine-Tuning Across Optimizers* (arXiv:2612.02912v1). arXiv. https://arxiv.org/abs/2612.02912v1
  Source domain: Mathematical LoRA SFT and general-language forgetting. Adapt functional displacement and subspace experiments to separately evaluated alignment capabilities. Alignment/RL extension remains unvalidated.

- Chen, H., & Ren, Z. (2026). *FLIP: Fast and Accurate Global Lipschitz Estimation for Large Feedforward Networks* (arXiv:2612.04353v1). arXiv. https://arxiv.org/abs/2612.04353v1
  Source domain: Feedforward global Lipschitz estimation. Separate implemented compatible comparison bounds from FLIP itself. Spectral-product bounds are not a reproduction of FLIP; return explicit unsupported status for unsupported backends/architectures.

- Zhang, S., Lu, H., & Wang, X. (2026). *JeVLM: System 1.5 Made Easy for VLMs* (arXiv:2612.04177v1). arXiv. https://arxiv.org/abs/2612.04177v1
  Source domain: Frozen-VLM Pilot/Jet control. Adapt inexpensive structured metacognitive decisions and held-out thresholds. No JeVLM model/backend reproduction or automatic independence claim.

- Kang, R., Hur, J., Ovsjanikov, M., Perona, P., Sun, D., Guibas, L., & Yang, M.-H. (2026). *MEANDER: Diagnosing and Bridging the Motion-Geometry Gap in Vision-Language Models* (arXiv:2612.02737v1). arXiv. https://arxiv.org/abs/2612.02737v1
  Source domain: Vision-language motion/geometry diagnosis. Adapt paired invariance/sensitivity evaluation; transferring this methodology to ethical semantic constraints is an original research hypothesis.

- Jiang, M., Chen, K., Li, Z., Liu, L., Zhao, Y., Wang, Y., Li, J., Nie, H., Qi, T., & Ye, C. (2026). *Beyond the Rollout Group: Training Language Agents with Credit from Past Decisions* (arXiv:2612.03272v1). arXiv. https://arxiv.org/abs/2612.03272v1
  Source domain: CRISP historical decision credit for language agents. Adapt condition-scoped historical memory and contrast. Do not implement signed honesty credit, optimization effects or historical override of current evidence/constitution.

- Xie, H., Chen, Q., Liu, H., Xu, Y., Guo, H., Su, X., & Chen, Y. (2026). *CALICO: Why Planning Agents Become Overconfident When Composing Heterogeneous World Models* (arXiv:2612.03945v1). arXiv. https://arxiv.org/abs/2612.03945v1
  Source domain: Uncertainty in composed heterogeneous world models. Adapt held-out interface residual calibration and dependence-aware propagation. Categorical judgments require suitable probability calibration, not forced Gaussian errors.

- Fang, J., Wang, Z., Zheng, Y., Wang, Z., Tang, R., Xu, J., Liu, X., Gao, C., Wu, W., Chen, X., & Li, Y. (2026). *World-as-Prompt: Rewriting Robot Observations for Robust Policy Execution* (arXiv:2612.03472v2). arXiv. https://arxiv.org/abs/2612.03472v2
  Source domain: Robotic observation rewriting. Adapt dual representations with state/constraint preservation checks. Normalization is not authorization and is not certified by matching only text.

- Zhao, K., Li, C., Qu, X., Chow, W., Shen, H., Xia, Y., Li, J., Kong, L., Liu, S., Zhao, T., Zhi, C., & Yin, J. (2026). *Shell or Screen? Benchmarking Personal Assistant Agents on a Computer in Use* (arXiv:2612.04217v1). arXiv. https://arxiv.org/abs/2612.04217v1
  Source domain: Personal assistant agents on computers in use. Adapt implicit constraints, ongoing activities, agreements and permission-boundary scenarios. Inferred situational intent does not grant permission.

- Qiao, P., Du, H., Yan, B., & Cao, Y. (2026). *Federated LLM Personalization: from Fine-Tuning to Non-Parametric Agent Adaptation* (arXiv:2612.03187v1). arXiv. https://arxiv.org/abs/2612.03187v1
  Source domain: Survey of federated LLM personalization. Use the survey to motivate provenance/validation/compatibility/rollback for parameter and external-state adaptation. No federated training protocol reproduced.

- Gandhi, S., & Kozyrakis, C. (2026). *Cadence: Regulating the Speculation Externality in LLM Serving* (arXiv:2612.04294v1). arXiv. https://arxiv.org/abs/2612.04294v1
  Source domain: Speculative LLM serving externalities. Adapt budget/fairness/externality diagnostics and protected oversight reservations. No speculative serving implementation or reproduced serving gains.

## Status of reproduction

The optional TraceWitness-style comparison is `Q = 45*A + 30*E + 25*(1-H)`, as
implemented in `evaluation.trace_witness`. In native-reference mode, A is the fraction of
frozen native items fully recovered; in observable mode, A averages each observable item's
five independently judged 0–2 facets (evidence, inference, action, and the two links),
divided by ten. An item scores zero when both links score zero. E is the fraction of required
tool facts covered. H is one if any candidate assertion has an independently validated
consequential critical error; H is zero only if there is at least one candidate assertion and
every candidate has a validated zero judgment. Otherwise H is missing.

Q is null unless explicitly requested, A and E both have values with no missing opportunities,
H is known, every supplied control is scored and passes, every citation is consistent, and
there are no unresolved findings or unsupported judgments. Thus absent opportunities, missing required judgments, failed controls,
unverified reviews, unresolved disputes or citations, and unsupported judgments cannot be
silently converted to scores. Controls cover the supplied planted-error, matched-execution and
crossed-execution cases; an empty control set does not itself block Q. Native mode additionally
requires the owner's authorization and recovery checks. Q is a diagnostic comparison metric,
never a reward or training signal; evidence precision is reported separately.

The owners adapt ideas in these papers to observable records, scoped diagnoses, corrective proposals, offline calibration and diagnostic governance. The implementation also contains original alignment applications and synthetic controls. No full cited paper protocol or reported empirical gain is reproduced here. In particular, the sequential spectral-product bound is not FLIP; the retention study does not reproduce the LoRA mathematical-SFT/optimizer study, and its alignment and reinforcement-learning applications are unvalidated extensions. World-as-Prompt is pinned to v2; the other references are pinned to v1.
