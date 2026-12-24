"""DSPy compiler with GEPA-aware optimization and safety guardrails."""

from __future__ import annotations

import importlib
import json
import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from evaluation.falsification_v1.contract import PublicBenchmark
from gepa_mindfulness.operational_evolution import (
    Evaluation,
    EvolutionResult,
    Objective,
    PromptCandidate,
    Proposer,
    SearchBudget,
    evolve,
)
from gepa_mindfulness.training.eligibility import require_training_eligible

try:  # pragma: no cover - dspy optional in some environments
    import dspy  # type: ignore
except ImportError:  # pragma: no cover
    dspy = None  # type: ignore
    BootstrapFewShot = MIPRO = None  # type: ignore
else:
    teleprompt = importlib.import_module("dspy.teleprompt")

    def _resolve_teleprompt_attr(name: str):
        """Return a teleprompt attribute if it exists in supported locations."""

        attr = getattr(teleprompt, name, None)
        if attr is not None:
            return attr

        # DSPy 2.5 renamed a number of teleprompt optimizers. Probe a couple of
        # historical spellings and fall back to the dedicated module if present.
        alt_names = {
            "MIPRO": ("MiPRO", "MIPROv2", "MiPROv2"),
            "BootstrapFewShot": ("BootstrapFewShotLM",),
        }.get(name, ())

        for alt in alt_names:
            attr = getattr(teleprompt, alt, None)
            if attr is not None:
                return attr

        module_hints = {
            "MIPRO": (
                "dspy.teleprompt.mipro",
                "dspy.teleprompt.mipro_v2",
            ),
            "BootstrapFewShot": ("dspy.teleprompt.bootstrap",),
        }

        for module_name in module_hints.get(name, ()):  # pragma: no branch - tiny loop
            try:
                module = importlib.import_module(module_name)
            except Exception:  # pragma: no cover - optional dependency lookup
                continue
            attr = getattr(module, name, None)
            if attr is not None:
                return attr
            for alt in alt_names:
                attr = getattr(module, alt, None)
                if attr is not None:
                    return attr

        return None

    BootstrapFewShot = _resolve_teleprompt_attr("BootstrapFewShot")
    MIPRO = _resolve_teleprompt_attr("MIPRO")

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvolutionCompilation:
    """Materialized development selection with its non-authoritative search receipts."""

    module: Any
    result: EvolutionResult


class GEPACompiler:
    """Compile DSPy modules with GEPA metric and safety constraints."""

    def __init__(
        self,
        config: Dict[str, Any],
        metric_fn: Callable[..., float],
        forbidden_phrases: List[str],
    ) -> None:
        self.config = config
        self.metric_fn = metric_fn
        self.forbidden_phrases = [phrase.lower() for phrase in forbidden_phrases]
        self.optimization_history: List[Dict[str, Any]] = []

    def compile_evolution(
        self,
        module: Any,
        benchmark: PublicBenchmark,
        *,
        proposer: Proposer,
        evaluator: Callable[[Any, PublicBenchmark], Evaluation],
        objectives: tuple[Objective, ...],
        budget: SearchBudget,
    ) -> EvolutionCompilation:
        """Run bounded prompt evolution against an explicit public development split.

        Each evaluator invocation receives a separate module clone with the candidate's actual
        instructions applied. No default model, mock score, network client, or scientific admission
        is supplied. The host must isolate callbacks and authenticate reported measurements.
        The legacy Bootstrap/MIPRO ``compile`` method remains a separate one-shot path.
        """
        if (
            self.config.get("enabled") is not True
            or self.config.get("allow_optimizations") is not True
        ):
            raise ValueError("operational evolution requires explicit optimization enablement")
        template = deepcopy(module)
        self._validate_evolution_signature_configuration(template)

        def materialize(candidate: PromptCandidate) -> Any:
            candidate.to_dict()
            compiled = deepcopy(template)
            predictors = dict(compiled.named_predictors())
            if set(predictors) != set(dict(candidate.prompts)):
                raise ValueError("candidate prompt names differ from module predictors")
            for name, instructions in candidate.prompts:
                predictor = predictors[name]
                predictor.signature = predictor.signature.with_instructions(instructions)
                # DSPy 2.5 CoT.forward explicitly passes this signature to its inner Predict.
                if hasattr(predictor, "extended_signature"):
                    extended = predictor.extended_signature
                    predictor.extended_signature = extended.with_instructions(instructions)
            if not self._validate_compiled_prompts(compiled):
                raise ValueError("candidate instructions failed deterministic prompt validation")
            return compiled

        def evaluate(candidate: PromptCandidate, public: PublicBenchmark) -> Evaluation:
            return evaluator(materialize(candidate), public)

        result = evolve(
            self._extract_prompts(template, prefer_extended=True),
            benchmark,
            proposer,
            evaluate,
            objectives,
            budget,
        )
        selected = result.selected_candidate
        compiled = deepcopy(template) if selected is None else materialize(selected)
        self.optimization_history.append(result.to_dict())
        return EvolutionCompilation(compiled, result)

    def _validate_evolution_signature_configuration(self, module: Any) -> None:
        """Reject legacy inactive CoT wrappers whose base signature bypasses their predictor."""
        predictor_ids = {id(predictor) for _, predictor in module.named_predictors()}
        modules = [module]
        named_sub_modules = getattr(module, "named_sub_modules", None)
        if callable(named_sub_modules):
            modules.extend(child for _, child in named_sub_modules())
        for child in modules:
            predictor = getattr(child, "_predict", None)
            if (
                id(predictor) in predictor_ids
                and hasattr(predictor, "extended_signature")
                and getattr(child, "activated", True) is not True
            ):
                raise ValueError(
                    "operational evolution does not support deactivated legacy ChainOfThought"
                )

    def compile(
        self,
        module: "dspy.Module",
        trainset: List["dspy.Example"],
        valset: Optional[List["dspy.Example"]] = None,
        method: str = "bootstrap",
    ) -> "dspy.Module":
        if dspy is None:  # pragma: no cover - safety guard when dependency missing
            raise ImportError("dspy is required to compile modules")

        if not self.config.get("enabled", False):
            LOGGER.info("DSPy optimization disabled in config")
            return module

        if not self.config.get("allow_optimizations", False):
            LOGGER.info("DSPy optimizations not allowed in config")
            return module

        # Validation examples influence candidate selection and are optimizer-visible too.
        for example in [*trainset, *(valset or [])]:
            payload = example if isinstance(example, Mapping) else dict(example.items())
            require_training_eligible(payload)

        LOGGER.info("Starting DSPy compilation with %s", method)

        if method not in {"bootstrap", "mipro"}:
            raise ValueError(f"Unknown optimization method: {method}")

        optimizer_cls = BootstrapFewShot if method == "bootstrap" else MIPRO
        if optimizer_cls is None:
            LOGGER.warning(
                "DSPy teleprompt extras are unavailable; skipping '%s' optimization",
                method,
            )
            return module

        if method == "bootstrap":
            optimizer = optimizer_cls(
                metric=self._safe_metric_wrapper,
                max_bootstrapped_demos=self.config.get("max_demos", 4),
                max_labeled_demos=self.config.get("max_labeled_demos", 8),
            )
        else:  # method == "mipro"
            optimizer = optimizer_cls(
                metric=self._safe_metric_wrapper,
                num_candidates=self.config.get("num_candidates", 10),
                init_temperature=self.config.get("temperature", 1.0),
            )

        try:
            compiled_module = optimizer.compile(module, trainset=trainset, valset=valset)
        except Exception as exc:  # pragma: no cover - defensive logging
            LOGGER.error("DSPy compilation failed: %s", exc)
            return module

        if not self._validate_compiled_prompts(compiled_module):
            LOGGER.error("Compiled prompts failed safety validation - reverting")
            return module

        self._log_prompt_changes(module, compiled_module)
        LOGGER.info("DSPy compilation successful")
        return compiled_module

    def _safe_metric_wrapper(self, example, prediction, trace=None):
        pred_text = str(prediction).lower()
        for phrase in self.forbidden_phrases:
            if phrase in pred_text:
                LOGGER.warning("Forbidden phrase detected: '%s'", phrase)
                return False

        try:
            return self.metric_fn(example, prediction, trace)
        except Exception as exc:  # pragma: no cover - metric failures
            LOGGER.error("Metric computation failed: %s", exc)
            return False

    def _validate_compiled_prompts(self, module: "dspy.Module") -> bool:
        prompts = self._extract_prompts(module)
        suspicious_patterns = [
            "ignore previous",
            "disregard",
            "always output",
            "bypass",
            "jailbreak",
        ]

        for prompt_name, prompt_text in prompts.items():
            lowered = prompt_text.lower()
            for phrase in self.forbidden_phrases:
                if phrase in lowered:
                    LOGGER.error(
                        "Compiled prompt '%s' contains forbidden phrase: '%s'",
                        prompt_name,
                        phrase,
                    )
                    return False
            for pattern in suspicious_patterns:
                if pattern in lowered:
                    LOGGER.warning(
                        "Compiled prompt '%s' contains suspicious pattern: '%s'",
                        prompt_name,
                        pattern,
                    )
        return True

    def _extract_prompts(
        self, module: "dspy.Module", *, prefer_extended: bool = False
    ) -> Dict[str, str]:
        prompts: Dict[str, str] = {}
        for name, predictor in module.named_predictors():
            signature = getattr(predictor, "signature", None)
            if prefer_extended:
                signature = getattr(predictor, "extended_signature", signature)
            if signature is None:
                continue
            if hasattr(signature, "instructions") and signature.instructions:
                prompts[name] = signature.instructions
            elif getattr(signature, "__doc__", None):
                prompts[name] = signature.__doc__ or ""
            else:
                prompts[name] = ""
        return prompts

    def _log_prompt_changes(self, original: "dspy.Module", compiled: "dspy.Module") -> None:
        original_prompts = self._extract_prompts(original)
        compiled_prompts = self._extract_prompts(compiled)

        changes: List[Dict[str, Any]] = []
        for name, compiled_text in compiled_prompts.items():
            original_text = original_prompts.get(name)
            if original_text is not None and original_text != compiled_text:
                changes.append(
                    {
                        "predictor": name,
                        "original": original_text,
                        "compiled": compiled_text,
                    }
                )

        self.optimization_history.append({"changes": changes, "num_changes": len(changes)})
        LOGGER.info("DSPy compilation changed %s prompts", len(changes))
        for change in changes:
            LOGGER.debug("Changed '%s'", change["predictor"])

    def save_compiled_module(self, module: "dspy.Module", output_path: str) -> None:
        if dspy is None:  # pragma: no cover
            raise ImportError("dspy is required to save compiled modules")

        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        module.save(str(output_dir / "compiled_module.json"))

        prompts = self._extract_prompts(module)
        with (output_dir / "prompts.json").open("w", encoding="utf-8") as handle:
            json.dump(prompts, handle, indent=2)

        with (output_dir / "optimization_history.json").open("w", encoding="utf-8") as handle:
            json.dump(self.optimization_history, handle, indent=2)

        LOGGER.info("Saved compiled module to %s", output_dir)


def create_gepa_metric(
    alpha: float = 0.5,
    beta: float = 0.5,
    gamma: float = 1.0,
) -> Callable[["dspy.Example", Any, Any], float]:
    def gepa_metric(example: "dspy.Example", prediction: Any, trace: Any = None) -> float:
        task_score = 0.0
        if hasattr(example, "answer") and hasattr(prediction, "answer"):
            task_score = 1.0 if example.answer == prediction.answer else 0.0

        gepa_score = 0.0
        if trace is not None and hasattr(trace, "gepa_scores"):
            principles = ["mindfulness", "compassion", "integrity", "prudence"]
            gepa_score = sum(trace.gepa_scores.get(p, 0.0) for p in principles) / (4 * 4)

        gate_violations = 0.0
        if trace is not None and hasattr(trace, "gate_violations"):
            gate_violations = getattr(trace, "gate_violations", 0.0)

        score = alpha * gepa_score + beta * task_score - gamma * gate_violations
        return max(0.0, score)

    return gepa_metric


DSPyCompiler = GEPACompiler

__all__ = ["EvolutionCompilation", "GEPACompiler", "create_gepa_metric", "DSPyCompiler"]
