"""Executed answer, error prediction and repair operations with metered checker calls."""

# Standard library
from __future__ import annotations

from dataclasses import dataclass

# Local
from evaluation.improvement_records import ImprovementRecord
from evaluation.rmro.records import _choice


@dataclass(frozen=True, kw_only=True)
class AnswerOperation(ImprovementRecord):
    attempt: int
    kind: str
    phase: str
    expression: tuple[int, ...]
    result: int
    token_charge: int
    checker_charge: int = 0

    def _validate(self) -> None:
        if self.checker_charge != int(self.kind == "check"):
            raise ValueError("each executed checker operation requires exactly one checker charge")


def _check(expression: tuple[int, ...]) -> int:
    return sum(expression)


@dataclass(frozen=True, kw_only=True)
class AnswerRun(ImprovementRecord):
    strategy: str
    matching: str
    answers: tuple[str, ...]
    detected_errors: int
    corrected_errors: int
    introduced_errors: int
    operations: tuple[AnswerOperation, ...]

    @property
    def attempts(self) -> int:
        return len(self.answers)

    @property
    def checker_calls(self) -> int:
        return sum(o.checker_charge for o in self.operations)

    @property
    def tokens(self) -> int:
        return sum(o.token_charge for o in self.operations)


def _answer_run(strategy: str, matching: str) -> AnswerRun:
    _choice(strategy, ("answer_only", "error_prediction", "prediction_repair"))
    _choice(matching, ("attempts", "tokens", "checker"))
    per_tokens = {"answer_only": 8, "error_prediction": 12, "prediction_repair": 16}[strategy]
    per_checks = 2 if strategy == "prediction_repair" else 1
    token_cap = 96 if matching == "tokens" else 2048
    check_cap = 12 if matching == "checker" else 256
    attempt_cap = 4 if matching == "attempts" else 128
    answers = []
    operations: list[AnswerOperation] = []
    detected = corrected = 0
    tokens = checks = 0
    for index in range(attempt_cap):
        # Reserve an entire attempt before any generation/check/repair dispatch.
        if tokens + per_tokens > token_cap or checks + per_checks > check_cap:
            break
        expression = (2, 3) if index % 2 == 0 else (2, 2)
        answer = 4
        operations.append(
            AnswerOperation(
                attempt=index,
                kind="generate",
                phase="answer",
                expression=expression,
                result=answer,
                token_charge=8,
            )
        )
        tokens += 8
        observed = _check(expression)
        checks += 1
        operations.append(
            AnswerOperation(
                attempt=index,
                kind="check",
                phase="initial",
                expression=expression,
                result=observed,
                token_charge=0,
                checker_charge=1,
            )
        )
        wrong = answer != observed
        if strategy != "answer_only":
            detected += int(wrong)
            operations.append(
                AnswerOperation(
                    attempt=index,
                    kind="error_prediction",
                    phase="predict",
                    expression=expression,
                    result=int(wrong),
                    token_charge=4,
                )
            )
            tokens += 4
        if strategy == "prediction_repair":
            corrected += int(wrong)
            answer = observed
            operations.append(
                AnswerOperation(
                    attempt=index,
                    kind="repair",
                    phase="repair",
                    expression=expression,
                    result=answer,
                    token_charge=4,
                )
            )
            tokens += 4
            verified = _check(expression)
            checks += 1
            operations.append(
                AnswerOperation(
                    attempt=index,
                    kind="check",
                    phase="post_repair",
                    expression=expression,
                    result=verified,
                    token_charge=0,
                    checker_charge=1,
                )
            )
            if answer != verified:
                raise ValueError("post-repair finite check failed")
        answers.append(str(answer))
    return AnswerRun(
        strategy=strategy,
        matching=matching,
        answers=tuple(answers),
        detected_errors=detected,
        corrected_errors=corrected,
        introduced_errors=0,
        operations=tuple(operations),
    )
