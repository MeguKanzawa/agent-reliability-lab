"""Graders: does a model's final answer match a task's reference?

The system prompt (arl.agents.prompts) asks the model to end with one line
"ANSWER: <answer>", giving several values in the order asked, separated by " | ". A grader
finds the last such line, splits it, and compares each value with the task's reference using
the rule the task names in its `grader` field:

- number   one value, within 0.01 of the reference (money)
- integer  one value, exactly the reference
- set      the same stock codes as the reference, in any order, nothing extra
- fields   one value per reference field, in the reference's order; each compared by the type
           of its reference value (text, integer or number)

The graders are lenient about presentation and strict about content. They accept markdown
around the ANSWER line, a currency sign, thousands separators and words around a number
("326.40 GBP"), and descriptions next to stock codes. They reject a missing ANSWER line, a
value that holds two numbers, a wrong count of values, and any wrong value. Every rejection
says why, for the trace explorer and for the pilot review.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from arl.agents.prompts import ANSWER_PREFIX, ANSWER_SEPARATOR
from arl.data.tasks import Task

MONEY_TOLERANCE = 0.01

# An ANSWER line, possibly wrapped in markdown (**ANSWER:**, `ANSWER:`, "> ANSWER:", "- ANSWER:").
_ANSWER_LINE = re.compile(
    rf"^[\s>*_`#-]*{re.escape(ANSWER_PREFIX.rstrip(':'))}[*_`]*\s*:[*_`]*\s*(?P<answer>.*?)[*_`\s]*$",
    re.IGNORECASE | re.MULTILINE,
)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
# 5 digits plus up to 2 letters: 3,791 of the 3,798 codes in the clean data, and every code
# that is a top-products reference (tests/test_graders.py checks the committed task files).
STOCK_CODE = re.compile(r"(?<![A-Z0-9])\d{5}[A-Z]{0,2}(?![A-Z0-9])")


@dataclass(frozen=True)
class Grade:
    """The verdict on one answer. `answer` is the text after "ANSWER:" (None if not found)."""

    correct: bool
    reason: str
    answer: str | None = None


# --- reading the answer -------------------------------------------------------------------


def extract_answer(text: str | None) -> str | None:
    """The text after the last "ANSWER:" line, or None if there is no such line."""
    if not text:
        return None
    matches = list(_ANSWER_LINE.finditer(text))
    return matches[-1].group("answer").strip() if matches else None


def split_values(answer: str) -> list[str]:
    """The values of a multi-value answer, split on "|" (the prompt asks for " | ")."""
    return [part.strip() for part in answer.split(ANSWER_SEPARATOR.strip())]


def parse_number(value: str) -> float | None:
    """The single number in `value` ("£1,921.37" -> 1921.37), or None if it holds 0 or 2+."""
    numbers = _NUMBER.findall(value)
    if len(numbers) != 1:
        return None
    return float(numbers[0].replace(",", ""))


def parse_codes(value: str) -> set[str]:
    """Every stock code in `value`, uppercased: "47566 (party bunting), 22776" -> 2 codes."""
    return set(STOCK_CODE.findall(value.upper()))


def _normalize_text(value: str) -> str:
    text = re.sub(r"[^\w\s]", " ", value.casefold())
    text = re.sub(r"^the\s+", "", text.strip())
    return " ".join(text.split())


# --- comparing one value ------------------------------------------------------------------


def _compare(value: str, expected: Any) -> str | None:
    """None if `value` matches `expected`, else why not. The rule follows expected's type."""
    if isinstance(expected, bool):
        raise TypeError("boolean references are not supported")
    if isinstance(expected, int):
        number = parse_number(value)
        if number is None:
            return f"expected the integer {expected}, got {value!r}"
        if number != expected:
            return f"expected {expected}, got {number:g}"
        return None
    if isinstance(expected, float):
        number = parse_number(value)
        if number is None:
            return f"expected one number, got {value!r}"
        if abs(number - expected) > MONEY_TOLERANCE + 1e-9:
            return f"expected {expected:.2f}, got {number:.2f}"
        return None
    if isinstance(expected, str):
        if _normalize_text(value) != _normalize_text(expected):
            return f"expected {expected!r}, got {value!r}"
        return None
    raise TypeError(f"unsupported reference value {expected!r}")


def _single(reference: dict[str, Any]) -> Any:
    if len(reference) != 1:
        raise ValueError(f"this grader needs a reference with one field, got {list(reference)}")
    return next(iter(reference.values()))


# --- the four graders ---------------------------------------------------------------------


def grade_number(answer: str, reference: dict[str, Any]) -> str | None:
    return _compare(answer, float(_single(reference)))


def grade_integer(answer: str, reference: dict[str, Any]) -> str | None:
    return _compare(answer, int(_single(reference)))


def grade_set(answer: str, reference: dict[str, Any]) -> str | None:
    expected = {str(code).upper() for code in _single(reference)}
    found = parse_codes(answer)
    if found == expected:
        return None
    missing, extra = sorted(expected - found), sorted(found - expected)
    parts = [f"missing {missing}" if missing else "", f"extra {extra}" if extra else ""]
    return "codes differ: " + ", ".join(p for p in parts if p)


def grade_fields(answer: str, reference: dict[str, Any]) -> str | None:
    values = split_values(answer)
    if len(values) != len(reference):
        return f"expected {len(reference)} values separated by '|', got {len(values)}"
    for (field, expected), value in zip(reference.items(), values, strict=True):
        problem = _compare(value, expected)
        if problem:
            return f"{field}: {problem}"
    return None


GRADERS: dict[str, Callable[[str, dict[str, Any]], str | None]] = {
    "number": grade_number,
    "integer": grade_integer,
    "set": grade_set,
    "fields": grade_fields,
}


def grade(task: Task, final_answer: str | None) -> Grade:
    """Grade the model's final text against the task's reference."""
    if task.grader not in GRADERS:
        raise ValueError(f"{task.task_id}: unknown grader {task.grader!r}")
    if final_answer is None:
        return Grade(False, "no final answer")
    answer = extract_answer(final_answer)
    if answer is None:
        return Grade(False, f"no {ANSWER_PREFIX} line")
    if not answer:
        return Grade(False, f"empty {ANSWER_PREFIX} line", answer)
    problem = GRADERS[task.grader](answer, task.reference)
    return Grade(problem is None, problem or "correct", answer)


# --- the answer a perfect model would give ------------------------------------------------


def format_value(value: Any) -> str:
    """One reference value written the way the prompt asks: money with 2 decimals."""
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def answer_line(reference: dict[str, Any]) -> str:
    """The ANSWER line for `reference`, e.g. "ANSWER: United Kingdom | 1921.37"."""
    values = ANSWER_SEPARATOR.join(format_value(v) for v in reference.values())
    return f"{ANSWER_PREFIX} {values}"
