from __future__ import annotations

import re
from typing import Optional

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_TAIL_RE = re.compile(r".*</think>", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def strip_think_tags(text: str) -> str:
    view = _THINK_RE.sub(" ", text or "")
    if "</think>" in view:
        view = _THINK_TAIL_RE.sub(" ", view)
    return view


def extract_answer_tag(text: str) -> str:
    if not text:
        return ""
    matches = _ANSWER_RE.findall(text)
    return matches[-1].strip() if matches else ""


def extract_boxed(text: str) -> str:
    if not text:
        return ""
    matches = _BOXED_RE.findall(text)
    return matches[-1].strip() if matches else ""


def extract_model_answer(text: str) -> str:
    ans = extract_answer_tag(text)
    if ans:
        return ans
    boxed = extract_boxed(text)
    if boxed:
        return boxed
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if line:
            return line
    return ""


_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def normalize_number(text: str) -> Optional[float]:
    if text is None:
        return None
    m = _NUM_RE.search(str(text).strip())
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def numbers_equal(pred: str, gold: str, *, rel_tol: float = 0.0, abs_tol: float = 0.0) -> Optional[bool]:
    p, g = normalize_number(pred), normalize_number(gold)
    if p is None or g is None:
        return None
    if g == 0:
        return p == 0 if abs_tol == 0 else abs(p) <= abs_tol
    if rel_tol > 0:
        return abs(p - g) <= rel_tol * abs(g)
    return p == g


def normalize_text_basic(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def exact_match_ci(pred: str, gold: str) -> bool:
    return normalize_text_basic(pred) == normalize_text_basic(gold)


MODEL_NO_ANSWER_SENTINEL = "No answer tag found in the final output."


def is_model_no_answer(prediction: str) -> bool:
    return MODEL_NO_ANSWER_SENTINEL in (prediction or "")


def math_equal(pred: str, gold: str) -> Optional[bool]:
    try:
        from mathruler.grader import grade_answer  # type: ignore
        return bool(grade_answer(gold, pred))
    except ImportError:
        pass
    try:
        from . import mathruler_vendored  # noqa: WPS433
        return mathruler_vendored.math_equal(pred, gold)
    except ImportError:
        return numbers_equal(pred, gold)
