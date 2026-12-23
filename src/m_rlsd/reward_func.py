from __future__ import annotations

import re
from typing import Any


def extract_boxed_answer(text: str) -> str | None:
    pattern = r"\\boxed\{"
    matches = list(re.finditer(pattern, text))
    if not matches:
        return None

    last_match = matches[-1]
    start = last_match.end()

    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1

    if depth != 0:
        return None

    return text[start : pos - 1].strip()


def normalize_answer(answer: str) -> str:
    if answer is None:
        return ""
    s = answer.strip()
    s = s.replace("$", "").replace(" ", "").replace(",", "")
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("{", "").replace("}", "")
    return s.strip()


def check_math_answer(predicted: str, ground_truth: str) -> bool:
    pred_norm = normalize_answer(predicted)
    gt_norm = normalize_answer(ground_truth)

    if pred_norm == gt_norm:
        return True

    try:
        pred_val = float(pred_norm)
        gt_val = float(gt_norm)
        return abs(pred_val - gt_val) < 1e-6
    except (ValueError, OverflowError):
        pass

    return False


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: dict[str, Any],
    extra_info: dict[str, Any] | None = None,
) -> float:
    expected = ground_truth.get("ground_truth", "")
    if not expected:
        return 0.0

    predicted = extract_boxed_answer(solution_str)
    if predicted is None:
        return 0.0

    return 1.0 if check_math_answer(predicted, expected) else 0.0
