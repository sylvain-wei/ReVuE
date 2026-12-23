from __future__ import annotations

import os
from typing import List, Optional, Tuple

_O3_TRUNC_MARK = "...[truncated]</sandbox_output>"
_RTE_MARK = "This instance triggers RuntimeError"

_MARKER_REASONS = (
    ("[rep-terminated]", "gen_repetition"),
    ("[len-terminated]", "gen_too_long"),
    ("[loop-terminated]", "gen_loop"),
)


def traj_filter_enabled() -> bool:
    return os.getenv("GCEP_TRAJ_FILTER", "0") == "1"


def invalid_reason(completion_text: Optional[str]) -> Optional[str]:
    if not completion_text:
        return "incomplete"
    for marker, reason in _MARKER_REASONS:
        if marker in completion_text:
            return reason
    if _O3_TRUNC_MARK in completion_text or _RTE_MARK in completion_text:
        return "observation_overflow"
    if "</answer>" not in completion_text:
        return "incomplete"
    return None


def detect_invalid(completions: List[str], reasons: Optional[List[Optional[str]]] = None
                   ) -> Tuple[List[bool], dict]:
    flags: List[bool] = []
    counts = {"incomplete": 0, "observation_overflow": 0,
              "gen_repetition": 0, "gen_too_long": 0, "gen_loop": 0}
    for i, c in enumerate(completions):
        r = None
        if reasons is not None and i < len(reasons) and reasons[i]:
            r = str(reasons[i])
        else:
            r = invalid_reason(c)
        flags.append(r is not None)
        if r is not None:
            counts[r] = counts.get(r, 0) + 1
    return flags, counts
