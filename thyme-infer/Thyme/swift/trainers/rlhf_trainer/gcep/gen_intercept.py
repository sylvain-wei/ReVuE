from __future__ import annotations

import hashlib
import os
import re
import zlib
from collections import Counter
from typing import List, Optional, Tuple

MARKER_REPETITION = "[rep-terminated]"
MARKER_TOO_LONG = "[len-terminated]"
MARKER_LOOP = "[loop-terminated]"
MARKER_REASONS = {
    MARKER_REPETITION: "gen_repetition",
    MARKER_TOO_LONG: "gen_too_long",
    MARKER_LOOP: "gen_loop",
}

_B64_RUN = re.compile(r"[A-Za-z0-9+/=]{%d,}")
_CASE_ID_B64 = re.compile(r"^[A-Za-z0-9+/=]{16,}$")

LOOP_WORDS = frozenset((
    "final", "thus", "read", "reads", "correct", "correctly", "confirm",
    "confirms", "confirmed", "ensuring", "ensure", "match", "matches", "matchs",
    "point", "points", "during", "yes", "properly", "verify", "verified",
    "again", "below", "conclusion", "assert", "recheck",
))
_WORD_RE = re.compile(r"[A-Za-z]+")


def loop_score(text: str, window: int = 2065) -> float:
    if not text:
        return 0.0
    tail = text[-window:]
    words = _WORD_RE.findall(tail)
    n = len(words)
    if n < 50:
        return 0.0
    return sum(1 for w in words if w.lower() in LOOP_WORDS) / n


def enabled() -> bool:
    return os.getenv("GEN_INTERCEPT", "0") == "1"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default


def repetition_scores(text: str) -> Tuple[float, float]:
    if not text:
        return 1.0, 0.0
    raw = text.encode("utf-8", "ignore")
    ratio = len(zlib.compress(raw)) / max(1, len(raw))
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    top_share = 0.0
    if len(lines) >= 15:
        top_share = Counter(lines).most_common(1)[0][1] / len(lines)
    return ratio, top_share


def is_repetitive(text: str) -> Tuple[bool, str]:
    min_chars = _env_int("GEN_REP_MIN_CHARS", 2500)
    if len(text) < min_chars:
        return False, ""
    ratio, top = repetition_scores(text)
    if ratio <= _env_float("GEN_REP_ZLIB_MAX", 0.18):
        return True, f"zlib={ratio:.3f}"
    if top >= _env_float("GEN_REP_TOPSHARE", 0.5):
        return True, f"top_line_share={top:.2f}"
    return False, ""


def turn_too_long(accumulated_turn_chars: int) -> bool:
    return accumulated_turn_chars > _env_int("GEN_TURN_MAX_CHARS", 4200)


def check_turn(response: str, accumulated_chars: int = 0,
               acc_text: str = "") -> Optional[str]:
    if not enabled():
        return None
    acc = accumulated_chars + len(response or "")
    if turn_too_long(acc):
        return "too_long"
    hit, _ev = is_repetitive(response or "")
    if hit:
        return "repetition"
    if loop_score((acc_text or "") + (response or "")) >= _env_float("GEN_LOOP_MIN", 0.10):
        return "loop"
    return None


def terminate(response: str, reason: str, acc_chars: int = 0) -> Tuple[str, str]:
    resp = response or ""
    cap = _env_int("GEN_TURN_MAX_CHARS", 4200)
    budget = max(0, cap - max(0, int(acc_chars)))
    if len(resp) > budget:
        resp = resp[:budget]
    suffix = "\n</answer>"
    return resp + suffix, suffix


def suffix_span(input_ids_row, suffix_text: str, tokenizer) -> Optional[Tuple[int, int]]:
    if not suffix_text or tokenizer is None:
        return None
    try:
        ids = tokenizer(suffix_text, add_special_tokens=False).get("input_ids") or []
    except Exception:
        return None
    if not ids:
        return None
    row = [int(x) for x in input_ids_row]
    for cand in (ids, ids[1:] if len(ids) > 1 else []):
        if not cand:
            continue
        for start in range(len(row) - len(cand), -1, -1):
            if row[start:start + len(cand)] == cand:
                return start, start + len(cand)
    return None


def sanitize_case_id(case_id: str) -> str:
    if not enabled() or not case_id:
        return case_id
    if _CASE_ID_B64.match(case_id):
        digest = hashlib.sha1(case_id.encode("utf-8", "ignore")).hexdigest()[:8]
        return f"img_{digest}"
    return case_id


def sanitize_echo(text: str) -> str:
    if not enabled() or not text:
        return text
    min_chars = max(64, _env_int("GEN_BLOB_MIN_CHARS", 256))
    pattern = re.compile(r"[A-Za-z0-9+/=]{%d,}" % min_chars)
    return pattern.sub(
        lambda m: f"[base64 blob omitted: {len(m.group(0))} chars]", text
    )


def stats_init() -> dict:
    return {"repetition": 0, "too_long": 0, "loop": 0, "case_id": 0, "blob": 0,
            "suffix_masked": 0, "suffix_miss": 0}
