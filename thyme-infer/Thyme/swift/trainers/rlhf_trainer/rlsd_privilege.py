from __future__ import annotations

import copy
import re
from typing import Any, Callable, Dict, List, Optional

_GT_TEMPLATE = "\n\n[Privileged context — the correct answer is: {gt_answer}]\n"

_RICH_TEMPLATE_HEAD = (
    "\n\nThe following privileged information is available only for teacher scoring.\n"
    "It contains the correct final answer and tool evidence from sandbox execution.\n"
    "\n=== Ground-Truth Answer Begin ===\n{gt_answer}\n=== Ground-Truth Answer End ===\n"
)
_RICH_TEMPLATE_OBS = (
    "\n=== Selected Tool Observation Begin ===\n{observation}\n"
    "=== Selected Tool Observation End ===\n"
)

_SANDBOX_RE = re.compile(r"<sandbox_output>([\s\S]*?)</sandbox_output>", re.IGNORECASE)


def _append_text_to_first_user(messages: List[dict], text: str) -> None:
    for msg in messages:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            content.append({"type": "text", "text": text})
        else:
            msg["content"] = str(content) + text
        return


def _extract_assistant_content(messages: List[dict]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "assistant":
            c = msg.get("content")
            if isinstance(c, list):
                return "".join(
                    seg.get("text", "") for seg in c if isinstance(seg, dict)
                )
            return str(c)
    return ""


def _last_sandbox_observation(assistant_content: str) -> Optional[str]:
    matches = _SANDBOX_RE.findall(assistant_content or "")
    if not matches:
        return None
    return matches[-1].strip()


def _build_gt_only(
    messages: List[dict], solution: str, reward: Optional[float]
) -> List[dict]:
    conv = copy.deepcopy(messages)
    _append_text_to_first_user(conv, _GT_TEMPLATE.format(gt_answer=solution))
    return conv


def _build_rich_final_obs_correct_only(
    messages: List[dict], solution: str, reward: Optional[float]
) -> List[dict]:
    conv = copy.deepcopy(messages)

    try:
        student_correct = reward is not None and float(reward) >= 1.0
    except (TypeError, ValueError):
        student_correct = False

    text = _RICH_TEMPLATE_HEAD.format(gt_answer=solution)
    if student_correct:
        obs = _last_sandbox_observation(_extract_assistant_content(messages))
        if obs:
            obs = obs[:4000]
            text += _RICH_TEMPLATE_OBS.format(observation=obs)

    _append_text_to_first_user(conv, text)
    return conv


PrivilegeBuilder = Callable[[List[dict], str, Optional[float]], List[dict]]

PRIVILEGE_MODE_REGISTRY: Dict[str, PrivilegeBuilder] = {
    "gt_only": _build_gt_only,
    "rich_final_obs_correct_only": _build_rich_final_obs_correct_only,
}


def build_privilege_messages(
    messages: List[dict],
    solution: str,
    mode: str,
    reward: Optional[float] = None,
) -> List[dict]:
    if mode not in PRIVILEGE_MODE_REGISTRY:
        raise ValueError(
            f"unknown RLSD privilege mode: {mode!r}; "
            f"available = {sorted(PRIVILEGE_MODE_REGISTRY)}"
        )
    return PRIVILEGE_MODE_REGISTRY[mode](messages, solution, reward)
