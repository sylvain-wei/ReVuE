from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

_CODE_RE = re.compile(r"<code>([\s\S]*?)</code>")
_SANDBOX_RE = re.compile(r"<sandbox_output>([\s\S]*?)</sandbox_output>")
_IMAGE_RE = re.compile(r"<image>")

ORIGINAL_IMAGE_ID = "ORIGINAL_IMAGE"
ORIGINAL_STATE_ID = "ORIGINAL_STATE"

TOKEN_COUNT_MODE = "auto"

THYME_TOKENIZER_PATH = os.path.join("thyme-infer", "checkpoints", "Thyme-SFT")

_TOKENIZER = None
_TOKENIZER_FAILED = False


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 6))


def _get_tokenizer():
    global _TOKENIZER, _TOKENIZER_FAILED
    if TOKEN_COUNT_MODE == "whitespace" or _TOKENIZER_FAILED:
        return None
    if _TOKENIZER is not None:
        return _TOKENIZER
    path = THYME_TOKENIZER_PATH
    if not os.path.isabs(path):
        path = os.path.join(_repo_root(), path)
    try:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception:
        _TOKENIZER_FAILED = True
        if TOKEN_COUNT_MODE == "thyme":
            raise
        return None
    return _TOKENIZER


def count_code_tokens(code: str) -> int:
    if not code:
        return 0
    tok = _get_tokenizer()
    if tok is not None:
        return len(tok.encode(code, add_special_tokens=False))
    return len(code.split())


@dataclass(frozen=True)
class EvidenceImage:
    image_id: str
    rollout_id: str
    turn_id: int
    image_index: int
    path: str


@dataclass(frozen=True)
class EvidenceState:
    state_id: str
    rollout_id: Optional[str]
    end_turn: int
    tool_rounds: int
    cumulative_code_tokens: int
    new_image_ids: tuple
    available_image_ids: tuple


def _split_sandbox_text(block: str) -> tuple:
    text = _IMAGE_RE.sub("", block).strip()
    if re.search(r"Traceback|\bError\b", text):
        return "error", "", text
    return "ok", text, ""


def parse_turns(assistant_content: str) -> list:
    turns = []
    prev_end = 0
    for turn_id, m in enumerate(_SANDBOX_RE.finditer(assistant_content)):
        seg = assistant_content[prev_end:m.start()]
        code_match = None
        for cm in _CODE_RE.finditer(seg):
            code_match = cm
        code = code_match.group(1) if code_match else ""
        reasoning = seg[: code_match.start()] if code_match else seg

        block = m.group(1)
        status, stdout, stderr = _split_sandbox_text(block)
        turns.append(
            {
                "turn_id": turn_id,
                "reasoning": reasoning.strip(),
                "code": code,
                "sandbox_status": status,
                "sandbox_stdout": stdout,
                "sandbox_stderr": stderr,
                "image_count": len(_IMAGE_RE.findall(block)),
            }
        )
        prev_end = m.end()
    return turns


_ANSWER_RE = re.compile(r"<answer>([\s\S]*?)</answer>")
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")


def trailing_reasoning(assistant_content: str) -> str:
    ms = list(_SANDBOX_RE.finditer(assistant_content))
    tail = assistant_content[ms[-1].end():] if ms else assistant_content
    return tail.strip()


def extract_final_answer(assistant_content: str) -> str:
    def _concise(block: str) -> str:
        boxed = _BOXED_RE.findall(block)
        if boxed:
            return boxed[-1].strip()
        block = block.strip()
        if len(block) <= 160:
            return block
        for line in reversed(block.splitlines()):
            line = line.strip()
            if line:
                return line
        return block

    matches = _ANSWER_RE.findall(assistant_content)
    if matches:
        return _concise(matches[-1])
    return _concise(assistant_content)


def build_evidence_states(rollout_id, assistant_content: str, image_paths) -> tuple:
    rid = str(rollout_id)
    turns = parse_turns(assistant_content)
    sandbox_paths = list(image_paths[1:]) if image_paths else []

    images: list = []
    states: list = [
        EvidenceState(
            state_id=ORIGINAL_STATE_ID,
            rollout_id=None,
            end_turn=0,
            tool_rounds=0,
            cumulative_code_tokens=0,
            new_image_ids=(),
            available_image_ids=(ORIGINAL_IMAGE_ID,),
        )
    ]

    available = [ORIGINAL_IMAGE_ID]
    cum_code_tokens = 0
    path_cursor = 0
    for turn in turns:
        r = turn["turn_id"]
        cum_code_tokens += count_code_tokens(turn["code"])
        new_ids = []
        for k in range(turn["image_count"]):
            img_id = f"R{rid}_T{r}_IMG{k}"
            path = sandbox_paths[path_cursor] if path_cursor < len(sandbox_paths) else ""
            path_cursor += 1
            images.append(
                EvidenceImage(
                    image_id=img_id,
                    rollout_id=rid,
                    turn_id=r,
                    image_index=k,
                    path=path,
                )
            )
            new_ids.append(img_id)
        available.extend(new_ids)
        states.append(
            EvidenceState(
                state_id=f"R{rid}_AFTER_T{r}",
                rollout_id=rid,
                end_turn=r,
                tool_rounds=r + 1,
                cumulative_code_tokens=cum_code_tokens,
                new_image_ids=tuple(new_ids),
                available_image_ids=tuple(available),
            )
        )
    return images, states


def state_cost(state: EvidenceState, num_support_images: int) -> tuple:
    return (
        state.tool_rounds,
        state.cumulative_code_tokens,
        num_support_images,
        state.state_id,
    )
