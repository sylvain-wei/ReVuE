from __future__ import annotations

import json
import os
import re
from typing import Any, Optional
from urllib.parse import urlparse

try:
    from .group_types import GCEPGroupType
except ImportError:  # pragma: no cover
    import sys as _sys

    _d = os.path.dirname(os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    from group_types import GCEPGroupType

JUDGE_BASE_URL = os.getenv("GCEP_JUDGE_BASE_URL", "http://localhost:8000/v1")
JUDGE_API_KEY = os.getenv("GCEP_JUDGE_API_KEY", "EMPTY")
JUDGE_MODEL = os.getenv("GCEP_JUDGE_MODEL", "qwen3.5-397b-judge")
JUDGE_TIMEOUT_SEC = 600.0
JUDGE_MAX_TOKENS = 2048

JUDGE_MAX_IMAGES = int(os.getenv("GCEP_JUDGE_MAX_IMAGES", "8"))

JUDGE_MAX_IMAGE_DIM = int(os.getenv("GCEP_JUDGE_MAX_IMAGE_DIM", "1024"))


def _downscale_data_url(url: str, max_dim: int) -> str:
    if max_dim <= 0 or not isinstance(url, str) or not url.startswith("data:"):
        return url
    try:
        import base64 as _b64
        import io as _io

        from PIL import Image

        header, _, payload = url.partition(";base64,")
        if not payload:
            return url
        mime = header[len("data:"):] or "image/png"
        raw = _b64.b64decode(payload)
        img = Image.open(_io.BytesIO(raw))
        w, h = img.size
        if max(w, h) <= max_dim:
            return url
        scale = max_dim / float(max(w, h))
        new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        img = img.convert("RGB").resize(new_size, Image.LANCZOS)
        buf = _io.BytesIO()
        img.save(buf, format="PNG")
        return f"data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return url

_JUDGE_HOST_ENTRY = urlparse(JUDGE_BASE_URL).hostname or ""
_NO_PROXY_ENTRIES = tuple(dict.fromkeys(
    e for e in (_JUDGE_HOST_ENTRY, "127.0.0.1", "localhost") if e
))

MIXED_JUDGE_SYSTEM_PROMPT = """You are a training-time multimodal evidence-chain analyst for a
think-with-image VQA policy.

You receive one task and a group of verifier-labeled CORRECT and
INCORRECT student rollouts.

A rollout contains chronological policy reasoning, free-form Python
code, sandbox text/numeric outputs, zero/one/multiple images returned
by each sandbox interaction, and a final answer.

One Python code block may return MULTIPLE images. They belong to the
SAME sandbox interaction and may jointly form multi-region evidence.

A rollout may have multiple sandbox interactions. Later interactions
may correct earlier visual observations.

The CORRECT/INCORRECT label is defined only by the supplied VQA
correctness label. Trust CORRECT rollouts as correct final solutions.

Your task is to identify the visual evidence chain:

ACQUIRE:
Which actually observed Evidence States already contain sufficient
task-relevant visual evidence?

READ:
What is the minimum atomic visual fact needed by the question?

GROUND:
How does that visual fact map to the answer semantics?

EVIDENCE STATE:
ORIGINAL_STATE contains ORIGINAL_IMAGE.
Every other state is the state immediately after one real sandbox
interaction and lists all images currently available.

A state is SUFFICIENT iff some subset of its available images already
contains enough visual evidence to determine the task-relevant visual
fact without needing a later observation.

For each sufficient state, return the SMALLEST supporting image subset.

CLOSED-SET RULE:
Never invent an image, state, crop, coordinate, code, or synthetic view.
Only use supplied state IDs and image IDs.

READ:
Do not use a predefined taxonomy.
Return:
- query_slot
- observed_value
- one atomic visual_fact

GROUND:
Return one concise evidence-to-answer semantic rule.
Do not state only an answer/option letter.

ROLLOUT DIAGNOSIS:
CORRECT rollout -> stage=CORRECT.

For INCORRECT rollouts return the FIRST broken interface:

ACQUIRE:
No state belonging to this rollout is sufficient.

READ:
A sufficient state exists, but the relevant visual fact is misread.

GROUND:
A sufficient state exists and the fact is read correctly, but final
answer semantics contradict/mis-map that fact.

OTHER:
Failure is outside this visual evidence chain.

Return JSON only according to schema."""

JUDGE_SYSTEM_PROMPT = MIXED_JUDGE_SYSTEM_PROMPT

ALL_CORRECT_JUDGE_SYSTEM_PROMPT = """You are a training-time multimodal evidence-chain analyst for a
think-with-image VQA policy.

You receive one task and a group of verifier-labeled CORRECT student
rollouts.

A rollout contains chronological policy reasoning, free-form Python
code, sandbox text/numeric outputs, zero/one/multiple images returned
by each sandbox interaction, and a final answer.

One Python code block may return MULTIPLE images. They belong to the
SAME sandbox interaction and may jointly form multi-region evidence.

A rollout may have multiple sandbox interactions. Later interactions
may correct or refine earlier visual observations.

The CORRECT label is defined only by the supplied VQA correctness
label. Trust all supplied rollouts as correct final solutions.

Your task is to identify the visual evidence chain shared by these
successful solutions:

ACQUIRE:
Which actually observed Evidence States already contain sufficient
task-relevant visual evidence?

READ:
What is the minimum atomic visual fact needed by the question?

GROUND:
How does that visual fact map to the answer semantics?

EVIDENCE STATE:
ORIGINAL_STATE contains ORIGINAL_IMAGE.
Every other state is the state immediately after one real sandbox
interaction and lists all images currently available.

A state is SUFFICIENT iff some subset of its available images already
contains enough visual evidence to determine the task-relevant visual
fact without needing a later observation.

For each sufficient state, return the SMALLEST supporting image subset.

A rollout may contain redundant later tool calls even after sufficient
evidence has already been obtained. Mark the EARLIEST sufficient state
when possible; do not require later redundant observations.

Multiple images returned by the SAME sandbox interaction may be jointly
necessary and may therefore appear together in support_image_ids.

CLOSED-SET RULE:
Never invent an image, state, crop, coordinate, code, or synthetic view.
Only use supplied state IDs and image IDs.

READ:
Do not use a predefined taxonomy.
Return:
- query_slot
- observed_value
- one atomic visual_fact

GROUND:
Return one concise evidence-to-answer semantic rule.
Do not state only an answer/option letter.

ROLLOUT DIAGNOSIS:
All supplied rollouts are CORRECT.

For every rollout return:
stage=CORRECT
discrepancy=""

Do not search for ACQUIRE, READ, GROUND, or OTHER failures in this
group.

Return JSON only according to schema."""

ALL_WRONG_JUDGE_SYSTEM_PROMPT = """You are a training-time multimodal evidence-chain analyst for a
think-with-image VQA policy.

You receive one task and a group of verifier-labeled INCORRECT student
rollouts.

A rollout contains chronological policy reasoning, free-form Python
code, sandbox text/numeric outputs, zero/one/multiple images returned
by each sandbox interaction, and a final answer.

One Python code block may return MULTIPLE images. They belong to the
SAME sandbox interaction and may jointly form multi-region evidence.

A rollout may have multiple sandbox interactions. Later interactions
may correct or refine earlier visual observations.

The INCORRECT label is defined only by the supplied VQA correctness
label. All supplied rollouts have incorrect final answers.

Use the supplied Reference Answer together with the task, original
image, sandbox observations, and student trajectory to determine where
each incorrect rollout first breaks the visual evidence chain.

The visual evidence chain is:

ACQUIRE:
Did the rollout obtain sufficient task-relevant visual evidence?

READ:
If sufficient evidence was available, did the rollout correctly read
the minimum atomic visual fact required by the question?

GROUND:
If the visual fact was read correctly, did the rollout map that fact
correctly to the final answer semantics?

EVIDENCE STATE:
ORIGINAL_STATE contains ORIGINAL_IMAGE.
Every other state is the state immediately after one real sandbox
interaction and lists all images currently available.

A state is SUFFICIENT iff some subset of its available images already
contains enough visual evidence to determine the task-relevant visual
fact without needing a later observation.

IMPORTANT:
An INCORRECT rollout may still contain a SUFFICIENT Evidence State.
For example, it may acquire the correct crop but fail at READ or
GROUND.

Therefore inspect every rollout's Evidence States before assigning a
diagnosis.

For each sufficient state that actually exists, return the SMALLEST
supporting image subset.

If no supplied rollout contains any sufficient Evidence State,
sufficient_states may be an empty array.

CLOSED-SET RULE:
Never invent an image, state, crop, coordinate, code, or synthetic view.
Only use supplied state IDs and image IDs.

READ:
Do not use a predefined taxonomy.

Using the supplied task, Reference Answer, original image, and actual
rollout observations, return:
- query_slot
- observed_value
- one atomic visual_fact

These fields are used to support diagnosis of the incorrect rollouts.

GROUND:
Return one concise evidence-to-answer semantic rule.
Do not state only an answer/option letter.

ROLLOUT DIAGNOSIS:

All supplied rollouts are INCORRECT.
Never return stage=CORRECT.

For every rollout return the FIRST broken interface:

ACQUIRE:
No Evidence State belonging to this rollout is sufficient for the
task-relevant visual fact.

READ:
A sufficient Evidence State exists in this rollout, but the rollout
misreads the task-relevant visual fact.

GROUND:
A sufficient Evidence State exists, and the rollout correctly reads
the task-relevant visual fact, but the final answer semantics
contradict or mis-map that fact.

OTHER:
The failure is outside this visual evidence chain or cannot be
reliably attributed to ACQUIRE, READ, or GROUND.

The discrepancy must be a concise diagnosis of THIS rollout's actual
failure.

Do not produce a generic sentence such as:
"The answer is wrong."

Do not invent a corrected Python program or new visual observation.

BINDING RULES:

1. If you assign READ or GROUND to a rollout, you MUST include at least
one sufficient Evidence State for that rollout in sufficient_states.
If the sufficient evidence is the ORIGINAL_IMAGE itself, include
ORIGINAL_STATE — it counts as available evidence for every rollout.

2. The verifier label is authoritative even when a rollout's final
answer appears to match the Reference Answer (normalization/verifier
differences). In that case keep applicable=true and diagnose that
rollout as OTHER with the label conflict as the discrepancy. Reserve
applicable=false for tasks that are not visually grounded at all.

3. You MUST return exactly one diagnosis for every supplied rollout
(all of them). Keep each discrepancy to ONE concise sentence specific
to that rollout.

Return JSON only according to schema."""


def get_judge_system_prompt(group_type: Any = GCEPGroupType.MIXED) -> str:
    if not isinstance(group_type, GCEPGroupType):
        group_type = GCEPGroupType(str(group_type))
    if group_type == GCEPGroupType.ALL_CORRECT:
        return ALL_CORRECT_JUDGE_SYSTEM_PROMPT
    if group_type == GCEPGroupType.MIXED:
        return MIXED_JUDGE_SYSTEM_PROMPT
    if group_type == GCEPGroupType.ALL_WRONG:
        return ALL_WRONG_JUDGE_SYSTEM_PROMPT
    raise ValueError(f"unknown GCEP group_type: {group_type!r}")

JUDGE_JSON_SCHEMA: dict[str, Any] = {
    "name": "gcep_judge_output",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "applicable": {"type": "boolean"},
            "sufficient_states": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "state_id": {"type": "string"},
                        "support_image_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": ["state_id", "support_image_ids"],
                    "additionalProperties": False,
                },
            },
            "reading": {
                "type": "object",
                "properties": {
                    "query_slot": {"type": "string"},
                    "observed_value": {"type": "string"},
                    "visual_fact": {"type": "string"},
                },
                "required": ["query_slot", "observed_value", "visual_fact"],
                "additionalProperties": False,
            },
            "grounding": {
                "type": "object",
                "properties": {
                    "rule": {"type": "string"},
                },
                "required": ["rule"],
                "additionalProperties": False,
            },
            "rollout_diagnoses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "rollout_id": {"type": "string"},
                        "stage": {
                            "type": "string",
                            "enum": ["CORRECT", "ACQUIRE", "READ", "GROUND", "OTHER"],
                        },
                        "discrepancy": {"type": "string"},
                    },
                    "required": ["rollout_id", "stage", "discrepancy"],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "applicable",
            "sufficient_states",
            "reading",
            "grounding",
            "rollout_diagnoses",
        ],
        "additionalProperties": False,
    },
}


def ensure_no_proxy(environ: Optional[dict] = None) -> None:
    env = os.environ if environ is None else environ
    for var in ("no_proxy", "NO_PROXY"):
        existing = [p.strip() for p in env.get(var, "").split(",") if p.strip()]
        for entry in _NO_PROXY_ENTRIES:
            if entry not in existing:
                existing.append(entry)
        env[var] = ",".join(existing)


def _load_remote_client():
    try:
        from m_rlsd.inference.remote_vlm_client import (  # type: ignore
            RemoteVLMClient,
            RemoteVLMConfig,
        )

        return RemoteVLMClient, RemoteVLMConfig
    except ImportError:
        pass

    import importlib.util
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[6]
    client_path = repo_root / "src" / "m_rlsd" / "inference" / "remote_vlm_client.py"
    spec = importlib.util.spec_from_file_location("gcep_remote_vlm_client", client_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load remote_vlm_client from {client_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("gcep_remote_vlm_client", module)
    spec.loader.exec_module(module)
    return module.RemoteVLMClient, module.RemoteVLMConfig


def get_judge_client(
    base_url: str = JUDGE_BASE_URL,
    api_key: str = JUDGE_API_KEY,
    model: str = JUDGE_MODEL,
    timeout_sec: float = JUDGE_TIMEOUT_SEC,
):
    ensure_no_proxy()
    RemoteVLMClient, RemoteVLMConfig = _load_remote_client()
    config = RemoteVLMConfig(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout_sec=timeout_sec,
        max_retries=0,
    )
    return RemoteVLMClient(config)


def _rget(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _rollout_sort_key(rollout_id: Any):
    text = str(rollout_id)
    match = re.match(r"^([A-Za-z_]*)(\d+)$", text)
    if match:
        return (match.group(1), int(match.group(2)))
    return (text, -1)


def _format_options(options: Any) -> str:
    if options is None:
        return "(none)"
    if isinstance(options, str):
        return options
    return "\n".join(str(opt) for opt in options)


def _format_evidence_state(state_meta: Any) -> str:
    if state_meta is None:
        return "(no evidence state)"
    if isinstance(state_meta, str):
        return state_meta
    fields = (
        "state_id",
        "rollout_id",
        "end_turn",
        "tool_rounds",
        "cumulative_code_tokens",
        "new_image_ids",
        "available_image_ids",
    )
    parts = [f"{k}={_rget(state_meta, k)}" for k in fields]
    return "; ".join(parts)


def _resolve_image_item(image: Any, resolve_image_url) -> Optional[dict[str, Any]]:
    if isinstance(image, str):
        ref = image
        image_id = ref
    else:
        image_id = _rget(image, "image_id") or _rget(image, "id") or ""
        ref = (
            _rget(image, "url")
            or _rget(image, "image_url")
            or _rget(image, "path")
            or _rget(image, "image_path")
        )
    if not ref:
        return None
    if ref.startswith(("http://", "https://", "data:")):
        url = ref
    else:
        url = resolve_image_url(image_path=ref, image_url=None)
    if not url:
        return None
    url = _downscale_data_url(url, JUDGE_MAX_IMAGE_DIM)
    return {
        "type": "image_url",
        "image_url": {"url": url},
        "_image_id": image_id,
    }


def _strip_internal_keys(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if not k.startswith("_")}


def build_judge_messages(
    question: str,
    options: Any,
    reference_answer: str,
    original_image_path_or_url: Optional[str],
    rollouts: list[Any],
    group_type: Any = GCEPGroupType.MIXED,
) -> list[dict[str, Any]]:
    RemoteVLMClient, _ = _load_remote_client()
    resolve_image_url = RemoteVLMClient._resolve_image_url

    content: list[dict[str, Any]] = []

    image_budget = {"left": max(0, int(JUDGE_MAX_IMAGES))}

    task_text = (
        "[Task]\n"
        f"Question:\n{question}\n\n"
        f"Options:\n{_format_options(options)}\n\n"
        f"Reference Answer:\n{reference_answer}\n\n"
        "Original Image (image_id: ORIGINAL_IMAGE):"
    )
    content.append({"type": "text", "text": task_text})
    if original_image_path_or_url:
        item = _resolve_image_item(
            {"image_id": "ORIGINAL_IMAGE", "url": original_image_path_or_url}
            if str(original_image_path_or_url).startswith(("http://", "https://", "data:"))
            else {"image_id": "ORIGINAL_IMAGE", "path": original_image_path_or_url},
            resolve_image_url,
        )
        if item is not None and image_budget["left"] > 0:
            content.append(item)
            image_budget["left"] -= 1

    def _sort_key(rollout: Any):
        vqa = _rget(rollout, "vqa_norm", 0)
        return (0 if vqa == 1 else 1, _rollout_sort_key(_rget(rollout, "rollout_id", "")))

    for rollout in sorted(rollouts, key=_sort_key):
        rollout_id = str(_rget(rollout, "rollout_id", ""))
        vqa_norm = _rget(rollout, "vqa_norm", 0)
        label = "CORRECT" if vqa_norm == 1 else "INCORRECT"
        content.append(
            {
                "type": "text",
                "text": f"[Rollout {rollout_id}] Verifier label: {label}",
            }
        )

        turns = _rget(rollout, "turns", []) or []
        for turn in sorted(turns, key=lambda t: _rget(t, "turn_id", 0)):
            turn_id = _rget(turn, "turn_id", 0)
            reasoning = _rget(turn, "reasoning", "") or ""
            code = _rget(turn, "code", "") or ""
            stdout = _rget(turn, "sandbox_stdout", "") or ""
            stderr = _rget(turn, "sandbox_stderr", "") or ""

            turn_text = f"--- Turn {turn_id} ---\nReasoning:\n{reasoning}"
            if code:
                turn_text += f"\n\nCode:\n{code}"
            if stdout:
                turn_text += f"\n\nSandbox stdout:\n{stdout}"
            if stderr:
                turn_text += f"\n\nSandbox stderr:\n{stderr}"
            content.append({"type": "text", "text": turn_text})

            images = _rget(turn, "sandbox_images", []) or []
            if not images:
                archive_paths = _rget(turn, "sandbox_image_archive_paths", []) or []
                images = [
                    {"image_id": f"{rollout_id}_T{turn_id}_IMG{k}", "path": p}
                    for k, p in enumerate(archive_paths)
                ]
            for k, image in enumerate(images):
                item = _resolve_image_item(image, resolve_image_url)
                if item is None:
                    continue
                image_id = item.pop("_image_id", "") or f"{rollout_id}_T{turn_id}_IMG{k}"
                if image_budget["left"] <= 0:
                    content.append({"type": "text", "text": f"Sandbox image {image_id}: [omitted - image budget exhausted]"})
                    continue
                content.append({"type": "text", "text": f"Sandbox image {image_id}:"})
                content.append(item)
                image_budget["left"] -= 1

            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Evidence State after turn {turn_id}:\n"
                        f"{_format_evidence_state(_rget(turn, 'evidence_state'))}"
                    ),
                }
            )

        final_answer = _rget(rollout, "final_answer", "") or ""
        content.append({"type": "text", "text": f"Final answer:\n{final_answer}"})

    user_message = {
        "role": "user",
        "content": [_strip_internal_keys(item) for item in content],
    }
    system_message = {"role": "system", "content": get_judge_system_prompt(group_type)}
    return [system_message, user_message]


def _judge_group_once(
    question: str,
    options: Any,
    reference_answer: str,
    original_image_path_or_url: Optional[str],
    rollouts: list[Any],
    client: Any,
    max_tokens: int,
    group_type: Any = GCEPGroupType.MIXED,
) -> Optional[dict[str, Any]]:
    try:
        messages = build_judge_messages(
            question, options, reference_answer, original_image_path_or_url, rollouts,
            group_type=group_type,
        )
        text, _raw = client.generate_text(
            messages,
            temperature=0.0,
            max_tokens=max_tokens,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema",
                    "json_schema": JUDGE_JSON_SCHEMA,
                }
            },
        )
    except Exception:
        return None
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def judge_group(
    question: str,
    options: Any,
    reference_answer: str,
    original_image_path_or_url: Optional[str],
    rollouts: list[Any],
    *,
    client: Any = None,
    max_tokens: int = JUDGE_MAX_TOKENS,
    max_attempts: int = 2,
    group_type: Any = GCEPGroupType.MIXED,
) -> Optional[dict[str, Any]]:
    ensure_no_proxy()
    if client is None:
        client = get_judge_client()
    for _ in range(max(1, int(max_attempts))):
        obj = _judge_group_once(
            question, options, reference_answer,
            original_image_path_or_url, rollouts, client, max_tokens,
            group_type=group_type,
        )
        if obj is not None:
            return obj
    return None


def judge_groups(
    batch: list[dict[str, Any]],
    concurrency: int = 4,
    *,
    client: Any = None,
    max_tokens: int = JUDGE_MAX_TOKENS,
) -> list[Optional[dict[str, Any]]]:
    ensure_no_proxy()
    if client is None:
        client = get_judge_client()

    from concurrent.futures import ThreadPoolExecutor

    def _one(item: dict[str, Any]):
        return judge_group(
            item["question"],
            item.get("options"),
            item.get("reference_answer"),
            item.get("original_image_path_or_url", item.get("original_image")),
            item["rollouts"],
            client=client,
            max_tokens=max_tokens,
            group_type=item.get("group_type", GCEPGroupType.MIXED),
        )

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as executor:
        return list(executor.map(_one, batch))
