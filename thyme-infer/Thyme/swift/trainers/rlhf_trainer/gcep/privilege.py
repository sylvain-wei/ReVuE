from __future__ import annotations

from typing import Any, Optional, Sequence

CERTIFICATE_BEGIN = "<PRIVILEGED_EVIDENCE_CERTIFICATE>"
CERTIFICATE_END = "</PRIVILEGED_EVIDENCE_CERTIFICATE>"

CERTIFICATE_PREAMBLE = (
    "The following is privileged visual evidence, verified from correct and "
    "incorrect rollouts of this same question. It tells you the minimum sufficient "
    "visual target and the correct reading — use it to inform your answer "
    "distribution, but still solve the task as if you had acquired this evidence "
    "yourself."
)

SUPPORT_IMAGE_MARKER_TEMPLATE = '<support_image index="{index}" ref="{ref}"/>'

_NO_TOOL_SUPPORT_LINE = (
    "None (the original task image already contains the sufficient evidence)."
)


def build_privilege_certificate(
    query_slot: str,
    anchor_state_id: str,
    acq_mode: str,
    observed_value: str,
    visual_fact: str,
    grounding_rule: str,
    diagnosis_stage: str,
    discrepancy: str,
    support_images: Optional[Sequence[Any]] = None,
) -> tuple[str, list[Any]]:
    images = list(support_images or [])
    if acq_mode == "NO_TOOL":
        images = []

    if images:
        support_block = "\n".join(
            SUPPORT_IMAGE_MARKER_TEMPLATE.format(index=k, ref=ref)
            for k, ref in enumerate(images)
        )
    else:
        support_block = _NO_TOOL_SUPPORT_LINE

    text = (
        f"{CERTIFICATE_PREAMBLE}\n\n"
        f"{CERTIFICATE_BEGIN}\n"
        "\n"
        "[ACQUIRE]\n"
        "\n"
        "Target visual information:\n"
        f"{query_slot}\n"
        "\n"
        "Minimum sufficient evidence state:\n"
        f"{anchor_state_id}\n"
        "\n"
        "Acquisition mode:\n"
        f"{acq_mode}\n"
        "\n"
        "Supporting visual evidence:\n"
        f"{support_block}\n"
        "\n"
        "\n"
        "[READ]\n"
        "\n"
        "Queried visual slot:\n"
        f"{query_slot}\n"
        "\n"
        "Observed value:\n"
        f"{observed_value}\n"
        "\n"
        "Atomic visual fact:\n"
        f"{visual_fact}\n"
        "\n"
        "\n"
        "[GROUND]\n"
        "\n"
        "Evidence-to-answer rule:\n"
        f"{grounding_rule}\n"
        "\n"
        "\n"
        "[CURRENT TRAJECTORY]\n"
        "\n"
        "First broken link:\n"
        f"{diagnosis_stage}\n"
        "\n"
        "Discrepancy:\n"
        f"{discrepancy}\n"
        "\n"
        f"{CERTIFICATE_END}"
    )
    return text, images


ACQUIRE_ONLY_PREAMBLE = (
    "The following is privileged guidance about WHERE to look, verified from "
    "correct and incorrect rollouts of this same question. It points you to the "
    "minimum sufficient visual evidence — but does NOT tell you the reading or "
    "the answer. You must still look at the image yourself, use tools if needed, "
    "and reason to your own answer."
)


def build_acquire_only_certificate(
    query_slot: str,
    anchor_state_id: str,
    acq_mode: str,
    support_images: Optional[Sequence[Any]] = None,
) -> tuple[str, list[Any]]:
    images = list(support_images or [])
    if acq_mode == "NO_TOOL":
        images = []

    if images:
        support_block = "\n".join(
            SUPPORT_IMAGE_MARKER_TEMPLATE.format(index=k, ref=ref)
            for k, ref in enumerate(images)
        )
    else:
        support_block = _NO_TOOL_SUPPORT_LINE

    text = (
        f"{ACQUIRE_ONLY_PREAMBLE}\n\n"
        f"{CERTIFICATE_BEGIN}\n"
        "\n"
        "[ACQUIRE]\n"
        "\n"
        "Target visual information:\n"
        f"{query_slot}\n"
        "\n"
        "Minimum sufficient evidence state:\n"
        f"{anchor_state_id}\n"
        "\n"
        "Acquisition mode:\n"
        f"{acq_mode}\n"
        "\n"
        "Supporting visual evidence:\n"
        f"{support_block}\n"
        "\n"
        "Note: the reading and the answer are intentionally withheld — "
        "inspect the evidence and derive them yourself.\n"
        "\n"
        f"{CERTIFICATE_END}"
    )
    return text, images


DIAGNOSIS_ONLY_BEGIN = "<PRIVILEGED_DIAGNOSIS>"
DIAGNOSIS_ONLY_END = "</PRIVILEGED_DIAGNOSIS>"


def build_diagnosis_only_privilege(stage: str, discrepancy: str) -> str:
    return (
        f"{DIAGNOSIS_ONLY_BEGIN}\n"
        "\n"
        "This is training-time privileged feedback about the already-sampled\n"
        "student trajectory.\n"
        "\n"
        "First broken evidence-chain interface:\n"
        f"{stage}\n"
        "\n"
        "Diagnosis:\n"
        f"{discrepancy}\n"
        "\n"
        f"{DIAGNOSIS_ONLY_END}"
    )


GT_ONLY_TEMPLATE = (
    "\n\nThe verified final answer for this question is provided below.\n"
    "\n"
    "<reference_answer>\n"
    "{gt_answer}\n"
    "</reference_answer>\n"
    "\n"
    "Use this answer as a target when solving the question from the image. "
    "Develop the reasoning yourself and use the available tools when useful. "
    "Show how the visual evidence supports the answer, following the reasoning, "
    "tool-use, and final-answer format specified in the original instructions.\n"
)


def build_gt_only_privilege(gt_answer: str) -> str:
    return GT_ONLY_TEMPLATE.format(gt_answer=str(gt_answer or ""))
