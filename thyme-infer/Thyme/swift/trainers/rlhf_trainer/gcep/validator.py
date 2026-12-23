from __future__ import annotations

import os
from typing import Any, Optional

try:
    from .group_types import GCEPGroupType
except ImportError:  # pragma: no cover
    import sys as _sys

    _d = os.path.dirname(os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    from group_types import GCEPGroupType

VALID_STAGES = ("CORRECT", "ACQUIRE", "READ", "GROUND", "OTHER")
ORIGINAL_STATE_ID = "ORIGINAL_STATE"
ORIGINAL_IMAGE_ID = "ORIGINAL_IMAGE"


def _sget(state: Any, key: str, default: Any = None) -> Any:
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def _default_original_state() -> dict[str, Any]:
    return {
        "state_id": ORIGINAL_STATE_ID,
        "rollout_id": None,
        "end_turn": -1,
        "tool_rounds": 0,
        "cumulative_code_tokens": 0,
        "new_image_ids": (),
        "available_image_ids": (ORIGINAL_IMAGE_ID,),
    }


def collect_states(evidence_states_by_rollout: Any):
    states: dict[str, Any] = {}
    owner: dict[str, Optional[str]] = {}
    if evidence_states_by_rollout:
        items = (
            evidence_states_by_rollout.items()
            if isinstance(evidence_states_by_rollout, dict)
            else evidence_states_by_rollout
        )
        for rollout_key, state_list in items:
            for state in state_list or []:
                state_id = _sget(state, "state_id")
                if not state_id:
                    continue
                states[str(state_id)] = state
                if str(state_id) == ORIGINAL_STATE_ID:
                    owner[str(state_id)] = None
                else:
                    rollout_id = _sget(state, "rollout_id", None)
                    if rollout_id is None and rollout_key not in (None, ORIGINAL_STATE_ID):
                        rollout_id = rollout_key
                    owner[str(state_id)] = None if rollout_id is None else str(rollout_id)
    if ORIGINAL_STATE_ID not in states:
        states[ORIGINAL_STATE_ID] = _default_original_state()
        owner[ORIGINAL_STATE_ID] = None
    return states, owner


def _known_image_ids(states: dict[str, Any]) -> set:
    known = {ORIGINAL_IMAGE_ID}
    for state in states.values():
        for field in ("available_image_ids", "new_image_ids"):
            for image_id in _sget(state, field, ()) or ():
                known.add(str(image_id))
    return known


def reconcile_diagnoses_with_vqa(
    obj: Any,
    evidence_states_by_rollout: Any,
    vqa_norms: dict[str, int],
) -> int:
    if not isinstance(obj, dict):
        return 0
    diagnoses = obj.get("rollout_diagnoses")
    sufficient_states = obj.get("sufficient_states")
    if not isinstance(diagnoses, list) or not isinstance(sufficient_states, list):
        return 0

    states, owner = collect_states(evidence_states_by_rollout)
    sufficient_by_rollout: dict[str, bool] = {}
    for entry in sufficient_states:
        if not isinstance(entry, dict):
            continue
        sid = entry.get("state_id")
        if not isinstance(sid, str) or sid not in states:
            continue
        rid = owner.get(sid)
        if rid is not None:
            sufficient_by_rollout[str(rid)] = True

    n_fixed = 0
    for diag in diagnoses:
        if not isinstance(diag, dict):
            continue
        rid = diag.get("rollout_id")
        stage = diag.get("stage")
        vqa = vqa_norms.get(rid, vqa_norms.get(str(rid)))
        if vqa is None or not isinstance(stage, str):
            continue
        own_suff = bool(sufficient_by_rollout.get(str(rid)))
        new_stage = stage
        if vqa == 1 and stage != "CORRECT":
            new_stage = "CORRECT"
        elif vqa == 0 and stage == "CORRECT":
            new_stage = "READ" if own_suff else "ACQUIRE"
        elif vqa == 0 and stage == "ACQUIRE" and own_suff:
            new_stage = "READ"
        elif vqa == 0 and stage in ("READ", "GROUND") and not own_suff:
            new_stage = "ACQUIRE"
        if new_stage != stage:
            diag["stage"] = new_stage
            n_fixed += 1
    return n_fixed


def _validate_structural(
    obj: Any,
    states: dict[str, Any],
    known_images: set,
    vqa_norms: dict[str, int],
) -> tuple[bool, str, Optional[dict[str, Any]]]:
    def fail(check_no: int, detail: str) -> tuple[bool, str, None]:
        return False, f"GCEP_INVALID: check{check_no}: {detail}", None

    if not isinstance(obj, dict):
        return fail(1, "judge output is not a JSON object")
    applicable = obj.get("applicable")
    if not isinstance(applicable, bool):
        return fail(1, "field 'applicable' missing or not boolean")
    if not applicable:
        return False, "GCEP_NOT_APPLICABLE", None
    sufficient_states = obj.get("sufficient_states")
    reading = obj.get("reading")
    grounding = obj.get("grounding")
    diagnoses = obj.get("rollout_diagnoses")
    if not isinstance(sufficient_states, list):
        return fail(1, "field 'sufficient_states' missing or not a list")
    if not isinstance(reading, dict):
        return fail(1, "field 'reading' missing or not an object")
    if not isinstance(grounding, dict):
        return fail(1, "field 'grounding' missing or not an object")
    if not isinstance(diagnoses, list):
        return fail(1, "field 'rollout_diagnoses' missing or not a list")
    for entry in sufficient_states:
        if not isinstance(entry, dict) or not isinstance(entry.get("state_id"), str):
            return fail(1, "sufficient_states entry missing string 'state_id'")
        if not isinstance(entry.get("support_image_ids"), list) or not all(
            isinstance(x, str) for x in entry["support_image_ids"]
        ):
            return fail(1, "sufficient_states entry 'support_image_ids' must be list[str]")
    for diag in diagnoses:
        if not isinstance(diag, dict) or not isinstance(diag.get("rollout_id"), str):
            return fail(1, "rollout_diagnoses entry missing string 'rollout_id'")
        if diag.get("stage") not in VALID_STAGES:
            return fail(1, f"invalid diagnosis stage: {diag.get('stage')!r}")
        if not isinstance(diag.get("discrepancy", ""), str):
            return fail(1, "diagnosis 'discrepancy' must be a string")

    for entry in sufficient_states:
        if entry["state_id"] not in states:
            return fail(2, f"unknown state_id: {entry['state_id']}")

    state_ids = [entry["state_id"] for entry in sufficient_states]
    if len(set(state_ids)) != len(state_ids):
        return fail(3, "duplicate state_id in sufficient_states")

    for entry in sufficient_states:
        support = entry["support_image_ids"]
        if not support:
            return fail(4, f"empty support_image_ids for state {entry['state_id']}")
        for image_id in support:
            if image_id not in known_images:
                return fail(5, f"unknown image_id: {image_id}")
        available = {str(x) for x in (_sget(states[entry["state_id"]], "available_image_ids", ()) or ())}
        for image_id in support:
            if image_id not in available:
                return fail(
                    6,
                    f"support image {image_id} not in available_image_ids of "
                    f"state {entry['state_id']}",
                )

    expected_rollouts = {str(r) for r in vqa_norms.keys()}
    diag_rollouts = [diag["rollout_id"] for diag in diagnoses]
    if len(set(diag_rollouts)) != len(diag_rollouts):
        return fail(7, "duplicate rollout_id in rollout_diagnoses")
    if set(diag_rollouts) != expected_rollouts:
        return fail(
            7,
            f"diagnoses cover {sorted(set(diag_rollouts))}, "
            f"expected exactly {sorted(expected_rollouts)}",
        )

    ctx = {
        "sufficient_states": sufficient_states,
        "reading": reading,
        "grounding": grounding,
        "diagnoses": diagnoses,
    }
    return True, "OK", ctx


def _sufficient_by_rollout(ctx: dict[str, Any], owner: dict[str, Optional[str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for entry in ctx["sufficient_states"]:
        rid = owner.get(entry["state_id"])
        if rid is not None:
            out.setdefault(rid, []).append(entry["state_id"])
    return out


def _check_reading_grounding(ctx: dict[str, Any]) -> tuple[bool, str]:
    for field in ("query_slot", "observed_value", "visual_fact"):
        value = ctx["reading"].get(field)
        if not isinstance(value, str) or not value.strip():
            return False, f"GCEP_INVALID: check13: reading.{field} empty"
    rule = ctx["grounding"].get("rule")
    if not isinstance(rule, str) or not rule.strip():
        return False, "GCEP_INVALID: check14: grounding.rule empty"
    return True, "OK"


def _validate_semantic_mixed(
    ctx: dict[str, Any],
    owner: dict[str, Optional[str]],
    vqa_norms: dict[str, int],
) -> tuple[bool, str]:
    def fail(check_no: int, detail: str) -> tuple[bool, str]:
        return False, f"GCEP_INVALID: check{check_no}: {detail}"

    sufficient_by_rollout = _sufficient_by_rollout(ctx, owner)
    any_positive_sufficient = False
    for diag in ctx["diagnoses"]:
        rid = diag["rollout_id"]
        stage = diag["stage"]
        vqa = vqa_norms.get(rid, vqa_norms.get(str(rid)))
        own_sufficient = bool(sufficient_by_rollout.get(rid))
        if vqa == 1 and stage != "CORRECT":
            return fail(8, f"rollout {rid} has vqa_norm=1 but stage={stage}")
        if vqa == 0 and stage == "CORRECT":
            return fail(9, f"rollout {rid} has vqa_norm=0 but stage=CORRECT")
        if stage == "ACQUIRE" and own_sufficient:
            return fail(
                10,
                f"rollout {rid} diagnosed ACQUIRE but owns sufficient state(s) "
                f"{sufficient_by_rollout[rid]}",
            )
        if stage in ("READ", "GROUND") and not own_sufficient:
            return fail(
                11,
                f"rollout {rid} diagnosed {stage} but owns no sufficient state",
            )

    for entry in ctx["sufficient_states"]:
        rid = owner.get(entry["state_id"])
        if rid is None:
            any_positive_sufficient = True
            break
        if vqa_norms.get(rid, vqa_norms.get(str(rid))) == 1:
            any_positive_sufficient = True
            break
    if not any_positive_sufficient:
        return fail(
            12,
            "no sufficient state from ORIGINAL_STATE or any vqa_norm=1 rollout",
        )

    return _check_reading_grounding(ctx)


def _validate_semantic_all_correct(
    ctx: dict[str, Any],
    owner: dict[str, Optional[str]],
    vqa_norms: dict[str, int],
) -> tuple[bool, str]:
    def fail(check_no: int, detail: str) -> tuple[bool, str]:
        return False, f"GCEP_INVALID: check{check_no}: {detail}"

    for diag in ctx["diagnoses"]:
        rid = diag["rollout_id"]
        stage = diag["stage"]
        vqa = vqa_norms.get(rid, vqa_norms.get(str(rid)))
        if vqa == 1 and stage != "CORRECT":
            return fail(8, f"rollout {rid} has vqa_norm=1 but stage={stage}")
        if stage == "CORRECT" and str(diag.get("discrepancy", "")).strip():
            return fail(
                15,
                f"rollout {rid} stage=CORRECT but discrepancy non-empty: "
                f"{diag.get('discrepancy')!r}",
            )

    any_sufficient = False
    for entry in ctx["sufficient_states"]:
        rid = owner.get(entry["state_id"])
        if rid is None or vqa_norms.get(rid, vqa_norms.get(str(rid))) == 1:
            any_sufficient = True
            break
    if not any_sufficient:
        return fail(12, "no sufficient state from ORIGINAL_STATE or any correct rollout")

    return _check_reading_grounding(ctx)


def _validate_semantic_all_wrong(
    ctx: dict[str, Any],
    owner: dict[str, Optional[str]],
    vqa_norms: dict[str, int],
) -> tuple[bool, str]:
    def fail(check_no: int, detail: str) -> tuple[bool, str]:
        return False, f"GCEP_INVALID: check{check_no}: {detail}"

    sufficient_by_rollout = _sufficient_by_rollout(ctx, owner)
    original_sufficient = any(
        entry["state_id"] == ORIGINAL_STATE_ID for entry in ctx["sufficient_states"]
    )
    for diag in ctx["diagnoses"]:
        rid = diag["rollout_id"]
        stage = diag["stage"]
        vqa = vqa_norms.get(rid, vqa_norms.get(str(rid)))
        own_sufficient = bool(sufficient_by_rollout.get(rid)) or original_sufficient
        if vqa == 0 and stage == "CORRECT":
            return fail(9, f"rollout {rid} has vqa_norm=0 but stage=CORRECT")
        if stage == "ACQUIRE" and own_sufficient:
            return fail(
                10,
                f"rollout {rid} diagnosed ACQUIRE but sufficient evidence is available "
                f"(own={sufficient_by_rollout.get(rid)}, original={original_sufficient})",
            )
        if stage in ("READ", "GROUND") and not own_sufficient:
            return fail(
                11,
                f"rollout {rid} diagnosed {stage} but owns no sufficient state",
            )

    return _check_reading_grounding(ctx)


def validate_judge_output(
    obj: Any,
    group_type: Any,
    evidence_states_by_rollout: Any,
    vqa_norms: dict[str, int],
) -> tuple[bool, str]:
    if not isinstance(group_type, GCEPGroupType):
        group_type = GCEPGroupType(str(group_type))
    states, owner = collect_states(evidence_states_by_rollout)
    known_images = _known_image_ids(states)
    ok, reason, ctx = _validate_structural(obj, states, known_images, vqa_norms)
    if not ok:
        return ok, reason
    if group_type == GCEPGroupType.MIXED:
        return _validate_semantic_mixed(ctx, owner, vqa_norms)
    if group_type == GCEPGroupType.ALL_CORRECT:
        return _validate_semantic_all_correct(ctx, owner, vqa_norms)
    if group_type == GCEPGroupType.ALL_WRONG:
        return _validate_semantic_all_wrong(ctx, owner, vqa_norms)
    return False, f"GCEP_INVALID: unknown group_type: {group_type!r}"


def validate_gcep_output(
    obj: Any,
    evidence_states_by_rollout: Any,
    vqa_norms: dict[str, int],
) -> tuple[bool, str]:
    return validate_judge_output(
        obj, GCEPGroupType.MIXED, evidence_states_by_rollout, vqa_norms
    )
