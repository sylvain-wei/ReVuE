from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

try:
    from . import (
        anchor as _anchor,
        evidence_state as _evidence,
        group_types as _gtypes,
        judge_client as _judge,
        opd_losses as _opd,
        privilege as _privilege,
        rollout_archive as _archive,
        validator as _validator,
    )
except ImportError:  # pragma: no cover
    import sys as _sys

    _d = os.path.dirname(os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    import anchor as _anchor
    import evidence_state as _evidence
    import group_types as _gtypes
    import judge_client as _judge
    import opd_losses as _opd
    import privilege as _privilege
    import rollout_archive as _archive
    import validator as _validator

GCEPGroupType = _gtypes.GCEPGroupType

GCEP_TRAINING_MODES = (
    "vanilla_grpo",
    "strong_opd_clean",
    "strong_opd_gcep",
    "strong_opd_gcep_ps",
    "opsd_gcep",
    "grpo_gcep_opd",
    "grpo_gcep_ps_opd",
    "strong_opd_gcep_v2",
    "strong_opd_gcep_impact_v2",
    "strong_opd_gcep_combined_v2",
    "vision_opd_mt",
    "vzero_mt",
    "vad_mt",
    "strong_opd_gt_privilege",
)

_PRIVILEGE_MODES = frozenset(
    ("strong_opd_gcep", "strong_opd_gcep_ps", "opsd_gcep", "grpo_gcep_opd", "grpo_gcep_ps_opd",
     "strong_opd_gcep_v2", "strong_opd_gcep_impact_v2", "strong_opd_gcep_combined_v2",
     "strong_opd_gt_privilege")
)
_PS_MODES = frozenset(("strong_opd_gcep_ps", "grpo_gcep_ps_opd"))
_GRPO_MODES = frozenset(("grpo_gcep_opd", "grpo_gcep_ps_opd"))
_ALLGROUP_MODES = frozenset(("strong_opd_gcep_v2", "strong_opd_gcep_combined_v2"))
_IMPACT_MODES = frozenset(("strong_opd_gcep_impact_v2", "strong_opd_gcep_combined_v2"))
_MT_MODES = frozenset(("vision_opd_mt", "vzero_mt", "vad_mt"))
_IMPACT_ABLATION_MODES = frozenset(("", "mask_top20pp", "random_select20pp", "mask_low20pp", "mask_random20pp"))
_GT_PRIVILEGE_MODES = frozenset(("strong_opd_gt_privilege",))

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 6))
DEFAULT_STRONG_TEACHER_CKPT = "/path/to/teacher-checkpoint"
DEFAULT_SFT_TEACHER_CKPT = os.path.join(_REPO_ROOT, "thyme-infer", "checkpoints", "Thyme-SFT")

_NON_MODEL_KEYS = frozenset(
    (
        "logits_to_keep",
        "completion_mask",
        "ref_per_token_logps",
        "advantages",
        "old_per_token_logps",
        "truncated_mask",
        "gcep_teacher",
    )
)


@dataclass
class GCEPConfig:
    training_mode: str = "vanilla_grpo"
    teacher_ckpt: str = ""
    lambda_opd: float = 0.01
    topk: int = 32
    judge_concurrency: int = 4
    archive: bool = True
    experiment_id: str = ""
    teacher_device_map: str = ""
    teacher_attn: str = "sdpa"
    mt_evidence_bank: str = ""
    mt_topk: int = 100
    mt_alpha: float = 0.5
    mt_is_clip: float = 2.0
    vad_cap: float = 0.7
    vad_anchor_eta: float = 0.1
    vad_ridge: float = 1e-3
    vad_max_shift: float = 20.0
    vzero_gamma: float = 1.0
    vzero_alpha: float = 0.5
    vzero_wmin: float = 0.0
    vzero_wmax: float = 2.0
    vzero_eps: float = 1e-6
    vzero_clip: float = 0.2
    vzero_k1_clamp: float = 10.0
    impact_top_frac: float = 0.2
    impact_ablation: str = ""
    impact_ablation_seed: int = 42

    @property
    def is_mt_mode(self) -> bool:
        return self.training_mode in _MT_MODES

    @property
    def mt_kind(self) -> str:
        return self.training_mode if self.is_mt_mode else ""

    @classmethod
    def from_env(cls) -> "GCEPConfig":
        mode = os.getenv("GCEP_TRAINING_MODE", "vanilla_grpo").strip() or "vanilla_grpo"
        if mode not in GCEP_TRAINING_MODES:
            raise ValueError(
                f"GCEP_TRAINING_MODE={mode!r} 非法，可选: {list(GCEP_TRAINING_MODES)}"
            )
        if mode in _MT_MODES:
            raise ValueError(
                f"Training mode {mode!r} requires baseline modules and evidence-bank "
                "tools that are not included in this main-method release."
            )
        _abl = os.getenv("GCEP_IMPACT_ABLATION", "").strip()
        if _abl not in _IMPACT_ABLATION_MODES:
            raise ValueError(
                f"GCEP_IMPACT_ABLATION={_abl!r} 非法，可选: {sorted(_IMPACT_ABLATION_MODES)}"
            )
        return cls(
            training_mode=mode,
            teacher_ckpt=os.getenv("GCEP_TEACHER_CKPT", "").strip(),
            lambda_opd=float(os.getenv("GCEP_LAMBDA_OPD", "0.01")),
            topk=int(os.getenv("GCEP_TOPK", "32")),
            judge_concurrency=int(os.getenv("GCEP_JUDGE_CONCURRENCY", "4")),
            archive=bool(int(os.getenv("GCEP_ARCHIVE", "1"))),
            experiment_id=os.getenv("GCEP_EXPERIMENT_ID", os.getenv("RUN_ID", "")).strip(),
            teacher_device_map=os.getenv("GCEP_TEACHER_DEVICE_MAP", "").strip(),
            teacher_attn=os.getenv("GCEP_TEACHER_ATTN", "sdpa").strip(),
            mt_evidence_bank=os.getenv("GCEP_MT_EVIDENCE_BANK", "").strip(),
            mt_topk=int(os.getenv("GCEP_MT_TOPK", "100")),
            mt_alpha=float(os.getenv("GCEP_MT_ALPHA", "0.5")),
            mt_is_clip=float(os.getenv("GCEP_MT_IS_CLIP", "2.0")),
            vad_cap=float(os.getenv("GCEP_VAD_CAP", "0.7")),
            vad_anchor_eta=float(os.getenv("GCEP_VAD_ANCHOR_ETA", "0.1")),
            vad_ridge=float(os.getenv("GCEP_VAD_RIDGE", "0.001")),
            vad_max_shift=float(os.getenv("GCEP_VAD_MAX_SHIFT", "20.0")),
            vzero_gamma=float(os.getenv("GCEP_VZERO_GAMMA", "1.0")),
            vzero_alpha=float(os.getenv("GCEP_VZERO_ALPHA", "0.5")),
            vzero_wmin=float(os.getenv("GCEP_VZERO_WMIN", "0.0")),
            vzero_wmax=float(os.getenv("GCEP_VZERO_WMAX", "2.0")),
            vzero_eps=float(os.getenv("GCEP_VZERO_EPS", "0.000001")),
            vzero_clip=float(os.getenv("GCEP_VZERO_CLIP", "0.2")),
            vzero_k1_clamp=float(os.getenv("GCEP_VZERO_K1_CLAMP", "10.0")),
            impact_top_frac=float(os.getenv("GCEP_IMPACT_TOP_FRAC", "0.2")),
            impact_ablation=_abl,
            impact_ablation_seed=int(os.getenv("GCEP_IMPACT_ABLATION_SEED", "42")),
        )

    @property
    def enabled(self) -> bool:
        return self.training_mode != "vanilla_grpo"

    @property
    def use_grpo_loss(self) -> bool:
        return self.training_mode in _GRPO_MODES

    @property
    def use_privilege(self) -> bool:
        return self.training_mode in _PRIVILEGE_MODES

    @property
    def use_ps_weight(self) -> bool:
        return self.training_mode in _PS_MODES

    @property
    def use_all_group_types(self) -> bool:
        return self.training_mode in _ALLGROUP_MODES

    @property
    def use_impact_weight(self) -> bool:
        return self.training_mode in _IMPACT_MODES

    @property
    def is_gt_privilege_mode(self) -> bool:
        return self.training_mode in _GT_PRIVILEGE_MODES

    def resolve_teacher_ckpt(self) -> str:
        if self.teacher_ckpt:
            return self.teacher_ckpt
        if self.training_mode == "opsd_gcep":
            return DEFAULT_SFT_TEACHER_CKPT
        return DEFAULT_STRONG_TEACHER_CKPT


class FrozenTeacherLoader:
    def __init__(self, ckpt: str, device_map: str = "", attn: str = "sdpa", accelerator=None):
        self.ckpt = ckpt
        self.device_map = device_map
        self.attn = attn
        self.accelerator = accelerator
        self._model = None

    def load(self):
        if self._model is not None:
            return self._model
        from transformers import AutoModelForImageTextToText

        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device_map: Any = self.device_map or {"": f"cuda:{local_rank}"}

        from transformers.integrations import deepspeed as _hfds

        _saved_ref = getattr(_hfds, "_hf_deepspeed_config_weak_ref", None)
        model = None
        try:
            _hfds._hf_deepspeed_config_weak_ref = None
            try:
                model = AutoModelForImageTextToText.from_pretrained(
                    self.ckpt,
                    torch_dtype=torch.bfloat16,
                    device_map=device_map,
                    trust_remote_code=True,
                    attn_implementation=self.attn,
                )
            except ValueError:
                from transformers import AutoModelForCausalLM
                for _attn in (self.attn, "flash_attention_2", "eager"):
                    try:
                        model = AutoModelForCausalLM.from_pretrained(
                            self.ckpt,
                            torch_dtype=torch.bfloat16,
                            device_map=device_map,
                            trust_remote_code=True,
                            attn_implementation=_attn,
                        )
                        break
                    except ValueError:
                        continue
                else:
                    raise
                if "InternVL" in type(model).__name__ and getattr(model, "language_model", None) is not None:
                    from swift.llm.model.utils import use_submodel_func
                    use_submodel_func(model, "language_model")
        finally:
            _hfds._hf_deepspeed_config_weak_ref = _saved_ref

        model.eval()
        model.requires_grad_(False)
        self._model = model
        return model


def _filter_model_inputs(encoded_inputs: Dict[str, Any], model=None) -> Dict[str, Any]:
    fwd = {k: v for k, v in encoded_inputs.items() if k not in _NON_MODEL_KEYS}
    if model is not None:
        try:
            import inspect
            params = inspect.signature(model.forward).parameters
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                fwd = {k: v for k, v in fwd.items() if k in params}
        except (TypeError, ValueError):
            pass
    return fwd


@torch.no_grad()
def _internvl_teacher_forward(
    teacher_model, encoded_inputs: Dict[str, Any], img_ctx_id: int
):
    input_ids = encoded_inputs["input_ids"]
    lm = teacher_model.language_model
    emb = lm.get_input_embeddings()(input_ids)
    pixel_values = encoded_inputs.get("pixel_values")
    if pixel_values is not None:
        pixel_values = pixel_values.to(device=emb.device, dtype=emb.dtype)
        vit = teacher_model.extract_feature(pixel_values)
        B, N, C = emb.shape
        emb = emb.reshape(B * N, C)
        selected = input_ids.reshape(B * N).eq(img_ctx_id)
        n_sel = int(selected.sum().item())
        n_vit = int(vit.reshape(-1, C).shape[0])
        if n_sel != n_vit:
            raise RuntimeError(
                f"[GCEP] InternVL teacher 图像 token 数不一致：IMG_CONTEXT={n_sel} vs vit={n_vit}"
            )
        emb[selected] = vit.reshape(-1, C).to(device=emb.device, dtype=emb.dtype)
        emb = emb.reshape(B, N, C)
    kwargs: Dict[str, Any] = {}
    for key in ("attention_mask", "position_ids"):
        if encoded_inputs.get(key) is not None:
            kwargs[key] = encoded_inputs[key]
    return lm(inputs_embeds=emb, return_dict=True, **kwargs)


def _is_internvl_teacher(model) -> bool:
    return (
        "InternVL" in type(model).__name__
        and getattr(model, "language_model", None) is not None
        and callable(getattr(model, "extract_feature", None))
    )


def _resolve_img_ctx_id(trainer) -> int:
    proc = trainer.template.processor
    tok = getattr(proc, "tokenizer", proc)
    return int(tok.encode('<IMG_CONTEXT>', add_special_tokens=False)[0])


@torch.no_grad()
def _teacher_completion_logits(
    teacher_model, encoded_inputs: Dict[str, Any], logits_to_keep: int,
    img_ctx_id: Optional[int] = None,
) -> torch.Tensor:
    if _is_internvl_teacher(teacher_model):
        assert img_ctx_id is not None, "InternVL teacher 需要 img_ctx_id"
        outputs = _internvl_teacher_forward(teacher_model, encoded_inputs, img_ctx_id)
    else:
        fwd = _filter_model_inputs(encoded_inputs, teacher_model)
        outputs = teacher_model(**fwd)
    logits = outputs.logits
    comp = logits[:, -(logits_to_keep + 1):-1, :]
    return comp


@torch.no_grad()
def teacher_topk_logits(
    teacher_model,
    encoded_inputs: Dict[str, Any],
    logits_to_keep: int,
    topk: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    comp = _teacher_completion_logits(teacher_model, encoded_inputs, logits_to_keep)
    k_eff = min(int(topk), comp.shape[-1])
    topk_logits, topk_idx = comp.float().topk(k_eff, dim=-1)
    del comp
    return topk_idx, topk_logits


def student_completion_logits(trainer, model, inputs: Dict[str, Any]) -> Optional[torch.Tensor]:
    input_ids = inputs["input_ids"]
    logits_to_keep = inputs["logits_to_keep"]
    safe_max_len = int(os.getenv("LOGP_MAX_SEQ_LEN", "100000"))
    if input_ids.shape[1] > safe_max_len:
        return None
    fwd = _filter_model_inputs(inputs)
    with trainer._template_context(trainer.template):
        logits = model(**fwd).logits
    return logits[:, -(logits_to_keep + 1):-1, :]


def logps_from_student_logits(
    trainer, student_logits: torch.Tensor, inputs: Dict[str, Any]
) -> torch.Tensor:
    from trl.trainer.utils import selective_log_softmax

    logits_to_keep = inputs["logits_to_keep"]
    input_ids = inputs["input_ids"][:, -logits_to_keep:]
    return selective_log_softmax(student_logits / trainer.temperature, input_ids)


def mixed_group_flags(vqa_bin: Sequence[int], num_generations: int) -> List[bool]:
    ng = int(num_generations)
    flags = []
    for g in range(len(vqa_bin) // ng):
        s = sum(int(v) for v in vqa_bin[g * ng:(g + 1) * ng])
        flags.append(0 < s < ng)
    return flags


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


def build_privileged_rollout(rollout: Dict[str, Any], plan: Dict[str, Any]) -> Dict[str, Any]:
    import copy as _copy

    priv = _copy.deepcopy(rollout)
    cert_text = plan["certificate_text"]
    support_paths = list(plan.get("support_image_paths") or [])
    for k, ref in enumerate(support_paths):
        marker = _privilege.SUPPORT_IMAGE_MARKER_TEMPLATE.format(index=k, ref=ref)
        cert_text = cert_text.replace(marker, "<image>")
    messages = [dict(m) for m in priv.get("messages") or []]
    for m in messages:
        if isinstance(m.get("content"), list):
            m["content"] = [dict(seg) for seg in m["content"]]
    priv["messages"] = messages
    if cert_text.strip() or support_paths:
        _append_text_to_first_user(priv["messages"], "\n\n" + cert_text + "\n")
    if support_paths:
        images = list(priv.get("images") or [])
        support_items = [{"bytes": None, "path": p} for p in support_paths]
        priv["images"] = images[:1] + support_items + images[1:]
    return priv


def _assistant_content(rollout: Dict[str, Any]) -> str:
    for msg in reversed(rollout.get("messages") or []):
        if msg.get("role") == "assistant":
            c = msg.get("content")
            if isinstance(c, list):
                return "".join(seg.get("text", "") for seg in c if isinstance(seg, dict))
            return str(c or "")
    return ""


def _question_text(rollout: Dict[str, Any]) -> str:
    for msg in rollout.get("messages") or []:
        if msg.get("role") == "user":
            c = msg.get("content")
            if isinstance(c, list):
                return "".join(seg.get("text", "") for seg in c if isinstance(seg, dict))
            return str(c or "")
    return ""


def _solution_text(rollout: Dict[str, Any]) -> str:
    sol = rollout.get("solution", "")
    if isinstance(sol, (list, tuple)) and sol:
        sol = sol[0]
    return str(sol or "")


def _image_paths(rollout: Dict[str, Any]) -> List[str]:
    paths = []
    for img in rollout.get("images") or []:
        if isinstance(img, dict):
            paths.append(img.get("path") or "")
        else:
            paths.append(str(img))
    return paths


def _build_judge_rollout(
    rollout_id: str, rollout: Dict[str, Any], vqa: int
) -> Tuple[Dict[str, Any], List[Any], Dict[str, str]]:
    content = _assistant_content(rollout)
    paths = _image_paths(rollout)
    ev_images, states = _evidence.build_evidence_states(rollout_id, content, paths)
    image_id_to_path = {im.image_id: im.path for im in ev_images}
    turns = _evidence.parse_turns(content)
    judge_turns = []
    for turn in turns:
        tid = turn["turn_id"]
        sandbox_images = [
            {"image_id": im.image_id, "path": im.path}
            for im in ev_images
            if im.turn_id == tid and im.path
        ]
        state_after = states[tid + 1] if tid + 1 < len(states) else None
        judge_turns.append(
            {
                "turn_id": tid,
                "reasoning": turn["reasoning"],
                "code": turn["code"],
                "sandbox_stdout": turn["sandbox_stdout"],
                "sandbox_stderr": turn["sandbox_stderr"],
                "sandbox_status": turn["sandbox_status"],
                "sandbox_images": sandbox_images,
                "evidence_state": state_after,
            }
        )
    tail = _evidence.trailing_reasoning(content)
    if tail:
        judge_turns.append(
            {
                "turn_id": len(judge_turns),
                "reasoning": tail,
                "code": "",
                "sandbox_stdout": "",
                "sandbox_stderr": "",
                "sandbox_status": "none",
                "sandbox_images": [],
                "evidence_state": None,
            }
        )
    judge_rollout = {
        "rollout_id": rollout_id,
        "vqa_norm": int(vqa),
        "final_answer": _evidence.extract_final_answer(content),
        "turns": judge_turns,
    }
    return judge_rollout, states, image_id_to_path


def _build_group_judge_request(
    group_rollouts: List[Dict[str, Any]],
    group_vqa: List[int],
    rollout_ids: List[str],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str], Dict[str, int]]:
    judge_rollouts = []
    states_by_rollout: Dict[str, Any] = {}
    image_id_to_path: Dict[str, str] = {}
    vqa_norms: Dict[str, int] = {}
    for rid, ro, v in zip(rollout_ids, group_rollouts, group_vqa):
        jr, states, id2path = _build_judge_rollout(rid, ro, v)
        judge_rollouts.append(jr)
        states_by_rollout[rid] = states
        image_id_to_path.update(id2path)
        vqa_norms[rid] = int(v)
    request = {
        "question": _question_text(group_rollouts[0]),
        "options": None,
        "reference_answer": _solution_text(group_rollouts[0]),
        "original_image_path_or_url": (_image_paths(group_rollouts[0]) or [None])[0],
        "rollouts": judge_rollouts,
    }
    return request, states_by_rollout, image_id_to_path, vqa_norms


def _postprocess_group_judge(
    obj: Optional[Dict[str, Any]],
    states_by_rollout: Dict[str, Any],
    image_id_to_path: Dict[str, str],
    vqa_norms: Dict[str, int],
    rollout_ids: List[str],
    n: int,
    group_type: Any = GCEPGroupType.MIXED,
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, Any]]:
    if not isinstance(group_type, GCEPGroupType):
        group_type = GCEPGroupType(str(group_type))
    plans: List[Optional[Dict[str, Any]]] = [None] * n
    stats: Dict[str, Any] = {}
    try:
        stats["judged_groups"] = 1
        if obj is None:
            return plans, stats

        if group_type == GCEPGroupType.MIXED:
            n_reconciled = _validator.reconcile_diagnoses_with_vqa(
                obj, states_by_rollout, vqa_norms
            )
            if n_reconciled:
                stats["stage_reconciled"] = n_reconciled

        ok, reason = _validator.validate_judge_output(
            obj, group_type, states_by_rollout, vqa_norms
        )
        if not ok:
            stats["judge_invalid"] = 0 if reason == "GCEP_NOT_APPLICABLE" else 1
            stats["judge_not_applicable"] = 1 if reason == "GCEP_NOT_APPLICABLE" else 0
            return plans, stats
        stats["judge_valid_groups"] = 1

        diagnoses = {d["rollout_id"]: d for d in obj.get("rollout_diagnoses") or []}
        for d in diagnoses.values():
            stage = str(d.get("stage", "")).lower()
            if stage in ("correct", "acquire", "read", "ground", "other"):
                stats[f"diagnosis_{stage}"] = stats.get(f"diagnosis_{stage}", 0) + 1

        entries = _anchor.build_sufficient_entries(obj, states_by_rollout)
        group_gold = _anchor.select_group_gold(entries, vqa_norms)
        if group_gold is None:
            return plans, stats

        reading = obj["reading"]
        grounding_rule = obj["grounding"]["rule"]
        for idx, rid in enumerate(rollout_ids):
            anchor_entry = _anchor.select_rollout_anchor(rid, entries, group_gold)
            if anchor_entry is None:
                continue
            own = anchor_entry.get("rollout_id") == rid
            stats["own_anchor"] = stats.get("own_anchor", 0) + (1 if own else 0)
            stats["group_gold_fallback"] = stats.get("group_gold_fallback", 0) + (0 if own else 1)
            acq_mode = _anchor.acquisition_mode(anchor_entry)
            support_paths = [
                image_id_to_path[iid]
                for iid in anchor_entry.get("support_image_ids") or []
                if iid in image_id_to_path and image_id_to_path[iid]
            ]
            diag = diagnoses.get(rid, {})
            cert_text, support_refs = _privilege.build_privilege_certificate(
                query_slot=reading["query_slot"],
                anchor_state_id=anchor_entry["state_id"],
                acq_mode=acq_mode,
                observed_value=reading["observed_value"],
                visual_fact=reading["visual_fact"],
                grounding_rule=grounding_rule,
                diagnosis_stage=str(diag.get("stage", "OTHER")),
                discrepancy=str(diag.get("discrepancy", "")),
                support_images=support_paths,
            )
            plans[idx] = {
                "certificate_text": cert_text,
                "support_image_paths": list(support_refs),
                "anchor_state_id": anchor_entry["state_id"],
                "acq_mode": acq_mode,
                "used_own_anchor": bool(own),
                "privilege_type": "full_certificate",
                "group_type": group_type.value,
                "diagnosis_stage": str(diag.get("stage", "OTHER")),
                "discrepancy": str(diag.get("discrepancy", "")),
            }
    except Exception:
        return [None] * n, stats
    return plans, stats


def _postprocess_all_wrong(
    obj: Optional[Dict[str, Any]],
    states_by_rollout: Dict[str, Any],
    vqa_norms: Dict[str, int],
    rollout_ids: List[str],
    n: int,
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, Any]]:
    plans: List[Optional[Dict[str, Any]]] = [None] * n
    stats: Dict[str, Any] = {}
    try:
        stats["judged_groups"] = 1
        if obj is None:
            return plans, stats

        ok, reason = _validator.validate_judge_output(
            obj, GCEPGroupType.ALL_WRONG, states_by_rollout, vqa_norms
        )
        if not ok:
            stats["judge_invalid"] = 0 if reason == "GCEP_NOT_APPLICABLE" else 1
            stats["judge_not_applicable"] = 1 if reason == "GCEP_NOT_APPLICABLE" else 0
            return plans, stats
        stats["judge_valid_groups"] = 1

        diagnoses = {d["rollout_id"]: d for d in obj.get("rollout_diagnoses") or []}
        for d in diagnoses.values():
            stage = str(d.get("stage", "")).lower()
            if stage in ("correct", "acquire", "read", "ground", "other"):
                stats[f"diagnosis_{stage}"] = stats.get(f"diagnosis_{stage}", 0) + 1

        for idx, rid in enumerate(rollout_ids):
            diag = diagnoses.get(rid)
            if diag is None:
                continue
            stage = str(diag.get("stage", "OTHER"))
            discrepancy = str(diag.get("discrepancy", ""))
            plans[idx] = {
                "certificate_text": _privilege.build_diagnosis_only_privilege(
                    stage, discrepancy
                ),
                "support_image_paths": [],
                "privilege_type": "diagnosis_only",
                "group_type": GCEPGroupType.ALL_WRONG.value,
                "diagnosis_stage": stage,
                "discrepancy": discrepancy,
            }
    except Exception:
        return [None] * n, stats
    return plans, stats


def _build_gt_privilege_plans(
    all_inputs: Sequence[Dict[str, Any]],
) -> List[Optional[Dict[str, Any]]]:
    plans: List[Optional[Dict[str, Any]]] = []
    for rollout in all_inputs:
        solution = _solution_text(rollout)
        if solution.strip():
            plans.append(
                {
                    "certificate_text": _privilege.build_gt_only_privilege(solution),
                    "support_image_paths": [],
                    "privilege_type": "gt_only",
                    "group_type": None,
                }
            )
        else:
            plans.append(None)
    return plans


def compute_group_privilege_plans(
    all_inputs: List[Dict[str, Any]],
    vqa_bin: Sequence[int],
    num_generations: int,
    config: GCEPConfig,
    is_main: bool,
    logger=None,
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, float], Dict[str, Any]]:
    n = len(all_inputs)
    plans: List[Optional[Dict[str, Any]]] = [None] * n
    ng = int(num_generations)
    n_groups = n // ng if ng > 0 else 0

    if n_groups > 0:
        gtypes: List[Optional[GCEPGroupType]] = list(
            _gtypes.classify_group_types(vqa_bin, ng)
        )
    else:
        gtypes = []
    if config.use_all_group_types:
        judged_mask = [gt is not None for gt in gtypes]
    else:
        judged_mask = [gt == GCEPGroupType.MIXED for gt in gtypes]

    n_by_type = {
        t: sum(1 for gt in gtypes if gt == t)
        for t in (GCEPGroupType.ALL_CORRECT, GCEPGroupType.MIXED, GCEPGroupType.ALL_WRONG)
    }
    n_judgeable = sum(judged_mask)
    rollout_group_types: List[Optional[str]] = []
    for gt in gtypes:
        rollout_group_types.extend([gt.value if gt is not None else None] * ng)
    group_meta: Dict[str, Any] = {
        "judge_records": [],
        "rollout_group_types": rollout_group_types,
    }

    stats: Dict[str, float] = {
        "all_correct_group_ratio": (n_by_type[GCEPGroupType.ALL_CORRECT] / n_groups) if n_groups else 0.0,
        "mixed_group_ratio": (n_by_type[GCEPGroupType.MIXED] / n_groups) if n_groups else 0.0,
        "all_wrong_group_ratio": (n_by_type[GCEPGroupType.ALL_WRONG] / n_groups) if n_groups else 0.0,
        "judge_valid_ratio": 0.0,
        "judge_applicable_ratio": 0.0,
        "all_correct_judge_valid_ratio": 0.0,
        "mixed_judge_valid_ratio": 0.0,
        "all_wrong_judge_valid_ratio": 0.0,
        "own_anchor_ratio": 0.0,
        "group_gold_fallback_ratio": 0.0,
        "stage_reconciled_count": 0.0,
        "judge_latency_sec": 0.0,
        "full_certificate_rollout_ratio": 0.0,
        "diagnosis_only_rollout_ratio": 0.0,
    }
    for stage in ("correct", "acquire", "read", "ground", "other"):
        stats[f"diagnosis_{stage}_count"] = 0.0

    need_judge = config.use_privilege and n_judgeable > 0 and not config.is_gt_privilege_mode
    if config.is_gt_privilege_mode:
        plans = _build_gt_privilege_plans(all_inputs)
        if logger is not None and all(p is None for p in plans):
            logger.warning(
                "[GCEP] GT privilege: 本 batch 全部 rollout 缺 solution，"
                "privilege 为空（该步等价 clean OPD）"
            )
    if need_judge:
        if is_main:
            agg: Dict[str, float] = {}
            judge_records: List[Dict[str, Any]] = []
            try:
                group_meta_list = []
                judge_requests = []
                for g, gt in enumerate(gtypes):
                    if not judged_mask[g]:
                        continue
                    sl = slice(g * ng, (g + 1) * ng)
                    if any(all_inputs[k].get('traj_invalid') for k in range(sl.start, sl.stop)):
                        agg["traj_judge_skipped_groups"] = agg.get("traj_judge_skipped_groups", 0.0) + 1.0
                        continue
                    rids = [f"R{g * ng + i}" for i in range(ng)]
                    request, states_by, id2path, vqa_norms = _build_group_judge_request(
                        all_inputs[sl], [int(v) for v in vqa_bin[sl]], rids
                    )
                    request["group_type"] = gt.value
                    judge_requests.append(request)
                    group_meta_list.append((g, gt, sl, rids, states_by, id2path, vqa_norms))

                t0 = time.time()
                judge_objs = _judge.judge_groups(
                    judge_requests,
                    concurrency=config.judge_concurrency,
                ) if judge_requests else []
                judge_latency = time.time() - t0

                for (g, gt, sl, rids, states_by, id2path, vqa_norms), obj in zip(group_meta_list, judge_objs):
                    if gt == GCEPGroupType.ALL_WRONG:
                        group_plans, gstats = _postprocess_all_wrong(
                            obj, states_by, vqa_norms, rids, ng
                        )
                    else:
                        group_plans, gstats = _postprocess_group_judge(
                            obj, states_by, id2path, vqa_norms, rids, ng,
                            group_type=gt,
                        )
                    plans[sl] = group_plans
                    for k, v in gstats.items():
                        agg[k] = agg.get(k, 0.0) + float(v)
                    agg[f"{gt.value}_judged_groups"] = agg.get(f"{gt.value}_judged_groups", 0.0) + 1.0
                    agg[f"{gt.value}_judge_valid_groups"] = (
                        agg.get(f"{gt.value}_judge_valid_groups", 0.0)
                        + float(gstats.get("judge_valid_groups", 0))
                    )
                    judge_records.append(
                        {
                            "group_index": g,
                            "group_type": gt.value,
                            "judge_valid": bool(gstats.get("judge_valid_groups", 0)),
                            "judge_not_applicable": bool(gstats.get("judge_not_applicable", 0)),
                            "judge_invalid": bool(gstats.get("judge_invalid", 0)),
                            "stage_reconciled": int(gstats.get("stage_reconciled", 0)),
                            "num_privileged_rollouts": sum(1 for p in group_plans if p is not None),
                            "judge_output": obj,
                        }
                    )
                if judge_requests:
                    agg["judge_latency_sec"] = agg.get("judge_latency_sec", 0.0) + judge_latency / len(judge_requests)
            except Exception as exc:
                if logger is not None:
                    logger.warning(f"[GCEP] group pipeline failed, fallback all clean: {exc}")
                plans = [None] * n
                agg = {}
                judge_records = []
            judged = agg.get("judged_groups", 0.0)
            stats["judge_valid_ratio"] = (
                agg.get("judge_valid_groups", 0.0) / judged if judged else 0.0
            )
            stats["judge_applicable_ratio"] = (
                1.0 - agg.get("judge_not_applicable", 0.0) / judged if judged else 0.0
            )
            for t in (GCEPGroupType.ALL_CORRECT, GCEPGroupType.MIXED, GCEPGroupType.ALL_WRONG):
                t_judged = agg.get(f"{t.value}_judged_groups", 0.0)
                stats[f"{t.value}_judge_valid_ratio"] = (
                    agg.get(f"{t.value}_judge_valid_groups", 0.0) / t_judged if t_judged else 0.0
                )
            stats["own_anchor_ratio"] = (
                agg.get("own_anchor", 0.0) / n_judgeable / ng if n_judgeable else 0.0
            )
            stats["group_gold_fallback_ratio"] = (
                agg.get("group_gold_fallback", 0.0) / n_judgeable / ng if n_judgeable else 0.0
            )
            for stage in ("correct", "acquire", "read", "ground", "other"):
                stats[f"diagnosis_{stage}_count"] = agg.get(f"diagnosis_{stage}", 0.0)
            stats["stage_reconciled_count"] = agg.get("stage_reconciled", 0.0)
            if agg.get("judge_latency_sec"):
                stats["judge_latency_sec"] = agg["judge_latency_sec"] / max(judged, 1.0)
            group_meta["judge_records"] = judge_records
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                from accelerate.utils import broadcast_object_list

                payload = [plans, stats, group_meta]
                broadcast_object_list(payload)
                plans, stats, group_meta = payload
        except Exception as exc:
            if logger is not None:
                logger.warning(f"[GCEP] broadcast failed, fallback all clean: {exc}")
            plans, stats = [None] * n, {}
            group_meta = {"judge_records": [], "rollout_group_types": rollout_group_types}

    n_priv = sum(1 for p in plans if p is not None)
    n_full = sum(1 for p in plans if p is not None and p.get("privilege_type") == "full_certificate")
    n_diag = sum(1 for p in plans if p is not None and p.get("privilege_type") == "diagnosis_only")
    stats["clean_fallback_ratio"] = 1.0 - (n_priv / n) if n else 0.0
    stats["privilege_rollout_ratio"] = (n_priv / n) if n else 0.0
    stats["full_certificate_rollout_ratio"] = (n_full / n) if n else 0.0
    stats["diagnosis_only_rollout_ratio"] = (n_diag / n) if n else 0.0
    return plans, stats, group_meta


@torch.no_grad()
def _sampled_token_logprobs(
    logits_row: torch.Tensor, token_ids: torch.Tensor, chunk: int = 512
) -> torch.Tensor:
    T = logits_row.shape[0]
    out = torch.empty(T, dtype=torch.float32, device=logits_row.device)
    for s in range(0, T, int(chunk)):
        sl = logits_row[s:s + chunk].float()
        lse = torch.logsumexp(sl, dim=-1)
        gathered = sl.gather(-1, token_ids[s:s + chunk].unsqueeze(-1)).squeeze(-1)
        out[s:s + chunk] = gathered - lse
        del sl, lse, gathered
    return out.detach()


def gcep_build_teacher_targets(
    trainer,
    teacher_model,
    batch: List[Dict[str, Any]],
    batch_encoded_inputs: Dict[str, Any],
    plans: Sequence[Optional[Dict[str, Any]]],
    config: GCEPConfig,
    traj_invalid: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    if config.is_mt_mode:
        try:
            from . import mt_teacher as _mt
        except ImportError:
            import mt_teacher as _mt
        return _mt.mt_build_teacher_targets(
            trainer, teacher_model, batch, batch_encoded_inputs, plans, config,
            traj_invalid=traj_invalid)
    from swift.llm import to_device

    t0 = time.time()
    ltk = int(batch_encoded_inputs["logits_to_keep"])
    student_ids = batch_encoded_inputs["input_ids"][:, -ltk:]
    bs = student_ids.shape[0]
    device = student_ids.device
    topk = int(config.topk)

    result: Dict[str, Any] = {
        "used_privilege": [False] * bs,
        "mismatch": 0,
        "teacher_forward_sec": 0.0,
        "impact_rows": [None] * bs,
        "student_token_ids": student_ids,
        "traj_invalid": (list(traj_invalid) if traj_invalid is not None else None),
        "row_meta": [
            {
                "privilege_type": (plans[j].get("privilege_type") if j < len(plans) and plans[j] else None),
                "group_type": (plans[j].get("group_type") if j < len(plans) and plans[j] else None),
            }
            for j in range(bs)
        ],
    }
    try:
        clean_full = _teacher_completion_logits(
            teacher_model, batch_encoded_inputs, ltk,
            img_ctx_id=_resolve_img_ctx_id(trainer))
        clean_top_logits, clean_idx = clean_full.float().topk(min(topk, clean_full.shape[-1]), dim=-1)
    except Exception as exc:
        raise RuntimeError(f"[GCEP] teacher clean forward failed: {exc}") from exc

    target_idx = clean_idx.clone()
    target_logits = clean_top_logits.clone()
    union_idx_rows: List[Optional[torch.Tensor]] = [None] * bs
    union_priv_rows: List[Optional[torch.Tensor]] = [None] * bs
    union_clean_rows: List[Optional[torch.Tensor]] = [None] * bs

    priv_rows = [j for j in range(bs) if j < len(plans) and plans[j] is not None]
    priv_full = None
    priv_encoded = None
    priv_top_logits = priv_idx = None
    if config.use_privilege and priv_rows:
        try:
            priv_rollouts = [build_privileged_rollout(batch[j], plans[j]) for j in priv_rows]
            with trainer._template_context(trainer.template):
                enc = [trainer.template.encode(r) for r in priv_rollouts]
                priv_encoded = to_device(trainer.template.data_collator(enc), trainer.model.device)
            priv_labels = priv_encoded.pop("labels")
            ltk_p = int(
                (priv_labels.shape[-1] - torch.ne(priv_labels, -100).int().argmax(-1)).max().item()
            )
            priv_full = _teacher_completion_logits(
                teacher_model, priv_encoded, ltk_p,
                img_ctx_id=_resolve_img_ctx_id(trainer))
            priv_top_logits, priv_idx = priv_full.float().topk(
                min(topk, priv_full.shape[-1]), dim=-1
            )
            priv_ids = priv_encoded["input_ids"][:, -ltk_p:]
            for k, j in enumerate(priv_rows):
                if ltk_p != ltk or not torch.equal(priv_ids[k, -ltk:], student_ids[j]):
                    result["mismatch"] += 1
                    continue
                target_idx[j] = priv_idx[k, -ltk:]
                target_logits[j] = priv_top_logits[k, -ltk:]
                result["used_privilege"][j] = True
                if config.use_impact_weight:
                    try:
                        lp = _sampled_token_logprobs(priv_full[k, -ltk:], student_ids[j])
                        lc = _sampled_token_logprobs(clean_full[j], student_ids[j])
                        result["impact_rows"][j] = (lp - lc).abs()
                        del lp, lc
                    except Exception:
                        result["impact_rows"][j] = None
        except Exception:
            result["mismatch"] += len(priv_rows)
            priv_full = None

    if config.use_ps_weight:
        for j in range(bs):
            try:
                if result["used_privilege"][j] and priv_full is not None:
                    k = priv_rows.index(j)
                    p_idx = priv_idx[k, -ltk:]
                    p_full = priv_full[k, -ltk:]
                else:
                    p_idx = clean_idx[j]
                    p_full = clean_full[j]
                c_idx = clean_idx[j]
                c_full = clean_full[j]
                u_idx, u_valid = _dedup_union(p_idx, c_idx)
                neg = torch.finfo(torch.float32).min
                union_idx_rows[j] = u_idx
                priv_u = p_full.gather(-1, u_idx).float()
                clean_u = c_full.gather(-1, u_idx).float()
                priv_u = torch.where(u_valid, priv_u, torch.full_like(priv_u, neg))
                clean_u = torch.where(u_valid, clean_u, torch.full_like(clean_u, neg))
                union_priv_rows[j] = priv_u
                union_clean_rows[j] = clean_u
            except Exception:
                union_idx_rows[j] = clean_idx[j]
                union_clean_rows[j] = clean_full[j].gather(-1, clean_idx[j]).float()
                union_priv_rows[j] = union_clean_rows[j]

    del clean_full
    if priv_full is not None:
        del priv_full

    result["target_idx"] = target_idx
    result["target_logits"] = target_logits
    result["union_idx"] = union_idx_rows
    result["union_priv_logits"] = union_priv_rows
    result["union_clean_logits"] = union_clean_rows
    result["teacher_forward_sec"] = time.time() - t0
    return result


def _dedup_union(p_idx: torch.Tensor, c_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    T, K = p_idx.shape
    rows = []
    max_u = 0
    valid_rows = []
    for t in range(T):
        seen = set()
        ids = []
        for v in p_idx[t].tolist():
            ids.append(v)
            seen.add(v)
        valid = [True] * len(ids)
        for v in c_idx[t].tolist():
            if v not in seen:
                ids.append(v)
                seen.add(v)
                valid.append(True)
        max_u = max(max_u, len(ids))
        rows.append(ids)
        valid_rows.append(valid)
    u_idx = torch.full((T, max_u), 0, dtype=p_idx.dtype, device=p_idx.device)
    u_valid = torch.zeros((T, max_u), dtype=torch.bool, device=p_idx.device)
    for t, (ids, valid) in enumerate(zip(rows, valid_rows)):
        u_idx[t, : len(ids)] = torch.tensor(ids, dtype=p_idx.dtype, device=p_idx.device)
        u_valid[t, : len(valid)] = torch.tensor(valid, dtype=torch.bool, device=p_idx.device)
    return u_idx, u_valid


def _zero_loss_with_graph(*candidates, device) -> torch.Tensor:
    for t in candidates:
        if isinstance(t, torch.Tensor) and t.numel() > 0 and (
                t.requires_grad or t.grad_fn is not None):
            return t.sum() * 0.0
    return torch.zeros((), device=device)


def _divprobe_enabled() -> bool:
    return os.getenv("GCEP_DIVPROBE", "0") == "1"


def _opd_include_invalid() -> bool:
    return os.getenv("GCEP_OPD_INCLUDE_INVALID", "0") == "1"


_gi_abl_rng = None


def _impact_ablation_rng(config: "GCEPConfig"):
    global _gi_abl_rng
    if _gi_abl_rng is None:
        _gi_abl_rng = torch.Generator().manual_seed(int(config.impact_ablation_seed))
    return _gi_abl_rng


def _divp_quantiles(metrics: Dict[str, float], prefix: str, vals: List[torch.Tensor]) -> None:
    if not vals:
        return
    t = torch.cat(vals)
    metrics[f"{prefix}_mean"] = float(t.mean())
    for q, n in ((0.5, "p50"), (0.9, "p90"), (0.99, "p99")):
        metrics[f"{prefix}_{n}"] = float(torch.quantile(t, q))


def gcep_opd_loss(
    student_logits: Optional[torch.Tensor],
    gcep_teacher: Dict[str, Any],
    completion_mask: torch.Tensor,
    config: GCEPConfig,
    per_token_logps: Optional[torch.Tensor] = None,
    old_per_token_logps: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if config.is_mt_mode:
        try:
            from . import mt_teacher as _mt
        except ImportError:
            import mt_teacher as _mt
        return _mt.mt_opd_loss(
            student_logits, gcep_teacher, completion_mask, config,
            per_token_logps=per_token_logps, old_per_token_logps=old_per_token_logps)
    device = completion_mask.device
    metrics: Dict[str, float] = {}
    if student_logits is None or gcep_teacher is None:
        return _zero_loss_with_graph(per_token_logps, student_logits, device), metrics

    bs = student_logits.shape[0]
    impact_rows = gcep_teacher.get("impact_rows") or [None] * bs
    _traj_inv = gcep_teacher.get("traj_invalid")
    _n_invalid = 0
    _n_excluded = 0
    _inc_inv = _opd_include_invalid()
    per_rollout_losses = []
    jsd_vals = []
    impact_valid_vals = []
    mean_high_vals = []
    mean_low_vals = []
    rkl_high_vals = []
    rkl_low_vals = []
    sidecar_rows = []
    _DIVP = _divprobe_enabled()
    _dp_rkl, _dp_hit, _dp_mass = [], [], []
    for j in range(bs):
        if _traj_inv is not None and j < len(_traj_inv) and _traj_inv[j]:
            _n_invalid += 1
            if not _inc_inv:
                _n_excluded += 1
                continue
        mask_j = completion_mask[j:j + 1].to(student_logits.dtype)
        t_idx = gcep_teacher["target_idx"][j:j + 1].to(device)
        t_log = gcep_teacher["target_logits"][j:j + 1].to(device)
        s_sup = student_logits[j:j + 1].gather(-1, t_idx)
        rkl = _opd.topk_rkl_per_token(s_sup, t_log, mask_j, k=t_log.shape[-1])
        if _DIVP:
            _m = completion_mask[j].bool()
            _dp_rkl.append(rkl[0][_m].detach().float())
            _sid = gcep_teacher["student_token_ids"][j].to(device)
            _hit = (_sid.unsqueeze(-1) == t_idx[0]).any(-1)
            _dp_hit.append(_hit[_m].detach().float())
            _sl = student_logits[j]
            _lse_full = torch.empty(_sl.shape[0], dtype=torch.float32, device=device)
            for _s0 in range(0, _sl.shape[0], 512):
                _lse_full[_s0:_s0 + 512] = torch.logsumexp(_sl[_s0:_s0 + 512].float(), dim=-1)
            _lse_sup = torch.logsumexp(s_sup[0].float(), dim=-1)
            _dp_mass.append((_lse_sup - _lse_full).exp()[_m].detach().float())
        impact_row = impact_rows[j] if j < len(impact_rows) else None
        if config.use_impact_weight and impact_row is not None:
            valid = completion_mask[j] > 0
            n_valid = int(valid.sum().item())
            if n_valid <= 1:
                cnt = mask_j.sum().clamp(min=1.0)
                per_rollout_losses.append((rkl * mask_j).sum() / cnt)
            else:
                imp_v = impact_row.to(device).float()[valid]
                rkl_v = rkl[0][valid]
                k_top = max(1, int(-(-n_valid * config.impact_top_frac // 1)))
                if config.impact_ablation == "random_select20pp":
                    _perm = torch.randperm(n_valid, generator=_impact_ablation_rng(config)).to(device)
                    high_idx, low_idx = _perm[:k_top], _perm[k_top:]
                elif config.impact_ablation == "mask_random20pp":
                    _perm = torch.randperm(n_valid, generator=_impact_ablation_rng(config)).to(device)
                    high_idx, low_idx = _perm[k_top:], _perm[:k_top]
                elif config.impact_ablation == "mask_low20pp":
                    order_asc = torch.sort(imp_v, descending=False, stable=True).indices
                    high_idx, low_idx = order_asc[k_top:], order_asc[:k_top]
                else:
                    order = torch.sort(imp_v, descending=True, stable=True).indices
                    high_idx, low_idx = order[:k_top], order[k_top:]
                l_high = rkl_v[high_idx].mean()
                l_low = rkl_v[low_idx].mean() if low_idx.numel() > 0 else rkl_v[high_idx].mean()
                if config.impact_ablation == "mask_top20pp":
                    per_rollout_losses.append(0.5 * l_low)
                elif config.impact_ablation == "mask_low20pp":
                    per_rollout_losses.append(0.5 * l_high)
                elif config.impact_ablation == "mask_random20pp":
                    per_rollout_losses.append(0.5 * l_high)
                else:
                    per_rollout_losses.append(0.5 * l_high + 0.5 * l_low)
                impact_valid_vals.append(imp_v.detach())
                mean_high_vals.append(float(imp_v[high_idx].mean()))
                mean_low_vals.append(float(imp_v[low_idx].mean()) if low_idx.numel() > 0 else 0.0)
                rkl_high_vals.append(float(l_high.detach()))
                rkl_low_vals.append(float(l_low.detach()) if low_idx.numel() > 0 else 0.0)
                high_mask_v = torch.zeros(n_valid, dtype=torch.bool, device=device)
                high_mask_v[high_idx] = True
                full_high_mask = torch.zeros_like(valid)
                full_high_mask[valid] = high_mask_v
                sidecar_rows.append((j, impact_row, full_high_mask, rkl.detach()[0], valid))
        else:
            if config.use_ps_weight:
                u_idx = gcep_teacher["union_idx"][j]
                if u_idx is not None:
                    priv_u = gcep_teacher["union_priv_logits"][j].unsqueeze(0).to(device)
                    clean_u = gcep_teacher["union_clean_logits"][j].unsqueeze(0).to(device)
                    w, jsd = _opd.ps_jsd_weights(priv_u, clean_u, mask_j, k=priv_u.shape[-1])
                    rkl = rkl * w
                    jsd_vals.append(jsd)
            cnt = mask_j.sum().clamp(min=1.0)
            per_rollout_losses.append((rkl * mask_j).sum() / cnt)

    if _DIVP:
        _divp_quantiles(metrics, "div_rkl", _dp_rkl)
        _divp_quantiles(metrics, "div_student_mass_on_topk", _dp_mass)
        if _dp_hit:
            metrics["div_topk_hit_rate"] = float(torch.cat(_dp_hit).mean())
    if _traj_inv is not None:
        metrics["opd_eligible_ratio"] = (bs - _n_excluded) / max(1, bs)
        metrics["traj_invalid_rows"] = float(_n_invalid)
        if _inc_inv:
            metrics["opd_include_invalid"] = 1.0
    if not per_rollout_losses:
        loss = _zero_loss_with_graph(student_logits, device=device)
        metrics["opd_loss"] = 0.0
        return loss, metrics

    loss = torch.stack(per_rollout_losses).mean()
    metrics["opd_loss"] = float(loss.detach())
    if jsd_vals:
        jsd_cat = torch.cat(jsd_vals, dim=0)
        metrics["privilege_jsd_mean"] = float(jsd_cat.mean())
        metrics["privilege_jsd_p90"] = float(
            torch.quantile(jsd_cat.flatten().float(), 0.9)
        )
    if impact_valid_vals:
        imp_cat = torch.cat(impact_valid_vals, dim=0).float()
        metrics["impact_mean"] = float(imp_cat.mean())
        for q, name in ((0.5, "p50"), (0.8, "p80"), (0.9, "p90"), (0.95, "p95"), (0.99, "p99")):
            metrics[f"impact_{name}"] = float(torch.quantile(imp_cat, q))
        metrics["mean_high_impact"] = sum(mean_high_vals) / len(mean_high_vals)
        metrics["mean_low_impact"] = sum(mean_low_vals) / len(mean_low_vals)
        metrics["rkl_high"] = sum(rkl_high_vals) / len(rkl_high_vals)
        metrics["rkl_low"] = sum(rkl_low_vals) / len(rkl_low_vals)
    if config.impact_ablation:
        metrics["impact_ablation"] = float(
            {"mask_top20pp": 1.0, "random_select20pp": 2.0, "mask_low20pp": 3.0,
             "mask_random20pp": 4.0}[config.impact_ablation])
    metrics["teacher_forward_sec"] = float(gcep_teacher.get("teacher_forward_sec", 0.0))
    metrics["teacher_priv_rows"] = float(sum(gcep_teacher.get("used_privilege", [])))
    metrics["teacher_mismatch_rows"] = float(gcep_teacher.get("mismatch", 0))

    if sidecar_rows and config.use_impact_weight and os.getenv("GCEP_ARCHIVE_IMPACT", "1") == "1":
        dump_ctx = gcep_teacher.get("dump_ctx") or {}
        try:
            _dump_impact_sidecar(gcep_teacher, sidecar_rows, dump_ctx)
        except Exception:
            pass
    return loss, metrics


def _dump_impact_sidecar(
    gcep_teacher: Dict[str, Any],
    sidecar_rows: List[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    dump_ctx: Dict[str, Any],
) -> None:
    import numpy as np

    out_dir = dump_ctx.get("out_dir")
    if not out_dir:
        return
    step = int(dump_ctx.get("step", -1))
    rank = int(dump_ctx.get("rank", 0))
    chunk = int(dump_ctx.get("chunk", 0))
    token_ids = gcep_teacher.get("student_token_ids")
    row_meta = gcep_teacher.get("row_meta") or []
    dest = os.path.join(out_dir, "rollout_archive", "impact", f"step_{step:07d}")
    os.makedirs(dest, exist_ok=True)
    for (j, impact_row, high_mask, rkl_row, valid) in sidecar_rows:
        meta = row_meta[j] if j < len(row_meta) else {}
        np.savez_compressed(
            os.path.join(dest, f"rank{rank:02d}_chunk{chunk:03d}_row{j:03d}.npz"),
            token_ids=token_ids[j].detach().cpu().numpy() if token_ids is not None else None,
            impact=impact_row.detach().float().cpu().numpy(),
            high_mask=high_mask.detach().cpu().numpy(),
            rkl=rkl_row.detach().float().cpu().numpy(),
            completion_mask=valid.detach().cpu().numpy(),
            step=step, chunk=chunk, row=j, rank=rank,
            privilege_type=str(meta.get("privilege_type") or ""),
            group_type=str(meta.get("group_type") or ""),
        )


def combine_losses(
    grpo_loss: Optional[torch.Tensor],
    opd_loss: torch.Tensor,
    config: GCEPConfig,
) -> torch.Tensor:
    if config.use_grpo_loss and grpo_loss is not None:
        return grpo_loss + config.lambda_opd * opd_loss
    return opd_loss


def archive_rollouts(
    trainer,
    inputs: List[Dict[str, Any]],
    total_rewards: torch.Tensor,
    rewards_per_func: torch.Tensor,
    config: GCEPConfig,
    logger=None,
) -> None:
    if not config.archive:
        return
    try:
        archiver = getattr(trainer, "_gcep_archiver", None)
        if archiver is None:
            experiment_id = config.experiment_id or os.path.basename(
                str(trainer.args.output_dir).rstrip("/")
            )
            archiver = _archive.RolloutArchiver(trainer.args.output_dir, experiment_id)
            trainer._gcep_archiver = archiver

        rank = int(trainer.accelerator.process_index)
        step = int(trainer.state.global_step)
        offset = rank * len(inputs)
        ng = int(trainer.num_generations)
        local_rewards = total_rewards[offset:offset + len(inputs)]
        rpf_local = rewards_per_func[offset:offset + len(inputs)]
        reward_names = list(getattr(trainer, "reward_func_names", []))

        for i, inp in enumerate(inputs):
            gid = offset + i
            rollout_id = f"r{gid:06d}"
            group_id = f"g{(gid // ng):06d}" if ng > 0 else ""
            raw_paths = _image_paths(inp)
            sandbox_src = [p for p in raw_paths[1:] if p]
            archived = archiver.persist_sandbox_images(sandbox_src, step, rollout_id)
            trajectory = _assistant_content(inp)
            turns = _archive.parse_turns(trajectory)
            turn_image_paths: Dict[int, List[str]] = {}
            cursor = 0
            for turn in turns:
                n_img = int(turn.get("sandbox_image_count", 0) or 0)
                if n_img > 0:
                    turn_image_paths[turn["turn_id"]] = [
                        p for p in archived[cursor:cursor + n_img] if p
                    ]
                    cursor += n_img
            record = _archive.build_record(
                experiment_id=archiver.experiment_id,
                global_step=step,
                prompt_id=group_id,
                group_id=group_id,
                rollout_id=rollout_id,
                rollout_idx=gid % ng if ng > 0 else i,
                rollout=inp,
                vqa_norm=int(inp.get("vqa_norm_binary", 0)),
                reward_components={
                    name: float(rpf_local[i, j])
                    for j, name in enumerate(reward_names)
                    if i < rpf_local.shape[0] and j < rpf_local.shape[1]
                },
                total_reward=float(local_rewards[i]) if i < local_rewards.shape[0] else 0.0,
                policy_version=str(step),
                text_temperature=float(getattr(trainer.args, "temperature", 1.0)),
                code_temperature=0.0,
                turn_image_archive_paths=turn_image_paths or None,
                gcep_meta=_gcep_record_meta(inp),
            )
            archiver.archive_rollout(record, step, rank)
    except Exception as exc:
        if logger is not None:
            logger.warning(f"[GCEP] rollout archive failed (training unaffected): {exc}")


def _gcep_record_meta(inp: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    plan = inp.get("gcep_privilege_plan")
    group_type = inp.get("gcep_group_type")
    if plan is None and group_type is None:
        return None
    meta = {
        "group_type": group_type,
        "judge_prompt_type": group_type,
        "privilege_type": (
            plan.get("privilege_type") if plan is not None else "clean_fallback"
        ),
        "diagnosis_stage": (plan or {}).get("diagnosis_stage"),
        "discrepancy": (plan or {}).get("discrepancy"),
        "anchor_state_id": (plan or {}).get("anchor_state_id"),
        "acq_mode": (plan or {}).get("acq_mode"),
        "used_own_anchor": (plan or {}).get("used_own_anchor"),
    }
    return meta
