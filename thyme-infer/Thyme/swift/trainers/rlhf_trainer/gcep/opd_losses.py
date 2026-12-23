from typing import Optional, Tuple

import torch
import torch.nn.functional as F

TOPK = 32
EPS = 1e-8


def _gather_topk(logits: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return logits.gather(-1, idx)


def topk_rkl_per_token(
    student_logits: torch.Tensor,
    teacher_target_logits: torch.Tensor,
    policy_mask: Optional[torch.Tensor] = None,
    k: int = TOPK,
) -> torch.Tensor:
    if student_logits.shape != teacher_target_logits.shape:
        raise ValueError(
            f"student/teacher logits 形状不一致: {student_logits.shape} vs {teacher_target_logits.shape}"
        )
    if policy_mask is not None and policy_mask.shape != student_logits.shape[:2]:
        raise ValueError(
            f"policy_mask 形状 {policy_mask.shape} 与 [B,T]={student_logits.shape[:2]} 不一致"
        )

    V = student_logits.shape[-1]
    k_eff = min(k, V)

    teacher_logits = teacher_target_logits.detach()
    topk_idx = teacher_logits.topk(k_eff, dim=-1).indices

    s_sup = _gather_topk(student_logits, topk_idx).float()
    t_sup = _gather_topk(teacher_logits, topk_idx).float()

    log_p = F.log_softmax(s_sup, dim=-1)
    log_q = F.log_softmax(t_sup, dim=-1)

    rkl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    return rkl


def masked_rkl(rkl: torch.Tensor, policy_mask: torch.Tensor) -> torch.Tensor:
    return rkl * policy_mask.to(rkl.dtype)


def aggregate_opd(
    rkl: torch.Tensor,
    mask: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    m = mask.to(rkl.dtype)
    tok_sum = (rkl * m).sum(dim=-1)
    tok_cnt = m.sum(dim=-1)
    per_rollout = tok_sum / tok_cnt.clamp(min=1.0)
    return per_rollout.mean()


def _renorm_on_union(
    logits: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    sup = logits.gather(-1, idx).float()
    neg_inf = torch.finfo(sup.dtype).min
    sup = torch.where(valid, sup, torch.full_like(sup, neg_inf))
    return F.log_softmax(sup, dim=-1)


def ps_jsd_weights(
    priv_teacher_logits: torch.Tensor,
    clean_teacher_logits: torch.Tensor,
    mask: torch.Tensor,
    k: int = TOPK,
    eps: float = EPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if priv_teacher_logits.shape != clean_teacher_logits.shape:
        raise ValueError("priv/clean teacher logits 形状不一致")
    if mask.shape != priv_teacher_logits.shape[:2]:
        raise ValueError("mask 形状与 [B,T] 不一致")

    V = priv_teacher_logits.shape[-1]
    k_eff = min(k, V)

    q_priv = priv_teacher_logits.detach()
    q_clean = clean_teacher_logits.detach()

    idx_p = q_priv.topk(k_eff, dim=-1).indices
    idx_c = q_clean.topk(k_eff, dim=-1).indices

    dup_c = (idx_c.unsqueeze(-1) == idx_p.unsqueeze(-2)).any(dim=-1)
    idx_u = torch.cat([idx_p, idx_c], dim=-1)
    valid_u = torch.cat(
        [torch.ones_like(dup_c), ~dup_c], dim=-1
    )

    log_qp = _renorm_on_union(q_priv, idx_u, valid_u)
    log_q0 = _renorm_on_union(q_clean, idx_u, valid_u)

    qp = log_qp.exp()
    q0 = log_q0.exp()
    m = 0.5 * (qp + q0)
    log_m = m.clamp(min=EPS).log()

    kl_p = torch.where(qp > 0, qp * (log_qp - log_m), torch.zeros_like(qp)).sum(-1)
    kl_0 = torch.where(q0 > 0, q0 * (log_q0 - log_m), torch.zeros_like(q0)).sum(-1)
    jsd = (0.5 * kl_p + 0.5 * kl_0).clamp(min=0.0).detach()

    a = 1.0 + jsd
    msk = mask.to(a.dtype)
    cnt = msk.sum(dim=-1, keepdim=True).clamp(min=1.0)
    masked_mean = (msk * a).sum(dim=-1, keepdim=True) / cnt
    w = a / (masked_mean + eps)
    return w, jsd


def weighted_opd_loss(
    rkl: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
    eps: float = EPS,
) -> torch.Tensor:
    return aggregate_opd(rkl * weights, mask, eps=eps)
