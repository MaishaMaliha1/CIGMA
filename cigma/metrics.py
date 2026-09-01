from __future__ import annotations
import torch
import torch.nn.functional as F
import numpy as np


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    m = 0.5 * (p + q)
    return 0.5 * (p * (p.log() - m.log())).sum(-1) + 0.5 * (q * (q.log() - m.log())).sum(-1)


def bir_from_fig_big(fig, big) -> float:
    """Eq. (35)/(36) in the supplement: degenerate FIG=BIG=0 gets BIR=1/2."""
    fig = np.asarray(fig, dtype=np.float64)
    big = np.asarray(big, dtype=np.float64)
    denom = fig + big
    per = np.full_like(denom, 0.5)
    nz = denom > 0
    per[nz] = big[nz] / denom[nz]
    return float(per.mean())


def classification_metrics(logits: torch.Tensor, targets: torch.Tensor, bins: int = 15):
    logits = logits.float()
    targets = targets.long()
    probs = logits.softmax(-1)
    pred = probs.argmax(-1)
    acc = pred.eq(targets).float().mean().item()
    nll = F.cross_entropy(logits, targets).item()
    conf, pred = probs.max(-1)
    corr = pred.eq(targets).float()
    edges = torch.linspace(0, 1, bins + 1, device=logits.device)
    ece = torch.zeros((), device=logits.device)
    for i in range(bins):
        mask = (conf > edges[i]) & (conf <= edges[i + 1])
        if mask.any():
            ece += mask.float().mean() * (corr[mask].mean() - conf[mask].mean()).abs()
    return {"Acc": float(acc), "NLL": float(nll), "ECE": float(ece.item())}
