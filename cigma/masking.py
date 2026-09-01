from __future__ import annotations
import torch
import torch.nn.functional as F
from .metrics import js_divergence

def tv_sum(m):
    return (m[...,1:,:]-m[...,:-1,:]).abs().sum()+(m[...,:,1:]-m[...,:,:-1]).abs().sum()

def baseline_mean_color(image):
    return image.mean(dim=(-2,-1),keepdim=True).expand_as(image)

def optimize_mask(model,image,cfg):
    """Main-paper Eq. (2)-(3). Mask is optimized in RGB [0,1] image space."""
    image=image.to(next(model.parameters()).device if any(True for _ in model.parameters()) else image.device)
    # For dispatched VLMs, model.class_logits handles placement. Keep canonical image on CPU/GPU where provided.
    with torch.no_grad(): q=(model(image.unsqueeze(0))/cfg.temperature).softmax(-1).detach()
    H,W=image.shape[-2:]; raw=torch.zeros(1,1,cfg.mask_res,cfg.mask_res,device=image.device,requires_grad=True)
    opt=torch.optim.Adam([raw],lr=cfg.lr); base=baseline_mean_color(image)
    for _ in range(cfg.num_steps):
        opt.zero_grad(set_to_none=True); m=raw.sigmoid(); up=F.interpolate(m,size=(H,W),mode='bilinear',align_corners=False)[0]
        kept=up*image+(1-up)*base
        qm=(model(kept.unsqueeze(0))/cfg.temperature).softmax(-1)
        loss=cfg.lambda_js*js_divergence(q,qm).mean()+cfg.lambda_l1*m.sum()+cfg.lambda_tv*tv_sum(m)
        loss.backward(); opt.step()
    with torch.no_grad():
        up=F.interpolate(raw.sigmoid(),size=(H,W),mode='bilinear',align_corners=False)[0]
        threshold=torch.quantile(up.flatten(),1-cfg.rho)
        return (up>threshold).float()

def fig_big(model,image,mask,temperature=1.0):
    base=baseline_mean_color(image); m=mask
    minus_fg=(1-m)*image+m*base; minus_bg=m*image+(1-m)*base
    with torch.no_grad():
        q=(model(image.unsqueeze(0))/temperature).softmax(-1)
        qfg=(model(minus_fg.unsqueeze(0))/temperature).softmax(-1)
        qbg=(model(minus_bg.unsqueeze(0))/temperature).softmax(-1)
    return float(js_divergence(q,qfg).item()),float(js_divergence(q,qbg).item())
