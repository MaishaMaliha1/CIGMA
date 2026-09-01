from __future__ import annotations
from collections import defaultdict
import torch

class OutputProjectionHeadMasker:
    """Zero per-head slices immediately before an attention output projection.

    This disables the contribution of selected heads to the residual stream and is
    functionally equivalent to zeroing the selected head output before W_O.
    """
    def __init__(self, attn_modules, proj_attr: str):
        self.attn_modules=list(attn_modules); self.proj_attr=proj_attr
        self.disabled=defaultdict(set); self.handles=[]
        for layer, attn in enumerate(self.attn_modules):
            proj=getattr(attn, proj_attr)
            self.handles.append(proj.register_forward_pre_hook(self._hook(layer)))
    def _hook(self, layer):
        def hook(module, args):
            if not self.disabled[layer]: return args
            x=args[0]
            nh=int(getattr(self.attn_modules[layer], "num_heads", getattr(self.attn_modules[layer], "num_attention_heads", 0)))
            if nh <= 0 or x.shape[-1] % nh: raise RuntimeError("Cannot infer contiguous head slices")
            d=x.shape[-1]//nh
            y=x.clone()
            for h in self.disabled[layer]: y[..., h*d:(h+1)*d]=0
            return (y, *args[1:])
        return hook
    def all_heads(self):
        out=[]
        for l,a in enumerate(self.attn_modules):
            nh=int(getattr(a,"num_heads",getattr(a,"num_attention_heads",0)))
            out.extend((l,h) for h in range(nh))
        return out
    def set(self, heads):
        self.disabled=defaultdict(set)
        for l,h in heads: self.disabled[int(l)].add(int(h))
