from __future__ import annotations
from pathlib import Path
import torch
import torch.nn.functional as F
import timm
from .base import CIGMAModel
from .head_hooks import OutputProjectionHeadMasker


class TimmViTAdapter(CIGMAModel):
    """ViT classifier adapter with attention-head intervention support."""

    def __init__(self, model_id, class_names, pretrained=True, checkpoint=None):
        super().__init__(class_names)
        self.model_id = model_id
        self.model = timm.create_model(
            model_id,
            pretrained=pretrained and checkpoint is None,
            num_classes=len(class_names),
        )
        if checkpoint is not None:
            state = torch.load(Path(checkpoint), map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            if isinstance(state, dict) and any(k.startswith("model.") for k in state):
                state = {k.removeprefix("model."): v for k, v in state.items()}
            self.model.load_state_dict(state, strict=True)
        self.masker = OutputProjectionHeadMasker([b.attn for b in self.model.blocks], "proj")
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def class_logits(self, images):
        device = next(self.model.parameters()).device
        images = images.to(device)
        x = F.interpolate(images, size=(224, 224), mode="bicubic", align_corners=False)
        x = (x - self.mean.to(device)) / self.std.to(device)
        return self.model(x)

    def heads(self):
        return self.masker.all_heads()

    def set_disabled_heads(self, heads):
        self.masker.set(heads)
