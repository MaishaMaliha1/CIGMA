from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from transformers import AutoProcessor, LlavaForConditionalGeneration, LlavaNextForConditionalGeneration

from .base import CIGMAModel
from .head_hooks import OutputProjectionHeadMasker


def _select_best_resolution(original_size, possible_resolutions):
    """Match LLaVA-NeXT's any-resolution grid selection."""
    oh, ow = original_size
    best = None
    max_effective = -1
    min_wasted = float("inf")
    for cand in possible_resolutions:
        ch, cw = int(cand[0]), int(cand[1])
        scale = min(cw / ow, ch / oh)
        dw, dh = int(ow * scale), int(oh * scale)
        effective = min(dw * dh, ow * oh)
        wasted = ch * cw - effective
        if effective > max_effective or (effective == max_effective and wasted < min_wasted):
            best = (ch, cw)
            max_effective = effective
            min_wasted = wasted
    if best is None:
        raise RuntimeError("No valid LLaVA-NeXT image-grid resolution found")
    return best


def _resize_and_pad(x: torch.Tensor, target_hw):
    """Differentiable resize + symmetric zero padding for one BCHW image."""
    _, _, h, w = x.shape
    th, tw = int(target_hw[0]), int(target_hw[1])
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    y = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False)
    pad_l = (tw - nw) // 2
    pad_r = tw - nw - pad_l
    pad_t = (th - nh) // 2
    pad_b = th - nh - pad_t
    return F.pad(y, (pad_l, pad_r, pad_t, pad_b), value=0.0)


def _patchify(x: torch.Tensor, patch_hw):
    ph, pw = int(patch_hw[0]), int(patch_hw[1])
    _, _, h, w = x.shape
    if h % ph or w % pw:
        raise RuntimeError(f"Image grid {(h, w)} is not divisible by patch size {(ph, pw)}")
    patches = []
    for top in range(0, h, ph):
        for left in range(0, w, pw):
            patches.append(x[:, :, top:top + ph, left:left + pw])
    return torch.cat(patches, dim=0)


class HFLLAVAAdapter(CIGMAModel):
    """LLaVA-1.5 and LLaVA-NeXT classification adapter for CIGMA."""

    def __init__(self, family, model_id, class_names, prompt, dtype=torch.bfloat16,
                 device_map="auto", revision=None, load_in_8bit=False):
        super().__init__(class_names)
        self.family = family
        self.model_id = model_id
        self.prompt = prompt
        cls = LlavaNextForConditionalGeneration if family == "llava16" else LlavaForConditionalGeneration
        kwargs = dict(torch_dtype=dtype, low_cpu_mem_usage=True, device_map=device_map)
        if revision:
            kwargs["revision"] = revision
        if load_in_8bit:
            kwargs["load_in_8bit"] = True
        self.model = cls.from_pretrained(model_id, **kwargs).eval()
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)

        vision = self.model.vision_tower.vision_model.encoder.layers
        self.masker = OutputProjectionHeadMasker([x.self_attn for x in vision], "out_proj")

        ip = self.processor.image_processor
        mean = getattr(ip, "image_mean", [.48145466, .4578275, .40821073])
        std = getattr(ip, "image_std", [.26862954, .26130258, .27577711])
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        crop = getattr(ip, "crop_size", {"height": 336, "width": 336})
        self.target_hw = (int(crop.get("height", 336)), int(crop.get("width", 336)))
        self.image_grid_pinpoints = getattr(ip, "image_grid_pinpoints", None)
        if self.image_grid_pinpoints is None:
            self.image_grid_pinpoints = getattr(self.model.config, "image_grid_pinpoints", None)
        self._templates = {}

    @property
    def input_device(self):
        return next(self.model.parameters()).device

    def _conversation(self, answer=None):
        content = [{"type": "text", "text": self.prompt}, {"type": "image"}]
        msgs = [{"role": "user", "content": content}]
        if answer is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        return msgs

    def _template(self, answer, image_hw):
        key = (answer, tuple(image_hw))
        if key in self._templates:
            return self._templates[key]
        h, w = int(image_hw[0]), int(image_hw[1])
        dummy = Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8))
        prefix = self.processor.apply_chat_template(self._conversation(None), add_generation_prompt=True)
        full = self.processor.apply_chat_template(self._conversation(answer), add_generation_prompt=False)
        p = self.processor(text=prefix, images=dummy, return_tensors="pt")
        f = self.processor(text=full, images=dummy, return_tensors="pt")
        pids, fids = p["input_ids"][0], f["input_ids"][0]
        common = 0
        for a, b in zip(pids.tolist(), fids.tolist()):
            if a != b:
                break
            common += 1
        item = {k: v for k, v in f.items() if k != "pixel_values"}
        item["answer_start"] = common
        item["pixel_template_shape"] = tuple(f["pixel_values"].shape)
        self._templates[key] = item
        return item

    def _normalize(self, x):
        return (x - self.mean.to(device=x.device, dtype=x.dtype)) / self.std.to(device=x.device, dtype=x.dtype)

    def _pixel_values(self, image, template_shape):
        x = image.unsqueeze(0)
        if self.family != "llava16":
            x = F.interpolate(x, size=self.target_hw, mode="bicubic", align_corners=False)
            return self._normalize(x)

        # Native LLaVA-NeXT any-resolution image construction: one resized
        # overview image plus the selected high-resolution grid patches.
        if not self.image_grid_pinpoints:
            raise RuntimeError("LLaVA-NeXT image_grid_pinpoints are unavailable in the loaded checkpoint")
        best = _select_best_resolution((image.shape[-2], image.shape[-1]), self.image_grid_pinpoints)
        overview = F.interpolate(x, size=self.target_hw, mode="bicubic", align_corners=False)
        padded = _resize_and_pad(x, best)
        patches = _patchify(padded, self.target_hw)
        pixels = torch.cat([overview, patches], dim=0)
        pixels = self._normalize(pixels).unsqueeze(0)
        if tuple(pixels.shape) != tuple(template_shape):
            raise RuntimeError(
                f"LLaVA-NeXT preprocessing produced {tuple(pixels.shape)} but processor template expects {template_shape}"
            )
        return pixels

    def _score_one(self, image, answer):
        t = self._template(answer, image.shape[-2:])
        dev = self.input_device
        inputs = {k: v.to(dev) for k, v in t.items() if torch.is_tensor(v) and k != "pixel_values"}
        inputs["pixel_values"] = self._pixel_values(image, t["pixel_template_shape"]).to(dev, dtype=self.model.dtype)
        out = self.model(**inputs, use_cache=False, return_dict=True)
        ids = inputs["input_ids"][0]
        start = int(t["answer_start"])
        positions = torch.arange(max(start, 1), ids.numel(), device=dev)
        if positions.numel() == 0:
            raise RuntimeError(f"No answer tokens found for {answer!r}")
        lp = F.log_softmax(out.logits[0, positions - 1].float(), dim=-1)
        tok = ids[positions]
        # Length-normalized sequence score keeps class labels of different token
        # lengths comparable while retaining a full C-way predictive distribution.
        return lp.gather(1, tok[:, None]).mean()

    def class_logits(self, images):
        rows = []
        for image in images:
            rows.append(torch.stack([self._score_one(image, c) for c in self.class_names]))
        return torch.stack(rows)

    def target_loss(self, images, targets):
        vals = []
        for image, y in zip(images, targets.tolist()):
            vals.append(-self._score_one(image, self.class_names[int(y)]))
        return torch.stack(vals).mean()

    def heads(self):
        return self.masker.all_heads()

    def set_disabled_heads(self, heads):
        self.masker.set(heads)
