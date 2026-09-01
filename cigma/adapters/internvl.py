from __future__ import annotations

import copy
import itertools
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .base import CIGMAModel
from .head_hooks import OutputProjectionHeadMasker


def _candidate_ratios(min_num: int, max_num: int):
    ratios = set()
    for n in range(min_num, max_num + 1):
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if min_num <= i * j <= max_num:
                    ratios.add((i, j))
    return sorted(ratios, key=lambda z: z[0] * z[1])


def _closest_ratio(aspect, ratios, width, height, image_size):
    best = None
    best_diff = float("inf")
    area = width * height
    for r in ratios:
        target_aspect = r[0] / r[1]
        diff = abs(aspect - target_aspect)
        if diff < best_diff:
            best_diff = diff
            best = r
        elif diff == best_diff and best is not None:
            if area > 0.5 * image_size * image_size * r[0] * r[1]:
                best = r
    return best


class InternVL2Adapter(CIGMAModel):
    """InternVL2 classification adapter with dynamic visual tiling."""

    IMG_START = '<img>'
    IMG_END = '</img>'
    IMG_CONTEXT = '<IMG_CONTEXT>'

    def __init__(self, model_id, class_names, prompt, dtype=torch.bfloat16,
                 device_map="auto", revision=None, load_in_8bit=False,
                 use_flash_attention_2=False, max_num_tiles=12, use_thumbnail=True):
        super().__init__(class_names)
        self.prompt = prompt
        self.max_num_tiles = int(max_num_tiles)
        self.use_thumbnail = bool(use_thumbnail)
        kwargs = dict(torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True, device_map=device_map)
        if revision:
            kwargs["revision"] = revision
        if load_in_8bit:
            kwargs["load_in_8bit"] = True
        kwargs["use_flash_attn"] = bool(use_flash_attention_2)
        self.model = AutoModel.from_pretrained(model_id, **kwargs).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, use_fast=False, revision=revision
        )
        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(self.IMG_CONTEXT)
        layers = self.model.vision_model.encoder.layers
        self.masker = OutputProjectionHeadMasker([x.attn for x in layers], "proj")
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)
        self.image_size = int(
            getattr(self.model.config, "force_image_size", None) or self.model.config.vision_config.image_size
        )
        self.num_image_token = int(self.model.num_image_token)
        self._templates = {}

    @property
    def input_device(self):
        return next(self.model.language_model.parameters()).device

    def _pixels(self, image):
        _, h, w = image.shape
        ratios = _candidate_ratios(1, self.max_num_tiles)
        cols, rows = _closest_ratio(w / h, ratios, w, h, self.image_size)
        target_w, target_h = self.image_size * cols, self.image_size * rows
        x = F.interpolate(image.unsqueeze(0), size=(target_h, target_w), mode="bicubic", align_corners=False)
        tiles = []
        for r in range(rows):
            for c in range(cols):
                tiles.append(x[:, :, r*self.image_size:(r+1)*self.image_size, c*self.image_size:(c+1)*self.image_size])
        tiles = torch.cat(tiles, dim=0)
        if self.use_thumbnail and len(tiles) != 1:
            thumb = F.interpolate(image.unsqueeze(0), size=(self.image_size, self.image_size), mode="bicubic", align_corners=False)
            tiles = torch.cat([tiles, thumb], dim=0)
        tiles = (tiles - self.mean.to(tiles)) / self.std.to(tiles)
        return tiles

    def _make_prompt(self, answer, num_tiles):
        t = copy.deepcopy(self.model.conv_template)
        t.system_message = self.model.system_message
        q = '<image>\n' + self.prompt
        t.append_message(t.roles[0], q)
        t.append_message(t.roles[1], answer)
        s = t.get_prompt()
        image_tokens = self.IMG_START + self.IMG_CONTEXT * (self.num_image_token * num_tiles) + self.IMG_END
        return s.replace('<image>', image_tokens, 1)

    def _template(self, answer, num_tiles):
        key = (answer, int(num_tiles))
        if key in self._templates:
            return self._templates[key]
        p = self.tokenizer(self._make_prompt(None, num_tiles), return_tensors='pt')["input_ids"][0]
        f = self.tokenizer(self._make_prompt(answer, num_tiles), return_tensors='pt')["input_ids"][0]
        common = 0
        for a, b in zip(p.tolist(), f.tolist()):
            if a != b:
                break
            common += 1
        self._templates[key] = (f, common)
        return f, common

    def _score_one(self, image, answer):
        pixels = self._pixels(image)
        num_tiles = int(pixels.shape[0])
        ids, start = self._template(answer, num_tiles)
        dev = self.input_device
        ids = ids.unsqueeze(0).to(dev)
        attn = torch.ones_like(ids)
        pixels = pixels.to(next(self.model.vision_model.parameters()).device, dtype=self.model.dtype)
        vit = self.model.extract_feature(pixels)
        emb = self.model.language_model.get_input_embeddings()(ids)
        B, N, C = emb.shape
        flat = emb.reshape(B * N, C)
        mask = ids.reshape(-1) == self.model.img_context_token_id
        visual = vit.reshape(-1, C)
        if int(mask.sum()) != int(visual.shape[0]):
            raise RuntimeError(
                f"InternVL image-token count ({int(mask.sum())}) does not match visual features ({int(visual.shape[0])})"
            )
        flat = flat.clone()
        flat[mask] = visual.to(flat.device, dtype=flat.dtype)
        out = self.model.language_model(
            inputs_embeds=flat.view(B, N, C), attention_mask=attn, use_cache=False, return_dict=True
        )
        pos = torch.arange(max(start, 1), ids.shape[1], device=dev)
        lp = F.log_softmax(out.logits[0, pos - 1].float(), -1)
        tok = ids[0, pos]
        return lp.gather(1, tok[:, None]).mean()

    def class_logits(self, images):
        return torch.stack([
            torch.stack([self._score_one(im, c) for c in self.class_names]) for im in images
        ])

    def target_loss(self, images, targets):
        vals = []
        for image, y in zip(images, targets.tolist()):
            vals.append(-self._score_one(image, self.class_names[int(y)]))
        return torch.stack(vals).mean()

    def heads(self):
        return self.masker.all_heads()

    def set_disabled_heads(self, heads):
        self.masker.set(heads)
