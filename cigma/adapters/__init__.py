import torch
from .llava import HFLLAVAAdapter
from .internvl import InternVL2Adapter
from .vit import TimmViTAdapter

def _dtype(name):
    return {"float16":torch.float16,"fp16":torch.float16,"bfloat16":torch.bfloat16,"bf16":torch.bfloat16,"float32":torch.float32,"fp32":torch.float32}[name.lower()]

def build_model(cfg, class_names):
    f=cfg.family.lower()
    if f in {"llava15","llava16"}:
        return HFLLAVAAdapter(f,cfg.checkpoint or cfg.model_id,class_names,cfg.prompt_template,_dtype(cfg.dtype),cfg.device_map,cfg.revision,cfg.load_in_8bit)
    if f=="internvl2":
        return InternVL2Adapter(cfg.checkpoint or cfg.model_id,class_names,cfg.prompt_template,_dtype(cfg.dtype),cfg.device_map,cfg.revision,cfg.load_in_8bit,cfg.use_flash_attention_2,cfg.max_num_tiles,cfg.use_thumbnail)
    if f=="vit": return TimmViTAdapter(cfg.model_id, class_names, pretrained=True, checkpoint=cfg.checkpoint)
    raise ValueError(f"Unsupported model family: {cfg.family}")
