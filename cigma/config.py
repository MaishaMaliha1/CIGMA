from __future__ import annotations
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import yaml

@dataclass
class DatasetConfig:
    name: str = "cifar10"
    root: str = "./data"
    split: str = "test"
    batch_size: int = 1
    num_workers: int = 4
    tp_fraction: float = 0.40
    # Optional benchmark-specific metadata path (Waterbirds).
    metadata: str | None = None

@dataclass
class ModelConfig:
    family: str = "llava15"  # internvl2 | llava16 | llava15 | vit
    model_id: str = "llava-hf/llava-1.5-13b-hf"
    revision: str | None = None
    dtype: str = "bfloat16"
    device_map: str = "auto"
    trust_remote_code: bool = False
    use_flash_attention_2: bool = False
    load_in_8bit: bool = False
    max_num_tiles: int = 12
    use_thumbnail: bool = True
    # CIGMA operates on visual-attention heads.
    vision_only_heads: bool = True
    # Candidate class score = teacher-forced mean log-likelihood of the class name.
    class_scoring: str = "sequence_loglikelihood"
    prompt_template: str = "Classify the image into exactly one of the dataset classes. Answer only with the class name."
    # Optional local/HF fine-tuned checkpoint for Table-2-style evaluation.
    checkpoint: str | None = None

@dataclass
class MaskConfig:
    mask_res: int = 32
    num_steps: int = 250
    lr: float = 0.05
    lambda_js: float = 1.0
    lambda_l1: float = 0.01
    lambda_tv: float = 0.10
    rho: float = 0.35
    temperature: float = 1.0

@dataclass
class CIGMAConfig:
    top_k: int = 16
    # None means use the full 40% D, as stated in the paper.
    max_scoring_images: int | None = None

@dataclass
class RunConfig:
    seed: int = 42
    seeds: list[int] = field(default_factory=lambda: [42, 43, 44])
    output_dir: str = "outputs"
    save_masks: bool = False
    recompute_masks_after_pruning: bool = True

@dataclass
class ExperimentConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    cigma: CIGMAConfig = field(default_factory=CIGMAConfig)
    run: RunConfig = field(default_factory=RunConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text())
        return cls(
            dataset=DatasetConfig(**raw.get("dataset", {})),
            model=ModelConfig(**raw.get("model", {})),
            mask=MaskConfig(**raw.get("mask", {})),
            cigma=CIGMAConfig(**raw.get("cigma", {})),
            run=RunConfig(**raw.get("run", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
