from __future__ import annotations
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F

class CIGMAModel(ABC, nn.Module):
    """Common interface. Input images are RGB tensors in [0,1], Bx3xHxW."""
    def __init__(self, class_names: Sequence[str]):
        super().__init__(); self.class_names=list(class_names)
    @abstractmethod
    def class_logits(self, images: torch.Tensor) -> torch.Tensor: ...
    def forward(self, images: torch.Tensor) -> torch.Tensor: return self.class_logits(images)
    def target_loss(self, images: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.class_logits(images), targets)
    @abstractmethod
    def heads(self) -> list[tuple[int,int]]: ...
    @abstractmethod
    def set_disabled_heads(self, heads: Sequence[tuple[int,int]]): ...
    @contextmanager
    def ablate(self, heads):
        self.set_disabled_heads(heads)
        try: yield
        finally: self.set_disabled_heads([])
