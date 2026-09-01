from __future__ import annotations
from pathlib import Path
from typing import Sequence
import csv
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10, CIFAR100, CelebA, ImageFolder
from torchvision.transforms import ToTensor
from PIL import Image

CIFAR10_CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

class IndexedDataset(Dataset):
    def __init__(self, base, class_names: Sequence[str] | None = None):
        self.base = base
        self.class_names = list(class_names if class_names is not None else getattr(base, "classes", []))
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        x, y = self.base[i]
        if not torch.is_tensor(x): x = ToTensor()(x.convert("RGB"))
        return x, int(y), int(i)

class TinyImageNetVal(Dataset):
    def __init__(self, root: str):
        root = Path(root) / "tiny-imagenet-200"
        self.root = root
        wnids = sorted(x.strip() for x in (root / "wnids.txt").read_text().splitlines() if x.strip())
        self.wnid_to_idx = {w:i for i,w in enumerate(wnids)}
        words = {}
        words_path = root / "words.txt"
        if words_path.exists():
            for line in words_path.read_text().splitlines():
                w, names = line.split("\t", 1); words[w] = names.split(",")[0].strip()
        self.classes = [words.get(w, w) for w in wnids]
        ann = {}
        for line in (root / "val" / "val_annotations.txt").read_text().splitlines():
            parts = line.split("\t"); ann[parts[0]] = self.wnid_to_idx[parts[1]]
        self.items = [(root / "val" / "images" / f, y) for f,y in ann.items()]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p,y = self.items[i]
        return ToTensor()(Image.open(p).convert("RGB")), y, i

class WaterbirdsDataset(Dataset):
    """Waterbirds dataset in the standard group-DRO layout with metadata.csv."""
    def __init__(self, root: str, split: str="test", metadata: str | None=None):
        root = Path(root)
        meta = Path(metadata) if metadata else root / "metadata.csv"
        rows = list(csv.DictReader(meta.open()))
        split_map = {"train":"0", "val":"1", "test":"2"}
        want = split_map.get(split, split)
        self.rows = [r for r in rows if str(r["split"]) == str(want)]
        self.root = root
        self.classes = ["landbird", "waterbird"]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        r = self.rows[i]
        img = ToTensor()(Image.open(self.root / r["img_filename"]).convert("RGB"))
        return img, int(r["y"]), i

class CelebABlondHair(Dataset):
    def __init__(self, root: str, split: str="test"):
        base = CelebA(root=root, split=split, target_type="attr", download=False)
        self.base = base; self.classes=["not blond hair", "blond hair"]
        # torchvision CelebA attr_names includes Blond_Hair.
        self.attr_idx = list(base.attr_names).index("Blond_Hair")
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        img, attrs = self.base[i]
        if not torch.is_tensor(img): img=ToTensor()(img.convert("RGB"))
        return img, int(attrs[self.attr_idx].item()), i


def build_dataset(name: str, root: str, split: str="test", metadata: str | None=None):
    n = name.lower()
    if n == "cifar10":
        ds = CIFAR10(root, train=(split=="train"), download=True, transform=ToTensor())
        return IndexedDataset(ds, CIFAR10_CLASSES)
    if n == "cifar100":
        ds = CIFAR100(root, train=(split=="train"), download=True, transform=ToTensor())
        return IndexedDataset(ds, [c.replace("_", " ") for c in ds.classes])
    if n in {"tinyimagenet","tiny-imagenet"}:
        tiny_root = Path(root) / "tiny-imagenet-200"
        if split not in {"test", "val"}:
            base = ImageFolder(str(tiny_root / "train"), transform=ToTensor())
            words = {}
            words_path = tiny_root / "words.txt"
            if words_path.exists():
                for line in words_path.read_text().splitlines():
                    wnid, names = line.split("\t", 1)
                    words[wnid] = names.split(",")[0].strip()
            class_names = [words.get(wnid, wnid) for wnid in base.classes]
            return IndexedDataset(base, class_names)
        return TinyImageNetVal(root)
    if n == "waterbirds":
        return WaterbirdsDataset(root, split=split, metadata=metadata)
    if n in {"celeba","celeba_blondhair"}:
        return CelebABlondHair(root, split=split)
    if n in {"brain_mri","brain-mri"}:
        root_path = Path(root)
        split_path = root_path / split
        data_path = split_path if split_path.is_dir() else root_path
        base = ImageFolder(str(data_path), transform=ToTensor())
        return IndexedDataset(base, base.classes)
    raise ValueError(f"Unsupported dataset: {name}")
