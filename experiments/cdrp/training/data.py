"""Reader for uint8 five-channel image crops in NHWC order."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _to_minus1_1(x: np.ndarray, dtype: np.dtype) -> np.ndarray:
    x = x.astype(np.float32)
    if dtype == np.uint16:
        x = x / 32767.5 - 1.0
    else:
        x = x / 127.5 - 1.0
    return np.clip(x, -1.0, 1.0)


class Npy5cDataset(Dataset):

    def __init__(self, img_path: str | Path, gene_path: str | Path | None = None,
                 limit: int = 0, subset_frac: float = 1.0, seed: int = 0):
        self.arr = np.load(Path(img_path), mmap_mode="r")   # (N,H,W,C)
        self.dtype = self.arr.dtype
        self.channels = int(self.arr.shape[-1])
        self.genes = np.load(Path(gene_path), mmap_mode="r") if gene_path else None
        n = self.arr.shape[0]
        idx = np.arange(n)
        if subset_frac < 1.0:
            rng = np.random.default_rng(seed)
            k = max(1, int(round(n * subset_frac)))
            idx = np.sort(rng.choice(n, size=k, replace=False))
        if limit:
            idx = idx[:limit]
        self.idx = idx

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        j = int(self.idx[i])
        img = np.asarray(self.arr[j])                       # (H,W,C)
        x = _to_minus1_1(img, self.dtype).transpose(2, 0, 1)  # -> (C,H,W)
        out = {"image": torch.from_numpy(np.ascontiguousarray(x))}
        if self.genes is not None:
            out["gene_vector"] = torch.from_numpy(np.asarray(self.genes[j], dtype=np.float32))
        return out


def build_dataset(kind: str, split: str = "train", limit: int = 0, subset_frac: float = 1.0,
                  seed: int = 0, cache_root: str | None = None,
                  img_path: str | None = None, gene_path: str | None = None,
                  meta_path: str | None = None) -> Dataset:
    if kind == "npy5c":
        if img_path is None:
            raise ValueError("npy5c requires --img-path")
        ip = Path(img_path)
        gp = Path(gene_path) if gene_path else None
        if split == "val":
            cand = ip.with_name(ip.name.replace("train", "test"))
            if not cand.exists() or cand == ip:
                raise FileNotFoundError("Separate test images required")
            if cand.exists():
                ip = cand
                if gp is not None:
                    cg = gp.with_name(gp.name.replace("train", "test"))
                    if cg.exists():
                        gp = cg
        return Npy5cDataset(ip, gene_path=gp, limit=limit,
                            subset_frac=subset_frac, seed=seed)
    raise ValueError(kind)

def describe(ds: Dataset) -> str:
    ch = getattr(ds, "channels", "?")
    return f"{type(ds).__name__}(n={len(ds)}, C={ch})"
