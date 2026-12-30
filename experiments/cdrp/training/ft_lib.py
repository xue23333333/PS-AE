"""Per-cell input normalization and monitoring during VAE fine-tuning."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

import os
import gzip

CODE = Path(__file__).resolve().parent
ROOT = os.environ.get("CDRP_WORK", ".")
OUT = Path(f"{ROOT}/line1_runs/ft_normx_s0")
IMG_TRAIN = f"{ROOT}/morphdata_v3/train_img_5c.npy"
BASE_CKPT = f"{ROOT}/line1_runs/base_s0/checkpoints/step020000.pt"
ARMS = {
    "ft_q0_normx": 0.0,
    "ft_q0q1_a1_normx": 1.0,
    "ft_q0q1_a5_normx": 5.0,
}


def normalize_x_reg(x: torch.Tensor) -> torch.Tensor:
    mean_hw = x.mean(dim=(2, 3), keepdim=True)
    std_hw = x.std(dim=(2, 3), keepdim=True)
    return (x - mean_hw) / (std_hw + 1e-6)


def latent_geometry(Z: np.ndarray) -> dict:
    Zc = Z - Z.mean(0, keepdims=True)
    S = np.linalg.svd(Zc, compute_uv=False)
    var = S ** 2 / max(float((S ** 2).sum()), 1e-12)
    varp = var[var > 0]
    eff_rank = float(np.exp(-(varp * np.log(varp)).sum()))
    return {
        "eff_rank": eff_rank,
        "pc1_var_ratio": float(var[0]),
        "s1_s2_ratio": float(S[0] / max(S[1], 1e-12)),
        "top10_var": float(var[:10].sum()),
    }


def pc1_intensity_r(Z: np.ndarray, X: np.ndarray) -> float:
    Zc = Z - Z.mean(0, keepdims=True)
    _U, _S, Vt = np.linalg.svd(Zc, full_matrices=False)
    pc1 = Zc @ Vt[0]
    intensity = X.reshape(len(X), -1).mean(1)
    if (not np.isfinite(pc1).all() or not np.isfinite(intensity).all()
            or np.std(pc1) < 1e-12 or np.std(intensity) < 1e-12):
        return 0.0
    r = float(np.corrcoef(pc1, intensity)[0, 1])
    return r if np.isfinite(r) else 0.0


def fewshot_probe(Z: np.ndarray, drugs: np.ndarray, mode: str = "l2",
                  k: int = 5, n_split: int = 10, seed: int = 0) -> dict:
    if mode == "l2":
        Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    else:
        raise ValueError(mode)
    rng = np.random.default_rng(seed)
    uniq = np.unique(drugs)
    top1, top5 = [], []
    for _ in range(n_split):
        ref_idx, qry_idx = [], []
        for d in uniq:
            idx = np.flatnonzero(drugs == d)
            if len(idx) < k + 1:
                continue
            rng.shuffle(idx)
            ref_idx.extend(idx[:k].tolist())
            qry_idx.extend(idx[k:].tolist())
        ref_idx = np.array(ref_idx)
        qry_idx = np.array(qry_idx)
        ref_d = drugs[ref_idx]
        used = [d for d in uniq if np.any(ref_d == d)]
        Zref = Z[ref_idx].astype(np.float64, copy=False)
        proto = np.stack([Zref[ref_d == d].mean(0) for d in used])
        proto_names = np.asarray(used)
        Zq = Z[qry_idx].astype(np.float64, copy=False)
        true = drugs[qry_idx]
        proto_norm = np.sum(proto * proto, axis=1)[None, :]
        kth = min(4, len(used) - 1)
        pred_parts, n5_parts = [], []
        for s in range(0, len(Zq), 2048):
            Zb = Zq[s:s + 2048]
            d2 = np.sum(Zb * Zb, axis=1, keepdims=True) + proto_norm \
                - 2.0 * (Zb @ proto.T)
            d2 = np.maximum(d2, 0.0)
            if len(used) >= 5:
                idx5 = np.argpartition(d2, kth=kth, axis=1)[:, :5]
            else:
                idx5 = np.tile(np.arange(len(used)), (len(Zb), 1))[:, :5]
            best = np.argmin(d2, axis=1)
            pred_parts.append(proto_names[best])
            n5_parts.append(proto_names[idx5])
        pred = np.concatenate(pred_parts, 0)
        nearest5 = np.concatenate(n5_parts, 0)
        assert len(pred) == len(true) == len(nearest5)
        top1.append(float((pred == true).mean()))
        hit5 = np.any(nearest5 == true[:, None], axis=1)
        top5.append(float(hit5.mean()))
    assert np.mean(top5) >= np.mean(top1) - 1e-9, \
        f"top5<top1 bug: top1={np.mean(top1)} top5={np.mean(top5)}"
    return {"top1": float(np.mean(top1)), "top5": float(np.mean(top5)),
            "protocol": f"few-shot k={k}, {len(uniq)} classes, {n_split} splits (fixed)"}


def build_test_labels():
    with gzip.open(CODE.parent/'data'/'test_index.csv.gz', 'rt') as f:
        return {'drug':np.array([r['k_bs13'] for r in csv.DictReader(f)])}


def load_images_norm(path: str, idx=None) -> np.ndarray:
    a = np.load(path, mmap_mode="r")
    if idx is None:
        sel = np.asarray(a)
    else:
        sel = np.asarray(a[idx])
    if sel.dtype == np.uint8:
        out = sel.astype(np.float32) / 127.5 - 1.0
    elif sel.dtype == np.uint16:
        out = sel.astype(np.float32) / 32767.5 - 1.0
    else:
        out = sel.astype(np.float32)
    return np.clip(out, -1.0, 1.0)


def to_nchw(images_np: np.ndarray) -> np.ndarray:
    if images_np.ndim == 4 and images_np.shape[-1] in (1, 3, 5):
        return np.ascontiguousarray(images_np.transpose(0, 3, 1, 2))
    return images_np


def encode_z(ae, images_np: np.ndarray, device="cuda", batch=64):
    images_np = to_nchw(images_np)
    Zs, Rs = [], []
    ae.eval()
    with torch.no_grad():
        for s in range(0, len(images_np), batch):
            xb = torch.tensor(images_np[s:s + batch], dtype=torch.float32, device=device)
            rec, _post, z = ae(xb)
            Zs.append(z.reshape(len(z), -1).float().cpu().numpy())
            Rs.append(rec.clamp(-1, 1).float().cpu().numpy())
    ae.train()
    return np.concatenate(Zs, 0), np.concatenate(Rs, 0)


def write_health_row(row: dict, csv_path: Path, md_path: Path) -> None:
    cols = ["run_name", "step", "recon_mse", "std_z", "eff_rank",
            "pc1_var_ratio", "s1_s2_ratio", "pc1_intensity_r",
            "grad_ratio_actual", "drug_l2_top5", "status"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in cols})
        f.flush()

    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lines = ["# Midrun Health", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            try:
                fv = float(v)
                cells.append(f"{fv:.5g}")
            except (ValueError, TypeError):
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
