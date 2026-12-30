"""Latent export, conditional diffusion and DDIM sampling."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.environ.get("CDRP_WORK", ".")

IMG_DIR = f"{ROOT}/morphdata_v3"
OUT = Path(f"{ROOT}/line1_runs/stage2")
LAT_DIR = OUT / "latents"
RUN_DIR = OUT / "runs"
SAMP_DIR = OUT / "samples"
REP_DIR = OUT / "reports"

ARMS = {
    "base": f"{ROOT}/line1_runs/base_s0/checkpoints/step020000.pt",
    "tpae": f"{ROOT}/line1_runs/tpae_s0/checkpoints/step020000.pt",
    "q0_normx": f"{ROOT}/line1_runs/ft_normx_s0/runs/ft_q0_normx/checkpoints/step025000.pt",
    "q0q1_a1": f"{ROOT}/line1_runs/ft_normx_s0/runs/ft_q0q1_a1_normx/checkpoints/step025000.pt",
    "base_25k": f"{ROOT}/line1_runs/ft_seed_s0/runs/ft_base_25k/checkpoints/step025000.pt",
}

LAT_C, LAT_H, LAT_W = 4, 32, 32
LAT_DIM = LAT_C * LAT_H * LAT_W           # 4096
N_TRAIN, N_TEST = 103781, 11520

GENE_DIM = 977
CTX_DIM = 12
CTX_OUT = 32
N_TOKENS = CTX_OUT ** 2   # 1024

T_TIMESTEPS = 1000
BETA_START, BETA_END = 0.0015, 0.0155


def load_vae(arm: str, device: str = "cuda"):
    from vae_lib import AutoencoderKL, default_ae_config
    ck = torch.load(ARMS[arm], map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if "name" in cfg and "in_channels_resolved" not in cfg:
        base = torch.load(ARMS["base"], map_location="cpu", weights_only=False)
        cfg = base["config"]
    embed_dim = int(cfg.get("embed_dim", 4))
    dd = default_ae_config(in_channels=5, resolution=128, ch=128,
                           ch_mult=(1, 2, 4), z_channels=4)
    ae = AutoencoderKL(dd, embed_dim=embed_dim).to(device)
    ae.load_state_dict(ck["ae"])
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae


def images_to_tensor(batch_np: np.ndarray, device="cuda") -> torch.Tensor:
    x = np.asarray(batch_np, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(x).permute(0, 3, 1, 2).to(device, non_blocking=True)


def cache_paths(arm: str, split: str):
    return LAT_DIR / f"{arm}_{split}.npy", LAT_DIR / f"{arm}_{split}_scales.json"


@torch.no_grad()
def extract_latents(arm: str, split: str = "train", batch: int = 64,
                    limit: int | None = None, device="cuda") -> dict:
    LAT_DIR.mkdir(parents=True, exist_ok=True)
    src = f"{IMG_DIR}/{split}_img_5c.npy"
    x = np.load(src, mmap_mode="r")
    n = len(x) if limit is None else min(limit, len(x))
    ae = load_vae(arm, device)
    out = np.empty((n, LAT_DIM), dtype=np.float16)
    for s in range(0, n, batch):
        e = min(s + batch, n)
        xb = images_to_tensor(x[s:e], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            post = ae.encode(xb)
            z = post.mode()
        out[s:e] = z.reshape(len(z), -1).float().cpu().numpy().astype(np.float16)
        if (s // batch) % 50 == 0:
            print(f"[extract {arm}/{split}] {e}/{n}", flush=True)
    del ae
    torch.cuda.empty_cache()

    z32 = out.astype(np.float32)
    mean = float(z32.mean())
    std = float(z32.std())
    npy, js = cache_paths(arm, split)
    np.save(npy, out)
    meta = {"arm": arm, "split": split, "n": int(n), "mean": mean, "std": std,
            "shape": [LAT_C, LAT_H, LAT_W], "dtype": "float16"}
    js.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[extract {arm}/{split}] mean={mean:.4f} std={std:.4f} -> {npy}", flush=True)
    return meta


def load_latents(arm: str, split: str) -> tuple[np.ndarray, float, float]:
    npy, js = cache_paths(arm, split)
    meta = json.loads(js.read_text(encoding="utf-8"))
    return np.load(npy, mmap_mode="r"), float(meta["mean"]), float(meta["std"])


class GeneContext(nn.Module):

    def __init__(self, gene_dim=GENE_DIM, out_dim=CTX_OUT, ctx_dim=CTX_DIM):
        super().__init__()
        self.out_dim, self.ctx_dim = out_dim, ctx_dim
        self.model = nn.Linear(gene_dim, ctx_dim * out_dim ** 2)

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        x = self.model(g.to(self.model.weight.dtype))
        return x.reshape(x.shape[0], self.out_dim ** 2, self.ctx_dim)


def build_gene_context(device="cuda", seed: int = 1234) -> GeneContext:
    g = torch.Generator(device="cpu").manual_seed(seed)
    ctx = GeneContext()
    with torch.no_grad():
        for p in ctx.parameters():
            p.copy_(torch.empty_like(p).uniform_(-0.05, 0.05, generator=g))
    ctx = ctx.to(device).eval()
    for p in ctx.parameters():
        p.requires_grad_(False)
    return ctx


def _extract(a: torch.Tensor, t: torch.Tensor, shape) -> torch.Tensor:
    out = a.gather(0, t)
    while out.dim() < len(shape):
        out = out[..., None]
    return out


class Diffusion(nn.Module):

    def __init__(self, unet, gene_ctx, timesteps=T_TIMESTEPS,
                 beta_start=BETA_START, beta_end=BETA_END):
        super().__init__()
        self.unet = unet
        self.gene_ctx = gene_ctx
        self.num_timesteps = timesteps
        betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, timesteps,
                               dtype=torch.float64) ** 2
        ac = torch.cumprod(1.0 - betas, dim=0)
        acp = torch.cat([torch.ones(1, dtype=torch.float64), ac[:-1]])
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas_cumprod", ac.float())
        self.register_buffer("alphas_cumprod_prev", acp.float())
        self.register_buffer("sqrt_ac", torch.sqrt(ac).float())
        self.register_buffer("sqrt_1mac", torch.sqrt(1.0 - ac).float())

    @property
    def device(self):
        return self.betas.device

    def q_sample(self, x0, t, noise):
        return _extract(self.sqrt_ac, t, x0.shape) * x0 + \
            _extract(self.sqrt_1mac, t, x0.shape) * noise

    def apply_model(self, x, t, c):
        return self.unet(x, t, context=c)

    def embed_gene(self, gene):
        return self.gene_ctx(gene)

    def loss(self, x0, gene, cfg_drop: float = 0.1, mode: str = "l1",
             t=None, noise=None):
        dt = self.unet.dtype
        x0 = x0.to(dt)
        b = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.num_timesteps, (b,), device=x0.device)
        if noise is None:
            noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        g = gene
        if cfg_drop > 0:
            mask = torch.rand(b, device=gene.device) < cfg_drop
            g = gene.clone()
            g[mask] = 0.0
        c = self.gene_ctx(g)
        pred = self.unet(xt, t, context=c)
        if mode == "mse":
            return F.mse_loss(pred.float(), noise.float())
        return F.l1_loss(pred.float(), noise.float())


def build_unet(device="cuda"):
    from ldm.modules.diffusionmodules.openaimodel import UNetModel
    unet = UNetModel(
        image_size=LAT_H, in_channels=LAT_C, out_channels=LAT_C,
        model_channels=192, attention_resolutions=[1, 2, 4, 8],
        num_res_blocks=2, channel_mult=[1, 2, 2, 4, 4], num_heads=8,
        use_scale_shift_norm=True, resblock_updown=True,
        use_spatial_transformer=True, transformer_depth=1,
        context_dim=CTX_DIM, legacy=True,
    )
    return unet.to(device)


def _patch_unet_ts_dtype(dtype):
    import ldm.modules.diffusionmodules.openaimodel as OAI
    if getattr(OAI, "_ts_dtype_patched", None) == dtype:
        return
    orig = getattr(OAI, "_ts_dtype_orig", None) or OAI.timestep_embedding

    def _ts(timesteps, dim, *a, **k):
        return orig(timesteps, dim, *a, **k).to(dtype)

    OAI._ts_dtype_orig = orig
    OAI.timestep_embedding = _ts
    OAI._ts_dtype_patched = dtype


def make_diffusion(device="cuda", bf16: bool = False) -> "Diffusion":
    _patch_unet_ts_dtype(torch.bfloat16 if bf16 else torch.float32)
    unet = build_unet(device)
    ctx = build_gene_context(device)
    diff = Diffusion(unet, ctx).to(device)
    if bf16:
        diff = diff.to(torch.bfloat16)
        diff.unet.dtype = torch.bfloat16
    return diff


class EMA:
    def __init__(self, model: nn.Module):
        self.shadow = {k: v.detach().clone().float()
                       for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}

    @staticmethod
    def decay_for(step: int, cap: float = 0.9999) -> float:
        return min(cap, (1.0 + step) / (10.0 + step))

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        d = self.decay_for(step)
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.detach().clone().float() for k, v in sd.items()}


@torch.no_grad()
def ema_to_model(ema: EMA, model: nn.Module):
    sd = model.state_dict()
    new = {}
    for k, v in sd.items():
        new[k] = ema.shadow[k].to(v.dtype) if k in ema.shadow else v
    model.load_state_dict(new, strict=True)
    return model


@torch.no_grad()
def sample_latents(diff: Diffusion, gene: torch.Tensor, n: int, ddim_steps: int = 50,
                   cfg_scale: float = 1.0, batch: int = 64, seed: int = 0,
                   device="cuda") -> np.ndarray:
    from ldm.models.diffusion.ddim import DDIMSampler
    sampler = DDIMSampler(diff)
    uncond = diff.gene_ctx(torch.zeros(1, GENE_DIM, device=device))
    out = []
    for s in range(0, n, batch):
        e = min(s + batch, n)
        c = diff.gene_ctx(gene[s:e].to(device))
        uc = uncond.expand(c.shape[0], -1, -1) if cfg_scale != 1.0 else None
        torch.manual_seed(seed + s)
        z, _ = sampler.sample(
            S=ddim_steps, batch_size=e - s, shape=(LAT_C, LAT_H, LAT_W),
            conditioning=c, eta=0.0, verbose=False,
            unconditional_guidance_scale=cfg_scale,
            unconditional_conditioning=uc)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out, 0)


@torch.no_grad()
def decode_latents(arm: str, z_np: np.ndarray, mean: float, std: float,
                   scale_to_std: bool = True, batch: int = 64,
                   device="cuda") -> np.ndarray:
    ae = load_vae(arm, device)
    out = []
    for s in range(0, len(z_np), batch):
        z = torch.from_numpy(np.asarray(z_np[s:s + batch], dtype=np.float32)).to(device)
        if z.dim() == 2:
            z = z.reshape(len(z), LAT_C, LAT_H, LAT_W)
        if scale_to_std:
            z = z * std + mean
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = ae.decode(z).clamp(-1, 1)
        out.append(img.float().permute(0, 2, 3, 1).cpu().numpy())
    del ae
    torch.cuda.empty_cache()
    return np.concatenate(out, 0)


def make_lr_lambda(warmup: int, total: int | None = None):
    def fn(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        return 1.0
    return fn


def save_ckpt(path: Path, diff: Diffusion, ema: EMA, step: int, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"unet": diff.unet.state_dict(),
                "gene_ctx": diff.gene_ctx.state_dict(),
                "ema": ema.state_dict(),
                "step": step, "meta": meta}, path)


def ensure_dirs():
    for d in (LAT_DIR, RUN_DIR, SAMP_DIR, REP_DIR):
        d.mkdir(parents=True, exist_ok=True)
