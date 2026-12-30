"""Training-set gene standardization and trainable expression conditioning."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import s2_lib as S

GENE_DIM = S.GENE_DIM
CTX_OUT = S.CTX_OUT
CTX_DIM = S.CTX_DIM
N_TOKENS = S.N_TOKENS

DEFAULT_CLIP = 10.0


class GeneStandardizer:

    def __init__(self, mean: np.ndarray, std: np.ndarray, clip: float = DEFAULT_CLIP,
                 mode: str = "zscore_clip"):
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, -1)
        self.std = np.maximum(np.asarray(std, dtype=np.float32).reshape(1, -1), 1e-6)
        self.clip = float(clip)
        self.mode = mode

    @classmethod
    def fit_from_train(cls, train_gene_path: str, clip: float = DEFAULT_CLIP,
                       chunk: int = 8192) -> "GeneStandardizer":
        a = np.load(train_gene_path, mmap_mode="r")
        n, d = a.shape
        s = np.zeros(d, dtype=np.float64)
        ss = np.zeros(d, dtype=np.float64)
        for i in range(0, n, chunk):
            b = np.asarray(a[i:i + chunk], dtype=np.float64)
            s += b.sum(0)
            ss += (b ** 2).sum(0)
        mean = s / n
        var = np.maximum(ss / n - mean ** 2, 0.0)
        std = np.sqrt(var)
        return cls(mean.astype(np.float32), std.astype(np.float32), clip=clip)

    def __call__(self, g):
        if isinstance(g, torch.Tensor):
            m = torch.as_tensor(self.mean, device=g.device, dtype=g.dtype)
            s = torch.as_tensor(self.std, device=g.device, dtype=g.dtype)
            x = (g - m) / s
            if self.clip > 0:
                x = torch.clamp(x, -self.clip, self.clip)
            return x
        x = (np.asarray(g, dtype=np.float32) - self.mean) / self.std
        if self.clip > 0:
            x = np.clip(x, -self.clip, self.clip)
        return x

    def meta(self) -> dict:
        return {"gene_mean": self.mean.reshape(-1).tolist(),
                "gene_std": self.std.reshape(-1).tolist(),
                "gene_clip": float(self.clip),
                "preprocess_mode": self.mode}


class GeneContextV2(nn.Module):
    def __init__(self, gene_dim=GENE_DIM, out_dim=CTX_OUT, ctx_dim=CTX_DIM):
        super().__init__()
        self.out_dim = out_dim
        self.ctx_dim = ctx_dim
        self.model = nn.Linear(gene_dim, ctx_dim * out_dim ** 2)
        self.norm = nn.LayerNorm(ctx_dim)

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        x = self.model(g.to(self.model.weight.dtype))
        x = x.reshape(x.shape[0], self.out_dim ** 2, self.ctx_dim)
        return self.norm(x)


def build_gene_context_v2(device="cuda", seed: int = 1234, trainable: bool = False) -> GeneContextV2:
    ctx = GeneContextV2()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in ctx.named_parameters():
            if name.startswith("norm."):
                continue
            p.copy_(torch.empty_like(p).uniform_(-0.05, 0.05, generator=gen))
    ctx = ctx.to(device)
    for p in ctx.parameters():
        p.requires_grad_(bool(trainable))
    ctx.train(bool(trainable))
    return ctx


def make_diffusion_v2(device="cuda", bf16: bool = False, trainable_gene_ctx: bool = False,
                      ctx_seed: int = 1234):
    S._patch_unet_ts_dtype(torch.bfloat16 if bf16 else torch.float32)
    unet = S.build_unet(device)
    ctx = build_gene_context_v2(device, seed=ctx_seed, trainable=trainable_gene_ctx)
    diff = S.Diffusion(unet, ctx).to(device)
    if bf16:
        diff = diff.to(torch.bfloat16)
        diff.unet.dtype = torch.bfloat16
    return diff


def diffusion_loss_v2(diff, x0, gene_raw, stdz: GeneStandardizer, cfg_drop: float = 0.1,
                      mode: str = "l1", t=None, noise=None):
    import torch.nn.functional as F
    dt = diff.unet.dtype
    x0 = x0.to(dt)
    b = x0.shape[0]
    if t is None:
        t = torch.randint(0, diff.num_timesteps, (b,), device=x0.device)
    if noise is None:
        noise = torch.randn_like(x0)
    xt = diff.q_sample(x0, t, noise)

    g = stdz(gene_raw).to(dt)
    if cfg_drop > 0:
        mask = torch.rand(b, device=g.device) < cfg_drop
        g = g.clone()
        g[mask] = 0.0

    c = diff.gene_ctx(g)
    pred = diff.unet(xt, t, context=c)
    if mode == "mse":
        return F.mse_loss(pred.float(), noise.float())
    return F.l1_loss(pred.float(), noise.float())


@torch.no_grad()
def run_probe(diff, stdz: GeneStandardizer, id_raw: np.ndarray, ood_raw: np.ndarray,
              t_list=(100, 500), seed: int = 2024):
    device = diff.betas.device
    dt = diff.unet.dtype
    gi = torch.as_tensor(stdz(id_raw), device=device, dtype=dt)
    go = torch.as_tensor(stdz(ood_raw), device=device, dtype=dt)
    cid = diff.gene_ctx(gi)
    cood = diff.gene_ctx(go)
    czero = diff.gene_ctx(torch.zeros(1, GENE_DIM, device=device, dtype=dt))

    res = {
        "ctx_norm_cond": float(cid.reshape(cid.shape[0], -1).norm(dim=1).mean()),
        "ctx_norm_uncond": float(czero.reshape(1, -1).norm()),
    }

    gen = torch.Generator(device="cpu").manual_seed(seed)
    z1 = torch.randn(1, S.LAT_C, S.LAT_H, S.LAT_W, generator=gen).to(device=device, dtype=dt)
    zt = z1.repeat(len(gi), 1, 1, 1)

    for t in t_list:
        tt = torch.full((len(gi),), int(t), dtype=torch.long, device=device)
        eps0 = diff.unet(zt, tt, context=czero.expand(len(gi), -1, -1)).float()
        eps_i = diff.unet(zt, tt, context=cid).float()
        eps_o = diff.unet(zt, tt, context=cood).float()
        n0 = eps0.reshape(len(gi), -1).norm(dim=1).clamp_min(1e-8)

        def _rel(eps):
            return ((eps.reshape(len(gi), -1) - eps0.reshape(len(gi), -1)).norm(dim=1) / n0)

        res[f"sens_id_t{t}"] = float(_rel(eps_i).mean())
        res[f"sens_ood_t{t}"] = float(_rel(eps_o).mean())

        def _pair(eps):
            e = eps.reshape(len(eps), -1)
            vals = []
            for i in range(len(e)):
                for j in range(i + 1, len(e)):
                    vals.append(float((e[i] - e[j]).norm() / e[i].norm().clamp_min(1e-8)))
            return float(np.mean(vals)) if vals else 0.0

        if t == t_list[-1]:
            res["pair_id"] = _pair(eps_i)
            res["pair_ood"] = _pair(eps_o)
    return res


PROBE_KEYS = ["ctx_norm_cond", "ctx_norm_uncond", "sens_id_t100", "sens_id_t500",
              "sens_ood_t100", "sens_ood_t500", "pair_id", "pair_ood"]


def format_probe_line(step, loss, pr: dict) -> str:
    g = lambda k: pr.get(k, float("nan"))
    return ("step=%d loss=%.5f ctx_norm_cond=%.3f ctx_norm_uncond=%.3f "
            "sens_id_t100=%.4f sens_id_t500=%.4f sens_ood_t100=%.4f sens_ood_t500=%.4f "
            "pair_id_t500=%.4f pair_ood_t500=%.4f"
            % (step, loss, g("ctx_norm_cond"), g("ctx_norm_uncond"),
               g("sens_id_t100"), g("sens_id_t500"),
               g("sens_ood_t100"), g("sens_ood_t500"),
               g("pair_id"), g("pair_ood")))


def save_ckpt_v2(path, diff, ema_unet, ema_ctx, step: int, meta: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "unet": diff.unet.state_dict(),
        "gene_ctx": diff.gene_ctx.state_dict(),
        "ema": ema_unet.state_dict() if ema_unet is not None else None,
        "ema_gene_ctx": ema_ctx.state_dict() if ema_ctx is not None else None,
        "trainable_gene_ctx": bool(getattr(diff.gene_ctx, "_trainable", False)),
        "step": int(step),
        "meta": meta,
    }, path)


def load_diff_v2(ckpt_path, device="cuda", use_ema: bool = True):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    trainable = bool(ck.get("trainable_gene_ctx", False))
    diff = make_diffusion_v2(device, bf16=False, trainable_gene_ctx=False)
    diff.unet.load_state_dict(ck["unet"], strict=True)
    diff.gene_ctx.load_state_dict(ck["gene_ctx"], strict=True)

    if use_ema and ck.get("ema"):
        ema = S.EMA(diff)
        ema.load_state_dict(ck["ema"])
        S.ema_to_model(ema, diff)
    if use_ema and ck.get("ema_gene_ctx"):
        sd = {k: v.to(diff.gene_ctx.state_dict()[k].dtype)
              for k, v in ck["ema_gene_ctx"].items()}
        diff.gene_ctx.load_state_dict(sd, strict=True)

    diff.eval()
    stdz = GeneStandardizer(np.array(meta["gene_mean"], dtype=np.float32),
                            np.array(meta["gene_std"], dtype=np.float32),
                            clip=float(meta.get("gene_clip", DEFAULT_CLIP)),
                            mode=meta.get("preprocess_mode", "zscore_clip"))
    return diff, ck, stdz
