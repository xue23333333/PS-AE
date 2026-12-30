"""Image VAE training loop. Use the base arm for the initial 20,000 updates."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parents[3]))

from data import build_dataset, describe                      # noqa: E402
from loss_lib import VAELoss, scaled_lr                       # noqa: E402
from vae_lib import AutoencoderKL, count_params, default_ae_config  # noqa: E402


def build_regularizer(arm: str, args, device):
    if arm == "base":
        return None, None
    if arm == "tpae":
        from controls import make_regularizer
        return make_regularizer("topoae").to(device), "topoae"
    if arm in ("q0", "q0q1"):
        from psae.image_loss import PersistentQ0HeatKernelLoss
        alpha = args.alpha_q1 if arm == "q0q1" else 0.0
        reg = PersistentQ0HeatKernelLoss(
            landmark_ratio=args.landmark_ratio, alpha_q1=alpha, require_cuda=True
        ).to(device)
        return reg, ("q0q1" if arm == "q0q1" else "q0")
    raise ValueError(f"Unknown arm: {arm}")


def latent_stats(Z: np.ndarray) -> dict:
    Zc = Z - Z.mean(0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    var = sv ** 2 / max(float((sv ** 2).sum()), 1e-12)
    rng = np.random.default_rng(0)
    ii = rng.choice(len(Z), size=min(200, len(Z)), replace=False)
    D = np.linalg.norm(Z[ii][:, None, :] - Z[ii][None, :, :], axis=-1)
    off = ~np.eye(len(ii), dtype=bool)
    dcv = float(D[off].std() / max(D[off].mean(), 1e-12))
    return {
        "pc1_var": float(var[0]),
        "pc2_var": float(var[1]) if len(var) > 1 else 0.0,
        "pc_top10_var": float(var[:10].sum()),
        "dist_cv": dcv,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["base", "tpae", "q0", "q0q1"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha-q1", type=float, default=30.0)
    ap.add_argument("--landmark-ratio", type=float, default=0.75)
    ap.add_argument("--lambda-ratio", type=float, default=0.1,
                    help=argparse.SUPPRESS)
    ap.add_argument("--lambda", dest="lambda_abs", type=float, default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--calib-step", type=int, default=2000,
                    help=argparse.SUPPRESS)
    ap.add_argument("--calib-probe", type=int, default=5,
                    help=argparse.SUPPRESS)
    ap.add_argument("--ramp-steps", type=int, default=300)
    ap.add_argument("--in-channels", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--resolution", type=int, default=128)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--ch-mult", default="1,2,4")
    ap.add_argument("--z-channels", type=int, default=4)
    ap.add_argument("--embed-dim", type=int, default=4)
    ap.add_argument("--kl-weight", type=float, default=1e-6)
    ap.add_argument("--perceptual-weight", type=float, default=1.0)
    ap.add_argument("--disc-weight", type=float, default=0.5)
    ap.add_argument("--disc-start-frac", type=float, default=0.4,
                    help=argparse.SUPPRESS)
    ap.add_argument("--disc-norm", default="batch", choices=["batch", "instance"])
    ap.add_argument("--perceptual-backend", default="vgg", choices=["vgg", "alex"])
    ap.add_argument("--base-lr", type=float, default=1.5e-6)
    ap.add_argument("--no-scale-lr", action="store_true")
    ap.add_argument("--total-steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tp-batch", type=int, default=0,
                    help=argparse.SUPPRESS)
    ap.add_argument("--bank-warmup", type=int, default=300,
                    help=argparse.SUPPRESS)
    ap.add_argument("--grad-checkpoint", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"])
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--data", default="npy5c", choices=["npy5c"])
    ap.add_argument("--cache-root", default=str(ROOT / "data/cache"))
    ap.add_argument("--img-path", default=None)
    ap.add_argument("--gene-path", default=None)
    ap.add_argument("--meta-path", default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--subset-frac", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--keep-last", type=int, default=2,
                    help=argparse.SUPPRESS)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-n", type=int, default=256)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    run_dir = Path(args.out)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    tr = build_dataset(args.data, split="train", limit=args.limit,
                       subset_frac=args.subset_frac, seed=args.seed,
                       cache_root=args.cache_root, img_path=args.img_path,
                       gene_path=args.gene_path, meta_path=args.meta_path)
    in_ch = args.in_channels or getattr(tr, "channels", 3)
    dl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=True,
                    persistent_workers=args.workers > 0,
                    generator=torch.Generator().manual_seed(args.seed))
    va = build_dataset(args.data, split="val", limit=0, subset_frac=1.0, seed=0,
                       cache_root=args.cache_root, img_path=args.img_path,
                       gene_path=args.gene_path, meta_path=args.meta_path)
    if len(va) > args.val_n:
        va = torch.utils.data.Subset(va, list(range(args.val_n)))
    print(f"[i] train {describe(tr)}  val n={len(va)}  in_ch={in_ch}", flush=True)

    dd = default_ae_config(in_channels=in_ch, resolution=args.resolution, ch=args.ch,
                           ch_mult=[int(s) for s in args.ch_mult.split(",")],
                           z_channels=args.z_channels)
    ae = AutoencoderKL(dd, embed_dim=args.embed_dim).to(device)
    lr = args.base_lr if args.no_scale_lr else scaled_lr(args.base_lr, args.batch, 1, 1)
    disc_start = int(args.total_steps * args.disc_start_frac)
    criterion = VAELoss(
        disc_start=disc_start, disc_in_channels=in_ch, logvar_init=0.0,
        kl_weight=args.kl_weight, perceptual_weight=args.perceptual_weight,
        disc_weight=args.disc_weight, disc_norm=args.disc_norm,
        perceptual_backend=args.perceptual_backend, device=device,
    ).to(device)

    reg_fn, reg_name = build_regularizer(args.arm, args, device)
    reg_params = [p for p in (reg_fn.parameters() if reg_fn is not None else []) if p.requires_grad]
    opt_ae = torch.optim.Adam(
        list(ae.encoder.parameters()) + list(ae.decoder.parameters()) +
        list(ae.quant_conv.parameters()) + list(ae.post_quant_conv.parameters()) + reg_params,
        lr=lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(criterion.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
    print(f"[i] arm={args.arm} reg={reg_name} AE params={count_params(ae)/1e6:.2f}M "
          f"disc_start={disc_start} lr={lr:.3e} amp={args.amp}", flush=True)

    use_amp = args.amp != "none"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16"))

    step0 = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        ae.load_state_dict(ck["ae"]); criterion.load_state_dict(ck["criterion"])
        opt_ae.load_state_dict(ck["opt_ae"]); opt_d.load_state_dict(ck["opt_d"])
        if reg_fn is not None and ck.get("reg") is not None:
            reg_fn.load_state_dict(ck["reg"])
        step0 = int(ck["step"])
        print(f"[i] resume from {args.resume} @ step {step0}", flush=True)

    cfg = {k: v for k, v in vars(args).items()}
    cfg.update({"in_channels_resolved": in_ch, "lr_resolved": lr,
                "disc_start_resolved": disc_start, "reg_name": reg_name,
                "train_n": len(tr), "torch": torch.__version__,
                "device": torch.cuda.get_device_name(0)})
    (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    log_f = (run_dir / "train_log.jsonl").open("a", encoding="utf-8")
    val_f = (run_dir / "val_log.jsonl").open("a", encoding="utf-8")

    lam_final = args.lambda_abs

    def lam_at(s: int) -> float:
        if reg_fn is None or lam_final is None or lam_final == 0.0:
            return 0.0
        if s < eff_calib_step:
            return 0.0
        frac = (s - eff_calib_step + 1) / max(1, args.ramp_steps)
        return lam_final * min(1.0, frac)

    @torch.no_grad()
    def validate(step_now: int):
        ae.eval(); criterion.perceptual_loss.eval()
        xs, recs, zs = [], [], []
        for i in range(0, len(va), 32):
            b = torch.stack([va[j]["image"] for j in range(i, min(i + 32, len(va)))]).to(device)
            r, _p, z = ae(b)
            xs.append(b.cpu()); recs.append(r.clamp(-1, 1).cpu())
            zs.append(z.reshape(z.shape[0], -1).float().cpu())
        X = torch.cat(xs); R = torch.cat(recs); Z = torch.cat(zs)
        mse = float(F.mse_loss(R, X))
        with torch.no_grad():
            pl = criterion.perceptual_loss(X.to(device), R.to(device)).mean().item()
        st = latent_stats(Z.numpy().astype(np.float64))
        rec = {"step": step_now, "val_mse": round(mse, 6), "val_lpips": round(pl, 6), **st}
        val_f.write(json.dumps(rec) + "\n"); val_f.flush()
        print(f"    [val@{step_now}] mse={mse:.5f} lpips={pl:.4f} "
              f"pc1={st['pc1_var']:.3f} dcv={st['dist_cv']:.3f}", flush=True)
        ae.train()
        return rec

    step = step0
    t0 = time.time()
    t_win = t0
    CALIB_PROBE = max(1, int(getattr(args, "calib_probe", 5)))
    calib_buf: list[tuple[float, float]] = []
    acc = {"nll": 0.0, "reg": 0.0, "reg_w": 0.0, "g": 0.0, "disc": 0.0,
           "rec": 0.0, "n": 0}
    it = iter(dl)
    ae.train(); criterion.train()

    bank_x: list[torch.Tensor] = []
    bank_z: list[torch.Tensor] = []
    bank_cap = max(0, args.tp_batch - args.batch) if args.tp_batch > 0 else 0
    if bank_cap > 0 and bank_cap % args.batch:
        print(f"[warn] tp_batch({args.tp_batch}) - batch({args.batch}) = {bank_cap} "
              f"not divisible by batch, actual cloud size  {args.tp_batch - args.batch + bank_cap % args.batch}"
              f"~{args.tp_batch + args.batch} ", flush=True)

    def cloud_of(x_cur: torch.Tensor, z_cur: torch.Tensor):
        if not bank_z:
            return x_cur.float(), z_cur.float()
        return (torch.cat(bank_x + [x_cur.float()], 0),
                torch.cat(bank_z + [z_cur.float()], 0))

    def bank_push(x_cur: torch.Tensor, z_cur: torch.Tensor) -> None:
        if bank_cap <= 0:
            return
        bank_x.append(x_cur.detach().float())
        bank_z.append(z_cur.detach().float())
        while len(bank_z) > max(1, bank_cap // args.batch):
            bank_x.pop(0); bank_z.pop(0)

    def cloud_n() -> int:
        return (len(bank_z) * args.batch if bank_z else 0) + args.batch

    bank_fill_steps = (0 if bank_cap <= 0
                       else -(-bank_cap // args.batch))
    eff_calib_step = max(args.calib_step, bank_fill_steps)
    if bank_cap > 0 and eff_calib_step > args.calib_step:
        print(f"[i] bank takes {bank_fill_steps} steps to fill, calibration delayed until step {eff_calib_step} "
              f"(originally {args.calib_step})", flush=True)

    while step < args.total_steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl); batch = next(it)
        x = batch["image"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if args.grad_checkpoint:
                posterior = ae.encode(x)
                z = posterior.sample()
                rec = torch.utils.checkpoint.checkpoint(
                    ae.decode, z, use_reentrant=False)
            else:
                rec, posterior, z = ae(x)
            loss_ae, log_ae = criterion(x, rec, posterior, 0, step,
                                        last_layer=ae.get_last_layer(), return_parts=True)

        if (reg_fn is not None and args.lambda_abs is None and lam_final is None
                and step >= eff_calib_step):
            with torch.autocast("cuda", enabled=False):
                g_nll = torch.autograd.grad(log_ae["_nll"], z, retain_graph=True,
                                            allow_unused=True)[0]
                z2 = z.detach().float().requires_grad_(True)
                if bank_z:
                    xc_cal = torch.cat(bank_x + [x.float()], 0)
                    zc_cal = torch.cat(bank_z + [z2], 0)
                else:
                    xc_cal, zc_cal = x.float(), z2
                rv = reg_fn(xc_cal, zc_cal)
                g_reg = torch.autograd.grad(rv, z2, allow_unused=True)[0]
            n1 = float(g_nll.norm()) if g_nll is not None else float("nan")
            n2 = float(g_reg.norm()) if g_reg is not None else float("nan")
            if np.isfinite(n1) and np.isfinite(n2) and n2 > 0 and n1 > 0:
                calib_buf.append((n1, n2))
                if len(calib_buf) >= CALIB_PROBE:
                    m1 = float(np.mean([b[0] for b in calib_buf]))
                    m2 = float(np.mean([b[1] for b in calib_buf]))
                    lam_final = args.lambda_ratio * m1 / m2
                    lam_final = float(np.clip(lam_final, 1e-12, 1e10))
                    print(f"[calib@{step}] mean across {len(calib_buf)} updates: "
                          f"||g_nll||={m1:.4g} ||g_reg||={m2:.4g} "
                          f"r={args.lambda_ratio} -> λ={lam_final:.4g}", flush=True)
                    (run_dir / "calibration.json").write_text(json.dumps(
                        {"step": step, "n_probe": len(calib_buf),
                         "grad_nll_mean": m1, "grad_reg_mean": m2,
                         "grad_nll_single_step_range":
                             [min(b[0] for b in calib_buf), max(b[0] for b in calib_buf)],
                         "grad_reg_single_step_range":
                             [min(b[1] for b in calib_buf), max(b[1] for b in calib_buf)],
                         "reg_value": float(rv), "nll_value": float(log_ae["_nll"]),
                         "lambda_ratio": args.lambda_ratio, "lambda": lam_final}, indent=1),
                        encoding="utf-8")
                else:
                    print(f"[calib] sampling {len(calib_buf)}/{CALIB_PROBE} : "
                          f"||g_nll||={n1:.4g} ||g_reg||={n2:.4g}", flush=True)
            else:
                print(f"[warn] step {step} calibration failed (g_nll={n1}, g_reg={n2})，"
                      f"keeping lambda=0 and retrying", flush=True)

        lam = lam_at(step)
        reg_val = None
        cloud_ready = (bank_cap == 0) or (step >= args.bank_warmup) or (len(bank_z) >= max(1, bank_cap // args.batch))
        if reg_fn is not None and lam > 0 and cloud_ready:
            with torch.autocast("cuda", enabled=False):
                xc, zc = cloud_of(x, z)
                reg_val = reg_fn(xc, zc)
            loss_ae = loss_ae + lam * reg_val.float()
        elif reg_fn is not None and lam > 0 and not cloud_ready:
            print(f"[warn] step {step}  bank not full ({cloud_n()} points), skipping regularization", flush=True)
        bank_push(x, z)
        opt_ae.zero_grad(set_to_none=True)
        scaler.scale(loss_ae).backward()
        if args.grad_clip > 0:
            scaler.unscale_(opt_ae)
            torch.nn.utils.clip_grad_norm_(list(ae.parameters()) + reg_params, args.grad_clip)
        scaler.step(opt_ae); scaler.update()

        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            d_loss, log_d = criterion(x, rec.detach(), posterior, 1, step)
        opt_d.zero_grad(set_to_none=True)
        scaler.scale(d_loss).backward()
        scaler.step(opt_d); scaler.update()
        step += 1

        for k, v in (("nll", float(log_ae["nll_loss"])), ("g", float(log_ae["g_loss"])),
                     ("disc", float(log_d["disc_loss"])), ("rec", float(log_ae["rec_loss"])),
                     ("reg", 0.0 if reg_val is None else float(reg_val)),
                     ("reg_w", 0.0 if (reg_val is None or not lam_final)
                      else float(lam_final * reg_val.detach()))):
            acc[k] += v
        acc["n"] += 1

        if step % args.log_every == 0 or step == 1:
            now = time.time()
            el = now - t_win
            t_win = now
            n = max(acc["n"], 1)
            cn = max(cloud_n(), 1)
            reg_pp = acc["reg"] / n / cn
            rec_log = {"step": step, "nll": round(acc["nll"] / n, 4),
                       "rec": round(acc["rec"] / n, 4), "reg_pp": round(reg_pp, 10),
                       "reg_pp_rel": round(reg_pp / max(acc["nll"] / n, 1e-12), 6),
                       "reg": round(acc["reg"] / n, 6), "g": round(acc["g"] / n, 3),
                       "disc": round(acc["disc"] / n, 3), "lambda": lam_final or 0.0,
                       "cloud_n": cloud_n(),
                       "spm": round(acc["n"] / el * 60, 2),
                       "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            log_f.write(json.dumps(rec_log) + "\n"); log_f.flush()
            print(f"[{step}/{args.total_steps}] nll={rec_log['nll']:.4g} rec={rec_log['rec']:.4g} "
                  f"reg={rec_log['reg']:.4g} λ={rec_log['lambda']:.3g} "
                  f"cloud={rec_log['cloud_n']} "
                  f"reg_pp={rec_log['reg_pp']:.4g} {rec_log['spm']:.1f} it/min "
                  f"peak={rec_log['peak_gb']}GB", flush=True)
            acc = {"nll": 0.0, "reg": 0.0, "reg_w": 0.0, "g": 0.0, "disc": 0.0,
                   "rec": 0.0, "n": 0}

        if args.val_every > 0 and (step % args.val_every == 0 or step == args.total_steps):
            validate(step)
        if step % args.save_every == 0 or step == args.total_steps:
            torch.save({"ae": ae.state_dict(), "criterion": criterion.state_dict(),
                        "opt_ae": opt_ae.state_dict(), "opt_d": opt_d.state_dict(),
                        "reg": reg_fn.state_dict() if reg_fn is not None else None,
                        "step": step, "config": cfg, "lambda": lam_final},
                       run_dir / "checkpoints" / f"step{step:06d}.pt")
    log_f.close(); val_f.close()
    print(f"[done] {run_dir}  elapsed {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
