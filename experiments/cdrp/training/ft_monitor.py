"""Fine-tuning loop with per-branch gradient calibration and a detached memory bank."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import ft_lib as L

CODE = L.CODE


from data import build_dataset                                    # noqa: E402
from loss_lib import VAELoss, scaled_lr                           # noqa: E402
from vae_lib import AutoencoderKL, default_ae_config              # noqa: E402
from psae.image_loss import PersistentQ0HeatKernelLoss        # noqa: E402
from controls import make_regularizer                              # noqa: E402

TARGET_GRAD_RATIO = 0.05
CALIB_STEP_LOCAL = 200
RAMP_STEPS = 100
DRIFT_WARN = 0.25
HEALTH_EVERY = 1000
HEALTH_N = 1024
COLLAPSE_EFFRANK = 100
COLLAPSE_PC1 = 0.35
CKPT_KEEP_LAST = 2


def is_collapse(row: dict) -> bool:
    vals = [row.get("recon_mse"), row.get("std_z"), row.get("eff_rank"),
            row.get("pc1_var_ratio"), row.get("grad_ratio_actual")]
    if any(v is None or (isinstance(v, float) and not math.isfinite(v)) for v in vals):
        return True
    if row["eff_rank"] < COLLAPSE_EFFRANK or row["pc1_var_ratio"] > COLLAPSE_PC1:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, choices=list(L.ARMS.keys()))
    ap.add_argument("--alpha-q1", type=float, required=True)
    ap.add_argument("--total-steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tp-batch", type=int, default=64)
    ap.add_argument("--amp", default="bf16", choices=["none", "bf16", "fp16"])
    ap.add_argument("--base-lr", type=float, default=1.5e-6)
    ap.add_argument("--landmark-ratio", type=float, default=0.75)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--base-ckpt", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out-root", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--run-name", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--no-reg", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--reg-arm", default="q0", choices=["q0", "q0q1", "tpae"],
                    help=argparse.SUPPRESS)
    ap.add_argument("--lambda", dest="lambda_abs", type=float, default=None,
                    help=argparse.SUPPRESS)
    args = ap.parse_args()
    REG_X_NORM = args.reg_arm in ("q0", "q0q1")

    def reg_x(xc):
        return L.normalize_x_reg(xc) if REG_X_NORM else xc

    from pathlib import Path as _P
    base_ckpt = args.base_ckpt or L.BASE_CKPT
    out_root = _P(args.out_root) if args.out_root else L.OUT
    name = args.run_name or args.name
    run_dir = out_root / "runs" / name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "midrun_health.csv"
    md_path = out_root / "midrun_health.md"
    log_f = (run_dir / "train_log.jsonl").open("w", encoding="utf-8")

    torch.manual_seed(0); np.random.seed(0); torch.cuda.manual_seed_all(0)
    device = "cuda"
    dev = device

    tr = build_dataset("npy5c", split="train", img_path=L.IMG_TRAIN, seed=0)
    dl = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                    drop_last=True, pin_memory=True,
                    persistent_workers=args.workers > 0,
                    generator=torch.Generator().manual_seed(0))
    print(f"[i] train n={len(tr)}", flush=True)

    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    cfg0 = ck["config"]
    cm = cfg0["ch_mult"]
    ch_mult = cm if isinstance(cm, (list, tuple)) else [int(s) for s in str(cm).split(",")]
    dd = default_ae_config(in_channels=cfg0["in_channels_resolved"],
                           resolution=cfg0["resolution"], ch=cfg0["ch"],
                           ch_mult=[int(x) for x in ch_mult],
                           z_channels=cfg0["z_channels"])
    ae = AutoencoderKL(dd, embed_dim=cfg0["embed_dim"]).to(dev)
    ae.load_state_dict(ck["ae"])

    criterion = VAELoss(
        disc_start=0, disc_in_channels=cfg0["in_channels_resolved"], logvar_init=0.0,
        kl_weight=1e-6, perceptual_weight=1.0, disc_weight=0.5, disc_norm="batch",
        perceptual_backend="vgg", device=device,
    ).to(dev)
    criterion.load_state_dict(ck["criterion"])
    lr = scaled_lr(args.base_lr, args.batch, 1, 1)
    opt_ae = torch.optim.Adam(
        list(ae.encoder.parameters()) + list(ae.decoder.parameters()) +
        list(ae.quant_conv.parameters()) + list(ae.post_quant_conv.parameters()),
        lr=lr, betas=(0.5, 0.9))
    opt_ae.load_state_dict(ck["opt_ae"])
    opt_d = torch.optim.Adam(criterion.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_d.load_state_dict(ck["opt_d"])

    if args.reg_arm == "tpae":
        reg_fn = make_regularizer("topoae").to(dev)
    else:
        alpha = args.alpha_q1 if args.reg_arm == "q0q1" else 0.0
        reg_fn = PersistentQ0HeatKernelLoss(
            landmark_ratio=args.landmark_ratio, alpha_q1=alpha,
            require_cuda=True).to(dev)
    reg_params = [p for p in reg_fn.parameters() if p.requires_grad]
    if reg_params:
        opt_ae.add_param_group({"params": reg_params, "lr": lr, "betas": (0.5, 0.9)})
    else:
        print("[i] reg_fn has no trainable parameters", flush=True)

    use_amp = args.amp != "none"
    amp_dtype = torch.bfloat16 if args.amp == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp == "fp16"))

    step0 = int(ck["step"])
    global_start = step0
    total = args.total_steps
    print(f"[i] {name} alpha_q1={args.alpha_q1} resume@{step0} -> {step0+total} "
          f"lr={lr:.3e} amp={args.amp}", flush=True)

    bank_x, bank_z = [], []
    bank_cap = max(0, args.tp_batch - args.batch)

    def cloud_of(x_cur, z_cur):
        if not bank_z:
            return x_cur.float(), z_cur.float()
        return (torch.cat(bank_x + [x_cur.float()], 0),
                torch.cat(bank_z + [z_cur.float()], 0))

    def bank_push(x_cur, z_cur):
        if bank_cap <= 0:
            return
        bank_x.append(x_cur.detach().float())
        bank_z.append(z_cur.detach().float())
        while len(bank_z) > max(1, bank_cap // args.batch):
            bank_x.pop(0); bank_z.pop(0)

    def cloud_n():
        return (len(bank_z) * args.batch if bank_z else 0) + args.batch

    lam_final = args.lambda_abs
    calib_buf = []
    CALIB_PROBE = 5
    grad_ratio_log = []
    drift_warned = False

    def lam_at(local_step: int) -> float:
        if lam_final is None or lam_final == 0.0 or local_step < CALIB_STEP_LOCAL:
            return 0.0
        frac = (local_step - CALIB_STEP_LOCAL + 1) / max(1, RAMP_STEPS)
        return lam_final * min(1.0, frac)

    va_test_path = f"{L.ROOT}/morphdata_v3/test_img_5c.npy"
    health_n = min(HEALTH_N, len(np.load(va_test_path, mmap_mode="r")))
    hx = L.load_images_norm(va_test_path, np.arange(health_n))  # [-1,1], NHWC
    hlabels = L.build_test_labels()
    hdrug = hlabels["drug"][:health_n]

    @torch.no_grad()
    def snapshot_health(grad_ratio_actual: float, gstep: int) -> dict:
        Z, R = L.encode_z(ae, hx, device=device, batch=64)
        mse = float(np.mean((R - L.to_nchw(hx)) ** 2))
        geo = L.latent_geometry(Z)
        p1r = L.pc1_intensity_r(Z, L.to_nchw(hx))
        probe = L.fewshot_probe(Z, hdrug, mode="l2", k=5, n_split=3)
        row = {
            "run_name": name, "step": gstep,
            "recon_mse": mse, "std_z": float(Z.std()),
            "eff_rank": geo["eff_rank"], "pc1_var_ratio": geo["pc1_var_ratio"],
            "s1_s2_ratio": geo["s1_s2_ratio"], "pc1_intensity_r": p1r,
            "grad_ratio_actual": grad_ratio_actual,
            "drug_l2_top5": probe["top5"],
            "status": "OK",
        }
        return row

    ae.train(); criterion.train()
    it = iter(dl)
    t0 = time.time()
    consecutive_collapse = 0
    best_top5 = -1.0
    best_ckpt_path = None
    stopped_early = False
    acc = {"nll": 0.0, "reg": 0.0, "n": 0}
    grad_ratio_actual = 0.0

    for local in range(1, total + 1):
        gstep = global_start + local
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl); batch = next(it)
        x = batch["image"].to(device, non_blocking=True)

        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            rec, posterior, z = ae(x)
            loss_ae, log_ae = criterion(x, rec, posterior, 0, gstep,
                                        last_layer=ae.get_last_layer(), return_parts=True)

        if lam_final is None and local >= CALIB_STEP_LOCAL:
            with torch.autocast("cuda", enabled=False):
                g_nll = torch.autograd.grad(log_ae["_nll"], z, retain_graph=True,
                                             allow_unused=True)[0]
                z2 = z.detach().float().requires_grad_(True)
                xc_cal, zc_cal = cloud_of(x, z2)
                xc_cal = reg_x(xc_cal)
                rv = reg_fn(xc_cal, zc_cal)
                g_reg = torch.autograd.grad(rv, z2, allow_unused=True)[0]
            n1 = float(g_nll.norm()) if g_nll is not None else float("nan")
            n2 = float(g_reg.norm()) if g_reg is not None else float("nan")
            if np.isfinite(n1) and np.isfinite(n2) and n1 > 0 and n2 > 0:
                calib_buf.append((n1, n2))
                if len(calib_buf) >= CALIB_PROBE:
                    m1 = float(np.mean([b[0] for b in calib_buf]))
                    m2 = float(np.mean([b[1] for b in calib_buf]))
                    lam_final = float(np.clip(TARGET_GRAD_RATIO * m1 / m2, 1e-12, 1e10))
                    print(f"[calib@{gstep}] ||g_nll||={m1:.4g} ||g_reg||={m2:.4g} "
                          f"target={TARGET_GRAD_RATIO} -> λ={lam_final:.4g}", flush=True)
                    (run_dir / "calibration.json").write_text(json.dumps({
                        "step": gstep, "n_probe": len(calib_buf),
                        "grad_nll_mean": m1, "grad_reg_mean": m2,
                        "target_grad_ratio": TARGET_GRAD_RATIO, "lambda": lam_final,
                        "x_reg": ("per-sample per-channel (H,W) normalize"
                                  if REG_X_NORM else "raw (topology needs pixel geometry)"),
                    }, indent=1), encoding="utf-8")
            else:
                print(f"[warn] calibration failed nll={n1} reg={n2}, retry next step", flush=True)

        lam = 0.0 if args.no_reg else lam_at(local)
        reg_val = None
        cloud_ready = bank_cap == 0 or len(bank_z) >= max(1, bank_cap // args.batch)
        if lam > 0 and cloud_ready:
            with torch.autocast("cuda", enabled=False):
                xc, zc = cloud_of(x, z)
                xc = reg_x(xc)
                reg_val = reg_fn(xc, zc)
            loss_ae = loss_ae + lam * reg_val.float()
        bank_push(x, z)

        if local % 50 == 0 and lam_final is not None:
            with torch.autocast("cuda", enabled=False):
                g_nll2 = torch.autograd.grad(log_ae["_nll"], z, retain_graph=True,
                                              allow_unused=True)[0]
                g_reg2 = torch.autograd.grad(reg_val, z, retain_graph=True, allow_unused=True)[0] if reg_val is not None else None
            nn_ = float(g_nll2.norm()) if g_nll2 is not None else float("nan")
            nr_ = float(g_reg2.norm()) if g_reg2 is not None else float("nan")
            if np.isfinite(nn_) and np.isfinite(nr_) and nn_ > 0:
                grad_ratio_actual = lam * nr_ / nn_
                grad_ratio_log.append(grad_ratio_actual)
                rel = abs(grad_ratio_actual / TARGET_GRAD_RATIO - 1)
                if rel > DRIFT_WARN and not drift_warned:
                    print(f"[WARN] {name} grad_ratio drift: actual={grad_ratio_actual:.4f} "
                          f"target={TARGET_GRAD_RATIO} rel={rel:.2f} @ {gstep}", flush=True)
                    drift_warned = True

        opt_ae.zero_grad(set_to_none=True)
        scaler.scale(loss_ae).backward()
        torch.nn.utils.clip_grad_norm_(list(ae.parameters()) + reg_params, 1.0)
        scaler.step(opt_ae); scaler.update()

        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            d_loss, _ = criterion(x, rec.detach(), posterior, 1, gstep)
        opt_d.zero_grad(set_to_none=True)
        scaler.scale(d_loss).backward()
        scaler.step(opt_d); scaler.update()

        acc["nll"] += float(log_ae["nll_loss"]); acc["n"] += 1
        acc["reg"] += 0.0 if reg_val is None else float(reg_val)

        if local % 50 == 0:
            rec_log = {"step": gstep, "nll": round(acc["nll"] / acc["n"], 4),
                       "reg": round(acc["reg"] / acc["n"], 8),
                       "lambda": lam, "grad_ratio_actual": round(grad_ratio_actual, 6),
                       "cloud_n": cloud_n()}
            log_f.write(json.dumps(rec_log) + "\n"); log_f.flush()
            acc = {"nll": 0.0, "reg": 0.0, "n": 0}

        if local % HEALTH_EVERY == 0:
            row = snapshot_health(grad_ratio_actual, gstep)
            collapse = is_collapse(row)
            if collapse:
                consecutive_collapse += 1
                row["status"] = "WARN_COLLAPSE" if consecutive_collapse == 1 else "EARLY_STOP_COLLAPSE"
            else:
                consecutive_collapse = 0
            L.write_health_row(row, csv_path, md_path)
            print(f"[health] {row}", flush=True)
            ckpt = {"ae": ae.state_dict(), "reg": reg_fn.state_dict(),
                    "step": gstep, "lambda": lam_final,
                    "config": {"name": name, "alpha_q1": args.alpha_q1,
                               "reg_arm": args.reg_arm, "lambda_abs": args.lambda_abs}}
            cp = run_dir / "checkpoints" / f"step{gstep:06d}.pt"
            torch.save(ckpt, cp)
            if row["drug_l2_top5"] > best_top5:
                best_top5 = row["drug_l2_top5"]
                best_ckpt_path = run_dir / "checkpoints" / "best_top5.pt"
                torch.save(ckpt, best_ckpt_path)
            if consecutive_collapse >= 2:
                print(f"[EARLY_STOP] {name} failed two consecutive checks, "
                      f"stopping @ {gstep}", flush=True)
                stopped_early = True
                break

    log_f.close()
    summary = {
        "name": name, "reg_arm": args.reg_arm, "x_norm": REG_X_NORM,
        "alpha_q1": args.alpha_q1, "global_start": global_start,
        "steps_done": local, "final_step": global_start + local,
        "lambda_final": lam_final, "best_drug_l2_top5": best_top5,
        "best_ckpt": str(best_ckpt_path) if best_ckpt_path else None,
        "grad_ratio_actual_last": grad_ratio_actual,
        "grad_ratio_log_len": len(grad_ratio_log),
        "grad_ratio_mean": float(np.mean(grad_ratio_log)) if grad_ratio_log else None,
        "stopped_early": stopped_early, "elapsed_min": round((time.time() - t0) / 60, 1),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[done] {name} {summary}", flush=True)


if __name__ == "__main__":
    main()
