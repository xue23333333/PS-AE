"""Diffusion optimization and checkpointing. Use the 30k stop with a 50k schedule."""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import s2_lib as S
import s2_lib_v2 as V2

OUT_V2 = Path(S.ROOT) / "line1_runs" / "stage2_v2"
TRAIN_GENE = f"{S.IMG_DIR}/train_gene.npy"
TEST_GENE = f"{S.IMG_DIR}/test_gene.npy"


def build_loader(arm: str, batch: int, seed: int):
    z_mm, mean, std = S.load_latents(arm, "train")
    n = len(z_mm)
    gene = np.load(TRAIN_GENE, mmap_mode="r")
    rng = np.random.default_rng(seed)
    return {"z": z_mm, "gene": gene, "n": n, "order": rng.permutation(n), "pos": 0,
            "batch": batch, "mean": mean, "std": std, "rng": rng}


def next_batch(st, device="cuda"):
    b = st["batch"]
    if st["pos"] + b > st["n"]:
        st["order"] = st["rng"].permutation(st["n"])
        st["pos"] = 0
    idx = st["order"][st["pos"]:st["pos"] + b]
    st["pos"] += b
    z = st["z"][idx].astype(np.float32)
    z = (z - st["mean"]) / st["std"]
    zt = torch.from_numpy(z).to(device).reshape(len(idx), S.LAT_C, S.LAT_H, S.LAT_W)
    g = torch.from_numpy(np.asarray(st["gene"][idx], dtype=np.float32)).to(device)
    return zt, g


def pick_probe_genes(seed: int = 2024, k: int = 5):
    tr = np.load(TRAIN_GENE, mmap_mode="r")
    te = np.load(TEST_GENE, mmap_mode="r")
    rng = np.random.default_rng(seed)
    id_idx = np.sort(rng.choice(len(tr), k, replace=False))
    ood_idx = np.sort(rng.choice(len(te), k, replace=False))
    return (np.asarray(tr[id_idx], dtype=np.float32), np.asarray(te[ood_idx], dtype=np.float32),
            id_idx.tolist(), ood_idx.tolist())


def atomic_save(obj, path: Path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--max_steps", type=int, default=50000, help=argparse.SUPPRESS)
    ap.add_argument("--stop_step", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--resume", default="", help=argparse.SUPPRESS)
    ap.add_argument("--resume_every", type=int, default=2500)
    ap.add_argument("--eval_at", default="15000,30000,50000")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gene_ctx_lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cfg-drop", type=float, default=0.1)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--probe-every", type=int, default=1000)
    ap.add_argument("--trainable_gene_ctx", type=int, default=1, choices=[0, 1])
    ap.add_argument("--clip", type=float, default=10.0)
    ap.add_argument("--probe_t", default="100,500", help=argparse.SUPPRESS)
    ap.add_argument("--skip_init_probe", type=int, default=0, choices=[0, 1])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = os.environ.get("S2_DEVICE", "cuda")
    trainable = bool(args.trainable_gene_ctx)
    stop_step = args.stop_step if args.stop_step > 0 else args.max_steps
    if stop_step > args.max_steps:
        raise SystemExit("stop_step must not exceed max_steps")
    eval_at = {int(x) for x in args.eval_at.split(",") if x.strip()}
    PROBE_T = tuple(int(x) for x in args.probe_t.split(",") if x.strip())

    run_dir = OUT_V2 / args.exp
    run_dir.mkdir(parents=True, exist_ok=True)

    stdz = V2.GeneStandardizer.fit_from_train(TRAIN_GENE, clip=args.clip)
    print("[norm] gene_mean absmax=%.4f  gene_std min/med/max=%.2f/%.2f/%.2f  clip=%.1f"
          % (float(np.abs(stdz.mean).max()), float(stdz.std.min()),
             float(np.median(stdz.std)), float(stdz.std.max()), stdz.clip), flush=True)

    st = build_loader(args.arm, args.batch, args.seed)
    print("[data] n=%d lat_mean=%.4f lat_std=%.4f" % (st["n"], st["mean"], st["std"]), flush=True)

    diff = V2.make_diffusion_v2(device, bf16=os.environ.get("S2_BF16", "0") == "1",
                                trainable_gene_ctx=trainable)
    diff.gene_ctx._trainable = trainable
    ema_unet = S.EMA(diff)
    ema_ctx = S.EMA(diff.gene_ctx) if trainable else None
    print("[model] unet=%.1fM gene_ctx_trainable=%s ctx_params=%d"
          % (sum(p.numel() for p in diff.unet.parameters()) / 1e6, trainable,
             sum(p.numel() for p in diff.gene_ctx.parameters())), flush=True)

    groups = [{"params": [p for p in diff.unet.parameters() if p.requires_grad], "lr": args.lr}]
    if trainable:
        groups.append({"params": [p for p in diff.gene_ctx.parameters() if p.requires_grad],
                       "lr": args.gene_ctx_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, S.make_lr_lambda(args.warmup, args.max_steps))

    start_step = 0
    if args.resume:
        rp = Path(args.resume)
        if not rp.exists():
            raise SystemExit(f"resume file missing: {rp}")
        ck = torch.load(rp, map_location="cpu", weights_only=False)
        diff.unet.load_state_dict(ck["unet"], strict=True)
        diff.gene_ctx.load_state_dict(ck["gene_ctx"], strict=True)
        if ck.get("ema"):
            ema_unet.load_state_dict({k: v.to(device) for k, v in ck["ema"].items()})
        if trainable and ck.get("ema_gene_ctx"):
            ema_ctx.load_state_dict({k: v.to(device) for k, v in ck["ema_gene_ctx"].items()})
        if ck.get("optimizer"):
            opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
        sched.last_epoch = start_step
        if ck.get("data_state"):
            st["pos"] = int(ck["data_state"]["pos"])
            st["order"] = np.asarray(ck["data_state"]["order"])
            try:
                st["rng"].bit_generator.state = ck["data_state"]["rng"]
            except Exception as e:
                print("[resume] rng state restore failed (sample order may differ): %s" % e, flush=True)
        print("[resume] from %s step=%d pos=%d lr_now=%.2e"
              % (rp, start_step, st["pos"], opt.param_groups[0]["lr"]), flush=True)
        ref = torch.load(rp, map_location="cpu", weights_only=False).get("meta", {})
        if ref and float(ref.get("lat_mean", st["mean"])) != float(st["mean"]):
            raise SystemExit("resume latent statistics mismatch")

    id_raw, ood_raw, id_idx, ood_idx = pick_probe_genes()

    log_path = run_dir / "log.csv"
    probe_path = run_dir / "probe.csv"
    append = bool(args.resume) and log_path.exists()
    f_log = open(log_path, "a" if append else "w", newline="")
    w = csv.writer(f_log)
    if not append:
        w.writerow(["step", "loss", "lr", "ema_decay", "sec_per_step", "epoch"] + V2.PROBE_KEYS)
    f_probe = open(probe_path, "a" if append else "w", newline="")
    wp = csv.writer(f_probe)
    if not (append and probe_path.stat().st_size > 0):
        wp.writerow(["step", "loss"] + V2.PROBE_KEYS)
    print("[log] %s (%s)" % (log_path.name, "append" if append else "new"), flush=True)

    last_loss = 0.0
    if append:
        try:
            with open(log_path) as f:
                prev = list(csv.DictReader(f))
            if prev:
                last_loss = float(prev[-1]["loss"])
        except Exception:
            pass

    (run_dir / "norm_meta.json").write_text(json.dumps(stdz.meta(), indent=2))

    def do_probe(step, loss_val):
        pr = V2.run_probe(diff, stdz, id_raw, ood_raw, t_list=PROBE_T)
        print(V2.format_probe_line(step, loss_val, pr), flush=True)
        wp.writerow([step, "%.6f" % loss_val]
                    + ["%.6f" % pr.get(k, float("nan")) for k in V2.PROBE_KEYS])
        f_probe.flush()
        return pr

    def save_resume(step):
        atomic_save({"unet": diff.unet.state_dict(),
                     "gene_ctx": diff.gene_ctx.state_dict(),
                     "ema": ema_unet.state_dict(),
                     "ema_gene_ctx": ema_ctx.state_dict() if ema_ctx is not None else None,
                     "optimizer": opt.state_dict(),
                     "trainable_gene_ctx": trainable,
                     "step": step,
                     "data_state": {"pos": st["pos"], "order": st["order"],
                                    "rng": st["rng"].bit_generator.state},
                     "meta": build_meta()}, run_dir / "resume_latest.pt")

    def save_eval(step):
        atomic_save({"unet": diff.unet.state_dict(),
                     "gene_ctx": diff.gene_ctx.state_dict(),
                     "ema": ema_unet.state_dict(),
                     "ema_gene_ctx": ema_ctx.state_dict() if ema_ctx is not None else None,
                     "trainable_gene_ctx": trainable,
                     "step": step, "meta": build_meta()},
                    run_dir / ("ckpt_step%06d.pt" % step))

    def build_meta():
        m = {"arm": args.arm, "exp": args.exp, "max_steps": args.max_steps,
             "batch": args.batch, "accum": args.accum, "lr": args.lr,
             "gene_ctx_lr": args.gene_ctx_lr, "seed": args.seed,
             "cfg_drop": args.cfg_drop, "lat_mean": st["mean"], "lat_std": st["std"],
             "trainable_gene_ctx": trainable,
             "probe_id_idx": id_idx, "probe_ood_idx": ood_idx,
             "arch": "GeneContextV2(Linear+LayerNorm12)"}
        m.update(stdz.meta())
        return m

    t0 = time.time()
    tlast = t0
    running, nb = 0.0, 0
    eff_batch = args.batch * args.accum
    diff.train()
    diff.gene_ctx.train(trainable)

    if start_step == 0:
        if not args.skip_init_probe:
            do_probe(0, 0.0)
    else:
        do_probe(start_step, last_loss)

    for step in range(start_step + 1, stop_step + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.accum):
            z, g = next_batch(st, device)
            loss = V2.diffusion_loss_v2(diff, z, g, stdz, cfg_drop=args.cfg_drop) / args.accum
            loss.backward()
            step_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(diff.unet.parameters(), 1.0)
        if trainable:
            torch.nn.utils.clip_grad_norm_(diff.gene_ctx.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_unet.update(diff, step)
        if trainable:
            ema_ctx.update(diff.gene_ctx, step)

        running += step_loss
        nb += 1
        if step % args.log_every == 0 or step == start_step + 1:
            now = time.time()
            sps = (now - tlast) / max(1, args.log_every)
            lr = sched.get_last_lr()[0]
            ep = step * eff_batch / st["n"]
            last_loss = running / nb
            print("[%s] step=%d loss=%.5f lr=%.2e ema_d=%.5f spd=%.3fs ep=%.1f"
                  % (args.exp, step, last_loss, lr, ema_unet.decay_for(step), sps, ep), flush=True)
            w.writerow([step, "%.6f" % last_loss, "%.3e" % lr,
                        "%.6f" % ema_unet.decay_for(step), "%.4f" % sps, "%.2f" % ep]
                       + [""] * len(V2.PROBE_KEYS))
            f_log.flush()
            running, nb, tlast = 0.0, 0, now

        if step % args.probe_every == 0 or step == stop_step:
            do_probe(step, last_loss)

        if step in eval_at:
            save_eval(step)
            print("[ckpt] eval step=%d -> %s" % (step, run_dir / ("ckpt_step%06d.pt" % step)),
                  flush=True)

        if step % args.resume_every == 0:
            save_resume(step)
            print("[resume] saved step=%d" % step, flush=True)

    save_resume(stop_step)
    f_log.close()
    f_probe.close()
    dur = (time.time() - t0) / 60.0
    summary = {"arm": args.arm, "exp": args.exp, "max_steps": args.max_steps,
               "segment": [start_step, stop_step], "batch": args.batch, "accum": args.accum,
               "eff_batch": eff_batch, "trainable_gene_ctx": trainable, "clip": args.clip,
               "elapsed_min": round(dur, 1),
               "epochs": round((stop_step - start_step) * eff_batch / st["n"], 2),
               "lat_mean": st["mean"], "lat_std": st["std"]}
    (run_dir / ("summary_%06d.json" % stop_step)).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print("[done] %s segment %d->%d  %.1f min" % (args.exp, start_step, stop_step, dur), flush=True)


if __name__ == "__main__":
    main()
