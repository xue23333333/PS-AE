"""Export frozen-v2 representations, sample the conditioned diffusion or score one setting."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import s2_lib as S
import s2_lib_v2 as V

DATA=Path(__file__).resolve().parents[1]/"data"


def to_rgb(x: torch.Tensor) -> torch.Tensor:
    if x.shape[1] == 3:
        return x
    a, b, c = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    d, e = x[:, 3:4], x[:, 4:5]
    red = torch.cat([a, 0 * a, 0 * a], 1)
    green = torch.cat([0 * b, b, 0 * b], 1)
    blue = torch.cat([0 * c, 0 * c, c], 1)
    purple = torch.cat([0.5 * d - 0.5, 0 * d, 0.5 * d - 0.5], 1)
    brown = torch.cat([0.6 * e - 0.4, 0.4 * e - 0.6, 0.2 * e - 0.8], 1)
    return 0.25 * red + 0.25 * green + 0.25 * blue + 0.125 * purple + 0.125 * brown


class Feat:
    def __init__(self, device="cuda", dims=2048):
        from pytorch_fid.inception import InceptionV3
        block = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
        self.m = InceptionV3([block]).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, x_nchw: torch.Tensor, bs: int = 64) -> np.ndarray:
        out = []
        for i in range(0, x_nchw.shape[0], bs):
            xb = to_rgb(x_nchw[i:i + bs].to(self.device)).float()
            xb = (xb + 1.0) / 2.0
            xb = F.interpolate(xb, size=(299, 299), mode="bilinear", align_corners=False)
            out.append(self.m(xb)[0].reshape(xb.shape[0], -1).cpu().numpy())
        return np.concatenate(out, 0).astype(np.float64)


def fid_from_feats(A: np.ndarray, B: np.ndarray) -> float:
    mu1, mu2 = A.mean(0), B.mean(0)
    C1, C2 = np.cov(A, rowvar=False), np.cov(B, rowvar=False)
    d = mu1 - mu2
    s, u = np.linalg.eigh(C1)
    s = np.clip(s, 0, None)
    C1h = u @ np.diag(np.sqrt(s)) @ u.T
    M = C1h @ C2 @ C1h
    s2 = np.linalg.eigvalsh((M + M.T) / 2)
    tr = float(np.sqrt(np.clip(s2, 0, None)).sum())
    return float(d @ d + np.trace(C1) + np.trace(C2) - 2 * tr)


def enc_all(ae, nhwc, dev, batch=64):
    out = []
    for s in range(0, len(nhwc), batch):
        b = torch.from_numpy(np.asarray(nhwc[s:s + batch], dtype=np.float32))
        b = b.permute(0, 3, 1, 2).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = ae.encode(b).mode()
        out.append(z.reshape(len(b), -1).float().cpu().numpy())
    return np.concatenate(out, 0)


def kid(X,Y):
    """Unbiased polynomial-kernel MMD squared, multiplied by 1,000."""
    X,Y = np.asarray(X,dtype=np.float32), np.asarray(Y,dtype=np.float32)
    m,n,d = len(X),len(Y),X.shape[1]
    def kernel(a,b):
        return (np.asarray(a@b.T,dtype=np.float64)/d + 1.0)**3
    xx,yy=kernel(X,X),kernel(Y,Y)
    return 1000*((xx.sum()-xx.trace())/(m*(m-1)) +
                 (yy.sum()-yy.trace())/(n*(n-1)) - 2*kernel(X,Y).mean())


def ranks(X,Y,labels,truth):
    def unit(x):
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    names=np.unique(labels)
    proto=np.stack([X[labels==d].mean(0) for d in names])
    score=unit(Y)@unit(proto).T
    assert np.isfinite(score).all() and set(truth)<=set(names)
    order=np.argsort(-score,axis=1)
    return np.argmax(names[order]==truth[:,None],axis=1)+1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["export","sample","score"])
    parser.add_argument("--arm",choices=["base","q0","q0q1","tpae"],required=True)
    parser.add_argument("--seed",type=int,choices=[0,1,2],required=True)
    parser.add_argument("--vae",type=Path,help="25k fine-tuned branch")
    parser.add_argument("--diffusion",type=Path,help="30k conditional checkpoint")
    parser.add_argument("--condition",choices=["real","shuffle","null"],default="real")
    parser.add_argument("--cfg",type=float,default=3.)
    parser.add_argument("--images",type=Path,help="Sampling output or scoring input (.npy)")
    args=parser.parse_args()
    tag=f"{args.arm}_s{args.seed}"
    if args.action in ("sample","export"):
        if args.vae is None:
            parser.error("--vae is required")
        S.ARMS[tag]=str(args.vae)
    if args.action=="export":
        S.extract_latents(tag,split="train",batch=64)
        return

    q=pd.read_csv(DATA/"queries.csv",keep_default_na=False)
    test=pd.read_csv(DATA/"test_index.csv.gz",keep_default_na=False)
    rows=q.write_idx.to_numpy()
    labels=test.k_bs13.to_numpy()
    keep=q.keep.to_numpy()
    assert np.array_equal(labels[rows],q.k_bs13)
    if args.images is None or args.images.suffix!=".npy":
        parser.error("--images must name an .npy file")
    if args.action=="sample":
        if args.diffusion is None or args.images.exists():
            parser.error("Supply --diffusion and a new output file for --images")
        model,ck,scale=V.load_diff_v2(args.diffusion,use_ema=True)
        meta=ck["meta"]
        legacy_tag="tpae_ftbase_25k" if args.arm=="tpae" else args.arm+"_25k"
        assert ck["step"]==30000 and meta["seed"]==args.seed and meta["arm"] in (tag,legacy_tag)
        assert ck.get("ema") and ck.get("ema_gene_ctx")
        gene=np.load(Path(S.IMG_DIR)/"test_gene.npy",mmap_mode="r")[rows].copy()
        assert gene.shape==(960,977)
        fingerprints=[hashlib.md5(x.tobytes(),usedforsecurity=False).hexdigest()[:16] for x in gene]
        assert np.array_equal(fingerprints,q.gene_hash), "Query profile ordering or contents differ"
        if args.condition=="shuffle":
            original=gene.copy()
            for r in pd.read_csv(DATA/"shuffle.csv").itertuples():
                gene[q.k_bs13==r.query]=original[q.k_bs13==r.replacement][0]
        g=scale(gene)
        if args.condition=="null":
            g=np.zeros_like(g)
        z=S.sample_latents(model,torch.from_numpy(g),n=len(g),cfg_scale=args.cfg,
                           ddim_steps=50,batch=64,seed=0)
        imgs=S.decode_latents(tag,z,meta["lat_mean"],meta["lat_std"])
        assert np.isfinite(imgs).all()
        np.save(args.images,imgs.astype(np.float16))
        return

    real=np.load(Path(S.IMG_DIR)/"test_img_5c.npy",mmap_mode="r")
    generated=np.load(args.images).astype(np.float32)
    assert real.shape==(11520,128,128,5) and generated.shape==(960,128,128,5)
    truth=labels[rows][keep]
    base=S.load_vae("base","cuda")
    inception=Feat()
    for key,fn in [("inc",lambda x: inception(torch.from_numpy(x).permute(0,3,1,2))),
                   ("lat",lambda x: enc_all(base,x,"cuda"))]:
        ref=np.concatenate([fn(real[i:i+256].astype(np.float32)/127.5-1)
                            for i in range(0,len(real),256)])
        fg=fn(generated)[keep]
        if key=="inc":
            print("FID",fid_from_feats(ref[rows][keep],fg),"KID x 1000",kid(ref[rows][keep],fg))
        r=ranks(ref,fg,labels,truth)
        for k in (1,5):
            print(key,k,100*np.mean([(r[truth==d]<=k).mean() for d in np.unique(truth)]))


if __name__=="__main__":
    main()
