"""PBMC training adapter for the two assay subsets. See README and notices/."""

import argparse
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import torch
from torch import nn
from torch.utils.data import DataLoader


COEFFICIENTS = {"AE": (0, 0), "TopoAE": (2, .08), "Q0": (1, .04), "Q0+Q1": (1, .04)}


def read_inputs(folder, partial):
    def read(name):
        return pd.read_csv(folder / (name + ".csv"), index_col=0)

    data = []
    for modality, fname in zip(["RNA", "ATAC"], ["RNA_PCA", "ATAC_LSI"]):
        x = read("Partial_" + modality if partial else fname)
        a = read("annotations_Partial_" + modality if partial else "annotations")
        if not x.index.is_unique or not a.index.is_unique or not x.index.isin(a.index).all():
            raise ValueError("Unmatched or duplicated cell identifiers")
        if x.shape != (7349 if partial else 10412, 50):
            raise ValueError("Unexpected PBMC input dimensions")
        data.append((torch.tensor(x.to_numpy(dtype=float)).float(), a.loc[x.index]))
    if len(data[0][1].index.intersection(data[1][1].index)) != (5249 if partial else 10412):
        raise ValueError("Unexpected overlap between assays")
    return data


def mst(d):
    """Select edges with Kruskal's algorithm and stable row-major tie breaking."""
    parent = list(range(len(d)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    u, v = np.triu_indices(len(d), 1)
    order = np.argsort(d.detach().cpu().numpy()[u, v], kind="stable")
    selected = []
    for k in order:
        i, j = root(u[k]), root(v[k])
        if i != j:
            parent[i] = j
            selected.append(k)
            if len(selected) == len(d) - 1:
                break
    return u[selected], v[selected]


def pairing(x, z, training=False):
    def normalized(v):
        d = torch.cdist(v, v) if training else torch.norm(v[:, None] - v, dim=2)
        positive = d[d > 0]
        return d / (positive.mean() + 1e-8) if positive.numel() else d

    a, b = normalized(x), normalized(z)
    diff = (a - b).square()
    return diff[mst(a)].sum() + diff[mst(b)].sum()


def mlp(nin, nout):
    return nn.Sequential(nn.Linear(nin, 32), nn.BatchNorm1d(32), nn.ReLU(),
                         nn.Linear(32, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, nout))


def fit_encoder(x, modality, method, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train, valid = [DataLoader(y, batch_size=64, shuffle=True)
                    for y in train_test_split(x, test_size=.20, random_state=42)]
    if method.startswith("Q0"):
        from psae.ps_loss import PersistentQ0HeatKernelLoss
        ps = PersistentQ0HeatKernelLoss(alpha_q1=10 if method == "Q0+Q1" else 0,
                                        landmark_ratio=.20, require_cuda=device.type == "cuda").to(device)
    model = nn.Sequential(mlp(50, 8), mlp(8, 50)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=(5e-4, 5e-5)[modality], weight_decay=1e-5)

    def objective(batch):
        # Preserve the two encoder calls (and BatchNorm updates) of the study.
        z = model[0](batch)
        rec = nn.functional.mse_loss(model(batch), batch)
        if method == "AE":
            return rec
        reg = pairing(batch, z, True) / len(batch) if method == "TopoAE" else ps(batch, z)
        return rec + COEFFICIENTS[method][modality] * reg

    best, stale = np.inf, 0
    for epoch in range(200):
        model.train()
        for batch in train:
            optimizer.zero_grad()
            loss = objective(batch.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 50)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = sum(objective(v.to(device)).item() for v in valid) / max(1, len(valid)-1)
        if not np.isfinite(val):
            raise ArithmeticError("Non-finite validation loss")
        if val < best:
            best, stale, snapshot = val, 0, deepcopy(model.state_dict())
        stale += 1  # The archived counter includes the improvement epoch.
        if epoch > 50 and stale > 10:
            model.load_state_dict(snapshot)
            break
    with torch.no_grad():
        return torch.cat([model[0](row[None].to(device)).cpu() for row in x])


def align(atac, rna, seed, device):
    np.random.seed(seed)
    torch.manual_seed(seed)

    def init(layer):
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=.02)

    g = nn.Sequential(nn.Linear(8, 30), nn.ReLU(), nn.Linear(30, 8)).apply(init).to(device)
    d = nn.Sequential(nn.Linear(8, 60), nn.LeakyReLU(.2), nn.Dropout(.3),
                      nn.Linear(60, 30), nn.LeakyReLU(.2), nn.Dropout(.3),
                      nn.Linear(30, 1), nn.Sigmoid()).apply(init).to(device)
    opt_g = torch.optim.Adam(g.parameters(), lr=.002, betas=(.5, .999))
    opt_d = torch.optim.Adam(d.parameters(), lr=.001, betas=(.5, .999))
    ones = torch.ones(128, 1, device=device)
    zeros = torch.zeros_like(ones)
    bce = nn.BCELoss()

    def sample(x):
        return x[np.random.choice(len(x), 128, replace=False)].to(device)

    for _ in range(500):
        for _ in range(len(atac) // 128):
            source, target = sample(atac), sample(rna)
            opt_d.zero_grad()
            bce(d(target), ones).backward()
            bce(d(g(source).detach()), zeros).backward()
            opt_d.step()
            opt_g.zero_grad()
            bce(d(g(sample(atac))), ones).backward()
            opt_g.step()
    with torch.no_grad():
        return g.eval().cpu()(atac)


def evaluate(atac, mapped, rna, ann_a, ann_r, compute_lisi):
    metrics = {}
    for label, key in [("Celltype", "ctm"), ("Subcelltype", "sctm")]:
        pred = KNeighborsClassifier(n_neighbors=5).fit(rna.numpy(), ann_r[label]).predict(mapped.numpy())
        metrics[key] = 100 * (ann_a[label].to_numpy() == pred).mean()
    errors = [pairing(atac[i], mapped[i]).item() for i in torch.randperm(len(atac)).split(256)]
    metrics["ph"] = float(torch.tensor(np.mean(errors), dtype=torch.float32))
    batch = pd.DataFrame({"batch": ["ATAC"] * len(mapped) + ["RNA"] * len(rna)})
    scores = compute_lisi(torch.cat([mapped, rna]).numpy(), batch, ["batch"], perplexity=30)
    metrics["lisi"] = float(np.mean(scores))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", required=True, choices=["Full", "Partial"])
    parser.add_argument("--method", required=True, choices=list(COEFFICIENTS))
    parser.add_argument("--ae-seed", required=True, type=int)
    args = parser.parse_args()
    from harmonypy import compute_lisi
    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA compute node for training")
    partial = args.cohort == "Partial"
    allowed = set(range(10))
    if partial and args.method == "Q0+Q1":
        allowed = (allowed - {8}) | {10}
    if args.ae_seed not in allowed:
        parser.error("This encoder seed is outside the reported grid")
    if args.output.exists():
        raise FileExistsError(args.output)
    (r, ann_r), (a, ann_a) = read_inputs(args.data, partial)
    device = torch.device("cuda")
    rna = fit_encoder(r, 0, args.method, args.ae_seed, device)
    atac = fit_encoder(a, 1, args.method, args.ae_seed, device)
    rows = []
    for seed in range(10):
        mapped = align(atac, rna, seed, device)
        rows.append(dict(cohort=args.cohort, method=args.method, ae=args.ae_seed, gan=seed,
                         **evaluate(atac, mapped, rna, ann_a, ann_r, compute_lisi)))
        print(rows[-1], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
