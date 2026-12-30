"""Reconstruct PBMC table estimates, uncertainty and representative run choices."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


DATA = Path(__file__).resolve().parent / "data"
KEY = ["cohort", "method", "ae", "gan"]
METRICS = ["ctm", "sctm", "ph", "lisi"]
METHODS = ["AE", "TopoAE", "Q0", "Q0+Q1"]


def compare(a, b):
    pd.testing.assert_index_equal(a.index.sort_values(), b.index.sort_values())
    np.testing.assert_allclose(a.sort_index(), b.sort_index(), rtol=0, atol=1e-8)


def verify():
    runs = pd.read_csv(DATA / "runs.csv").set_index(KEY).sort_index()
    counts = pd.read_csv(DATA / "recall_runs.csv").set_index(KEY + ["cell_type"])
    if not runs.index.is_unique or not counts.index.is_unique:
        raise ValueError("Duplicate run or cell-type record")
    selection = pd.read_csv(DATA / "selected_runs.csv").set_index("method")
    if len(runs) != 800 or len(counts) != 5600:
        raise ValueError("Unexpected record counts")
    if not counts.groupby(level=KEY).size().eq(7).all():
        raise ValueError("Expected seven types per fit")
    if (counts.hits < 0).any() or (counts.hits > counts.n_cells).any():
        raise ValueError("Invalid hit count")
    compare(counts.hits * 100 / counts.n_cells, counts.recall)
    agg = counts.groupby(level=KEY)[["hits", "n_cells"]].sum()
    for cohort, n in [("Full", 10412), ("Partial", 7349)]:
        if not agg.loc[cohort].n_cells.eq(n).all():
            raise ValueError("Wrong cell denominator")
        for method in METHODS:
            block = runs.loc[(cohort, method)]
            seeds = set(range(10))
            if (cohort, method) == ("Partial", "Q0+Q1"):
                seeds = seeds.difference({8}).union({10})
            expected = {(a, g) for a in seeds for g in range(10)}
            if set(block.index) != expected:
                raise ValueError(f"Unexpected seeds for {cohort} {method}")
            if cohort == "Full":
                distance = (block.ctm - block.ctm.mean()).abs()
                row = selection.loc[method]
                if distance.idxmin() != (row.ae, row.gan):
                    raise ValueError("Incorrect representative run")
                np.testing.assert_allclose(distance.min(), row.distance_pp, atol=1e-10)
    compare(100 * agg.hits / agg.n_cells, runs.ctm)
    compare(runs.ctm, runs.ctm_check)
    compare(runs.sctm, runs.sctm_check)
    runs["macro_recall"] = counts.recall.groupby(level=KEY).mean()
    means = runs[METRICS + ["macro_recall"]].groupby(level=KEY[:3]).mean()
    compare(means[METRICS], pd.read_csv(DATA / "ae_means.csv").set_index(KEY[:3])[METRICS])
    summary = means.groupby(level=KEY[:2]).agg(["mean", "std"])
    summary.columns = [f"{m}_{'sd' if s == 'std' else s}" for m, s in summary.columns]
    compare(summary, pd.read_csv(DATA / "metrics.csv").set_index(KEY[:2])[summary.columns])
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    recall = counts.recall.groupby(level=["cohort", "cell_type", "method", "ae"]).mean()
    table = pd.read_csv(DATA / "by_type.csv").set_index(["cohort", "cell_type"])
    for method in METHODS:
        per_seed = recall.xs(method, level="method").groupby(level=["cohort", "cell_type"])
        compare(per_seed.mean(), table[f"{method}_mean"])
        compare(per_seed.std(), table[f"{method}_sd"])
    delta = table["Q0+Q1_mean"] - table["Q0_mean"]
    compare(delta, table.delta_pp)
    compare(delta * table.n_cells / table.n_cells.groupby(level="cohort").transform("sum"),
            table.weighted_contribution_pp)

    changes = pd.read_csv(DATA / "paired_changes.csv").set_index(["cohort", "ae"])
    for cohort in ["Full", "Partial"]:
        for baseline in ["Q0", "TopoAE"]:
            pair = (means.loc[(cohort, "Q0+Q1")] - means.loc[(cohort, baseline)]).dropna()
            if baseline == "Q0":
                compare(pair[METRICS], changes.loc[cohort][METRICS])
            n = len(pair)
            ci = t.ppf(.975, n - 1) * pair.sem()
            for metric in METRICS:
                d, h = pair[metric].mean(), ci[metric]
                print(f"{cohort} Q0+Q1 vs {baseline} {metric}: {d:.2f} "
                      f"[{d-h:.2f}, {d+h:.2f}], positive {(pair[metric] > 0).sum()}/{n}")
    print("PBMC source-data checks passed.")


if __name__ == "__main__":
    verify()
