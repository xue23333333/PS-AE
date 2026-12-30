"""Recompute the finite-population heat example and check Figure 2.
Run from the repository root with Python (assertions enabled).
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import expm, solve
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.special import expit

DATA = Path(__file__).resolve().parent / 'data'


def load(name):
    return np.loadtxt(DATA / (name + '.csv'), delimiter=',', skiprows=1)


def kron(weights, k):
    L = np.diag(weights.sum(axis=1)) - weights
    return L[:k, :k] - L[:k, k:] @ solve(
        L[k:, k:], L[k:, :k], assume_a='pos')


def distances(x):
    d = cdist(x, x)
    return d / np.sqrt(np.sum(d**2) / (len(x) * (len(x) - 1)) + 1e-8)


def kernels(x, threshold):
    # Only the four boundary edges are shared. No shared triangle is present.
    d = distances(x)
    w = np.maximum(1e-6, expit((threshold - d) / 0.05))
    np.fill_diagonal(w, 0)
    vertices = expm(-kron(w, 4))
    edges = np.array([[0, 1], [0, 3], [1, 2], [2, 3]])
    lengths = w[edges[:, 0], edges[:, 1]]
    B = np.zeros((4, len(edges)))
    B[edges[:, 0], np.arange(4)] = -1
    B[edges[:, 1], np.arange(4)] = 1
    degrees = np.abs(B) @ lengths
    C = B * np.sqrt(lengths)[None, :] / np.sqrt(degrees)[:, None]
    return vertices, expm(-C.T @ C)


def relative(candidate, reference):
    return np.sum((candidate - reference)**2) / (np.sum(reference**2) + 1e-8)


def deformation():
    ref = load('square')
    scales = np.quantile(minimum_spanning_tree(distances(ref)).data,
                         [.1, .3, .5, .7, .9])
    cases = load('panel_b')
    np.testing.assert_allclose(scales, cases[:5, 3], atol=1e-12, rtol=0)
    assert np.ptp(scales) < 1e-12
    eps = scales[0]
    q0, q1 = kernels(ref, eps)
    for i, (case, table) in enumerate([('square','edge_X'), ('rhombus','edge_Z'),
                                        ('shifted_B','edge_B')]):
        x = load(case)
        _, H = kernels(x, eps)
        np.testing.assert_allclose(H, load(table), atol=1e-12, rtol=0)
        np.testing.assert_allclose(relative(H, q1), cases[i*5:i*5+5, -1], atol=1e-12)
    scan = load('angle')
    results = []
    for angle in scan[:, 0]:
        u = np.array([1., 0., 0.])
        t = np.deg2rad(angle)
        v = np.array([np.cos(t), np.sin(t), 0.])
        x = np.vstack((np.array([-u-v, u-v, u+v, v-u]) / 2, ref[4:]))
        V, H = kernels(x, eps)
        diagonal = np.linalg.norm(x[1]-x[3])
        # The auxiliary path is disjoint. Within this angle range only BD
        # can fill the four-sided cycle in the rebuilt complex.
        loop = int(distances(x)[1, 3] > eps + 1e-12)
        results.append([angle, diagonal, relative(V, q0), relative(H, q1), loop])
    np.testing.assert_allclose(scan, results, atol=1e-11, rtol=0)
    print('Three configurations and 181 deformations verified.')


def edge_reduction():
    arr = load('edge_reduction')
    x = arr[:, 0]
    exact = np.zeros_like(x)
    exact[x == 0] = 1
    values = np.column_stack((exact, .01/(x+.01), .1/(x+.1)))
    np.testing.assert_allclose(arr[:, 1:], values, rtol=0, atol=1e-12)
    print('Exact and regularized values verified at 2,001 points.')


def sampling(regenerate):
    draws = load('vertex_draws')
    rows = load('vertex_sampling')
    if regenerate:
        rng = np.random.Generator(np.random.PCG64(20261220))
        x = np.r_[(np.arange(6)+.5)/6, (np.arange(512)+.5)/512]
        W = .1 + .9*np.exp(-(x[:, None] - x[None, :])**2 / .08)
        np.fill_diagonal(W, 0)
        full = kron(W, 6)
        aligned = expm(-full / 512)
    for line in rows:
        m = int(line[0])
        take = draws[draws[:, 0] == m]
        np.testing.assert_array_equal(take[:, 1], np.arange(500))
        measured = take[:, 2:]
        if regenerate:
            common = expm(-full / m)
            pairs = []
            for _ in range(500):
                idx = np.r_[np.arange(6), 6 + rng.choice(512, size=m, replace=False)]
                H = expm(-kron(W[np.ix_(idx, idx)], 6) / m)
                pairs.append([np.linalg.norm(H - T, 'fro') for T in (aligned, common)])
            np.testing.assert_allclose(pairs, measured, rtol=0, atol=1e-10)
        summary = np.r_[measured.mean(0), measured.std(0, ddof=1)/np.sqrt(len(measured))]
        np.testing.assert_allclose(summary, line[1:], atol=1e-11, rtol=0)
        print(f'm={m:3d}  aligned={summary[0]:.6f}  common={summary[1]:.6f}')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--resample', action='store_true',
                     help='Regenerate all 2,500 draws using the specified PCG64 stream.')
    args = cli.parse_args()
    deformation()
    edge_reduction()
    sampling(args.resample)
