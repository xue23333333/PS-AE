"""TopoAE control adapted from BorgwardtLab/topological-autoencoders. See LICENSE-TopoAE.txt."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from psae.image_loss import PersistentQ0HeatKernelLoss

_DIST = PersistentQ0HeatKernelLoss(alpha_q1=0.0, require_cuda=False)


class _UnionFind:
    def __init__(self, n_vertices: int):
        self._parent = np.arange(n_vertices, dtype=int)

    def find(self, u: int) -> int:
        if self._parent[u] == u:
            return u
        self._parent[u] = self.find(self._parent[u])
        return self._parent[u]

    def merge(self, u: int, v: int) -> None:
        if u != v:
            self._parent[self.find(u)] = self.find(v)


class _PersistentHomologyCalculation:

    def __call__(self, matrix: np.ndarray):
        n_vertices = matrix.shape[0]
        uf = _UnionFind(n_vertices)
        triu_indices = np.triu_indices_from(matrix)
        edge_weights = matrix[triu_indices]
        edge_indices = np.argsort(edge_weights, kind="stable")
        pairs = []
        for edge_index, _w in zip(edge_indices, edge_weights[edge_indices]):
            u = triu_indices[0][edge_index]
            v = triu_indices[1][edge_index]
            young = uf.find(u)
            old = uf.find(v)
            if young == old:
                continue
            if young > old:
                uf.merge(v, u)
            else:
                uf.merge(u, v)
            pairs.append((u, v) if u < v else (v, u))
        return np.array(pairs, dtype=np.int64)


class TopoAERelativeDistance(nn.Module):

    def __init__(self, match_edges: str = "symmetric"):
        super().__init__()
        assert match_edges in ("symmetric", "none")
        self.match_edges = match_edges
        self.signature_calculator = _PersistentHomologyCalculation()
        self.latent_norm = nn.Parameter(torch.ones(1))

    def _pairs(self, distances: torch.Tensor) -> np.ndarray:
        return self.signature_calculator(distances.detach().cpu().numpy())

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            Dx = _DIST._pairwise_distances(x)
            dims = x.shape
            if len(dims) == 4:
                _, ch, h, w = dims
                max_distance = float((ch * h * w) ** 0.5)
                Dx = Dx / max_distance
            else:
                Dx = Dx / Dx.max().clamp_min(1e-12)

        Dz = _DIST._pairwise_distances(z) / self.latent_norm

        p1 = self._pairs(Dx)
        p2 = self._pairs(Dz)

        sig1 = Dx[p1[:, 0], p1[:, 1]]
        sig2 = Dz[p2[:, 0], p2[:, 1]]

        if self.match_edges == "symmetric":
            sig1_2 = Dz[p1[:, 0], p1[:, 1]]
            sig2_1 = Dx[p2[:, 0], p2[:, 1]]
            d12 = (sig1 - sig1_2).square().sum()
            d21 = (sig2 - sig2_1).square().sum()
            err = d12 + d21
        else:
            err = (sig1 - sig2).square().sum()

        return err / float(x.shape[0])


def make_regularizer(name):
    if name != "topoae":
        raise ValueError(name)
    return TopoAERelativeDistance()
