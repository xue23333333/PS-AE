from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class PersistentQ0HeatKernelLoss(nn.Module):
    """
    Combined Q0 + Q1 persistent-Laplacian heat-kernel regularizer.

    The class name is intentionally kept as ``PersistentQ0HeatKernelLoss`` so
    the existing ``approx_based.py`` import remains compatible.

    Q0 branch (unchanged from the successful epsilon/random-20% version)
    ---------------------------------------------------------------------
    * Random landmark vertex subset K, default 20% of the minibatch.
    * Epsilon scales are X-MST edge-length quantiles.
    * Full soft Vietoris-Rips weighted graph, no hard kNN.
    * Q0 persistent Laplacian is the vertex Kron reduction

          Delta_0^{K,L} = A - B D^{-1} B^T.

    * Relative full heat-kernel loss, fixed diffusion time t.

    Q1 branch (new)
    ---------------
    The same random K and the same epsilon scales are reused.

    A genuine 1-dimensional simplicial complex needs a simplex membership
    rule.  If every positive soft-VR weight were treated as an edge, the
    complex would be essentially complete at every epsilon and H1 would be
    topologically trivial.  Therefore:

    * the WEIGHTS remain soft-VR sigmoid weights;
    * the Q1 simplex SUPPORT is the exact X-defined VR support

          [i,j] in L_epsilon  iff  d_X(i,j) <= epsilon;

    * the same detached X support is used for X and Z, so their Q1 operators
      live on exactly the same edge basis and the Z branch stays
      differentiable through the soft edge weights.

    K_epsilon is the induced subcomplex on the random landmark vertices.

    For q=1, the persistent Laplacian is

        Delta_1^{K,L}
          = Delta_{1,up}^{K,L} + Delta_{1,down}^{K},

    where the up-persistent term is the generalized Schur complement of the
    ordinary up 1-Laplacian of L on the edge space C_1(K):

        Delta_{1,up}^{K,L}
          = A - B D^dagger B^T.

    The Moore-Penrose inverse is required here because the up 1-Laplacian is
    generally singular; unlike Q0, Cholesky inversion is not mathematically
    valid in general.

    Final objective
    ---------------

        L_topology = L_Q0 + alpha_q1 * L_Q1.

    Both Q0 and Q1 use the same relative heat-kernel discrepancy and the same
    fixed diffusion time by default.
    """

    def __init__(
        self,
        landmark_ratio: float = 0.20,
        epsilon_quantiles: Sequence[float] = (
            0.10, 0.30, 0.50, 0.70, 0.90
        ),
        epsilon_temperature: float = 0.05,
        heat_time: float = 1.0,
        alpha_q1: float = 1.0,
        q1_up_weight: float = 1.0,
        q1_down_weight: float = 1.0,
        q1_pinv_rtol: Optional[float] = None,
        distance_eps: float = 1e-8,
        relative_eps: float = 1e-8,
        edge_weight_floor: float = 1e-6,
        operator_eps: float = 1e-8,
        require_cuda: bool = True,
        # Q1 implementation only; the random K and epsilon schedule are shared.
        # "components" is mathematically the original Schur complement on
        # disconnected triangle-edge incidence blocks, without unrelated edges.
        # "nullspace" uses an equivalent boundary-nullspace factorization.
        # "ridge" is an OPTIONAL approximation and changes the objective.
        q1_solver: str = "components",
        q1_heat_mode: str = "matrix",
        q1_ridge: float = 1e-5,
        # --------------------------------------------------------------
        # Legacy compatibility with the current wrapper/config.
        # kNN and diffusion-time-range arguments no longer control the
        # formulation, but accepting them avoids Sacred constructor errors.
        # --------------------------------------------------------------
        k_neighbors: Optional[int] = None,
        t_min: Optional[float] = None,
        t_max: Optional[float] = None,
        num_times: Optional[int] = None,
        bandwidth_eps: Optional[float] = None,
        schur_pinv_rtol: Optional[float] = None,
        landmark_method: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__()

        if not (0.0 < landmark_ratio < 1.0):
            raise ValueError("landmark_ratio must lie in (0, 1).")
        if epsilon_temperature <= 0:
            raise ValueError("epsilon_temperature must be positive.")
        if heat_time <= 0:
            raise ValueError("heat_time must be positive.")
        if alpha_q1 < 0:
            raise ValueError("alpha_q1 must be non-negative.")
        if q1_up_weight < 0 or q1_down_weight < 0:
            raise ValueError("Q1 up/down weights must be non-negative.")
        if distance_eps <= 0 or relative_eps <= 0:
            raise ValueError("epsilon stabilizers must be positive.")
        if edge_weight_floor <= 0 or operator_eps <= 0:
            raise ValueError("weight/operator stabilizers must be positive.")

        eps_q = tuple(float(q) for q in epsilon_quantiles)
        if len(eps_q) < 1:
            raise ValueError("epsilon_quantiles must not be empty.")
        if any((q <= 0.0 or q >= 1.0) for q in eps_q):
            raise ValueError(
                "Every epsilon quantile must lie strictly in (0, 1)."
            )
        if any(
            eps_q[i] >= eps_q[i + 1]
            for i in range(len(eps_q) - 1)
        ):
            raise ValueError(
                "epsilon_quantiles must be strictly increasing."
            )

        self.landmark_ratio = float(landmark_ratio)
        self.epsilon_temperature = float(epsilon_temperature)
        self.heat_time = float(heat_time)
        self.alpha_q1 = float(alpha_q1)
        self.q1_up_weight = float(q1_up_weight)
        self.q1_down_weight = float(q1_down_weight)
        self.distance_eps = float(distance_eps)
        self.relative_eps = float(relative_eps)
        self.edge_weight_floor = float(edge_weight_floor)
        self.operator_eps = float(operator_eps)
        self.require_cuda = bool(require_cuda)
        if q1_solver not in ("components", "nullspace", "ridge", "legacy"):
            raise ValueError("q1_solver must be components, nullspace, ridge, or legacy")
        if q1_heat_mode not in ("matrix", "factor", "auto"):
            raise ValueError("q1_heat_mode must be matrix, factor, or auto")
        if q1_heat_mode == "factor" and q1_solver != "nullspace":
            raise ValueError("factor heat kernel requires q1_solver='nullspace'")
        if q1_ridge <= 0:
            raise ValueError("q1_ridge must be positive")
        self.q1_solver = q1_solver
        self.q1_heat_mode = q1_heat_mode
        self.q1_ridge = float(q1_ridge)

        # Reuse the old Schur tolerance if the existing JSON supplies it.
        if q1_pinv_rtol is None:
            q1_pinv_rtol = (
                float(schur_pinv_rtol)
                if schur_pinv_rtol is not None
                else 1e-5
            )
        if q1_pinv_rtol <= 0:
            raise ValueError("q1_pinv_rtol must be positive.")
        self.q1_pinv_rtol = float(q1_pinv_rtol)

        # Legacy fields retained only for configuration compatibility.
        self.k_neighbors = k_neighbors
        self.t_min = t_min
        self.t_max = t_max
        self.num_times = num_times
        self.bandwidth_eps = bandwidth_eps
        self.schur_pinv_rtol = schur_pinv_rtol
        self.landmark_method = "random"

        self.register_buffer(
            "epsilon_quantiles",
            torch.tensor(eps_q, dtype=torch.float32),
            persistent=True,
        )

    # ==================================================================
    # Device / geometry
    # ==================================================================

    def _check_device(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
    ) -> None:
        if x.device != z.device:
            raise RuntimeError(
                f"x and z must be on the same device; "
                f"got x={x.device}, z={z.device}."
            )
        if self.require_cuda and z.device.type != "cuda":
            raise RuntimeError(
                "PersistentQ0HeatKernelLoss(require_cuda=True) received "
                f"tensors on {z.device}. Move model and minibatch to CUDA."
            )

    @staticmethod
    def _flatten_samples(x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError("Input must have shape [N, ...].")
        return x.reshape(x.shape[0], -1)

    def _pairwise_distances(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # Keep spectral linear algebra in FP32 under AMP training.
        x_flat = self._flatten_samples(x).to(dtype=torch.float32)
        return torch.cdist(x_flat, x_flat, p=2)

    def _rms_normalize_distances(
        self,
        dist: torch.Tensor,
    ) -> torch.Tensor:
        n = dist.shape[0]
        if n < 2:
            raise ValueError("Batch size must be >= 2.")

        rms = torch.sqrt(
            dist.square().sum() / (n * (n - 1))
            + self.distance_eps
        )
        return dist / rms

    # ==================================================================
    # Epsilon schedule from X-MST H0 merge scales
    # ==================================================================

    @torch.no_grad()
    def _mst_edge_lengths(
        self,
        dist_x: torch.Tensor,
    ) -> torch.Tensor:
        n = dist_x.shape[0]

        in_tree = torch.zeros(
            n,
            dtype=torch.bool,
            device=dist_x.device,
        )
        in_tree[0] = True

        best_dist = dist_x[0].clone()
        best_dist[0] = torch.inf

        edge_lengths = torch.empty(
            n - 1,
            dtype=dist_x.dtype,
            device=dist_x.device,
        )

        for step in range(n - 1):
            candidate = best_dist.masked_fill(
                in_tree,
                torch.inf,
            )
            vertex = torch.argmin(candidate)
            edge_lengths[step] = best_dist[vertex]
            in_tree[vertex] = True

            from_new = dist_x[vertex]
            best_dist = torch.where(
                (~in_tree) & (from_new < best_dist),
                from_new,
                best_dist,
            )

        return edge_lengths

    @torch.no_grad()
    def _epsilon_values_from_x(
        self,
        dist_x: torch.Tensor,
    ) -> torch.Tensor:
        mst_edges = self._mst_edge_lengths(dist_x)
        quantiles = self.epsilon_quantiles.to(
            device=dist_x.device,
            dtype=dist_x.dtype,
            non_blocking=True,
        )
        return torch.quantile(
            mst_edges,
            quantiles,
        ).clamp_min(self.distance_eps)

    # ==================================================================
    # Random 20% landmark set K
    # ==================================================================

    @torch.no_grad()
    def _select_random_landmarks(
        self,
        n: int,
        device: torch.device,
    ) -> torch.Tensor:
        m = max(2, int(round(self.landmark_ratio * n)))
        m = min(m, n - 1)

        permutation = torch.randperm(n, device=device)
        return torch.sort(permutation[:m]).values

    # ==================================================================
    # Soft VR weights -- NO hard kNN
    # ==================================================================

    def _soft_vr_weights(
        self,
        dist: torch.Tensor,
        epsilon_values: torch.Tensor,
    ) -> torch.Tensor:
        n = dist.shape[0]
        eps = epsilon_values[:, None, None]

        weights = torch.sigmoid(
            (eps - dist[None, :, :])
            / self.epsilon_temperature
        )

        weights = weights.clamp_min(self.edge_weight_floor)

        eye = torch.eye(
            n,
            dtype=torch.bool,
            device=dist.device,
        )[None, :, :]
        weights = weights.masked_fill(eye, 0.0)

        return 0.5 * (
            weights + weights.transpose(-1, -2)
        )

    # ==================================================================
    # Q0 persistent Laplacian -- unchanged
    # ==================================================================

    @staticmethod
    def _q0_graph_laplacian(
        weights: torch.Tensor,
    ) -> torch.Tensor:
        degree = weights.sum(dim=-1)
        laplacian = torch.diag_embed(degree) - weights
        return 0.5 * (
            laplacian + laplacian.transpose(-1, -2)
        )

    def _persistent_q0_laplacian_family(
        self,
        laplacians_l: torch.Tensor,
        landmark_indices: torch.Tensor,
    ) -> torch.Tensor:
        _, n, _ = laplacians_l.shape
        device = laplacians_l.device

        landmark_indices = torch.sort(
            landmark_indices.to(
                device=device,
                dtype=torch.long,
                non_blocking=True,
            )
        ).values

        is_k = torch.zeros(
            n,
            dtype=torch.bool,
            device=device,
        )
        is_k[landmark_indices] = True

        all_indices = torch.arange(
            n,
            device=device,
            dtype=torch.long,
        )
        remainder_indices = all_indices.masked_select(~is_k)

        A = laplacians_l.index_select(
            1, landmark_indices
        ).index_select(2, landmark_indices)

        B = laplacians_l.index_select(
            1, landmark_indices
        ).index_select(2, remainder_indices)

        D = laplacians_l.index_select(
            1, remainder_indices
        ).index_select(2, remainder_indices)

        # Q0 soft graph is strictly connected, so grounded D is SPD.
        chol, _info = torch.linalg.cholesky_ex(
            D,
            upper=False,
            check_errors=False,
        )
        solved = torch.cholesky_solve(
            B.transpose(-1, -2),
            chol,
            upper=False,
        )

        persistent = A - B @ solved
        return 0.5 * (
            persistent + persistent.transpose(-1, -2)
        )

    # ==================================================================
    # Shared relative heat-kernel discrepancy
    # ==================================================================

    def _relative_heat_kernel_loss_batched(
        self,
        persistent_x: torch.Tensor,
        persistent_z: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        persistent_x = persistent_x.detach()

        with torch.no_grad():
            heat_x = torch.matrix_exp(
                -self.heat_time * persistent_x
            )

        heat_z = torch.matrix_exp(
            -self.heat_time * persistent_z
        )

        diff_energy = (
            heat_z - heat_x
        ).square().sum(dim=(-2, -1))

        teacher_energy = (
            heat_x.square().sum(dim=(-2, -1))
        )

        relative = (
            diff_energy
            / (teacher_energy + self.relative_eps)
        )

        return (
            relative.mean(),
            relative,
            diff_energy,
            teacher_energy,
        )

    def _relative_heat_kernel_loss_single(
        self,
        persistent_x: torch.Tensor,
        persistent_z: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        persistent_x = persistent_x.detach()

        with torch.no_grad():
            heat_x = torch.matrix_exp(
                -self.heat_time * persistent_x
            )

        heat_z = torch.matrix_exp(
            -self.heat_time * persistent_z
        )

        diff_energy = (
            heat_z - heat_x
        ).square().sum()
        teacher_energy = heat_x.square().sum()
        relative = diff_energy / (
            teacher_energy + self.relative_eps
        )

        return relative, diff_energy, teacher_energy

    # ==================================================================
    # Q1 support: exact X-defined VR complex at epsilon
    # ==================================================================

    @torch.no_grad()
    def _q1_edge_support_from_x(
        self,
        dist_x: torch.Tensor,
        epsilon: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the exact VR 1-simplex support selected from X:

            edge [i,j] exists iff d_X(i,j) <= epsilon.

        This is NOT kNN.  It is the filtration definition itself.

        Returns
        -------
        edge_indices_l: [E_L, 2], i < j
        adjacency_l:    [N, N] bool
        """
        n = dist_x.shape[0]
        adjacency = dist_x <= epsilon
        adjacency = adjacency & (~torch.eye(
            n,
            dtype=torch.bool,
            device=dist_x.device,
        ))

        upper = torch.triu(adjacency, diagonal=1)
        edge_indices = torch.nonzero(
            upper,
            as_tuple=False,
        )
        return edge_indices, adjacency

    @staticmethod
    def _restrict_weights_to_support(
        weights: torch.Tensor,
        adjacency: torch.Tensor,
    ) -> torch.Tensor:
        restricted = weights * adjacency.to(weights.dtype)
        return 0.5 * (
            restricted + restricted.transpose(0, 1)
        )

    @torch.no_grad()
    def _q1_k_edge_ids(
        self,
        edge_indices_l: torch.Tensor,
        landmark_nodes: torch.Tensor,
        n: int,
    ) -> torch.Tensor:
        if edge_indices_l.shape[0] == 0:
            return torch.empty(
                0,
                dtype=torch.long,
                device=landmark_nodes.device,
            )

        is_landmark = torch.zeros(
            n,
            dtype=torch.bool,
            device=landmark_nodes.device,
        )
        is_landmark[landmark_nodes] = True

        edge_is_k = (
            is_landmark[edge_indices_l[:, 0]]
            & is_landmark[edge_indices_l[:, 1]]
        )

        return torch.nonzero(
            edge_is_k,
            as_tuple=False,
        ).squeeze(1)

    # ==================================================================
    # Q1 up Laplacian of L
    # ==================================================================

    def _build_q1_up_laplacian_l(
        self,
        w_l: torch.Tensor,
        adjacency_l: torch.Tensor,
        edge_indices_l: torch.Tensor,
    ) -> torch.Tensor:
        """
        Symmetric weighted up 1-Laplacian of the X-supported VR complex L.

        Oriented triangle boundary for i < j < k:

            boundary[i,j,k] = [j,k] - [i,k] + [i,j].

        The simplex-weight convention matches the previous Q1 implementation:
        edge weight = w_ij,
        triangle weight = w_ij * w_jk * w_ik.
        """
        n = w_l.shape[0]
        device = w_l.device
        dtype = w_l.dtype
        edge_count = edge_indices_l.shape[0]

        m_up = torch.zeros(
            (edge_count, edge_count),
            device=device,
            dtype=dtype,
        )
        if edge_count == 0:
            return m_up

        edge_ids = torch.arange(
            edge_count,
            device=device,
        )
        edge_i = edge_indices_l[:, 0]
        edge_j = edge_indices_l[:, 1]

        edge_to_idx = torch.full(
            (n, n),
            -1,
            dtype=torch.long,
            device=device,
        )
        edge_to_idx[edge_i, edge_j] = edge_ids
        edge_to_idx[edge_j, edge_i] = edge_ids

        # Find each triangle once using an existing edge i<j and k>j.
        mask_k = (
            torch.arange(n, device=device).unsqueeze(0)
            > edge_j.unsqueeze(1)
        )
        common = (
            adjacency_l[edge_i]
            & adjacency_l[edge_j]
            & mask_k
        )
        triangle_instances = torch.nonzero(
            common,
            as_tuple=False,
        )

        if triangle_instances.shape[0] == 0:
            return m_up

        tri_edge_row = triangle_instances[:, 0]
        tri_i = edge_i[tri_edge_row]
        tri_j = edge_j[tri_edge_row]
        tri_k = triangle_instances[:, 1]

        e_ij = edge_to_idx[tri_i, tri_j]
        e_jk = edge_to_idx[tri_j, tri_k]
        e_ik = edge_to_idx[tri_i, tri_k]

        w_ij = w_l[tri_i, tri_j].clamp_min(
            self.operator_eps
        )
        w_jk = w_l[tri_j, tri_k].clamp_min(
            self.operator_eps
        )
        w_ik = w_l[tri_i, tri_k].clamp_min(
            self.operator_eps
        )

        edge_weights_in_triangle = torch.stack(
            (w_jk, w_ik, w_ij),
            dim=1,
        )
        triangle_weights = w_ij * w_jk * w_ik

        signs = torch.tensor(
            (1.0, -1.0, 1.0),
            device=device,
            dtype=dtype,
        )

        incidence = (
            signs.unsqueeze(0)
            * torch.sqrt(triangle_weights).unsqueeze(1)
            / torch.sqrt(
                edge_weights_in_triangle
                + self.operator_eps
            )
        )

        triangle_edges = torch.stack(
            (e_jk, e_ik, e_ij),
            dim=1,
        )

        updates = torch.bmm(
            incidence.unsqueeze(2),
            incidence.unsqueeze(1),
        )

        # One scatter instead of nine GPU kernel launches.
        row_ids = triangle_edges[:, :, None].expand(-1, 3, 3)
        col_ids = triangle_edges[:, None, :].expand(-1, 3, 3)
        m_up.index_put_(
            (row_ids.reshape(-1), col_ids.reshape(-1)),
            updates.reshape(-1),
            accumulate=True,
        )

        return 0.5 * (
            m_up + m_up.transpose(0, 1)
        )

    # ==================================================================
    # Q1 down Laplacian of K
    # ==================================================================

    def _build_q1_down_laplacian_k(
        self,
        w_l: torch.Tensor,
        edge_indices_k: torch.Tensor,
        landmark_nodes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Weighted down 1-Laplacian on C_1(K).

        K uses the restriction of the L edge weights.  Vertex weights are the
        weighted degrees in the supported L complex, then restricted to K.
        """
        device = w_l.device
        dtype = w_l.dtype
        edge_count_k = edge_indices_k.shape[0]

        if edge_count_k == 0:
            return torch.zeros(
                (0, 0),
                device=device,
                dtype=dtype,
            )

        n = w_l.shape[0]
        landmark_nodes = torch.sort(landmark_nodes).values

        global_to_local = torch.full(
            (n,),
            -1,
            dtype=torch.long,
            device=device,
        )
        global_to_local[landmark_nodes] = torch.arange(
            landmark_nodes.numel(),
            device=device,
        )

        edge_i = edge_indices_k[:, 0]
        edge_j = edge_indices_k[:, 1]
        local_i = global_to_local[edge_i]
        local_j = global_to_local[edge_j]

        edge_weights = w_l[
            edge_i, edge_j
        ].clamp_min(self.operator_eps)

        node_weights_l = w_l.sum(dim=1).clamp_min(
            self.operator_eps
        )
        node_weights_k = node_weights_l[landmark_nodes]

        edge_ids = torch.arange(
            edge_count_k,
            device=device,
        )

        c_down = torch.zeros(
            (landmark_nodes.numel(), edge_count_k),
            device=device,
            dtype=dtype,
        )

        coeff_i = torch.sqrt(
            edge_weights / node_weights_k[local_i]
        )
        coeff_j = torch.sqrt(
            edge_weights / node_weights_k[local_j]
        )

        c_down.index_put_(
            (local_i, edge_ids),
            -coeff_i,
            accumulate=True,
        )
        c_down.index_put_(
            (local_j, edge_ids),
            coeff_j,
            accumulate=True,
        )

        m_down = c_down.transpose(0, 1) @ c_down
        return 0.5 * (
            m_down + m_down.transpose(0, 1)
        )

    # ==================================================================
    # Q1 generalized Schur complement
    # ==================================================================

    def _q1_generalized_schur_complement(
        self,
        m_up_l: torch.Tensor,
        idx_k: torch.Tensor,
    ) -> torch.Tensor:
        """
        Generalized Schur complement on C_1(K):

            A - B D^dagger B^T.

        Moore-Penrose pinv is intentional: an up 1-Laplacian is generally
        singular, so the Q0 Cholesky shortcut cannot be reused here.
        """
        edge_count_l = m_up_l.shape[0]

        m_kk = m_up_l.index_select(
            0, idx_k
        ).index_select(1, idx_k)

        if idx_k.shape[0] == edge_count_l:
            return 0.5 * (
                m_kk + m_kk.transpose(0, 1)
            )

        is_k = torch.zeros(
            edge_count_l,
            dtype=torch.bool,
            device=m_up_l.device,
        )
        is_k[idx_k] = True
        idx_r = torch.arange(
            edge_count_l,
            device=m_up_l.device,
            dtype=torch.long,
        ).masked_select(~is_k)

        if idx_r.shape[0] == 0:
            return 0.5 * (
                m_kk + m_kk.transpose(0, 1)
            )

        m_kr = m_up_l.index_select(
            0, idx_k
        ).index_select(1, idx_r)

        m_rr = m_up_l.index_select(
            0, idx_r
        ).index_select(1, idx_r)

        m_rr_pinv = torch.linalg.pinv(
            0.5 * (m_rr + m_rr.T),
            hermitian=False,  # reference behavior for q1_solver="legacy"
            rtol=self.q1_pinv_rtol,
        )

        persistent_up = (
            m_kk
            - m_kr
            @ m_rr_pinv
            @ m_kr.transpose(0, 1)
        )

        return 0.5 * (
            persistent_up
            + persistent_up.transpose(0, 1)
        )

    # ==================================================================
    # Q1 structural preprocessing: X-defined support, shared by X and Z
    # ==================================================================

    @torch.no_grad()
    def _q1_active_components(
        self,
        adjacency_l: torch.Tensor,
        edge_indices_l: torch.Tensor,
        idx_k: torch.Tensor,
    ) -> List[Dict[str, torch.Tensor]]:
        """Triangle-edge components touching K. Detached, shared X/Z.

        All other components have a zero K-row and therefore contribute
        exactly zero to the persistent up-Laplacian. No geometric decisions
        are taken from Z. This preserves the original VR support and its
        common landmark selection in both homological dimensions.
        """
        n = adjacency_l.shape[0]
        ne = edge_indices_l.shape[0]
        if ne == 0 or idx_k.numel() == 0:
            return []
        edge_i, edge_j = edge_indices_l.unbind(1)
        mask_k = torch.arange(n, device=adjacency_l.device)[None, :] > edge_j[:, None]
        triangles = torch.nonzero(
            adjacency_l[edge_i] & adjacency_l[edge_j] & mask_k,
            as_tuple=False,
        )
        if triangles.numel() == 0:
            return []
        vi = edge_i[triangles[:, 0]]
        vj = edge_j[triangles[:, 0]]
        vk = triangles[:, 1]
        vertices = torch.stack((vi, vj, vk), dim=1)
        edge_map = torch.full((n, n), -1, device=adjacency_l.device, dtype=torch.long)
        edge_map[edge_i, edge_j] = torch.arange(ne, device=adjacency_l.device)
        edge_map[edge_j, edge_i] = torch.arange(ne, device=adjacency_l.device)
        # Oriented triangle boundary: [j,k] - [i,k] + [i,j].
        tri_edges = torch.stack((edge_map[vj, vk], edge_map[vi, vk], edge_map[vi, vj]), dim=1)

        # Components depend only on discrete, detached X support.
        # A CPU union-find avoids allocating a quadratic edge adjacency.
        parents = list(range(ne))
        def find(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parents[rb] = ra
        edge_triplets = tri_edges.cpu().tolist()
        for a, b, c in edge_triplets:
            union(a, b)
            union(a, c)
        active_k = set(idx_k.cpu().tolist())
        active_roots = {find(e) for e in active_k}
        grouped = {}
        for tid, (a, _, _) in enumerate(edge_triplets):
            root = find(a)
            if root in active_roots:
                grouped.setdefault(root, []).append(tid)

        components: List[Dict[str, torch.Tensor]] = []
        device = adjacency_l.device
        # All K edge indices are already in sorted global edge order.
        for tids in grouped.values():
            triangle_ids = torch.tensor(tids, device=device, dtype=torch.long)
            comp_edges = torch.unique(tri_edges.index_select(0, triangle_ids).reshape(-1), sorted=True)
            k_mask = torch.isin(comp_edges, idx_k)
            if not bool(k_mask.any().item()):
                continue
            comp_k = torch.nonzero(k_mask, as_tuple=False).reshape(-1)
            comp_r = torch.nonzero(~k_mask, as_tuple=False).reshape(-1)
            out_k = torch.searchsorted(idx_k, comp_edges[comp_k])
            local_tri_edges = torch.searchsorted(
                comp_edges, tri_edges.index_select(0, triangle_ids)
            )
            comp = {
                "vertices": vertices.index_select(0, triangle_ids),
                "tri_edges": local_tri_edges,
                "k": comp_k,
                "r": comp_r,
                "out": out_k,
                "num_edges": comp_edges.numel(),
            }
            if self.q1_solver == "nullspace":
                # Large null spaces can be more expensive than a component
                # Schur solve: fall back without changing the target.
                tcount = len(tids)
                if tcount > 64 or tcount > 2 * comp_edges.numel():
                    comp["nullspace_fallback"] = True
                    components.append(comp)
                    continue
                # Unweighted integer incidence: nullspace is geometry-only.
                b = torch.zeros((comp_edges.numel(), tcount), device=device, dtype=torch.float64)
                positions = torch.arange(tcount, device=device).repeat_interleave(3)
                b.index_put_(
                    (local_tri_edges.reshape(-1), positions),
                    torch.tensor((1., -1., 1.), device=device, dtype=torch.float64).repeat(tcount),
                    accumulate=True,
                )
                br = b.index_select(0, comp_r)
                if comp_r.numel() == 0:
                    null = torch.eye(tcount, device=device, dtype=torch.float64)
                else:
                    _, sing, vh = torch.linalg.svd(br, full_matrices=True)
                    # Integer incidence has an exact integer rank. This rank
                    # decision is not differentiated and does not use weights.
                    rank = int((sing > sing.max() * 1e-10).sum().item()) if sing.numel() else 0
                    null = vh[rank:].mT.contiguous()
                comp["null"] = null
                comp["bkn"] = b.index_select(0, comp_k) @ null
            components.append(comp)
        return components

    def _q1_incidence_component(self, w_l, comp):
        verts = comp["vertices"]
        tri_edges = comp["tri_edges"]
        ni = comp["num_edges"]
        t = verts.shape[0]
        i, j, k = verts.unbind(1)
        wij = w_l[i, j].clamp_min(self.operator_eps)
        wik = w_l[i, k].clamp_min(self.operator_eps)
        wjk = w_l[j, k].clamp_min(self.operator_eps)
        wt = wij * wik * wjk
        edge_w = torch.stack((wjk, wik, wij), dim=1)
        coeff = (
            torch.sqrt(wt)[:, None]
            * torch.tensor((1., -1., 1.), device=w_l.device, dtype=w_l.dtype)[None, :]
            / torch.sqrt(edge_w + self.operator_eps)
        )
        c = w_l.new_zeros((ni, t))
        c.index_put_(
            (tri_edges.reshape(-1), torch.arange(t, device=w_l.device).repeat_interleave(3)),
            coeff.reshape(-1),
            accumulate=True,
        )
        return c, wt

    def _q1_up_components(self, w_l, comps, edge_indices_l, idx_k):
        """Exact componentwise generalized Schur; optional ridge/nullspace."""
        ek = idx_k.numel()
        up = w_l.new_zeros((ek, ek))
        factors = []
        for comp in comps:
            kidx, ridx, pos = comp["k"], comp["r"], comp["out"]
            if self.q1_solver == "nullspace" and "null" in comp:
                h = comp["null"].shape[1]
                if h == 0:
                    continue
                verts = comp["vertices"]
                i, j, k = verts.unbind(1)
                # Use exactly the same triangle weights/epsilon stabilizers
                # as the original normalized incidence matrix.
                wij = w_l[i, j].clamp_min(self.operator_eps)
                wik = w_l[i, k].clamp_min(self.operator_eps)
                wjk = w_l[j, k].clamp_min(self.operator_eps)
                wt = (wij * wik * wjk).to(torch.float64)
                nmat = comp["null"]
                gram = nmat.mT @ (nmat / wt[:, None])
                # The Gram matrix is SPD in exact arithmetic.
                lower = torch.linalg.cholesky(0.5 * (gram + gram.mT))
                k_edges = edge_indices_l[idx_k[pos]]
                we = w_l[k_edges[:, 0], k_edges[:, 1]].clamp_min(self.operator_eps)
                a = comp["bkn"] / torch.sqrt((we + self.operator_eps).to(torch.float64))[:, None]
                f = torch.linalg.solve_triangular(lower, a.mT, upper=False).mT.to(w_l.dtype)
                block = f @ f.mT
                # The factors are assembled across independent components.
                padded = w_l.new_zeros((ek, h)).index_put((pos[:, None], torch.arange(h, device=w_l.device)[None, :]), f)
                factors.append(padded)
            else:
                c, _ = self._q1_incidence_component(w_l, comp)
                mk = c.index_select(0, kidx)
                block = mk @ mk.mT
                if ridx.numel():
                    mr = c.index_select(0, ridx)
                    d = mr @ mr.mT
                    b = mk @ mr.mT
                    if self.q1_solver == "ridge":
                        chol = torch.linalg.cholesky(
                            d + self.q1_ridge * torch.eye(d.shape[0], device=d.device, dtype=d.dtype)
                        )
                        sol = torch.cholesky_solve(b.mT, chol)
                    else:
                        dsym = 0.5 * (d + d.mT)
                        try:
                            sol = torch.linalg.pinv(
                                dsym,
                                hermitian=True,
                                rtol=self.q1_pinv_rtol,
                            ) @ b.mT
                        except torch._C._LinAlgError:
                            # Rare ill-conditioned Gram matrices may cause eigh to fail.
                            # Retry with increasing diagonal jitter only on failure.
                            scale = float(dsym.diagonal().abs().max().clamp_min(1.0))
                            eye = torch.eye(
                                dsym.shape[0], device=dsym.device, dtype=dsym.dtype
                            )
                            sol = None
                            for j in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
                                try:
                                    sol = torch.linalg.pinv(
                                        dsym + (scale * j) * eye,
                                        hermitian=True,
                                        rtol=self.q1_pinv_rtol,
                                    ) @ b.mT
                                    break
                                except torch._C._LinAlgError:
                                    continue
                            if sol is None:
                                raise
                    block = block - b @ sol
            block = 0.5 * (block + block.mT)
            out_row = pos[:, None].expand(-1, pos.numel())
            out_col = pos[None, :].expand(pos.numel(), -1)
            up = up.index_put((out_row.reshape(-1), out_col.reshape(-1)), block.reshape(-1), accumulate=True)
        factor = torch.cat(factors, dim=1) if factors else w_l.new_zeros((ek, 0))
        return 0.5 * (up + up.mT), factor

    def _q1_down_factor_k(self, w_l, edge_indices_k, landmark_nodes):
        """C_1^T factor of the original weighted down Laplacian."""
        ek = edge_indices_k.shape[0]
        n = w_l.shape[0]
        n_landmarks = landmark_nodes.numel()
        if ek == 0:
            return w_l.new_zeros((0, n_landmarks))
        landmark_nodes = torch.sort(landmark_nodes).values
        to_local = torch.full((n,), -1, device=w_l.device, dtype=torch.long)
        to_local[landmark_nodes] = torch.arange(n_landmarks, device=w_l.device)
        ei, ej = edge_indices_k.unbind(1)
        li, lj = to_local[ei], to_local[ej]
        ew = w_l[ei, ej].clamp_min(self.operator_eps)
        node_w = w_l.sum(1).clamp_min(self.operator_eps)[landmark_nodes]
        ci = -torch.sqrt(ew / node_w[li])
        cj = torch.sqrt(ew / node_w[lj])
        fac = w_l.new_zeros((ek, n_landmarks))
        row_ids = torch.arange(ek, device=w_l.device)
        fac.index_put_((row_ids, li), ci, accumulate=True)
        fac.index_put_((row_ids, lj), cj, accumulate=True)
        return fac

    def _relative_heat_kernel_loss_factors(self, factor_x, factor_z):
        """Exact Frobenius discrepancy from low-rank Gram matrices.

        H=I+U phi_t(U^T U) U^T, phi_t(G)=-integral_0^t exp(-sG)ds.
        Float64 avoids cancellation in trace-based Frobenius differences.
        """
        def state(u):
            u = u.to(torch.float64)
            r = u.shape[1]
            if r == 0:
                return u, u.new_zeros((0, 0)), u.new_zeros((0, 0))
            g = u.mT @ u
            top = torch.cat((-self.heat_time * g, torch.eye(r, device=u.device, dtype=u.dtype)), 1)
            bottom = u.new_zeros((r, 2*r))
            phi = -self.heat_time * torch.matrix_exp(torch.cat((top, bottom), 0))[:r, r:]
            return u, g, phi
        ux, gx, px = state(factor_x)
        uz, gz, pz = state(factor_z)
        ex = torch.trace(px @ gx @ px @ gx) if px.numel() else ux.new_zeros(())
        ez = torch.trace(pz @ gz @ pz @ gz) if pz.numel() else ux.new_zeros(())
        if px.numel() and pz.numel():
            cross = ux.mT @ uz
            cross_energy = torch.trace(px @ cross @ pz @ cross.mT)
        else:
            cross_energy = ux.new_zeros(())
        difference = (ex + ez - 2 * cross_energy).clamp_min(0)
        teacher = factor_x.shape[0] + 2 * torch.trace(px @ gx) + ex if px.numel() else ex + factor_x.shape[0]
        ratio = difference / (teacher + self.relative_eps)
        return ratio.to(factor_z.dtype), difference.detach().to(factor_z.dtype), teacher.detach().to(factor_z.dtype)

    # ==================================================================
    # Complete Q1 persistent operator for one epsilon
    # ==================================================================

    def _persistent_q1_operator_single(
        self,
        w_l: torch.Tensor,
        adjacency_l: torch.Tensor,
        edge_indices_l: torch.Tensor,
        idx_k: torch.Tensor,
        landmark_nodes: torch.Tensor,
    ) -> torch.Tensor:
        if idx_k.shape[0] == 0:
            return w_l.new_zeros((0, 0))

        m_up_l = self._build_q1_up_laplacian_l(
            w_l,
            adjacency_l,
            edge_indices_l,
        )

        persistent_up = (
            self._q1_generalized_schur_complement(
                m_up_l,
                idx_k,
            )
        )

        edge_indices_k = edge_indices_l.index_select(
            0, idx_k
        )

        down_k = self._build_q1_down_laplacian_k(
            w_l,
            edge_indices_k,
            landmark_nodes,
        )

        operator = (
            self.q1_up_weight * persistent_up
            + self.q1_down_weight * down_k
        )

        return 0.5 * (
            operator + operator.transpose(0, 1)
        )

    # ==================================================================
    # Q1 loss across epsilon
    # ==================================================================

    def _q1_loss_across_epsilon(
        self,
        dist_x: torch.Tensor,
        weights_x: torch.Tensor,
        weights_z: torch.Tensor,
        epsilon_values: torch.Tensor,
        landmark_nodes: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Build Q1 persistent operators scale by scale.

        The edge/triangle support is selected once from X at each epsilon and
        reused by Z.  Only the Z soft weights carry gradients.
        """
        num_eps = epsilon_values.shape[0]
        device = weights_z.device
        dtype = weights_z.dtype
        n = dist_x.shape[0]

        losses: List[torch.Tensor] = []
        diff_energies: List[torch.Tensor] = []
        teacher_energies: List[torch.Tensor] = []
        edge_counts_l: List[torch.Tensor] = []
        edge_counts_k: List[torch.Tensor] = []
        valid_flags: List[torch.Tensor] = []
        # ---- detached diagnostics (DIFF-16): read-only counters, never enter loss graph ----
        tri_counts: List[torch.Tensor] = []
        comp_counts: List[torch.Tensor] = []
        comp_fallback_counts: List[torch.Tensor] = []
        solver_paths: List[str] = []

        def _count_triangles(adjacency: torch.Tensor) -> torch.Tensor:
            """3-cliques (2-simplices) of the flag complex implied by the edge support:
            trace(A^3)/6. Detached, diagnostic only; does not touch the loss."""
            a = adjacency.to(dtype=torch.float64)
            return torch.diagonal(a @ a @ a).sum() / 6.0

        for eps_idx in range(num_eps):
            epsilon = epsilon_values[eps_idx]

            with torch.no_grad():
                edge_indices_l, adjacency_l = (
                    self._q1_edge_support_from_x(
                        dist_x,
                        epsilon,
                    )
                )

                idx_k = self._q1_k_edge_ids(
                    edge_indices_l,
                    landmark_nodes,
                    n,
                )
                tri_counts.append(
                    _count_triangles(adjacency_l).to(device=device, dtype=dtype)
                )

            edge_counts_l.append(torch.as_tensor(
                edge_indices_l.shape[0],
                device=device,
                dtype=dtype,
            ))
            edge_counts_k.append(torch.as_tensor(
                idx_k.shape[0],
                device=device,
                dtype=dtype,
            ))

            # If K has no 1-simplices, C_1(K) is empty and there is no Q1
            # heat kernel to compare at this scale.  Mark the scale invalid
            # rather than diluting the Q1 average with an arbitrary zero.
            if idx_k.shape[0] == 0:
                zero = weights_z.sum() * 0.0
                losses.append(zero)
                diff_energies.append(zero.detach())
                teacher_energies.append(zero.detach())
                valid_flags.append(torch.zeros(
                    (), device=device, dtype=dtype
                ))
                comp_counts.append(torch.zeros((), device=device, dtype=dtype))
                comp_fallback_counts.append(torch.zeros((), device=device, dtype=dtype))
                solver_paths.append("skipped_empty_K")
                continue

            # One X-defined support and one K (both detached) for Q0 and Q1.
            # The Q0 soft graph remains complete as in the reference loss;
            # the Q1 simplex membership cannot be soft without changing H1.
            with torch.no_grad():
                w_x_supported = self._restrict_weights_to_support(weights_x[eps_idx], adjacency_l)
            w_z_supported = self._restrict_weights_to_support(weights_z[eps_idx], adjacency_l)

            if self.q1_solver == "legacy":
                with torch.no_grad():
                    persistent_x = self._persistent_q1_operator_single(
                        w_x_supported, adjacency_l, edge_indices_l, idx_k, landmark_nodes,
                    )
                persistent_z = self._persistent_q1_operator_single(
                    w_z_supported, adjacency_l, edge_indices_l, idx_k, landmark_nodes,
                )
                rel, diff_e, teacher_e = self._relative_heat_kernel_loss_single(persistent_x, persistent_z)
                comp_counts.append(torch.zeros((), device=device, dtype=dtype))
                comp_fallback_counts.append(torch.zeros((), device=device, dtype=dtype))
                solver_paths.append("legacy")
            else:
                components = (
                    self._q1_active_components(adjacency_l, edge_indices_l, idx_k)
                    if self.q1_up_weight > 0.0 else []
                )
                comp_counts.append(
                    torch.as_tensor(len(components), device=device, dtype=dtype)
                )
                comp_fallback_counts.append(torch.as_tensor(
                    sum(1 for c in components if "nullspace_fallback" in c),
                    device=device, dtype=dtype,
                ))
                edge_indices_k = edge_indices_l.index_select(0, idx_k)
                with torch.no_grad():
                    up_x, up_fx = self._q1_up_components(w_x_supported, components, edge_indices_l, idx_k)
                    down_fx = (
                        self._q1_down_factor_k(w_x_supported, edge_indices_k, landmark_nodes)
                        if self.q1_down_weight > 0.0 else w_x_supported.new_zeros((idx_k.numel(), 0))
                    )
                up_z, up_fz = self._q1_up_components(w_z_supported, components, edge_indices_l, idx_k)
                down_fz = (
                    self._q1_down_factor_k(w_z_supported, edge_indices_k, landmark_nodes)
                    if self.q1_down_weight > 0.0 else w_z_supported.new_zeros((idx_k.numel(), 0))
                )
                fx = torch.cat((self.q1_up_weight**0.5 * up_fx, self.q1_down_weight**0.5 * down_fx), dim=1)
                fz = torch.cat((self.q1_up_weight**0.5 * up_fz, self.q1_down_weight**0.5 * down_fz), dim=1)
                rank_bound = max(fx.shape[1], fz.shape[1])
                use_factor = (
                    self.q1_solver == "nullspace"
                    and self.q1_heat_mode in ("auto", "factor")
                    and all("nullspace_fallback" not in c for c in components)
                    and rank_bound <= 32
                    and 2 * rank_bound < idx_k.numel()
                )
                if use_factor:
                    rel, diff_e, teacher_e = self._relative_heat_kernel_loss_factors(fx, fz)
                    solver_paths.append("nullspace_factor")
                else:
                    solver_paths.append("nullspace_schur" if self.q1_solver == "nullspace"
                                        else "components_schur")
                    down_x = down_fx @ down_fx.mT
                    down_z = down_fz @ down_fz.mT
                    px = self.q1_up_weight * up_x + self.q1_down_weight * down_x
                    pz = self.q1_up_weight * up_z + self.q1_down_weight * down_z
                    px = 0.5 * (px + px.mT)
                    pz = 0.5 * (pz + pz.mT)
                    rel, diff_e, teacher_e = self._relative_heat_kernel_loss_single(px, pz)

            losses.append(rel)
            diff_energies.append(diff_e.detach())
            teacher_energies.append(teacher_e.detach())
            valid_flags.append(torch.ones(
                (), device=device, dtype=dtype
            ))

        loss_per_epsilon = torch.stack(losses)
        diff_per_epsilon = torch.stack(diff_energies)
        teacher_per_epsilon = torch.stack(teacher_energies)
        valid_mask = torch.stack(valid_flags)
        edge_count_l = torch.stack(edge_counts_l)
        edge_count_k = torch.stack(edge_counts_k)
        tri_count = torch.stack(tri_counts).detach()
        comp_count = torch.stack(comp_counts).detach()
        comp_fallback_count = torch.stack(comp_fallback_counts).detach()

        valid_denominator = valid_mask.sum().clamp_min(1.0)
        q1_loss = (
            loss_per_epsilon * valid_mask
        ).sum() / valid_denominator

        return (
            q1_loss,
            loss_per_epsilon,
            valid_mask,
            edge_count_l,
            edge_count_k,
            diff_per_epsilon,
            {
                "q1_triangle_count": tri_count,
                "q1_active_components": comp_count,
                "q1_component_fallback": comp_fallback_count,
                "q1_solver_path": list(solver_paths),
                "q1_enabled": True,
            },
        )

    # ==================================================================
    # Public forward
    # ==================================================================

    def forward(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        landmark_indices: Optional[torch.Tensor] = None,
        return_details: bool = False,
    ):
        if x.shape[0] != z.shape[0]:
            raise ValueError(
                "x and z must contain the same number of samples."
            )

        n = x.shape[0]
        if n < 3:
            raise ValueError(
                "Need at least 3 samples because K must be a proper "
                "nonempty subset of L."
            )

        self._check_device(x, z)

        # --------------------------------------------------------------
        # X teacher geometry, shared epsilon schedule, shared random K
        # --------------------------------------------------------------
        with torch.no_grad():
            dist_x_raw = self._pairwise_distances(x)
            dist_x = self._rms_normalize_distances(
                dist_x_raw
            )

            epsilon_values = self._epsilon_values_from_x(
                dist_x
            )

            if landmark_indices is None:
                shared_landmarks = (
                    self._select_random_landmarks(
                        n=n,
                        device=x.device,
                    )
                )
            else:
                shared_landmarks = torch.sort(
                    landmark_indices.to(
                        device=x.device,
                        dtype=torch.long,
                        non_blocking=True,
                    )
                ).values

            weights_x = self._soft_vr_weights(
                dist_x,
                epsilon_values,
            )

            # Q0 teacher operators -- unchanged.
            laplacians_x_q0 = self._q0_graph_laplacian(
                weights_x
            )
            persistent_x_q0 = (
                self._persistent_q0_laplacian_family(
                    laplacians_x_q0,
                    shared_landmarks,
                )
            )

        # --------------------------------------------------------------
        # Z student geometry -- same epsilon schedule and same K
        # --------------------------------------------------------------
        dist_z_raw = self._pairwise_distances(z)
        dist_z = self._rms_normalize_distances(
            dist_z_raw
        )

        weights_z = self._soft_vr_weights(
            dist_z,
            epsilon_values,
        )

        # --------------------------------------------------------------
        # Q0 loss
        # --------------------------------------------------------------
        laplacians_z_q0 = self._q0_graph_laplacian(
            weights_z
        )
        persistent_z_q0 = (
            self._persistent_q0_laplacian_family(
                laplacians_z_q0,
                shared_landmarks,
            )
        )

        (
            loss_q0,
            loss_q0_per_epsilon,
            q0_diff_energy,
            q0_teacher_energy,
        ) = self._relative_heat_kernel_loss_batched(
            persistent_x_q0,
            persistent_z_q0,
        )

        # --------------------------------------------------------------
        # Q1 loss
        # --------------------------------------------------------------
        if self.alpha_q1 > 0.0:
            (
                loss_q1,
                loss_q1_per_epsilon,
                q1_valid_mask,
                q1_edge_count_l,
                q1_edge_count_k,
                q1_diff_energy,
                q1_diag,
            ) = self._q1_loss_across_epsilon(
                dist_x=dist_x,
                weights_x=weights_x,
                weights_z=weights_z,
                epsilon_values=epsilon_values,
                landmark_nodes=shared_landmarks,
            )
        else:
            loss_q1 = z.sum() * 0.0
            loss_q1_per_epsilon = torch.zeros_like(
                epsilon_values
            )
            q1_valid_mask = torch.zeros_like(
                epsilon_values
            )
            q1_edge_count_l = torch.zeros_like(
                epsilon_values
            )
            q1_edge_count_k = torch.zeros_like(
                epsilon_values
            )
            q1_diff_energy = torch.zeros_like(
                epsilon_values
            )
            # Q1 disabled: explicit zeros/empty + enabled=False so downstream can
            # never mistake this for "diagnostics not recorded" (DIFF-16).
            q1_diag = {
                "q1_triangle_count": torch.zeros_like(epsilon_values),
                "q1_active_components": torch.zeros_like(epsilon_values),
                "q1_component_fallback": torch.zeros_like(epsilon_values),
                "q1_solver_path": ["disabled"] * int(epsilon_values.shape[0]),
                "q1_enabled": False,
            }

        total_loss = loss_q0 + self.alpha_q1 * loss_q1

        if not return_details:
            return total_loss

        with torch.no_grad():
            z_fp32 = z.to(dtype=torch.float32)
            z_centered = (
                z_fp32
                - z_fp32.mean(dim=0, keepdim=True)
            )
            latent_rms_radius = torch.sqrt(
                z_centered.square()
                .sum(dim=1)
                .mean()
                + self.distance_eps
            )

            diagnostics: Dict[str, torch.Tensor] = {
                "loss_q0": loss_q0.detach(),
                "loss_q1": loss_q1.detach(),
                "loss_q1_weighted": (
                    self.alpha_q1 * loss_q1
                ).detach(),
                "epsilon_values": epsilon_values.detach(),
                "landmark_indices": shared_landmarks.detach(),
                "q0_loss_per_epsilon": (
                    loss_q0_per_epsilon.detach()
                ),
                "q0_heat_diff_energy_per_epsilon": (
                    q0_diff_energy.detach()
                ),
                "q0_heat_teacher_energy_per_epsilon": (
                    q0_teacher_energy.detach()
                ),
                "q1_loss_per_epsilon": (
                    loss_q1_per_epsilon.detach()
                ),
                "q1_valid_mask": q1_valid_mask.detach(),
                "q1_edge_count_l": q1_edge_count_l.detach(),
                "q1_edge_count_k": q1_edge_count_k.detach(),
                "q1_triangle_count": q1_diag["q1_triangle_count"].detach(),
                "q1_active_components": q1_diag["q1_active_components"].detach(),
                "q1_component_fallback": q1_diag["q1_component_fallback"].detach(),
                "q1_solver_path": list(q1_diag["q1_solver_path"]),
                "q1_enabled": bool(q1_diag["q1_enabled"]),
                "q1_heat_diff_energy_per_epsilon": (
                    q1_diff_energy.detach()
                ),
                "distance_rms_x_before_norm": torch.sqrt(
                    dist_x_raw.square().sum()
                    / (n * (n - 1))
                    + self.distance_eps
                ),
                "distance_rms_z_before_norm": torch.sqrt(
                    dist_z_raw.square().sum()
                    / (n * (n - 1))
                    + self.distance_eps
                ),
                "latent_rms_radius": latent_rms_radius,
            }

        return total_loss, diagnostics