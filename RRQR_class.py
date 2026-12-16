import time
import resource
from math import sqrt
from typing import Callable, Optional, Union

import numpy as np
import scipy.linalg
import torch
from torch import Tensor

from base_class import YKDD, Grid, zeros, ones, eye, empty, linspace
import warnings
warnings.filterwarnings(
    "ignore", message="Sparse CSR tensor support is in beta state.*",category=UserWarning,
    )

def _sym_ortho(a: float, b: float) -> tuple[float, float, float]:
    """Stable Givens rotation (mirrors scipy.sparse.linalg._isolve.lsqr._sym_ortho)."""
    if b == 0.0:
        return (1.0 if a >= 0.0 else -1.0), 0.0, abs(a)
    elif a == 0.0:
        return 0.0, (1.0 if b >= 0.0 else -1.0), abs(b)
    elif abs(b) > abs(a):
        tau = a / b
        s = (1.0 if b >= 0.0 else -1.0) / sqrt(1.0 + tau * tau)
        c = s * tau
        r = b / s
    else:
        tau = b / a
        c = (1.0 if a >= 0.0 else -1.0) / sqrt(1.0 + tau * tau)
        s = c * tau
        r = a / c
    return c, s, r

@torch.no_grad()
def lsqr_nondistributed(
    matvec: Callable[[list[Tensor]], Tensor],
    rmatvec: Callable[[Tensor], list[Tensor]],
    b: Tensor,
    x_shapes: list[int],
    *,
    atol: float = 0.0,
    btol: float = 0.0,
    conlim: float = 0.0,
    iter_lim: int = 10000,
    force_iter_lim: bool = True,
    keep_heavy: bool = False,
):
    """
    Matrix-free Paige-Saunders LSQR in PyTorch over subdomain-partitioned vectors `x: list[Tensor]`,
    matching `scipy.sparse.linalg.lsqr` / `elm.solvers.lsqr_with_callback` and returning `cg_hist`
    in the exact same dictionary format as `cg_nondistributed`.
    """
    dtype = b.dtype
    device = b.device
    eps = torch.finfo(dtype).eps

    def dot_list(u_list: list[Tensor], v_list: list[Tensor]) -> float:
        return sum((u_i @ v_i).item() for u_i, v_i in zip(u_list, v_list))

    def norm_list(v_list: list[Tensor]) -> float:
        return sqrt(max(dot_list(v_list, v_list), 0.0))

    ctol = (1.0 / conlim) if conlim > 0.0 else 0.0
    anorm = 0.0
    acond = 0.0
    ddnorm = 0.0
    xnorm = 0.0
    xxnorm = 0.0
    z = 0.0
    cs2 = -1.0
    sn2 = 0.0

    x = [zeros(n_j).to(dtype=dtype, device=device) for n_j in x_shapes]
    u = b.clone()
    bnorm = torch.linalg.vector_norm(u).item()
    beta = bnorm

    if beta > 0.0:
        u = u * (1.0 / beta)
        v = rmatvec(u)
        alfa = norm_list(v)
    else:
        v = [x_j.clone() for x_j in x]
        alfa = 0.0

    if alfa > 0.0:
        v = [v_j * (1.0 / alfa) for v_j in v]
    w = [v_j.clone() for v_j in v]

    rhobar = alfa
    phibar = beta
    rnorm = beta
    r1norm = rnorm
    arnorm = alfa * beta

    iters = [0]
    times = [0.0]
    cg_res = [torch.tensor(r1norm, dtype=dtype, device=device)]
    xs = [[x_j.clone() for x_j in x]] if keep_heavy else []
    conds = [torch.tensor(0.0, dtype=dtype, device=device)] if keep_heavy else []

    if arnorm == 0.0:
        rs_history = {
            "iters": iters,
            "times": times,
            "cg_res": cg_res,
            "xs": xs,
            "conds": conds,
        }
        return x, 0, rs_history

    itn = 0
    istop = 0
    cumm_time = 0.0

    while itn < iter_lim:
        iter_start = time.time()
        itn += 1

        # Bidiagonalization step
        u = matvec(v) - alfa * u
        beta = torch.linalg.vector_norm(u).item()

        if beta > 0.0:
            u = u * (1.0 / beta)
            anorm = sqrt(anorm * anorm + alfa * alfa + beta * beta)
            Av_u = rmatvec(u)
            v = [Av_j - beta * v_j for Av_j, v_j in zip(Av_u, v)]
            alfa = norm_list(v)
            if alfa > 0.0:
                v = [v_j * (1.0 / alfa) for v_j in v]

        # Plane rotation to eliminate beta
        cs, sn, rho = _sym_ortho(rhobar, beta)
        theta = sn * alfa
        rhobar = -cs * alfa
        phi = cs * phibar
        phibar = sn * phibar
        tau = sn * phi

        # Update x and w
        t1 = phi / rho
        t2 = -theta / rho
        inv_rho = 1.0 / rho

        dk_sq = 0.0
        for j in range(len(x)):
            dk_j = inv_rho * w[j]
            dk_sq += (dk_j @ dk_j).item()
            x[j] = x[j] + t1 * w[j]
            w[j] = v[j] + t2 * w[j]
        ddnorm += dk_sq

        # Plane rotation on the right to estimate ||x||
        delta = sn2 * rho
        gambar = -cs2 * rho
        rhs_rot = phi - delta * z
        zbar = rhs_rot / gambar
        xnorm = sqrt(xxnorm + zbar * zbar)
        gamma = sqrt(gambar * gambar + theta * theta)
        cs2 = gambar / gamma
        sn2 = theta / gamma
        z = rhs_rot / gamma
        xxnorm += z * z

        # Residual & condition estimates
        acond = anorm * sqrt(ddnorm)
        rnorm = phibar
        r1norm = rnorm
        arnorm = alfa * abs(tau)

        test1 = rnorm / bnorm
        test2 = arnorm / (anorm * rnorm + eps)
        test3 = 1.0 / (acond + eps)
        t1_guard = test1 / (1.0 + anorm * xnorm / bnorm)
        rtol = btol + atol * anorm * xnorm / bnorm

        if itn >= iter_lim:
            istop = 7
        if 1.0 + test3 <= 1.0:
            istop = 6
        if 1.0 + test2 <= 1.0:
            istop = 5
        if 1.0 + t1_guard <= 1.0:
            istop = 4
        if test3 <= ctol:
            istop = 3
        if test2 <= atol:
            istop = 2
        if test1 <= rtol:
            istop = 1

        cumm_time += time.time() - iter_start

        iters.append(itn)
        times.append(cumm_time)
        cg_res.append(torch.tensor(r1norm, dtype=dtype, device=device))
        if keep_heavy:
            xs.append([x_j.clone() for x_j in x])
            conds.append(torch.tensor(acond, dtype=dtype, device=device))

        if istop != 0 and not force_iter_lim:
            break

    print(f'approx cond: {acond:.4e}')
    rs_history = {
        "iters": iters,
        "times": times,
        "cg_res": cg_res,
        "xs": xs,
        "conds": conds,
    }
    return x, istop, rs_history

def rrqr_factorize(M_j: Tensor, sigma: float) -> tuple[Tensor, Tensor, Tensor, int]:
    """
    Local rank-revealing QR factorization (mirrors `elm.optimisers.rrqr`):
    Computes M_j[:, p] == Q_j @ R_j with |diag(R_j)| non-increasing, and truncates
    at `rank = sum(|diag(R_j)| > |R_j[0, 0]| * sigma)`.
    Returns truncated (Q_hat, R_hat, p_hat, rank).
    """
    assert sigma <= 1.0
    dtype = M_j.dtype
    device = M_j.device

    Q_np, R_np, p_np = scipy.linalg.qr(M_j.detach().cpu().numpy(), mode="economic", pivoting=True)
    diag = np.abs(np.diag(R_np))
    d0 = float(diag[0]) if len(diag) > 0 else 0.0
    rank = int(np.sum(diag > d0 * sigma)) if d0 > 0.0 else 0

    Q_hat = torch.from_numpy(Q_np[:, :rank]).to(dtype=dtype, device=device).contiguous()
    R_hat = torch.from_numpy(R_np[:rank, :rank]).to(dtype=dtype, device=device).contiguous()
    p_hat = torch.from_numpy(p_np[:rank]).to(dtype=torch.long, device=device)
    return Q_hat, R_hat, p_hat, rank

class RRQRYKDD(YKDD):
    """
    Overlapping FBPINN-ELM solver with local sigma-RRQR right-preconditioning and LSQR
    (van Beek, Dolean, & Moseley, CMAME 2026), implemented in PyTorch in the YKDD style.

    Supports both:
      - `hard_bc=True`: Exact homogeneous Dirichlet ansatz g(x) * u_FBPINN(x) (Paper Sec. 4.4.2)
      - `hard_bc=False`: General soft Dirichlet boundary collocation rows (for arbitrary `target_bou`)
    """

    def __init__(
        self,
        act: Callable[[Tensor], Tensor],
        d_act: Callable[[Tensor], Tensor],
        dd_act: Callable[[Tensor], Tensor],
        *,
        overlap_w: float = 2.9,
        hard_bc: bool = True,
        hard_bc_sd: Optional[float] = None,
        add_bias_basis: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.act = act
        self.d_act = d_act
        self.dd_act = dd_act
        self.overlap_w = overlap_w
        self.hard_bc = hard_bc
        self.hard_bc_sd = hard_bc_sd
        self.add_bias_basis = add_bias_basis

    def Lnet_x_single(self, x: Tensor, theta) -> Tensor:
        w, b = theta['w'], theta['b']
        return -self.dd_act(x @ w + b) * torch.sum(w * w, dim=0)

    def fluxnet_x_single(self, x: Tensor, theta, flux_info: Tensor) -> Tensor:
        w, b = theta['w'], theta['b']
        return self.d_act(x @ w + b) * torch.einsum('dM, d->M', w, flux_info)
    
    def get_overlapping_geometry(self, N: int, dtype=torch.float64, device=torch.device("cpu")):
        """
        Computes overlapping subdomain centers `mus` (J, 2), half-widths `sds` (J, 2),
        and bounding boxes `xmins` (J, 2), `xmaxs` (J, 2) on [0, 1]^2 for N x N subdomains
        with overlap ratio `self.overlap_w` (mirrors `get_subdomain_ws` & `RectangularDecompositionND`).
        """
        if N == 1:
            centers_1d = torch.tensor([0.5], dtype=dtype, device=device)
            half_w = 0.5 * self.overlap_w
        else:
            centers_1d = torch.linspace(0.0, 1.0, N, dtype=dtype, device=device)
            dx = 1.0 / (N - 1)
            half_w = 0.5 * self.overlap_w * dx

        gx, gy = torch.meshgrid(centers_1d, centers_1d, indexing="ij")
        mus = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)  # (J, 2)
        sds = torch.full_like(mus, half_w)                          # (J, 2)
        xmins = mus - sds
        xmaxs = mus + sds
        return mus, sds, xmins, xmaxs

    @staticmethod
    def _unnorm_cosine_window_and_derivs(
        x: Tensor, mu: Tensor, sd: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Evaluates the unnormalized 2D cosine window function (windows.cosine):
            w_hat(x) = prod_{d=0}^1 [ 0.5 * (1 + cos(pi * (x_d - mu_d) / sd_d)) ]^2 * 1_{|x_d - mu_d| <= sd_d}
        along with its exact gradient `grad_w` (P, 2) and Laplacian `lap_w` (P, 1).
        """
        pi = torch.pi
        z = (x - mu) / sd  # (P, 2)
        inside = (z >= -1.0) & (z <= 1.0)  # (P, 2)

        c = torch.cos(pi * z)
        s = torch.sin(pi * z)

        # 1D factor phi_1d(z) = 0.25 * (1 + cos(pi*z))^2
        phi = torch.where(inside, 0.25 * (1.0 + c) ** 2, torch.zeros_like(z))

        # First derivative w.r.t. x_d: d(phi)/dx_d = -(pi / (2 * sd_d)) * (1 + cos(pi*z)) * sin(pi*z)
        dphi = torch.where(
            inside,
            -(pi / (2.0 * sd)) * (1.0 + c) * s,
            torch.zeros_like(z),
        )

        # Second derivative w.r.t. x_d: d^2(phi)/dx_d^2 = -(pi^2 / (2 * sd_d^2)) * (cos(pi*z) + cos(2*pi*z))
        ddphi = torch.where(
            inside,
            -(pi * pi / (2.0 * sd * sd)) * (c + torch.cos(2.0 * pi * z)),
            torch.zeros_like(z),
        )

        w_hat = (phi[:, 0] * phi[:, 1]).unsqueeze(1)  # (P, 1)
        grad_w = torch.stack(
            [dphi[:, 0] * phi[:, 1], phi[:, 0] * dphi[:, 1]], dim=1
        )  # (P, 2)
        lap_w = (ddphi[:, 0] * phi[:, 1] + phi[:, 0] * ddphi[:, 1]).unsqueeze(1)  # (P, 1)
        return w_hat, grad_w, lap_w

    def _hard_bc_and_derivs(self, x: Tensor, N: int) -> tuple[Tensor, Tensor, Tensor]:
        """
        Evaluates the hard Dirichlet boundary constraint multiplier (LaplaceELM2D_multiscale):
            g(x, y) = tanh(x / sd) * tanh((1 - x) / sd) * tanh(y / sd) * tanh((1 - y) / sd)
        along with its gradient `grad_g` (P, 2) and Laplacian `lap_g` (P, 1).
        """
        sd = self.hard_bc_sd if self.hard_bc_sd is not None else (1.0 / N)

        def _1d_factor(t: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            a = torch.tanh(t / sd)
            b = torch.tanh((1.0 - t) / sd)
            sech2_a = 1.0 - a * a
            sech2_b = 1.0 - b * b

            da = sech2_a / sd
            db = -sech2_b / sd
            dda = -2.0 * a * sech2_a / (sd * sd)
            ddb = -2.0 * b * sech2_b / (sd * sd)

            f = a * b
            df = da * b + a * db
            ddf = dda * b + 2.0 * da * db + a * ddb
            return f, df, ddf

        gx, dgx, ddgx = _1d_factor(x[:, 0])
        gy, dgy, ddgy = _1d_factor(x[:, 1])

        g = (gx * gy).unsqueeze(1)                                       # (P, 1)
        grad_g = torch.stack([dgx * gy, gx * dgy], dim=1)                # (P, 2)
        lap_g = (ddgx * gy + gx * ddgy).unsqueeze(1)                     # (P, 1)
        return g, grad_g, lap_g

    def _elm_basis_and_derivs(
        self, x_norm: Tensor, sd: Tensor, theta: dict[str, Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Evaluates subdomain ELM basis functions on normalized coordinates x_norm = (x - mu) / sd:
            phi(x) = [1, act(x_norm @ w + b)]   (if self.add_bias_basis=True, matching elm.elms.ELM)
        together with physical gradient `grad_phi` (P, 2, C) and physical Laplacian `lap_phi` (P, C).
        """
        w = theta["w"]  # (2, M)
        b = theta["b"]  # (M,)
        z = x_norm @ w + b  # (P, M)

        act_z = self.act(z)
        dact_z = self.d_act(z)
        ddact_z = self.dd_act(z)

        inv_sd_x = 1.0 / sd[0]
        inv_sd_y = 1.0 / sd[1]

        # Physical derivatives: d/dx = (1/sd_x) * d/dx_norm
        dphi_dx = dact_z * (w[0, :] * inv_sd_x)  # (P, M)
        dphi_dy = dact_z * (w[1, :] * inv_sd_y)  # (P, M)
        lap_phi = ddact_z * ((w[0, :] * inv_sd_x) ** 2 + (w[1, :] * inv_sd_y) ** 2)  # (P, M)

        if self.add_bias_basis:
            P = x_norm.shape[0]
            ones_col = torch.ones((P, 1), dtype=x_norm.dtype, device=x_norm.device)
            zeros_col = torch.zeros((P, 1), dtype=x_norm.dtype, device=x_norm.device)

            phi = torch.cat([ones_col, act_z], dim=1)            # (P, M + 1)
            dphi_dx = torch.cat([zeros_col, dphi_dx], dim=1)     # (P, M + 1)
            dphi_dy = torch.cat([zeros_col, dphi_dy], dim=1)     # (P, M + 1)
            lap_phi = torch.cat([zeros_col, lap_phi], dim=1)     # (P, M + 1)
        else:
            phi = act_z

        grad_phi = torch.stack([dphi_dx, dphi_dy], dim=1)        # (P, 2, C)
        return phi, grad_phi, lap_phi
    
    def _eval_pou_and_derivs(
        self, x: Tensor, mus: Tensor, sds: Tensor, xmins: Tensor, xmaxs: Tensor
    ) -> tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]:
        """
        For a batch of global points `x` (P, 2) and J subdomains, finds all points inside each
        overlapping subdomain j, computes the normalized partition-of-unity weight:
            omega_j(x) = w_hat_j(x) / sum_k w_hat_k(x)
        and its exact physical gradient `grad_omega_j` (P_j, 2) and Laplacian `lap_omega_j` (P_j, 1)
        via the quotient rule:
            grad(w / W) = (grad_w * W - w * grad_W) / W^2
            lap(w / W)  = (lap_w * W - w * lap_W - 2 * grad(w / W) . grad_W * W) / W^2
        Returns per-subdomain lists `(idx_list, omega_list, grad_omega_list, lap_omega_list)`.
        """
        P = x.shape[0]
        J = mus.shape[0]
        dtype = x.dtype
        device = x.device

        W_sum = torch.zeros((P, 1), dtype=dtype, device=device)
        grad_W_sum = torch.zeros((P, 2), dtype=dtype, device=device)
        lap_W_sum = torch.zeros((P, 1), dtype=dtype, device=device)

        idx_list = [None] * J
        raw_w_list = [None] * J

        # Pass 1: Accumulate partition-of-unity denominators W, grad_W, lap_W
        for j in range(J):
            inside = (
                (x[:, 0] >= xmins[j, 0]) & (x[:, 0] <= xmaxs[j, 0]) &
                (x[:, 1] >= xmins[j, 1]) & (x[:, 1] <= xmaxs[j, 1])
            )
            pts_idx = torch.nonzero(inside, as_tuple=False).squeeze(1)
            idx_list[j] = pts_idx

            if pts_idx.numel() > 0:
                w_hat, gw_hat, lw_hat = self._unnorm_cosine_window_and_derivs(
                    x[pts_idx], mus[j], sds[j]
                )
                W_sum[pts_idx] += w_hat
                grad_W_sum[pts_idx] += gw_hat
                lap_W_sum[pts_idx] += lw_hat
                raw_w_list[j] = (w_hat, gw_hat, lw_hat)

        # Pass 2: Normalize via quotient rule
        omega_list = [None] * J
        grad_omega_list = [None] * J
        lap_omega_list = [None] * J

        for j in range(J):
            pts_idx = idx_list[j]
            if pts_idx.numel() == 0:
                omega_list[j] = torch.empty((0, 1), dtype=dtype, device=device)
                grad_omega_list[j] = torch.empty((0, 2), dtype=dtype, device=device)
                lap_omega_list[j] = torch.empty((0, 1), dtype=dtype, device=device)
                continue

            w_hat, gw_hat, lw_hat = raw_w_list[j]
            W = W_sum[pts_idx]
            gW = grad_W_sum[pts_idx]
            lW = lap_W_sum[pts_idx]

            inv_W = 1.0 / W
            inv_W2 = inv_W * inv_W

            om = w_hat * inv_W
            gom = (gw_hat * W - w_hat * gW) * inv_W2
            gom_dot_gW = (gom * gW).sum(dim=1, keepdim=True)
            lom = (lw_hat * W - w_hat * lW) * inv_W2 - 2.0 * gom_dot_gW * inv_W

            omega_list[j] = om
            grad_omega_list[j] = gom
            lap_omega_list[j] = lom

        del raw_w_list
        return idx_list, omega_list, grad_omega_list, lap_omega_list

    def _build_local_rrqr_blocks(
        self,
        grid: Grid,
        theta_list,
        *,
        use_rrqr: bool = True,
        n_int_per_axis: Optional[int] = None,
        n_bou_per_edge: Optional[int] = None,
        eps_bou: float = 1.0,
        sigma: float = 1e-8,
        keep_heavy: bool = False,
    ):
        """
        Builds per-subdomain sparse matrix blocks `M_j` (interior PDE + optional soft Dirichlet BC),
        global RHS vector `f_glob`, and performs local sigma-RRQR factorization on each block `M_j`.
        """
        t_start = time.time()
        N = grid.N
        J = N * N
        dtype = torch.float64
        device = torch.device("cpu")

        mus, sds, xmins, xmaxs = self.get_overlapping_geometry(N, dtype=dtype, device=device)

        # Collocation grid size (default matches paper Sec. 4.4.2: ceil(sqrt(C)) * N)
        M_hidden = theta_list[0].theta["w"].shape[1]
        C = M_hidden + (1 if self.add_bias_basis else 0)
        if n_int_per_axis is None:
            n_int_per_axis = int(np.ceil(np.sqrt(C))) * N

        xs_1d = torch.linspace(0.0, 1.0, n_int_per_axis, dtype=dtype, device=device)
        gx, gy = torch.meshgrid(xs_1d, xs_1d, indexing="ij")
        x_int_glob = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)  # (N_int, 2)
        N_int = x_int_glob.shape[0]
        scale_int = 1.0 / sqrt(max(N_int, 1))

        # Interior RHS: note YKDD solves -Delta u = f, whereas LaplaceELM2D_multiscale solves Delta u = -f
        # Using f_int = -target_rhs(x_int) so that Delta(u) = -target_rhs(x) <=> -Delta(u) = target_rhs(x)
        f_int = (-self.target_rhs(x_int_glob).reshape(-1)) * scale_int  # (N_int,)

        # Evaluate POU weights and derivatives on interior points
        int_idx_list, int_om_list, int_gom_list, int_lom_list = self._eval_pou_and_derivs(
            x_int_glob, mus, sds, xmins, xmaxs
        )

        if self.hard_bc:
            g_int, grad_g_int, lap_g_int = self._hard_bc_and_derivs(x_int_glob, N)
            x_bou_glob = torch.empty((0, 2), dtype=dtype, device=device)
            N_bou = 0
            f_glob = f_int
        else:
            if n_bou_per_edge is None:
                n_bou_per_edge = n_int_per_axis
            b_1d = torch.linspace(0.0, 1.0, n_bou_per_edge, dtype=dtype, device=device)
            z_1d = torch.zeros_like(b_1d)
            o_1d = torch.ones_like(b_1d)
            x_bou_glob = torch.cat(
                [
                    torch.stack([z_1d, b_1d], dim=1),  # top (x=0)
                    torch.stack([b_1d, o_1d], dim=1),  # right (y=1)
                    torch.stack([o_1d, b_1d], dim=1),  # bottom (x=1)
                    torch.stack([b_1d, z_1d], dim=1),  # left (y=0)
                ],
                dim=0,
            )  # (N_bou, 2)
            N_bou = x_bou_glob.shape[0]
            scale_bou = eps_bou / sqrt(max(N_bou, 1))
            f_bou = self.target_bou(x_bou_glob).reshape(-1) * scale_bou
            f_glob = torch.cat([f_int, f_bou], dim=0)

            bou_idx_list, bou_om_list, _, _ = self._eval_pou_and_derivs(
                x_bou_glob, mus, sds, xmins, xmaxs
            )

        Q_hat_list = [None] * J
        R_hat_list = [None] * J
        p_hat_list = [None] * J
        row_idx_list = [None] * J
        ranks = [0] * J
        M_j_list = [None] * J if keep_heavy else None

        max_sub_time = 0.0
        total_cols = J * C
        kept_cols = 0
        
        pre_build_time = time.time() - t_start

        for j in range(J):
            sub_t0 = time.time()
            theta_j = theta_list[j].theta

            # 1. Interior PDE rows: Delta(omega_j * phi_j) [or Delta(g * omega_j * phi_j)]
            p_int = int_idx_list[j]
            if p_int.numel() > 0:
                x_sub = x_int_glob[p_int]
                x_norm = (x_sub - mus[j]) / sds[j]
                phi, grad_phi, lap_phi = self._elm_basis_and_derivs(x_norm, sds[j], theta_j)

                om = int_om_list[j]
                gom = int_gom_list[j]
                lom = int_lom_list[j]

                # Product rule: Delta(om * phi) = lom * phi + 2 * (gom . grad_phi) + om * lap_phi
                gom_dot_gphi = gom[:, 0:1] * grad_phi[:, 0, :] + gom[:, 1:2] * grad_phi[:, 1, :]
                v = om * phi
                grad_v_x = gom[:, 0:1] * phi + om * grad_phi[:, 0, :]
                grad_v_y = gom[:, 1:2] * phi + om * grad_phi[:, 1, :]
                lap_v = lom * phi + 2.0 * gom_dot_gphi + om * lap_phi

                if self.hard_bc:
                    g_p = g_int[p_int]
                    gg_p = grad_g_int[p_int]
                    lg_p = lap_g_int[p_int]
                    # Delta(g * v) = lg * v + 2 * (gg . grad_v) + g * lap_v
                    gg_dot_gv = gg_p[:, 0:1] * grad_v_x + gg_p[:, 1:2] * grad_v_y
                    M_int = (lg_p * v + 2.0 * gg_dot_gv + g_p * lap_v) * scale_int
                else:
                    M_int = lap_v * scale_int
            else:
                M_int = torch.empty((0, C), dtype=dtype, device=device)

            # 2. Optional soft Dirichlet BC rows
            if not self.hard_bc:
                p_bou = bou_idx_list[j]
                if p_bou.numel() > 0:
                    x_sub_b = x_bou_glob[p_bou]
                    x_norm_b = (x_sub_b - mus[j]) / sds[j]
                    phi_b, _, _ = self._elm_basis_and_derivs(x_norm_b, sds[j], theta_j)
                    M_bou = (bou_om_list[j] * phi_b) * scale_bou
                    rows_j = torch.cat([p_int, p_bou + N_int], dim=0)
                    M_j = torch.cat([M_int, M_bou], dim=0)
                else:
                    rows_j = p_int
                    M_j = M_int
            else:
                rows_j = p_int
                M_j = M_int

            # 3. Local sigma-RRQR factorization (or keep raw M_j when use_rrqr=False)
            if use_rrqr:
                Q_hat, R_hat, p_hat, r_j = rrqr_factorize(M_j, sigma)
                Q_hat_list[j] = Q_hat
                R_hat_list[j] = R_hat
                p_hat_list[j] = p_hat
                ranks[j] = r_j
                kept_cols += r_j
                if keep_heavy:
                    M_j_list[j] = M_j
                else:
                    del M_j
            else:
                Q_hat_list[j] = M_j
                ranks[j] = C
                kept_cols += C
                if keep_heavy:
                    M_j_list[j] = M_j

            row_idx_list[j] = rows_j

            sub_dt = time.time() - sub_t0
            if sub_dt > max_sub_time:
                max_sub_time = sub_dt

        if use_rrqr:
            drop_pct = 1.0 - (kept_cols / max(total_cols, 1))
            print(f"RRQR dropped {drop_pct:.1%} columns (sigma={sigma:.1e}, kept {kept_cols}/{total_cols})")
        else:
            print(f"Unpreconditioned LSQR (use_rrqr=False, total cols {total_cols})")
            
        total_build_time = time.time() - t_start
        parallel_build_time = pre_build_time + max_sub_time
        return (
            (Q_hat_list, R_hat_list, p_hat_list, row_idx_list, ranks),
            f_glob,
            C,
            (N_int, N_bou, n_int_per_axis, n_bou_per_edge if not self.hard_bc else 0, eps_bou),
            M_j_list,
            (total_build_time, parallel_build_time, pre_build_time, max_sub_time),
        )
        
    @torch.no_grad()
    def ykdd_rrqr(
        self,
        grid: Grid,
        theta_list,
        *,
        use_rrqr: bool = True,
        sigma: float = 1e-8,
        atol: float = 0.0,
        btol: float = 0.0,
        conlim: float = 0.0,
        maxiter: int = 10000,
        force_iter_lim: bool = True,
        n_int_per_axis: Optional[int] = None,
        n_bou_per_edge: Optional[int] = None,
        eps_bou: float = 1.0,
        keep_heavy: bool = False,
    ):
        """
        Solves the 2D Poisson problem using overlapping FBPINNs + local sigma-RRQR
        right-preconditioning + matrix-free LSQR (`lsqr_nondistributed`).

        Returns:
          - If `keep_heavy=False`: `(a, info, cg_hist)`
          - If `keep_heavy=True`:  `(a, info, cg_hist, y_hist, a_hist, resmats)`
        """
        N = grid.N
        J = N * N

        # Stage 1-2 & 2: Build overlapping subdomain blocks and compute local sigma-RRQR
        (
            (Q_hat_list, R_hat_list, p_hat_list, row_idx_list, ranks),
            f_glob,
            C,
            colloc_meta,
            M_j_list,
            (build_time, parallel_build_time, pre_build_time, max_sub_time),
        ) = self._build_local_rrqr_blocks(
            grid,
            theta_list,
            use_rrqr=use_rrqr,
            n_int_per_axis=n_int_per_axis,
            n_bou_per_edge=n_bou_per_edge,
            eps_bou=eps_bou,
            sigma=sigma,
            keep_heavy=keep_heavy,
        )
        print(f"Stage 1-2 & 2: time for local blocks & RRQR: {build_time:.3f}s")
        print(f"Detail 1-2 & 2: pre stage: {pre_build_time:.3f}s | parallel max: {max_sub_time:.3f}s")

        # Stage 3: Define matrix-free right-preconditioned operators Q_hat * y and Q_hat^T * u
        t_prep_start = time.time()
        num_rows = f_glob.shape[0]
        dtype = f_glob.dtype
        device = f_glob.device

        def matvec(y_list: list[Tensor]) -> Tensor:
            out = torch.zeros(num_rows, dtype=dtype, device=device)
            for j in range(J):
                if ranks[j] > 0:
                    out.index_add_(0, row_idx_list[j], Q_hat_list[j] @ y_list[j])
            return out

        def rmatvec(u: Tensor) -> list[Tensor]:
            res = [None] * J
            for j in range(J):
                if ranks[j] > 0:
                    res[j] = Q_hat_list[j].T @ u[row_idx_list[j]]
                else:
                    res[j] = torch.empty(0, dtype=dtype, device=device)
            return res

        t_prep = time.time() - t_prep_start
        print(f"Stage 3: time for preparing LSQR operators: {t_prep:.3f}s")
        print(f"problem size (reduced cols): {sum(ranks)} (from {J * C})")

        setup_time_s = build_time + t_prep
        setup_time_p = parallel_build_time + t_prep

        # Stage 4: Main LSQR solve on min ||Q_hat y - f_glob||_2
        t_solve_start = time.time()
        y_sol, istop, cg_hist = lsqr_nondistributed(
            matvec,
            rmatvec,
            f_glob,
            ranks,
            atol=atol,
            btol=btol,
            conlim=conlim,
            iter_lim=maxiter,
            force_iter_lim=force_iter_lim,
            keep_heavy=keep_heavy,
        )
        t_solve = time.time() - t_solve_start
        print(f"Stage 4: total time for Main LSQR: {t_solve:.3f}s")

        # Stage 5: Triangular back-substitution R_hat_j * a_hat_j = y_j and scatter into full a_j (C,)
        t_back_start = time.time()
        max_back_time = 0.0

        def reconstruct_a(y_vec_list: list[Tensor], track_time: bool = False) -> list[Tensor]:
            nonlocal max_back_time
            if not use_rrqr:
                return [y_j.clone() for y_j in y_vec_list]
            a_out = [None] * J
            for j in range(J):
                sub_b0 = time.time()
                a_j = torch.zeros(C, dtype=dtype, device=device)
                if ranks[j] > 0:
                    a_hat_j = torch.linalg.solve_triangular(
                        R_hat_list[j], y_vec_list[j].unsqueeze(1), upper=True
                    ).squeeze(1)
                    a_j[p_hat_list[j]] = a_hat_j
                a_out[j] = a_j
                if track_time:
                    dt_b = time.time() - sub_b0
                    if dt_b > max_back_time:
                        max_back_time = dt_b
            return a_out

        a = reconstruct_a(y_sol, track_time=True)
        t_back = time.time() - t_back_start
        print(f"Stage 5: time for triangular back-substitution: {t_back:.3f}s (parallel max: {max_back_time:.3f}s)")

        solve_time_s = t_solve + t_back
        solve_time_p = t_solve + max_back_time

        peak_mem_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
        print(f"Setup time: (serial|parallel): {setup_time_s:.3f}s | {setup_time_p:.3f}s")
        print(f"Solve time: (serial|parallel): {solve_time_s:.3f}s | {solve_time_p:.3f}s")
        print(f"Memory Peak: {peak_mem_gib:.3f}GiB")
        
        cg_hist["wct"] = (0, setup_time_s, setup_time_p, solve_time_s, solve_time_p)

        if keep_heavy:
            y_hist = cg_hist["xs"]
            a_hist = [reconstruct_a(y_k) for y_k in y_hist]
            resmats = {
                "M_j": M_j_list,
                "Q_hat": Q_hat_list,
                "R_hat": R_hat_list, 
                "p_hat": p_hat_list,
                "row_idx": row_idx_list,
                "ranks": ranks,
                "f_glob": f_glob,
                "a": a,
                "y": y_sol,
                "colloc_meta": colloc_meta,
            }
            return a, istop, cg_hist, y_hist, a_hist, resmats

        del Q_hat_list, R_hat_list, p_hat_list, row_idx_list, f_glob, y_sol 
        return a, istop, cg_hist
    
    @torch.no_grad()
    def ykdd_rrqr_nonoverlap(
        self,
        grid: Grid,
        theta_list,
        *,
        use_rrqr: bool = True,
        sigma: float = 1e-8,
        eps_int: float = 1.0,
        eps_flux: float = 10.0,
        atol: float = 0.0,
        btol: float = 0.0,
        conlim: float = 0.0,
        maxiter: int = 10000,
        force_iter_lim: bool = False,
        keep_heavy: bool = False,
    ):
        """
        Nonoverlapping RRQR+LSQR (and unpreconditioned LSQR when `use_rrqr=False`)
        using the exact same nonoverlapping discretization (get_mesh, get_K, get_f)
        and weights (eps_int, eps_flux) as FD3-geo, FD3-GenEO, and DDELM.
        """
        t_init_start = time.time()
        N = grid.N
        J = N * N
        mesh = self.get_mesh(grid)
        x_int, x_bou, x_gam = mesh.x_int, mesh.x_bou, mesh.x_gam
        t_init = time.time() - t_init_start
        print(f"Stage 1-2: time for getting meshes : {t_init:.3f}s")

        # Stage 1-2: Build global row layout (interior + boundary + shared interface jumps)
        t_build_start = time.time()
        pre_t0 = time.time()

        # Assign global row offsets for each subdomain's interior/BC rows and each shared edge
        row_offset = 0
        int_bou_offsets = [None] * J
        edge_offsets = {}  # (sub_i, edge_tag) -> (start_row, end_row) for canonical ('d', 'r') edges

        for i in range(J):
            idx, jdx = i // N, i % N
            b_type = self.get_bou_type(idx, jdx, N)
            n_int_i = x_int.shape[0]
            n_bou_i = sum(intfc.x.shape[0] for intfc in x_bou[b_type])
            int_bou_offsets[i] = (row_offset, row_offset + n_int_i + n_bou_i)
            row_offset += n_int_i + n_bou_i

            for intfc in x_gam[b_type]:
                if intfc.tag in ('d', 'r'):
                    n_edge_rows = 2 * intfc.x.shape[0]
                    edge_offsets[(i, intfc.tag)] = (row_offset, row_offset + n_edge_rows)
                    row_offset += n_edge_rows

        num_rows = row_offset
        dtype = theta_list[0].theta['w'].dtype
        device = theta_list[0].theta['w'].device
        C = theta_list[0].theta['b'].shape[0]

        f_glob = torch.zeros(num_rows, dtype=dtype, device=device)

        # Cache local K_tmp and RRQR factors by (bou_type, seed)
        rrqr_cache = {}
        Q_hat_list = [None] * J
        R_hat_list = [None] * J
        p_hat_list = [None] * J
        row_idx_list = [None] * J
        ranks = [0] * J
        M_j_list = [None] * J if keep_heavy else None

        opp_tag = {'u': 'd', 'd': 'u', 'l': 'r', 'r': 'l'}
        pre_build_time = time.time() - pre_t0

        max_sub_time = 0.0
        kept_cols = 0
        total_cols = J * C

        for i in range(J):
            sub_t0 = time.time()
            idx, jdx = i // N, i % N
            b_type = self.get_bou_type(idx, jdx, N)
            key = (b_type, theta_list[i].seed)

            if key not in rrqr_cache:
                K_tmp, (n_int_i, n_bou_i, n_gam_i), A_idcs_k = self.get_K(
                    x_int, x_bou[b_type], x_gam[b_type], theta_list[i].theta, eps_int, eps_flux, b_type
                )
                # Flip sign (-1) on 'u' and 'l' interface rows so shared edge equation is u_self - u_nbr = 0
                M_local = K_tmp.clone()
                gam_start = n_int_i + n_bou_i
                for intfc, (s_e, e_e) in zip(x_gam[b_type], A_idcs_k):
                    if intfc.tag in ('u', 'l'):
                        M_local[gam_start + s_e : gam_start + e_e, :] *= -1.0

                if use_rrqr:
                    Q_hat, R_hat, p_hat, r_i = rrqr_factorize(M_local, sigma)
                else:
                    Q_hat, R_hat, p_hat, r_i = M_local, None, None, C

                rrqr_cache[key] = (M_local, A_idcs_k, gam_start, Q_hat, R_hat, p_hat, r_i)

            M_local, A_idcs_k, gam_start, Q_hat, R_hat, p_hat, r_i = rrqr_cache[key]

            # Build global row index mapping for subdomain i
            ib_start, ib_end = int_bou_offsets[i]
            row_chunks = [torch.arange(ib_start, ib_end, dtype=torch.long, device=device)]
            for intfc in x_gam[b_type]:
                if intfc.tag in ('d', 'r'):
                    es, ee = edge_offsets[(i, intfc.tag)]
                else:
                    nbr_i = i + intfc.rank
                    es, ee = edge_offsets[(nbr_i, opp_tag[intfc.tag])]
                row_chunks.append(torch.arange(es, ee, dtype=torch.long, device=device))

            row_idx_list[i] = torch.cat(row_chunks, dim=0)

            # Populate interior + boundary RHS (interface jump RHS is 0)
            subdomain_T = lambda x, ix=idx, jx=jdx: (x + torch.tensor([ix, jx], dtype=dtype, device=device)) / N
            f_local = self.get_f(subdomain_T, x_int, x_bou[b_type], eps_int, eps_flux, N, 0, i)
            f_glob[ib_start:ib_end] = f_local

            Q_hat_list[i] = Q_hat
            R_hat_list[i] = R_hat
            p_hat_list[i] = p_hat
            ranks[i] = r_i
            kept_cols += r_i
            if keep_heavy:
                M_j_list[i] = M_local

            sub_dt = time.time() - sub_t0
            if sub_dt > max_sub_time:
                max_sub_time = sub_dt

        del rrqr_cache
        build_time = time.time() - t_build_start
        parallel_build_time = pre_build_time + max_sub_time

        if use_rrqr:
            drop_pct = 1.0 - (kept_cols / max(total_cols, 1))
            print(f"RRQR (nonoverlap) dropped {drop_pct:.1%} columns (sigma={sigma:.1e}, kept {kept_cols}/{total_cols})")
        else:
            print(f"Unpreconditioned LSQR (nonoverlap, total cols {total_cols})")
        print(f"Stage 1-2 & 2: time for local blocks & RRQR: {build_time:.3f}s")
        print(f"Detail 1-2 & 2: pre stage: {pre_build_time:.3f}s | parallel max: {max_sub_time:.3f}s")

        # Stage 3: Prepare matrix-free LSQR operators
        t_prep_start = time.time()

        def matvec(y_list: list[Tensor]) -> Tensor:
            out = torch.zeros(num_rows, dtype=dtype, device=device)
            for j in range(J):
                if ranks[j] > 0:
                    out.index_add_(0, row_idx_list[j], Q_hat_list[j] @ y_list[j])
            return out

        def rmatvec(u: Tensor) -> list[Tensor]:
            res = [None] * J
            for j in range(J):
                if ranks[j] > 0:
                    res[j] = Q_hat_list[j].T @ u[row_idx_list[j]]
                else:
                    res[j] = torch.empty(0, dtype=dtype, device=device)
            return res

        t_prep = time.time() - t_prep_start
        print(f"Stage 3: time for preparing LSQR operators: {t_prep:.3f}s")
        print(f"problem size (reduced cols): {kept_cols} (from {total_cols})")

        setup_time_s = build_time + t_prep
        setup_time_p = parallel_build_time + t_prep

        # Stage 4: Main LSQR solve
        t_solve_start = time.time()
        y_sol, istop, cg_hist = lsqr_nondistributed(
            matvec, rmatvec, f_glob, ranks,
            atol=atol, btol=btol, conlim=conlim,
            iter_lim=maxiter, force_iter_lim=force_iter_lim, keep_heavy=keep_heavy,
        )
        t_solve = time.time() - t_solve_start
        print(f"Stage 4: total time for Main LSQR: {t_solve:.3f}s")

        # Stage 5: Triangular back-substitution
        t_back_start = time.time()
        max_back_time = 0.0

        def reconstruct_a(y_vec_list: list[Tensor], track_time: bool = False) -> list[Tensor]:
            nonlocal max_back_time
            if not use_rrqr:
                return [y_j.clone() for y_j in y_vec_list]
            a_out = [None] * J
            for j in range(J):
                sub_b0 = time.time()
                a_j = torch.zeros(C, dtype=dtype, device=device)
                if ranks[j] > 0:
                    a_hat_j = torch.linalg.solve_triangular(
                        R_hat_list[j], y_vec_list[j].unsqueeze(1), upper=True
                    ).squeeze(1)
                    a_j[p_hat_list[j]] = a_hat_j
                a_out[j] = a_j
                if track_time:
                    dt_b = time.time() - sub_b0
                    if dt_b > max_back_time:
                        max_back_time = dt_b
            return a_out

        a = reconstruct_a(y_sol, track_time=True)
        t_back = time.time() - t_back_start
        print(f"Stage 5: time for triangular back-substitution: {t_back:.3f}s (parallel max: {max_back_time:.3f}s)")

        solve_time_s = t_solve + t_back
        solve_time_p = t_solve + max_back_time
        cg_hist["wct"] = (t_init, setup_time_s, setup_time_p, solve_time_s, solve_time_p)

        peak_mem_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 2)
        print(f"Setup time: (serial|parallel): {setup_time_s:.3f}s | {setup_time_p:.3f}s")
        print(f"Solve time: (serial|parallel): {solve_time_s:.3f}s | {solve_time_p:.3f}s")
        print(f"Memory Peak: {peak_mem_gib:.3f}GiB")

        if keep_heavy:
            y_hist = cg_hist["xs"]
            a_hist = [reconstruct_a(y_k) for y_k in y_hist]
            resmats = {
                "M_j": M_j_list,
                "Q_hat": Q_hat_list,
                "R_hat": R_hat_list,
                "p_hat": p_hat_list,
                "row_idx": row_idx_list,
                "ranks": ranks,
                "f_glob": f_glob,
                "a": a,
                "y": y_sol,
            }
            return a, istop, cg_hist, y_hist, a_hist, resmats

        del Q_hat_list, R_hat_list, p_hat_list, row_idx_list, f_glob, y_sol
        return a, istop, cg_hist
    
    @torch.no_grad()
    def eval_fbpinn_solution_and_derivs(
        self,
        x: Tensor,
        N: int,
        theta_list,
        a: list[Tensor],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Evaluates the global overlapping FBPINN solution u(x) (P, 1), its physical gradient
        grad_u(x) (P, 2), and its physical Laplacian lap_u(x) (P, 1) on arbitrary query points `x`.
        """
        P = x.shape[0]
        J = N * N
        dtype = x.dtype
        device = x.device

        mus, sds, xmins, xmaxs = self.get_overlapping_geometry(N, dtype=dtype, device=device)
        idx_list, om_list, gom_list, lom_list = self._eval_pou_and_derivs(
            x, mus, sds, xmins, xmaxs
        )

        v_glob = torch.zeros((P, 1), dtype=dtype, device=device)
        grad_v_glob = torch.zeros((P, 2), dtype=dtype, device=device)
        lap_v_glob = torch.zeros((P, 1), dtype=dtype, device=device)

        for j in range(J):
            pts_idx = idx_list[j]
            if pts_idx.numel() == 0:
                continue

            x_sub = x[pts_idx]
            x_norm = (x_sub - mus[j]) / sds[j]
            phi, grad_phi, lap_phi = self._elm_basis_and_derivs(x_norm, sds[j], theta_list[j].theta)

            a_j = a[j]
            u_j = phi @ a_j                                      # (P_j,)
            gu_j_x = grad_phi[:, 0, :] @ a_j                     # (P_j,)
            gu_j_y = grad_phi[:, 1, :] @ a_j                     # (P_j,)
            lu_j = lap_phi @ a_j                                 # (P_j,)

            om = om_list[j].squeeze(1)
            gom_x = gom_list[j][:, 0]
            gom_y = gom_list[j][:, 1]
            lom = lom_list[j].squeeze(1)

            v_j = om * u_j
            gv_j_x = gom_x * u_j + om * gu_j_x
            gv_j_y = gom_y * u_j + om * gu_j_y
            lv_j = lom * u_j + 2.0 * (gom_x * gu_j_x + gom_y * gu_j_y) + om * lu_j

            v_glob[pts_idx, 0] += v_j
            grad_v_glob[pts_idx, 0] += gv_j_x
            grad_v_glob[pts_idx, 1] += gv_j_y
            lap_v_glob[pts_idx, 0] += lv_j

        if self.hard_bc:
            g, gg, lg = self._hard_bc_and_derivs(x, N)
            gg_dot_gv = (gg * grad_v_glob).sum(dim=1, keepdim=True)
            u_glob = g * v_glob
            grad_u_glob = gg * v_glob + g * grad_v_glob
            lap_u_glob = lg * v_glob + 2.0 * gg_dot_gv + g * lap_v_glob
            return u_glob, grad_u_glob, lap_u_glob

        return v_glob, grad_v_glob, lap_v_glob

    @torch.no_grad()
    def compute_errors_rrqr(
        self,
        grid: Grid,
        theta_list,
        a: list[Tensor],
        error_n: int,
        target_exact: Callable[[Tensor], Tensor],
        target_exact_grad: Callable[[Tensor], Tensor],
        *,
        nonoverlap: bool = False,
    ):
        """
        Evaluates RRQR-LSQR / LSQR solution errors, PDE/BC residuals, interface jumps,
        and weight norm ||a|| for both overlapping FBPINN (`nonoverlap=False`) and
        nonoverlapping subdomain (`nonoverlap=True`) discretizations.
        """
        if nonoverlap:
            return self.compute_errors(
                grid,
                theta_list,
                a,
                error_n,
                target_exact,
                target_exact_grad,
                self.target_rhs,
                None,
                self.target_bou,
                None,
                pde='poisson',
            )

        N = grid.N
        dtype = a[0].dtype
        device = a[0].device

        # Evaluation grid matching (N * error_n + 1)^2 global test grid
        n_eval_1d = N * error_n + 1
        xs_1d = linspace(0, 1, n_eval_1d).to(dtype=dtype, device=device)
        gx, gy = torch.meshgrid(xs_1d, xs_1d, indexing="ij")
        eval_grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

        # Interior points (strictly inside (0, 1)^2)
        int_mask = (
            (eval_grid[:, 0] > 0.0) & (eval_grid[:, 0] < 1.0) &
            (eval_grid[:, 1] > 0.0) & (eval_grid[:, 1] < 1.0)
        )
        int_pts = eval_grid[int_mask]

        # Boundary points on all 4 edges of [0, 1]^2
        z_1d = torch.zeros_like(xs_1d)
        o_1d = torch.ones_like(xs_1d)
        bou_pts = torch.cat(
            [
                torch.stack([z_1d, xs_1d], dim=1),
                torch.stack([xs_1d, o_1d], dim=1),
                torch.stack([o_1d, xs_1d], dim=1),
                torch.stack([xs_1d, z_1d], dim=1),
            ],
            dim=0,
        )

        # 1. Global L2 and H1 errors on eval_grid
        u_pred, grad_pred, _ = self.eval_fbpinn_solution_and_derivs(eval_grid, N, theta_list, a)
        u_pred = u_pred.reshape(-1)
        u_ex = target_exact(eval_grid).reshape(-1)
        grad_ex = target_exact_grad(eval_grid)

        n_tot = u_ex.size(0)
        err_l2_ss = torch.sum((u_ex - u_pred) ** 2)
        ex_l2_ss = torch.sum(u_ex ** 2)

        err_h1_ss = torch.sum((grad_ex - grad_pred) ** 2)
        ex_h1_ss = torch.sum(grad_ex ** 2)

        rel_l2 = (err_l2_ss / ex_l2_ss).sqrt()
        abs_l2 = (err_l2_ss / n_tot).sqrt()
        rel_h1 = ((err_l2_ss / n_tot + err_h1_ss / n_tot) / (ex_l2_ss / n_tot + ex_h1_ss / n_tot)).sqrt()

        # 2. Interior PDE residual: -Delta u - target_rhs
        _, _, lap_int = self.eval_fbpinn_solution_and_derivs(int_pts, N, theta_list, a)
        pde_res = -lap_int.reshape(-1) - self.target_rhs(int_pts).reshape(-1)
        int_res = (torch.sum(pde_res ** 2) / int_pts.size(0)).sqrt()

        local_pde_norms = []
        for i in range(N * N):
            idx, jdx = i // N, i % N
            cell_mask = (
                (int_pts[:, 0] >= idx / N) & (int_pts[:, 0] <= (idx + 1) / N) &
                (int_pts[:, 1] >= jdx / N) & (int_pts[:, 1] <= (jdx + 1) / N)
            )
            if cell_mask.any():
                local_pde_norms.append(torch.linalg.vector_norm(pde_res[cell_mask]))
        max_local_pde = torch.stack(local_pde_norms).max() if len(local_pde_norms) > 0 else torch.tensor(0.0)

        # 3. Boundary residual: u - target_bou
        u_bou, _, _ = self.eval_fbpinn_solution_and_derivs(bou_pts, N, theta_list, a)
        bc_res = u_bou.reshape(-1) - self.target_bou(bou_pts).reshape(-1)
        max_local_bc = torch.linalg.vector_norm(bc_res)

        # 4. Weight norm ||a||_2
        a_norm = sum([a_i @ a_i for a_i in a]).sqrt()

        out_lines = [
            f'rel l2 error    : {rel_l2:.4e}',
            f'abs l2 error    : {abs_l2:.4e}',
            f'rel h1 error    : {rel_h1:.4e}',
            f'interior res    : {int_res:.4e}',
            f'cont res        : {0.0:.4e}',
            f'flux res        : {0.0:.4e}',
            f'max local PDE   : {max_local_pde:.4e}',
            f'max local BC    : {max_local_bc:.4e}',
            f'max cont jump   : {0.0:.4e}',
            f'max flux jump   : {0.0:.4e}',
            f'weight norm ||a||: {a_norm:.4e}',
        ]
        print('\n'.join(out_lines))
        
    @torch.no_grad()
    def compute_cg_history_vectors_rrqr(
        self,
        grid: Grid,
        theta_list,
        error_n: int,
        target_exact: Callable[[Tensor], Tensor],
        cg_hist: dict,
        a_hist: list[list[Tensor]],
        y_hist: list[list[Tensor]],
        m: dict,
        *,
        nonoverlap: bool = False,
    ) -> dict[str, Union[Tensor, float]]:
        """
        Generates trajectory vectors for RRQR-LSQR / LSQR (`keep_heavy=True`)
        supporting both overlapping (`nonoverlap=False`) and nonoverlapping (`nonoverlap=True`)
        discretizations, matching `base_class_MOD.compute_cg_history_vectors`.
        """
        N = grid.N
        J = N * N
        num_steps = len(cg_hist["iters"])
        assert len(a_hist) == num_steps, f"Expected len(a_hist) == {num_steps}, got {len(a_hist)}"

        Q_hat_list = m["Q_hat"]
        row_idx_list = m["row_idx"]
        ranks = m["ranks"]
        f_glob = m["f_glob"]

        dtype = f_glob.dtype
        device = f_glob.device
        num_rows = f_glob.size(0)

        iters_vec = torch.tensor(cg_hist["iters"], dtype=dtype, device=device)
        times_vec = torch.tensor(cg_hist["times"], dtype=dtype, device=device)
        rec_cg_vec = torch.tensor(cg_hist["cg_res"], dtype=dtype, device=device)

        rec_rel_cg_vec = torch.empty(num_steps, dtype=dtype, device=device)
        true_cg_raw = torch.empty(num_steps, dtype=dtype, device=device)
        rel_l2_vec = torch.empty(num_steps, dtype=dtype, device=device)
        cont_jmp_vec = torch.zeros(num_steps, dtype=dtype, device=device)
        flux_jmp_vec = torch.zeros(num_steps, dtype=dtype, device=device)

        if nonoverlap:
            # 1a. Precompute local subdomain bases & exact targets on [0, 1]^2 cell grid
            error_x = linspace(0, 1, error_n + 1).to(dtype=dtype, device=device)
            error_grid = torch.cartesian_prod(error_x, error_x)

            x_bou = {
                'u': torch.cartesian_prod(zeros(1).to(device), error_x),
                'r': torch.cartesian_prod(error_x, ones(1).to(device)),
                'd': torch.cartesian_prod(ones(1).to(device), error_x),
                'l': torch.cartesian_prod(error_x, zeros(1).to(device)),
            }
            opp_edge = {'d': 'u', 'r': 'l'}
            nbr_offset = {'d': N, 'r': 1}
            flux_vec = {
                'd': torch.tensor([1.0, 0.0], dtype=dtype, device=device),
                'r': torch.tensor([0.0, 1.0], dtype=dtype, device=device),
            }

            Phi_grid = []
            y_exact_list = []
            exact_ss = 0.0
            for i in range(J):
                theta = theta_list[i].theta
                idx, jdx = i // N, i % N
                subdomain_T = lambda x, ix=idx, jx=jdx: (x + torch.tensor([ix, jx], dtype=dtype, device=device)) / N
                Phi_grid.append(self.net_x(error_grid, theta))
                y_ex = target_exact(subdomain_T(error_grid))
                y_exact_list.append(y_ex)
                exact_ss += torch.sum(y_ex ** 2)
            exact_norm = exact_ss.sqrt()

            interface_pairs = []
            gam_n = 0
            for i in range(J):
                theta = theta_list[i].theta
                idx, jdx = i // N, i % N
                bou_type = self.get_bou_type(idx, jdx, N)
                x_gam_edges = 'urdl'.translate(str.maketrans('', '', bou_type))
                for edge in ('d', 'r'):
                    if edge in x_gam_edges:
                        nbr_i = i + nbr_offset[edge]
                        theta_nbr = theta_list[nbr_i].theta
                        pts_self = x_bou[edge]
                        pts_nbr = x_bou[opp_edge[edge]]
                        f_info = flux_vec[edge].expand(pts_self.shape[0], 2)
                        interface_pairs.append((
                            i,
                            nbr_i,
                            self.net_x(pts_self, theta),
                            self.net_x(pts_nbr, theta_nbr),
                            N * self.fluxnet_x(pts_self, theta, f_info),
                            N * self.fluxnet_x(pts_nbr, theta_nbr, f_info),
                        ))
                        gam_n += pts_self.shape[0]
        else:
            # 1b. Precompute overlapping POU basis blocks & exact targets on global eval_grid
            n_eval_1d = N * error_n + 1
            xs_1d = linspace(0, 1, n_eval_1d).to(dtype=dtype, device=device)
            gx, gy = torch.meshgrid(xs_1d, xs_1d, indexing="ij")
            eval_grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)
            P_eval = eval_grid.size(0)

            y_ex = target_exact(eval_grid).reshape(-1)
            exact_norm = torch.linalg.vector_norm(y_ex)

            mus, sds, xmins, xmaxs = self.get_overlapping_geometry(N, dtype=dtype, device=device)
            idx_list, om_list, _, _ = self._eval_pou_and_derivs(eval_grid, mus, sds, xmins, xmaxs)

            if self.hard_bc:
                g_eval, _, _ = self._hard_bc_and_derivs(eval_grid, N)
                g_eval = g_eval.squeeze(1)

            eval_basis_blocks = []
            for j in range(J):
                pts_idx = idx_list[j]
                if pts_idx.numel() == 0:
                    continue
                x_sub = eval_grid[pts_idx]
                x_norm = (x_sub - mus[j]) / sds[j]
                phi_j, _, _ = self._elm_basis_and_derivs(x_norm, sds[j], theta_list[j].theta)
                weight_j = om_list[j].squeeze(1)
                if self.hard_bc:
                    weight_j = weight_j * g_eval[pts_idx]
                eval_basis_blocks.append((j, pts_idx, phi_j * weight_j.unsqueeze(1)))

        # 2. Loop over LSQR iterations k = 0 ... num_steps - 1
        r0_rec = rec_cg_vec.select(0, 0)

        for k in range(num_steps):
            rec_rel_cg_vec[k] = rec_cg_vec[k] / r0_rec

            # True LSQR residual ||f_glob - Q_hat y^(k)||_2
            y_k = y_hist[k]
            Qy_k = torch.zeros(num_rows, dtype=dtype, device=device)
            for j in range(J):
                if ranks[j] > 0:
                    Qy_k.index_add_(0, row_idx_list[j], Q_hat_list[j] @ y_k[j])
            true_cg_raw[k] = torch.linalg.vector_norm(f_glob - Qy_k)

            a_k = a_hist[k]
            if nonoverlap:
                error_ss = 0.0
                for i in range(J):
                    y_pred_i = Phi_grid[i] @ a_k[i]
                    error_ss += torch.sum((y_exact_list[i] - y_pred_i) ** 2)
                rel_l2_vec[k] = error_ss.sqrt() / exact_norm

                if gam_n > 0:
                    cont_res_ss = 0.0
                    flux_res_ss = 0.0
                    for (i, nbr_i, phi_C_s, phi_C_n, phi_F_s, phi_F_n) in interface_pairs:
                        jump_C = (phi_C_s @ a_k[i]) - (phi_C_n @ a_k[nbr_i])
                        jump_F = (phi_F_s @ a_k[i]) - (phi_F_n @ a_k[nbr_i])
                        cont_res_ss += torch.sum(jump_C ** 2)
                        flux_res_ss += torch.sum(jump_F ** 2)
                    cont_jmp_vec[k] = (cont_res_ss / gam_n).sqrt()
                    flux_jmp_vec[k] = (flux_res_ss / gam_n).sqrt()
            else:
                u_pred = torch.zeros(P_eval, dtype=dtype, device=device)
                for j, pts_idx, weighted_phi_j in eval_basis_blocks:
                    u_pred.index_add_(0, pts_idx, weighted_phi_j @ a_k[j])
                rel_l2_vec[k] = torch.linalg.vector_norm(y_ex - u_pred) / exact_norm

        true_rel_cg_vec = true_cg_raw / true_cg_raw.select(0, 0)

        # 3. Relative backward error ||M a - f_glob||_2 / ||f_glob||_2 (final iterate)
        M_j_list = m["M_j"]
        a_final = m["a"]
        Ma_final = torch.zeros(num_rows, dtype=dtype, device=device)
        for j in range(J):
            if row_idx_list[j].numel() > 0:
                Ma_final.index_add_(0, row_idx_list[j], M_j_list[j] @ a_final[j])

        rel_backward_err = (
            torch.linalg.vector_norm(Ma_final - f_glob) / torch.linalg.vector_norm(f_glob)
        ).item()
        print(f'rel backward err: {rel_backward_err:.4e}')

        return {
            "iters": iters_vec,
            "times": times_vec,
            "rec_rel_cg_res": rec_rel_cg_vec,
            "true_rel_cg_res": true_rel_cg_vec,
            "rel_l2_error": rel_l2_vec,
            "cont_jump": cont_jmp_vec,
            "flux_jump": flux_jmp_vec,
            "rel_backward_err": rel_backward_err,
        }