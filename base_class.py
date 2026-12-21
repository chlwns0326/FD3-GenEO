import torch
from typing import Callable, Union, NamedTuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
from torch.func import vmap, vjp, jvp, jacrev, hessian, jacfwd
from functools import partial, wraps
from inspect import signature
import numpy as np
import runtime_constants
import time
import os, psutil, resource, sys

chunk_size = runtime_constants.chunk_size
Tensor = torch.Tensor
ones = partial(torch.ones, dtype=torch.float64)
zeros = partial(torch.zeros, dtype=torch.float64)
empty = partial(torch.empty, dtype=torch.float64)
linspace = partial(torch.linspace, dtype=torch.float64)
eye = partial(torch.eye, dtype=torch.float64)

def nonkwargs_to_kwargs(foo):
    if any([arg.kind == arg.VAR_KEYWORD for arg in signature(foo).parameters.values()]):
        return foo
    @wraps(foo)
    def wrapped_foo(*args, **kwargs):
        subset = dict((key, kwargs[key]) for key in kwargs if key in signature(foo).parameters)
        return foo(*args, **subset)
    return wrapped_foo

def act_last(f: Callable, where_x: Union[int, list[int]]=0, chunk_size: int=None):
    in_dims = [None for v in signature(f).parameters.values() if v.kind is v.POSITIONAL_OR_KEYWORD]
    if isinstance(where_x, int):
        in_dims[where_x] = 0
    else:
        for i in where_x:
            in_dims[i] = 0
    in_dims = tuple(in_dims)
    vfoo = vmap(f, in_dims=in_dims, chunk_size=chunk_size)
    
    @wraps(f)
    def wrapper(*args, **kwargs):
        if isinstance(where_x, int):
            shape = args[where_x].shape
            args = list(args)
            args[where_x] = args[where_x].reshape(-1, shape[-1])
        else:
            shape = args[where_x[0]].shape
            args = list(args)
            for i in where_x:
                args[i] = args[i].reshape(-1, shape[-1])
        rax = vfoo(*args, **kwargs)
        return rax.reshape(shape[:-1] + rax.shape[1:])
    return wrapper

@dataclass
class Grid:
    N: int
    n: int
    n_1d: int

@dataclass
class Interface:
    x: Tensor
    rank: int
    flux_info: Tensor
    tag: str = None

@dataclass
class Mesh:
    N: int
    x_int: Tensor
    x_bou: dict[str, list[Interface]]
    x_gam: dict[str, list[Interface]]
    gq_deg: int
    integrate_2d: Callable[[Tensor], Tensor]
    integrate_1d: Callable[[Tensor], Tensor]
    gq_int: Tensor
    gq_bou: dict[str, list[Interface]]
    gq_gam: dict[str, list[Interface]]

@dataclass
class LocalProb:
    K: list[Tensor]
    B: list[Tensor]
    A_idcs: list[list[tuple[int, int]]]
    x_gam: list[list[Interface]]
    U: list[Tensor]
    S: list[Tensor]
    Vh: list[Tensor]
    UTB: list[Tensor]
    BTUUTB: list[Tensor]
    BPB_eig: list[tuple[Tensor, Tensor]]
    mu_idcs: list[Tensor]
    problem_size: int
    f: list[Tensor]
    keys: list[tuple[str, int]]

def cg_nondistributed(
        inv_mult: list[Tensor],
        A: Callable[[list[Tensor]], list[Tensor]],
        b: list[Tensor],
        x0: list[Tensor]=None,
        *,
        M: Callable[[list[Tensor]], list[Tensor]] = lambda x: x,
        tol: float=1e-5,
        atol: float=0,
        maxiter: int=None,
        keep_heavy: bool=False,
    ):
    problem_size = sum([m.sum() for m in inv_mult])
    problem_size = int(problem_size.item())
    print(f'problem size: {problem_size}')

    if x0 is None:
        x0 = [zeros(b_i.shape) for b_i in b]
    if maxiter is None:
        maxiter = problem_size
        
    rsold, rsnew, pAp = empty([]), empty([]), empty([])
    iters, times, cg_res, xs, conds = [], [], [], [], []

    x = x0
    r = [b_i - Ax_i for (Ax_i, b_i) in zip(A(x0), b)]
    z = M(r)
    p = z
    
    rsold[None] = sum([r_i @ (z_i*m) for (r_i, z_i, m) in zip(r, z, inv_mult)])
    
    iters.append(0)
    times.append(0.0)
    cg_res.append(rsold**.5)
    if keep_heavy:
        xs.append([x_i.clone() for x_i in x])
        conds.append(torch.nan)
          
    atol = torch.maximum(tol*rsold**.5, torch.tensor(atol*problem_size**.5, dtype=torch.float64))

    i = 0
    x_new, r_new = [None] * len(x), [None] * len(r)
    cumm_time = 0

    alpha = empty(maxiter)
    beta = empty(maxiter)
    est_cond = torch.nan
    while i < maxiter and rsold**.5 > atol:
        iter_start = time.time()

        Ap = A(p)
        pAp[None] = sum([p_i @ (Ap_i*m) for (p_i, Ap_i, m) in zip(p, Ap, inv_mult)])
        alpha[i] = rsold/pAp

        for j in range(len(x)):
            x_new[j] = x[j] + alpha[i]*p[j]
            r_new[j] = r[j] - alpha[i]*Ap[j]
        x, r, x_new, r_new = x_new, r_new, x, r

        z = M(r)
        rsnew[None] = sum([r_i @ (z_i*m) for (r_i, z_i, m) in zip(r, z, inv_mult)])
        beta[i] = rsnew/rsold
        p = [z_i + beta[i]*p_i for z_i, p_i in zip(z, p)]
        rsold[None] = rsnew
        i += 1
        iter_end = time.time()
        cumm_time += iter_end-iter_start
        
        if keep_heavy:
            H = zeros(i, i)
            torch.diagonal(H, 0)[:] = 1/alpha[:i]
            if i > 1:
                torch.diagonal(H, 0)[1:] += beta[:i-1]/alpha[:i-1]
                torch.diagonal(H, 1)[:] = -beta[:i-1]**.5/alpha[:i-1]
                torch.diagonal(H, -1)[:] = torch.diagonal(H, 1)[:]
                est_cond = torch.linalg.cond(H)
            else:
                est_cond = torch.nan
            xs.append([x_i.clone() for x_i in x])
            conds.append(est_cond)
            
        iters.append(i)
        times.append(cumm_time)
        cg_res.append(rsold**.5)
    
    if not keep_heavy:
        if i > 1:
            H = zeros(i, i)
            torch.diagonal(H, 0)[:] = 1/alpha[:i]
            torch.diagonal(H, 0)[1:] += beta[:i-1]/alpha[:i-1]
            torch.diagonal(H, 1)[:] = -beta[:i-1]**.5/alpha[:i-1]
            torch.diagonal(H, -1)[:] = torch.diagonal(H, 1)[:]
            est_cond = torch.linalg.cond(H)
        else:
            est_cond = torch.nan
        
    print(f'approx cond: {est_cond:.4e}')
    rs_history = {
        "iters": iters,
        "times": times, 
        "cg_res": cg_res,
        }
    if keep_heavy:
        rs_history["xs"] = xs
        rs_history["conds"] = conds
        
    return x, (i, rsold**.5), rs_history

class YKDD(ABC):
    def __init__(self, **kwargs) -> None:
        self.act: Callable[[Tensor], Tensor] = torch.tanh
        self.define_problem_params(**kwargs)

    @nonkwargs_to_kwargs
    def define_problem_params(
        self, *,
        target_rhs: Callable[[Tensor], Tensor]=None,
        target_bou: Callable[[Tensor], Tensor]=None
    ) -> None:
        self.target_rhs = target_rhs
        self.target_bou = target_bou

    def net_x(self, x: Tensor, theta) -> Tensor:
        return self.act(x @ theta['w'] + theta['b'])
    
    def net_xa(self, x: Tensor, a: Tensor, theta) -> Tensor:
        return self.net_x(x, theta) @ a
    
    @partial(act_last, where_x=1, chunk_size=chunk_size)
    def dx_net_x(self, x: Tensor, theta) -> Tensor:
        return jacfwd(self.net_x, argnums=0)(x, theta)
    
    def dx_net_xa(self, x: Tensor, a: Tensor, theta) -> Tensor:
        return torch.einsum('...Md, M->...d', self.dx_net_x(x, theta), a)
    
    @abstractmethod
    def Lnet_x_single(self, x: Tensor, theta) -> Tensor:
        return empty(*x.shape[:-1], theta['b'].shape[0])

    @partial(act_last, where_x=1, chunk_size=chunk_size)
    def Lnet_x(self, x: Tensor, theta) -> Tensor:
        return self.Lnet_x_single(x, theta)

    def Lnet_xa(self, x: Tensor, a: Tensor, theta) -> Tensor:
        return self.Lnet_x(x, theta) @ a
    
    @abstractmethod
    def fluxnet_x_single(self, x: Tensor, theta, flux_info: Tensor) -> Tensor:
        return empty(*x.shape[:-1], theta['b'].shape[0])
    
    @partial(act_last, where_x=[1, 3], chunk_size=chunk_size)
    def fluxnet_x(self, x: Tensor, theta, flux_info: Tensor) -> Tensor:
        return self.fluxnet_x_single(x, theta, flux_info)
    
    def fluxnet_xa(self, x: Tensor, a: Tensor, theta, flux_info: Tensor) -> Tensor:
        return self.fluxnet_x(x, theta, flux_info) @ a
    
    def get_mesh(self, grid: Grid):
        N = grid.N
        n, n_1d = grid.n, grid.n_1d
        linx = linspace(0, 1, n+1)
        gridx = torch.cartesian_prod(linx, linx).reshape(n+1, n+1, 2)
        x_int = gridx[1:-1, 1:-1].reshape(-1, 2)

        linx_1d = linspace(0, 1, n_1d+1)
        x_up = torch.cartesian_prod(zeros(1), linx_1d)
        x_right = torch.cartesian_prod(linx_1d, ones(1))
        x_down = torch.cartesian_prod(ones(1), linx_1d)
        x_left = torch.cartesian_prod(linx_1d, zeros(1))

        deg = 3
        r, w = np.polynomial.legendre.leggauss(deg)
        r, w = torch.tensor((r+1)*.5), torch.tensor(w*.5)
        x_grid = (linspace(0, 1, n+1)[:-1].unsqueeze(1) + r/n).reshape(-1)

        gq_int = torch.cartesian_prod(x_grid, x_grid)
        
        def integrate_2d(samples: Tensor) -> Tensor:
            shape = samples.shape
            samples = samples.reshape(n, deg, n, deg, *shape[1:])
            return torch.einsum('iwjx...,w,x->ij...', samples, w, w).reshape(-1, *shape[1:])
        
        up_edge_grid = torch.cartesian_prod(zeros(1), x_grid)
        right_edge_grid = torch.cartesian_prod(x_grid, ones(1))
        down_edge_grid = torch.cartesian_prod(ones(1), x_grid)
        left_edge_grid = torch.cartesian_prod(x_grid, zeros(1))
        
        def integrate_1d(samples: Tensor) -> Tensor:
            shape = samples.shape
            samples = samples.reshape(n, deg, *shape[1:])
            return torch.einsum('iw...,w->i...', samples, w).reshape(-1, *shape[1:])

        def make_interface(bou:str, gq: bool=False, for_bou: bool=False) -> list[Interface]:
            gam = 'urdl'.translate(str.maketrans('', '', bou))
            rank_edge = {'u': -N, 'r': 1, 'd': N, 'l': -1}
            start_edge = {'u': 'l', 'r': 'u', 'd': 'l', 'l': 'u'}
            end_edge = {'u': 'r', 'r': 'd', 'd': 'r', 'l': 'd'}
            x_edge = {'u': x_up, 'r': x_right, 'd': x_down, 'l': x_left} if not gq else \
                {'u': up_edge_grid, 'r': right_edge_grid, 'd': down_edge_grid, 'l': left_edge_grid}
            flux_edge = {'u': torch.tensor([1, 0], dtype=torch.float64), 'r': torch.tensor([0, 1], dtype=torch.float64),
                        'd': torch.tensor([1, 0], dtype=torch.float64), 'l': torch.tensor([0, 1], dtype=torch.float64)}
            
            rax = []
            for edge in gam:
                x = x_edge[edge]
                x = x[start_edge[edge] in bou: len(x) - (end_edge[edge] in bou)] if not (gq or for_bou) else x
                flux_info = flux_edge[edge].expand(x.shape[0], 2)
                rax.append(
                    Interface(x, rank_edge[edge], flux_info, tag=edge)
                )
            return rax

        x_bou = {}
        x_bou['urdl'] = make_interface('', for_bou=True)
        x_bou['ul'] = make_interface('rd', for_bou=True)
        x_bou['ur'] = make_interface('dl', for_bou=True)
        x_bou['rd'] = make_interface('ul', for_bou=True)
        x_bou['dl'] = make_interface('ur', for_bou=True)
        x_bou['u'] = make_interface('rdl', for_bou=True)
        x_bou['r'] = make_interface('udl', for_bou=True)
        x_bou['d'] = make_interface('url', for_bou=True)
        x_bou['l'] = make_interface('urd', for_bou=True)
        x_bou[''] = make_interface('urdl', for_bou=True)

        x_gam = {}
        x_gam['urdl'] = make_interface('urdl')
        x_gam['ul'] = make_interface('ul')
        x_gam['ur'] = make_interface('ur')
        x_gam['rd'] = make_interface('rd')
        x_gam['dl'] = make_interface('dl')
        x_gam['u'] = make_interface('u')
        x_gam['r'] = make_interface('r')
        x_gam['d'] = make_interface('d')
        x_gam['l'] = make_interface('l')
        x_gam[''] = make_interface('')

        gq_gam = {}
        gq_gam['urdl'] = make_interface('urdl', gq=True)
        gq_gam['ul'] = make_interface('ul', gq=True)
        gq_gam['ur'] = make_interface('ur', gq=True)
        gq_gam['rd'] = make_interface('rd', gq=True)
        gq_gam['dl'] = make_interface('dl', gq=True)
        gq_gam['u'] = make_interface('u', gq=True)
        gq_gam['r'] = make_interface('r', gq=True)
        gq_gam['d'] = make_interface('d', gq=True)
        gq_gam['l'] = make_interface('l', gq=True)
        gq_gam[''] = make_interface('', gq=True)

        gq_bou = {}
        gq_bou['urdl'] = gq_gam['']
        gq_bou['ul'] = gq_gam['rd']
        gq_bou['ur'] = gq_gam['dl']
        gq_bou['rd'] = gq_gam['ul']
        gq_bou['dl'] = gq_gam['ur']
        gq_bou['u'] = make_interface('rdl', gq=True)
        gq_bou['r'] = make_interface('uld', gq=True)
        gq_bou['d'] = make_interface('ulr', gq=True)
        gq_bou['l'] = make_interface('urd', gq=True)
        gq_bou[''] = make_interface('ulrd', gq=True)

        return Mesh(
            N, x_int, x_bou, x_gam,
            deg, integrate_2d, integrate_1d,
            gq_int, gq_bou, gq_gam
        )
    
    def get_K(
            self, x_int: Tensor, x_bou: list[Interface], x_gam: list[Interface],
            theta, eps_int=1, eps_flux=1,
            add_info=None
        ) -> tuple[Tensor, tuple[int, int, int], list[tuple[int, int]]]:
        K_int = self.Lnet_x(x_int, theta)/eps_int
        K_bou = torch.cat([empty(0, K_int.shape[1])]+[self.net_x(intfc.x, theta) for intfc in x_bou])

        A = [empty(0, K_int.shape[1])]
        A_idcs = []
        idx = 0
        for interface in x_gam:
            A.append(
                torch.cat(
                    [
                        self.net_x(interface.x, theta),
                        self.fluxnet_x(interface.x, theta, interface.flux_info)/eps_flux
                    ]
                )
            )
            A_idcs.append((idx, idx + A[-1].shape[0]))
            idx = A_idcs[-1][1]
            
        A = torch.cat(A)
        return torch.cat([K_int, K_bou, A], dim=0), (K_int.shape[0], K_bou.shape[0], A.shape[0]), A_idcs
    
    def get_f(
            self,
            subdomain_T: Callable[[Tensor], Tensor],
            x_int: Tensor, x_bou: list[Interface],
            eps_int: float, eps_flux: float,
            N: int, K_gam_size: int,
            add_info=None
        ):
        f = torch.cat(
            [
                self.target_rhs(subdomain_T(x_int))/(eps_int*N**2),
                torch.cat([empty(0)] + [self.target_bou(subdomain_T(intfc.x)) for intfc in x_bou]),
                zeros(K_gam_size)
            ]
        )
        return f
    
    def get_bou_type(self, idx: int, jdx: int, N: int) -> str:
        bou_type = ('u' if idx == 0 else '') + ('r' if jdx == N-1 else '') + \
            ('d' if idx == N-1 else '') + ('l' if jdx == 0 else '')
        return bou_type
    
    def get_local_prob(
            self, mesh: Mesh, theta_list, eps_int=1, eps_flux=1, rcond_factor=0,
            keep_heavy: bool = False
        ):
        loc_times = [0.0, 0.0]
        pre_time_start = time.time()

        N, x_int, x_bou, x_gam = mesh.N, mesh.x_int, mesh.x_bou, mesh.x_gam
        size = N * N

        K_list = [None] * size if keep_heavy else None
        B_list = [None] * size if keep_heavy else None
        A_idcs_list = [None] * size
        x_gam_list = [None] * size
        U_list = [None] * size if keep_heavy else None
        S_list = [None] * size
        Vh_list = [None] * size
        UTB_list = [None] * size
        BTUUTB_list = [None] * size
        f_or_UTf_list = [None] * size
        keys_list = [None] * size

        key_to_indices = {}
        sub_meta = [None] * size
        for i in range(size):
            idx, jdx = i // N, i % N
            bou_type = self.get_bou_type(idx, jdx, N)
            key = (bou_type, theta_list[i].seed)
            keys_list[i] = key
            sub_meta[i] = (idx, jdx, bou_type)
            key_to_indices.setdefault(key, []).append(i)

        pre_time_end = time.time()
        loc_times[0] = pre_time_end - pre_time_start

        for key, sub_indices in key_to_indices.items():
            mid_time_start = time.time()
            rep_i = sub_indices[0]
            bou_type = key[0]

            K_tmp, (_, _, K_gam_n), A_idcs_k = self.get_K(
                x_int, x_bou[bou_type], x_gam[bou_type], theta_list[rep_i].theta, eps_int, eps_flux,
                bou_type
            )
            U_tmp, S_k, Vh_k = torch.linalg.svd(K_tmp, full_matrices=False)

            rcond = torch.finfo(S_k.dtype).eps * max(U_tmp.shape[0], Vh_k.shape[1])
            mask = S_k >= torch.tensor(rcond, dtype=S_k.dtype) * S_k[0] * rcond_factor
            safe_idx = mask.sum()
            U_tmp = U_tmp[:, :safe_idx]
            S_k = S_k[:safe_idx]
            Vh_k = Vh_k[:safe_idx].contiguous()

            UTB_k = -U_tmp[-K_gam_n:, :].T.contiguous()
            BTUUTB_k = UTB_k.T @ UTB_k

            if keep_heavy:
                B_k = zeros(K_tmp.shape[0], K_gam_n)
                B_k[K_tmp.shape[0] - K_gam_n:, :] = -eye(K_gam_n)
            else:
                del K_tmp

            for i in sub_indices:
                idx, jdx, b_type = sub_meta[i]
                A_idcs_list[i] = A_idcs_k
                x_gam_list[i] = x_gam[b_type]
                S_list[i] = S_k
                Vh_list[i] = Vh_k
                UTB_list[i] = UTB_k
                BTUUTB_list[i] = BTUUTB_k

                subdomain_T = lambda x, ix=idx, jx=jdx: (x + torch.tensor([ix, jx])) / N
                f_tmp = self.get_f(
                    subdomain_T, x_int, x_bou[b_type], eps_int, eps_flux, N, K_gam_n, i
                )
                if keep_heavy:
                    K_list[i] = K_tmp
                    B_list[i] = B_k
                    U_list[i] = U_tmp
                    f_or_UTf_list[i] = f_tmp
                else:
                    f_or_UTf_list[i] = U_tmp.T @ f_tmp
                    del f_tmp

            if not keep_heavy:
                del U_tmp

            mid_time_end = time.time()
            per_sub_time = (mid_time_end - mid_time_start) / len(sub_indices)
            if per_sub_time > loc_times[1]:
                loc_times[1] = per_sub_time

        return LocalProb(
            K_list, B_list, A_idcs_list, x_gam_list,
            U_list, S_list, Vh_list,
            UTB_list, BTUUTB_list, None,
            None, 0,
            f_or_UTf_list, keys_list
        ), loc_times

    def make_apply_mat(
        self, BTUUTB: list[Tensor], mu_idcs: list[Tensor]
    ):
        def apply_mat(x: Tensor) -> Tensor:
            x_new = zeros(x.shape)
            for i in range(len(BTUUTB)):
                x_idcs = mu_idcs[i]
                rbx = x[x_idcs]
                rbx = rbx - BTUUTB[i] @ rbx
                x_new[x_idcs] += rbx
            return x_new
        return apply_mat
    
    def grid_communication(
            self, x_gam: list[list[Interface]], message: list[dict[int, Tensor]], postbox: list[dict[int, Tensor]]
        ):
        for rank in range(len(x_gam)):
            for intfc in x_gam[rank]:
                postbox[rank + intfc.rank][-intfc.rank][...] = message[rank][intfc.rank]
        return

    def A_comms(
            self, x_gam: list[list[Interface]], A: list[Tensor], A_idcs: list[list[tuple[int, int]]]
        ):
        A_recv = [zeros(A_i.shape) for A_i in A] # safer
        message = [None] * len(x_gam)
        postbox = [None] * len(x_gam)
        for idx in range(len(x_gam)):
            message[idx] = {intfc.rank: A[idx][i:j] for intfc, (i, j) in zip(x_gam[idx], A_idcs[idx])}
            postbox[idx] = {intfc.rank: A_recv[idx][i:j] for intfc, (i, j) in zip(x_gam[idx], A_idcs[idx])}
        
        self.grid_communication(x_gam, message, postbox)
        return [A_i + A_recv_i for A_i, A_recv_i in zip(A, A_recv)]

    def make_apply_mat_nond(
            self, BTUUTB: list[Tensor], x_gam: list[list[Interface]], A_idcs: list[list[tuple[int, int]]]
        ):
        def apply_mat(x: list[Tensor]) -> list[Tensor]:
            rax = [x_i - BTUUTB_i @ x_i for BTUUTB_i, x_i in zip(BTUUTB, x)]
            return self.A_comms(x_gam, rax, A_idcs)
        return apply_mat
    
    def get_inv_mult(self, B: list[Tensor]):
        return [ones(B_i.shape[1])*.5 for B_i in B]

    def get_Z(
            self, mesh: Mesh
        ):
        N = mesh.N
        x_gam = mesh.x_gam
        all_corners = ['ul', 'ur', 'dl', 'dr'] # the order is important for Z_col_idcs
        start_edge = {'u': 'l', 'r': 'u', 'd': 'l', 'l': 'u'}
        end_edge = {'u': 'r', 'r': 'd', 'd': 'r', 'l': 'd'}
        Z = {}
        Z_col_idcs = {}
        Z_cdx = {}
        C = {}
        
        for key in x_gam.keys():
            corners = []
            for corner in all_corners:
                if not set(key) & set(corner):
                    corners.append(corner)

            C[key] = corners
            Z[key] = zeros(2*sum([intfc.x.shape[0] for intfc in x_gam[key]]), len(corners))
            Z_cdx[key] = {}
            cdx = 0
            
            for corner in corners:
                idx = 0
                for intfc in x_gam[key]:
                    if intfc.tag in corner:
                        n = intfc.x.shape[0] + (end_edge[intfc.tag] in key) + (start_edge[intfc.tag] in key)
                        component = linspace(1, 0, n)[:intfc.x.shape[0]]
                        component = component if start_edge[intfc.tag] in corner else component.flip(0)
                        Z[key][idx:idx + intfc.x.shape[0], cdx] = component
                    
                    idx += 2*intfc.x.shape[0]

                Z_cdx[key][corner] = [cdx]
                cdx += 1

            Z_col_idcs[key] = []
            for intfc in x_gam[key]:
                Z_col_idcs[key].append([])
                for corner in corners:
                    if intfc.tag in corner:
                        Z_col_idcs[key][-1].extend(Z_cdx[key][corner])

        size = N * N
        Z_list = [None] * size
        Z_idcs = [None] * size
        Z_col_idcs_list = [None] * size
        Z_cdx_list = [None] * size
        corner_lambdas = {
            'ul' : lambda i, j: (i-1)*(N-1) + (j-1),
            'ur' : lambda i, j: (i-1)*(N-1) + j,
            'dl' : lambda i, j: i*(N-1) + (j-1),
            'dr' : lambda i, j: i*(N-1) + j,
        }
        
        for i in range(size):
            idx, jdx = i // N, i % N
            bou_type = ('u' if idx == 0 else '') + ('r' if jdx == N-1 else '') + \
                ('d' if idx == N-1 else '') + ('l' if jdx == 0 else '')
            Z_list[i] = Z[bou_type]
            Z_idcs[i] = torch.tensor(
                [corner_lambdas[corner](idx, jdx) for corner in C[bou_type]],
                dtype=torch.long
            )
            Z_col_idcs_list[i] = Z_col_idcs[bou_type]
            Z_cdx_list[i] = Z_cdx[bou_type]

        return (Z_list, Z_idcs), (N-1)**2, (Z_col_idcs_list, Z_cdx_list)
    
    def Z_comms(
            self, x_gam: list[list[Interface]], rbx: list[Tensor],
            row_idcs: list[list[tuple[int, int]]], col_idcs: list[list[list[int]]]
        ) -> list[Tensor]:
        message = [None] * len(x_gam)
        postbox = [None] * len(x_gam)
        rax = [None] * len(x_gam)
        
        for idx in range(len(x_gam)):
            message[idx] = {intfc.rank: rbx[idx][i:j, ks] for intfc, (i, j), ks in zip(x_gam[idx], row_idcs[idx], col_idcs[idx])}
            postbox[idx] = {intfc.rank: empty(j-i, len(ks)) for intfc, (i, j), ks in zip(x_gam[idx], row_idcs[idx], col_idcs[idx])}
            rax[idx] = rbx[idx].clone()

        self.grid_communication(x_gam, message, postbox)
        
        for idx in range(len(x_gam)):
            for intfc, (i, j), ks in zip(x_gam[idx], row_idcs[idx], col_idcs[idx]):
                rax[idx][i:j, ks] += postbox[idx][intfc.rank]

        return rax
    
    ## FD3-geo; modified coarse space from DDELM
    @torch.no_grad()
    def ykdd_defl(
            self, grid: Grid, theta_list, *,
            lin_solver='cg', tol=1e-9, atol=0, maxiter=None, eps_int=1, eps_flux=10,
            rcond_factor=0, keep_heavy=False
        ):
        """
        ### FD3-geo (geometric from DDELM) method implementation ###
        ----------
        -- grid: Grid class; [N, n, n_1d];
            - N: sqrt number of subdomains; total number of subdomains is N*N
            - n: number of grid points across one axis per subdomain
            - n_1d: number of grid points across one axis per subdomain for boundary and 
                interface; usually the same as n
        -- theta_list: list for the hidden layer parameters
        ----------
        - lin_solver: solver for large linear system; ["cg", "cg_cond", "cg_proj", "gmres"];
                    default: "cg" but using "cg_cond" is recommended
        - tol: relative tolerance for CG; default 1e-9
        - atol: absolute tolerance for CG; default 0
        - maxiter: maximum iteration for CG; default None but specify number; 
                    recommendation: 100--20000 for problem 
        - eps_int: manually multiply its RECIPROCAL to weight term for rows w.r.t interior elements 
                    to balance the loss; default: 1
        - eps_flux: manually multiply its RECIPROCAL to weight term for rows w.r.t flux elements 
                    to balance the loss; default: 10
        - rcond_factor: rcond factor for SVD; the reciprocal of the condition number in 1-norm; 
                    default: 0
        - keep_heavy: flag for returning more variables to compute errors and residuls for CG iters;
                    default: False (Note: If True; memory and time are inefficient)
        """
        # Time
        setup_time_s, setup_time_p = 0.0, 0.0
        solve_time_s, solve_time_p = 0.0, 0.0
        
        ## Stage 1-2: Generation of local problems (parallel)
        # FD3 alg: 1--2
        t_loc_prob_start = time.time()
        mesh = self.get_mesh(grid)
        loc_prob, loc_times_1 = self.get_local_prob(
            mesh, theta_list, eps_int, eps_flux, rcond_factor, keep_heavy=keep_heavy
        )
        t_loc_prob_end = time.time()
        t_loc_prob = t_loc_prob_end - t_loc_prob_start
        print(f'Stage 1-2: time for generating local problems: '
              f'{t_loc_prob:.3f}s')
        print(f'Detail 1-2: '
              f'pre stage: {loc_times_1[0]:.3f}s | '
              f'parallel max: {loc_times_1[1]:.3f}s')

        ## Stage 2: Computation of local SVDs for additive Schwartz (parallel)
        # FD3 alg: 3--5 + 6
        t_add_schw_start = time.time() 
        K, B, U = loc_prob.K, loc_prob.B, loc_prob.U
        A_idcs, x_gam = loc_prob.A_idcs, loc_prob.x_gam
        S, Vh = loc_prob.S, loc_prob.Vh
        UTB, BTUUTB = loc_prob.UTB, loc_prob.BTUUTB
        f = loc_prob.f
        UTf = [U_i.T @ f_i for U_i, f_i in zip(U, f)] if keep_heavy else f
        keys = loc_prob.keys
        del loc_prob

        As_eig, loc_times_2 = self.get_additive_Schwarz(keys, x_gam, A_idcs, BTUUTB)
        t_add_schw_end = time.time()
        setup_time_s += t_add_schw_end - t_add_schw_start
        setup_time_p += sum(loc_times_2)
        print(f'Stage 2: time for local SVDs for additive Schwarz: '
              f'{t_add_schw_end - t_add_schw_start:.3f}s')
        print(f'Detail 2: '
              f'pre stage: {loc_times_2[0]:.3f}s | '
              f'parallel max: {loc_times_2[1]:.3f}s')
        
        ## Stage 3: Assemble geometric coarse space in DDELM
        # FD3 alg: corresponds to 6--10  
        t_cor_assm_start = time.time()   
        (Z, Z_idcs), Z_glob_size, (Z_col_idcs, Z_cdx) = self.get_Z(mesh)
       
        def apply_Z(x: Tensor) -> list[Tensor]:
            return [Z_i @ x[Z_idcs_i] for Z_i, Z_idcs_i in zip(Z, Z_idcs)]

        is_stokes = hasattr(self, 'nu')
        inv_mult = [
            torch.cat([ones(BTUUTB_i.shape[0] - 1) * 0.5, ones(1)]) if is_stokes
            else ones(BTUUTB_i.shape[0]) * 0.5 for BTUUTB_i in BTUUTB
        ]
        ZT_inv_mult = [Z_i.T*inv_mult_i for Z_i, inv_mult_i in zip(Z, inv_mult)]

        def ZT(x: list[Tensor]) -> Tensor:
            x_new = zeros(Z_glob_size, *x[0].shape[1:])
            for i in range(len(Z)):
                rbx = ZT_inv_mult[i] @ x[i]
                x_new[Z_idcs[i]] += rbx
            return x_new
        
        def get_ZBPBZ():
            BPBZ = self.Z_comms(
                x_gam,
                [Z_i - BTUUTB_i @ Z_i for Z_i, BTUUTB_i in zip(Z, BTUUTB)],
                A_idcs, Z_col_idcs
            )
            x_new = zeros(Z_glob_size, Z_glob_size)
            for idx in range(len(Z)):
                for intfc, (i, j) in zip(x_gam[idx], A_idcs[idx]):
                    for corner in Z_cdx[idx]:
                        if intfc.tag in corner:
                            BPBZ[idx][i:j, Z_cdx[idx][corner]] *= .5
                
                rbx = Z[idx].T @ BPBZ[idx]
                BPBZ[idx] = None
                prim_mat_idcs = torch.cartesian_prod(Z_idcs[idx], Z_idcs[idx])
                x_new[prim_mat_idcs[:, 0], prim_mat_idcs[:, 1]] += rbx.reshape(-1)
            
            if is_stokes:
                pressure_idcs = torch.stack([Z_idcs_i[-1] for Z_idcs_i in Z_idcs])
                prim_mat_idcs = torch.cartesian_prod(pressure_idcs, pressure_idcs)
                x_new[prim_mat_idcs[:, 0], prim_mat_idcs[:, 1]] += 1.0 / len(Z)
            
            return x_new

        ZBPBZ = get_ZBPBZ()
        del Z_col_idcs, Z_cdx
        
        t_cor_assm_end = time.time()
        setup_time_s += t_cor_assm_end - t_cor_assm_start
        setup_time_p += t_cor_assm_end - t_cor_assm_start
        print(f'Stage 3: time for assembling the coarse problem in DDELM: '
              f'{t_cor_assm_end - t_cor_assm_start:.3f}s')
        
        ## Stage 4: Solve the coarse problem by Cholesky
        # FD3 alg: 10(continued) 
        t_cor_chol_start = time.time()        
        ZBPBZ_cho, _ = torch.linalg.cholesky_ex(ZBPBZ)
        coarse_sz = ZBPBZ.shape[0]
        del ZBPBZ, get_ZBPBZ
        t_cor_chol_end = time.time()
        setup_time_s += t_cor_chol_end - t_cor_chol_start
        setup_time_p += t_cor_chol_end - t_cor_chol_start
        print(f'Stage 4: time for solving the coarse problem by Cholesky: '
              f'{t_cor_chol_end - t_cor_chol_start:.3f}s | '
              f'coarse size: {coarse_sz}')
        
        ## Stage 5-1: Prepare CG
        # FD3 alg: 11
        t_pre_cg_start = time.time()
        apply_mat = self.make_apply_mat_nond(BTUUTB, x_gam, A_idcs)
        
        def prim_prob_solve(b: Tensor):
            return torch.cholesky_solve(b.reshape(Z_glob_size, -1), ZBPBZ_cho).reshape(b.shape)
        
        def defl_proj(x: Tensor) -> Tensor:
            rax = apply_Z(prim_prob_solve(ZT(x)))
            return [x_i - rax_i for x_i, rax_i in zip(x, apply_mat(rax))]
        
        def defl_projT(x: list[Tensor]) -> list[Tensor]:
            rax = prim_prob_solve(ZT(apply_mat(x)))
            return [x_i - Z_i @ rax[Z_idcs_i] for x_i, Z_i, Z_idcs_i in zip(x, Z, Z_idcs)]
        
        def defl_proj_apply_mat(x: Tensor) -> Tensor:
            return defl_proj(apply_mat(x))
        
        def one_level(x: list[Tensor]) -> list[Tensor]:
            rax = [torch.cholesky_solve(x_i.reshape(x_i.shape[0], 1), As_cho_i).reshape(-1) for As_cho_i, x_i in zip(As_eig, x)]
            return self.A_comms(x_gam, rax, A_idcs)

        rhs = [-UTB_i.T @ UTf_i for UTB_i, UTf_i in zip(UTB, UTf)]
        rhs = self.A_comms(x_gam, rhs, A_idcs)
        
        t_pre_cg_end = time.time()
        setup_time_s += t_pre_cg_end - t_pre_cg_start
        setup_time_p += t_pre_cg_end - t_pre_cg_start
        print(f'Stage 5-1: time for preparing CG: '
              f'{t_pre_cg_end - t_pre_cg_start:.3f}s')

        ## Stage 5-2: Main CG
        # FD3 alg: 11(continued)
        t_cg_start = time.time()
        mu, info, cg_hist = cg_nondistributed(
            inv_mult,
            defl_proj_apply_mat, defl_proj(rhs),
            M=one_level,
            tol=tol, atol=atol, maxiter=maxiter,
            keep_heavy=keep_heavy
        )
        t_cg_end = time.time()
        solve_time_s += t_cg_end - t_cg_start
        solve_time_p += t_cg_end - t_cg_start
        print(f'Stage 5-2: total time for Main CG: '
              f'{t_cg_end - t_cg_start:.3f}s')
        
        ## Stage 6: Computation of solution (parallel)
        # FD3 alg: 12--13
        t_sol_start = time.time()
        loc_times_6 = [0.0, 0.0, 0.0, 0.0, 0.0]
        
        t_61_start = time.time()
        if not keep_heavy:
            del As_eig, one_level, defl_proj_apply_mat, defl_proj, inv_mult
        mu_rhs = ZT(rhs) 
        t_61_end = time.time()
        loc_times_6[0] = t_61_end - t_61_start
        
        t_62_start = time.time()
        mu_rhs_ = prim_prob_solve(mu_rhs) 
        if not keep_heavy:
            del rhs, mu_rhs
        t_62_end = time.time()
        loc_times_6[1] = t_62_end - t_62_start     
        
        mu_rhs__ = [] 
        for Z_i, Z_idcs_i in zip(Z, Z_idcs):
            mid_time_start = time.time()
            mu_rhs__.append(Z_i @ mu_rhs_[Z_idcs_i])
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times_6[2]: 
                loc_times_6[2] = mid_time_end - mid_time_start
        
        if not keep_heavy:
            del mu_rhs_

        mu_ = [] 
        for PTmu_i, mu_rhs_i in zip(defl_projT(mu), mu_rhs__):
            mid_time_start = time.time()
            mu_.append(PTmu_i + mu_rhs_i)
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times_6[3]: 
                loc_times_6[3] = mid_time_end - mid_time_start
        
        if not keep_heavy:
            del mu, mu_rhs__, ZBPBZ_cho, Z, Z_idcs, ZT_inv_mult
            del prim_prob_solve, defl_projT, apply_mat, BTUUTB
        
        a = [] 
        for i in range(len(Vh)):
            mid_time_start = time.time()
            a.append(Vh[i].T @ (torch.einsum('i, i...->i...', 1/S[i], UTf[i] - UTB[i] @ mu_[i])))
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times_6[4]: 
                loc_times_6[4] = mid_time_end - mid_time_start

        t_sol_end = time.time()
        
        curr_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        solve_time_s += t_sol_end - t_sol_start
        solve_time_p += sum(loc_times_6)
        cg_hist["wct"] = (t_loc_prob, setup_time_s, setup_time_p, solve_time_s, solve_time_p)
        print(f'Stage 6: time for computing the solution: '
              f'{t_sol_end - t_sol_start:.3f}s')
        print(f'Detail 6: '
              f'6-1 (serial): {loc_times_6[0]:.3f}s | '
              f'6-2 (serial): {loc_times_6[1]:.3f}s | '
              f'6-3 (parallel max): {loc_times_6[2]:.3f}s | '
              f'6-4 (parallel max): {loc_times_6[3]:.3f}s | '
              f'6-5 (parallel max): {loc_times_6[4]:.3f}s'
            )
        print(f'Setup time: (serial|parallel): {setup_time_s:.3f}s | {setup_time_p:.3f}s')   
        print(f'Solve time: (serial|parallel): {solve_time_s:.3f}s | {solve_time_p:.3f}s')
        print(f'Memory Peak: {curr_mem:.3f}GiB')
        
        if keep_heavy:
            Q_list = [eye(U_i.size(0)) - U_i @ U_i.T for U_i in U]
            resmats = {
                "K": K,
                "B": B,
                "Q": Q_list,
                "f": f,
                "a": a,
                "mu": mu_,
                "M": one_level,
                "d_defl": defl_proj(rhs),
                "rhs": rhs,
                "x_gam": x_gam,
                "A_idcs": A_idcs,
                "inv_mult": inv_mult,
            }
            mus = cg_hist["xs"]
            mus_ = [
                [PTmu_i + mu_rhs_i for PTmu_i, mu_rhs_i in zip(defl_projT(mu_k), mu_rhs__)]
                for mu_k in mus
            ]
            a_hist = [
                [
                    Vh[i].T @ (torch.einsum('i, i...->i...', 1/S[i], UTf[i] - UTB[i] @ mu_k[i]))
                    for i in range(len(Vh))
                ]
                for mu_k in mus_
            ]
            return a, info, cg_hist, mus_, a_hist, resmats
        
        return a, info, cg_hist

    def get_Z_geneo(
            self, x_gam: list[list[Interface]], A_idcs: list[list[tuple[int, int]]],
            L: list[Tensor], Q: list[Tensor], tau: float, geneo_max: int=None, geneo_rb: bool=True
        ):
        size = len(L)
        rank_to_intfc = [{intfc.rank: (i, intfc) for (i, intfc) in enumerate(intfcs)} for intfcs in x_gam]

        Z_idx = 0
        Z_list = [[] for _ in range(size)]
        Z_idcs = [[] for _ in range(size)]
        Z_col_idcs_list_ = [[0, {intfc.rank: [] for intfc in intfcs}] for intfcs in x_gam]
        Z_self_idcs_list_ = [None] * size

        def add_Z(idx: int, q: Tensor):
            tau_idx = q.shape[1]
            Z_list[idx].append(q)
            global_idcs = torch.arange(tau_idx, dtype=torch.long) + Z_idx
            Z_idcs[idx].append(global_idcs)

            Z_col_idx = Z_col_idcs_list_[idx][0]
            Z_col_idcs_list_[idx][0] += tau_idx
            col_idcs = torch.arange(tau_idx, dtype=torch.long) + Z_col_idx

            Z_self_idcs_list_[idx] = (Z_idx, Z_idx + tau_idx), (Z_col_idx, Z_col_idx + tau_idx)
            for intfc_no, intfc in enumerate(x_gam[idx]):
                rank = intfc.rank
                Z_col_idcs_list_[idx][1][rank].append(col_idcs)

                idx_n = idx + rank
                intfc_n_no, intfc_n = rank_to_intfc[idx_n][-rank]
                q_n = zeros(Q[idx_n].shape[0], tau_idx)
                q_n[A_idcs[idx_n][intfc_n_no][0]:A_idcs[idx_n][intfc_n_no][1]] = q[A_idcs[idx][intfc_no][0]:A_idcs[idx][intfc_no][1]]

                Z_list[idx_n].append(q_n)
                Z_idcs[idx_n].append(global_idcs)

                Z_col_idx_n = Z_col_idcs_list_[idx_n][0]
                Z_col_idcs_list_[idx_n][0] += tau_idx
                col_idcs_n = torch.arange(tau_idx, dtype=torch.long) + Z_col_idx_n
                Z_col_idcs_list_[idx_n][1][ -rank].append(col_idcs_n)

            return Z_idx + tau_idx
        
        for i in range(size):
            mask = L[i] <= tau
            tau_idx = mask.sum() if geneo_max is None else min(mask.sum(), geneo_max)
            q = Q[i][:, :tau_idx]
            Z_idx = add_Z(i, q)

        Z_col_idcs_list = [[None] * len(x_gam_i) for x_gam_i in x_gam]
        Z_self_idcs_list = [None] * size
        for i in range(size):
            Z_list[i] = torch.cat(Z_list[i], dim=1)
            Z_idcs[i] = torch.cat(Z_idcs[i])
            for rank in Z_col_idcs_list_[i][1]:
                Z_col_idcs_list[i][rank_to_intfc[i][rank][0]] = torch.cat(Z_col_idcs_list_[i][1][rank])

            (glob_i, glob_j), (col_i, col_j) = Z_self_idcs_list_[i]
            global_mask = torch.logical_or(Z_idcs[i] < glob_i, Z_idcs[i] >= glob_j)
            col = Z_list[i].shape[1]
            Z_self_idcs_list[i] = (
                Z_idcs[i][global_mask],
                torch.cat((torch.arange(col_i), torch.arange(col_j, col))),
                Z_idcs[i][torch.logical_not(global_mask)],
                torch.arange(col_i, col_j)
            )

        return (Z_list, Z_idcs), Z_idx, (Z_col_idcs_list, Z_self_idcs_list)
    
    def function_on_list(
            self, keys: list[tuple[str, int]], func: Callable,
            return_dimension: int = 1, idcs: list[int] = None
        ):
        from_keys = {}
        to_list = [[None] * len(keys) for _ in range(return_dimension)]

        idcs = idcs if idcs is not None else range(len(keys))

        for i, idx in enumerate(idcs):
            if keys[i] not in from_keys:
                from_keys[keys[i]] = func(idx)

            for j in range(return_dimension):
                to_list[j][i] = from_keys[keys[i]][j] if return_dimension > 1 else from_keys[keys[i]]

        return to_list if return_dimension > 1 else to_list[0]
    
    def get_additive_Schwarz(
            self, keys: list[tuple[str, int]],
            x_gam: list[list[Interface]], A_idcs: list[list[tuple[int, int]]],
            BTUUTB: list[Tensor]
        ):
        loc_times = [0.0, 0.0]
        pre_time_start = time.time()
        
        Z_col_idcs = [[] for _ in range(len(x_gam))]
        for i in range(len(x_gam)):
            col_idx = 0
            for intfc in x_gam[i]:
                Z_col_idcs[i].append(torch.arange(2*intfc.x.shape[0]) + col_idx)
                col_idx += 2*intfc.x.shape[0]

        As = self.Z_comms(
            x_gam,
            [eye(BTUUTB_i.shape[0]) - BTUUTB_i for BTUUTB_i in BTUUTB],
            A_idcs, Z_col_idcs
        )
        As_eig_ = {}
        As_eig = [None] * len(As)
        
        pre_time_end = time.time()
        loc_times[0] = pre_time_end - pre_time_start
        
        for i, key in enumerate(keys):
            mid_time_start = time.time()
            
            if key not in As_eig_:
                cho, _ = torch.linalg.cholesky_ex(As[i])
                As_eig_[key] = cho
                As_eig[i] = cho
            else:
                As_eig[i] = As_eig_[key]
            As[i] = None
                
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times[1]: 
                loc_times[1] = mid_time_end - mid_time_start

        del As, As_eig_, Z_col_idcs
        return As_eig, loc_times

    ## Main code section for FD3
    @torch.no_grad()
    def ykdd_defl_geneo(
            self, grid: Grid, theta_list, *,
            lin_solver='cg', tol=1e-9, atol=0, maxiter=None, eps_int=1, eps_flux=10,
            rcond_factor=0, tau=1e-12, geneo_max=None, geneo_rb=True, keep_heavy=False
        ):
        """
        ### FD3 method implementation with Red-Black(full) and Red(half) only ###
        ----------
        -- grid: Grid class; [N, n, n_1d];
            - N: sqrt number of subdomains; total number of subdomains is N*N
            - n: number of grid points across one axis per subdomain
            - n_1d: number of grid points across one axis per subdomain for boundary and 
                interface; usually the same as n
        -- theta_list: list for the hidden layer parameters
        ----------
        - lin_solver: solver for large linear system; ["cg", "cg_cond", "cg_proj", "gmres"];
                    default: "cg" but using "cg_cond" is recommended
        - tol: relative tolerance for CG; default 1e-9
        - atol: absolute tolerance for CG; default 0
        - maxiter: maximum iteration for CG; default None but specify number; 
                    recommendation: 100--20000 for problem 
        - eps_int: manually multiply its RECIPROCAL to weight term for rows w.r.t interior elements 
                    to balance the loss; default: 1
        - eps_flux: manually multiply its RECIPROCAL to weight term for rows w.r.t flux elements 
                    to balance the loss; default: 10
        - rcond_factor: rcond factor for SVD; the reciprocal of the condition number in 1-norm; 
                    default: 0
        - tau: RECIPROCAL of tau parameter for GenEO; default: 1e-12
        - geneo_max: maximum number of GenEO vectors per each interface; default: None
        - geneo_rb: red-only FD3 (called "--geneo_rb") or full FD3 (omitted "--geneo_rb"); 
        - keep_heavy: flag for returning more variables to compute errors and residuls for CG iters;
                    default: False (Note: If True; memory and time are inefficient)
        """
        # Time
        setup_time_s, setup_time_p = 0.0, 0.0
        solve_time_s, solve_time_p = 0.0, 0.0
        
        ## Stage 1-2: Generation of local problems (parallel)
        # FD3 alg: 1--2
        t_loc_prob_start = time.time()
        mesh = self.get_mesh(grid)
        loc_prob, loc_times_1 = self.get_local_prob(
            mesh, theta_list, eps_int, eps_flux, rcond_factor, keep_heavy=keep_heavy
        )
        t_loc_prob_end = time.time()
        t_loc_prob = t_loc_prob_end - t_loc_prob_start
        print(f'Stage 1-2: time for generating local problems: '
              f'{t_loc_prob:.3f}s')
        print(f'Detail 1-2: '
              f'pre stage: {loc_times_1[0]:.3f}s | '
              f'parallel max: {loc_times_1[1]:.3f}s')

        ## Stage 2: Computation of local SVDs for additive Schwartz (parallel)
        # FD3 alg: 3--5 
        t_add_schw_start = time.time()
        K, B, U = loc_prob.K, loc_prob.B, loc_prob.U
        A_idcs, x_gam = loc_prob.A_idcs, loc_prob.x_gam
        S, Vh = loc_prob.S, loc_prob.Vh
        UTB, BTUUTB = loc_prob.UTB, loc_prob.BTUUTB
        f = loc_prob.f
        UTf = [U_i.T @ f_i for U_i, f_i in zip(U, f)] if keep_heavy else f
        keys = loc_prob.keys
        del loc_prob

        As_eig, loc_times_2 = self.get_additive_Schwarz(keys, x_gam, A_idcs, BTUUTB) 
        t_add_schw_end = time.time()
        setup_time_s += t_add_schw_end - t_add_schw_start
        setup_time_p += sum(loc_times_2)
        print(f'Stage 2: time for local SVDs for additive Schwarz: '
              f'{t_add_schw_end - t_add_schw_start:.3f}s')
        print(f'Detail 2: '
              f'pre stage: {loc_times_2[0]:.3f}s | '
              f'parallel max: {loc_times_2[1]:.3f}s')
        
        ## Stage 3: Solve the generalized eigenvalue problems (parallel)
        # FD3 alg: 6 + 7--8
        t_gen_eig_start = time.time()
        loc_times_3 = [0.0, 0.0, 0.0]
        pre_time_start = time.time()    
                
        is_stokes = hasattr(self, 'nu')
        n_sub = len(BTUUTB)
        inv_mult = [
            torch.cat([ones(BTUUTB_i.shape[0] - 1) * 0.5, ones(1)]) if is_stokes
            else ones(BTUUTB_i.shape[0]) * 0.5 for BTUUTB_i in BTUUTB
        ]      
          
        def get_geneo(i: int):
            mid_time_start = time.time()
            
            n_g = BTUUTB[i].shape[0]
            BPB = eye(n_g, dtype=torch.float64) - BTUUTB[i]
            M = (BPB/inv_mult[i])/inv_mult[i].reshape(-1, 1)
            del BPB
            l = As_eig[i]
            Li_M = torch.linalg.solve_triangular(l, M, upper=False)
            del M
            Li_M_LTi = torch.linalg.solve_triangular(l.T, Li_M, upper=True, left=False)
            del Li_M
            Li_M_LTi = (Li_M_LTi + Li_M_LTi.T)*.5
            L, Q = torch.linalg.eigh(Li_M_LTi)
            del Li_M_LTi
            Q = torch.linalg.solve_triangular(l.T, Q, upper=True)
            
            mid_time_end = time.time()
            t_elasped = mid_time_end - mid_time_start
            
            return L, Q, t_elasped
                
        if geneo_rb:
            if mesh.N % 2 == 0:
                geneo_idcs = torch.arange(len(keys)//2).reshape(mesh.N, mesh.N//2)*2
                geneo_idcs[1::2] += 1
                geneo_idcs = geneo_idcs.flatten()
                geneo_keys = [keys[idx] for idx in geneo_idcs]
            else:
                geneo_idcs = torch.arange(len(keys)//2+1)*2
                geneo_keys = keys[::2]
        else:
            geneo_idcs = None
            geneo_keys = keys
            
        pre_time_end = time.time()
        loc_times_3[0] = pre_time_end - pre_time_start  

        L, Q, pre_loc_times_3 = self.function_on_list(geneo_keys, get_geneo, return_dimension=2+1, idcs=geneo_idcs)
        loc_times_3[1] = max(pre_loc_times_3)  

        post_time_start = time.time()
        
        if geneo_rb:
            L_, Q_ = [None] * len(keys), [None] * len(keys)
            for i in range(len(keys)):
                L_[i] = empty(0)
                Q_[i] = empty(BTUUTB[i].shape[0], 0)
            for idx_pos, sub_i in enumerate(geneo_idcs):
                L_[sub_i] = L[idx_pos]
                Q_[sub_i] = Q[idx_pos]
            L, Q = L_, Q_
            del L_, Q_
            
        if is_stokes:
            for i in range(len(keys)):
                L[i] = torch.cat([zeros(1), L[i]])
                q = zeros(BTUUTB[i].shape[0], 1)
                q[-1, 0] = 1.0
                Q[i][-1] = 0
                Q[i] = torch.cat([q, Q[i]], dim=1)
            
        post_time_end = time.time()
        loc_times_3[2] = post_time_end - post_time_start  
        t_gen_eig_end = time.time()
        setup_time_s += t_gen_eig_end - t_gen_eig_start
        setup_time_p += sum(loc_times_3)
        print(f'Stage 3: time for solving generalized eigvalue problems: '
              f'{t_gen_eig_end - t_gen_eig_start:.3f}s')
        print(f'Detail 3: '
              f'pre stage: {loc_times_3[0]:.3f}s | '
              f'parallel max: {loc_times_3[1]:.3f}s | '
              f'post stage: {loc_times_3[2]:.3f}s')

        ## Stage 4-1: Assemble the coarse problem
        # FD3 alg: 9 + 10 
        t_cor_assm_start = time.time()
        (Z, Z_idcs), Z_glob_size, (Z_col_idcs, Z_self_idcs) = self.get_Z_geneo(
            x_gam, A_idcs, L, Q, tau, geneo_max, geneo_rb
        )
        del L, Q, get_geneo
        
        def apply_Z(x: Tensor) -> list[Tensor]:
            return [Z_i @ x[Z_idcs_i] for Z_i, Z_idcs_i in zip(Z, Z_idcs)]

        ZT_inv_mult = [Z_i.T * inv_mult_i for Z_i, inv_mult_i in zip(Z, inv_mult)]

        def ZT(x: list[Tensor]) -> Tensor:
            x_new = zeros(Z_glob_size, *x[0].shape[1:])
            for i in range(len(Z)):
                rbx = ZT_inv_mult[i] @ x[i]
                x_new[Z_idcs[i]] += rbx
            return x_new
        
        def get_ZBPBZ():
            BPBZ = self.Z_comms(
                x_gam,
                [Z_i - BTUUTB_i @ Z_i for Z_i, BTUUTB_i in zip(Z, BTUUTB)],
                A_idcs, Z_col_idcs
            )
            x_new = zeros(Z_glob_size, Z_glob_size)
            for idx in range(len(Z)):
                s0, s1, s2, s3 = Z_self_idcs[idx]
                rbx = Z[idx].T @ BPBZ[idx][:, s1]
                prim_mat_idcs = torch.cartesian_prod(Z_idcs[idx], s0)
                x_new[prim_mat_idcs[:, 0], prim_mat_idcs[:, 1]] += rbx.reshape(-1)
                if is_stokes:
                    rbx = Z[idx].T[s3, -1:] @ BPBZ[idx][-1:, s3]
                    prim_mat_idcs = torch.cartesian_prod(s2, s2)
                    x_new[prim_mat_idcs[:, 0], prim_mat_idcs[:, 1]] += rbx.reshape(-1)
                BPBZ[idx] = None
            
            if is_stokes:
                pressure_idcs = torch.stack([s2[0] for (_, _, s2, _) in Z_self_idcs])
                prim_mat_idcs = torch.cartesian_prod(pressure_idcs, pressure_idcs)
                x_new[prim_mat_idcs[:, 0], prim_mat_idcs[:, 1]] += 1/len(Z)
            
            del BPBZ
            return x_new

        ZBPBZ = get_ZBPBZ()
        del Z_col_idcs, Z_self_idcs
        
        t_cor_assm_end = time.time()
        setup_time_s += t_cor_assm_end - t_cor_assm_start
        setup_time_p += t_cor_assm_end - t_cor_assm_start
        print(f'Stage 4-1: time for assembling the coarse problem: '
              f'{t_cor_assm_end - t_cor_assm_start:.3f}s')
        
        ## Stage 4-2: Solve the coarse problem by Cholesky
        # FD3 alg: 10(continued) 
        t_cor_chol_start = time.time()
        ZBPBZ_cho, chol_info = torch.linalg.cholesky_ex(ZBPBZ)
        coarse_sz = ZBPBZ.shape[0]
        del ZBPBZ, get_ZBPBZ
        t_cor_chol_end = time.time()
        setup_time_s += t_cor_chol_end - t_cor_chol_start
        setup_time_p += t_cor_chol_end - t_cor_chol_start
        print(f'Stage 4-2: time for solving the coarse problem by Cholesky: '
              f'{t_cor_chol_end - t_cor_chol_start:.3f}s | '
              f'coarse size: {coarse_sz}')
        
        ## Stage 5-1: Prepare CG
        # FD3 alg: 11
        t_pre_cg_start = time.time()
        
        apply_mat = self.make_apply_mat_nond(BTUUTB, x_gam, A_idcs)

        def prim_prob_solve(b: Tensor):
            b_reshape = b.reshape(Z_glob_size, 1) if len(b.shape) == 1 else b
            return torch.cholesky_solve(b_reshape, ZBPBZ_cho).reshape(b.shape)
        
        def defl_proj(x: Tensor) -> Tensor:
            rax = apply_Z(prim_prob_solve(ZT(x)))
            return [x_i - rax_i for x_i, rax_i in zip(x, apply_mat(rax))]
        
        def defl_projT(x: list[Tensor]) -> list[Tensor]:
            rax = prim_prob_solve(ZT(apply_mat(x)))
            return [x_i - Z_i @ rax[Z_idcs_i] for x_i, Z_i, Z_idcs_i in zip(x, Z, Z_idcs)]
        
        def defl_proj_apply_mat(x: Tensor) -> Tensor:
            return defl_proj(apply_mat(x))
        
        def one_level(x: list[Tensor]) -> list[Tensor]:
            rax = [torch.cholesky_solve(x_i.reshape(x_i.shape[0], 1), As_cho_i).reshape(-1) for As_cho_i, x_i in zip(As_eig, x)]
            return self.A_comms(x_gam, rax, A_idcs)

        rhs = [-UTB_i.T @ UTf_i for UTB_i, UTf_i in zip(UTB, UTf)]
        rhs = self.A_comms(x_gam, rhs, A_idcs)
        
        t_pre_cg_end = time.time()
        setup_time_s += t_pre_cg_end - t_pre_cg_start
        setup_time_p += t_pre_cg_end - t_pre_cg_start
        print(f'Stage 5-1: time for preparing CG: '
              f'{t_pre_cg_end - t_pre_cg_start:.3f}s')

        ## Stage 5-2: Main CG
        # FD3 alg: 11(continued)
        t_cg_start = time.time()
        mu, info, cg_hist = cg_nondistributed(
            inv_mult,
            defl_proj_apply_mat, defl_proj(rhs),
            M=one_level,
            tol=tol, atol=atol, maxiter=maxiter,
            keep_heavy=keep_heavy
        )
        t_cg_end = time.time()
        solve_time_s += t_cg_end - t_cg_start
        solve_time_p += t_cg_end - t_cg_start
        print(f'Stage 5-2: total time for Main CG: '
              f'{t_cg_end - t_cg_start:.3f}s')
        
        ## Stage 6: Computation of solution (parallel)
        # FD3 alg: 12--13
        t_sol_start = time.time()
        loc_times_6 = [0.0, 0.0, 0.0, 0.0, 0.0]
        
        t_61_start = time.time()
        if not keep_heavy:
            del As_eig, one_level, defl_proj_apply_mat, defl_proj, inv_mult
        mu_rhs = ZT(rhs) 
        t_61_end = time.time()
        loc_times_6[0] = t_61_end - t_61_start
        
        t_62_start = time.time()
        mu_rhs_ = prim_prob_solve(mu_rhs)
        if not keep_heavy:
            del rhs, mu_rhs
        t_62_end = time.time()
        loc_times_6[1] = t_62_end - t_62_start     
        
        mu_rhs__ = [] 
        for Z_i, Z_idcs_i in zip(Z, Z_idcs):
            mid_time_start = time.time()
            mu_rhs__.append(Z_i @ mu_rhs_[Z_idcs_i])
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times_6[2]: 
                loc_times_6[2] = mid_time_end - mid_time_start

        if not keep_heavy:
            del mu_rhs_

        mu_ = [] 
        for PTmu_i, mu_rhs_i in zip(defl_projT(mu), mu_rhs__):
            mid_time_start = time.time()
            mu_.append(PTmu_i + mu_rhs_i)
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times_6[3]: 
                loc_times_6[3] = mid_time_end - mid_time_start

        if not keep_heavy:
            del mu, mu_rhs__, ZBPBZ_cho, Z, Z_idcs, ZT_inv_mult
            del prim_prob_solve, defl_projT, apply_mat, BTUUTB
            
        a = [] 
        for i in range(len(Vh)):
            mid_time_start = time.time()
            a.append(Vh[i].T @ (torch.einsum('i, i...->i...', 1/S[i], UTf[i] - UTB[i] @ mu_[i])))
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times_6[4]: 
                loc_times_6[4] = mid_time_end - mid_time_start

        t_sol_end = time.time()
        
        curr_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        solve_time_s += t_sol_end - t_sol_start
        solve_time_p += sum(loc_times_6)
        cg_hist["wct"] = (t_loc_prob, setup_time_s, setup_time_p, solve_time_s, solve_time_p)
        print(f'Stage 6: time for computing the solution: '
              f'{t_sol_end - t_sol_start:.3f}s')
        print(f'Detail 6: '
              f'6-1 (serial): {loc_times_6[0]:.3f}s | '
              f'6-2 (serial): {loc_times_6[1]:.3f}s | '
              f'6-3 (parallel max): {loc_times_6[2]:.3f}s | '
              f'6-4 (parallel max): {loc_times_6[3]:.3f}s | '
              f'6-5 (parallel max): {loc_times_6[4]:.3f}s'
            )
        print(f'Setup time: (serial|parallel): {setup_time_s:.3f}s | {setup_time_p:.3f}s')   
        print(f'Solve time: (serial|parallel): {solve_time_s:.3f}s | {solve_time_p:.3f}s')   
        print(f'Memory Peak: {curr_mem:.3f}GiB')

        if keep_heavy:
            Q_list = [eye(U_i.size(0)) - U_i @ U_i.T for U_i in U]
            resmats = {
                "K": K,
                "B": B,
                "Q": Q_list,
                "f": f,
                "a": a,
                "mu": mu_,
                "M": one_level,
                "d_defl": defl_proj(rhs),
                "rhs": rhs,
                "x_gam": x_gam,
                "A_idcs": A_idcs,
                "inv_mult": inv_mult,
            }
            mus = cg_hist["xs"]
            mus_ = [
                [PTmu_i + mu_rhs_i for PTmu_i, mu_rhs_i in zip(defl_projT(mu_k), mu_rhs__)]
                for mu_k in mus
            ]
            a_hist = [
                [
                    Vh[i].T @ (torch.einsum('i, i...->i...', 1/S[i], UTf[i] - UTB[i] @ mu_k[i]))
                    for i in range(len(Vh))
                ]
                for mu_k in mus_
            ]
            return a, info, cg_hist, mus_, a_hist, resmats

        return a, info, cg_hist

    def get_K_xco_ddelm(
            self, mesh: Mesh, bou_type: str,
            x_int: Tensor, x_bou: list[Interface], x_gam: list[Interface],
            theta, eps_int=1, eps_flux=1
        ) -> tuple[Tensor, tuple[int, int, int], list[tuple[int, int]]]:
        N = mesh.N
        K_int = self.Lnet_x(x_int, theta)/eps_int
        K_bou = torch.cat(
            [empty(0, K_int.shape[1])] +
            [self.net_x(intfc.x, theta) for intfc in x_bou]
        )

        A = [empty(0, K_int.shape[1])]
        A_c = [empty(0, K_int.shape[1])]
        A_idcs = []
        A_c_idcs = []
        idx = 0
        idx_c = 0
        K_gam = [empty(0, K_int.shape[1])]
        BT_idcs = []
        BT_idx = 0
        
        for intfc in x_gam:
            phi_c = self.net_x(intfc.x, theta)
            phi_f = self.fluxnet_x(intfc.x, theta, intfc.flux_info) / eps_flux
            A.append(phi_f * (-1 if intfc.tag in 'ul' else 1))
            
            phi_f_c = phi_f.mean(0, keepdims=True)
            A_c.append(phi_f_c * (-1 if intfc.tag in 'ul' else 1))

            A_idcs.append((idx, idx + A[-1].shape[0]))
            A_c_idcs.append((idx_c, idx_c + A_c[-1].shape[0]))
            idx = A_idcs[-1][1]
            idx_c = A_c_idcs[-1][1]

            K_gam.append(phi_c)
            BT_idcs.append((BT_idx, BT_idx + K_gam[-1].shape[0]))
            BT_idx = BT_idcs[-1][1]
            
        A = torch.cat(A)
        A_c = torch.cat(A_c)
        K_gam = torch.cat(K_gam)

        all_corners = ['ul', 'ur', 'dl', 'dr']
        start_edge = {'u': 'l', 'r': 'u', 'd': 'l', 'l': 'u'}
        end_edge = {'u': 'r', 'r': 'd', 'd': 'r', 'l': 'd'}
        x_corner = {
            'ul': torch.tensor([[0, 0]], dtype=torch.float64),
            'ur': torch.tensor([[0, 1]], dtype=torch.float64),
            'dl': torch.tensor([[1, 0]], dtype=torch.float64),
            'dr': torch.tensor([[1, 1]], dtype=torch.float64),
        }
        corner_lambdas = {
            'ul' : lambda i, j: [(i-1)*(N-1) + (j-1)],
            'ur' : lambda i, j: [(i-1)*(N-1) + j],
            'dl' : lambda i, j: [i*(N-1) + (j-1)],
            'dr' : lambda i, j: [i*(N-1) + j],
        }

        corners = []
        for corner in all_corners:
            if not set(bou_type) & set(corner):
                corners.append(corner)

        K_corners = []
        Z_idcs = []
        for corner in corners:
            K_corner = self.net_x(x_corner[corner], theta)
            K_corners.append(K_corner)
            Z_idcs.append(corner_lambdas[corner])

            idx = 0
            for intfc in x_gam:
                if intfc.tag in corner:
                    n = intfc.x.shape[0] + (end_edge[intfc.tag] in bou_type) + (start_edge[intfc.tag] in bou_type)
                    component = linspace(1, 0, n)[:intfc.x.shape[0]]
                    component = component if start_edge[intfc.tag] in corner else component.flip(0)
                    K_gam[idx:idx+intfc.x.shape[0]] -= K_corner*component.unsqueeze(1)
                idx += intfc.x.shape[0]

        K_corners = torch.cat(K_corners)
        K = torch.cat([K_int,K_bou,K_corners,K_gam],dim=0)
        return (K, BT_idcs), (A, A_c, A_idcs, A_c_idcs), (K_corners.shape[0], K_gam.shape[0]), Z_idcs

    def get_f_xco_ddelm(
            self,
            mesh: Mesh, subdomain_T: Callable[[Tensor], Tensor],
            x_int: Tensor, x_bou: list[Interface],
            eps_int: float, eps_flux: float, N: int,
            K_cor_size:int, K_gam_size: int,
            bou_type: str
        ):
        f = torch.cat(
            [
                self.target_rhs(subdomain_T(x_int))/(eps_int*N**2),
                torch.cat([empty(0)] + [self.target_bou(subdomain_T(intfc.x)) for intfc in x_bou]),
                zeros(K_cor_size),
                zeros(K_gam_size),
            ]
        )
        return f
    
    def get_local_prob_xco_ddelm(
            self, mesh: Mesh, theta_list, eps_int=1, eps_flux=1, rcond_factor=0,
            keep_heavy: bool = False
        ):
        loc_times = [0.0, 0.0]
        pre_time_start = time.time()

        N, x_int, x_bou, x_gam = mesh.N, mesh.x_int, mesh.x_bou, mesh.x_gam
        size = N * N

        K_by_key = {}
        K_list = [None] * size if keep_heavy else None
        K_cor_size_list = [None] * size
        K_gam_size_list = [None] * size
        Z_idcs_list = [None] * size
        BT_idcs_list = [None] * size
        A_list = [None] * size
        A_c_list = [None] * size
        A_idcs_list = [None] * size
        A_c_idcs_list = [None] * size
        x_gam_list = [None] * size
        U_list = [None] * size if keep_heavy else None
        S_list = [None] * size
        Vh_list = [None] * size
        UTB_list = [None] * size
        UTB_cor_list = [None] * size
        BPB_list = [None] * size
        BPB_cor_list = [None] * size
        BPB_cg_list = [None] * size
        D_pp_list = [None] * size
        D_dp_list = [None] * size
        D_pd_list = [None] * size
        D_dd_list = [None] * size
        f_list = [None] * size if keep_heavy else None
        UTf_list = [None] * size
        Kpf_list = [None] * size
        keys_list = [None] * size
        
        key_to_indices = {}
        sub_meta = [None] * size
        for i in range(size):
            idx, jdx = i // N, i % N
            bou_type = self.get_bou_type(idx, jdx, N)
            key = (bou_type, theta_list[i].seed)
            keys_list[i] = key
            sub_meta[i] = (idx, jdx, bou_type)
            key_to_indices.setdefault(key, []).append(i)

        pre_time_end = time.time()
        loc_times[0] = pre_time_end - pre_time_start

        for key, sub_indices in key_to_indices.items():
            mid_time_start = time.time()
            rep_i = sub_indices[0]
            bou_type = key[0]

            (K_tmp, BT_idcs_k), (A_k, A_c_k, A_idcs_k, A_c_idcs_k), \
            (K_cor_n, K_gam_n), Z_idcs_k = self.get_K_xco_ddelm(
                mesh, bou_type, x_int, x_bou[bou_type], x_gam[bou_type], theta_list[rep_i].theta, eps_int, eps_flux
            )
            K_by_key[key] = K_tmp

            U_tmp, S_k, Vh_k = torch.linalg.svd(K_tmp, full_matrices=False)
            rcond = torch.finfo(K_tmp.dtype).eps * max(K_tmp.shape[0], K_tmp.shape[1])
            mask = S_k >= torch.tensor(rcond, dtype=K_tmp.dtype) * S_k[0] * rcond_factor
            safe_idx = mask.sum()
            U_tmp = U_tmp[:, :safe_idx]
            S_k = S_k[:safe_idx]
            Vh_k = Vh_k[:safe_idx].contiguous()

            UTB_cor_k = -U_tmp[-K_gam_n - K_cor_n : -K_gam_n, :].T.contiguous()
            UTB_k = -U_tmp[-K_gam_n:, :].T.contiguous()

            BPB_k = eye(K_gam_n) - UTB_k.T @ UTB_k
            BPB_cor_k = eye(K_cor_n) - UTB_cor_k.T @ UTB_cor_k
            BPB_cg_k = -UTB_cor_k.T @ UTB_k

            KpB_prim = Vh_k.T @ (torch.einsum('i, i...->i...', 1 / S_k, UTB_cor_k))
            KpB_dual = Vh_k.T @ (torch.einsum('i, i...->i...', 1 / S_k, UTB_k))

            D_pp_k = -A_c_k @ KpB_prim
            D_dp_k = -A_k @ KpB_prim
            D_pd_k = -A_c_k @ KpB_dual
            D_dd_k = -A_k @ KpB_dual
            del KpB_prim, KpB_dual

            for i in sub_indices:
                idx, jdx, b_type = sub_meta[i]
                if keep_heavy:
                    K_list[i] = K_tmp
                    U_list[i] = U_tmp

                K_cor_size_list[i] = K_cor_n
                K_gam_size_list[i] = K_gam_n
                BT_idcs_list[i] = BT_idcs_k
                A_list[i] = A_k
                A_c_list[i] = A_c_k
                A_idcs_list[i] = A_idcs_k
                A_c_idcs_list[i] = A_c_idcs_k
                Z_idcs_i = [l(idx, jdx) for l in Z_idcs_k]
                Z_idcs_list[i] = torch.tensor(sum(Z_idcs_i, []), dtype=torch.long)
                x_gam_list[i] = x_gam[b_type]
                S_list[i] = S_k
                Vh_list[i] = Vh_k
                UTB_list[i] = UTB_k
                UTB_cor_list[i] = UTB_cor_k
                BPB_list[i] = BPB_k
                BPB_cor_list[i] = BPB_cor_k
                BPB_cg_list[i] = BPB_cg_k
                D_pp_list[i] = D_pp_k
                D_pd_list[i] = D_pd_k
                D_dp_list[i] = D_dp_k
                D_dd_list[i] = D_dd_k

                subdomain_T = lambda x, ix=idx, jx=jdx: (x + torch.tensor([ix, jx])) / N
                f_tmp = self.get_f_xco_ddelm(
                    mesh, subdomain_T, x_int, x_bou[b_type],
                    eps_int, eps_flux, N,
                    K_cor_n, K_gam_n,
                    b_type
                )
                UTf_i = U_tmp.T @ f_tmp
                UTf_list[i] = UTf_i
                Kpf_list[i] = Vh_k.T @ (torch.einsum('i, i...->i...', 1 / S_k, UTf_i))

                if keep_heavy:
                    f_list[i] = f_tmp
                else:
                    del f_tmp

            if not keep_heavy:
                del U_tmp

            mid_time_end = time.time()
            per_sub_time = (mid_time_end - mid_time_start) / len(sub_indices)
            if per_sub_time > loc_times[1]:
                loc_times[1] = per_sub_time

        return (K_list if keep_heavy else K_by_key, BT_idcs_list), \
            (A_list, A_c_list, A_idcs_list, A_c_idcs_list, x_gam_list), \
            (D_pp_list, D_pd_list, D_dp_list, D_dd_list), \
            (K_cor_size_list, K_gam_size_list), \
            (U_list, S_list, Vh_list), \
            (UTB_list, UTB_cor_list), \
            (BPB_list, BPB_cor_list, BPB_cg_list), \
            (Z_idcs_list, max([_.max() for _ in Z_idcs_list]) + 1), \
            (f_list, UTf_list, Kpf_list), \
            keys_list, loc_times

    def get_inv_mult_xco_ddelm(self, B: list[Tensor], x_gam: list[list[Interface]]):
        return [ones(B_i.shape[1])*.5 for B_i in B]

    ## DDELM; DDELM with coarse space and Neumann-Neumann acceleration
    @torch.no_grad()
    def ykdd_xco_ddelm(
            self, grid: Grid, theta_list, *,
            lin_solver='cg', tol=1e-9, atol=0, maxiter=None, eps_int=1, eps_flux=10,
            rcond_factor=0, Theta=1, use_one_level=True, keep_heavy=False
        ):
        """
        ### DDELM with coarse space and Neumann-Neumann acceleration(DDELM-NN) implementation ###
        ----------
        -- grid: Grid class; [N, n, n_1d];
            - N: sqrt number of subdomains; total number of subdomains is N*N
            - n: number of grid points across one axis per subdomain
            - n_1d: number of grid points across one axis per subdomain for boundary and 
                interface; usually the same as n
        -- theta_list: list for the hidden layer parameters
        ----------
        - lin_solver: solver for large linear system; ["cg", "cg_cond", "cg_proj", "gmres"];
                    default: "cg" but using "cg_cond" is recommended
        - tol: relative tolerance for CG; default 1e-9
        - atol: absolute tolerance for CG; default 0
        - maxiter: maximum iteration for CG; default None but specify number; 
                    recommendation: 100--20000 for problem 
        - eps_int: manually multiply its RECIPROCAL to weight term for rows w.r.t interior elements 
                    to balance the loss; default: 1
        - eps_flux: manually multiply its RECIPROCAL to weight term for rows w.r.t flux elements 
                    to balance the loss; default: 10
        - rcond_factor: rcond factor for SVD; the reciprocal of the condition number in 1-norm; 
                    default: 0
        - Theta: relaxation parameter in DDELM-NN; default: 1
        - use_one_level: ALWAYS true; multilevel is not implemented
        - keep_heavy: flag for returning more variables to compute errors and residuls for CG iters;
                    default: False (Note: If True; memory and time are inefficient)
        """
        # Time
        setup_time_s, setup_time_p = 0.0, 0.0
        solve_time_s, solve_time_p = 0.0, 0.0
        
        ## Stage 1-2: Generation of local problems (parallel)
        # FD3 alg: corresponds to 1--2
        t_loc_prob_start = time.time()
        mesh = self.get_mesh(grid)
        (K_or_by_key, BT_idcs), A_, D_, K_size, (U, S, Vh), UTB_, BPB_, Z_idcs_pair, (f, UTf, Kpf), keys, loc_times_1 = \
            self.get_local_prob_xco_ddelm(mesh, theta_list, eps_int, eps_flux, rcond_factor, keep_heavy=keep_heavy)
        t_loc_prob_end = time.time()
        t_loc_prob = t_loc_prob_end - t_loc_prob_start
        print(f'Stage 1-2: time for generating local problems: '
              f'{t_loc_prob:.3f}s')
        print(f'Detail 1-2: '
              f'pre stage: {loc_times_1[0]:.3f}s | '
              f'parallel max: {loc_times_1[1]:.3f}s')
        
        ## Stage 2: DDELM
        # FD3 alg: --
        t_stage2_start = time.time() 
        loc_times_2 = [0.0, 0.0, 0.0]
        pre_time_start = time.time()  
        
        A, A_c, A_idcs, A_c_idcs, x_gam = A_
        D_pp, D_pd, D_dp, D_dd = D_
        K_prim_size, K_dual_size = K_size
        UTB_dual, UTB_prim = UTB_
        BPB_dd, BPB_pp, BPB_pd = BPB_
        Z_idcs, Z_size = Z_idcs_pair
        del A_, D_, K_size, UTB_, BPB_, Z_idcs_pair

        def get_AKpB_tilde(i: int):
            mid_time_start = time.time()
            
            K_i = K_or_by_key[i] if keep_heavy else K_or_by_key[keys[i]]
            K_tilde = torch.cat([K_i[:K_i.shape[0] - K_dual_size[i]], A[i]])
            A_tilde = K_i[K_i.shape[0] - K_dual_size[i]:]

            U_tilde, S_tilde, Vh_tilde = torch.linalg.svd(K_tilde, full_matrices=False)
            del K_tilde
            rcond = torch.finfo(S_tilde.dtype).eps * max(U_tilde.shape[0], Vh_tilde.shape[1])
            mask = S_tilde >= torch.tensor(rcond, dtype=S_tilde.dtype) * S_tilde[0] * rcond_factor
            safe_idx = mask.sum()
            U_tilde = U_tilde[:, :safe_idx]
            S_inv_tilde = 1.0 / S_tilde[:safe_idx]
            Vh_tilde = Vh_tilde[:safe_idx]

            UTB_tilde = -U_tilde[-A[i].shape[0]:, :].T
            AKpB_tilde = A_tilde @ (Vh_tilde.T @ (torch.einsum('i, i...->i...', S_inv_tilde, UTB_tilde)))
                        
            mid_time_end = time.time()
            t_elasped = mid_time_end - mid_time_start
            
            return AKpB_tilde, t_elasped
        
        pre_time_end = time.time()
        loc_times_2[0] = pre_time_end - pre_time_start
        
        AKpB_tilde, pre_loc_times_2 = (
            self.function_on_list(keys, get_AKpB_tilde, return_dimension=2) if Theta != 0
            else (None, [0]*len(keys))
        )
        loc_times_2[1] = max(pre_loc_times_2) 
        
        post_time_start = time.time()

        if not keep_heavy:
            del K_or_by_key, K_prim_size, K_dual_size, get_AKpB_tilde
        
        def apply_AKpB_prim(v: Tensor) -> list[Tensor]:
            loc = [-D_pp[i] @ v[Z_idcs[i]] for i in range(len(D_pp))]
            return self.A_comms(x_gam, loc, A_c_idcs)
        
        AKpB_prim_local = [zeros(A_c_i.shape[0], Z_size) for A_c_i in A_c]
        for i in range(len(D_pp)):
            AKpB_prim_local[i][:, Z_idcs[i]] = -D_pp[i]
        AKpB_prim_tmp = self.A_comms(x_gam, AKpB_prim_local, A_c_idcs)
        
        is_stokes = hasattr(self, 'nu')
        prim_prob = zeros(Z_size, Z_size)
        for i in range(len(BPB_pp)):
            prim_prob += AKpB_prim_local[i].T @ AKpB_prim_tmp[i]
            prim_mat_idcs = torch.cartesian_prod(Z_idcs[i], Z_idcs[i])
            prim_prob[prim_mat_idcs[:, 0], prim_mat_idcs[:, 1]] += BPB_pp[i].reshape(-1)
        if is_stokes: # Stokes
            pressure_idcs = torch.tensor([Z_idcs_i[-1] for Z_idcs_i in Z_idcs], dtype=torch.long)
            p_idcs = torch.cartesian_prod(pressure_idcs, pressure_idcs)
            prim_prob[p_idcs[:, 0], p_idcs[:, 1]] += 1.0 / len(Z_idcs)
        del AKpB_prim_local, AKpB_prim_tmp, BPB_pp
                        
        post_time_end = time.time()
        loc_times_2[2] = post_time_end - post_time_start 
            
        t_stage2_end = time.time()
        setup_time_s += t_stage2_end - t_stage2_start
        setup_time_p += sum(loc_times_2)
        print(f'Stage 2: time for DDELM stage 2: '
              f'{t_stage2_end - t_stage2_start:.3f}s')
        print(f'Detail 2: '
              f'pre stage: {loc_times_2[0]:.3f}s | '
              f'parallel max: {loc_times_2[1]:.3f}s | '
              f'post stage: {loc_times_2[2]:.3f}s')
        
        ## Stage 3 : DDELM primal Cholesky
        # FD3 alg: -- 
        t_prim_chol_start = time.time()
        prim_prob_cho, _ = torch.linalg.cholesky_ex(prim_prob)
        del prim_prob
        t_prim_chol_end = time.time()
        setup_time_s += t_prim_chol_end - t_prim_chol_start
        setup_time_p += t_prim_chol_end - t_prim_chol_start
        print(f'Stage 3: time for solving the primal problem by Cholesky: '
              f'{t_prim_chol_end - t_prim_chol_start:.3f}s | '
              f'primal? size: {prim_prob_cho.shape[0]}')
        
        ## Stage 4: DDELM
        # FD3 alg: --
        t_stage4_start = time.time()
        loc_times_4 = [0.0, 0.0]
        
        pre_time_start = time.time()  

        def prim_prob_solve(b: list[Tensor]):
            b_as = zeros(Z_size, *b[0].shape[1:])
            for i in range(len(b)):
                b_as[Z_idcs[i]] += b[i]
            rax = torch.cholesky_solve(b_as.reshape(Z_size, -1), prim_prob_cho).reshape(b_as.shape)
            return rax
        
        def E(u, D_pdu):
            mu_glob = prim_prob_solve([BPB_pd[i] @ u[i] + D_pp[i].T @ D_pdu[i] for i in range(len(u))])
            mu_prim = [mu_glob[Z_idcs_i] for Z_idcs_i in Z_idcs]
            n = self.A_comms(
                x_gam,
                [D_dd[i] @ u[i] - D_dp[i] @ mu_prim[i] for i in range(len(u))],
                A_idcs
            )
            return n, mu_glob, mu_prim
        
        def ET(n):
            nu_glob = prim_prob_solve([D_dp[i].T @ n[i] for i in range(len(n))])
            nu_prim = [nu_glob[Z_idcs[i]] for i in range(len(n))]
            AKpB_nu = apply_AKpB_prim(nu_glob)
            rax = [
                D_dd[i].T @ n[i] - BPB_pd[i].T @ nu_prim[i] + (D_pd[i].T @ AKpB_nu[i])
                for i in range(len(n))
            ]
            return rax
        
        def M(n):
            return [AKpB_tilde[i] @ n[i] for i in range(len(n))]
        
        def MT(u):
            return self.A_comms(
                x_gam,
                [AKpB_tilde[i].T @ u[i] for i in range(len(u))],
                A_idcs
            )
        
        def apply_mat(u: list[Tensor]) -> list[Tensor]:
            D_pdu = self.A_comms(x_gam, [D_pd[i] @ u[i] for i in range(len(u))], A_c_idcs)
            n, mu_glob, mu_prim = E(u, D_pdu)
            if Theta != 0:
                MTMn = MT(M(n))
                rax2 = ET([Theta * MTMn[i] + (1 - Theta) * n[i] for i in range(len(n))])
            else:
                rax2 = ET(n)
            AKpB_mu = apply_AKpB_prim(mu_glob)
            rax = self.A_comms(
                x_gam,
                [
                    BPB_dd[i] @ u[i] + D_pd[i].T @ D_pdu[i] + rax2[i] - (
                        BPB_pd[i].T @ mu_prim[i] - D_pd[i].T @ AKpB_mu[i]
                    ) for i in range(len(u))
                ],
                BT_idcs
            )
            return rax

        n_sub = len(UTf)
        d_p = [-A_c[i] @ Kpf[i] for i in range(n_sub)]
        d_p = self.A_comms(x_gam, d_p, A_c_idcs)

        rhs_mu_glob = prim_prob_solve(
            [-UTB_prim[i].T @ UTf[i] + D_pp[i].T @ d_p[i] for i in range(n_sub)]
        )
        rhs_mu_prim = [rhs_mu_glob[Z_idcs[i]] for i in range(n_sub)]
        rhs_n = self.A_comms(x_gam, [-A[i] @ Kpf[i] - D_dp[i] @ rhs_mu_prim[i] for i in range(n_sub)], A_idcs)
        
        if Theta != 0:
            MTMrhs_n = MT(M(rhs_n))
            rhs2 = ET([Theta*MTMrhs_n[i] + (1-Theta)*rhs_n[i] for i in range(n_sub)])
        else:
            rhs2 = ET(rhs_n)
        AKpB_rhs_mu = apply_AKpB_prim(rhs_mu_glob)
        rhs = self.A_comms(
            x_gam,
            [
                -UTB_dual[i].T @ UTf[i] + D_pd[i].T @ d_p[i] + rhs2[i] - (
                    BPB_pd[i].T @ rhs_mu_prim[i] - D_pd[i].T @ AKpB_rhs_mu[i]
                ) for i in range(n_sub)
            ],
            BT_idcs
        )

        def get_BPBeig(i: int):
            mid_time_start = time.time()
            
            l, q = torch.linalg.eigh(BPB_dd[i] + D_dd[i].T @ D_dd[i])
            rcond = torch.finfo(BPB_dd[i].dtype).eps*max(*BPB_dd[i].shape)
            mask = l >= torch.tensor(rcond, dtype=l.dtype) * l[-1] * 1e-0
            safe_idx = mask.sum()
            l, q = l[-safe_idx:], q[:, -safe_idx:]
            
            mid_time_end = time.time()
            t_elasped = mid_time_end - mid_time_start
            
            return l, q, t_elasped
        
        pre_time_end = time.time()
        loc_times_4[0] = pre_time_end - pre_time_start

        L, Q, pre_loc_times_4 = self.function_on_list(keys, get_BPBeig, 2+1)
        loc_times_4[1] = max(pre_loc_times_4)

        def one_level(x: list[Tensor]) -> list[Tensor]:
            rax = [q_i @ (torch.einsum('i, i...->i...', 1/l_i, q_i.T @ x_i)) for l_i, q_i, x_i in zip(L, Q, x)]
            return self.A_comms(x_gam, rax, BT_idcs)
        
        del Kpf, d_p, rhs_n, rhs2, AKpB_rhs_mu, rhs_mu_glob, get_BPBeig
        if not keep_heavy:
            del A, A_c, f
        
        t_stage4_end = time.time()
        setup_time_s += t_stage4_end - t_stage4_start
        setup_time_p += sum(loc_times_4)
        print(f'Stage 4: time for DDELM stage 4: '
              f'{t_stage4_end - t_stage4_start:.3f}s')
        print(f'Detail 4: '
              f'pre stage: {loc_times_4[0]:.3f}s | '
              f'parallel max: {loc_times_4[1]:.3f}s')
              
        ## Stage 5: Main CG
        # FD3 alg: --
        t_cg_start = time.time()
        u_d, info, cg_hist = cg_nondistributed(
            self.get_inv_mult_xco_ddelm(UTB_dual, x_gam),
            apply_mat, rhs,
            tol=tol, atol=atol, maxiter=maxiter,
            M=one_level if use_one_level else lambda x: x,
            keep_heavy=keep_heavy
        )
        t_cg_end = time.time()
        solve_time_s += t_cg_end - t_cg_start
        solve_time_p += t_cg_end - t_cg_start
        print(f'Stage 5: total time for Main CG: '
              f'{t_cg_end - t_cg_start:.3f}s')
        
        ## Stage 6: Computation of solution (parallel)
        # FD3 alg: 12--13
        t_sol_start = time.time()
        loc_times_6 = [0.0, 0.0, 0.0, 0.0]
        
        t_61_start = time.time()
        if not keep_heavy:
            del U, L, Q, one_level, apply_mat, E, ET, M, MT, apply_AKpB_prim
            del AKpB_tilde, D_dd, D_dp, BPB_dd, rhs, A_idcs
        stuff = self.A_comms(x_gam, [D_pd[i] @ u_d[i] for i in range(len(u_d))], A_c_idcs)
        t_61_end = time.time()
        loc_times_6[0] = t_61_end - t_61_start
        
        t_62_start = time.time()
        mu_glob = prim_prob_solve(
            [BPB_pd[i] @ u_d[i] + D_pp[i].T @ stuff[i] for i in range(len(u_d))]
        ) 
        if not keep_heavy:
            del prim_prob_cho, prim_prob_solve, D_pd, D_pp, BPB_pd, stuff
        t_62_end = time.time()
        loc_times_6[1] = t_62_end - t_62_start  
        
        u_p = [] 
        for i in range(len(u_d)):
            mid_time_start = time.time()
            u_p.append(rhs_mu_prim[i] - mu_glob[Z_idcs[i]])
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times_6[2]: 
                loc_times_6[2] = mid_time_end - mid_time_start
        
        if not keep_heavy:
            del mu_glob, rhs_mu_prim, Z_idcs        
        a = [] 
        for i in range(len(u_d)):
            mid_time_start = time.time()
            a.append(Vh[i].T @ (
                torch.einsum('i, i...->i...', 1/S[i], 
                             UTf[i] - UTB_prim[i] @ u_p[i] - UTB_dual[i] @ u_d[i])
                ))
            mid_time_end = time.time()
            if mid_time_end - mid_time_start > loc_times_6[3]: 
                loc_times_6[3] = mid_time_end - mid_time_start
        
        t_sol_end = time.time()
        
        curr_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
        solve_time_s += t_sol_end - t_sol_start
        solve_time_p += sum(loc_times_6)
        cg_hist["wct"] = (t_loc_prob, setup_time_s, setup_time_p, solve_time_s, solve_time_p)
        print(f'Stage 6: time for computing the solution: '
              f'{t_sol_end - t_sol_start:.3f}s')
        print(f'Detail 6: '
              f'6-1 (serial): {loc_times_6[0]:.3f}s | '
              f'6-2 (serial): {loc_times_6[1]:.3f}s | '
              f'6-3 (parallel max): {loc_times_6[2]:.3f}s | '
              f'6-4 (parallel max): {loc_times_6[3]:.3f}s'
            )
        print(f'Setup time: (serial|parallel): {setup_time_s:.3f}s | {setup_time_p:.3f}s')   
        print(f'Solve time: (serial|parallel): {solve_time_s:.3f}s | {solve_time_p:.3f}s') 
        print(f'Memory Peak: {curr_mem:.3f}GiB')
        
        if keep_heavy:
            K = K_or_by_key
            B_prim_list, B_dual_list = [], []
            for i in range(len(K)):
                K_n, K_cor_n, K_gam_n = K[i].size(0), K_prim_size[i], K_dual_size[i]
                Bc = zeros(K_n, K_cor_n)
                Bc[K_n - K_gam_n - K_cor_n : K_n - K_gam_n, :] = -eye(K_cor_n)
                Bd = zeros(K_n, K_gam_n)
                Bd[K_n - K_gam_n :, :] = -eye(K_gam_n)
                B_prim_list.append(Bc)
                B_dual_list.append(Bd)

            Q_list = [eye(U_i.size(0)) - U_i @ U_i.T for U_i in U]
            inv_mult = self.get_inv_mult_xco_ddelm(UTB_dual, x_gam)

            resmats = {
                "K": K,
                "B_prim": B_prim_list,
                "B_dual": B_dual_list,
                "Q": Q_list,
                "f": f,
                "a": a,
                "u_p": u_p,
                "u_d": u_d,
                "M": one_level if use_one_level else (lambda x: x),
                "rhs": rhs,
                "apply_mat": apply_mat,
                "x_gam": x_gam,
                "BT_idcs": BT_idcs,
                "inv_mult": inv_mult,
            }

            u_ds = cg_hist["xs"]
            u_ps = []
            for u_d_k in u_ds:
                stuff_k = self.A_comms(x_gam, [D_pd[i] @ u_d_k[i] for i in range(len(u_d_k))], A_c_idcs)
                mu_glob_k = prim_prob_solve(
                    [BPB_pd[i] @ u_d_k[i] + D_pp[i].T @ stuff_k[i] for i in range(len(u_d_k))]
                )
                u_ps.append([rhs_mu_prim[i] - mu_glob_k[Z_idcs[i]] for i in range(len(u_d_k))])

            a_hist = [
                [
                    Vh[i].T @ (
                        torch.einsum('i, i...->i...', 1/S[i],
                                    UTf[i] - UTB_prim[i] @ up_k[i] - UTB_dual[i] @ ud_k[i])
                    )
                    for i in range(len(Vh))
                ]
                for up_k, ud_k in zip(u_ps, u_ds)
            ]
            return a, info, cg_hist, (u_ps, u_ds), a_hist, resmats

        return a, info, cg_hist

    @torch.no_grad()
    def compute_errors(
        self,
        grid: Grid,
        theta_list,
        a: list[Tensor],
        error_n: int,
        target_exact: Union[Callable[[Tensor], Tensor], Tensor],
        target_exact_grad: Union[Callable[[Tensor], Tensor], Tensor],
        target_rhs: Callable[[Tensor], Tensor],
        target_mu: Callable[[Tensor, Tensor], Tensor] = None,
        target_bou: Callable[[Tensor], Tensor] = None,
        target_dt_bou: Callable[[Tensor], Tensor] = None,
        pde: str = 'poisson',
    ):
        """
        Lightweight, solver-agnostic error & physical residual reporter.
        Covers all 3 solvers ('defl', 'defl_geneo', 'ddelm'), both 'poisson' and 'wave'
        PDEs, and both analytical callables and precomputed FEM tensors for exact solutions.
        """
        N = grid.N
        device = a[0].device
        dtype = a[0].dtype

        error_x = linspace(0, 1, error_n + 1).to(dtype=dtype, device=device)
        error_grid = torch.cartesian_prod(error_x, error_x)

        grid_2d = error_grid.reshape(error_n + 1, error_n + 1, 2)
        int_points = (grid_2d[1:-1, 1:] if pde == 'wave' else grid_2d[1:-1, 1:-1]).reshape(-1, 2)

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

        # Optional FEM tensor support (for heterogeneous kappa cases)
        is_tensor_exact = not callable(target_exact)
        if is_tensor_exact:
            u_sol_t = torch.as_tensor(target_exact, dtype=dtype, device=device)
            u_grad_t = torch.as_tensor(target_exact_grad, dtype=dtype, device=device)
            nx_sub_fem = (u_sol_t.shape[0] - 1) // N
            step = nx_sub_fem // error_n
            N_ref = u_grad_t.shape[0]
            nx_ref = u_grad_t.shape[2] - 1

            def get_sub_grad(idx: int, jdx: int) -> Tensor:
                gx = idx * nx_sub_fem + torch.arange(error_n + 1, device=device) * step
                gy = jdx * nx_sub_fem + torch.arange(error_n + 1, device=device) * step
                ref_i = torch.div(gx, nx_ref, rounding_mode='floor').clamp(0, N_ref - 1)
                lx = gx - ref_i * nx_ref
                on_up_x = (gx > 0) & (gx % nx_ref == 0) & (gx == (idx + 1) * nx_sub_fem)
                ref_i = torch.where(on_up_x, ref_i - 1, ref_i)
                lx = torch.where(on_up_x, torch.full_like(lx, nx_ref), lx)

                ref_j = torch.div(gy, nx_ref, rounding_mode='floor').clamp(0, N_ref - 1)
                ly = gy - ref_j * nx_ref
                on_up_y = (gy > 0) & (gy % nx_ref == 0) & (gy == (jdx + 1) * nx_sub_fem)
                ref_j = torch.where(on_up_y, ref_j - 1, ref_j)
                ly = torch.where(on_up_y, torch.full_like(ly, nx_ref), ly)
                return u_grad_t[ref_i[:, None], ref_j[None, :], lx[:, None], ly[None, :], :]

        bou_fn = target_bou if callable(target_bou) else getattr(self, 'target_bou', None)
        dt_bou_fn = target_dt_bou if callable(target_dt_bou) else getattr(self, 'target_dt_bou', None)

        exact_ss, error_ss, ss_n = 0.0, 0.0, 0
        exact_t1_ss, error_t1_ss, t1_n = 0.0, 0.0, 0
        exact_grad_ss, error_grad_ss, grad_n = 0.0, 0.0, 0
        int_res_ss, int_res_n = 0.0, 0
        cont_res_ss, flux_res_ss, gam_n = 0.0, 0.0, 0

        pde_res_vec, bc_res_vec, cont_jmp_vec, flux_jmp_vec = [], [], [], []

        for i in range(N**2):
            theta = theta_list[i].theta
            idx, jdx = i // N, i % N
            bou_type = ('u' if idx == 0 else '') + ('r' if jdx == N - 1 else '') + \
                       ('d' if idx == N - 1 else '') + ('l' if jdx == 0 else '')
            x_gam_edges = 'urdl'.translate(str.maketrans('', '', bou_type))
            subdomain_T = lambda x: (x + torch.tensor([idx, jdx], dtype=dtype, device=device)) / N

            # 1. Solution L2 error
            if is_tensor_exact:
                u_sub = u_sol_t[
                    idx * nx_sub_fem : (idx + 1) * nx_sub_fem + 1 : step,
                    jdx * nx_sub_fem : (jdx + 1) * nx_sub_fem + 1 : step,
                ]
                y_exact = u_sub.reshape(-1)
            else:
                y_exact = target_exact(subdomain_T(error_grid))

            y_error = y_exact - self.net_xa(error_grid, a[i], theta)
            exact_ss += torch.sum(y_exact**2)
            error_ss += torch.sum(y_error**2)
            ss_n += y_exact.shape[0]

            # 1b. Final-time L2 error at t = 1 (wave only)
            if pde == 'wave' and jdx == N - 1:
                y_exact_t1 = u_sub[:, -1] if is_tensor_exact else target_exact(subdomain_T(x_bou['r']))
                y_error_t1 = y_exact_t1 - self.net_xa(x_bou['r'], a[i], theta)
                exact_t1_ss += torch.sum(y_exact_t1**2)
                error_t1_ss += torch.sum(y_error_t1**2)
                t1_n += y_exact_t1.shape[0]

            # 2. Gradient error for H1
            if is_tensor_exact:
                grad_sub = get_sub_grad(idx, jdx)
                g_sub_2d = grad_sub[1:-1, 1:] if pde == 'wave' else grad_sub[1:-1, 1:-1]
                y_exact_grad = g_sub_2d.reshape(-1, 2)
            else:
                y_exact_grad = target_exact_grad(subdomain_T(int_points))

            y_error_grad = y_exact_grad - self.dx_net_xa(int_points, a[i], theta) * N
            exact_grad_ss += torch.sum(y_exact_grad**2)
            error_grad_ss += torch.sum(y_error_grad**2)
            grad_n += y_exact_grad.shape[0]

            if len(x_gam_edges) > 0:
                x_gam = torch.cat([x_bou[e] for e in x_gam_edges], dim=0)
                if is_tensor_exact:
                    edge_slices = {'u': grad_sub[0, :, :], 'r': grad_sub[:, -1, :], 'd': grad_sub[-1, :, :], 'l': grad_sub[:, 0, :]}
                    y_exact_grad_gam = torch.cat([edge_slices[e] for e in x_gam_edges], dim=0)
                else:
                    y_exact_grad_gam = target_exact_grad(subdomain_T(x_gam))

                y_error_grad_gam = y_exact_grad_gam - self.dx_net_xa(x_gam, a[i], theta) * N
                exact_grad_ss += torch.sum(y_exact_grad_gam**2)
                error_grad_ss += torch.sum(y_error_grad_gam**2)
                grad_n += y_exact_grad_gam.shape[0]

            # 3. Interior PDE residual ||Lu_NN - f||_2
            f_val = target_rhs(subdomain_T(int_points))
            Lu_val = (N**2) * self.Lnet_xa(int_points, a[i], theta)
            local_int_ss = torch.sum((Lu_val - f_val)**2)
            int_res_ss += local_int_ss
            int_res_n += int_points.shape[0]
            pde_res_vec.append(local_int_ss.sqrt())

            # 3b. Local Boundary / IBC residual ||Bu_i - g_i||_2
            active_bc_edges = [e for e in bou_type if e in ('u', 'd', 'l')] if pde == 'wave' else list(bou_type)
            if len(active_bc_edges) > 0 and bou_fn is not None:
                bc_parts = []
                for edge in active_bc_edges:
                    pts_edge = x_bou[edge]
                    bc_parts.append(self.net_xa(pts_edge, a[i], theta) - bou_fn(subdomain_T(pts_edge)))
                    if pde == 'wave' and edge == 'l' and dt_bou_fn is not None:
                        f_info_l = flux_vec['r'].expand(pts_edge.shape[0], 2)
                        bc_parts.append(N * self.fluxnet_xa(pts_edge, a[i], theta, f_info_l) - dt_bou_fn(subdomain_T(pts_edge)))
                bc_res_vec.append(torch.linalg.vector_norm(torch.cat(bc_parts, dim=0)))

            # 4. Interface continuity & flux jump residuals
            for edge in ('d', 'r'):
                if edge in x_gam_edges:
                    nbr_i = i + nbr_offset[edge]
                    theta_nbr = theta_list[nbr_i].theta
                    pts_self = x_bou[edge]
                    pts_nbr = x_bou[opp_edge[edge]]
                    f_info = flux_vec[edge].expand(pts_self.shape[0], 2)

                    jump_C = self.net_xa(pts_self, a[i], theta) - self.net_xa(pts_nbr, a[nbr_i], theta_nbr)
                    jump_F = N * (
                        self.fluxnet_xa(pts_self, a[i], theta, f_info) -
                        self.fluxnet_xa(pts_nbr, a[nbr_i], theta_nbr, f_info)
                    )
                    if target_mu is not None:
                        mu_C_val, mu_F_val = target_mu(subdomain_T(pts_self), f_info).chunk(2)
                        jump_C = jump_C - mu_C_val
                        jump_F = jump_F - mu_F_val

                    local_cont_ss = torch.sum(jump_C**2)
                    local_flux_ss = torch.sum(jump_F**2)
                    cont_res_ss += local_cont_ss
                    flux_res_ss += local_flux_ss
                    gam_n += pts_self.shape[0]

                    cont_jmp_vec.append(local_cont_ss.sqrt())
                    flux_jmp_vec.append(local_flux_ss.sqrt())

        abs_l2 = (error_ss / ss_n).sqrt()
        rel_l2 = (error_ss / exact_ss).sqrt()
        rel_h1 = ((error_ss / ss_n + error_grad_ss / grad_n) / (exact_ss / ss_n + exact_grad_ss / grad_n)).sqrt()
        int_res = (int_res_ss / int_res_n).sqrt()
        cont_res = (cont_res_ss / gam_n).sqrt() if gam_n > 0 else torch.tensor(0.0, device=device)
        flux_res = (flux_res_ss / gam_n).sqrt() if gam_n > 0 else torch.tensor(0.0, device=device) 
        
        max_pde_res = torch.stack(pde_res_vec).max()
        max_bc_res = torch.stack(bc_res_vec).max() if len(bc_res_vec) > 0 else torch.tensor(0.0, device=device)
        max_cont_jmp = torch.stack(cont_jmp_vec).max() if len(cont_jmp_vec) > 0 else torch.tensor(0.0, device=device)
        max_flux_jmp = torch.stack(flux_jmp_vec).max() if len(flux_jmp_vec) > 0 else torch.tensor(0.0, device=device)
        a_norm = sum([a_i @ a_i for a_i in a]).sqrt()

        out_lines = [
            f'rel l2 error    : {rel_l2:.4e}',
            f'abs l2 error    : {abs_l2:.4e}',
        ]
        if pde == 'wave':
            abs_l2_t1 = (error_t1_ss / t1_n).sqrt()
            rel_l2_t1 = (error_t1_ss / exact_t1_ss).sqrt()
            out_lines.extend([
                f'rel l2 err (t=1): {rel_l2_t1:.4e}',
                f'abs l2 err (t=1): {abs_l2_t1:.4e}',
            ])

        out_lines.extend([
            f'rel h1 error    : {rel_h1:.4e}',
            f'interior res    : {int_res:.4e}',
            f'cont res        : {cont_res:.4e}',
            f'flux res        : {flux_res:.4e}',
            f'max local PDE   : {max_pde_res:.4e}',
            f'max local BC    : {max_bc_res:.4e}',
            f'max cont jump   : {max_cont_jmp:.4e}',
            f'max flux jump   : {max_flux_jmp:.4e}',
            f'weight norm ||a||: {a_norm:.4e}',
        ])

        print('\n'.join(out_lines))           
                
    @torch.no_grad()
    def compute_cg_history_vectors(
        self,
        grid: Grid,
        theta_list,
        error_n: int,
        target_exact: Union[Callable[[Tensor], Tensor], Tensor],
        cg_hist: dict,
        a_hist: list[list[Tensor]],
        mu_hist,
        m: dict,
        solver: str = 'defl_geneo',
        target_mu: Callable[[Tensor, Tensor], Tensor] = None,
    ) -> dict[str, Tensor]:
        """
        Generalized trajectory vector generator for 'defl_geneo', 'defl', and 'ddelm'.
        - a_hist : list of length (num_iter + 1), where a_hist[k] is list[Tensor] of weights a^(k).
        - mu_hist:
            * For 'defl_geneo' / 'defl': list of un-deflated mus_[k]
            * For 'ddelm'              : tuple (u_ps, u_ds) of primal and dual iterates
        """
        N = grid.N
        num_steps = len(cg_hist["iters"])
        assert len(a_hist) == num_steps, f"Expected len(a_hist) == {num_steps}, got {len(a_hist)}"

        Q, f = m["Q"], m["f"]
        x_gam_m, inv_mult = m["x_gam"], m["inv_mult"]

        device = f[0].device
        dtype = f[0].dtype

        # ---------------------------------------------------------------------
        # 1. Precompute static CG RHS norm ||rhs||_2
        # ---------------------------------------------------------------------
        if solver in ('defl_geneo', 'defl'):
            B, A_idcs = m["B"], m["A_idcs"]
            local_BTQf = [B_i.T @ (Q_i @ f_i) for B_i, Q_i, f_i in zip(B, Q, f)]
            BTQf = self.A_comms(x_gam_m, local_BTQf, A_idcs)
            cg_rhs = BTQf
        elif solver == 'ddelm':
            u_ps, u_ds = mu_hist
            cg_rhs = m["rhs"]
            apply_mat_ddelm = m["apply_mat"]
        else:
            raise ValueError(f"Unknown solver '{solver}'. Expected 'defl_geneo', 'defl', or 'ddelm'.")

        # btqf_norm = sum([b_i @ (b_i * w_i) for b_i, w_i in zip(BTQf, inv_mult)]).sqrt()
        rhs_norm = sum([b_i @ (b_i * w_i) for b_i, w_i in zip(cg_rhs, inv_mult)]).sqrt()
        
        # ---------------------------------------------------------------------
        # 2. Precompute spatial basis matrices & exact targets ONCE
        # ---------------------------------------------------------------------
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
        
        is_tensor_exact = not callable(target_exact)
        if is_tensor_exact:
            u_sol_t = torch.as_tensor(target_exact, dtype=dtype, device=device)
            nx_sub = (u_sol_t.shape[0] - 1) // N
            step = nx_sub // error_n

        for i in range(N**2):
            theta = theta_list[i].theta
            idx, jdx = i // N, i % N
            subdomain_T = lambda x: (x + torch.tensor([idx, jdx], dtype=dtype, device=device)) / N

            Phi_grid.append(self.net_x(error_grid, theta))
            if is_tensor_exact:
                y_ex = u_sol_t[
                    idx * nx_sub : (idx + 1) * nx_sub + 1 : step,
                    jdx * nx_sub : (jdx + 1) * nx_sub + 1 : step,
                ].reshape(-1)
            else:
                y_ex = target_exact(subdomain_T(error_grid))
            y_exact_list.append(y_ex)
            exact_ss += torch.sum(y_ex**2)

        exact_norm = exact_ss.sqrt()

        interface_pairs = []
        gam_n = 0

        for i in range(N**2):
            theta = theta_list[i].theta
            idx, jdx = i // N, i % N
            bou_type = ('u' if idx == 0 else '') + ('r' if jdx == N - 1 else '') + \
                       ('d' if idx == N - 1 else '') + ('l' if jdx == 0 else '')
            x_gam_edges = 'urdl'.translate(str.maketrans('', '', bou_type))
            subdomain_T = lambda x: (x + torch.tensor([idx, jdx], dtype=dtype, device=device)) / N

            for edge in ('d', 'r'):
                if edge in x_gam_edges:
                    nbr_i = i + nbr_offset[edge]
                    theta_nbr = theta_list[nbr_i].theta
                    pts_self = x_bou[edge]
                    pts_nbr = x_bou[opp_edge[edge]]
                    f_info = flux_vec[edge].expand(pts_self.shape[0], 2)

                    phi_C_self = self.net_x(pts_self, theta)
                    phi_C_nbr = self.net_x(pts_nbr, theta_nbr)
                    phi_F_self = N * self.fluxnet_x(pts_self, theta, f_info)
                    phi_F_nbr = N * self.fluxnet_x(pts_nbr, theta_nbr, f_info)

                    mu_C_val, mu_F_val = (None, None)
                    if target_mu is not None:
                        mu_C_val, mu_F_val = target_mu(subdomain_T(pts_self), f_info).chunk(2)

                    interface_pairs.append((
                        i, nbr_i, phi_C_self, phi_C_nbr, phi_F_self, phi_F_nbr, mu_C_val, mu_F_val
                    ))
                    gam_n += pts_self.shape[0]

        # ---------------------------------------------------------------------
        # 3. Loop over CG iterations k = 0 ... num_iter
        # ---------------------------------------------------------------------
        iters_vec = torch.tensor(cg_hist["iters"])
        times_vec = torch.tensor(cg_hist["times"])
        rec_cg_vec = torch.tensor(cg_hist["cg_res"])
        rec_rel_cg_vec = torch.empty(num_steps, dtype=dtype, device=device)
        true_cg_raw = torch.empty(num_steps, dtype=dtype, device=device)
        rel_l2_vec = torch.empty(num_steps, dtype=dtype, device=device)
        cont_jmp_vec = torch.empty(num_steps, dtype=dtype, device=device)
        flux_jmp_vec = torch.empty(num_steps, dtype=dtype, device=device)

        r0_rec = rec_cg_vec[0]
        M_prec = m["M"]
        
        for k in range(num_steps):
            rec_rel_cg_vec[k] = rec_cg_vec[k] / r0_rec

            # 3a. True relative CG residual at iteration k
            if solver in ('defl_geneo', 'defl'):
                mu_k = mu_hist[k]
                local_BTQB_mu = [B_i.T @ (Q_i @ (B_i @ mu_i)) for B_i, Q_i, mu_i in zip(B, Q, mu_k)]
                BTQB_mu = self.A_comms(x_gam_m, local_BTQB_mu, A_idcs)
                r_cg = [rhs_i - lhs_i for rhs_i, lhs_i in zip(BTQf, BTQB_mu)]
            else:  # 'ddelm'
                Au_k = apply_mat_ddelm(u_ds[k])
                r_cg = [rhs_i - lhs_i for rhs_i, lhs_i in zip(cg_rhs, Au_k)]

            # Evaluate in the exact same W M^{-1}-norm used internally by cg_nondistributed
            z_cg = M_prec(r_cg)
            true_cg_raw[k] = sum([r_i @ (z_i * w_i) for r_i, z_i, w_i in zip(r_cg, z_cg, inv_mult)]).sqrt()

            # 3b. Direct lookup of weights a^(k) (no SVD reconstruction needed!)
            a_k = a_hist[k]

            # 3c. Relative L2 solution error at iteration k
            error_ss = 0.0
            for i in range(N**2):
                y_pred = Phi_grid[i] @ a_k[i]
                error_ss += torch.sum((y_exact_list[i] - y_pred)**2)
            rel_l2_vec[k] = error_ss.sqrt() / exact_norm

            # 3d. Interface continuity & flux jumps at iteration k
            if gam_n > 0:
                cont_res_ss = 0.0
                flux_res_ss = 0.0
                for (i, nbr_i, phi_C_s, phi_C_n, phi_F_s, phi_F_n, mu_C_v, mu_F_v) in interface_pairs:
                    jump_C = (phi_C_s @ a_k[i]) - (phi_C_n @ a_k[nbr_i])
                    jump_F = (phi_F_s @ a_k[i]) - (phi_F_n @ a_k[nbr_i])
                    if mu_C_v is not None:
                        jump_C = jump_C - mu_C_v
                        jump_F = jump_F - mu_F_v
                    cont_res_ss += torch.sum(jump_C**2)
                    flux_res_ss += torch.sum(jump_F**2)

                cont_jmp_vec[k] = (cont_res_ss / gam_n).sqrt()
                flux_jmp_vec[k] = (flux_res_ss / gam_n).sqrt()
            else:
                cont_jmp_vec[k] = 0.0
                flux_jmp_vec[k] = 0.0

        # Normalize by k = 0 true residual norm ||r_0||_{W M^{-1}}
        true_rel_cg_vec = true_cg_raw / true_cg_raw[0]
        
        # ---------------------------------------------------------------------
        # 4. Relative backward error ||K a + B mu - f||_2 / ||f||_2 (final iterate)
        # ---------------------------------------------------------------------
        K = m["K"]
        a_final = m["a"]
        if solver in ('defl_geneo', 'defl'):
            mu_final = m["mu"]
            r_full = [K_i @ a_i + B_i @ mu_i - f_i for K_i, a_i, B_i, mu_i, f_i in zip(K, a_final, B, mu_final, f)]
        else:  # 'ddelm'
            B_prim, B_dual = m["B_prim"], m["B_dual"]
            u_p_final, u_d_final = m["u_p"], m["u_d"]
            r_full = [
                K_i @ a_i + Bp_i @ up_i + Bd_i @ ud_i - f_i
                for K_i, a_i, Bp_i, up_i, Bd_i, ud_i, f_i in zip(K, a_final, B_prim, u_p_final, B_dual, u_d_final, f)
            ]

        r_full_norm = sum([r_i @ r_i for r_i in r_full]).sqrt()
        f_norm = sum([f_i @ f_i for f_i in f]).sqrt()
        rel_backward_err = (r_full_norm / f_norm).item()
        print(f'rel backward err: {rel_backward_err:.4e}')
        print(f'rec  rel CG res : {rec_rel_cg_vec[-1]:.4e}')
        print(f'true rel CG res : {true_rel_cg_vec[-1]:.4e}')
        
        # ---------------------------------------------------------------------
        # 5. Compute min/max singular values and condition numbers across all subdomains
        # ---------------------------------------------------------------------
        s_max_list, s_min_list, cond_list = [], [], []
        for K_i in K:
            sv = torch.linalg.svdvals(K_i)
            s_max_list.append(sv[0].item())
            s_min_list.append(sv[-1].item())
            cond_list.append((sv[0] / sv[-1]).item())

        print(f'sigma_max range : {min(s_max_list):.4e} -- {max(s_max_list):.4e}')
        print(f'sigma_min range : {min(s_min_list):.4e} -- {max(s_min_list):.4e}')
        print(f'cond(K_i) range : {min(cond_list):.4e} -- {max(cond_list):.4e}')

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