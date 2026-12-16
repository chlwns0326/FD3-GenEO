import torch
from typing import Callable, Union, NamedTuple
from torch.func import vmap, vjp, jvp, jacrev, hessian, jacfwd
from functools import partial, wraps
import numpy as np
import runtime_constants
import time
import os, psutil, resource, sys
import base_class
from base_class import Grid, Interface, Mesh

chunk_size = runtime_constants.chunk_size
Tensor = torch.Tensor
ones = partial(torch.ones, dtype=torch.float64)
zeros = partial(torch.zeros, dtype=torch.float64)
empty = partial(torch.empty, dtype=torch.float64)
linspace = partial(torch.linspace, dtype=torch.float64)
eye = partial(torch.eye, dtype=torch.float64)

act = torch.tanh
_d_act = jacrev(act)
_dd_act = jacrev(_d_act)
d_act = vmap(_d_act)
dd_act = vmap(_dd_act)

class StokesYKDD(base_class.YKDD):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.act = act

    @base_class.nonkwargs_to_kwargs
    def define_problem_params(
            self, *,
            nu: float=1,
            target_rhs1: Callable[[Tensor], Tensor]=None,
            target_rhs2: Callable[[Tensor], Tensor]=None,
            target_bou1: Callable[[Tensor], Tensor]=None,
            target_bou2: Callable[[Tensor], Tensor]=None
        ) -> None:
        self.nu = nu
        self.target_rhs1 = target_rhs1
        self.target_rhs2 = target_rhs2
        self.target_bou1 = target_bou1
        self.target_bou2 = target_bou2

    def Lnet_x_single(self, x: Tensor, theta) -> Tensor:
        w, b = theta['w'], theta['b']
        return dd_act(x @ w + b) * torch.sum(w*w,dim=0)
    
    def fluxnet_x_single(self, x: Tensor, theta, flux_info: Tensor) -> Tensor:
        w, b = theta['w'], theta['b']
        return d_act(x @ w + b) * torch.einsum('dM, d->M', w, flux_info)
    
    def fluxnet_xa(self, x: Tensor, a: Tensor, theta, flux_info: Tensor) -> Tensor:
        return self.fluxnet_x(x, theta, flux_info) @ a

    def get_K(
            self, x_int: Tensor, x_bou: list[Interface], x_gam: list[Interface],
            theta, eps_int=1, eps_flux=1,
            add_info=None
        ) -> tuple[Tensor, tuple[int, int, int], list[tuple[int, int]]]:
        theta_u1, theta_u2, theta_p = theta['u1'], theta['u2'], theta['p']
        M_u1, M_u2, M_p = theta_u1['w'].shape[1], theta_u2['w'].shape[1], theta_p['w'].shape[1]

        A = []
        A_idcs = []
        idx = 0
        for interface in x_gam:
            A.append(
                torch.cat([
                    torch.cat([
                        self.net_x(interface.x, theta_u1),
                        zeros(interface.x.shape[0], M_u2),
                        zeros(interface.x.shape[0], M_p),
                    ], dim=1),
                    torch.cat([
                        zeros(interface.x.shape[0], M_u1),
                        self.net_x(interface.x, theta_u2),
                        zeros(interface.x.shape[0], M_p),
                    ], dim=1),
                    torch.cat([
                        self.nu*self.fluxnet_x(interface.x, theta_u1, interface.flux_info),
                        zeros(interface.x.shape[0], M_u2),
                        -interface.flux_info[:,0,None] * self.net_x(interface.x, theta_p),
                    ], dim=1)/eps_flux,
                    torch.cat([
                        zeros(interface.x.shape[0], M_u1),
                        self.nu*self.fluxnet_x(interface.x, theta_u2, interface.flux_info),
                        -interface.flux_info[:,1,None] * self.net_x(interface.x, theta_p),
                    ], dim=1)/eps_flux,
                ], dim=0)
            )
            A_idcs.append((idx, idx + A[-1].shape[0]))
            idx = A_idcs[-1][1]

        A.append(
            torch.cat([
                zeros(1, M_u1), zeros(1, M_u2),self.net_x(x_int, theta_p).mean(dim=0, keepdim=True),
            ], dim=1)/eps_int**.5,
        )

        A = torch.cat(A)
        
        K_int = torch.cat(
            [
                torch.cat([
                    -self.nu * self.Lnet_x(x_int, theta_u1),
                    zeros(x_int.shape[0], M_u2),
                    self.fluxnet_x(x_int, theta_p, torch.tensor([1, 0], dtype=torch.float64).expand(x_int.shape[0], 2)),
                ], dim=1)/eps_int,
                torch.cat([
                    zeros(x_int.shape[0], M_u1),
                    -self.nu*self.Lnet_x(x_int, theta_u2),
                    self.fluxnet_x(x_int, theta_p, torch.tensor([0, 1], dtype=torch.float64).expand(x_int.shape[0], 2)),
                ], dim=1)/eps_int,
                torch.cat([
                    self.fluxnet_x(x_int, theta_u1, torch.tensor([1, 0], dtype=torch.float64).expand(x_int.shape[0], 2)),
                    self.fluxnet_x(x_int, theta_u2, torch.tensor([0, 1], dtype=torch.float64).expand(x_int.shape[0], 2)),
                    zeros(x_int.shape[0], M_p),
                ], dim=1)/eps_int**.5,
            ]
        )

        K_bou1 = torch.cat([empty(0, M_u1)]+[self.net_x(intfc.x, theta_u1) for intfc in x_bou])
        K_bou2 = torch.cat([empty(0, M_u2)]+[self.net_x(intfc.x, theta_u2) for intfc in x_bou])
        K_bou = torch.cat(
            [
                torch.cat([
                    K_bou1,
                    zeros(K_bou1.shape[0], M_u2),
                    zeros(K_bou1.shape[0], M_p),
                ], dim=1),
                torch.cat([
                    zeros(K_bou2.shape[0], M_u1),
                    K_bou2,
                    zeros(K_bou2.shape[0], M_p),
                ], dim=1),
            ]
        )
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
                self.target_rhs1(subdomain_T(x_int))/(eps_int*N**2),
                self.target_rhs2(subdomain_T(x_int))/(eps_int*N**2),
                zeros(x_int.shape[0]),
                torch.cat([empty(0)] + [self.target_bou1(subdomain_T(intfc.x)) for intfc in x_bou]),
                torch.cat([empty(0)] + [self.target_bou2(subdomain_T(intfc.x)) for intfc in x_bou]),
                zeros(K_gam_size)
            ]
        )
        return f

    def make_apply_mat(
            self, BTUUTB: list[Tensor], mu_idcs: list[Tensor]
        ):
        def apply_mat(x: Tensor) -> Tensor:
            x_new = zeros(x.shape)
            mu_p_sum = sum([x[mu_idcs[i][-1]] for i in range(len(mu_idcs))])/len(mu_idcs)
            for i in range(len(BTUUTB)):
                x_idcs = mu_idcs[i]
                rbx = x[x_idcs]
                rbx = rbx - BTUUTB[i] @ rbx
                x_new[x_idcs] += rbx
                x_new[x_idcs[-1]] += mu_p_sum
            return x_new
        return apply_mat
       
    def A_comms(
            self, x_gam: list[list[Interface]], A: list[Tensor], A_idcs: list[list[tuple[int, int]]]
        ):
        A_recv = [zeros(A_i.shape) for A_i in A]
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
            mu_p_sum = sum([x_i[-1] for x_i in x])/len(x)
            rax = [None] * len(x)
            for i in range(len(x)):
                rax[i] = x[i] - BTUUTB[i] @ x[i]
                rax[i][-1] += mu_p_sum
            return self.A_comms(x_gam, rax, A_idcs)
        return apply_mat
    
    def get_inv_mult(self, B: list[Tensor]):
        return [torch.cat([ones(B_i.shape[1]-1)*.5, ones(1)]) for B_i in B]
        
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
            Z[key] = zeros(4*sum([intfc.x.shape[0] for intfc in x_gam[key]]) + 1, len(corners) * 2 + 1)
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
                        Z[key][idx + intfc.x.shape[0]:idx + intfc.x.shape[0]*2, cdx+1] = component
                    
                    idx += 4*intfc.x.shape[0]

                Z_cdx[key][corner] = [cdx, cdx+1]
                cdx += 2

            Z[key][-1, -1] = 1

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
                [(corner_lambdas[corner](idx, jdx)*2, corner_lambdas[corner](idx, jdx)*2+1) for corner in C[bou_type]],
                dtype=torch.long
            ).flatten()
            Z_idcs[i] = torch.cat([Z_idcs[i], torch.arange(1, 2)*(2*(N-1)**2 + i)])
            Z_col_idcs_list[i] = Z_col_idcs[bou_type]
            Z_cdx_list[i] = Z_cdx[bou_type]

        del Z, Z_col_idcs, Z_cdx, C
        return (Z_list, Z_idcs), 2*(N-1)**2 + N**2, (Z_col_idcs_list, Z_cdx_list)
        
    def get_additive_Schwarz(
            self, keys: list[tuple[str, int]],
            x_gam: list[list[Interface]], A_idcs: list[list[tuple[int, int]]],
            BTUUTB: list[Tensor]
        ):
        loc_times = [0] * 2
        pre_time_start = time.time()
        
        Z_col_idcs = [[] for _ in range(len(x_gam))]
        for i in range(len(x_gam)):
            col_idx = 0
            for intfc in x_gam[i]:
                Z_col_idcs[i].append(torch.arange(4*intfc.x.shape[0]) + col_idx)
                col_idx += 4*intfc.x.shape[0]

        As = self.Z_comms(
                x_gam,
                [torch.eye(BTUUTB_i.shape[0], dtype=torch.float64) - BTUUTB_i for BTUUTB_i in BTUUTB],
                A_idcs, Z_col_idcs
            )
        
        for one_As in As: one_As[-1, -1] += 1/len(x_gam)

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
            As[i] = None  # Drop dense block reference immediately
                            
            mid_time_end = time.time()
            # Virtual wall clock time
            if mid_time_end - mid_time_start > loc_times[1]: 
                loc_times[1] = mid_time_end - mid_time_start
        
        del As, As_eig_, Z_col_idcs
        
        return As_eig, loc_times

    def get_prim_prob(
        self, Z_glob_size: int, Z_idcs: list[Tensor], BPB_cor: list[Tensor]
        ):
        prim_prob = zeros(Z_glob_size, Z_glob_size)
        for i in range(len(BPB_cor)):
            idcs = torch.cartesian_prod(Z_idcs[i], Z_idcs[i])
            prim_prob[idcs[:, 0], idcs[:, 1]] += BPB_cor[i].reshape(-1)

        pressure_idcs = torch.tensor([Z_idcs_i[-1] for Z_idcs_i in Z_idcs], dtype=torch.long)
        idcs = torch.cartesian_prod(pressure_idcs, pressure_idcs)
        prim_prob[idcs[:, 0], idcs[:, 1]] += torch.ones(idcs.shape[0], dtype=torch.float64)/len(Z_idcs)
        return prim_prob

    def get_K_xco_ddelm(
            self, mesh: Mesh, bou_type: str,
            x_int: Tensor, x_bou: list[Interface], x_gam: list[Interface],
            theta, eps_int=1, eps_flux=1
        ) -> tuple[Tensor, tuple[int, int, int], list[tuple[int, int]]]:
        N = mesh.N
        theta_u1, theta_u2, theta_p = theta['u1'], theta['u2'], theta['p']
        M_u1, M_u2, M_p = theta_u1['w'].shape[1], theta_u2['w'].shape[1], theta_p['w'].shape[1]

        K_int = torch.cat(
            [
                torch.cat([
                    -self.nu * self.Lnet_x(x_int, theta_u1),
                    zeros(x_int.shape[0], M_u2),
                    self.fluxnet_x(x_int, theta_p, torch.tensor([1, 0], dtype=torch.float64).expand(x_int.shape[0], 2)),
                ], dim=1)/eps_int,
                torch.cat([
                    zeros(x_int.shape[0], M_u1),
                    -self.nu*self.Lnet_x(x_int, theta_u2),
                    self.fluxnet_x(x_int, theta_p, torch.tensor([0, 1], dtype=torch.float64).expand(x_int.shape[0], 2)),
                ], dim=1)/eps_int,
                torch.cat([
                    self.fluxnet_x(x_int, theta_u1, torch.tensor([1, 0], dtype=torch.float64).expand(x_int.shape[0], 2)),
                    self.fluxnet_x(x_int, theta_u2, torch.tensor([0, 1], dtype=torch.float64).expand(x_int.shape[0], 2)),
                    zeros(x_int.shape[0], M_p),
                ], dim=1)/eps_int**.5,
                torch.cat([
                    zeros(1, M_u1),
                    zeros(1, M_u2),
                    self.net_x(x_int, theta_p).mean(dim=0, keepdim=True),
                ], dim=1)/eps_int**.5 if bou_type=='ul' or bou_type=='urdl' else empty(0, M_u1+M_u2+M_p),
            ]
        )

        K_bou1 = torch.cat([empty(0, M_u1)]+[self.net_x(intfc.x, theta_u1) for intfc in x_bou])
        K_bou2 = torch.cat([empty(0, M_u2)]+[self.net_x(intfc.x, theta_u2) for intfc in x_bou])
        K_bou = torch.cat(
            [
                torch.cat([
                    K_bou1,
                    zeros(K_bou1.shape[0], M_u2),
                    zeros(K_bou1.shape[0], M_p),
                ], dim=1),
                torch.cat([
                    zeros(K_bou2.shape[0], M_u1),
                    K_bou2,
                    zeros(K_bou2.shape[0], M_p),
                ], dim=1),
            ]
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
            phi_c = torch.cat([
                torch.cat([
                    self.net_x(intfc.x, theta_u1),
                    zeros(intfc.x.shape[0], M_u2),
                    zeros(intfc.x.shape[0], M_p),
                ], dim=1),
                torch.cat([
                    zeros(intfc.x.shape[0], M_u1),
                    self.net_x(intfc.x, theta_u2),
                    zeros(intfc.x.shape[0], M_p),
                ], dim=1),
            ])
            phi_f = torch.cat([
                torch.cat([
                    self.nu*self.fluxnet_x(intfc.x, theta_u1, intfc.flux_info),
                    zeros(intfc.x.shape[0], M_u2),
                    -intfc.flux_info[:,0,None] * self.net_x(intfc.x, theta_p),
                ], dim=1)/eps_flux,
                torch.cat([
                    zeros(intfc.x.shape[0], M_u1),
                    self.nu*self.fluxnet_x(intfc.x, theta_u2, intfc.flux_info),
                    -intfc.flux_info[:,1,None] * self.net_x(intfc.x, theta_p),
                ], dim=1)/eps_flux,
            ])

            A.append(phi_f*(-1 if intfc.tag in 'ul' else 1))

            phi_f_c = torch.cat([phi_f[:intfc.x.shape[0]].mean(0, keepdims=True), phi_f[intfc.x.shape[0]:].mean(0, keepdims=True)])
            A_c.append(phi_f_c*(-1 if intfc.tag in 'ul' else 1))

            A_idcs.append((idx, idx + A[-1].shape[0]))
            A_c_idcs.append((idx_c, idx_c + A_c[-1].shape[0]))
            idx = A_idcs[-1][1]
            idx_c = A_c_idcs[-1][1]

            K_gam.append(phi_c)
            BT_idcs.append((BT_idx, BT_idx + K_gam[-1].shape[0]))
            BT_idx = BT_idcs[-1][1]

        K_gam.append(
            torch.cat([
                zeros(1, M_u1),
                zeros(1, M_u2),
                self.net_x(x_int, theta_p).mean(dim=0, keepdim=True),
            ], dim=1)/eps_int**.5,
        )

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
            'ul' : lambda i, j: [((i-1)*(N-1) + (j-1))*2, ((i-1)*(N-1) + (j-1))*2 + 1],
            'ur' : lambda i, j: [((i-1)*(N-1) + j)*2, ((i-1)*(N-1) + j)*2 + 1],
            'dl' : lambda i, j: [(i*(N-1) + (j-1))*2, (i*(N-1) + (j-1))*2 + 1],
            'dr' : lambda i, j: [(i*(N-1) + j)*2, (i*(N-1) + j)*2 + 1],
        }

        corners = []
        for corner in all_corners:
            if not set(bou_type) & set(corner):
                corners.append(corner)

        K_corners = []
        Z_idcs = []
        for corner in corners:
            x_cor = x_corner[corner]
            K_corner1 = torch.cat([
                self.net_x(x_cor, theta_u1),
                zeros(1, M_u2),
                zeros(1, M_p),
            ], dim=1)
            K_corner2 = torch.cat([
                zeros(1, M_u1),
                self.net_x(x_cor, theta_u2),
                zeros(1, M_p),
            ], dim=1)
            K_corners.extend([K_corner1, K_corner2])
            Z_idcs.append(corner_lambdas[corner])

            idx = 0
            for intfc in x_gam:
                if intfc.tag in corner:
                    n = intfc.x.shape[0] + (end_edge[intfc.tag] in bou_type) + (start_edge[intfc.tag] in bou_type)
                    component = linspace(1, 0, n)[:intfc.x.shape[0]]
                    component = component if start_edge[intfc.tag] in corner else component.flip(0)
                    K_gam[idx:idx+intfc.x.shape[0]] -= K_corner1 * component.unsqueeze(1)
                    K_gam[idx+intfc.x.shape[0]:idx+2*intfc.x.shape[0]] -= K_corner2 * component.unsqueeze(1)
                idx += 2*intfc.x.shape[0]

        K_corner = torch.cat([
            zeros(1, M_u1),
            zeros(1, M_u2),
            self.net_x(x_int, theta_p).mean(dim=0, keepdim=True),
        ], dim=1)/eps_int**.5
        K_corners.append(K_corner)
        Z_idcs.append(lambda i, j: [2*(N-1)**2 + N*i + j])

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
                self.target_rhs1(subdomain_T(x_int))/(eps_int*N**2),
                self.target_rhs2(subdomain_T(x_int))/(eps_int*N**2),
                zeros(x_int.shape[0]),
                zeros(1) if bou_type == 'ul' or bou_type == 'urdl' else empty(0),
                torch.cat([empty(0)] + [self.target_bou1(subdomain_T(intfc.x)) for intfc in x_bou]),
                torch.cat([empty(0)] + [self.target_bou2(subdomain_T(intfc.x)) for intfc in x_bou]),
                zeros(K_cor_size),
                zeros(K_gam_size),
            ]
        )
        return f
    
    def get_inv_mult_xco_ddelm(self, B: list[Tensor], x_gam: list[list[Interface]]):
        return [torch.cat([ones(B_i.shape[1]-1)*.5, ones(1)]) for B_i in B]
         
    @torch.no_grad()
    def compute_errors(
        self,
        grid: Grid,
        theta_list,
        a: list[Tensor],
        error_n: int,
        target: dict[str, Union[Callable[[Tensor], Tensor], float]],
    ):
        """
        Computes and reports all solution errors, PDE/BC residuals, interface jumps,
        and weight norms for StokesYKDD using only `grid`, `theta_list`, `a`, and `target`.
        *`target` expects keys 
        `'nu', 
        'exact1'`, `'exact2'`, `'pressure'`, `'exact_grad1'`, `'exact_grad2'`, 
        and optionally `'rhs1'`, `'rhs2'`, `'bou1'`, `'bou2'`
        —falling back automatically to 
        `self.target_rhs1`, `self.target_rhs2`, `self.target_bou1`, `self.target_bou2` 
        if not in `target`.*
        """
        N = grid.N
        nu = target['nu']
        device = a[0].device
        dtype = a[0].dtype

        # Split flat weight vectors a[i] into {'u1', 'u2', 'p'} slices if not already dicts
        if isinstance(a[0], dict):
            a_dict = a
        else:
            a_dict = []
            for i in range(N**2):
                M_u1 = theta_list[i].theta['u1']['w'].shape[1]
                M_u2 = theta_list[i].theta['u2']['w'].shape[1]
                a_dict.append({
                    'u1': a[i][:M_u1],
                    'u2': a[i][M_u1 : M_u1 + M_u2],
                    'p': a[i][M_u1 + M_u2 :],
                })

        error_x = linspace(0, 1, error_n + 1).to(dtype=dtype, device=device)
        error_grid = torch.cartesian_prod(error_x, error_x)
        int_points = error_grid.reshape(error_n + 1, error_n + 1, 2)[1:-1, 1:-1].reshape(-1, 2)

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
        e1_int = flux_vec['d'].expand(int_points.shape[0], 2)
        e2_int = flux_vec['r'].expand(int_points.shape[0], 2)

        exact_ss = {'u1': 0.0, 'u2': 0.0, 'p': 0.0}
        error_ss = {'u1': 0.0, 'u2': 0.0, 'p': 0.0}
        ss_n = {'u1': 0, 'u2': 0, 'p': 0}

        exact_grad_ss = {'u1': 0.0, 'u2': 0.0}
        error_grad_ss = {'u1': 0.0, 'u2': 0.0}
        grad_n = {'u1': 0, 'u2': 0}

        int_res_ss, int_res_n = 0.0, 0
        div_res_ss, div_res_n = 0.0, 0
        cont_u_ss, cont_p_ss, trac_ss, gam_n = 0.0, 0.0, 0.0, 0

        pde_res_vec, div_res_vec, bc_res_vec = [], [], []
        cont_u_vec, cont_p_vec, trac_vec = [], [], []

        bou1_fn = target.get('bou1', getattr(self, 'target_bou1', None))
        bou2_fn = target.get('bou2', getattr(self, 'target_bou2', None))
        rhs1_fn = target.get('rhs1', getattr(self, 'target_rhs1', None))
        rhs2_fn = target.get('rhs2', getattr(self, 'target_rhs2', None))

        # Pass 1: Velocities, gradients, PDE/div/BC residuals, interface jumps, and pressure sums
        yp_exact_sum = 0.0
        yp_sum = 0.0
        yp_exact_cache = []
        yp_pred_cache = []

        for i in range(N**2):
            theta = theta_list[i].theta
            ai = a_dict[i]
            idx, jdx = i // N, i % N
            bou_type = ('u' if idx == 0 else '') + ('r' if jdx == N - 1 else '') + \
                       ('d' if idx == N - 1 else '') + ('l' if jdx == 0 else '')
            x_gam_edges = 'urdl'.translate(str.maketrans('', '', bou_type))
            subdomain_T = lambda x: (x + torch.tensor([idx, jdx], dtype=dtype, device=device)) / N

            # 1. Velocity L2 errors (u1, u2)
            y_ex1 = target['exact1'](subdomain_T(error_grid))
            y_err1 = y_ex1 - self.net_xa(error_grid, ai['u1'], theta['u1'])
            exact_ss['u1'] += torch.sum(y_ex1**2)
            error_ss['u1'] += torch.sum(y_err1**2)
            ss_n['u1'] += y_ex1.shape[0]

            y_ex2 = target['exact2'](subdomain_T(error_grid))
            y_err2 = y_ex2 - self.net_xa(error_grid, ai['u2'], theta['u2'])
            exact_ss['u2'] += torch.sum(y_ex2**2)
            error_ss['u2'] += torch.sum(y_err2**2)
            ss_n['u2'] += y_ex2.shape[0]

            # Accumulate pressure values for global mean subtraction in Pass 2
            y_exp = target['pressure'](subdomain_T(error_grid))
            yp = self.net_xa(error_grid, ai['p'], theta['p']) * N
            yp_exact_sum += torch.sum(y_exp)
            yp_sum += torch.sum(yp)
            ss_n['p'] += y_exp.shape[0]
            yp_exact_cache.append(y_exp)
            yp_pred_cache.append(yp)

            # 2. Velocity gradient errors for H1 (interior + interface points)
            for pts_g in ([int_points, torch.cat([x_bou[e] for e in x_gam_edges], dim=0)] if len(x_gam_edges) > 0 else [int_points]):
                y_g1 = self.dx_net_xa(pts_g, ai['u1'], theta['u1']) * N
                y_ex_g1 = target['exact_grad1'](subdomain_T(pts_g))
                exact_grad_ss['u1'] += torch.sum(y_ex_g1**2)
                error_grad_ss['u1'] += torch.sum((y_g1 - y_ex_g1)**2)
                grad_n['u1'] += y_ex_g1.shape[0]

                y_g2 = self.dx_net_xa(pts_g, ai['u2'], theta['u2']) * N
                y_ex_g2 = target['exact_grad2'](subdomain_T(pts_g))
                exact_grad_ss['u2'] += torch.sum(y_ex_g2**2)
                error_grad_ss['u2'] += torch.sum((y_g2 - y_ex_g2)**2)
                grad_n['u2'] += y_ex_g2.shape[0]

            # 3. Interior Momentum PDE residual ||-nu * Laplacian(u) + grad(p) - f||_2
            Lu1 = -(N**2) * nu * self.Lnet_xa(int_points, ai['u1'], theta['u1']) + \
                  (N**2) * self.fluxnet_xa(int_points, ai['p'], theta['p'], e1_int)
            Lu2 = -(N**2) * nu * self.Lnet_xa(int_points, ai['u2'], theta['u2']) + \
                  (N**2) * self.fluxnet_xa(int_points, ai['p'], theta['p'], e2_int)
            f1 = rhs1_fn(subdomain_T(int_points))
            f2 = rhs2_fn(subdomain_T(int_points))
            local_pde_ss = torch.sum((Lu1 - f1)**2) + torch.sum((Lu2 - f2)**2)
            int_res_ss += local_pde_ss
            int_res_n += int_points.shape[0]
            pde_res_vec.append(local_pde_ss.sqrt())

            # 3b. Velocity divergence residual ||div(u)||_2
            div_u = N * (
                self.fluxnet_xa(int_points, ai['u1'], theta['u1'], e1_int) +
                self.fluxnet_xa(int_points, ai['u2'], theta['u2'], e2_int)
            )
            local_div_ss = torch.sum(div_u**2)
            div_res_ss += local_div_ss
            div_res_n += int_points.shape[0]
            div_res_vec.append(local_div_ss.sqrt())

            # 3c. Boundary velocity residual ||u - g||_2
            if len(bou_type) > 0 and bou1_fn is not None and bou2_fn is not None:
                bc_parts = []
                for edge in bou_type:
                    pts_e = x_bou[edge]
                    bc_parts.append(self.net_xa(pts_e, ai['u1'], theta['u1']) - bou1_fn(subdomain_T(pts_e)))
                    bc_parts.append(self.net_xa(pts_e, ai['u2'], theta['u2']) - bou2_fn(subdomain_T(pts_e)))
                bc_res_vec.append(torch.linalg.vector_norm(torch.cat(bc_parts, dim=0)))

            # 4. Interface jumps: velocity ||[u]||, pressure ||[p]||, traction ||[sigma(u,p) n]||
            for edge in ('d', 'r'):
                if edge in x_gam_edges:
                    nbr_i = i + nbr_offset[edge]
                    theta_nbr = theta_list[nbr_i].theta
                    ai_nbr = a_dict[nbr_i]
                    pts_s = x_bou[edge]
                    pts_n = x_bou[opp_edge[edge]]
                    f_info = flux_vec[edge].expand(pts_s.shape[0], 2)

                    # Velocity continuity jump [u1], [u2]
                    jmp_u1 = self.net_xa(pts_s, ai['u1'], theta['u1']) - self.net_xa(pts_n, ai_nbr['u1'], theta_nbr['u1'])
                    jmp_u2 = self.net_xa(pts_s, ai['u2'], theta['u2']) - self.net_xa(pts_n, ai_nbr['u2'], theta_nbr['u2'])
                    local_cu_ss = torch.sum(jmp_u1**2) + torch.sum(jmp_u2**2)

                    # Pressure continuity jump [p] (scaled by N to physical pressure units)
                    p_s = N * self.net_xa(pts_s, ai['p'], theta['p'])
                    p_n = N * self.net_xa(pts_n, ai_nbr['p'], theta_nbr['p'])
                    jmp_p = p_s - p_n
                    local_cp_ss = torch.sum(jmp_p**2)

                    # Traction (normal stress) jump [(nu * du/dn - p * n)]
                    t1_s = N * nu * self.fluxnet_xa(pts_s, ai['u1'], theta['u1'], f_info) - f_info[:, 0] * p_s
                    t1_n = N * nu * self.fluxnet_xa(pts_n, ai_nbr['u1'], theta_nbr['u1'], f_info) - f_info[:, 0] * p_n
                    t2_s = N * nu * self.fluxnet_xa(pts_s, ai['u2'], theta['u2'], f_info) - f_info[:, 1] * p_s
                    t2_n = N * nu * self.fluxnet_xa(pts_n, ai_nbr['u2'], theta_nbr['u2'], f_info) - f_info[:, 1] * p_n
                    local_tr_ss = torch.sum((t1_s - t1_n)**2) + torch.sum((t2_s - t2_n)**2)

                    cont_u_ss += local_cu_ss
                    cont_p_ss += local_cp_ss
                    trac_ss += local_tr_ss
                    gam_n += pts_s.shape[0]

                    cont_u_vec.append(local_cu_ss.sqrt())
                    cont_p_vec.append(local_cp_ss.sqrt())
                    trac_vec.append(local_tr_ss.sqrt())    
                    
        # Pass 2: Zero-mean pressure L2 error using cached pressure evaluations
        y_exactp_mean = yp_exact_sum / ss_n['p']
        yp_mean = yp_sum / ss_n['p']
        for y_exp, yp in zip(yp_exact_cache, yp_pred_cache):
            y_exp_zm = y_exp - y_exactp_mean
            y_errp = y_exp_zm - (yp - yp_mean)
            exact_ss['p'] += torch.sum(y_exp_zm**2)
            error_ss['p'] += torch.sum(y_errp**2)

        # Compute summary metrics
        rel_l2_u1 = (error_ss['u1'] / exact_ss['u1']).sqrt()
        rel_l2_u2 = (error_ss['u2'] / exact_ss['u2']).sqrt()
        rel_l2_u = ((error_ss['u1'] + error_ss['u2']) / (exact_ss['u1'] + exact_ss['u2'])).sqrt()
        rel_l2_p = (error_ss['p'] / exact_ss['p']).sqrt()

        abs_l2_u1 = (error_ss['u1'] / ss_n['u1']).sqrt()
        abs_l2_u2 = (error_ss['u2'] / ss_n['u2']).sqrt()
        abs_l2_u = ((error_ss['u1'] + error_ss['u2']) / (ss_n['u1'] + ss_n['u2'])).sqrt()
        abs_l2_p = (error_ss['p'] / ss_n['p']).sqrt()

        rel_h1_u1 = ((error_ss['u1'] / ss_n['u1'] + error_grad_ss['u1'] / grad_n['u1']) /
                     (exact_ss['u1'] / ss_n['u1'] + exact_grad_ss['u1'] / grad_n['u1'])).sqrt()
        rel_h1_u2 = ((error_ss['u2'] / ss_n['u2'] + error_grad_ss['u2'] / grad_n['u2']) /
                     (exact_ss['u2'] / ss_n['u2'] + exact_grad_ss['u2'] / grad_n['u2'])).sqrt()

        int_res = (int_res_ss / int_res_n).sqrt()
        div_res = (div_res_ss / div_res_n).sqrt()
        cont_u_res = (cont_u_ss / gam_n).sqrt() if gam_n > 0 else torch.tensor(0.0, device=device)
        cont_p_res = (cont_p_ss / gam_n).sqrt() if gam_n > 0 else torch.tensor(0.0, device=device)
        trac_res = (trac_ss / gam_n).sqrt() if gam_n > 0 else torch.tensor(0.0, device=device)

        max_pde_res = torch.stack(pde_res_vec).max()
        max_div_res = torch.stack(div_res_vec).max()
        max_bc_res = torch.stack(bc_res_vec).max() if len(bc_res_vec) > 0 else torch.tensor(0.0, device=device)
        max_cont_u = torch.stack(cont_u_vec).max() if len(cont_u_vec) > 0 else torch.tensor(0.0, device=device)
        max_cont_p = torch.stack(cont_p_vec).max() if len(cont_p_vec) > 0 else torch.tensor(0.0, device=device)
        max_trac = torch.stack(trac_vec).max() if len(trac_vec) > 0 else torch.tensor(0.0, device=device)

        # Component-wise and total weight norms
        a_u1_norm = sum([ai['u1'] @ ai['u1'] for ai in a_dict]).sqrt()
        a_u2_norm = sum([ai['u2'] @ ai['u2'] for ai in a_dict]).sqrt()
        a_p_norm = sum([ai['p'] @ ai['p'] for ai in a_dict]).sqrt()
        a_norm = (a_u1_norm**2 + a_u2_norm**2 + a_p_norm**2).sqrt()

        out_lines = [
            f'rel l2 err (u1)  : {rel_l2_u1:.4e} | (u2): {rel_l2_u2:.4e} | (u): {rel_l2_u:.4e}',
            f'rel l2 err (p)   : {rel_l2_p:.4e}',
            f'abs l2 err (u1)  : {abs_l2_u1:.4e} | (u2): {abs_l2_u2:.4e} | (u): {abs_l2_u:.4e}',
            f'abs l2 err (p)   : {abs_l2_p:.4e}',
            f'rel h1 err (u1)  : {rel_h1_u1:.4e} | (u2): {rel_h1_u2:.4e}',
            f'interior res     : {int_res:.4e}',
            f'div(u) res       : {div_res:.4e}',
            f'cont jump [u]    : {cont_u_res:.4e}',
            f'cont jump [p]    : {cont_p_res:.4e}',
            f'traction jump    : {trac_res:.4e}',
            f'max local PDE    : {max_pde_res:.4e}',
            f'max local div(u) : {max_div_res:.4e}',
            f'max local BC     : {max_bc_res:.4e}',
            f'max jump [u]     : {max_cont_u:.4e}',
            f'max jump [p]     : {max_cont_p:.4e}',
            f'max trac jump    : {max_trac:.4e}',
            f'weight norm ||a||: {a_norm:.4e} (u1: {a_u1_norm:.4e} | u2: {a_u2_norm:.4e} | p: {a_p_norm:.4e})',
        ]
        print('\n'.join(out_lines))
        
    @torch.no_grad()
    def compute_cg_history_vectors(
        self,
        grid: Grid,
        theta_list,
        error_n: int,
        target: dict[str, Callable[[Tensor], Tensor]],
        cg_hist: dict,
        a_hist: list[list[Tensor]],
        mu_hist,
        m: dict,
        solver: str = 'defl_geneo',
        target_mu: Callable[[Tensor, Tensor], Tensor] = None,
    ) -> dict[str, Union[Tensor, float]]:
        """
        Generalized CG trajectory vector generator for StokesYKDD across all 3 solvers
        ('defl_geneo', 'defl', and 'ddelm').
        """
        N = grid.N
        num_steps = len(cg_hist["iters"])
        assert len(a_hist) == num_steps, f"Expected len(a_hist) == {num_steps}, got {len(a_hist)}"

        Q, f = m["Q"], m["f"]
        x_gam_m, inv_mult = m["x_gam"], m["inv_mult"]

        device = f[0].device
        dtype = f[0].dtype

        # ---------------------------------------------------------------------
        # 1. Precompute static CG RHS operator/vectors per solver type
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

        # ---------------------------------------------------------------------
        # 2. Precompute spatial basis matrices & exact targets ONCE
        # ---------------------------------------------------------------------
        error_x = linspace(0, 1, error_n + 1).to(dtype=dtype, device=device)
        error_grid = torch.cartesian_prod(error_x, error_x)
        int_points = error_grid.reshape(error_n + 1, error_n + 1, 2)[1:-1, 1:-1].reshape(-1, 2)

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
        e1_int = flux_vec['d'].expand(int_points.size(0), 2)
        e2_int = flux_vec['r'].expand(int_points.size(0), 2)

        # Component slice sizes per subdomain
        split_sizes = []
        for i in range(N**2):
            M_u1 = theta_list[i].theta['u1']['w'].size(1)
            M_u2 = theta_list[i].theta['u2']['w'].size(1)
            split_sizes.append((M_u1, M_u1 + M_u2))

        # Precompute interior/grid basis matrices for u1, u2, p and divergence
        Phi_u1_grid, Phi_u2_grid, Phi_p_grid = [], [], []
        Phi_dx_u1_int, Phi_dy_u2_int = [], []
        y_ex_u1_list, y_ex_u2_list, y_ex_p_list = [], [], []

        exact_u_ss = 0.0
        yp_exact_sum = 0.0
        p_total_pts = 0
        div_total_pts = N**2 * int_points.size(0)

        for i in range(N**2):
            theta = theta_list[i].theta
            idx, jdx = i // N, i % N
            subdomain_T = lambda x: (x + torch.tensor([idx, jdx], dtype=dtype, device=device)) / N

            Phi_u1_grid.append(self.net_x(error_grid, theta['u1']))
            Phi_u2_grid.append(self.net_x(error_grid, theta['u2']))
            # Physical pressure is scaled by N
            Phi_p_grid.append(N * self.net_x(error_grid, theta['p']))

            Phi_dx_u1_int.append(N * self.fluxnet_x(int_points, theta['u1'], e1_int))
            Phi_dy_u2_int.append(N * self.fluxnet_x(int_points, theta['u2'], e2_int))

            y_ex1 = target['exact1'](subdomain_T(error_grid))
            y_ex2 = target['exact2'](subdomain_T(error_grid))
            y_exp = target['pressure'](subdomain_T(error_grid))

            y_ex_u1_list.append(y_ex1)
            y_ex_u2_list.append(y_ex2)
            y_ex_p_list.append(y_exp)

            exact_u_ss += torch.sum(y_ex1**2) + torch.sum(y_ex2**2)
            yp_exact_sum += torch.sum(y_exp)
            p_total_pts += y_exp.size(0)

        exact_u_norm = exact_u_ss.sqrt()
        y_exactp_mean = yp_exact_sum / p_total_pts
        y_ex_p_zm_list = [y_exp - y_exactp_mean for y_exp in y_ex_p_list]
        exact_p_norm = sum([torch.sum(y_zm**2) for y_zm in y_ex_p_zm_list]).sqrt()

        # Precompute interface basis pairs for ('d', 'r') edges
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
                    pts_s = x_bou[edge]
                    pts_n = x_bou[opp_edge[edge]]
                    f_info = flux_vec[edge].expand(pts_s.size(0), 2)
                    nx = f_info[:, 0:1]
                    ny = f_info[:, 1:2]

                    # Velocity continuity basis
                    phi_u1_s = self.net_x(pts_s, theta['u1'])
                    phi_u1_n = self.net_x(pts_n, theta_nbr['u1'])
                    phi_u2_s = self.net_x(pts_s, theta['u2'])
                    phi_u2_n = self.net_x(pts_n, theta_nbr['u2'])

                    # Pressure continuity basis (scaled by N)
                    phi_p_s = N * self.net_x(pts_s, theta['p'])
                    phi_p_n = N * self.net_x(pts_n, theta_nbr['p'])

                    # Traction basis: nu * du/dn - p * n
                    phi_t1_u1_s = N * self.nu * self.fluxnet_x(pts_s, theta['u1'], f_info)
                    phi_t1_p_s = -nx * phi_p_s
                    phi_t1_u1_n = N * self.nu * self.fluxnet_x(pts_n, theta_nbr['u1'], f_info)
                    phi_t1_p_n = -nx * phi_p_n

                    phi_t2_u2_s = N * self.nu * self.fluxnet_x(pts_s, theta['u2'], f_info)
                    phi_t2_p_s = -ny * phi_p_s
                    phi_t2_u2_n = N * self.nu * self.fluxnet_x(pts_n, theta_nbr['u2'], f_info)
                    phi_t2_p_n = -ny * phi_p_n

                    mu_C_val, mu_F_val = (None, None)
                    if target_mu is not None:
                        mu_C_val, mu_F_val = target_mu(subdomain_T(pts_s), f_info).chunk(2)

                    interface_pairs.append((
                        i, nbr_i,
                        phi_u1_s, phi_u1_n, phi_u2_s, phi_u2_n,
                        phi_p_s, phi_p_n,
                        phi_t1_u1_s, phi_t1_p_s, phi_t1_u1_n, phi_t1_p_n,
                        phi_t2_u2_s, phi_t2_p_s, phi_t2_u2_n, phi_t2_p_n,
                        mu_C_val, mu_F_val,
                    ))
                    gam_n += pts_s.size(0)

        # ---------------------------------------------------------------------
        # 3. Loop over CG iterations k = 0 ... num_iter
        # ---------------------------------------------------------------------
        iters_vec = torch.tensor(cg_hist["iters"], dtype=dtype, device=device)
        times_vec = torch.tensor(cg_hist["times"], dtype=dtype, device=device)
        rec_cg_vec = torch.tensor(cg_hist["cg_res"], dtype=dtype, device=device)

        rec_rel_cg_vec = torch.empty(num_steps, dtype=dtype, device=device)
        true_cg_raw = torch.empty(num_steps, dtype=dtype, device=device)
        rel_l2_vec_u = torch.empty(num_steps, dtype=dtype, device=device)
        rel_l2_vec_p = torch.empty(num_steps, dtype=dtype, device=device)
        abs_l2_div_vec = torch.empty(num_steps, dtype=dtype, device=device)
        cont_jmp_vec_u = torch.empty(num_steps, dtype=dtype, device=device)
        cont_jmp_vec_p = torch.empty(num_steps, dtype=dtype, device=device)
        flux_jmp_vec = torch.empty(num_steps, dtype=dtype, device=device)

        r0_rec = rec_cg_vec.select(0, 0)
        M_prec = m["M"]

        for k in range(num_steps):
            rec_rel_cg_vec[k] = rec_cg_vec[k] / r0_rec

            # 3a. True CG residual in W M^{-1}-norm
            if solver in ('defl_geneo', 'defl'):
                mu_k = mu_hist[k]
                local_BTQB_mu = [B_i.T @ (Q_i @ (B_i @ mu_i)) for B_i, Q_i, mu_i in zip(B, Q, mu_k)]
                BTQB_mu = self.A_comms(x_gam_m, local_BTQB_mu, A_idcs)
                r_cg = [rhs_i - lhs_i for rhs_i, lhs_i in zip(BTQf, BTQB_mu)]
            else:  # 'ddelm'
                Au_k = apply_mat_ddelm(u_ds[k])
                r_cg = [rhs_i - lhs_i for rhs_i, lhs_i in zip(cg_rhs, Au_k)]

            z_cg = M_prec(r_cg)
            true_cg_raw[k] = sum([r_i @ (z_i * w_i) for r_i, z_i, w_i in zip(r_cg, z_cg, inv_mult)]).sqrt()

            # 3b. Split weights a^(k) into u1, u2, p components
            a_k = a_hist[k]
            a_u1_k, a_u2_k, a_p_k = [], [], []
            for i in range(N**2):
                s1, s2 = split_sizes[i]
                a_u1_k.append(a_k[i][:s1])
                a_u2_k.append(a_k[i][s1:s2])
                a_p_k.append(a_k[i][s2:])
                
            # 3c. Relative L2 error for velocity u=(u1, u2), zero-mean pressure p, and RMS ||div(u)||
            err_u_ss = 0.0
            div_ss = 0.0
            yp_k_list = []
            yp_k_sum = 0.0

            for i in range(N**2):
                u1_pred = Phi_u1_grid[i] @ a_u1_k[i]
                u2_pred = Phi_u2_grid[i] @ a_u2_k[i]
                err_u_ss += torch.sum((y_ex_u1_list[i] - u1_pred)**2) + torch.sum((y_ex_u2_list[i] - u2_pred)**2)

                yp_i = Phi_p_grid[i] @ a_p_k[i]
                yp_k_list.append(yp_i)
                yp_k_sum += torch.sum(yp_i)

                div_i = (Phi_dx_u1_int[i] @ a_u1_k[i]) + (Phi_dy_u2_int[i] @ a_u2_k[i])
                div_ss += torch.sum(div_i**2)

            rel_l2_vec_u[k] = err_u_ss.sqrt() / exact_u_norm
            abs_l2_div_vec[k] = (div_ss / div_total_pts).sqrt()

            yp_k_mean = yp_k_sum / p_total_pts
            err_p_ss = sum([
                torch.sum((y_zm - (yp_i - yp_k_mean))**2)
                for y_zm, yp_i in zip(y_ex_p_zm_list, yp_k_list)
            ])
            rel_l2_vec_p[k] = err_p_ss.sqrt() / exact_p_norm

            # 3d. Interface continuity jumps ([u], [p]) and traction jump ([sigma(u,p) n])
            if gam_n > 0:
                cu_ss = 0.0
                cp_ss = 0.0
                tr_ss = 0.0
                for (
                    i, nbr_i,
                    phi_u1_s, phi_u1_n, phi_u2_s, phi_u2_n,
                    phi_p_s, phi_p_n,
                    phi_t1_u1_s, phi_t1_p_s, phi_t1_u1_n, phi_t1_p_n,
                    phi_t2_u2_s, phi_t2_p_s, phi_t2_u2_n, phi_t2_p_n,
                    mu_C_v, mu_F_v,
                ) in interface_pairs:
                    jmp_u1 = (phi_u1_s @ a_u1_k[i]) - (phi_u1_n @ a_u1_k[nbr_i])
                    jmp_u2 = (phi_u2_s @ a_u2_k[i]) - (phi_u2_n @ a_u2_k[nbr_i])
                    jmp_p = (phi_p_s @ a_p_k[i]) - (phi_p_n @ a_p_k[nbr_i])

                    jmp_t1 = (phi_t1_u1_s @ a_u1_k[i] + phi_t1_p_s @ a_p_k[i]) - \
                             (phi_t1_u1_n @ a_u1_k[nbr_i] + phi_t1_p_n @ a_p_k[nbr_i])
                    jmp_t2 = (phi_t2_u2_s @ a_u2_k[i] + phi_t2_p_s @ a_p_k[i]) - \
                             (phi_t2_u2_n @ a_u2_k[nbr_i] + phi_t2_p_n @ a_p_k[nbr_i])

                    if mu_C_v is not None:
                        jmp_u1 = jmp_u1 - mu_C_v
                        jmp_t1 = jmp_t1 - mu_F_v

                    cu_ss += torch.sum(jmp_u1**2) + torch.sum(jmp_u2**2)
                    cp_ss += torch.sum(jmp_p**2)
                    tr_ss += torch.sum(jmp_t1**2) + torch.sum(jmp_t2**2)

                cont_jmp_vec_u[k] = (cu_ss / gam_n).sqrt()
                cont_jmp_vec_p[k] = (cp_ss / gam_n).sqrt()
                flux_jmp_vec[k] = (tr_ss / gam_n).sqrt()
            else:
                cont_jmp_vec_u[k] = 0.0
                cont_jmp_vec_p[k] = 0.0
                flux_jmp_vec[k] = 0.0

        true_rel_cg_vec = true_cg_raw / true_cg_raw.select(0, 0)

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

        return {
            "iters": iters_vec,
            "times": times_vec,
            "rec_rel_cg_res": rec_rel_cg_vec,
            "true_rel_cg_res": true_rel_cg_vec,
            "rel_l2_error_u": rel_l2_vec_u,
            "rel_l2_error_p": rel_l2_vec_p,
            "abs_l2_error_div": abs_l2_div_vec,
            "cont_jump_u": cont_jmp_vec_u,
            "cont_jump_p": cont_jmp_vec_p,
            "flux_jump": flux_jmp_vec,
            "rel_backward_err": rel_backward_err,
        }