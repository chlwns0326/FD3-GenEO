import torch
from typing import Callable, Union, NamedTuple
from torch.func import vmap, vjp, jvp, jacrev, hessian, jacfwd
from functools import partial, wraps
import numpy as np
import runtime_constants
import time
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

class WaveYKDD(base_class.YKDD):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.act = act
        self.target_dt_bou = kwargs['target_dt_bou']
        self.wave_speed = kwargs['wave_speed']

    def Lnet_x_single(self, x: Tensor, theta) -> Tensor:
        w, b = theta['w'], theta['b']
        ww = w*w
        return dd_act(x @ w + b) * (-self.wave_speed**2*ww[0] + ww[1])
    
    def fluxnet_x_single(self, x: Tensor, theta, flux_info: Tensor) -> Tensor:
        w, b = theta['w'], theta['b']
        return d_act(x @ w + b) * torch.einsum('dM, d->M', w, flux_info)
        #scaled_w = torch.stack([(self.wave_speed**2) * w[0], w[1]], dim=0)
        #return d_act(x @ w + b) * torch.einsum('dM, d->M', scaled_w, flux_info)

    def get_mesh(self, grid: Grid):
        N = grid.N
        n, n_1d = grid.n, grid.n_1d
        linx = linspace(0, 1, n+1)
        gridx = torch.cartesian_prod(linx, linx).reshape(n+1, n+1, 2)
        x_int = gridx[1:-1, 1:].reshape(-1, 2)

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
        x_bou['ul'] = make_interface('rd', for_bou=True)
        x_bou['ur'] = make_interface('rdl', for_bou=True)
        x_bou['rd'] = make_interface('url', for_bou=True)
        x_bou['dl'] = make_interface('ur', for_bou=True)
        x_bou['u'] = make_interface('rdl', for_bou=True)
        x_bou['r'] = make_interface('urdl', for_bou=True)
        x_bou['d'] = make_interface('url', for_bou=True)
        x_bou['l'] = make_interface('urd', for_bou=True)
        x_bou[''] = make_interface('urdl', for_bou=True)

        x_gam = {}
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
        K_bou = torch.cat(
            [empty(0, K_int.shape[1])] + 
            [self.net_x(intfc.x, theta) for intfc in x_bou] +
            [self.fluxnet_x(intfc.x, theta, intfc.flux_info)/eps_flux for intfc in x_bou if intfc.tag == 'l']
        )

        A = []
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
                torch.cat(
                    [empty(0)] + 
                    [self.target_bou(subdomain_T(intfc.x)) for intfc in x_bou] +
                    [self.target_dt_bou(subdomain_T(intfc.x))/(eps_flux*N) for intfc in x_bou if intfc.tag == 'l']
                ),
                zeros(K_gam_size)
            ]
        )
        return f

    def get_K_xco_ddelm(
            self, mesh: Mesh, bou_type: str,
            x_int: Tensor, x_bou: list[Interface], x_gam: list[Interface],
            theta, eps_int=1, eps_flux=1
        ) -> tuple[Tensor, tuple[int, int, int], list[tuple[int, int]]]:
        N = mesh.N
        K_int = self.Lnet_x(x_int, theta)/eps_int
        K_bou = torch.cat(
            [empty(0, K_int.shape[1])] + 
            [self.net_x(intfc.x, theta) for intfc in x_bou] +
            [self.fluxnet_x(intfc.x, theta, intfc.flux_info)/eps_flux for intfc in x_bou if intfc.tag == 'l']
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
            phi_f = self.fluxnet_x(intfc.x, theta, intfc.flux_info)/eps_flux
            phi_cf = torch.cat([phi_c, phi_f])
            A.append(phi_f*(-1 if intfc.tag in 'ul' else 1))
            
            phi_cf_c = torch.cat([phi_c.mean(0, keepdims=True), phi_f.mean(0, keepdims=True)])
            phi_f_c = phi_f.mean(0, keepdims=True)
            A_c.append(phi_f_c*(-1 if intfc.tag in 'ul' else 1))

            A_idcs.append((idx, idx + A[-1].shape[0]))
            A_c_idcs.append((idx_c, idx_c + A_c[-1].shape[0]))
            idx = A_idcs[-1][1]
            idx_c = A_c_idcs[-1][1]

            K_gam.append(phi_cf if intfc.tag == 'l' else phi_c)
            BT_idcs.append((BT_idx, BT_idx + phi_c.shape[0]))
            BT_idx = BT_idx + K_gam[-1].shape[0]
            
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
                    K_gam[idx:idx+intfc.x.shape[0]] -= K_corner * component.unsqueeze(1)
                    
                idx += 2*intfc.x.shape[0] if intfc.tag == 'l' else intfc.x.shape[0]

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
                torch.cat(
                    [empty(0)] + 
                    [self.target_bou(subdomain_T(intfc.x)) for intfc in x_bou] +
                    [self.target_dt_bou(subdomain_T(intfc.x))/(eps_flux*N) for intfc in x_bou if intfc.tag == 'l']
                ),
                zeros(K_cor_size),
                zeros(K_gam_size),
            ]
        )
        return f
    
    def get_inv_mult_xco_ddelm(self, B: list[Tensor], x_gam: list[list[Interface]]):
        inv_mult = []
        for i in range(len(x_gam)):
            inv_mult_i = [empty(0)]
            for intfc in x_gam[i]:
                inv_mult_i.append(
                    torch.cat(
                        [
                            ones(intfc.x.shape[0])*.5,
                            ones(intfc.x.shape[0]) if intfc.tag == 'l' else empty(0)
                        ]
                    )
                )
            inv_mult.append(torch.cat(inv_mult_i))
        return inv_mult
    