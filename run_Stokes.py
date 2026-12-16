from functools import partial
import argparse
#region Parser
parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, default=4, help="number of subdomains")
parser.add_argument("--n", type=int, default=40, help="number of grid points across one axis per subdomain")
parser.add_argument("--n_1d", type=int, default=None, help="number of grid points across one axis per subdomain for boundary and interface")
parser.add_argument("--M", type=partial(int, base=0), default=256, help="number of neurons per subdomain")
parser.add_argument(
    "--problem", "-p", type=str, default='test',
    choices=[
        'test', 
        'test_1', 'test_2', 'test_4', 'test_8', 'test_16', 'test_32', 'test_64', 'test_128'
    ],
    help="select problem parameters"
)
parser.add_argument("--error_n", type=int, default=128, help="error grid n")
parser.add_argument("--plot_n", type=int, default=127, help="plot grid n")
parser.add_argument("--chunk_size", type=int, default=None, help="2 ** chunk size for vmap")
parser.add_argument("--tol", type=float, default=1e-12, help="rel tol for cg")
parser.add_argument("--atol", type=float, default=0, help="abs tol for cg")
parser.add_argument("--maxiter", type=int, default=500, help="maxiter for cg")
parser.add_argument(
    "--solver", type=str, default="defl_geneo",
    choices=["defl", "defl_geneo", "ddelm"],
    help="select solver to use"
)
parser.add_argument("--save_img_paper", action='store_true', help="save image of solution for paper")
parser.add_argument("--lin_solver", type=str, default="cg_cond", choices=["cg_cond"], help="select linear solver to use")
parser.add_argument("--foam", type=float, default=None, help="foam for initialization")
parser.add_argument("--diam", type=float, default=None, help="diameter for initialization; overrides foam")
parser.add_argument("--l", type=float, default=None, help="initialization length scale")
parser.add_argument("--l4", type=float, default=None, help="initialization length scale; overrides l")
parser.add_argument("--eps_int", type=float, default=.25, help="1/eps weight multiplied to interior rows; for balancing loss")
parser.add_argument("--eps_flux", type=float, default=5, help="1/eps weight multiplied to flux rows; for balancing loss")
parser.add_argument("--rcond", type=float, default=0, help="rcond factor for svd")
parser.add_argument("--geneo_tau", type=float, default=1e-12, help="tau parameter for geneo")
parser.add_argument("--geneo_rb", action='store_false', help="use both red & black subdomain geneo eigenvectors")
parser.add_argument("--geneo_max", type=int, default=None, help="max number of geneo vectors per interface")
parser.add_argument("--ddelm_theta", type=float, default=1, help="relaxation parameter theta in ddelm-nn algorithm")
parser.add_argument("--threads", type=int, default=32, help="number of threads for rank 0")
parser.add_argument("--seed", type=int, default=42, help="seed for random number generation")
parser.add_argument("--seed_var",    action='store_true', help="seed = args.seed + i")
parser.add_argument("--seed_var_range", type=int, default=9999, help="range for seed variation")
parser.add_argument("--keep_heavy", action='store_true', help="return each cg iteration results")
args = parser.parse_args()
#endregion
import os
os.environ['OMP_NUM_THREADS'] = str(args.threads)
import torch
import numpy as np
from typing import Callable, Union, NamedTuple
from abc import ABC, abstractmethod
from torch.func import vmap, vjp, jvp, jacrev, hessian, jacfwd
from inspect import signature
import scipy as sp
import matplotlib as mpl
import matplotlib.pyplot as plt
from numpy import pi
import time
from pathlib import Path
import runtime_constants
import Stokes_class
import base_class

chunk_size = 2 ** args.chunk_size if args.chunk_size is not None else None
runtime_constants.chunk_size = chunk_size
Tensor = torch.Tensor
ones = partial(torch.ones, dtype=torch.float64)
zeros = partial(torch.zeros, dtype=torch.float64)
empty = partial(torch.empty, dtype=torch.float64)
linspace = partial(torch.linspace, dtype=torch.float64)

act = torch.tanh
_d_act = jacrev(act)
_dd_act = jacrev(_d_act)
d_act = vmap(_d_act)
dd_act = vmap(_dd_act) 
        
def get_problem(problem: str):
    def sin_prob(a: float):
        nu = 1
        target_rhs1 = lambda x: zeros(x.shape[:-1])
        target_rhs2 = lambda x: 4*(pi*a)**2*torch.cos((pi*a)*x[...,0]) * torch.sin((pi*a)*x[...,1])
        target_bou1 = lambda x: -torch.sin((pi*a)*x[...,0]) * torch.cos((pi*a)*x[...,1])
        target_bou2 = lambda x: torch.cos((pi*a)*x[...,0]) * torch.sin((pi*a)*x[...,1])
        target_exact1 = lambda x: -torch.sin((pi*a)*x[...,0]) * torch.cos((pi*a)*x[...,1])
        target_exact2 = lambda x: torch.cos((pi*a)*x[...,0]) * torch.sin((pi*a)*x[...,1])
        target_pressure = lambda x: -2*(pi*a)*torch.cos((pi*a)*x[...,0]) * torch.cos((pi*a)*x[...,1])
        target_exact_grad1 = base_class.act_last(jacrev(target_exact1), 0, chunk_size=chunk_size)
        target_exact_grad2 = base_class.act_last(jacrev(target_exact2), 0, chunk_size=chunk_size)
        return nu, target_rhs1, target_rhs2, target_bou1, target_bou2, target_exact1, target_exact2, target_pressure, target_exact_grad1, target_exact_grad2
    
    if problem == 'test':
        nu = 1
        target_rhs1 = lambda x: zeros(x.shape[:-1])
        target_rhs2 = lambda x: 4*pi**2*torch.cos(pi*x[...,0]) * torch.sin(pi*x[...,1])
        target_bou1 = lambda x: -torch.sin(pi*x[...,0]) * torch.cos(pi*x[...,1])
        target_bou2 = lambda x: torch.cos(pi*x[...,0]) * torch.sin(pi*x[...,1])
        target_exact1 = lambda x: -torch.sin(pi*x[...,0]) * torch.cos(pi*x[...,1])
        target_exact2 = lambda x: torch.cos(pi*x[...,0]) * torch.sin(pi*x[...,1])
        target_pressure = lambda x: -2*pi*torch.cos(pi*x[...,0]) * torch.cos(pi*x[...,1])
        target_exact_grad1 = base_class.act_last(jacrev(target_exact1), 0, chunk_size=chunk_size)
        target_exact_grad2 = base_class.act_last(jacrev(target_exact2), 0, chunk_size=chunk_size)

    elif problem[:5] == 'test_':
        nu, target_rhs1, target_rhs2, target_bou1, target_bou2, \
            target_exact1, target_exact2, target_pressure, \
                target_exact_grad1, target_exact_grad2 = sin_prob(float(problem[5:])) 

    return {
        'nu': nu,
        'rhs1': target_rhs1,
        'rhs2': target_rhs2,
        'bou1': target_bou1,
        'bou2': target_bou2,
        'exact1': target_exact1,
        'exact2': target_exact2,
        'pressure': target_pressure,
        'exact_grad1': target_exact_grad1,
        'exact_grad2': target_exact_grad2
    }
    
class Params(NamedTuple):
    theta: dict[str, dict[str, Tensor]]
    seed: int

if __name__ == '__main__':
    ## Stage 1-1: Initialization
    t_start = time.time()
    target = get_problem(args.problem)
    
    ykdd = Stokes_class.StokesYKDD(
        nu = target['nu'],
        target_rhs1 = target['rhs1'],
        target_rhs2 = target['rhs2'],
        target_bou1 = target['bou1'],
        target_bou2 = target['bou2'],
    )

    N = int(args.size**.5)
    grid = base_class.Grid(N, args.n, args.n_1d if args.n_1d is not None else args.n)
    
    M = args.M
    foam = 1 if args.foam is None else args.foam
    foam = foam if args.diam is None else args.diam - 1
    l = (M/64)**.5 if args.l is None else args.l
    l = l if args.l4 is None else M**.5*args.l4/((1+foam)*64) 
    
    theta_list: list[Params] = []
    if args.seed_var:
        for i in range(args.size):
            seed = args.seed + (i % args.seed_var_range)
            torch.manual_seed(seed)
            w = (torch.rand(2, M, dtype=torch.float64)*2-1)*l
            b = -torch.einsum('Md, dM -> M', torch.rand(M, 2, dtype=torch.float64)*(1+foam) + torch.tensor([-foam/2,-foam/2], dtype=torch.float64), w)
            theta_list.append(
                Params({'u1': {'w': w, 'b': b},'u2': {'w': w, 'b': b},'p': {'w': w, 'b': b}},seed))
    else:
        torch.manual_seed(args.seed)
        w = (torch.rand(2, M, dtype=torch.float64)*2-1)*l
        b = -torch.einsum('Md, dM -> M', torch.rand(M, 2, dtype=torch.float64)*(1+foam) + torch.tensor([-foam/2,-foam/2], dtype=torch.float64), w)
        theta_list = [Params({'u1': {'w': w, 'b': b},'u2': {'w': w, 'b': b},'p': {'w': w, 'b': b}},args.seed)] * args.size

    solver = {
        "defl": ykdd.ykdd_defl,
        "defl_geneo": ykdd.ykdd_defl_geneo,
        "ddelm": ykdd.ykdd_xco_ddelm
    }[args.solver]
    
    param_dict = {
        "tol": args.tol,
        "atol": args.atol,
        "maxiter": args.maxiter,
        "lin_solver": args.lin_solver,
        "eps_int": args.eps_int,
        "eps_flux": args.eps_flux,
        "rcond_factor": args.rcond,
        "keep_heavy": args.keep_heavy,
    }
    
    if "geneo" in args.solver:
        param_dict["tau"] = args.geneo_tau
        param_dict["geneo_max"] = args.geneo_max
        param_dict["geneo_rb"] = args.geneo_rb
        
    if "ddelm" in args.solver:
        param_dict["Theta"] = args.ddelm_theta
        
    t_init_end = time.time()
    print(f'l: {l:.2f} | foam: {foam:.4f}\n'
          f'Stage 1-1: time for initialization: '
          f'{t_init_end - t_start:.3f}s'
        )    
    
    ## Main solver run    
    if args.keep_heavy:    
        c, info, cg_hist, mus, cs, resmats = solver(grid, theta_list, **param_dict)
    else:
        c, info, cg_hist = solver(grid, theta_list, **param_dict)
    t_end = time.time()
    
    final_iter = int(cg_hist["iters"][-1])
    final_res = float(cg_hist["cg_res"][-1])
    t_init_2, setup_s, setup_p, solve_s, solve_p = cg_hist["wct"]
    t_init = t_init_end - t_start
    total_wct_s = t_end - t_start
    total_wct_p = t_init + t_init_2 + setup_p + solve_p
    print(
        f'{args.lin_solver} ',
        f'iters: {final_iter: 5d} | residual: {final_res:.4e}\n',
        f'Total time: {total_wct_s:.3f}s ({total_wct_p:.3f}s)',
        sep='', flush=True
    )
    
    def defl_geneo_method():
        return "FD3-Red" if args.geneo_rb else "FD3-Full"
        
    def method_name():
        return {"defl_geneo": defl_geneo_method(),"defl": "FD3-geo","ddelm": "DDELM"}.get(args.solver, 'other')  

    f_prefix = f'figures/Stokes_{args.problem}'
    f_prefix2 = f'data/cg_dicts/Stokes_{args.problem}'
    f_middle = f'{N}_{args.plot_n}_{method_name()}_{args.seed}'
    
    ## Computation of error from the output
    t_error_start = time.time()
    ykdd.compute_errors(
        grid, 
        theta_list,
        c, 
        args.error_n if args.error_n is not None else args.n, 
        target
        )
    t_error_end = time.time()
    if args.keep_heavy:
        os.makedirs(os.path.dirname(f_prefix2), exist_ok=True)
        cg_data_dict = ykdd.compute_cg_history_vectors(
            grid,
            theta_list,
            args.error_n if args.error_n is not None else args.n,
            target,
            cg_hist,
            cs,
            mus,
            resmats,
            solver = args.solver,
            target_mu = None,
            )
        torch.save(cg_data_dict, f'{f_prefix2}_{f_middle}_cg_data_dict.pt')
    print(f'Error computation time: {t_error_end - t_error_start:.3f}s')

    # c = [{'u1': _[:M],'u2': _[M:2*M],'p': _[2*M:]} for _ in c]
    
    if isinstance(c[0], dict):
        c_dict = c
    else:
        c_dict = []
        for i in range(N**2):
            M_u1 = theta_list[i].theta['u1']['w'].size(1)
            M_u2 = theta_list[i].theta['u2']['w'].size(1)
            c_dict.append({
                'u1': c[i][:M_u1],
                'u2': c[i][M_u1 : M_u1 + M_u2],
                'p': c[i][M_u1 + M_u2 :],
            })

    if args.save_img_paper:
        os.makedirs(os.path.dirname(f_prefix), exist_ok=True)
        plot_n = args.plot_n if args.plot_n is not None else args.n
        plot_x = linspace(0, 1, plot_n+1)
        plot_grid = torch.cartesian_prod(plot_x, plot_x)

        y1_gather = [ykdd.net_xa(plot_grid, c_dict[i]['u1'], theta_list[i].theta['u1']) for i in range(args.size)]
        y2_gather = [ykdd.net_xa(plot_grid, c_dict[i]['u2'], theta_list[i].theta['u2']) for i in range(args.size)]
        yp_gather = [ykdd.net_xa(plot_grid, c_dict[i]['p'], theta_list[i].theta['p'])*N for i in range(args.size)]

        y1_all = empty(plot_n*N+1, plot_n*N+1)
        y2_all = empty(plot_n*N+1, plot_n*N+1)
        yp_all = empty(plot_n*N+1, plot_n*N+1)

        for i in range(N):
            for j in range(N):
                y1_all[i*plot_n:(i+1)*plot_n+1, j*plot_n:(j+1)*plot_n+1] = y1_gather[i*N + j].reshape(plot_n+1, plot_n+1)
                y2_all[i*plot_n:(i+1)*plot_n+1, j*plot_n:(j+1)*plot_n+1] = y2_gather[i*N + j].reshape(plot_n+1, plot_n+1)
                yp_all[i*plot_n:(i+1)*plot_n+1, j*plot_n:(j+1)*plot_n+1] = yp_gather[i*N + j].reshape(plot_n+1, plot_n+1)

        plot_x = linspace(0, 1, plot_n*N+1)
        plot_y = linspace(0, 1, plot_n*N+1)
        plot_grid_all = torch.cartesian_prod(plot_x, plot_y)

        y1_ref = target["exact1"](plot_grid_all).reshape(plot_n*N+1, plot_n*N+1)
        y1_error = (y1_ref - y1_all).abs()

        y2_ref = target["exact2"](plot_grid_all).reshape(plot_n*N+1, plot_n*N+1)
        y2_error = (y2_ref - y2_all).abs()

        yp_ref = target["pressure"](plot_grid_all).reshape(plot_n*N+1, plot_n*N+1)
        yp_error = (yp_ref - yp_ref.mean() - yp_all + yp_all.mean()).abs()
        
        mpl.rcParams['figure.dpi'] = 300
        # plt.rcParams['text.usetex'] = True
        save_format = 'png'
        color_palette = 'plasma'

        def truncate_colormap(cmap, minval=0.0, maxval=1.0, N=256, n=256, gamma=1.0):
                new_cmap = mpl.colors.LinearSegmentedColormap.from_list(
                    'trunc({n},{a:.2f},{b:.2f})'.format(n=cmap.name, a=minval, b=maxval),
                    cmap(np.linspace(minval, maxval, n)),
                    N=N, gamma=gamma
                )
                return new_cmap

        arr = np.linspace(0, 50, 100).reshape((10, 10))
        fig, ax = plt.subplots(ncols=2)
        cmap = plt.get_cmap(color_palette)
        new_cmap = truncate_colormap(cmap, 0., 1., N=1024, gamma=1.)
        log_norm = lambda y: mpl.colors.LogNorm(vmin=max(y.min(), y.max()*1e-17), vmax=y.max())
        # log_norm = lambda y: mpl.colors.LogNorm(vmin=1e-18, vmax=max(y.max(),1e-6))

        # torch.save(cg_hist, f'{f_prefix2}_{f_middle}_cg_data.pt')
        
        def plot_2d(y, title, f_suffix, title2=None, cmap='viridis', norm=None, common=False):
            fig, ax = plt.subplots()
            cs = ax.pcolormesh(plot_x, plot_y, y.T, shading='nearest', cmap=cmap, norm=norm,)
            cb = plt.colorbar(cs)
            if norm is None:
                cb.formatter.set_powerlimits((-1, 1))
                cb.update_ticks()
            plt.axis('square')
            ax.set_xlim(-0.01, 1.01)
            ax.set_ylim(-0.01, 1.01)
            ax.set_xlabel('$x$')
            ax.set_ylabel('$y$')
            ax.set_title(title2 if title2 is not None else title)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            if common:
                plt.savefig(f'{f_prefix}_{f_suffix}.{save_format}',format=save_format, bbox_inches='tight')  
            else:
                plt.savefig(f'{f_prefix}_{f_middle}_{f_suffix}.{save_format}',format=save_format, bbox_inches='tight')           
            return 

        plot_2d(y1_all, 'Predicted solution $u_1$', '2d_u1')
        plot_2d(y1_error, 'Absolute error $u_1$ (log scale)', '2d_error_u1', cmap=new_cmap, norm=log_norm(y1_error))
        # plot_2d(y1_ref, 'Reference solution $u_1$', '2d_exact_u1', 'Exact solution $u_1$', common=True)

        plot_2d(y2_all, 'Predicted solution $u_2$', '2d_u2')
        plot_2d(y2_error, 'Absolute error $u_2$ (log scale)', '2d_error_u2', cmap=new_cmap, norm=log_norm(y2_error))
        # plot_2d(y2_ref, 'Reference solution $u_2$', '2d_exact_u2', 'Exact solution $u_2$', common=True)

        plot_2d(yp_all, 'Predicted solution $p$', '2d_p')
        plot_2d(yp_error, 'Absolute error $p$ (log scale)', '2d_error_p', cmap=new_cmap, norm=log_norm(yp_error))
        # plot_2d(yp_ref, 'Reference solution $p$', '2d_exact_p', 'Exact solution $p$', common=True)
        
    print(f'Job done!')