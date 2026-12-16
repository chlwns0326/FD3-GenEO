from functools import partial
import argparse
#region Parser
parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, default=4, help="number of subdomains")
parser.add_argument("--n", type=int, default=60, help="number of grid points across one axis per subdomain")
parser.add_argument("--n_1d", type=int, default=None, help="number of grid points across one axis per subdomain for boundary and interface")
parser.add_argument("--M", type=partial(int, base=0), default=800, help="number of neurons per subdomain")
parser.add_argument(
  "--problem", "-p", type=str, default='low',
  choices=[
    'low', 'sin2piexp',
    'sin_1', 'sin_2', 'sin_4', 'sin_8', 'sin_16', 'sin_32', 'test', 'sin_64', 'sin_128', 'sin_256',
    'sin_.5', 'sin_.25', 'sin_.125', 'sin_.0625',
    'hein_1', 'hein_2', 'hein_3', 'hein_4', 'hein_5', 'hein_6', 'hein_7', 'hein_8', 'hein_9', 'hein_10',
  ],
  help="select problem parameters"
)
parser.add_argument("--chunk_size", type=int, default=None, help="2 ** chunk size for vmap")
parser.add_argument("--tol", type=float, default=1e-9, help="rel tol for cg")
parser.add_argument("--atol", type=float, default=0, help="abs tol for cg")
parser.add_argument("--maxiter", type=int, default=300, help="maxiter for cg")
parser.add_argument(
  "--solver", type=str, default="defl_geneo",
  choices=[
    "defl", "defl_geneo", "ddelm"
  ],
  help="select solver to use"
)
parser.add_argument("--lin_solver", type=str, default="cg_cond", choices=["cg_cond"], help="select linear solver to use")
parser.add_argument("--save_img_paper", action='store_true', help="save image of solution for paper")
parser.add_argument("--foam", type=float, default=None, help="foam for initialization")
parser.add_argument("--diam", type=float, default=None, help="diameter for initialization; overrides foam")
parser.add_argument("--l", type=float, default=None, help="initialization length scale")
parser.add_argument("--l4", type=float, default=None, help="initialization length scale; overrides l")
parser.add_argument("--error_n", type=int, default=128, help="error grid n")
parser.add_argument("--plot_n", type=int, default=127, help="plot grid n")
parser.add_argument("--eps_int", type=float, default=.25, help="1/eps weight multiplied to interior rows; for balancing loss")
parser.add_argument("--eps_flux", type=float, default=5, help="1/eps weight multiplied to flux rows; for balancing loss")
parser.add_argument("--rcond", type=float, default=0, help="rcond factor for svd")
parser.add_argument("--geneo_tau", type=float, default=1e-12, help="tau parameter for geneo")
parser.add_argument("--geneo_rb", action='store_false', help="use both red & black subdomain geneo eigenvectors")
parser.add_argument("--geneo_max", type=int, default=None, help="max number of geneo vectors per interface")
parser.add_argument("--ddelm_theta", type=float, default=1, help="relaxation parameter theta in ddelm-nn algorithm")
parser.add_argument("--threads", type=int, default=32, help="number of threads for rank 0")
parser.add_argument("--seed", type=int, default=42, help="seed for random number generation")
parser.add_argument("--seed_var",  action='store_true', help="seed = args.seed + i")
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

class PoissonYKDD(base_class.YKDD):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.act = act
        self.target_exact = kwargs['target_exact']
        self.target_exact_grad = kwargs['target_exact_grad']

    def Lnet_x_single(self, x: Tensor, theta) -> Tensor:
        w, b = theta['w'], theta['b']
        return -dd_act(x @ w + b) * torch.sum(w*w,dim=0)
    
    def fluxnet_x_single(self, x: Tensor, theta, flux_info: Tensor) -> Tensor:
        w, b = theta['w'], theta['b']
        return d_act(x @ w + b) * torch.einsum('dM, d->M', w, flux_info) 
    
    def fluxnet_x_theta_vmap(self, x: Tensor, theta, flux_info: Tensor) -> Tensor:
        w, b = theta['w'], theta['b']
        return vmap(d_act)(x @ w + b) * torch.einsum('dM, ...d->...M', w, flux_info) 
 
def get_problem(problem: str):
     
    def sin_prob(a: float):
        target_rhs = lambda x: (pi*a)**2 * 2*torch.prod(torch.sin(pi*a*x),dim=-1)
        target_bou = lambda x: torch.prod(torch.sin(pi*a*x),dim=-1)
        target_exact = lambda x: torch.prod(torch.sin(pi*a*x),dim=-1)
        target_exact_grad = base_class.act_last(jacrev(target_exact), 0, chunk_size=chunk_size)
        return target_rhs, target_bou, target_exact, target_exact_grad

    def hein_prob(l: int):
        def target_rhs(x):
            rax = zeros(x.shape[:-1])
            for i in range(l):
                rax += 2 * (pi*2**(i+1))**2 * torch.prod(torch.sin(pi*2**(i+1)*x),dim=-1)
            return rax/l
        
        target_bou = lambda x: zeros(x.shape[:-1])
        
        def target_exact(x):
            rax = torch.prod((0*x),dim=-1)
            for i in range(l):
                rax = rax + torch.prod(torch.sin(pi*2**(i+1)*x),dim=-1)
            return rax/l
        
        target_exact_grad = base_class.act_last(jacrev(target_exact), 0, chunk_size=chunk_size)
        
        return target_rhs, target_bou, target_exact, target_exact_grad
        
    if problem == 'low':
        target_rhs, target_bou, target_exact, target_exact_grad = sin_prob(1)

    elif problem == 'sin2piexp':
        target_rhs = lambda x: ((2*pi)**2 - 1) * torch.sin(2*pi* x[...,0]) * torch.exp(x[...,1])
        target_bou = lambda x: torch.sin(2*pi*x[...,0]) * torch.exp(x[...,1])
        target_exact = lambda x: torch.sin(2*pi*x[...,0]) * torch.exp(x[...,1])
        target_exact_grad = base_class.act_last(jacrev(target_exact), 0, chunk_size=chunk_size)

    elif problem[:4] == 'sin_':
        target_rhs, target_bou, target_exact, target_exact_grad = sin_prob(float(problem[4:]))

    elif problem[:5] == 'hein_':
        l = int(problem[5:])
        target_rhs, target_bou, target_exact, target_exact_grad = hein_prob(l)

    elif problem == 'test':
        a, b = .37, 41.3
        target_rhs = lambda x: (pi*a)**2 * 2*torch.prod(torch.sin(pi*a*x),dim=-1) + (pi*b)**2 * 2*torch.prod(torch.sin(pi*b*x),dim=-1)
        target_bou = lambda x: torch.prod(torch.sin(pi*a*x),dim=-1) + torch.prod(torch.sin(pi*b*x),dim=-1)
        target_exact = lambda x: torch.prod(torch.sin(pi*a*x),dim=-1) + torch.prod(torch.sin(pi*b*x),dim=-1)
        target_exact_grad = base_class.act_last(jacrev(target_exact), 0, chunk_size=chunk_size)

    return target_rhs, target_bou, target_exact, target_exact_grad
    
class Params(NamedTuple):
    theta: dict[str, Tensor]
    seed: int

if __name__ == '__main__':
    ## Stage 1-1: Initialization
    t_start = time.time()
    target_rhs, target_bou, target_exact, target_exact_grad = get_problem(args.problem)
    
    ykdd = PoissonYKDD(
        target_rhs = target_rhs,
        target_bou = target_bou,
        target_exact = target_exact,
        target_exact_grad = target_exact_grad,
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
            w = (2*torch.rand(2, M, dtype=torch.float64)-1)*l
            b = -torch.einsum('Md, dM -> M', torch.rand(M, 2, dtype=torch.float64)*(1+foam) + torch.tensor([-foam/2,-foam/2], dtype=torch.float64), w)
            theta_list.append(Params({'w': w, 'b': b}, seed))
    else:
        torch.manual_seed(args.seed)
        w = (2*torch.rand(2, M, dtype=torch.float64)-1)*l
        b = -torch.einsum('Md, dM -> M', torch.rand(M, 2, dtype=torch.float64)*(1+foam) + torch.tensor([-foam/2,-foam/2], dtype=torch.float64), w)
        theta_list = [Params({'w': w, 'b': b}, args.seed)] * args.size
    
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

    f_prefix = f'figures/Poisson_{args.problem}'
    f_prefix2 = f'data/cg_dicts/Poisson_{args.problem}'
    f_middle = f'{N}_{args.plot_n}_{method_name()}_{args.seed}'

    ## Computation of error from the output
    t_error_start = time.time()    
    ykdd.compute_errors(
        grid, 
        theta_list,
        c, 
        args.error_n if args.error_n is not None else args.n, 
        target_exact, 
        target_exact_grad,
        target_rhs,
        None,
        target_bou,
        None,
        pde = 'poisson',
        )
    if args.keep_heavy:
        os.makedirs(os.path.dirname(f_prefix2), exist_ok=True)
        cg_data_dict = ykdd.compute_cg_history_vectors(
            grid,
            theta_list,
            args.error_n if args.error_n is not None else args.n,
            target_exact,
            cg_hist,
            cs,
            mus,
            resmats,
            solver = args.solver,
            target_mu = None,
            )
        torch.save(cg_data_dict, f'{f_prefix2}_{f_middle}_cg_data_dict.pt')
    t_error_end = time.time()
    print(f'Error computation time: {t_error_end - t_error_start:.3f}s')

    if args.save_img_paper:
        os.makedirs(os.path.dirname(f_prefix), exist_ok=True)
        plot_n = args.plot_n if args.plot_n is not None else args.n
        plot_x_p = linspace(0, 1, plot_n+1)
        plot_grid = torch.cartesian_prod(plot_x_p, plot_x_p)
        plot_x = linspace(0, 1, plot_n*N+1)
        plot_y = linspace(0, 1, plot_n*N+1)
        plot_grid_all = torch.cartesian_prod(plot_x, plot_y)
        y1_gather = [ykdd.net_xa(plot_grid, c[i], theta_list[i].theta) for i in range(args.size)]
        y1_all = empty(plot_n*N+1, plot_n*N+1)
        for i in range(N):
            for j in range(N):
                y1_all[i*plot_n:(i+1)*plot_n+1, j*plot_n:(j+1)*plot_n+1] = y1_gather[i*N+j].reshape(plot_n+1, plot_n+1)

        y_ref = target_exact(plot_grid_all).reshape(plot_n*N+1, plot_n*N+1)
        y_error = (y_ref - y1_all).abs()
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
        
        def log_norm(y):
            vmin_99 = ((y == 0) + y).min()
            return mpl.colors.LogNorm(vmin=vmin_99, vmax=y.max())
            # return mpl.colors.LogNorm(vmin=1e-18, vmax=1e-6)
        
        # torch.save(cg_hist, f'{f_prefix2}_{f_middle}_cg_data.pt')

        def plot_2d(y, title, f_suffix, title2=None, cmap='viridis', norm=None, common=False):
            fig, ax = plt.subplots()
            cs = ax.pcolormesh(plot_x, plot_y, y.T, shading='nearest', cmap=cmap, norm=norm)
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

        plot_2d(y1_all, 'Predicted solution', '2d')
        plot_2d(y_error, 'Absolute error (log scale)', '2d_error', cmap=new_cmap, norm=log_norm(y_error))
        # plot_2d(y_ref, 'Reference solution', '2d_exact', 'Exact solution', common=True)
        
    print(f'Job done!')