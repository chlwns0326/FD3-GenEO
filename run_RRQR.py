from functools import partial
import argparse

# region Parser
parser = argparse.ArgumentParser()
parser.add_argument("--size", type=int, default=256, help="total number of subdomains (N*N); baseline 16x16=256")
parser.add_argument("--n", type=int, default=5, help="collocation points per axis per subdomain cell (n*N total); baseline ceil(sqrt(M+1))=5")
parser.add_argument("--n_1d", type=int, default=None, help="boundary collocation points per edge per subdomain (used when --soft_bc)")
parser.add_argument("--M", type=partial(int, base=0), default=16, help="number of hidden neurons per subdomain; baseline 16")
parser.add_argument(
    "--problem", "-p", type=str, default='hein_4',
    choices=[
        'low', 'sin2piexp',
        'sin_1', 'sin_2', 'sin_4', 'sin_8', 'sin_16', 'sin_32', 'test', 'sin_64', 'sin_128', 'sin_256',
        'sin_.5', 'sin_.25', 'sin_.125', 'sin_.0625',
        'hein_1', 'hein_2', 'hein_3', 'hein_4', 'hein_5', 'hein_6', 'hein_7', 'hein_8', 'hein_9', 'hein_10',
    ],
    help="select problem parameters; baseline 'hein_4' corresponds to omegas=[2, 4, 8, 16]"
)
parser.add_argument("--chunk_size", type=int, default=None, help="2 ** chunk size for vmap")
parser.add_argument(
    "--solver", type=str, default="rrqr",
    choices=["rrqr", "lsqr"],
    help="select solver: 'rrqr' (Block RRQR + LSQR) or 'lsqr' (unpreconditioned LSQR)"
)
parser.add_argument("--sigma", type=float, default=1e-8, help="relative truncation threshold for local RRQR; baseline 1e-8")
parser.add_argument("--overlap_w", type=float, default=2.9, help="overlapping subdomain window width ratio; baseline 2.9")
parser.add_argument("--weight_scale", type=float, default=1.0, help="LeCun uniform initialization scale R; baseline 1.0")
parser.add_argument("--soft_bc", action='store_true', help="use soft Dirichlet boundary rows instead of paper's hard-BC ansatz")
parser.add_argument("--eps_bou", type=float, default=1.0, help="weight multiplied to soft Dirichlet BC rows (when --soft_bc)")
parser.add_argument("--no_bias", action='store_true', help="omit the constant 1 bias basis function (use M instead of M+1 basis functions)")
parser.add_argument("--nonoverlap", action='store_true', help="use nonoverlapping subdomain decomposition (exact YKDD discretization with interface jumps)")
parser.add_argument("--eps_int", type=float, default=.25, help="1/eps weight for interior PDE rows (used when --nonoverlap)")
parser.add_argument("--eps_flux", type=float, default=5, help="1/eps weight for interface flux jump rows (used when --nonoverlap)")
parser.add_argument("--foam", type=float, default=None, help="foam for nonoverlapping bias initialization (defaults to 1.0 when --nonoverlap)")
parser.add_argument("--l", type=float, default=None, help="initialization length scale for nonoverlapping weights (defaults to sqrt(M/64) when --nonoverlap)")
parser.add_argument("--tol", type=float, default=1e-9, help="relative/absolute stopping tolerance (atol=btol) when --stop_tol is set")
parser.add_argument("--atol", type=float, default=None, help="override absolute tolerance for LSQR (defaults to --tol when --stop_tol)")
parser.add_argument("--maxiter", type=int, default=10000, help="maximum LSQR iterations; baseline 10000")
parser.add_argument("--stop_tol", action='store_true', help="stop early on --tol/--atol instead of running fixed --maxiter steps")
parser.add_argument("--save_img_paper", action='store_true', help="save image of solution for paper")
parser.add_argument("--error_n", type=int, default=6, help="evaluation grid points per subdomain axis (N*error_n+1); paper uses 6 (96x96 for N=16)")
parser.add_argument("--plot_n", type=int, default=127, help="plot grid points per subdomain axis")
parser.add_argument("--threads", type=int, default=32, help="number of OMP threads")
parser.add_argument("--seed", type=int, default=0, help="seed for random number generation")
parser.add_argument("--seed_var", action='store_true', help="vary seed per subdomain: seed = args.seed + (i %% seed_var_range)")
parser.add_argument("--seed_var_range", type=int, default=9999, help="range for seed variation")
parser.add_argument("--keep_heavy", action='store_true', help="record and save per-iteration LSQR history dictionary")
args = parser.parse_args()
# endregion

import os
os.environ['OMP_NUM_THREADS'] = str(args.threads)

import time
from typing import Callable, NamedTuple

import numpy as np
from numpy import pi
import torch
from torch.func import vmap, jacrev
import matplotlib as mpl
import matplotlib.pyplot as plt

import runtime_constants
import base_class
from RRQR_class import RRQRYKDD

chunk_size = 2 ** args.chunk_size if args.chunk_size is not None else None
runtime_constants.chunk_size = chunk_size
Tensor = torch.Tensor
ones = partial(torch.ones, dtype=torch.float64)
zeros = partial(torch.zeros, dtype=torch.float64)
empty = partial(torch.empty, dtype=torch.float64)
linspace = partial(torch.linspace, dtype=torch.float64)

act = torch.tanh
_d_act = jacrev(act) # lambda z: 1.0 - act(z)**2
_dd_act = jacrev(_d_act) # lambda z: -2.0*act(z) * (1.0 - act(z)**2)
d_act = lambda z: vmap(_d_act)(z.reshape(-1)).reshape(z.shape)
dd_act = lambda z: vmap(_dd_act)(z.reshape(-1)).reshape(z.shape)

def get_problem(problem: str):
    def sin_prob(a: float):
        target_rhs = lambda x: (pi * a) ** 2 * 2 * torch.prod(torch.sin(pi * a * x), dim=-1)
        target_bou = lambda x: torch.prod(torch.sin(pi * a * x), dim=-1)
        target_exact = lambda x: torch.prod(torch.sin(pi * a * x), dim=-1)
        target_exact_grad = base_class.act_last(jacrev(target_exact), 0, chunk_size=chunk_size)
        return target_rhs, target_bou, target_exact, target_exact_grad

    def hein_prob(l: int):
        def target_rhs(x):
            rax = zeros(x.shape[:-1])
            for i in range(l):
                rax += 2 * (pi * 2 ** (i + 1)) ** 2 * torch.prod(torch.sin(pi * 2 ** (i + 1) * x), dim=-1)
            return rax / l

        target_bou = lambda x: zeros(x.shape[:-1])

        def target_exact(x):
            rax = torch.prod((0 * x), dim=-1)
            for i in range(l):
                rax = rax + torch.prod(torch.sin(pi * 2 ** (i + 1) * x), dim=-1)
            return rax / l

        target_exact_grad = base_class.act_last(jacrev(target_exact), 0, chunk_size=chunk_size)
        return target_rhs, target_bou, target_exact, target_exact_grad

    if problem == 'low':
        target_rhs, target_bou, target_exact, target_exact_grad = sin_prob(1)

    elif problem == 'sin2piexp':
        target_rhs = lambda x: ((2 * pi) ** 2 - 1) * torch.sin(2 * pi * x[..., 0]) * torch.exp(x[..., 1])
        target_bou = lambda x: torch.sin(2 * pi * x[..., 0]) * torch.exp(x[..., 1])
        target_exact = lambda x: torch.sin(2 * pi * x[..., 0]) * torch.exp(x[..., 1])
        target_exact_grad = base_class.act_last(jacrev(target_exact), 0, chunk_size=chunk_size)

    elif problem[:4] == 'sin_':
        target_rhs, target_bou, target_exact, target_exact_grad = sin_prob(float(problem[4:]))

    elif problem[:5] == 'hein_':
        l = int(problem[5:])
        target_rhs, target_bou, target_exact, target_exact_grad = hein_prob(l)

    elif problem == 'test':
        a, b = .37, 41.3
        target_rhs = lambda x: (pi * a) ** 2 * 2 * torch.prod(torch.sin(pi * a * x), dim=-1) + (pi * b) ** 2 * 2 * torch.prod(torch.sin(pi * b * x), dim=-1)
        target_bou = lambda x: torch.prod(torch.sin(pi * a * x), dim=-1) + torch.prod(torch.sin(pi * b * x), dim=-1)
        target_exact = lambda x: torch.prod(torch.sin(pi * a * x), dim=-1) + torch.prod(torch.sin(pi * b * x), dim=-1)
        target_exact_grad = base_class.act_last(jacrev(target_exact), 0, chunk_size=chunk_size)

    return target_rhs, target_bou, target_exact, target_exact_grad

class Params(NamedTuple):
    theta: dict[str, Tensor]
    seed: int

if __name__ == '__main__':
    ## Stage 1-1: Initialization
    t_start = time.time()
    target_rhs, target_bou, target_exact, target_exact_grad = get_problem(args.problem)

    N = int(round(args.size ** 0.5))
    assert N * N == args.size, f"--size ({args.size}) must be a square integer N*N"
    n_1d = args.n_1d if args.n_1d is not None else args.n
    grid = base_class.Grid(N, args.n, n_1d)

    nonoverlap = args.nonoverlap
    hard_bc = (not args.soft_bc) and (not nonoverlap)
    omega_max = (2 ** int(args.problem[5:])) if args.problem.startswith('hein_') else N

    ykdd = RRQRYKDD(
        act,
        d_act,
        dd_act,
        overlap_w=args.overlap_w,
        hard_bc=hard_bc,
        hard_bc_sd=(1.0 / omega_max) if hard_bc else None,
        add_bias_basis=(not args.no_bias) and (not nonoverlap),
        target_rhs=target_rhs,
        target_bou=target_bou,
    )

    M = args.M
    theta_list: list[Params] = []
    if nonoverlap:
        # Exact same initialization strategy as run_poisson.py
        foam = 1.0 if args.foam is None else args.foam
        l = (M / 64.0) ** 0.5 if args.l is None else args.l
        for i in range(args.size):
            seed = args.seed + (i % args.seed_var_range) if args.seed_var else (args.seed + i)
            torch.manual_seed(seed)
            w = (2.0 * torch.rand(2, M, dtype=torch.float64) - 1.0) * l
            b = -torch.einsum(
                'Md, dM -> M',
                torch.rand(M, 2, dtype=torch.float64) * (1.0 + foam)
                + torch.tensor([-foam / 2.0, -foam / 2.0], dtype=torch.float64),
                w,
            )
            theta_list.append(Params({'w': w, 'b': b}, seed))
    else:
        # LeCun uniform initialization (mirrors elm.elms.ELM._random_layer_params)
        v_scale = args.weight_scale * (1.0 / 2.0) ** 0.5
        for i in range(args.size):
            seed = args.seed + (i % args.seed_var_range) if args.seed_var else (args.seed + i)
            torch.manual_seed(seed)
            w = (2.0 * torch.rand(2, M, dtype=torch.float64) - 1.0) * v_scale
            b = (2.0 * torch.rand(M, dtype=torch.float64) - 1.0) * v_scale
            theta_list.append(Params({'w': w, 'b': b}, seed))

    use_rrqr = (args.solver == "rrqr")
    stop_tol = args.stop_tol
    lsqr_btol = args.tol if stop_tol else 0.0
    lsqr_atol = (args.atol if args.atol is not None else args.tol) if stop_tol else 0.0

    if nonoverlap:
        solver_fn = ykdd.ykdd_rrqr_nonoverlap
        param_dict = {
            "use_rrqr": use_rrqr,
            "sigma": args.sigma,
            "eps_int": args.eps_int,
            "eps_flux": args.eps_flux,
            "atol": lsqr_atol,
            "btol": lsqr_btol,
            "conlim": 0.0,
            "maxiter": args.maxiter,
            "force_iter_lim": not stop_tol,
            "keep_heavy": args.keep_heavy,
        }
    else:
        solver_fn = ykdd.ykdd_rrqr
        param_dict = {
            "use_rrqr": use_rrqr,
            "sigma": args.sigma,
            "atol": lsqr_atol,
            "btol": lsqr_btol,
            "conlim": 0.0,
            "maxiter": args.maxiter,
            "force_iter_lim": not stop_tol,
            "n_int_per_axis": args.n * N,
            "n_bou_per_edge": n_1d * N,
            "eps_bou": args.eps_bou,
            "keep_heavy": args.keep_heavy,
        }

    t_init_end = time.time()
    mode_str = "nonoverlap" if nonoverlap else f"overlap_w={args.overlap_w:.2f}, hard_bc={hard_bc}"
    print(
        f'solver: {args.solver} ({mode_str}) | sigma: {args.sigma:.1e}\n'
        f'Stage 1-1: time for initialization: '
        f'{t_init_end - t_start:.3f}s'
    )

    ## Main solver run
    if args.keep_heavy:
        c, istop, cg_hist, ys, cs, resmats = solver_fn(grid, theta_list, **param_dict)
    else:
        c, istop, cg_hist = solver_fn(grid, theta_list, **param_dict)
    t_end = time.time()

    final_iter = int(cg_hist["iters"][-1])
    final_res = float(cg_hist["cg_res"][-1])
    t_init_2, setup_s, setup_p, solve_s, solve_p = cg_hist["wct"]
    t_init = t_init_end - t_start
    total_wct_s = t_end - t_start
    total_wct_p = t_init + t_init_2 + setup_p + solve_p
    print(
        f'lsqr ({args.solver}) ',
        f'iters: {final_iter: 5d} | residual: {final_res:.4e}\n',
        f'Total time: {total_wct_s:.3f}s ({total_wct_p:.3f}s)',
        sep='', flush=True
    )

    def method_name():
        base = "RRQR-LSQR" if use_rrqr else "LSQR"
        return f"{base}-NO" if nonoverlap else base

    f_prefix = f'figures/Poisson_{args.problem}'
    f_prefix2 = f'data/cg_dicts/Poisson_{args.problem}'
    f_middle = f'{N}_{args.plot_n}_{method_name()}_{args.seed}'

    ## Computation of error from the output
    t_error_start = time.time()
    error_n = args.error_n if args.error_n is not None else args.n
    ykdd.compute_errors_rrqr(
        grid,
        theta_list,
        c,
        error_n,
        target_exact,
        target_exact_grad,
        nonoverlap=nonoverlap,
    )
    if args.keep_heavy:
        os.makedirs(os.path.dirname(f_prefix2), exist_ok=True)
        cg_data_dict = ykdd.compute_cg_history_vectors_rrqr(
            grid,
            theta_list,
            error_n,
            target_exact,
            cg_hist,
            cs,
            ys,
            resmats,
            nonoverlap=nonoverlap,
        )
        torch.save(cg_data_dict, f'{f_prefix2}_{f_middle}_cg_data_dict.pt')
    t_error_end = time.time()
    print(f'Error computation time: {t_error_end - t_error_start:.3f}s')

    if args.save_img_paper:
        os.makedirs(os.path.dirname(f_prefix), exist_ok=True)
        plot_n = args.plot_n if args.plot_n is not None else args.n
        plot_x = linspace(0, 1, plot_n * N + 1)
        plot_y = linspace(0, 1, plot_n * N + 1)
        gx, gy = torch.meshgrid(plot_x, plot_y, indexing="ij")
        plot_grid_all = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

        if nonoverlap:
            plot_x_p = linspace(0, 1, plot_n + 1)
            plot_grid = torch.cartesian_prod(plot_x_p, plot_x_p)
            y1_gather = [ykdd.net_xa(plot_grid, c[i], theta_list[i].theta) for i in range(args.size)]
            y1_all = empty(plot_n * N + 1, plot_n * N + 1)
            for i in range(N):
                for j in range(N):
                    y1_all[i * plot_n:(i + 1) * plot_n + 1, j * plot_n:(j + 1) * plot_n + 1] = y1_gather[i * N + j].reshape(plot_n + 1, plot_n + 1)
        else:
            u_pred_all, _, _ = ykdd.eval_fbpinn_solution_and_derivs(plot_grid_all, N, theta_list, c)
            y1_all = u_pred_all.reshape(plot_n * N + 1, plot_n * N + 1)

        y_ref = target_exact(plot_grid_all).reshape(plot_n * N + 1, plot_n * N + 1)
        y_error = (y_ref - y1_all).abs()
        mpl.rcParams['figure.dpi'] = 300
        save_format = 'png'
        color_palette = 'plasma'

        def truncate_colormap(cmap, minval=0.0, maxval=1.0, N_cmap=256, n=256, gamma=1.0):
            new_cmap = mpl.colors.LinearSegmentedColormap.from_list(
                'trunc({n},{a:.2f},{b:.2f})'.format(n=cmap.name, a=minval, b=maxval),
                cmap(np.linspace(minval, maxval, n)),
                N=N_cmap, gamma=gamma
            )
            return new_cmap

        cmap = plt.get_cmap(color_palette)
        new_cmap = truncate_colormap(cmap, 0., 1., N_cmap=1024, gamma=1.)

        def log_norm(y):
            vmin_99 = ((y == 0) + y).min()
            return mpl.colors.LogNorm(vmin=vmin_99, vmax=y.max())

        def plot_2d(y, title, f_suffix, title2=None, cmap='viridis', norm=None, common=False):
            fig, ax = plt.subplots()
            cs_plot = ax.pcolormesh(plot_x, plot_y, y.T, shading='nearest', cmap=cmap, norm=norm)
            cb = plt.colorbar(cs_plot)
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
                plt.savefig(f'{f_prefix}_{f_suffix}.{save_format}', format=save_format, bbox_inches='tight')
            else:
                plt.savefig(f'{f_prefix}_{f_middle}_{f_suffix}.{save_format}', format=save_format, bbox_inches='tight')
            plt.close(fig)
            return

        plot_2d(y1_all, 'Predicted solution', '2d')
        plot_2d(y_error, 'Absolute error (log scale)', '2d_error', cmap=new_cmap, norm=log_norm(y_error))
        plot_2d(y_ref, 'Reference solution', '2d_exact', 'Exact solution', common=True)

    print('Job done!')