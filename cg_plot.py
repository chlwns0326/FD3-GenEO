import os
import torch
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from numpy import pi

#region # Constants
problems = ['Poisson','Wave','Stokes']
subproblem_dict = {'Poisson':['hein_3','hein_4','hein_5','hein_6','hein_7','hein_8','hetero_16'],
                   'Wave':['cos_sqrt8','cos_4','cos_sqrt32','cos_8','cos_sqrt128','cos_16'],
                   'Stokes':['test_4','test_8','test_16','test_32','test_64','test_128']}
Ns = ['2','4','8','16','32','64']
plot_ns = ['127']
methods = ['FD3-Full','FD3-Red','FD3-geo','DDELM']
#endregion

seed = 1234567
target = methods # This will vary across problems
# problem = problems[0] # Poisson or Wave
# subproblem = subproblem_dict[problem][2]
# method = methods[2] 
N = Ns[2]
plot_n = plot_ns[0]
labels = ['FD3','FD3-RB','FD3-geo','DDELM']

t_offsets_list = [ # 1e-13
    [.154,.135,.088,.174], # Poisson
    [.171,.165,.100,.048], # Wave
    [.367,.221,.128,.167], # Stokes
]

PALETTE = [
    "#0072B2",  # 1. Blue
    "#D55E00",  # 2. Vermilion / Red-Orange
    "#009E73",  # 3. Bluish Green
    "#CC79A7",  # 4. Reddish Purple / Magenta
    "#E69F00",  # 5. Orange / Amber
    "#56B4E9",  # 6. Sky Blue
    "#332288",  # 7. Indigo
    "#882255",  # 8. Wine
]

def plot_cg_history(
    cg_data_list: list[dict[str, torch.Tensor]],
    t_offsets: list[float],
    labels: list[str],
    colors: list[str] = None,
    filename: str = "cg_history_comparison.png",
):
    """
    Plots a 2x2 summary comparing `r` CG convergence histories from `compute_cg_history_vectors`.
    - cg_data_list : list of `r` output dicts from `compute_cg_history_vectors`
    - t_offsets    : list of `r` setup/precomputation time offsets (in seconds)
    - labels       : list of `r` legend names (e.g., ['FD3-geo', 'FD3-GenEO', 'DDELM'])
    - colors       : optional list of `r` hex/named colors (defaults to PALETTE)
    """
    r = len(cg_data_list)
    assert len(t_offsets) == r and len(labels) == r, (
        f"Expected lists of equal length, got {r}, {len(t_offsets)}, {len(labels)}"
    )

    if colors is None:
        colors = [PALETTE[idx % len(PALETTE)] for idx in range(r)]
    else:
        assert len(colors) >= r, f"Expected at least {r} colors, got {len(colors)}"

    to_np = lambda t: t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else t

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Plot all `r` runs across the 4 subplots
    for idx in range(r):
        data = cg_data_list[idx]
        c = colors[idx]
        lbl = labels[idx]
        t_off = t_offsets[idx]

        iters = to_np(data["iters"])
        times = to_np(data["times"]) + t_off
        rec_cg = to_np(data["rec_rel_cg_res"])
        true_cg = to_np(data["true_rel_cg_res"])
        rel_l2 = to_np(data["rel_l2_error"])
        cont_jmp = to_np(data["cont_jump"])
        flux_jmp = to_np(data["flux_jump"])

        # (a) Relative CG residuals vs iterations
        ax_a.plot(iters, rec_cg, linestyle="--", color=c, alpha=0.85)
        ax_a.plot(iters, true_cg, linestyle="-", color=c, label=lbl)

        # (b) Relative L2 error vs iterations
        ax_b.plot(iters, rel_l2, linestyle="-", color=c, label=lbl)

        # (c) Relative L2 error vs wall-clock time (with offset)
        ax_c.plot(times, rel_l2, linestyle="-", color=c, label=lbl)

        # (d) Interface continuity & flux jumps vs iterations
        ax_d.plot(iters, cont_jmp, linestyle="-", color=c, label=lbl)
        ax_d.plot(iters, flux_jmp, linestyle="--", color=c, alpha=0.85)

    # (a) Formatting + clean legend separating method color from linestyle
    ax_a.axhline(1e-9, linestyle=":", color="black", linewidth=1.3)
    ax_a.set_title("(a) Relative CG Residual vs. Iteration")
    ax_a.set_xlabel("Iteration")
    ax_a.set_ylabel("Relative CG Residual")
    ax_a.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_a.set_xscale('symlog',linthresh=1,linscale=0.3)
    ax_a.set_yscale('log')
    # ax_a.set_xlim(left = 0)
    ax_a.legend(
        handles=[
            Line2D([], [], color="gray", linestyle="-", label="True residual"),
            Line2D([], [], color="gray", linestyle="--", label="Recursive residual"),
            Line2D([], [], color="black", linestyle=":", label="tol = 1e-9"),
        ],
        fontsize=9,
        loc="upper right",
    )

    # (b) Formatting
    ax_b.set_title("(b) Relative $L^2$ Error vs. Iteration")
    ax_b.set_xlabel("Iteration")
    ax_b.set_ylabel("Relative $L^2$ Error")
    ax_b.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_b.set_xscale('symlog',linthresh=1,linscale=0.3)
    ax_b.set_yscale('log')
    # ax_b.set_xlim(left = 0)

    # (c) Formatting
    ax_c.set_title("(c) Relative $L^2$ Error vs. Time")
    ax_c.set_xlabel("Time (s)")
    ax_c.set_ylabel("Relative $L^2$ Error")
    ax_c.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_c.set_xscale('symlog',linthresh=1,linscale=0.3)
    ax_c.set_yscale('log')
    # ax_c.set_xlim(left = 0)

    # (d) Formatting + clean legend separating method color from jump type
    ax_d.set_title("(d) Interface Jumps vs. Iteration")
    ax_d.set_xlabel("Iteration")
    ax_d.set_ylabel("RMS Interface Jump")
    ax_d.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_d.set_xscale('symlog',linthresh=1,linscale=0.3)
    ax_d.set_yscale('log')
    # ax_d.set_xlim(left = 0)
    ax_d.legend(
        handles=[
            Line2D([], [], color="gray", linestyle="-", label="Continuity jump"),
            Line2D([], [], color="gray", linestyle="--", label="Flux jump"),
        ],
        fontsize=9,
        loc="upper right",
    )
    
    # Global legend of the figure for all `r` method labels
    method_handles = [
        Line2D([], [], color=colors[i], linestyle="-", linewidth=2.0, label=labels[i])
        for i in range(r)
    ]
    fig.legend(
        handles=method_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
        ncol=min(r, 8),
        frameon=True,
        fontsize=12,
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    os.makedirs('figures/cg_plots', exist_ok=True)
    plt.savefig(filename, format="png", bbox_inches="tight")
    plt.close(fig)

def plot_cg_history_stokes(
    cg_data_list: list[dict[str, torch.Tensor]],
    t_offsets: list[float],
    labels: list[str],
    colors: list[str] = None,
    filename: str = "cg_history_stokes.png",
):
    """
    Plots a 3x2 summary comparing `r` Stokes CG convergence histories from
    `StokesYKDD.compute_cg_history_vectors`.
    - (a) r_true (solid) & r_rec (dashed) vs. iter + black dotted line at 1e-9
    - (b) e_L2(u) vs. iter
    - (c) e_L2(p) (solid) & ||div(u)|| (dashed) vs. iter
    - (d) e_L2(u) (solid) & e_L2(p) (dashed) vs. time (with t_offsets)
    - (e) Continuity jump [u] (solid) & [p] (dashed) vs. iter
    - (f) Traction jump vs. iter
    """
    r = len(cg_data_list)
    assert len(t_offsets) == r and len(labels) == r, (
        f"Expected lists of equal length, got {r}, {len(t_offsets)}, {len(labels)}"
    )

    if colors is None:
        colors = [PALETTE[idx % len(PALETTE)] for idx in range(r)]
    else:
        assert len(colors) >= r, f"Expected at least {r} colors, got {len(colors)}"

    to_np = lambda t: t.detach().cpu().numpy() if isinstance(t, torch.Tensor) else t

    fig, axes = plt.subplots(3,2, figsize=(12, 13.5), dpi=150)
    ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = axes.flat

    # Plot all `r` runs across the 6 subplots
    for idx in range(r):
        data = cg_data_list[idx]
        c = colors[idx]
        lbl = labels[idx]
        t_off = t_offsets[idx]

        iters = to_np(data["iters"])
        times = to_np(data["times"]) + t_off
        rec_cg = to_np(data["rec_rel_cg_res"])
        true_cg = to_np(data["true_rel_cg_res"])
        rel_l2_u = to_np(data["rel_l2_error_u"])
        rel_l2_p = to_np(data["rel_l2_error_p"])
        abs_div = to_np(data["abs_l2_error_div"])
        cont_u = to_np(data["cont_jump_u"])
        cont_p = to_np(data["cont_jump_p"])
        flux_jmp = to_np(data["flux_jump"])

        # (a) Relative CG residuals vs iterations
        ax_a.plot(iters, rec_cg, linestyle="--", color=c, alpha=0.85)
        ax_a.plot(iters, true_cg, linestyle="-", color=c, label=lbl)

        # (b) Relative L2 error of u vs iterations
        ax_b.plot(iters, rel_l2_u, linestyle="-", color=c, label=lbl)

        # (c) Relative L2 error of p & ||div(u)|| vs iterations
        ax_c.plot(iters, rel_l2_p, linestyle="-", color=c, label=lbl)
        ax_c.plot(iters, abs_div, linestyle="--", color=c, alpha=0.85)

        # (d) Relative L2 error of u & p vs wall-clock time (with offset)
        ax_d.plot(times, rel_l2_u, linestyle="-", color=c, label=lbl)
        ax_d.plot(times, rel_l2_p, linestyle="--", color=c, alpha=0.85)

        # (e) Interface continuity jumps of u & p vs iterations
        ax_e.plot(iters, cont_u, linestyle="-", color=c, label=lbl)
        ax_e.plot(iters, cont_p, linestyle="--", color=c, alpha=0.85)

        # (f) Traction jump vs iterations
        ax_f.plot(iters, flux_jmp, linestyle="-", color=c, label=lbl)

    # (a) Formatting + local legend for residual types
    ax_a.axhline(1e-9, linestyle=":", color="black", linewidth=1.3)
    ax_a.set_title("(a) Relative CG Residual vs. Iteration")
    ax_a.set_xlabel("Iteration")
    ax_a.set_ylabel("Relative CG Residual")
    ax_a.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_a.set_xscale('symlog', linthresh=1, linscale=0.3)
    ax_a.set_yscale('log')
    # ax_a.set_xlim(left=0)
    ax_a.legend(
        handles=[
            Line2D([], [], color="gray", linestyle="-", label="True residual"),
            Line2D([], [], color="gray", linestyle="--", label="Recursive residual"),
            Line2D([], [], color="black", linestyle=":", label="tol = 1e-9"),
        ],
        fontsize=9,
        loc="upper right",
    )

    # (b) Formatting
    ax_b.set_title(r"(b) Relative $L^2$ Error ($\mathbf{u}$) vs. Iteration")
    ax_b.set_xlabel("Iteration")
    ax_b.set_ylabel(r"Relative $L^2$ Error ($\mathbf{u}$)")
    ax_b.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_b.set_xscale('symlog', linthresh=1, linscale=0.3)
    ax_b.set_yscale('log')
    # ax_b.set_xlim(left=0)

    # (c) Formatting + local legend for pressure error vs divergence residual
    ax_c.set_title(r"(c) Relative $L^2$ Error ($p$) & $\|\nabla \cdot \mathbf{u}\|$ vs. Iteration")
    ax_c.set_xlabel("Iteration")
    ax_c.set_ylabel("Error / Divergence Residual")
    ax_c.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_c.set_xscale('symlog', linthresh=1, linscale=0.3)
    ax_c.set_yscale('log')
    # ax_c.set_xlim(left=0)
    ax_c.legend(
        handles=[
            Line2D([], [], color="gray", linestyle="-", label=r"$e_{L^2}(p)$"),
            Line2D([], [], color="gray", linestyle="--", label=r"$\|\nabla \cdot \mathbf{u}\|$"),
        ],
        fontsize=9,
        loc="upper right",
    )

    # (d) Formatting + local legend for velocity vs pressure L2 error
    ax_d.set_title(r"(d) Relative $L^2$ Error ($\mathbf{u}, p$) vs. Time")
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylabel(r"Relative $L^2$ Error")
    ax_d.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_d.set_xscale('symlog', linthresh=1, linscale=0.3)
    ax_d.set_yscale('log')
    # ax_d.set_xlim(left=0)
    ax_d.legend(
        handles=[
            Line2D([], [], color="gray", linestyle="-", label=r"$e_{L^2}(\mathbf{u})$"),
            Line2D([], [], color="gray", linestyle="--", label=r"$e_{L^2}(p)$"),
        ],
        fontsize=9,
        loc="upper right",
    )

    # (e) Formatting + local legend for continuity jump types
    ax_e.set_title(r"(e) Interface Continuity Jumps ($[\mathbf{u}], [p]$) vs. Iteration")
    ax_e.set_xlabel("Iteration")
    ax_e.set_ylabel("RMS Continuity Jump")
    ax_e.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_e.set_xscale('symlog', linthresh=1, linscale=0.3)
    ax_e.set_yscale('log')
    # ax_e.set_xlim(left=0)
    ax_e.legend(
        handles=[
            Line2D([], [], color="gray", linestyle="-", label=r"Velocity jump $[\mathbf{u}]$"),
            Line2D([], [], color="gray", linestyle="--", label=r"Pressure jump $[p]$"),
        ],
        fontsize=9,
        loc="upper right",
    )

    # (f) Formatting
    ax_f.set_title("(f) Interface Traction Jump vs. Iteration")
    ax_f.set_xlabel("Iteration")
    ax_f.set_ylabel("RMS Traction Jump")
    ax_f.grid(True, which="both", linestyle="--", alpha=0.4)
    # ax_f.set_xscale('symlog', linthresh=1, linscale=0.3)
    ax_f.set_yscale('log')
    # ax_f.set_xlim(left=0)

    # Global legend at the bottom of the figure for all `r` method labels
    method_handles = [
        Line2D([], [], color=colors[i], linestyle="-", linewidth=2.0, label=labels[i])
        for i in range(r)
    ]
    fig.legend(
        handles=method_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
        ncol=min(r, 8),
        frameon=True,
        fontsize=12,
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    os.makedirs('figures/cg_plots', exist_ok=True)
    plt.savefig(filename, format="png", bbox_inches="tight")
    plt.close(fig)

for i, problem in enumerate(problems):
    cg_data_dicts = []
    subproblem = subproblem_dict[problem][2]
    for method in target:
        common_name = f'{problem}_{subproblem}_{N}_{plot_n}_{method}_{seed}'
        filename = f'data/cg_dicts/{common_name}_cg_data_dict' + '.pt'

        cg_data_dicts.append(torch.load(filename))
    
    common_name_save = f'{problem}_{subproblem}_{N}_{plot_n}_{seed}_Compare_CG'
    savename = f'figures/cg_plots/{common_name_save}_cg_plot' + '.png' 
    
    plotter = plot_cg_history_stokes if problem == 'Stokes' else plot_cg_history
    plotter(cg_data_dicts, t_offsets_list[i], labels, colors=None, filename=savename)

print(f'Job done!')
