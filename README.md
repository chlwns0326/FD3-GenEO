# [A Fully Dual Domain Decomposition Method for Extreme Learning Machines Using GenEO Spectral Coarse Spaces] (WIP)

Official PyTorch implementation for the paper **"[A Fully Dual Domain Decomposition Method for Extreme Learning Machines Using GenEO Spectral Coarse Spaces]"** by [Byungeun Ryoo], [Jun Choi], and [Chang-Ock Lee] ([Venue/Year], [arXiv link]).

## Overview
This repository provides the solver implementations and experiment scripts for solving 2D PDEs (Poisson, Space-Time Wave, Steady Stokes, and Heterogeneous Diffusion) using Domain Decomposition with Extreme Learning Machines (ELMs) and two-level deflation/GenEO preconditioning (**FD3**), alongside comparisons against **DDELM** and **Block RRQR-LSQR**.

---

## Requirements & Installation

The code runs on CPU in double precision (`torch.float64`).

* **Minimum Requirements:** Python `3.10+` and PyTorch `2.0+` (required for `torch.func.vmap` and `jacrev`).
* **Tested Environment:** Python `3.14.7`, PyTorch `2.10.0`, NumPy `2.5.3`, SciPy `1.18.1`, Matplotlib `3.11.2`, `psutil` `7.2.2`.

```bash
git clone https://github.com/chlwns0326/FD3-GenEO.git
cd FD3-GenEO
pip install -r requirements.txt
```

*(Or install directly via `pip install "torch>=2.0.0" "numpy>=1.24.0" "scipy>=1.10.0" "matplotlib>=3.7.0" "psutil>=5.9.0"`.)*

---

## Repository Structure

```text
├── base_class.py            # Core YKDD solver class, mesh/interface assembly, PCG, and error metrics
├── Stokes_class.py          # Stokes equation operator and error/history extensions
├── Wave_class.py            # Space-time wave equation operator and extensions
├── RRQR_class.py            # Overlapping/nonoverlapping FBPINN-ELM + RRQR-LSQR baseline
├── runtime_constants.py     # Global runtime configuration (vmap chunk_size)
│
├── run_Poisson.py           # Main script: 2D Poisson experiments
├── run_Stokes.py            # Main script: 2D Steady Stokes experiments
├── run_Wave.py              # Main script: 1D+1D Space-Time Wave experiments
├── generate_hetero.py       # Reference Q1-FEM data generator for heterogeneous Poisson
├── run_Poisson_hetero.py    # Main script: Heterogeneous diffusion Poisson experiments
├── run_RRQR.py              # Main script: RRQR-LSQR comparison experiments
├── cg_plot.py               # Generates multi-panel CG convergence comparison plots
│
├── requirements.txt         # Minimal Python dependencies
├── Exp/                     # Batch shell scripts (.sh) and reference result logs (.txt)
└── figures/                 # Paper figures and generated solution/error plots
```

---

## Quickstart: Running Experiments

### 1. 2D Poisson Equation
Run **FD3-RB** (default `defl_geneo`) or **FD3** (add `--geneo_rb`):
```bash
# FD3-RB (default, Red subdomains for the Red-black checkerboard GenEO coarse space)
python run_Poisson.py --threads 32 --seed 1234567 --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-12 --tol 1e-9 --maxiter 300 --size 64 -p hein_5

# FD3 (all subdomains)
python run_Poisson.py --threads 32 --seed 1234567 --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_rb --geneo_tau 1e-12 --tol 1e-9 --maxiter 300 --size 64 -p hein_5
```

### 2. 2D Stokes Equations
```bash
# FD3-RB
python run_Stokes.py --threads 32 --seed 1234567 --seed_var --seed_var_range 9999 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-12 --tol 1e-9 --maxiter 500 --size 64 -p test_16
```

### 3. Space-Time Wave Equation
```bash
# FD3-RB
python run_Wave.py --threads 32 --seed 1234567 --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-2 --tol 1e-9 --maxiter 500 --size 64 -p cos_sqrt32
```

### 4. Heterogeneous Coefficient Poisson Equation
First, generate the high-contrast Q1-FEM reference solution (saved to `train_sol_data/`):
```bash
python generate_hetero.py
```
Then run the solver:
```bash
# FD3-RB
python run_Poisson_hetero.py --threads 32 --seed 1234567 --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 60 --plot_n 60 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-12 --tol 1e-9 --maxiter 1000 --size 64 -p hetero_16
```

### 5. RRQR-LSQR Baseline Comparison
```bash
# Nonoverlapping RRQR
python run_RRQR.py --threads 32 --seed 1234567 --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --solver rrqr --sigma 1e-11 --nonoverlap --no_bias --stop_tol --soft_bc --tol 1e-9 --size 64 --maxiter 4000 -p hein_5
```

---

## Solver Mapping & Key Arguments

| Method in Paper | CLI Flags | Description |
| :--- | :--- | :--- |
| **FD3** | `--solver defl_geneo --geneo_rb` | Two-level deflation with GenEO coarse space on all subdomains |
| **FD3-RB** | `--solver defl_geneo` | Red-black checkerboard GenEO coarse space (default) |
| **FD3-geo** | `--solver defl` | Two-level deflation with geometric (vertex/interface) coarse space |
| **DDELM** | `--solver ddelm` | Primal-dual DDELM with Neumann-Neumann preconditioner |
| **RRQR-LSQR** | `run_RRQR.py --solver rrqr` | Overlapping FBPINN-ELM with local $\sigma$-RRQR + LSQR |

### Common CLI Options
* `--size`: Total number of subdomains $N^2$ (must be a square integer, e.g., `4`, `16`, `64`, `256`).
* `--n`: Number of collocation points per axis per subdomain.
* `--M`: Number of hidden neurons per subdomain (per field component for Stokes).
* `--tol` / `--maxiter`: Relative CG stopping tolerance and maximum iterations.
* `--geneo_tau`: Eigenvalue threshold $\tau$ for GenEO coarse space selection.
* `--threads`: Number of OpenMP CPU threads (`OMP_NUM_THREADS`; paper timings recorded with `--threads 32`).
* `--save_img_paper`: Saves high-DPI 2D solution and log-error plots to `figures/`.
* `--keep_heavy`: Records full per-iteration metrics and saves `.pt` history files to `data/cg_dicts/`.

---

## Reproducing Paper Tables & Figures

All experiment batch scripts (`.sh`) are located directly in `Exp/` and write their logs (`.txt`) into corresponding subdirectories (`Exp/Basic/`, `Exp/fig_cg/`, `Exp/tab_*/`). Note that running a `.sh` script will overwrite its reference `.txt` log file with fresh results from your machine.

| Paper Section / Table | Script Path | Description |
| :--- | :--- | :--- |
| **Table 1-3** | `Exp/exp_basic.sh` | Base experiments for Poisson, Wave, and Stokes ($N^2 \in [4, 4096]$) |
| **CG Convergence Plots** | `Exp/exp_fig_cg.sh` | Generates `.pt` trajectory histories for `cg_plot.py` |
| **Table 4** | `Exp/Exp_tab_4_N_1234567.sh` | Scaling ($N^2 \in [4, 4096]$) for fixed problem frequency |
| **Table 6** | `Exp/Exp_tab_6_oddN_1234567.sh` | Odd subdomain grids ($N \in \{3, 5, 9, 15\}$) for `FD3-RB` vs. `FD3` |
| **Table 7** | `Exp/Exp_tab_7_HeteroCoeff_1234567.sh` | High-contrast heterogeneous diffusion (`hetero_16`) |
| **Table 8** | `Exp/Exp_tab_8_cost_1234567.sh` | Serial/parallel wall-clock time and peak memory usage |
| **Table 9** | `Exp/Exp_tab_9_tau_1234567.sh` | Sensitivity to GenEO threshold $\tau$ and coarse dimension |
| **Table 10** | `Exp/Exp_tab_10_cost_1234567.sh` | Computational cost of overlapping vs. non-overlapping `RRQR+LSQR` |
| **Table 11** | `Exp/Exp_tab_11_M_1234567.sh` | Subdomain width $M \in \{400, 800, 1200, 1600\}$ (`FD3-RB` vs. `RRQR+LSQR`) |
| **Table 12** | `Exp/Exp_tab_12_seed_MULTIPLE.sh` | Multi-trial robustness across 10 random seeds |
| **Table 13** | `Exp/Exp_tab_13_SVDthreshold_1234567.sh` | SVD truncation threshold $\gamma$ sensitivity |
| **Table 14** | `Exp/Exp_tab_14_MiscFactor_1234567.sh` | Sensitivity to $\tau$, interface weights, collocation grid $n$, and init scale $c$ |
| **Table 15** | `Exp/Exp_tab_15_CGprecision_1234567.sh` | Finite-precision stability diagnostics at CG termination |
| **Table 16** | `Exp/Exp_tab_16_abl_1234567.sh` | Component-wise ablation (`LSQR` overlapping vs. non-overlapping) |
| **Table 17** | `Exp/Exp_tab_17_StokesDiag_1234567.sh` | Stokes velocity/pressure/divergence & interface jump diagnostics |
| **Table 18** | `Exp/Exp_tab_18_ParamStudy_1234567.sh` | Controlled one-at-a-time parameter study ($N^2$, $n$, $M$) |

**CG Convergence Plots:** Run `bash Exp/exp_fig_cg.sh` (which passes `--keep_heavy` to populate `data/cg_dicts/`), then run:
```bash
python cg_plot.py
```
*(Note: Update `t_offsets_list` in `cg_plot.py` with the setup times reported in stdout if reproducing wall-clock time curves on your hardware.)*

---

## Citation

If you find this code useful in your research, please cite:
```bibtex
@article{yourkey2026,
  title   = {[Your Paper Title]},
  author  = {[Your Authors]},
  journal = {[Journal / arXiv]},
  year    = {2026}
}
```

## License
This project is licensed under the [MIT License](LICENSE).
