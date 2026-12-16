#!/bin/bash

# Experiment for plotting CG iteration diagnostics across Poisson, Wave, and Stokes PDEs
SEED=1234567
OUT_DIR="Exp/fig_cg"
OUT_FILE="${OUT_DIR}/Exp_fig_cg_${SEED}.txt"

mkdir -p "$OUT_DIR"

printf "Seed: %s\n" "$SEED" > "$OUT_FILE"
printf "\nCG iteration diagnostic\n" >> "$OUT_FILE"

COMMON_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --error_n 128 --plot_n 127 --lin_solver cg_cond --tol 1e-13 --maxiter 500 --size 64 --keep_heavy"

# ==============================================================================
# 1. Poisson Equation (N^2 = 64, hein_5)
# ==============================================================================
printf "\nPoisson\n" >> "$OUT_FILE"
POISSON_LABELS=("FD3-Red" "FD3-Full" "FD3-geo" "DDELM: rcond .01")
POISSON_ARGS=(
    "--solver defl_geneo --geneo_tau 1e-12"
    "--solver defl_geneo --geneo_rb --geneo_tau 1e-12"
    "--solver defl"
    "--solver ddelm --ddelm_theta .3 --rcond .01"
)

for i in "${!POISSON_LABELS[@]}"; do
    printf "\n%s\n" "${POISSON_LABELS[$i]}" >> "$OUT_FILE"
    printf "\nN:64, hein_5 \n" >> "$OUT_FILE"
    python run_Poisson.py $COMMON_FLAGS --n 60 --M 800 -p hein_5 ${POISSON_ARGS[$i]} >> "$OUT_FILE" 2>&1
    printf "\n" >> "$OUT_FILE"
done

# ==============================================================================
# 2. Wave Equation (N^2 = 64, cos_sqrt32)
# ==============================================================================
printf "\nWave\n" >> "$OUT_FILE"
WAVE_LABELS=("FD3-Red: tau 1e-2" "FD3-Full: tau 1e-2" "FD3-geo" "DDELM")
WAVE_ARGS=(
    "--solver defl_geneo --geneo_tau 1e-2"
    "--solver defl_geneo --geneo_rb --geneo_tau 1e-2"
    "--solver defl"
    "--solver ddelm --ddelm_theta .0 --rcond .01"
)

for i in "${!WAVE_LABELS[@]}"; do
    printf "\n%s\n" "${WAVE_LABELS[$i]}" >> "$OUT_FILE"
    printf "\nN:64, cos_sqrt32 \n" >> "$OUT_FILE"
    python run_Wave.py $COMMON_FLAGS --n 60 --M 800 -p cos_sqrt32 ${WAVE_ARGS[$i]} >> "$OUT_FILE" 2>&1
    printf "\n" >> "$OUT_FILE"
done

# ==============================================================================
# 3. Stokes Equations (N^2 = 64, test_16)
# ==============================================================================
printf "\nStokes\n" >> "$OUT_FILE"
STOKES_LABELS=("FD3-Red" "FD3-Full" "FD3-geo" "DDELM")
STOKES_ARGS=(
    "--solver defl_geneo --geneo_tau 1e-12"
    "--solver defl_geneo --geneo_rb --geneo_tau 1e-12"
    "--solver defl"
    "--solver ddelm --ddelm_theta .0 --rcond .01"
)

for i in "${!STOKES_LABELS[@]}"; do
    printf "\n%s\n" "${STOKES_LABELS[$i]}" >> "$OUT_FILE"
    printf "\nN:64, test_16 \n" >> "$OUT_FILE"
    python run_Stokes.py $COMMON_FLAGS -p test_16 ${STOKES_ARGS[$i]} >> "$OUT_FILE" 2>&1
    printf "\n" >> "$OUT_FILE"
done
