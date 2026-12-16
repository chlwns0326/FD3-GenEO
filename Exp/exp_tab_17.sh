#!/bin/bash

# Stokes physical and interface diagnostics across solvers and wavenumbers
SEED=1234567
OUT_DIR="Exp/tab_17"
OUT_FILE="${OUT_DIR}/Exp_tab_17_StokesDiag_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --error_n 128 --plot_n 127 --lin_solver cg_cond --tol 1e-9 --size 64"

# ==============================================================================
# 1. Method Variation (m = 4, 16)
# ==============================================================================
printf "\nMethod\n" >> "$OUT_FILE"
printf "\nStokes\n" >> "$OUT_FILE"

METHOD_LABELS=("FD3-Red" "FD3-Full" "FD3-geo" "DDELM: rcond .01")
METHOD_ARGS=(
    "--solver defl_geneo --geneo_tau 1e-12 --maxiter 500"
    "--solver defl_geneo --geneo_rb --geneo_tau 1e-12 --maxiter 500"
    "--solver defl --maxiter 4000"
    "--solver ddelm --ddelm_theta .0 --rcond .01 --maxiter 4000"
)

for M_WAVE in 4 16; do
    printf "\nm = %s\n" "$M_WAVE" >> "$OUT_FILE"
    for i in "${!METHOD_LABELS[@]}"; do
        printf "\n%s\n" "${METHOD_LABELS[$i]}" >> "$OUT_FILE"
        python run_Stokes.py $BASE_FLAGS -p "test_${M_WAVE}" ${METHOD_ARGS[$i]} >> "$OUT_FILE" 2>&1
    done
    printf "\n" >> "$OUT_FILE"
done

# ==============================================================================
# 2. Wavenumber Variation (FD3-Red, m = 2, 4, 8, 16)
# ==============================================================================
printf "\nWavenumber\n" >> "$OUT_FILE"
printf "\nStokes\n" >> "$OUT_FILE"

for M_WAVE in 2 4 8 16; do
    printf "\nm = %s\n" "$M_WAVE" >> "$OUT_FILE"
    python run_Stokes.py $BASE_FLAGS --solver defl_geneo --geneo_tau 1e-12 --maxiter 500 -p "test_${M_WAVE}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"
