#!/bin/bash

# Finite-precision stability diagnostics at CG termination (2D Poisson)
SEED=1234567
OUT_DIR="Exp/tab_15"
OUT_FILE="${OUT_DIR}/Exp_tab_15_CGprecision_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --tol 1e-9 --size 64 -p hein_5 --keep_heavy"

LABELS=("FD3-Red" "FD3-Full" "FD3-geo" "DDELM: rcond .01")
SOLVER_ARGS=(
    "--solver defl_geneo --geneo_tau 1e-12 --maxiter 300"
    "--solver defl_geneo --geneo_rb --geneo_tau 1e-12 --maxiter 300"
    "--solver defl --maxiter 1000"
    "--solver ddelm --ddelm_theta .3 --rcond .01 --maxiter 4000"
)

for i in "${!LABELS[@]}"; do
    printf "\n%s\n" "${LABELS[$i]}" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS ${SOLVER_ARGS[$i]} >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"
