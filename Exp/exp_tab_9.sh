#!/bin/bash

# Sensitivity to GenEO eigenvalue threshold (tau) and coarse space dimension (2D Poisson)
SEED=1234567
OUT_DIR="Exp/tab_9"
OUT_FILE="${OUT_DIR}/Exp_tab_9_tau_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

TAUS=(1e-12 1e-13 1e-14 1e-15 1e-16 1e-17 1e-18 0)
BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --tol 1e-9 --maxiter 300 --size 1024 -p hein_7"

printf "\nPoisson\n" >> "$OUT_FILE"
printf "\nFD3-Red\n" >> "$OUT_FILE"

for TAU in "${TAUS[@]}"; do
    printf "\nTau %s\n" "$TAU" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --geneo_tau "$TAU" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

