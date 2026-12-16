#!/bin/bash

# Heterogeneous diffusion coefficient experiments for 2D Poisson (hetero_16)
SEED=1234567
OUT_DIR="Exp/tab_7"
OUT_FILE="${OUT_DIR}/Exp_tab_7_HeteroCoeff_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

SIZES=(4 16 64 256 1024)
BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var_range 9999 --n 60 --M 800 --error_n 60 --plot_n 60 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-12 --tol 1e-9 --maxiter 1000 -p hetero_16 --keep_heavy"

printf "\nPoisson\n" >> "$OUT_FILE"

printf "\nFD3-Red\n" >> "$OUT_FILE"
for SIZE in "${SIZES[@]}"; do
    printf "\nN:%s, hetero_16 \n" "$SIZE" >> "$OUT_FILE"
    python run_Poisson_hetero.py $BASE_FLAGS --size "$SIZE" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

printf "\nFD3-Full\n" >> "$OUT_FILE"
for SIZE in "${SIZES[@]}"; do
    printf "\nN:%s, hetero_16 \n" "$SIZE" >> "$OUT_FILE"
    python run_Poisson_hetero.py $BASE_FLAGS --geneo_rb --size "$SIZE" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"
