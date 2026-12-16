#!/bin/bash

# Varying number of subdomains (N^2) for a fixed problem
SEED=1234567
OUT_DIR="Exp/tab_4"
OUT_FILE="${OUT_DIR}/Exp_tab_4_N_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

SIZES=(4 16 64 256 1024 4096)

# ==============================================================================
# 1. Poisson Equation (hein_3)
# ==============================================================================
printf "\nPoisson\n" >> "$OUT_FILE"
POISSON_BASE="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-12 --tol 1e-9 --maxiter 300 -p hein_3"

printf "\nFD3-Red\n" >> "$OUT_FILE"
for SIZE in "${SIZES[@]}"; do
    printf "\nN:%s, hein_3 \n" "$SIZE" >> "$OUT_FILE"
    python run_Poisson.py $POISSON_BASE --size "$SIZE" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# printf "\nFD3-Full\n" >> "$OUT_FILE"
# for SIZE in "${SIZES[@]}"; do
#     printf "\nN:%s, hein_3 \n" "$SIZE" >> "$OUT_FILE"
#     if [ "$SIZE" -eq 4096 ]; then
#         printf "Skipped\n" >> "$OUT_FILE"
#     else
#         python run_Poisson.py $POISSON_BASE --geneo_rb --size "$SIZE" >> "$OUT_FILE" 2>&1
#     fi
# done
# printf "\n" >> "$OUT_FILE"

# ==============================================================================
# 2. Wave Equation (cos_2)
# ==============================================================================
printf "\nWave\n" >> "$OUT_FILE"
WAVE_BASE="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-2 --tol 1e-9 --maxiter 500 -p cos_2"

printf "\nFD3-Red\n" >> "$OUT_FILE"
for SIZE in "${SIZES[@]}"; do
    printf "\nN:%s, cos_2 \n" "$SIZE" >> "$OUT_FILE"
    python run_Wave.py $WAVE_BASE --size "$SIZE" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# printf "\nFD3-Full\n" >> "$OUT_FILE"
# for SIZE in "${SIZES[@]}"; do
#     printf "\nN:%s, cos_2 \n" "$SIZE" >> "$OUT_FILE"
#     if [ "$SIZE" -eq 4096 ]; then
#         printf "Skipped\n" >> "$OUT_FILE"
#     else
#         python run_Wave.py $WAVE_BASE --geneo_rb --size "$SIZE" >> "$OUT_FILE" 2>&1
#     fi
# done
# printf "\n" >> "$OUT_FILE"
