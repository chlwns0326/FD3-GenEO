#!/bin/bash

# Controlled one-at-a-time parameter study (2D Poisson, FD3-Red)
SEED=1234567
OUT_DIR="Exp/tab_18"
OUT_FILE="${OUT_DIR}/Exp_tab_18_ParamStudy_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"
printf "\nControlled one-at-a-time parameter study\n" >> "$OUT_FILE"
printf "\nPoisson\n" >> "$OUT_FILE"
printf "\nFD3-Red\n" >> "$OUT_FILE"

BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-12 --tol 1e-9 --maxiter 300 -p hein_4"

# 1. Domain decomposition (N^2)
printf "\nDomain decomposition\n" >> "$OUT_FILE"
for SIZE in 4 16 64 256 1024; do
    printf "\nN = %s \n" "$SIZE" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --n 60 --M 400 --size "$SIZE" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# 2. Sampling resolution (n)
printf "\nSampling resolution\n" >> "$OUT_FILE"
for N_PTS in 20 40 60 80 120; do
    printf "\nn = %s \n" "$((N_PTS + 1))" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --n "$N_PTS" --M 400 --size 16 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# 3. Network size (M)
printf "\nNetwork size\n" >> "$OUT_FILE"
for M in 100 200 400 800 1200; do
    printf "\nM = %s \n" "$M" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --n 60 --M "$M" --size 16 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"
