#!/bin/bash

# Multi-trial variability across 10 independent random seeds
SEEDS=(1234567 2497554 3424666 4153699 4871723 5273204 5336491 7262336 7578926 9529547)
OUT_DIR="Exp/tab_12"
OUT_FILE="${OUT_DIR}/Exp_tab_12_seed_MULTIPLE.txt"

mkdir -p "$OUT_DIR"

# Write seed list header (overwrite on first entry, append the rest)
printf "Seed: %s\n" "${SEEDS[0]}" > "$OUT_FILE"
for SEED in "${SEEDS[@]:1}"; do
    printf "Seed: %s\n" "$SEED" >> "$OUT_FILE"
done

COMMON_FLAGS="--threads 32 --seed_var --seed_var_range 9999 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --tol 1e-9 --size 64"

# ==============================================================================
# 1. Poisson Equation (hein_5)
# ==============================================================================
printf "\nPoisson\n" >> "$OUT_FILE"

printf "\nFD3-Red\n" >> "$OUT_FILE"
for SEED in "${SEEDS[@]}"; do
    printf "\nSeed: %s \n" "$SEED" >> "$OUT_FILE"
    python run_Poisson.py $COMMON_FLAGS --seed "$SEED" --n 60 --M 800 --geneo_tau 1e-12 --maxiter 300 -p hein_5 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

printf "\nFD3-Full\n" >> "$OUT_FILE"
for SEED in "${SEEDS[@]}"; do
    printf "\nSeed: %s \n" "$SEED" >> "$OUT_FILE"
    python run_Poisson.py $COMMON_FLAGS --seed "$SEED" --n 60 --M 800 --geneo_rb --geneo_tau 1e-12 --maxiter 300 -p hein_5 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# ==============================================================================
# 2. Stokes Equations (test_16)
# ==============================================================================
printf "\nStokes\n" >> "$OUT_FILE"

printf "\nFD3-Red\n" >> "$OUT_FILE"
for SEED in "${SEEDS[@]}"; do
    printf "\nSeed: %s \n" "$SEED" >> "$OUT_FILE"
    python run_Stokes.py $COMMON_FLAGS --seed "$SEED" --geneo_tau 1e-12 --maxiter 500 -p test_16 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

printf "\nFD3-Full\n" >> "$OUT_FILE"
for SEED in "${SEEDS[@]}"; do
    printf "\nSeed: %s \n" "$SEED" >> "$OUT_FILE"
    python run_Stokes.py $COMMON_FLAGS --seed "$SEED" --geneo_rb --geneo_tau 1e-12 --maxiter 500 -p test_16 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# ==============================================================================
# 3. Wave Equation (cos_sqrt32)
# ==============================================================================
printf "\nWave\n" >> "$OUT_FILE"

printf "\nFD3-Red: tau 1e-2\n" >> "$OUT_FILE"
for SEED in "${SEEDS[@]}"; do
    printf "\nSeed: %s \n" "$SEED" >> "$OUT_FILE"
    python run_Wave.py $COMMON_FLAGS --seed "$SEED" --n 60 --M 800 --geneo_tau 1e-2 --maxiter 500 -p cos_sqrt32 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

printf "\nFD3-Full: tau 1e-2\n" >> "$OUT_FILE"
for SEED in "${SEEDS[@]}"; do
    printf "\nSeed: %s \n" "$SEED" >> "$OUT_FILE"
    python run_Wave.py $COMMON_FLAGS --seed "$SEED" --n 60 --M 800 --geneo_rb --geneo_tau 1e-2 --maxiter 500 -p cos_sqrt32 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

