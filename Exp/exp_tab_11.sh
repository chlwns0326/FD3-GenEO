#!/bin/bash

# Varying number of neurons per subdomain (M) comparing FD3-Red and RRQR+LSQR (2D Poisson)
SEED=1234567
OUT_DIR="Exp/tab_11"
OUT_FILE="${OUT_DIR}/Exp_tab_11_M_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

MS=(400 800 1200 1600)
SIGMAS=(1e-11 1e-7)

printf "\nPoisson\n" >> "$OUT_FILE"

# ==============================================================================
# 1. FD3-Red
# ==============================================================================
printf "\nFD3-Red\n" >> "$OUT_FILE"
FD3_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-12 --tol 1e-9 --maxiter 300 --size 64 -p hein_5"

for M in "${MS[@]}"; do
    printf "\nM %s\n" "$M" >> "$OUT_FILE"
    python run_Poisson.py $FD3_FLAGS --M "$M" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# ==============================================================================
# 2. RRQR+LSQR
# ==============================================================================
printf "\nRRQR+LSQR\n" >> "$OUT_FILE"
RRQR_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --error_n 128 --plot_n 127 --solver rrqr --stop_tol --size 64 --maxiter 4000 -p hein_5"

# Overlapping: overlap ratio 2.9, bias basis term included, hard boundary constraint, tol = 1e-6
printf "\nOverlapping\n" >> "$OUT_FILE"
for SIGMA in "${SIGMAS[@]}"; do
    printf "\nRRQR+LSQR, Overlapping, sigma=%s\n" "$SIGMA" >> "$OUT_FILE"
    for M in "${MS[@]}"; do
        printf "\nM %s\n" "$M" >> "$OUT_FILE"
        python run_RRQR.py $RRQR_FLAGS --sigma "$SIGMA" --tol 1e-6 --overlap_w 2.9 --M "$M" >> "$OUT_FILE" 2>&1
    done
    printf "\n" >> "$OUT_FILE"
done

# Non-overlapping: identical discretization and weights to FD3, replacing Schur+GenEO+CG with local RRQR+LSQR
printf "\nNonoverlapping\n" >> "$OUT_FILE"
for SIGMA in "${SIGMAS[@]}"; do
    printf "\nRRQR+LSQR, Nonoverlapping, sigma=%s\n" "$SIGMA" >> "$OUT_FILE"
    for M in "${MS[@]}"; do
        printf "\nM %s\n" "$M" >> "$OUT_FILE"
        python run_RRQR.py $RRQR_FLAGS --sigma "$SIGMA" --nonoverlap --no_bias --soft_bc --tol 1e-9 --M "$M" >> "$OUT_FILE" 2>&1
    done
    printf "\n" >> "$OUT_FILE"
done

