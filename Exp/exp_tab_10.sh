#!/bin/bash

# Computational cost comparison for overlapping vs. non-overlapping RRQR+LSQR (2D Poisson)
SEED=1234567
OUT_DIR="Exp/tab_10"
OUT_FILE="${OUT_DIR}/Exp_tab_10_cost_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

SIZES=(4 16 64 256)
PROBS=(hein_3 hein_4 hein_5 hein_6)
BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --solver rrqr --sigma 1e-11 --stop_tol --maxiter 4000 --save_img_paper"

printf "\nPoisson\n" >> "$OUT_FILE"
printf "\nRRQR+LSQR\n" >> "$OUT_FILE"

# Overlapping: overlap ratio 2.9, bias basis term included, hard boundary constraint, tol = 1e-6
printf "\nOverlapping\n" >> "$OUT_FILE"
for i in "${!SIZES[@]}"; do
    printf "\n%s, N: %s \n" "${PROBS[$i]}" "${SIZES[$i]}" >> "$OUT_FILE"
    python run_RRQR.py $BASE_FLAGS --tol 1e-6 --overlap_w 2.9 --size "${SIZES[$i]}" -p "${PROBS[$i]}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# Non-overlapping: identical discretization and weights to FD3, replacing Schur+GenEO+CG with local RRQR+LSQR
printf "\nNon-overlapping\n" >> "$OUT_FILE"
for i in "${!SIZES[@]}"; do
    printf "\n%s, N: %s \n" "${PROBS[$i]}" "${SIZES[$i]}" >> "$OUT_FILE"
    python run_RRQR.py $BASE_FLAGS --nonoverlap --no_bias --soft_bc --tol 1e-9 --size "${SIZES[$i]}" -p "${PROBS[$i]}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

