#!/bin/bash

# Component-wise ablation isolating the cost and stability effects of feature filtering,
# local factorization, interface Schur reduction, and coarse correction.
# (RRQR, FD3-Full, FD3-Red, and FD3-geo results are recorded in separate experiment tables.)
SEED=1234567
OUT_DIR="Exp/tab_16"
OUT_FILE="${OUT_DIR}/Exp_tab_16_abl_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --solver lsqr --sigma 1e-11 --stop_tol --size 64 --maxiter 4000 -p hein_5 --save_img_paper"

printf "\nPoisson\n" >> "$OUT_FILE"

# Overlapping: overlap ratio 2.9, bias basis term included, hard boundary constraint, tol = 1e-6
printf "\nOverlapping\n" >> "$OUT_FILE"
printf "\nLSQR, Overlapping\n" >> "$OUT_FILE"
printf "\nhein_5, N: 64 \n" >> "$OUT_FILE"
python run_RRQR.py $BASE_FLAGS --tol 1e-6 --overlap_w 2.9 >> "$OUT_FILE" 2>&1
printf "\n" >> "$OUT_FILE"

# Nonoverlapping: identical discretization and weights to FD3, replacing Schur+GenEO+CG with local LSQR
printf "\nNon-overlapping\n" >> "$OUT_FILE"
printf "\nLSQR, Nonoverlapping\n" >> "$OUT_FILE"
printf "\nhein_5, N: 64 \n" >> "$OUT_FILE"
python run_RRQR.py $BASE_FLAGS --nonoverlap --no_bias --soft_bc --tol 1e-9 >> "$OUT_FILE" 2>&1
printf "\n" >> "$OUT_FILE"
