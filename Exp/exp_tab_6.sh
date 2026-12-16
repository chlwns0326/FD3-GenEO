#!/bin/bash

# Odd grid sizes (N = 3, 5, 9, 15 -> N^2 = 9, 25, 81, 225) comparing FD3-Red and FD3-Full
SEED=1234567
OUT_DIR="Exp/tab_6"
OUT_FILE="${OUT_DIR}/Exp_tab_6_oddN_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

SIZES=(9 25 81 225)
BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --geneo_tau 1e-12 --tol 1e-9 --maxiter 300 -p hein_3"

printf "\nPoisson\n" >> "$OUT_FILE"

printf "\nFD3-Red\n" >> "$OUT_FILE"
for SIZE in "${SIZES[@]}"; do
    printf "\nN:%s, hein_3 \n" "$SIZE" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --size "$SIZE" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

printf "\nFD3-Full\n" >> "$OUT_FILE"
for SIZE in "${SIZES[@]}"; do
    printf "\nN:%s, hein_3 \n" "$SIZE" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --geneo_rb --size "$SIZE" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"
