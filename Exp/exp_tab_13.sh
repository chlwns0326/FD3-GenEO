#!/bin/bash

# SVD truncation threshold (gamma) sensitivity study (2D Poisson)
SEED=1234567
OUT_DIR="Exp/tab_13"
OUT_FILE="${OUT_DIR}/Exp_tab_13_SVDthreshold_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"
printf "FD3 Red gamma_def: eps*max(ncol*nrow)*0.01 ~~ 8.813e-15/8.669e-15/8.533e-15\n" >> "$OUT_FILE"
printf "DDELM gamma_def: eps*max(ncol*nrow)*0.01 ~~ 8.280e-15/8.271e-15/8.269e-15\n" >> "$OUT_FILE"

GAMMA_LABELS=("Gamma 0" "Gamma def" "Gamma 1e-12" "Gamma 1e-10" "Gamma 1e-8")
FD3_RCONDS=(0 .01 1.15 115 11500)
DDELM_RCONDS=(0 .01 1.21 121 12100)

BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --tol 1e-9 --size 64 -p hein_5 --keep_heavy"

printf "\nPoisson\n" >> "$OUT_FILE"

# FD3-Red
printf "\nFD3-Red\n" >> "$OUT_FILE"
for i in "${!GAMMA_LABELS[@]}"; do
    printf "\n%s\n" "${GAMMA_LABELS[$i]}" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --solver defl_geneo --geneo_tau 1e-12 --rcond "${FD3_RCONDS[$i]}" --maxiter 300 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# DDELM
printf "\nDDELM: rcond .01\n" >> "$OUT_FILE"
for i in "${!GAMMA_LABELS[@]}"; do
    printf "\n%s\n" "${GAMMA_LABELS[$i]}" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --solver ddelm --ddelm_theta .3 --rcond "${DDELM_RCONDS[$i]}" --maxiter 4000 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"
