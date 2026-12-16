#!/bin/bash

# Wall-clock time and peak memory cost benchmark (2D Poisson)
SEED=1234567
OUT_DIR="Exp/tab_8"
OUT_FILE="${OUT_DIR}/Exp_tab_8_cost_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

SIZES=(4 16 64 256 1024 4096)
PROBS=(hein_3 hein_4 hein_5 hein_6 hein_7 hein_8)
BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --tol 1e-9"

printf "\nPoisson\n" >> "$OUT_FILE"

printf "\nFD3-Red\n" >> "$OUT_FILE"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${PROBS[$i]}" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --solver defl_geneo --geneo_tau 1e-12 --maxiter 300 --size "${SIZES[$i]}" -p "${PROBS[$i]}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

printf "\nFD3-Full\n" >> "$OUT_FILE"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${PROBS[$i]}" >> "$OUT_FILE"
	python run_Poisson.py $BASE_FLAGS --solver defl_geneo --geneo_rb --geneo_tau 1e-12 --maxiter 300 --size "${SIZES[$i]}" -p "${PROBS[$i]}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

printf "\nFD3-geo\n" >> "$OUT_FILE"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${PROBS[$i]}" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --solver defl --maxiter 1000 --size "${SIZES[$i]}" -p "${PROBS[$i]}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

printf "\nDDELM: rcond .01\n" >> "$OUT_FILE"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${PROBS[$i]}" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --solver ddelm --ddelm_theta .3 --rcond .01 --maxiter 4000 --size "${SIZES[$i]}" -p "${PROBS[$i]}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"
