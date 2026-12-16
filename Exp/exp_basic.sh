#!/bin/bash

# Weak scaling baseline experiments across Poisson, Wave, and Stokes PDEs
SEED=1234567
OUT_DIR="Exp/Basic"
POISSON_OUT="${OUT_DIR}/Poisson_weak_${SEED}.txt"
WAVE_OUT="${OUT_DIR}/Wave_weak_${SEED}.txt"
STOKES_OUT="${OUT_DIR}/Stokes_weak_${SEED}.txt"

mkdir -p "$OUT_DIR"

printf "Seed: %s\n" "$SEED" > "$POISSON_OUT"
printf "Seed: %s\n" "$SEED" > "$WAVE_OUT"
printf "Seed: %s\n" "$SEED" > "$STOKES_OUT"

SIZES=(4 16 64 256 1024 4096)

# ==============================================================================
# 1. Poisson Equation (Weak Scaling)
# ==============================================================================
POISSON_PROBS=(hein_3 hein_4 hein_5 hein_6 hein_7 hein_8)
POISSON_BASE="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --tol 1e-9 --save_img_paper"

printf "\nFD3-Red\n" >> "$POISSON_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${POISSON_PROBS[$i]}" >> "$POISSON_OUT"
    python run_Poisson.py $POISSON_BASE --solver defl_geneo --geneo_tau 1e-12 --maxiter 300 --size "${SIZES[$i]}" -p "${POISSON_PROBS[$i]}" >> "$POISSON_OUT" 2>&1
done
printf "\n" >> "$POISSON_OUT"

printf "\nFD3-Full\n" >> "$POISSON_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${POISSON_PROBS[$i]}" >> "$POISSON_OUT"
    python run_Poisson.py $POISSON_BASE --solver defl_geneo --geneo_rb --geneo_tau 1e-12 --maxiter 300 --size "${SIZES[$i]}" -p "${POISSON_PROBS[$i]}" >> "$POISSON_OUT" 2>&1
done
printf "\n" >> "$POISSON_OUT"

printf "\nFD3-geo\n" >> "$POISSON_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${POISSON_PROBS[$i]}" >> "$POISSON_OUT"
    python run_Poisson.py $POISSON_BASE --solver defl --maxiter 1000 --size "${SIZES[$i]}" -p "${POISSON_PROBS[$i]}" >> "$POISSON_OUT" 2>&1
done
printf "\n" >> "$POISSON_OUT"

printf "\nDDELM: rcond .01\n" >> "$POISSON_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${POISSON_PROBS[$i]}" >> "$POISSON_OUT"
    python run_Poisson.py $POISSON_BASE --solver ddelm --ddelm_theta .3 --rcond .01 --maxiter 4000 --size "${SIZES[$i]}" -p "${POISSON_PROBS[$i]}" >> "$POISSON_OUT" 2>&1
done
printf "\n" >> "$POISSON_OUT"

# ==============================================================================
# 2. Wave Equation (Weak Scaling)
# ==============================================================================
WAVE_PROBS=(cos_sqrt8 cos_4 cos_sqrt32 cos_8 cos_sqrt128 cos_16)
WAVE_BASE="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --n 60 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --tol 1e-9 --save_img_paper"

printf "\nFD3-Red: tau 1e-2\n" >> "$WAVE_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${WAVE_PROBS[$i]}" >> "$WAVE_OUT"
    python run_Wave.py $WAVE_BASE --solver defl_geneo --geneo_tau 1e-2 --maxiter 500 --size "${SIZES[$i]}" -p "${WAVE_PROBS[$i]}" >> "$WAVE_OUT" 2>&1
done
printf "\n" >> "$WAVE_OUT"

printf "\nFD3-Full: tau 1e-2\n" >> "$WAVE_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${WAVE_PROBS[$i]}" >> "$WAVE_OUT"
    python run_Wave.py $WAVE_BASE --solver defl_geneo --geneo_rb --geneo_tau 1e-2 --maxiter 500 --size "${SIZES[$i]}" -p "${WAVE_PROBS[$i]}" >> "$WAVE_OUT" 2>&1
done
printf "\n" >> "$WAVE_OUT"

printf "\nFD3-geo\n" >> "$WAVE_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${WAVE_PROBS[$i]}" >> "$WAVE_OUT"
    python run_Wave.py $WAVE_BASE --solver defl --maxiter 4000 --size "${SIZES[$i]}" -p "${WAVE_PROBS[$i]}" >> "$WAVE_OUT" 2>&1
done
printf "\n" >> "$WAVE_OUT"

printf "\nDDELM\n" >> "$WAVE_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${WAVE_PROBS[$i]}" >> "$WAVE_OUT"
    if [ "${SIZES[$i]}" -ge 1024 ]; then
        printf "Skipped\n" >> "$WAVE_OUT"
    else
        python run_Wave.py $WAVE_BASE --solver ddelm --ddelm_theta .0 --rcond .01 --maxiter 20000 --size "${SIZES[$i]}" -p "${WAVE_PROBS[$i]}" >> "$WAVE_OUT" 2>&1
    fi
done
printf "\n" >> "$WAVE_OUT"

# ==============================================================================
# 3. Stokes Equations (Weak Scaling)
# ==============================================================================
STOKES_PROBS=(test_4 test_8 test_16 test_32 test_64 test_128)
STOKES_BASE="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --error_n 128 --plot_n 127 --lin_solver cg_cond --tol 1e-9 --save_img_paper"

printf "\nFD3-Red\n" >> "$STOKES_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${STOKES_PROBS[$i]}" >> "$STOKES_OUT"
    python run_Stokes.py $STOKES_BASE --solver defl_geneo --geneo_tau 1e-12 --maxiter 500 --size "${SIZES[$i]}" -p "${STOKES_PROBS[$i]}" >> "$STOKES_OUT" 2>&1
done
printf "\n" >> "$STOKES_OUT"

printf "\nFD3-Full\n" >> "$STOKES_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${STOKES_PROBS[$i]}" >> "$STOKES_OUT"
    python run_Stokes.py $STOKES_BASE --solver defl_geneo --geneo_rb --geneo_tau 1e-12 --maxiter 500 --size "${SIZES[$i]}" -p "${STOKES_PROBS[$i]}" >> "$STOKES_OUT" 2>&1
done
printf "\n" >> "$STOKES_OUT"

printf "\nFD3-geo\n" >> "$STOKES_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${STOKES_PROBS[$i]}" >> "$STOKES_OUT"
    python run_Stokes.py $STOKES_BASE --solver defl --maxiter 4000 --size "${SIZES[$i]}" -p "${STOKES_PROBS[$i]}" >> "$STOKES_OUT" 2>&1
done
printf "\n" >> "$STOKES_OUT"

printf "\nDDELM\n" >> "$STOKES_OUT"
for i in "${!SIZES[@]}"; do
    printf "\nN:%s, %s \n" "${SIZES[$i]}" "${STOKES_PROBS[$i]}" >> "$STOKES_OUT"
    python run_Stokes.py $STOKES_BASE --solver ddelm --ddelm_theta .0 --rcond .01 --maxiter 4000 --size "${SIZES[$i]}" -p "${STOKES_PROBS[$i]}" >> "$STOKES_OUT" 2>&1
done
printf "\n" >> "$STOKES_OUT"
