#!/bin/bash

# One-factor-at-a-time hyperparameter sensitivity study
SEED=1234567
OUT_DIR="Exp/tab_14"
OUT_FILE="${OUT_DIR}/Exp_tab_14_MiscFactor_${SEED}.txt"

mkdir -p "$OUT_DIR"
printf "Seed: %s\n" "$SEED" > "$OUT_FILE"

BASE_FLAGS="--threads 32 --seed ${SEED} --seed_var --seed_var_range 9999 --M 800 --error_n 128 --plot_n 127 --lin_solver cg_cond --solver defl_geneo --tol 1e-9 --size 64"

# ==============================================================================
# 1. GenEO Eigenvalue Threshold (tau) - Poisson
# ==============================================================================
printf "\nGenEO tau Poisson\n" >> "$OUT_FILE"
printf "\nPoisson\n" >> "$OUT_FILE"
printf "\nFD3-Red\n" >> "$OUT_FILE"

POISSON_TAUS=(1e-4 1e-8 1e-12 1e-14)
for TAU in "${POISSON_TAUS[@]}"; do
    printf "\nTau %s\n" "$TAU" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --n 60 --geneo_tau "$TAU" --rcond 0 --maxiter 300 -p hein_5 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# ==============================================================================
# 2. GenEO Eigenvalue Threshold (tau) - Wave
# ==============================================================================
printf "\nGenEO tau Wave\n" >> "$OUT_FILE"
printf "\nWave\n" >> "$OUT_FILE"
printf "\nFD3-Red\n" >> "$OUT_FILE"

WAVE_TAUS=(1e-2 1e-6 1e-12)
for TAU in "${WAVE_TAUS[@]}"; do
    printf "\nTau %s\n" "$TAU" >> "$OUT_FILE"
    python run_Wave.py $BASE_FLAGS --n 60 --geneo_tau "$TAU" --maxiter 500 -p cos_sqrt32 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# ==============================================================================
# 3. Interface Weights - Effective weights are (0.25/eps_int, 0.2/eps_flux)
# ==============================================================================
printf "\nInterface weights\n" >> "$OUT_FILE"
printf "\nPoisson\n" >> "$OUT_FILE"
printf "\nFD3-Red\n" >> "$OUT_FILE"

WEIGHT_LABELS=("(1e-1, 4e-3)" "(5e-1, 2e-2)" "(1e+0, 4e-2)" "(1e+1, 4e-1)")
EPS_INTS=(2.5 .5 .25 .025)
EPS_FLUXES=(50 10 5 .5)

for i in "${!WEIGHT_LABELS[@]}"; do
    printf "\n%s\n" "${WEIGHT_LABELS[$i]}" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --n 60 --geneo_tau 1e-12 --rcond 0 --maxiter 300 -p hein_5 --eps_int "${EPS_INTS[$i]}" --eps_flux "${EPS_FLUXES[$i]}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# ==============================================================================
# 4. Collocation Grid Resolution (n)
# ==============================================================================
printf "\nCollocation grid points\n" >> "$OUT_FILE"
printf "\nPoisson\n" >> "$OUT_FILE"
printf "\nFD3-Red\n" >> "$OUT_FILE"

GRID_NS=(30 40 60 80)
for N_PTS in "${GRID_NS[@]}"; do
    printf "\n%s X %s\n" "$((N_PTS + 1))" "$((N_PTS + 1))" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --n "$N_PTS" --geneo_tau 1e-12 --rcond 0 --maxiter 300 -p hein_5 >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"

# ==============================================================================
# 5. Weight Initialization Scale (c)
# ==============================================================================
printf "\nInit scale c\n" >> "$OUT_FILE"
printf "\nPoisson\n" >> "$OUT_FILE"
printf "\nFD3-Red\n" >> "$OUT_FILE"

SCALE_LABELS=("c = 1/16" "c = 1/8" "c = 1/4" "c = 1/2")
L4_VALS=(8 16 32 64)

for i in "${!SCALE_LABELS[@]}"; do
    printf "\n%s\n" "${SCALE_LABELS[$i]}" >> "$OUT_FILE"
    python run_Poisson.py $BASE_FLAGS --n 60 --geneo_tau 1e-12 --rcond 0 --maxiter 300 -p hein_5 --l4 "${L4_VALS[$i]}" >> "$OUT_FILE" 2>&1
done
printf "\n" >> "$OUT_FILE"
