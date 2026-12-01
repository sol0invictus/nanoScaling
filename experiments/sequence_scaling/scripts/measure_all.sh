#!/usr/bin/env bash
# Gradient-noise measurements (both frames) for every checkpoint in the plan.
#
#   export OUT_ROOT=... MEAS_ROOT=...
#   bash scripts/measure_all.sh 350m_40tpp               # selected panels
#   bash scripts/measure_all.sh                          # everything
#
# Writes $MEAS_ROOT/<panel>/<run>_trajectory/step<N>/noise_v2_<run>.json, the layout
# read by analysis/fit_sstar.py and analysis/scripts/0{2,3,4}_*.py.
# Grid "paper" = B in {16,32,64} x S in {64..S_train} (+ B128_S1024), N=100 batches.
# Existing outputs are skipped. Chopping / long-doc filtering / doc masking are taken
# from the checkpoint's training config automatically.
set -euo pipefail
: "${OUT_ROOT:?set OUT_ROOT}" "${MEAS_ROOT:?set MEAS_ROOT}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NPROC="${NPROC:-8}"; N_SAMPLES="${N_SAMPLES:-100}"; GRID="${GRID:-paper}"
cd "$HERE"
python scripts/plan.py measure "$@" | while IFS=$'\t' read -r panel run cfg step; do
  ck="$OUT_ROOT/$panel/$run/$(printf 'ckpt_%07d.pt' "$step")"
  out="$MEAS_ROOT/$panel/${run}_trajectory/step$step/noise_v2_$run.json"
  if [[ -f "$out" ]]; then continue; fi
  if [[ ! -f "$ck" ]]; then echo "missing $ck (train first)"; continue; fi
  echo "=== $(date '+%F %T')  measure $panel/$run step $step"
  torchrun --standalone --nproc_per_node="$NPROC" measure_noise.py \
      --checkpoint "$ck" --grid "$GRID" --n_samples "$N_SAMPLES" --out "$out" \
      2>&1 | tee "${out%.json}.log"
done
