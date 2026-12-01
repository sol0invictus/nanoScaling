#!/usr/bin/env bash
# 1/B-law sweeps (Fig. 2): per-sample noise Tr(Cov)*B over a 256x range of B.
#   high-B (B = 8..256): 350M @ 20 TPP, S_train=2048, seed 1339, step 11000 (multi-GPU)
#   low-B  (B = 1..32) : late checkpoints of 125M @ 10 TPP (s2048, s4096, s8192) and
#                        350M @ 20 TPP (s2048, s4096), 1 GPU (B=1 cannot be split across GPUs)
# Analyse with: python analysis/scripts/06_one_over_b.py $MEAS_ROOT
set -euo pipefail
: "${OUT_ROOT:?set OUT_ROOT}" "${MEAS_ROOT:?set MEAS_ROOT}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
NPROC="${NPROC:-8}"

tag_of() { echo "$1" | sed 's|/ckpt_0*|_step|; s|/|_|g; s|\.pt||'; }

ck=350m_20tpp_seeds/s2048_b256_seed1339/ckpt_0011000.pt
out="$MEAS_ROOT/oneb/$(tag_of $ck)_high.json"
[ -f "$out" ] || torchrun --standalone --nproc_per_node="$NPROC" measure_noise.py \
  --checkpoint "$OUT_ROOT/$ck" --grid oneb_high --n_samples 100 --out "$out"

for ck in 125m_10tpp/s2048_b256/ckpt_0002000.pt 125m_10tpp/s4096_b128/ckpt_0002000.pt \
          125m_10tpp/s8192_b64/ckpt_0002000.pt \
          350m_20tpp/s2048_b256/ckpt_0011000.pt 350m_20tpp/s4096_b128/ckpt_0011000.pt; do
  out="$MEAS_ROOT/oneb/$(tag_of $ck)_low.json"
  [ -f "$out" ] || python measure_noise.py --checkpoint "$OUT_ROOT/$ck" --grid oneb_low \
    --n_samples 100 --out "$out"
done
