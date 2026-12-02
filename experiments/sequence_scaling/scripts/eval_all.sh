#!/usr/bin/env bash
# Downstream evals of the final 1B checkpoints (Tables 7 and 17):
# MMLU / HellaSwag / ARC-E / ARC-C accuracy + held-out Gutenberg long-document perplexity.
#
#   export OUT_ROOT=... DATA_ROOT=... EVAL_ROOT=...
#   GUT_SHARD=shard_00036.parquet bash scripts/eval_all.sh
set -euo pipefail
: "${OUT_ROOT:?}" "${DATA_ROOT:?}" "${EVAL_ROOT:?set EVAL_ROOT}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GUT_SHARD="${GUT_SHARD:-shard_00036.parquet}"
cd "$HERE"
for run in 1b_40tpp/s1024_b512 1b_40tpp/s2048_b256 1b_40tpp/s4096_b128 1b_40tpp/s8192_b64 \
           1b_40tpp/s16384_b32 1b_40tpp_chop1024/s4096_b128 1b_40tpp_chop256/s4096_b128 \
           1b_40tpp_longdoc/s4096_b128 1b_40tpp_gutenberg/s1024_b512 1b_40tpp_gutenberg/s4096_b128; do
  ck="$OUT_ROOT/$run/ckpt_0076000.pt"; tag="${run//\//_}"
  [[ -f "$ck" ]] || { echo "missing $ck"; continue; }
  python eval/eval_downstream.py --ckpt "$ck" --eval_data_dir "$DATA_ROOT/eval_data" --out "$EVAL_ROOT/mc_$tag.json"
  python eval/eval_gutenberg_ppl.py --ckpt "$ck" --shard "$DATA_ROOT/gutenberg/$GUT_SHARD" --out "$EVAL_ROOT/ppl_gut_$tag.json"
done
