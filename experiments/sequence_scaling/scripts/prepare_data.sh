#!/usr/bin/env bash
# Download / build every dataset the study uses into $DATA_ROOT.
#
#   export DATA_ROOT=/path/to/data
#   bash scripts/prepare_data.sh            # everything
#   FINEWEB_SHARDS=400 bash scripts/prepare_data.sh   # fewer FineWeb shards (see below)
#
# Layout produced:
#   $DATA_ROOT/fineweb_edu/shard_*.parquet     karpathy/fineweb-edu-100b-shuffle
#   $DATA_ROOT/gutenberg/shard_*.parquet       sedthh/gutenberg_english (last shard = val)
#   $DATA_ROOT/val/{code_val,math_val,wikitext_val}/   extra held-out evals (logged during training)
#   $DATA_ROOT/eval_data/{mmlu,hellaswag,arc_easy,arc_challenge}/   downstream benchmarks
#
# FineWeb-Edu: one run consumes up to 40B tokens (1B @ 40 TPP), and best-fit packing
# crops ~35% of tokens, so ~62B raw tokens (~1150 of the 1823 shards, ~55M tokens each)
# avoid repeating data. 350M/125M runs need <= ~22B raw tokens (~400 shards).
# The LAST shard of the directory is used as the validation split.
set -euo pipefail
: "${DATA_ROOT:?set DATA_ROOT}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NS_ROOT="$(cd "$HERE/../.." && pwd)"           # nanoScaling repo root
FINEWEB_SHARDS="${FINEWEB_SHARDS:-1823}"

mkdir -p "$DATA_ROOT/val"

echo "== FineWeb-Edu ($FINEWEB_SHARDS shards)"
python "$NS_ROOT/data/fineweb_edu/download.py" -n "$FINEWEB_SHARDS" -w 8 -d "$DATA_ROOT/fineweb_edu"

echo "== Project Gutenberg"
python "$HERE/data_prep/prepare_gutenberg.py" --out_dir "$DATA_ROOT/gutenberg"

echo "== held-out val sets (code / math / wikitext)"
python "$NS_ROOT/data/code_val/prepare.py"
python "$NS_ROOT/data/math_val/prepare.py"
python "$NS_ROOT/data/wikitext103/prepare.py"
ln -sfn "$NS_ROOT/data/code_val"    "$DATA_ROOT/val/code_val"
ln -sfn "$NS_ROOT/data/math_val"    "$DATA_ROOT/val/math_val"
ln -sfn "$NS_ROOT/data/wikitext103" "$DATA_ROOT/val/wikitext_val"

echo "== downstream benchmarks"
python "$HERE/eval/download_evals.py" --out_dir "$DATA_ROOT/eval_data"

echo "== document-length statistics (mean doc length, nu, p_same)"
python "$HERE/data_prep/doc_length_stats.py" "$DATA_ROOT/fineweb_edu" --out "$DATA_ROOT/fineweb_edu_doc_stats.json"
python "$HERE/data_prep/doc_length_stats.py" "$DATA_ROOT/gutenberg"   --out "$DATA_ROOT/gutenberg_doc_stats.json"
