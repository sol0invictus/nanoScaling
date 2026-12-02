#!/usr/bin/env bash
# Train every run of one or more panels, sequentially, with torchrun.
#
#   export DATA_ROOT=... OUT_ROOT=...
#   bash scripts/train_all.sh 350m_40tpp 350m_40tpp_docmask      # selected panels
#   bash scripts/train_all.sh                                    # everything (see README for cost)
#
#   NPROC=8 (GPUs per node). For multi-node runs launch train.py with your own
#   torchrun --nnodes/--rdzv flags; the configs do not depend on the GPU count
#   (gradient_accumulation_steps is global; it must be divisible by #GPUs).
# Finished runs (metrics.json present) are skipped, so the script can be re-run.
set -euo pipefail
: "${DATA_ROOT:?set DATA_ROOT}" "${OUT_ROOT:?set OUT_ROOT}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NPROC="${NPROC:-8}"
cd "$HERE"
python scripts/plan.py runs "$@" | while IFS=$'\t' read -r panel run cfg; do
  out="$OUT_ROOT/$panel/$run"
  if [[ -f "$out/metrics.json" ]]; then echo "skip $panel/$run (done)"; continue; fi
  mkdir -p "$out"
  echo "=== $(date '+%F %T')  train $panel/$run"
  torchrun --standalone --nproc_per_node="$NPROC" train.py "$cfg" 2>&1 | tee -a "$out/train.log"
done
