#!/usr/bin/env bash
# Looped-vs-dense study driver (proposal §7).  Run from the repo root.
#
#   bash experiments/loop/run_loop.sh smoke    # 300-step B125/O125 sanity run
#   bash experiments/loop/run_loop.sh main     # A125, B125, O125, C125 sequentially (1x 3090 Ti)
#   bash experiments/loop/run_loop.sh eval     # depth sweep + probes on every ckpt_final.pt
# Single run: python experiments/loop/train.py experiments/loop/configs/b125.yaml
#
# NGPU=4 bash experiments/loop/run_loop.sh main        # multi-GPU via torchrun
set -euo pipefail
cd "$(dirname "$0")/../.."

CFG=experiments/loop/configs
TRAIN=experiments/loop/train.py
NGPU=${NGPU:-1}

run() {  # run <config> [--key=value ...]
  local cfg=$1; shift
  if [ "$NGPU" -gt 1 ]; then
    torchrun --standalone --nproc_per_node="$NGPU" "$TRAIN" "$cfg" "$@"
  else
    python "$TRAIN" "$cfg" "$@"
  fi
}

case "${1:-}" in
  smoke)
    python experiments/loop/test_looped.py
    for arm in b125 o125; do
      run "$CFG/$arm.yaml" --out_dir="out/loop/smoke/$arm" --max_iters=300 --lr_decay_iters=300 \
          --warmup_iters=15 --eval_interval=100 --eval_iters=10
    done
    ;;
  main)
    for arm in a125 b125 o125 c125; do run "$CFG/$arm.yaml"; done
    ;;
  eval)
    for d in out/loop/*/; do
      [ -f "$d/ckpt_final.pt" ] || continue
      python experiments/loop/eval_depth_sweep.py "$d/ckpt_final.pt" \
          --depths 1 2 3 4 5 6 8 --probes --out "$d/depth_sweep.json"
    done
    ;;
  *)
    sed -n 2,13p "$0"; exit 1 ;;
esac
