#!/usr/bin/env bash
# Run physics_residual variants sequentially at one scale.
#
# Usage:
#   bash experiments/physics_residual/run_physics.sh              # m125m, all variants
#   bash experiments/physics_residual/run_physics.sh s50m         # pick a scale
#   bash experiments/physics_residual/run_physics.sh m125m --quick
#
# Multi-GPU: set NPROC, e.g.
#   NPROC=4 bash experiments/physics_residual/run_physics.sh m125m
#
# --quick: 300-iter smoke run on shakespeare (run data/shakespeare/prepare_parquet.py
# or prepare.py first), compile off, for pipeline validation only.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN="$SCRIPT_DIR/train.py"
NPROC="${NPROC:-1}"

SCALE="${1:-m125m}"
[[ "$SCALE" == --* ]] && { SCALE="m125m"; set -- "m125m" "$@"; }

QUICK_ARGS=""
if [[ "$2" == "--quick" ]]; then
    QUICK_ARGS="--dataset=shakespeare --max_iters=300 --warmup_iters=50 \
                --lr_decay_iters=300 --eval_interval=100 --eval_iters=5 \
                --log_interval=10 --compile=False \
                --gradient_accumulation_steps=8 --batch_size=8"
    echo ">>> QUICK mode (300 iters, shakespeare, no compile)"
fi

run() {
    local config="$1"
    echo ""
    echo "============================================================"
    echo "Starting: $config"
    echo "============================================================"
    if [[ "$NPROC" -gt 1 ]]; then
        torchrun --standalone --nproc_per_node="$NPROC" "$TRAIN" "$config" $QUICK_ARGS
    else
        python "$TRAIN" "$config" $QUICK_ARGS
    fi
}

VARIANTS=(baseline layerscale laurel value_residual canon hyper_x4 denseformer)
for v in "${VARIANTS[@]}"; do
    run "$SCRIPT_DIR/configs/${SCALE}_${v}.yaml"
done

echo ""
echo "All physics_residual ($SCALE) runs complete. Results in out/physics_residual/"
echo "TensorBoard: tensorboard --logdir out/physics_residual"
