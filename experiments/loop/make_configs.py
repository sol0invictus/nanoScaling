"""Generate configs/*.yaml for the looped-vs-dense study.

    python experiments/loop/make_configs.py                # the 4 main arms
    python experiments/loop/make_configs.py --ablations    # + recipe / depth ablations
    python experiments/loop/make_configs.py --list         # print arm table

LRs: reference Muon default muon_lr=0.02 (KellerJordan/Muon; same value as the repo's
rq1/rq2 configs) with the reference max(1, rows/cols)**0.5 shape scaling, AdamW 3e-4
for embeddings/norms; no sweep.
Data: local OpenWebText parquet shards, with the same val sets as the other
125M experiments (code_val, math_val, wikitext_val). Single RTX 3090 Ti.

Arms (proposal §5.2) differ only in loop_* fields. Every arm trains FIXED_ITERS
steps (4714 x 262,144 = 1.236B tokens = 10 TPP for the 123.6M-param dense A125).
"""
import argparse
import os
import sys
from dataclasses import fields

import yaml

_here = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(os.path.dirname(_here)), _here):
    if p not in sys.path:
        sys.path.insert(0, p)

from loop_config import LoopConfig

VOCAB, D = 50304, 768
LAYER_PARAMS = 4 * D * D + 3 * D * 2048          # attn + SwiGLU(2048) = 7,077,888
TOKENS_PER_ITER = 262_144                        # 8 x 32 x 1024
TPP = 10
# Constant-token study: every arm trains for the same number of steps (= A125's
# 10 TPP budget, 1.236B tokens) so arms differ only in architecture / FLOPs.
FIXED_ITERS = 4714

# name -> overrides on top of the shared base
ARMS = {
    # ---- main arms ----------------------------------------------------------
    'a125': dict(n_layer=12, loop_prelude=0, loop_core=12, loop_coda=0, loop_n_train=1,
                 loop_injection='none', loop_state_norm=False, loop_resid_scale=False,
                 loop_checkpoint=False,    # 12-deep graph fits in 24GB; checkpointing = ~20% wasted compute
                 loop_compile='model',     # r is always 1: whole-model graph, no recompiles
                 loop_eval_depths=[1]),
    'b125': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2, loop_n_train=4),
    'o125': dict(n_layer=12, loop_prelude=0, loop_core=12, loop_coda=0, loop_n_train=4),
    # ---- constant-token grid (dense controls at looped FLOPs/token) ----------
    'd20': dict(n_layer=20, loop_prelude=0, loop_core=20, loop_coda=0, loop_n_train=1,
                loop_injection='none', loop_state_norm=False, loop_resid_scale=False,
                loop_checkpoint=False, loop_compile='model', loop_eval_depths=[1]),
    'd36': dict(n_layer=36, loop_prelude=0, loop_core=36, loop_coda=0, loop_n_train=1,
                loop_injection='none', loop_state_norm=False, loop_resid_scale=False,
                loop_checkpoint=True, loop_compile='block', loop_eval_depths=[1]),
    'c125': dict(n_layer=6, loop_prelude=2, loop_core=2, loop_coda=2, loop_n_train=4,
                 loop_checkpoint=False),   # effective depth 12, same memory as dense
    # ---- phase 1 ablations (on B125) ---------------------------------------
    'b125_r1': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2, loop_n_train=1,
                    loop_injection='none'),                 # LR-transfer reference (R6)
    'b125_sandwich': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2,
                          loop_n_train=4, sandwich_norm=True),
    'b125_additive': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2,
                          loop_n_train=4, loop_injection='additive'),
    'b125_diag': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2,
                      loop_n_train=4, loop_injection='diag'),
    'b125_noinj': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2,
                       loop_n_train=4, loop_injection='none'),
    'b125_coremult05': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2,
                            loop_n_train=4, loop_core_lr_mult=0.5),
    # ---- phase 4 ablations --------------------------------------------------
    'b125_r2': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2, loop_n_train=2),
    'b125_sampled': dict(n_layer=12, loop_prelude=2, loop_core=8, loop_coda=2, loop_n_train=4,
                         loop_sampling='poisson_lognormal', loop_mean_depth=4.0,
                         loop_max_depth=8, loop_bptt=4, loop_depth_ramp_frac=0.25),
}

DATASET = '/home/nanoScaling/training_data/openwebtext'
VAL_DATASETS = ['/home/nanoScaling/val/code_val',
                '/home/nanoScaling/val/math_val',
                '/home/nanoScaling/val/wikitext_val']
MAIN = ('a125', 'c125', 'b125_r2', 'd20', 'b125', 'o125', 'd36')


def n_unique_params(ov):
    return VOCAB * D + ov['n_layer'] * LAYER_PARAMS


def build(arm: str) -> LoopConfig:
    ov = ARMS[arm]
    n_iters = FIXED_ITERS
    # ablations that only change the recipe train for the same length as B125
    cfg = LoopConfig(
        arm=arm,
        out_dir=f'out/loop/{arm}',
        tensorboard_run_name=f'loop_{arm}',
        dataset=DATASET,
        val_splits=['val'],
        val_datasets=list(VAL_DATASETS),
        eval_interval=250, log_interval=10, metrics_log_interval=50, eval_iters=40,
        always_save_checkpoint=True, keep_last_n_checkpoints=2,
        batch_size=8, gradient_accumulation_steps=32, block_size=1024,   # 262,144 tok/step
        n_head=12, n_embd=768, bias=False, dropout=0.0,
        use_rmsnorm=True, use_rope=True, use_swiglu=True, multiple_of=256,
        norm_position='pre', norm_affine=True,
        optimizer='muon', muon_lr=0.02, muon_momentum=0.95, muon_ns_steps=5,
        muon_weight_decay=0.0, learning_rate=3e-4, weight_decay=0.1, beta1=0.9, beta2=0.95, grad_clip=1.0,
        decay_lr=True, lr_schedule='wsd', wsd_decay_frac=0.2, min_lr=0.0,
        max_iters=n_iters, lr_decay_iters=n_iters, warmup_iters=max(1, round(0.05 * n_iters)),
        device='cuda', dtype='bfloat16', compile=True, **{'loop_compile': 'block', **ov})
    return cfg


def to_yaml(cfg: LoopConfig, arm: str) -> str:
    d = {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name != 'parametrization'}
    d['parametrization'] = {'mode': 'SP'}
    head = (f"# looped-vs-dense: {arm}\n# Generated by make_configs.py -- edit that file and re-run.\n"
            f"# {cfg.max_iters} iters x {TOKENS_PER_ITER:,} tok = "
            f"{cfg.max_iters * TOKENS_PER_ITER / 1e9:.2f}B tokens ({cfg.max_iters * TOKENS_PER_ITER / n_unique_params(ARMS[arm]):.1f} tokens/unique param)\n"
            f"# LRs: reference Muon default (muon_lr 0.02, shape-scaled) + AdamW 3e-4; no sweep.\n\n")
    return head + yaml.safe_dump(d, sort_keys=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--ablations', action='store_true')
    args = ap.parse_args()
    out = os.path.join(_here, 'configs')
    os.makedirs(out, exist_ok=True)
    arms = list(ARMS) if args.ablations else list(MAIN)
    for arm in arms:
        cfg = build(arm)
        if args.list:
            print(f"{arm:16s} P/C/Q={cfg.loop_prelude}/{cfg.loop_core}/{cfg.loop_coda} "
                  f"r={cfg.loop_n_train} unique={n_unique_params(ARMS[arm]) / 1e6:.1f}M "
                  f"iters={cfg.max_iters}")
        else:
            with open(os.path.join(out, f'{arm}.yaml'), 'w') as f:
                f.write(to_yaml(cfg, arm))
    if not args.list:
        print(f"wrote {len(arms)} configs to {out}")
