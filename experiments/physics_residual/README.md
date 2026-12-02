# physics_residual

Controlled iso-param / iso-FLOP head-to-head of residual-stream variants with
synthetic capability probes. See [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for the
full plan.

## Files

- `models_residual.py` — `ResidualGPT` + all variant blocks (baseline,
  layerscale, laurel, value_residual, canon, hyper, denseformer)
- `exp_config.py` — `PhysicsResidualConfig` (ExperimentConfig + variant fields)
- `train.py` — training loop (mirrors rq1), logs `residual/*` stream physics
- `residual_monitor.py` — per-block norm / update-ratio / cosine logging
- `make_configs.py` — regenerates `configs/` (scale ladder × variants)
- `configs/` — generated: `{s50m,m125m,l350m}_{variant}.yaml`
- `probes/generate.py` — synthetic capability probes (induction, kv_recall,
  hop_chain, cfg) as parquet val sets
- `test_variants.py` — smoke test for all variants
- `run_physics.sh` — run all variants at one scale

## Quick start

```bash
# 1. sanity check the variants (tiny models, <1 min)
python experiments/physics_residual/test_variants.py

# 2. generate probe data (full size)
python experiments/physics_residual/probes/generate.py

# 3. pipeline smoke run (shakespeare, 300 iters)
bash experiments/physics_residual/run_physics.sh m125m --quick

# 4. real runs (needs openwebtext parquet + val/ dirs on the box)
NPROC=4 bash experiments/physics_residual/run_physics.sh m125m
# or a single condition:
torchrun --standalone --nproc_per_node=4 \
    experiments/physics_residual/train.py \
    experiments/physics_residual/configs/m125m_hyper_x4.yaml
```

Outputs per run: `out/physics_residual/<scale>_<variant>/` with `ckpt.pt`,
`metrics.json` (incl. `val_history`, param counts, variant), TensorBoard under
`runs/`, and `logs/{training,residual}.csv`.

Probe losses appear as `val/loss_induction`, `val/loss_kv_recall`, etc.
(any missing `val_datasets` folder is skipped with a warning).

Notes:
- Pre-LN only; `ResidualGPT` is training-only (no KV cache — sample with
  `generate(..., use_kv_cache=False)`).
- If the residual monitor misbehaves under `torch.compile` on some setup, set
  `residual_monitor: false` (it's isolated from training).
- Configs assume cluster paths `/home/nanoScaling/training_data/openwebtext`
  and `/home/nanoScaling/val/*` (same as rq1); edit `make_configs.py` and
  re-run to change.
