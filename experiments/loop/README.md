# Looped vs. dense transformers at 125M (10 TPP)

Implements `PROPOSAL_looped_vs_dense_125M.md`. Self-contained in this folder; it
reuses the nanoScaling `GPT`, `Block` building blocks (RMSNorm, RoPE, SwiGLU),
`utils.data` loaders, Muon/Scion optimizers and the `val/` eval sets, and does
**not** modify `models/gpt.py` or `utils/config.py` (same pattern as
`experiments/physics_residual`).

| File | Purpose |
|---|---|
| `loop_config.py` | `LoopConfig(ExperimentConfig)` + `loop_*`, `qk_norm`, `z_loss`, `sandwich_norm`, WSD fields |
| `looped_gpt.py` | `LoopedGPT(GPT)`: prelude / shared core × r / coda, injection, 1/r residual scale, QK-norm, z-loss, checkpointing, truncated BPTT, per-(loop, layer) KV cache, effective-depth MFU, diagnostics, optimizer routing |
| `train.py` | Trainer (WSD/cosine, fixed or sampled depth, per-depth val sweep, latent diagnostics, DDP) |
| `make_configs.py` | Generates `configs/*.yaml` (4 main arms; `--ablations` adds 8 more); derives `max_iters` from 10 TPP |
| `eval_depth_sweep.py` | Full-pass val loss / ppl / BPB (+ probes) at r ∈ {1…8}; FLOPs/KV memory |
| `probes.py` | Log-prob-scored reasoning (var-hop, p-hop, addition, brackets) and knowledge probes |
| `test_looped.py` | Unit tests (§7 Phase 0) |
| `run_loop.sh` | Driver: smoke, main (4 arms sequentially), eval |

## Arms

| Arm | P / C / Q | r | unique params | iters @ 262K tok |
|---|---|---|---|---|
| a125 | 0 / 12 / 0 | 1 | 123.6M | 4714 |
| b125 | 2 / 8 / 2 | 4 | 123.6M (+1.2M inj) | 4714 |
| o125 | 0 / 12 / 0 | 4 | 123.6M (+1.2M inj) | 4714 |
| c125 | 2 / 2 / 2 | 4 | 81.1M (+1.2M inj) | 3094 |

## Quick start

```bash
python experiments/loop/test_looped.py [--full]        # unit tests (--full: 125M param counts)
python experiments/loop/make_configs.py                # (re)generate configs
python experiments/loop/train.py experiments/loop/configs/b125.yaml
python experiments/loop/eval_depth_sweep.py out/loop/b125/ckpt_final.pt --probes
```

## Notes / deviations from the proposal

* **Location:** the proposal's `models/looped_gpt.py`, `Block` flags and
  `utils/config.py` fields are implemented inside `experiments/loop/` instead
  (`QKNormAttention`/`LoopBlock`, `LoopConfig`) so existing experiments are untouched.
* **Dense baseline** is `LoopedGPT` with r=1, no injection/state-norm
  (`test_matches_gpt` verifies it equals `GPT` bit-for-bit-ish when QK-norm and
  z-loss are off). QK-norm + z-loss are on for every arm.
* **Recompiles:** whole-model `torch.compile` unrolls the loop, so each distinct r is a
  new graph (cache limit raised). Use `--loop_compile=block` (default for the sampled-depth
  ablation) to avoid recompiles when r changes.
* **Batch:** 8 × 32 × 1024 = 262,144 tok/step (proposal: 16 × 16); change
  `batch_size`/`gradient_accumulation_steps` keeping the product at 256 sequences.
* **No LR sweep:** all arms use `muon_lr=0.02` (the KellerJordan/Muon reference default; also the
  repo's rq1/rq2 value), AdamW `3e-4`, WSD (5% warmup, 20% decay to 0). Muon here includes the
  reference `max(1, rows/cols)**0.5` shape scaling (`muon_shape_scale: true`; the repo's
  `optimizers/muon.py` lacks it, so `ShapeScaledMuon` lives in `looped_gpt.py`). QK-norm is on for all arms.
* **Data (local, 3090 Ti):** `/home/nanoScaling/training_data/openwebtext` (last shard = val) with
  `val/code_val`, `val/math_val`, `val/wikitext_val`. All arms use `loop_compile: block`
  (per-block `torch.compile`) so depth sweeps never recompile and throughput is comparable.
* **Known base-repo issue:** `models/gpt.py::CausalSelfAttention` returns the
  *pre-concat* k/v as the new cache, so after prefill the cache holds only the most recent
  token and cached decoding in plain `GPT` loses earlier context. `LoopedGPT` returns the full cache (tested vs. no-cache).
* KV cache is per (loop, layer): memory grows ∝ r (`kv_bytes_per_token` in sweep output).

## RoPE under autocast (fixed in `looped_gpt.py`)

The base `RotaryEmbedding` builds its cos/sin cache lazily with an `einsum`, which `torch.autocast`
runs in bf16, so positions above ~256 are rounded (cos error up to ~2 at position 1000). A compiled
run builds the table at full precision, an eager eval under autocast does not, so the same A125
weights scored ~0.35-1.1 nats worse in `eval_depth_sweep.py` than in the training log. `LoopedGPT`
now uses `FP32RotaryEmbedding` (table built with autocast disabled); eval then matches training.
The base repo's `models/gpt.py` is unchanged and still has this behaviour for eager+autocast use.
