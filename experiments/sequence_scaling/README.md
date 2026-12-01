# Critical Sequence Length — reproduction code

Code and configs to reproduce *Critical Sequence Length: A Note on How Document
Structure Bounds Gradient-Noise Reduction* end to end: data preparation,
pre-training of every model, frozen-checkpoint gradient-noise measurements, the
two-term fits (σ_h², σ_ch², S\*, in the gradient and AdamW frames), and the
downstream evaluations.

The study rests on one decomposition of the mini-batch gradient covariance:

```
Tr(Cov(g))·B = σ_h²/S + σ_ch²·(1 − 1/S)          S* = σ_h² / σ_ch²
```

`σ_h²` is per-token noise (averages away as 1/S); `σ_ch²` is a within-document
cross-token floor. `S*_adam` is the same quantity measured on AdamW's
preconditioned update, `Tr(P·Cov·P)` with `P = diag(1/(√v̂+ε))`.

The code lives inside [nanoScaling](../../) and uses its GPT model
(`models/gpt.py`: RMSNorm, RoPE, SwiGLU, tied embeddings) and parquet dataloader
(`utils/dataloader.py`: GPT-2 tokenizer, EOT-aligned best-fit packing) unchanged.
Everything study-specific is in this folder.

## Layout

| Path | What |
|:--|:--|
| `make_configs.py` | Generates all 67 training configs (`configs/<panel>/<run>.yaml`) and the measurement plan (`configs/plan.json`). |
| `train.py` | Pre-training (DDP, bf16, `torch.compile`). Adds `seed`, `lr_schedule: wsd`, `use_doc_attn_mask`, `chop_max_doc_len`, `min_doc_chars` to nanoScaling's trainer. |
| `measure_noise.py` | Frozen-checkpoint Welford measurement of Tr(Cov), ‖μ‖², and their AdamW-preconditioned versions on a (B, S) grid. |
| `seqscale.py` | Shared config class, intra-document attention mask, and the document chopping / long-document filtering data patches. |
| `analysis/fit_sstar.py` | Two-term fits per checkpoint in both frames, giving σ_h², σ_ch², S\*, SE, R² and B_crit. |
| `analysis/scripts/` | `lib_noise.py` (fit library), `02_phase3_refit.py` (cross-scale and 3-term fits), `03_phase4_compare.py` (masked vs unmasked), `04_wsd_vs_cosine.py` (WSD probe), `05_masking_mechanism.py` (per-group and trajectory masking ratios), `06_one_over_b.py` (1/B law). |
| `data_prep/` | Gutenberg corpus builder; document-length statistics (mean length, ν, p_same). |
| `eval/` | Downstream benchmark download, multiple-choice scorer, and Gutenberg long-document perplexity. |
| `scripts/` | Drivers: `prepare_data.sh`, `train_all.sh`, `measure_all.sh`, `measure_oneb.sh`, `eval_all.sh`. |

## Setup

```bash
pip install torch numpy pyarrow tiktoken pyyaml datasets tensorboard
export DATA_ROOT=/path/to/data       # datasets
export OUT_ROOT=/path/to/runs        # checkpoints  ($OUT_ROOT/<panel>/<run>/ckpt_NNNNNNN.pt)
export MEAS_ROOT=/path/to/noise      # measurement JSONs
export EVAL_ROOT=/path/to/evals      # downstream results
cd experiments/sequence_scaling
```

## Reproducing

```bash
# 1. Data: FineWeb-Edu, Project Gutenberg, held-out val sets, benchmarks, doc stats
bash scripts/prepare_data.sh

# 2. Configs (already committed; regenerate after editing make_configs.py,
#    e.g. --micro_tokens 8192 for smaller GPUs; this changes memory use only, not results)
python make_configs.py

# 3. Train (one panel at a time, or omit the panel names to run everything)
NPROC=8 bash scripts/train_all.sh 350m_40tpp 350m_40tpp_docmask

# 4. Measure gradient noise at the checkpoints listed in configs/plan.json
NPROC=8 bash scripts/measure_all.sh 350m_40tpp 350m_40tpp_docmask
bash scripts/measure_oneb.sh                       # 1/B sweeps (Fig. 2)

# 5. Fit
python analysis/fit_sstar.py $MEAS_ROOT --final_only            # σ², S*_grad, S*_adam, B_crit
python analysis/fit_sstar.py $MEAS_ROOT --csv fits.csv          # every checkpoint (trajectories)
python analysis/scripts/02_phase3_refit.py $MEAS_ROOT           # cross-scale + 3-term (App.)
python analysis/scripts/03_phase4_compare.py $MEAS_ROOT         # doc-masking
python analysis/scripts/04_wsd_vs_cosine.py $MEAS_ROOT          # WSD probe
python analysis/scripts/05_masking_mechanism.py $MEAS_ROOT      # Tables 18-19
python analysis/scripts/06_one_over_b.py $MEAS_ROOT             # 1/B law (Fig. 2)

# 6. Downstream (1B final checkpoints)
bash scripts/eval_all.sh
```

Quick smoke test on one GPU (tiny model, any parquet corpus at `$DATA_ROOT/fineweb_edu`):

```bash
python train.py configs/125m_10tpp/s1024_b512.yaml --n_layer=2 --n_head=4 --n_embd=128 \
    --max_iters=30 --lr_decay_iters=30 --warmup_iters=5 --eval_interval=10 --eval_iters=2 \
    --batch_size=4 --gradient_accumulation_steps=2 --compile=False --out_dir=/tmp/smoke
python measure_noise.py --checkpoint /tmp/smoke/ckpt_0000030.pt --grid B16_S256,B32_S256,B16_S512,B32_S512,B16_S1024,B32_S1024 \
    --n_samples 8 --out /tmp/smoke_meas/smoke/s1024_b512_trajectory/step30/noise_v2_s1024_b512.json
python analysis/fit_sstar.py /tmp/smoke_meas
```

## Panels and what they reproduce

All runs use GPT + RMSNorm + RoPE + SwiGLU, AdamW (β₁=0.9, β₂=0.95, wd 0.1,
clip 1.0), cosine LR 3e-4 → 3e-5, bf16. The diagonal grid holds B·S = 524,288
tokens per step. Models: 125M = 12L/768d/12H, 350M = 24L/1024d/16H, 1B = 24L/2048d/16H.

| Panel | Runs | Used in |
|:--|:--|:--|
| `125m_10tpp` | diagonal s1024–s8192; column s2048 × B∈{64,128,512}; row B=256 × S∈{1024,4096,8192} | Fig. 1, Fig. 2b, Fig. 8, Table 5, Table 9 |
| `125m_10tpp_chop{128,256,512,1024,2048}` | chopped FineWeb (K-token pieces) | Sec. 4.3: Fig. 5, Table 10, Fig. 20c |
| `125m_10tpp_longdoc` | FineWeb docs ≥ 12k characters | Fig. 12 |
| `125m_40tpp` | diagonal | Figs. 3, 9, 10, 15; Table 4 |
| `350m_20tpp` | s1024–s4096 | Figs. 1, 2; Tables 5, 16 |
| `350m_20tpp_seeds`, `350m_20tpp_chop1024` | s2048, seeds 1337/1338/1339, original vs K=1024 | Figs. 5, 11; Tables 10, 11 |
| `350m_20tpp_chop256` | s2048, K=256 | Table 10 |
| `350m_20tpp_wsd` | WSD schedule | App. C |
| `350m_40tpp` | diagonal | Figs. 1, 3, 6, 9, 10, 13; Tables 4, 5, 8, 15 |
| `350m_40tpp_gutenberg` | Gutenberg diagonal | Sec. 4.5: Table 3, Figs. 4, 13, 14; Table 11 |
| `350m_40tpp_docmask` | intra-document attention mask | Sec. 6.3: Table 8, Tables 18–19 |
| `oneb` (measurement only, `scripts/measure_oneb.sh`) | B = 1–256 sweeps on 125M/10 TPP and 350M/20 TPP checkpoints | Fig. 2 |
| `1b_40tpp` | s1024–s16384 | Figs. 3, 6, 16, 17; Tables 4, 5, 7, 14, 15, 17 |
| `1b_40tpp_gutenberg` | Gutenberg s1024, s4096 | Tables 3, 6, 7, 14; Figs. 14, 18 |
| `1b_40tpp_chop{256,1024}`, `1b_40tpp_longdoc` | s4096 | Tables 7, 17; Figs. 4, 18 |

(Table and figure numbers follow `main_short.tex`.)

`configs/plan.json` lists the checkpoint steps measured for each run. These are
the same steps measured in the paper (e.g. every 2k steps at 350M/40 TPP; every
8k steps from 4k at 1B).

**Which fit window gives which number** (all fits use B ∈ {16, 32}, S ≤ S_train):

| Quantity | `fit_sstar.py` flags |
|:--|:--|
| S\*_grad, σ_h², σ_ch² (trajectories and cross-sections: Figs. 3, 9, 10, 14; Tables 3, 4, 9) | default (`--window_grad dense`, s_min = 256) |
| S\*_adam (Table 5, Fig. 6, Table 15) | default (`--window_adam adamw`: s_min = max(256, S_train/4) if S_train ≤ 1024, else 1024) |
| Masked vs unmasked S\*_adam (Table 8) | `--window_adam 256 --s_max 1024` |
| Chopping cells (Table 10) | `--window_grad xsection` (s_min = max(1024, S_train/4)) |

Downstream: `eval/eval_downstream.py` gives the MMLU / HellaSwag / ARC numbers of
Tables 7 and 17 (length-normalized log-likelihood, prompt `"Question: …\nAnswer: "`).
`eval/eval_gutenberg_ppl.py` gives PPL_Gut (500k tokens of a held-out Gutenberg
shard, non-overlapping windows of min(2048, S_train)). Validation losses are
logged during training to `$OUT_ROOT/<panel>/<run>/loss_log.csv`
(`eval/val`, `eval/code_val`, `eval/math_val`, `eval/wikitext_val`).

## Compute

| Scale | Runs | Training tokens | ≈ FLOPs (6ND) |
|:--|--:|--:|--:|
| 125M | 32 | 55B | 4.1e19 |
| 350M | 25 | 259B | 5.5e20 |
| 1B | 10 | 400B | 2.9e21 |

That is roughly 2.5k H100-hours of training at 40% MFU, plus measurement: each
checkpoint measurement is N=100 forward/backward passes per (B, S) cell. Checkpoints
store optimizer state (needed for v̂) and all of them are kept
(`keep_last_n_checkpoints: 0`). At 1B that is about 14 GB per checkpoint and 20
checkpoints per run, so plan disk space accordingly or delete checkpoints that are
not in `plan.json`.

## Methodological notes (load-bearing)

- **Measure Tr(Cov(g)) = E‖g − μ‖²**, via per-coordinate Welford over N independent
  mini-batches at frozen weights. Do not measure Var(‖g‖), which does not decompose.
- **Only in-distribution lengths**: cells with S > S_train are skipped. RoPE
  positions beyond the training length give unphysical fits (σ_h² < 0).
- **AdamW frame**: v̂ is the checkpoint's `exp_avg_sq`, floored at its 5th
  percentile; ε = 1e-8.
- **Batch convention**: `gradient_accumulation_steps` in the configs is global
  (divided by the number of GPUs). The global batch is
  `batch_size × gradient_accumulation_steps` sequences.
- **Chopping** inserts `<|endoftext|>` every K tokens of every document, in both
  training and validation loaders. **Long-doc filtering** applies to the training
  split only. **Doc masking** applies to the training forward pass; validation losses
  are computed without it. Measurements read these settings from the checkpoint and
  apply them identically.
- **Data order** is deterministic (parquet row groups in order, rank r reads groups
  r, r+W, …). `seed` changes model initialization. Gutenberg (~4B tokens) is
  repeated several times by the 40-TPP runs.
- **Measurement noise**: two independent measurements of the same checkpoint
  typically agree on S\* within ~15%. Compare trends rather than single cells.
