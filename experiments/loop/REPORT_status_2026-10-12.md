# Looped vs dense 125M: status report (2026-10-12)

## State
- **A125 (dense 12L baseline): trained and evaluated.** B125, O125, C125 not started.
- Next step (tomorrow): launch B125 -> O125 -> C125 as a chained tmux job. Estimated ~21 h, ~25 h, ~5 h.
- Outstanding decision: C125 is iso-FLOP *per token* with A125 (12 effective layers) but sees fewer tokens
  (3094 steps, ~811M tokens at 10 TPP of ~81M unique params), so total training FLOPs are ~0.66x A's.
  Say if it should instead be matched on total compute or tokens (one-line config change).

## A125 run
- Config: `configs/a125.yaml`; 12L, 123.59M params, Muon lr 0.02 (+AdamW 3e-4 for embeddings/norms), WSD
  (5% warmup / 20% decay to 0), QK-norm on, batch 8 x 32 accum x 1024 = 262,144 tok/step, whole-model
  `torch.compile`, bf16, no activation checkpointing.
- 4714 steps, 1.236B tokens, 1.057e18 FLOPs, ~18% MFU, ~3-5 s/iter (about 5 h on the 3090 Ti).
- Outputs: `out/loop/a125/` (`ckpt_final.pt`, `metrics.json`, `logs/`, `depth_sweep.json`, TensorBoard `runs/`).

### Final losses
| Set | In-training final eval | Post-run eval, fixed RoPE (40 batches) |
|---|---|---|
| OWT val | 3.279 | 3.151 |
| code_val | 2.961 | 3.576 |
| math_val | 3.433 | 3.378 |
| wikitext_val | 4.303 | 4.257 |

The two columns use different batch slices of each val set, so they differ by slice noise (code_val is the
noisiest; 40-batch chunks range 3.3-4.0). Cross-arm comparisons must use one fixed batch set, which
`eval_depth_sweep.py` provides (identical batches across depths and arms). Use a large `--max_batches`
(full pass over code_val ~480 batches, math_val ~40) for the final comparison.

Probes (log-prob scored, depth 1): reasoning 0.379, knowledge 0.730.

## Bug found and fixed: RoPE table under autocast
- Symptom: `eval_depth_sweep.py` on A125 gave OWT 3.63 / code 4.06 / math 3.88 / wikitext 4.70, 0.35-1.1 nats
  worse than the training log for identical weights.
- Cause: base `RotaryEmbedding` (`models/gpt.py`) builds its cos/sin cache lazily with an einsum that autocast
  runs in bf16, rounding positions above ~256 (max cos error 1.97 at position ~1000). The compiled training run
  built the table at full precision (error 0.002); eager eval under autocast did not.
- Verified: reloaded weights were bit-identical to live weights, but live eager scored 6.45 and the reloaded
  copy 6.54 on the same batches (tiny run); only the RoPE caches differed.
- Fix: `FP32RotaryEmbedding` in `looped_gpt.py` (table built with autocast disabled), used by `QKNormAttention`.
  `models/gpt.py` is unchanged. After the fix, eval matches training (table above). `test_looped.py` passes.
- Implications: A125 needs no retraining (it trained with an effectively exact, bf16-rounded table). B/O/C
  will train with the fp32 table, a negligible numerical difference. Probes were unaffected (short prompts).
- Caveat: any other eager+autocast eval in the repo using the base `RotaryEmbedding` has this issue.

## Other things settled earlier
- LR: no sweep; Muon 0.02 with reference shape scaling (`ShapeScaledMuon`), weight decay 0.0 for Muon.
  Open options: Muon wd 0.1, lr 0.03.
- Base-repo KV-cache bug (base attention returns pre-concat k/v) is reported but not changed; the looped
  attention returns the full cache.
- Training has no resume; a crashed run restarts from scratch.

## Commands
```
python experiments/loop/eval_depth_sweep.py out/loop/<arm>/ckpt_final.pt --depths 1 --probes \
    --max_batches 500 --out out/loop/<arm>/depth_sweep.json     # A125 / C125 (r=1 or 4 as applicable)
python experiments/loop/train.py experiments/loop/configs/b125.yaml 2>&1 | tee out/loop/b125_train.log
```
