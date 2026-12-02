# physics_residual experiment log

Running log of physics_residual runs on remote Hyperstack GPU instances.
Newest entries at the top.

---

## 2026-07-30 — offline analysis of the s50m sweep (no new runs)

Analysis-only session against the data pulled down on 07-28. The 07-28 entry
reported the loss table but never touched `logs/residual.csv` (the actual
residual-stream physics) or `logs/training.csv` wall-clock — both were
collected for all 7 variants and sat unexamined. Numbers below are from the
final logged metrics step (1900) of each run; per-layer stats exclude layer 0
where noted, because layer 0's `update_ratio` is measured against the
embedding norm and is not comparable to deeper layers.

### Residual-stream geometry at end of training

| variant | norm_out L0→L7 | norm growth | mid cos_io (L2-5) | mid update_ratio | work spread (ur_cv) | ms/iter | vs base |
|---|---|---|---|---|---|---|---|
| baseline | 4.34 → 22.7 | 5.24 | 0.896 | 0.540 | 1.09 | 446 | 1.00× |
| canon | 4.33 → 23.7 | 5.47 | 0.893 | 0.560 | 1.09 | 575 | **1.29×** |
| value_residual | 2.76 → 15.7 | 5.70 | 0.856 | 0.634 | 0.66 | 440 | 0.99× |
| layerscale | 0.93 → 3.72 | 4.01 | 0.876 | 0.587 | **0.13** | 447 | 1.00× |
| laurel | 5.52 → 8.77 | **1.59** | 0.894 | 0.462 | 1.32 | 454 | 1.02× |
| denseformer | 5.61 → 10.5 | **1.87** | 0.861 | 0.737 | 1.11 | 469 | 1.05× |
| hyper_x4 | 5.18 → 43.6 | **8.41** | **0.750** | 0.788 | 0.85 | 620 | **1.39×** |

Three findings:

**1. Only three variants change the residual stream at all.** `canon` is
physically *indistinguishable* from baseline — norm profile, update ratio and
cos_io all match within ~1%. It rewires token mixing inside the block, not
the stream. It still ties for best val loss and wins math_val, so whatever
canon buys, it does not buy through stream geometry. `layerscale` is a pure
global rescale (whole stream ~6× smaller in norm) and is the only variant
that spreads work evenly across depth (ur_cv 0.13 vs baseline 1.09) —
precisely RESEARCH_PLAN's RQ-A prediction that gain reparameterizations
"reproduce baseline loss with different optimization dynamics". `laurel` and
`denseformer` flatten depth-wise norm growth (1.59 / 1.87 vs 5.24).
`hyper_x4` is the only variant that meaningfully *rotates* the stream (mid
cos_io 0.750 vs ~0.89 for everyone else); it also had a violent early
transient — norm growth spiked to 60.8 at step 300 before settling to 8.8.

**2. Baseline is a norm-growth machine with near-idle middle layers.** Stream
norm grows monotonically 4.3 → 22.7 over 8 blocks while L2–L5 barely rotate
it (cos ≈ 0.90) at a flat ~0.5 update ratio. Textbook Pre-LN: late layers
write into an increasingly crowded stream. The last block is the exception
(cos 0.79, update 0.95).

**3. Flatter norm growth buys capability beyond what perplexity predicts.**
Regressing each probe's Δloss on Δval-loss across the 7 variants and taking
the residual ("excess" = capability not explained by general LM loss), norm
growth is the only physics metric that correlates:

| physics metric | induction | kv_recall | hop_chain | cfg |
|---|---|---|---|---|
| **norm_growth** | **+0.78** | +0.56 | +0.40 | +0.52 |
| mid_cos | −0.18 | +0.04 | +0.04 | +0.13 |
| ur_mid | −0.05 | +0.04 | +0.26 | −0.10 |
| ur_cv | −0.38 | −0.19 | −0.53 | −0.25 |

All positive and lower loss is better, so flatter growth → better probe score
than perplexity predicts. `laurel` and `denseformer`, the two flattest, hold
the two best induction excesses (−0.21, −0.26); laurel has the best hop_chain
excess (−0.45). Mechanistically coherent: at 5× growth a feature written at
layer 0 is a ~4% perturbation of the stream by layer 7; flatten the growth and
early-layer content stays readable at depth — which is what DenseFormer's
depth-weighted averaging and LAuReL's low-rank skip do by construction.

**Confound, not yet separable:** laurel and denseformer flatten the norm *and*
thread history. This correlation cannot tell whether flat norm growth is the
mechanism or a symptom. n=7 points, 1 seed, 1 LR.

**The induction column above is not measuring induction.** Checked after the
fact: the probe vocabulary is 178 words at 1.129 GPT-2 tokens/word, so the
first (unpredictable) copy carries 4.59 nats/token and a model doing *perfect*
copying on the second half would score ~2.29 nats whole-doc, while a model
doing *no* copying but knowing the 178-word support scores ~4.59. Every
variant scored **5.76–6.07 — above the no-copy ceiling.** At 50M params /
1.0B tokens on OWT, zero-shot, the models have not learned the probe's support
(let alone formed induction heads on it), so this column measures
distributional mismatch and the 0.31-nat spread across variants is noise.
The 07-28 entry's "denseformer wins induction" claim is **withdrawn**, and the
+0.78 induction correlation above should be read as applying to a
mismatch metric, not a capability. kv_recall / hop_chain / cfg are likely
attenuated the same way but less severely (their answer spans are a smaller
fraction of each doc, so real effects are compressed rather than swamped —
hop_chain's answer is ~20% of a 31-token doc, so true effect sizes are
plausibly ~5× the reported deltas). Fix is in the plan: answer-span scoring
plus mixing a little probe train data so the support is known.

### Iso-FLOP accounting inverts the plan's assumption

RESEARCH_PLAN flags `hyper` and `denseformer` as the two variants needing a
matched-wall-clock control. Measured on this box that is **wrong**:
denseformer costs only 1.05×, while **`canon` costs 1.29×** (445.6 → 575.0
ms/iter, MFU 0.43 → 0.25) — second only to hyper's 1.39×. The k=4 causal
depthwise convs at four positions per block are memory-bandwidth-bound and do
not fuse, so "small extra FLOPs" badly understates their wall-clock cost.

Fitting baseline's own log-loss vs log-compute over eval steps 750–1750 gives
a local slope of **−0.108**, i.e. 1.29× compute ≈ −0.098 val loss. Charging
each variant its measured slowdown:

| variant | iso-token gain | baseline's gain from same wall-clock | net |
|---|---|---|---|
| value_residual | +0.047 | −0.005 (it's *faster*) | **+0.052** |
| layerscale | +0.025 | +0.001 | **+0.024** |
| laurel | +0.021 | +0.008 | **+0.013** |
| denseformer | +0.023 | +0.021 | +0.003 |
| canon | +0.045 | +0.098 | **−0.053** |
| hyper_x4 | +0.045 | +0.127 | **−0.082** |

Under matched wall-clock, canon's and hyper's entire iso-token advantage is
consumed and then some; `value_residual` is the standout (best val loss *and*
marginally faster than baseline, being 1 scalar/layer). Caveat: the slope is
fit on the tail of a cosine decay, so it likely *overstates* the marginal
value of compute — a genuine 1.29×-steps baseline run has its own cosine and
would gain less. Direction is solid for canon/hyper (a 0.05–0.08 nat deficit
against a 0.045 gain), but the real matched-wall-clock control runs are still
required before this goes in a writeup.

### Iso-parameter accounting confirmed

All 7 variants land within **0.99%** of baseline params (53.027M baseline;
laurel 53.552M = +0.99% is the largest, canon 53.158M = +0.25%, denseformer
+44 params, value_residual +7 params). The iso-param control holds.

### Data note

`s50m_hyper_x4/metrics.json` has `best_val_loss` (3.607) > final `val_loss`
(3.580) — `best_val_loss` was not updated on the last eval. The 07-28 table
and everything above use final `val_loss`, which is the right field. Worth
checking whether this affects checkpoint selection in `train.py`.

---

## 2026-07-28 — s50m full-variant sweep on 4xH100 (<instance-ip>)

**Instance**: `<instance-ip>` (hostname `<hostname>`), 4x H100 PCIe, 124
vCPU, ~160 GB disk free at start. `torchrun` lives at `~/.local/bin/torchrun`,
not on the default non-interactive SSH `PATH` — must `export
PATH=$PATH:/home/ubuntu/.local/bin` before invoking it remotely.

**Scope**: `s50m` scale, all 7 residual variants (baseline, layerscale,
laurel, value_residual, canon, hyper_x4, denseformer), 1 seed, sequentially
via `run_physics.sh s50m` under `NPROC=4` (DDP). tmux session
`physics_s50m`, log at `~/run_physics_s50m.log` on the instance.

### Global batch size / grad accumulation

Since we're on a 4-GPU DDP box: `train.py` treats
`gradient_accumulation_steps` in the config as the **global** (pre-division)
value and asserts it divides evenly by `ddp_world_size`, then divides it down
per-rank — so token budget per step (GBS) is invariant to GPU count as long
as that assert holds. `make_configs.py` already generates all three scales
with `grad_accum` divisible by 8 (s50m=8, m125m=40, l350m=80), specifically
so the same configs run unmodified on 1/2/4/8-GPU boxes. No changes were
needed for m125m/l350m; **only s50m's tokens/iter was revisited** per below.

**s50m tokens/iter bumped 262,144 -> 524,288** (~0.5M), at the user's request,
by changing `batch_size` 32 -> 64 in `make_configs.py`'s `SCALES['s50m']`
(kept `grad_accum=8` unchanged, still divisible by 8). Chose to raise
batch_size rather than grad_accum: fewer, larger micro-batches use the GPU
better than more accumulation steps for a model this small, and 64x1024 is
trivial memory-wise on an 80GB H100 for a 51M-param model. `max_iters` /
`warmup_iters` are auto-derived from `tokens_per_iter` in `make_configs.py`,
so they self-adjusted (3815 -> 1907, 152 -> 100) to keep the same ~1.0B
token Chinchilla budget. m125m (491,520 tok/iter) and l350m (983,040
tok/iter) were left untouched.

### Flash attention

Confirmed PyTorch SDPA's flash backend is enabled on this box
(`torch.backends.cuda.flash_sdp_enabled() == True`), and
`ResidualAttention.forward` in `models_residual.py` calls
`F.scaled_dot_product_attention(..., is_causal=True)` with no `attn_mask`,
`dropout_p=0` (config `dropout: 0.0`), under `bfloat16` — exactly the
conditions PyTorch's flash kernel dispatches on. The dedicated `flash-attn`
(FA3) package is **not** installed (a leftover `flash_attn_3-3.0.0b1-...whl`
sits in `~/nanoScaling/` from a prior session but was never `pip install`ed,
alongside a stray `=3.0` file — a classic unquoted `pip install
flash-attn>=3.0` shell-redirection typo). `use_flash_attn3` in the base GPT
model would use it if installed, but `ResidualAttention` doesn't currently
check that flag at all (it always calls SDPA directly) — moot here since FA3
isn't installed, but worth knowing if a later session installs it. Went with
SDPA's default flash backend rather than chasing the FA3 install: it's
already genuine flash attention, and the wheel is an unverified beta for a
prior failed attempt.

### Bug found + fixed: `hyper_x4` OOMs at real batch size

6 of 7 variants (baseline, layerscale, laurel, value_residual, canon) trained
cleanly, but `hyper_x4` crashed on iter 0's backward pass:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 12.28 GiB.
GPU 0 has a total capacity of 79.11 GiB of which 11.66 GiB is free.
```

Root cause: two compounding factors. (1) `hyper_x4`'s HyperConnection
literally widens the residual stream n=4-fold at every block (`H: (B,T,n,C)`
vs. `(B,T,C)` for every other variant) -- much higher activation memory per
token than the ~53M param count would suggest, exactly as flagged in
`RESEARCH_PLAN.md`'s "moderate FLOPs (n x stream traffic)" note for this
variant. (2) `residual_monitor.py`'s forward hook toggles a Python-level
`self.armed` bool every iteration (armed only on metrics-logging steps);
under `torch.compile` this is a guard condition, not a tensor value, so each
toggle forces a recompile -- the log shows it hit `recompile_limit (8)`,
meaning up to 8 separate compiled graph variants were resident in memory
simultaneously. Both factors are present on every variant, but only
`hyper_x4`'s already-elevated activation memory (further raised by the
batch_size 32->64 bump made earlier this session for the 0.5M-tok/iter
target) tipped it over the 80GB ceiling. iter 0 took 127 seconds before
crashing -- a clear sign of recompilation churn, not a one-off fluke.

**Fix**: added a `MICROBATCH_OVERRIDES` dict to `make_configs.py` keyed by
`(scale, variant)`, letting a variant use a different `batch_size`/
`grad_accum` *split* while asserting the product stays identical to the
scale's default -- so `tokens_per_iter`, `max_iters`, and `warmup_iters` are
byte-for-byte the same as every other variant at that scale (the comparison
stays fair; only the memory footprint per microbatch changes, not the
training dynamics). Applied `s50m/hyper_x4`: batch_size 64->32, grad_accum
8->16 (product unchanged: 512 either way -> 524,288 tok/iter). Also set
`PYTORCH_ALLOC_CONF=expandable_segments:True` for the retry as a defensive
fragmentation mitigation (PyTorch's own suggestion in the OOM message).
Retried in a fresh tmux session (`physics_s50m_resume`, the original session
died when `run_physics.sh`'s `set -e` exited on the crash) -- passed iter 0
cleanly and trained normally afterward. `denseformer`, the other variant
`RESEARCH_PLAN.md` flags with non-trivial overhead, was watched closely for
the same failure mode but did not need the same treatment (see below for
outcome).

If this override pattern needs to apply to other scales (m125m/l350m) or
variants later, extend `MICROBATCH_OVERRIDES` rather than hand-editing the
generated YAML -- regenerating via `make_configs.py` will silently blow away
manual edits otherwise.

### Bug found + fixed: `value_residual` crashes under DDP

The initial 4-GPU smoke test (`run_physics.sh m125m --quick`) crashed on the
`value_residual` variant with:

```
RuntimeError: Expected to have finished reduction in the prior iteration...
Parameter indices which did not receive grad for rank 0: 3
```

Root cause: `ResidualAttention` creates a `vr_lambda` scalar Parameter on
**every** layer when `use_value_residual=True`, but `ResidualGPT.forward`
threads `v1=None` into layer 0 specifically (layer 0 is the *source* of v1,
not a consumer of it) — so layer 0's `forward` takes the `if v1 is None: v1
= v` branch and never reads `self.vr_lambda`. Single-GPU autograd tolerates
an unused parameter silently; DDP's gradient-bucket reduction does not.
`test_variants.py` already documented this as a known, accepted quirk
(explicitly filters `h.0.attn.vr_lambda` out of its dead-param check) but it
was never exercised under DDP before this run.

**Fix** (`models_residual.py`): `ResidualAttention.__init__` now takes a
`layer_idx` argument and only creates `vr_lambda` when `use_value_residual
and layer_idx > 0` — layer 0 simply never gets the parameter, since it would
never be exercised. `ResidualBlock.__init__` passes `layer_idx` through.
Verified with `python experiments/physics_residual/test_variants.py` (all 7
variants pass) and a full 4-GPU DDP smoke test (all 7 variants complete
cleanly, no `find_unused_parameters` workaround needed).

### Gotcha: remote config paths get clobbered by every `sync-up.sh`

Unlike the RQ1/RQ2/lr_sweep experiment configs (which the hyperstack skill
docs say already use correct `/home/ubuntu/...` paths), the physics_residual
configs are **new/uncommitted** and still hardcode the local box's absolute
paths (`/home/nanoScaling/training_data/openwebtext`,
`/home/nanoScaling/val/...`). `sync-up.sh` correctly leaves local files
untouched but overwrites the remote copies' *content* back to these local
paths every time it runs — so the remote-path `sed` patch below has to be
re-applied after **every** `sync-up.sh` call, not just the first one (this
bit us once mid-session: a code-only sync to ship the DDP fix silently
reverted the path patch and broke the next smoke test run with
`FileNotFoundError: /home/nanoScaling/val/code_val/val.bin`).

Patch command (run after every sync-up.sh to this box):
```bash
ssh ubuntu@<instance-ip> "cd ~/nanoScaling/experiments/physics_residual/configs && sed -i \
  -e 's|/home/nanoScaling/training_data/openwebtext|/home/ubuntu/openwebtext|' \
  -e 's|/home/nanoScaling/val/|/home/ubuntu/val/|' \
  -e 's|/home/nanoScaling/experiments/physics_residual/probes|/home/ubuntu/nanoScaling/experiments/physics_residual/probes|' \
  *.yaml"
```

Synthetic probe data (`probes/data/*.parquet`, gitignored) was regenerated
directly on the instance via `python3 experiments/physics_residual/probes/generate.py`
(deterministic given the fixed seed) rather than transferred — it's small
(~5.3 MB) and this avoids syncing generated data at all.

### Smoke test / cleanup notes

Two `run_physics.sh m125m --quick` smoke tests (300 iters/variant,
shakespeare) were run to validate the pipeline before committing to the real
sweep; both wrote into the **same** `out_dir` the real m125m runs would use
(quick mode doesn't override `out_dir`), so their checkpoints/logs
(~1.4 GB/variant) were deleted from `~/nanoScaling/out/physics_residual/`
before launching anything real. Not an issue for this s50m run since m125m's
`out_dir`s are separate.

### Throughput / duration estimate

Initial estimate from the smoke test (quick-mode shapes: no `compile`,
smaller batch) was ~372K tok/s, ~24% MFU -- too pessimistic. The real
compiled run measures **~52% MFU, ~295ms/iter steady-state** (baseline
variant) at the real 524,288 tok/iter shape, i.e. ~1.78M tok/s aggregate
across 4 GPUs. At 1907 iters/variant that's **~9-10 min/variant**, ~1-1.2
hours for the full 7-variant sweep -- much cheaper than the m125m estimate
(~1.9 h/variant, ~13 h for all 7) since s50m is a much smaller model.

### Final results (all 7 variants, 1 seed, ~1.0B tokens each)

| variant | val | code_val | math_val | wiki_val | induction | kv_recall | hop_chain | cfg |
|---|---|---|---|---|---|---|---|---|
| baseline | 3.625 | 3.223 | 3.820 | 4.682 | 5.928 | 4.644 | 6.567 | 2.926 |
| layerscale | 3.600 | 3.139 | 3.871 | 4.700 | 5.971 | 4.458 | 6.557 | 2.773 |
| laurel | 3.604 | 3.626 | 3.793 | 4.688 | 5.805 | 4.381 | 6.078 | 2.541 |
| value_residual | 3.578 | 3.532 | 3.730 | 4.708 | 5.999 | 4.545 | 6.355 | 2.519 |
| canon | 3.580 | 3.343 | 3.680 | 4.686 | 6.035 | 4.462 | 6.476 | 2.795 |
| hyper_x4 | 3.580 | 3.694 | 3.773 | 4.702 | 6.069 | 4.435 | 6.336 | 2.615 |
| denseformer | 3.602 | 3.309 | 3.818 | 4.638 | 5.756 | 4.438 | 6.425 | 2.590 |

All 6 non-baseline variants beat baseline on general val loss by a small
margin (3.578-3.604 vs 3.625); value_residual, canon, and hyper_x4 tie for
best overall val loss (~3.58). On probes: **laurel and value_residual are the
standout hop_chain improvements** (6.078 / 6.355 vs baseline's 6.567 -- multi-hop
composition, exactly what value-residual/history-threading mechanisms should
help per RESEARCH_PLAN.md's RQ-A hypothesis); **value_residual and laurel also
lead on cfg** (2.519 / 2.541 vs 2.926); **denseformer wins induction** (5.756
vs 5.928, the only variant that improves it -- consistent with its
depth-weighted averaging giving late layers direct access to early-layer
copy-relevant activations). This is single-seed, single-LR data -- not yet
the LR-swept, multi-seed comparison the methodology calls for; treat as a
first signal, not a final verdict.

Raw metrics pulled to `/home/nanoScaling/out/physics_residual/s50m_*/metrics.json`
(includes full `val_history` per eval step, not just final losses).

### Status: complete, instance torn down

All 7 variants finished (`hyper_x4` needed one retry after the OOM fix
above; the rest ran clean on the first pass). Results pulled to
`out/physics_residual/s50m_*/` via `sync-down.sh`. Per user's advance
authorization, killed the instance (Hyperstack VM id `951352`,
`<instance-ip>`) immediately after confirming all 7 `metrics.json` files
were present locally -- API responded `{"status": true, "message": "Instance
is being deleted."}`.

**Not yet done** (per RESEARCH_PLAN.md's methodology, before trusting these
numbers for anything beyond a first signal): LR sweep at s50m per variant,
2-seed reruns for error bars, then the m125m headline comparison.
