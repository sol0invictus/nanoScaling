# Does Fixing the Residual Stream Fix Depth? A controlled study of residual-stream architectures and depth utilization

*Reframed 2026-07-30. The original framing — a controlled iso-param/iso-FLOP
head-to-head of residual-stream variants — is **scooped and no longer the
contribution**; see "Novelty positioning" below for what replaced it and why.
The experimental infrastructure, controls, and s50m results all carry over.*

## Pitch

Two lines of work have run in parallel without meeting.

**Line 1 — the pathology.** Csordás et al., *Do Language Models Use Their Depth
Efficiently?* (arXiv:2505.13898) show that in Llama-3.1 and Qwen-3, sublayers in
the **second half of the network contribute far less** to the residual stream
than the first half, with a sharp phase transition between halves; skipping
second-half layers barely changes predictions; and critically, **on multi-hop
tasks there is no evidence that models recruit extra depth to compose
sub-results.** Deeper models spread the same computation over more layers rather
than doing new kinds of computation — a proposed explanation for diminishing
returns to depth.

**Line 2 — the interventions.** A crowded and fast-moving literature modifies the
residual stream and reports perplexity gains: LayerNorm Scaling (NeurIPS 2025),
Peri-LN (ICML 2025), ProRes (arXiv:2603.05369), DenseFormer, LAuReL, value
residuals, Hyper-Connections → mHC (arXiv:2512.24880, shipped in DeepSeek-V4) →
Hyperloop (arXiv:2604.21254), nGPT, Depth-µP/CompleteP. Every one is evaluated on
loss and downstream benchmarks.

**Nobody has asked whether Line 2 fixes Line 1.** That is this study:

> **Do residual-stream architectures actually repair depth utilization — making
> late layers do genuinely new work and letting composition recruit depth — or do
> they buy perplexity while leaving the pathology intact?**

The result is publishable either way, which is the point of choosing it:

- **If none repair it:** a strong negative result. Residual-stream engineering
  improves loss without improving how depth is used; the bottleneck is not in the
  connectivity. That redirects a crowded field and is highly citable.
- **If some repair it:** we identify which mechanism family does it, why, and
  hand the field a **cheap diagnostic** — the contribution ledger, measurable in
  one forward pass — that predicts which interventions will pay off, without
  training a model to convergence.

## Research questions

- **RQ1 (does the pathology exist under controlled training?)** Does the
  first-half/second-half contribution phase transition reproduce at 50M–350M with
  identical data and schedule? Csordás measured it only on large pretrained
  models where architecture, data, and schedule are all confounded. Establishing
  it in a controlled setting is a prerequisite for everything else — and if it
  *doesn't* reproduce at this scale, that is itself a finding about when the
  pathology emerges.
- **RQ2 (composition recruitment — the headline).** Does an *n*-hop task recruit
  more depth than an *(n−1)*-hop task? Csordás says no for pretrained models.
  **Does any residual-stream variant make it yes?** Measured with hop-parameterized
  probes (2–6 hops) against the per-layer write-ablation map.
- **RQ3 (ledger → capability).** Does the contribution ledger predict
  capability-beyond-perplexity across variants? Seeded by the s50m result that
  depth-wise norm growth correlates with probe excess (r = +0.40…+0.56); RQ3 turns
  that correlation into a tested predictor with a causal control.
- **RQ4 (mechanism families).** Do *variance-control* interventions (LNS, Peri-LN,
  layerscale, Depth-µP/CompleteP) and *extra-pathway* interventions (DenseFormer,
  LAuReL, value residual, mHC) converge on the same ledger change, or reach
  different optima? Is `canon` genuinely a third, stream-neutral family? The s50m
  data already says canon is physically indistinguishable from baseline while
  matching its best loss — evidence the taxonomy is real and that not all
  "residual" gains route through the residual stream.
- **RQ5 (honest accounting).** How much of each gain survives per-parameter and
  per-wall-clock? Retained from the original plan and already producing results
  that flip published rankings (canon and hyper go net-negative at s50m once
  charged their 1.29×/1.39× slowdown).
- **RQ6 (optional).** Optimizer interaction (Muon vs. AdamW): Muon's
  orthogonalized updates change stream norm dynamics (see the RQ1 study in this
  repo), so variance-control variants may be partly redundant with it.

## Novelty positioning (what is taken, what is open)

Checked against the literature 2026-07-30. Being explicit about this because the
original plan's "robust to scooping" claim no longer holds.

| Prior work | What it took | What it left |
|---|---|---|
| **mHC** (arXiv:2512.24880) | Iso-parameter head-to-head of DenseFormer / LAuReL / HC — including the finding that DenseFormer shows no gain over baseline. **This is the original plan's core contribution.** | No capability decomposition, no depth-utilization analysis, no wall-clock-honest accounting |
| **Csordás et al.** (arXiv:2505.13898) | The residual-stream contribution ledger as an instrument; the depth-inefficiency and no-composition-recruitment findings | Purely **observational on fixed pretrained models**. Never used as a *dependent variable* in a controlled architecture experiment |
| **LayerNorm Scaling** (NeurIPS 2025) | 1/√depth LN scaling — i.e. exactly the `norm_flat` control this plan proposed on 07-30. **Do not present as novel; use as a published baseline.** | Which *capabilities* the flattening buys; whether it repairs depth utilization |
| **Peri-LN** (ICML 2025), **ProRes** (2603.05369), **nGPT** | Alternative variance-control mechanisms, each vs. its own baseline | Never compared against connectivity-side interventions under one protocol |

**The open gap this study occupies:** joining the two lines. Using the ledger as
a dependent variable under controlled architecture variation, with capability
probes, is unclaimed — and the fact that the interventions exist and are
well-validated is what makes the question askable at all.

Secondary contributions that survive independently: the wall-clock-honest ranking
(RQ5), the three-family taxonomy validated by canon's null geometry result (RQ4),
and the methodological warning that perplexity under-reports architecture
differences that matter for composition.

## Variant inventory

Organized by **mechanism family** — the taxonomy is itself a claim (RQ4), and the
s50m evidence that `canon` moves loss without moving stream geometry is what
justifies separating Family C.

**Family A — variance control** (reshape the norm/scale profile, no new pathways):

| Variant | Mechanism | Reference | Status |
|---|---|---|---|
| `layerscale` | per-channel branch gain | CaiT, arXiv:2103.17239 | implemented |
| `lns` | LN output scaled by 1/√ℓ | Curse of Depth, NeurIPS 2025 | **to add — was mislabelled `norm_flat`** |
| `peri_ln` | normalize both module input and output | Peri-LN, ICML 2025 | **to add** |
| `depth_mup` | residual branch × 1/√L | Depth-µP | **to add** (`utils/parametrization.py` already has the machinery) |
| `completep` | residual branch × 1/L | CompleteP, Cerebras 2025 | **to add** (ditto) |
| `prores` | branch scalar warms 0→1, later layers warm later | arXiv:2603.05369 | optional — schedule-only, very cheap |
| `ngpt` | everything on the unit hypersphere; norm growth eliminated by construction | arXiv:2410.01131 | stretch — large change, strongest possible Family-A endpoint |

**Family B — extra pathways** (new read/write routes across depth):

| Variant | Mechanism | Reference | Status |
|---|---|---|---|
| `value_residual` | mix layer-0 attention values into every layer (learnable λ) | ResFormer, arXiv:2410.17897 | implemented |
| `laurel` | scalar gains + low-rank learned residual (RW+LR, rank 32) | arXiv:2411.07501 | implemented |
| `denseformer` | depth-weighted averaging over all previous block outputs | arXiv:2402.02622 | implemented |
| `hyper` | n=4 parallel streams, dynamic mixing | Hyper-Connections, arXiv:2409.19606 | implemented — **superseded, keep as ablation** |
| `mhc` | HC with mixing matrices constrained to the Birkhoff polytope (Sinkhorn-Knopp), restoring identity mapping | arXiv:2512.24880 | **to add — this is the current reference point, shipped in DeepSeek-V4** |

**Family C — intra-block, stream-neutral:**

| Variant | Mechanism | Reference | Status |
|---|---|---|---|
| `canon` | causal depthwise conv (k=4) at positions A/B/C/D | Physics of LM 4.1 (Allen-Zhu 2025) | implemented |

Init discipline: every variant is baseline-equivalent at initialization (identity
gains, zero-init adapters/dynamic weights, one-hot DWA, identical hyper streams),
except canon whose convs are small-random inside a residual. This makes
early-training divergence interpretable.

**Implementation fidelity caveats (resolve before headline runs):**
- `hyper` is a simplified reimplementation, and its s50m step-300 norm-growth
  spike to 60.8 matches exactly the instability mHC was designed to fix — verify
  against the official repo or note the deviation. Given mHC supersedes it,
  prefer spending the effort on a faithful `mhc` instead.
- `canon` position B convs q/k/v pre-head-split (per-channel over the full model
  dim); confirm against the paper's per-position spec.
- `value_residual` uses the single-λ learnable variant; the paper also has
  per-λ₁/λ₂ and SVFormer variants.

## Methodology

### Controls

- Identical data (OpenWebText parquet path, same shard order), tokenizer,
  block size 1024, Pre-LN + RMSNorm + RoPE + SwiGLU backbone, schedule shape,
  eval protocol. Only the residual stream changes.
- **LR sweep at s50m** (3–5 LRs per variant) before any m125m run; carrying a
  baseline-tuned LR to a variant is the classic confound in this literature.
  Best LR per variant is then reused up-ladder with the standard 1/width-ish
  scaling already reflected in the per-scale defaults.
- **2 seeds at m125m** for the headline comparison (error bars); 1 seed at
  s50m (sweeps) and l350m (budget).

### Iso-parameter accounting

All variants land within ~1% of baseline parameters at 125M (measured, written
to `metrics.json` as `total_params` / `non_embedding_params`). Report exact
counts; where a variant's gain is smaller than what its extra parameters would
buy as plain width (estimated from the local scaling fit), flag it.

### Iso-FLOP accounting

Wall-clock per iteration and MFU are logged every metrics step
(`train/iter_time_ms`). Primary comparison is iso-token; variants with
non-trivial runtime overhead additionally get a **matched wall-clock
condition**: baseline given extra steps equal to the variant's measured
slowdown. A variant only "wins" if it beats both the iso-token and the
matched-wall-clock baseline.

**Measured at s50m on 4×H100 (2026-07-28 run, see EXPERIMENT_LOG):** the
overhead ranking is *not* what this plan originally assumed. Slowdown vs.
baseline: `hyper` 1.39×, **`canon` 1.29×**, `denseformer` 1.05×, `laurel`
1.02×, `layerscale` 1.00×, `value_residual` 0.99×. Canon's k=4 depthwise
convs at four positions per block are memory-bandwidth-bound and don't fuse —
"small extra FLOPs" badly understated the wall-clock cost. DenseFormer, which
this plan flagged as expensive, is nearly free.

Consequence: the matched-wall-clock condition applies to **canon and hyper**,
and for those two it is **primary, not secondary** — charging each variant its
measured slowdown against baseline's local loss-vs-compute slope (−0.108 at
s50m) flips both from +0.045 iso-token gain to a net *deficit* (−0.053 canon,
−0.082 hyper), while value_residual (+0.052), layerscale (+0.024) and laurel
(+0.013) survive. Those are estimates off a cosine-decay tail; real
matched-wall-clock runs must confirm before publication.

### Scale ladder & budgets (Chinchilla-style ~20 tok/param)

| Scale | Shape | Total params | Tokens | tokens/iter | Iters | H100-hrs/run |
|---|---|---|---|---|---|---|
| `s50m` | 8L × 512d × 8h | ~51M | 1.0B | 524K | 1,907 | **0.94 (measured)** |
| `m125m` | 12L × 768d × 12h | ~124M | 2.5B | 492K | 5,086 | ~5.5 (extrapolated) |
| `l350m` | 24L × 1024d × 16h | ~354M | 7.0B | 983K | 7,121 | ~44 (extrapolated) |

**Budget revised upward ~3× after measurement.** The original estimates
assumed ~35% MFU; the s50m run reported ~43–52% MFU but `models/gpt.py:792`
computes MFU against **A100's 312 TFLOPS constant while we ran on H100**, so
true H100 utilization was ~18–21%. Measured baseline s50m = 1,907 iters ×
446 ms × 4 GPUs = **0.94 H100-hr**, not 0.3. m125m/l350m scale by 6ND.

Revised budget:
- LR sweeps: 7 × 4 × 0.94h ≈ **26 h**
- m125m headline: 7 × 2 seeds × 5.5h ≈ **77 h**
- l350m ladder: 7 × 44h ≈ **308 h**
- matched-wall-clock + contingency ≈ **40 h**
- **Total ≈ 450 H100-hours** — 3.4× the original estimate, and **l350m alone
  is ~3 days of a 4×H100 box**. The full 7-variant l350m ladder is no longer
  affordable as specified; see Execution plan for the narrowed version.

### Capability probes (Physics-of-LM style)

Four synthetic probe sets, generated by `probes/generate.py` as parquet
(compatible with the repo's on-the-fly dataloader):

| Probe | Capability isolated | Signal |
|---|---|---|
| `induction` | copying / induction-head formation | loss on repeated half of doc |
| `kv_recall` | in-context associative recall (multi-query) | loss on restated queried pairs |
| `hop_chain` | multi-hop fact composition | loss on the spelled-out path |
| `cfg` | hierarchical / recursive structure | loss on PCFG strings |

**Phase 1 (wired up now):** probe dirs are listed in `val_datasets`, so every
run logs `val/loss_<probe>` at each eval interval for free — capability curves
per variant over training, zero extra infra.

> **Phase 1 whole-doc loss is not a usable capability metric — fix before any
> further probe claims (measured 2026-07-30).** Two compounding defects:
>
> 1. **Support mismatch swamps the signal.** Probes are held out entirely
>    (`shard_00000` train pools are never mixed into pretraining), so probe
>    loss is zero-shot transfer from OWT to a synthetic distribution. For
>    `induction` the vocabulary is 178 words / 1.129 tokens-per-word: perfect
>    copying scores ~2.29 nats whole-doc, *no* copying with known support
>    scores ~4.59, and all 7 s50m variants scored **5.76–6.07 — above the
>    no-copy ceiling.** The metric is reading "model doesn't know these 178
>    words", not "model has induction heads".
> 2. **Answer-span dilution.** Whole-doc loss averages the irreducible prefix
>    (random facts/pairs/sequence) with the predictable answer span. hop_chain
>    answers are ~20% of a 31-token doc, so a 0.5-nat answer-region effect
>    shows up as ~0.1 nats — the exact magnitude of the observed between-variant
>    spread, i.e. real effects and noise are currently the same size.
>
> Both are fixed by phase 2 + a small change to phase 1: **mix ~0.5% probe
> train-pool data into pretraining** so the support is learned, then score the
> answer span only. Mixing is a deviation from pure held-out evaluation, but
> without it the probes measure vocabulary familiarity. Keep the probe train
> mix identical across variants so the control still holds.

**Phase 2 (now blocking, was optional):** answer-region scoring
(`eval_probes.py`, to be written): score only the answer span (second copy /
queried values / path), report both mean CE over the span and exact match via
constrained scoring like `evals/scoring.py`. Until this exists, no probe-based
capability claim from this study is defensible.

**Phase 3 (optional, cheap, most PoLM-faithful):** train small models *on* the
synthetic tasks directly (probe-only pretraining) to measure capability
emergence thresholds per variant, decoupled from natural-language loss. Note
this also sidesteps defect 1 above entirely, which raises its priority.

### Residual-stream physics measurements

`ResidualStreamMonitor` (on by default) logs per block, every
`metrics_log_interval` steps, to TensorBoard (`residual/*`) and
`logs/residual.csv`:

- `norm_in` / `norm_out` — token-norm profile across depth (norm growth)
- `update_ratio` — ‖block contribution‖ / ‖stream‖ (which layers do work)
- `cos_io` — stream rotation vs. pass-through per block
- `norm_growth_last_over_first` — depth-wise norm amplification summary

These connect the *what* (probe gains) to the *why* (how the variant reshapes
stream geometry). The RQ1 `SpectralLogger` (stable rank, SVD dumps) can be
bolted on for selected runs if weight-geometry evidence is needed.

**First measurement (s50m, 2026-07-30) — the leading physics result.** Across
the 7 variants, depth-wise **norm growth** (`norm_out` L7/L0) is the only
stream statistic that correlates with capability-beyond-perplexity: regressing
each probe's Δloss on Δval-loss and taking the residual gives r = +0.40 to
+0.56 (kv_recall / hop_chain / cfg; the induction correlation is discarded per
the probe caveat above). Lower growth → better probe score than perplexity
predicts. Baseline grows 5.24× over 8 blocks with near-idle middle layers
(cos_io ≈ 0.90, update_ratio ≈ 0.54); `laurel` (1.59×) and `denseformer`
(1.87×) flatten it and hold the best probe excesses. Reading: at 5× growth a
layer-0 feature is a ~4% perturbation of the stream by layer 7, so flattening
keeps early-layer content readable at depth.

**This is confounded and needs a control.** laurel and denseformer flatten the
norm *and* thread history, so the correlation cannot separate mechanism from
symptom. Required control: a variant that flattens norm growth with **no**
history mixing — a `norm_flat` variant (fixed 1/√L residual branch scaling, or
per-block stream renormalization), baseline-equivalent at init, ~0 extra
params/FLOPs. If its probe excess tracks the flattening, norm growth is the
mechanism and that is the paper's central claim; if not, credit goes to history
threading and the norm profile is incidental. Cheapest decisive experiment in
the study (~1 H100-hr at s50m).

Secondary observations worth reporting: `canon` is physically
*indistinguishable* from baseline on every stream statistic (within ~1%) yet
ties for best val loss — a clean negative result that not all residual-stream
literature gains actually route through the residual stream. `layerscale` is a
pure global rescale (stream ~6× smaller in norm) and uniquely flattens the
*work* profile across depth (ur_cv 0.13 vs 1.09), confirming RQ-A's prediction
for gain reparameterizations. `hyper` is the only variant that rotates the
stream (mid cos_io 0.75 vs ~0.89) and shows a violent early transient (norm
growth 60.8 at step 300 → 8.8 at end).

### Depth-utilization instruments (the technical core — to build)

The existing `ResidualStreamMonitor` measures *local* geometry (norm in/out,
update ratio, cos). RQ1–RQ3 need *global* attribution: which layer's writes
actually survive to the output. All four instruments below are cheap (forward
passes only, no training) and run against saved checkpoints.

**I1 — Contribution ledger.** The Pre-LN residual stream decomposes exactly and
linearly: `x_L = emb + Σ_k f_k(x_k)`. So the final stream can be attributed to
per-layer writes with no approximation. Report per layer:
- share of final-stream variance attributable to block *k*'s write
- **direct logit attribution**: push `f_k(x_k)` through the final LN (at the
  frozen scale) and unembedding to get each layer's contribution to the logits
- the first-half/second-half phase-transition point (Csordás's statistic), fit as
  a changepoint so it is comparable across variants

Family B variants change the decomposition (DenseFormer's DWA and mHC's mixing
make writes reach the output through multiple routes) — attribute along the full
path so the ledger stays comparable across families. This is the one genuinely
fiddly piece of the implementation.

**I2 — Write-ablation sensitivity map.** Zero block *k*'s write, measure Δloss
per probe and on OWT val. Gives a layer × capability importance matrix per
variant. Cheap: L forward passes over a small eval set.

**I3 — Composition recruitment curve (drives RQ2).** Parameterize `hop_chain` by
hop count *n* ∈ {2,…,6} at fixed document length, then use I2 to find the depth
at which each *n* is resolved. The measurement is the **slope of resolution-depth
vs. n**. Csordás's negative result predicts slope ≈ 0 (more hops resolved at the
same depth — the model isn't composing across layers). A variant that repairs
depth utilization should show slope > 0. This is the study's headline figure and
the reason the probe generator needs a hop-count parameter.

**I4 — Effective depth.** Fraction of layers needed to recover X% of full-model
performance, per capability, via progressive ablation from the top. One scalar
per (variant, capability) for the summary table.

**Validation against scale.** The obvious reviewer objection is that 50M–350M is
far below Llama-3.1/Qwen-3. Mitigation: run I1/I2 unchanged on 2–3 off-the-shelf
pretrained models and check the instruments reproduce Csordás's published
numbers. That converts "your models are too small" into "our instrument agrees
with theirs at scale; the controlled comparison requires small scale because you
cannot retrain Llama seven ways." Cheap (inference only) and worth doing early.

## Analysis plan

Figures 1–3 carry the paper; 4–6 are the honest-accounting and robustness
sections.

1. **Fig 1 — the ledger, per family.** Per-layer contribution to final-stream
   variance and to logits (I1), one panel per mechanism family, baseline overlaid
   on every panel. The claim this figure makes or breaks: variance-control and
   extra-pathway families either converge on the same ledger shape (RQ4: one
   mechanism, many parameterizations) or they don't (RQ4: genuinely different
   optima). Annotate each curve with its phase-transition changepoint.
2. **Fig 2 — composition recruitment (headline, RQ2).** Resolution depth vs. hop
   count (I3), one line per variant, with Csordás's slope ≈ 0 for pretrained
   models as the reference. A variant with slope > 0 is the paper's positive
   result; all-flat is the paper's negative result. Either is publishable — but
   the figure has to be built to make the negative case convincing, which means
   error bars from ≥2 seeds and a power argument for the slope estimate.
3. **Fig 3 — does the ledger predict capability? (RQ3).** Scatter of ledger
   statistic (early-layer contribution share, or phase-transition depth) against
   capability-beyond-perplexity excess, across all variants × scales. Each point
   is a trained model, so the ladder contributes points rather than only a slope.
   The regression line here is the "cheap diagnostic" deliverable: if it holds,
   one forward pass predicts what a converged training run would tell you.
4. **Fig 4 — honest accounting (RQ5).** Iso-token gain vs. matched-wall-clock
   gain, per variant. The s50m version already flips canon and hyper to
   net-negative; this is the figure that makes the point at m125m.
5. **Fig 5 — scaling.** Per variant, fit log(val loss) vs. log(compute) over the
   ladder; report compute-equivalent multiplier per scale as primary, slope as
   secondary. Does the ledger effect from Fig 3 grow or wash out with scale?
6. **Table 1 — the summary.** Val loss ± seed spread, answer-span probe metrics,
   effective depth (I4) per capability, params, ms/iter, one row per variant.
7. **Instrument validation.** I1/I2 on 2–3 pretrained models vs. Csordás's
   published numbers — an appendix figure that defuses the scale objection.

## Execution plan

*Rewritten 2026-07-30 for the depth-utilization framing. Ordering is by
information-per-H100-hour, and the first three phases are deliberately
inference-heavy: the study's novelty lives in the instruments, and they run
against checkpoints we already have.*

**Phase 0 — decide the paper before spending GPU hours (~4 H100-hr, mostly CPU).**
The seven s50m checkpoints already on disk are enough to de-risk the entire
framing.
- Build I1 (contribution ledger) and I2 (write-ablation map); run both on the
  existing checkpoints. **This tells us whether the phase transition even exists
  at 50M — i.e. whether RQ1 has an answer at our scale — before committing to
  anything.** If it doesn't reproduce at s50m, the ladder has to start at m125m
  and the budget changes; better to learn that now for 4 hours than after 66.
- Validate I1/I2 against 2–3 pretrained models vs. Csordás's published numbers.
- Write `eval_probes.py` (answer-span CE + exact match) and re-score the seven
  checkpoints; add hop-count parameterization to `probes/generate.py` (needed for
  I3) and the ~0.5% probe train mix.
- Fix the MFU denominator (`models/gpt.py:792`, hardcoded A100 312 TFLOPS).

*Gate: if the ledger shows no depth structure at s50m and no variant moves it,
stop and reconsider — that outcome makes the small-scale study unable to answer
RQ1/RQ2, and the honest move is to rescope rather than run the ladder anyway.*

**Phase 1 — implement the missing variants (~0 GPU, then ~8 H100-hr smoke).**
Priority order by value-per-implementation-effort:
1. `lns` — trivial (one scalar per LN), and it is the published version of the
   control this study needs. Do this first.
2. `depth_mup` / `completep` — near-free, the machinery is already in
   `utils/parametrization.py`.
3. `peri_ln` — small, and gives Family A a second independent mechanism.
4. `mhc` — the expensive one (Sinkhorn-Knopp projection), but it is the current
   reference point and shipped in DeepSeek-V4. Worth it; drop plain `hyper` to an
   ablation row.
5. `prores`, `ngpt` — optional stretch.

**Phase 2 — seed-noise floor + LR sweeps at s50m (~30 H100-hr).**
- **2–3 baseline seeds first** (~3 H100-hr). The entire s50m between-variant
  spread is 0.047 nats with zero replicates; if seed noise is comparable, every
  downstream comparison needs rethinking. This is the cheapest way to find out
  the study is underpowered, and it must precede the sweeps.
- Then per-variant LR sweeps across the full family set.

**Phase 3 — s50m depth-utilization sweep (~15 H100-hr).** All variants, best LR,
2 seeds. Run I1–I4. **This produces Figs 1–3** — the paper's core — at the
cheapest scale. Only after seeing these do we know which variants deserve m125m.

**Phase 4 — m125m headline (~66 H100-hr, 6 conditions × 2 seeds).** Narrowed by
Phase 3 results, not guessed in advance. Current expectation: baseline,
value_residual, lns, denseformer, mhc, + best Family-A alternative. Plus
matched-wall-clock baselines for anything above 1.1× overhead.

**Phase 5 — l350m, narrowed (~130 H100-hr).** Top 2 variants + baseline only.
The full ladder is ~308 H100-hr and unaffordable; report compute-equivalent
multipliers at 2 scales for everything else, 3 for the finalists.

**Phase 6 — writeup.**

Revised total ≈ **250 H100-hr**, with the first ~4 hours acting as a gate on the
remaining ~246.

## Risks & mitigations

- **LR confound** (variant wins only because baseline LR is suboptimal for
  it) → mandatory per-variant sweep at s50m; report sweep curves. **Still
  entirely open — the s50m sweep was single-LR.** The whole between-variant
  spread is 0.047 nats, well inside what an LR mismatch can produce, so no
  current result is safe from this.
- **Reimplementation infidelity** (esp. hyper-connections) → verify against
  official code before m125m; document deviations. Hyper's step-300 norm-growth
  spike to 60.8 is a possible symptom — check init/scaling against the
  reference before trusting any hyper number.
- **Probe loss ≠ capability** → phase-2 accuracy eval on answer spans only.
  **Confirmed as a live defect, not a theoretical one** (see probe section):
  whole-doc induction loss sits above the no-copy ceiling. Blocking.
- **3-point ladder is weak for slope claims** → present compute-equivalent
  multipliers per scale as primary, slope as secondary; add a 4th point
  (~700M) only for the 1–2 most interesting variants if budget allows.
- **Overhead states at l350m** (denseformer keeps L+1 states; hyper keeps n×
  streams) → activation memory measured at s50m first; reduce micro-batch and
  raise grad-accum if needed (iso-token unaffected). Already exercised:
  `MICROBATCH_OVERRIDES` in `make_configs.py` handles this without changing
  tokens/iter; hyper needed it at s50m and will need it again up-ladder.
- **Effect sizes may be below seed noise** → the entire s50m spread is 0.047
  nats on val with **zero seed replicates**. Before m125m, run 2 seeds of
  baseline alone at s50m to measure the noise floor; if seed spread is
  comparable to the between-variant spread, the study needs more seeds or a
  larger token budget per point, and that changes the whole budget again.
- **The pathology may not exist at 50M–350M** → Csordás measured the phase
  transition on Llama-3.1/Qwen-3. If depth is used *efficiently* at our scale,
  RQ1/RQ2 have no signal to detect and the framing collapses. This is the single
  biggest threat to the reframed study, which is why Phase 0 tests it first, on
  checkpoints we already have, for ~4 H100-hr. Fallback if it fails: pivot to the
  emergence question — *at what scale does the pathology appear, and do variants
  delay it?* — which needs the ladder anyway and reuses every instrument.
- **The field moves faster than the study** → four relevant papers landed between
  this plan's first draft and 2026-07-30 (mHC, ProRes, go-mHC, Hyperloop). The
  bake-off framing was scooped in exactly this way. Mitigation: the reframed
  contribution is an *instrument plus a question*, not a variant, so new variants
  become additional data points rather than competitors. Re-check the literature
  before Phase 4 regardless.
- **Ledger comparability across families** → Family B variants route writes to the
  output through multiple paths, so a naive per-block decomposition is not
  comparable to baseline's. Mitigation: attribute along full paths (I1) and
  validate on a variant where the answer is analytically known (DenseFormer's DWA
  coefficients give the exact mixing) before trusting mHC's numbers.

## Status

*Updated 2026-07-30 — study reframed, see Pitch and Novelty positioning.*

**Done:** scaffolding complete and smoke-tested; two real bugs fixed under DDP
(`value_residual` unused-param, `hyper` OOM); **full 7-variant s50m sweep at
1.0B tokens, 1 seed, 1 LR** (2026-07-28); offline analysis of residual-stream
geometry, iso-param and iso-FLOP accounting (2026-07-30); literature review and
novelty repositioning (2026-07-30). Iso-param control verified (all variants
within 0.99% of baseline).

**Results in hand (all single-seed, single-LR — first signal only):**
depth-wise residual norm growth correlates with capability-beyond-perplexity
(r = +0.40…+0.56 on kv_recall/hop_chain/cfg); `value_residual` is best on both
iso-token and wall-clock; `canon` and `hyper` go net-negative once charged their
1.29×/1.39× slowdown; `canon` matches best-in-class loss while being physically
indistinguishable from baseline on every stream statistic.

**Framing status:** the original head-to-head contribution is **scooped by mHC**
and the proposed `norm_flat` control is **published as LayerNorm Scaling**. The
study is reframed around joining Csordás's depth-utilization pathology to the
intervention literature; that join is open.

**Not yet done, in priority order:** I1/I2 instruments + the Phase-0 gate,
`eval_probes.py` (blocking — current probe numbers are not defensible),
hop-count probe parameterization, probe train-mix, `lns`/`peri_ln`/`mhc`/
`depth_mup` implementations, seed-noise floor, LR sweeps, m125m and l350m runs.

**No result in this study is publication-ready.** Everything rests on one seed at
one LR, with a probe metric now known to be invalid for at least one of four
tasks, under a framing whose central premise (that the pathology exists at our
scale) is untested.
