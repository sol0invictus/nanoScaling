# Proposal: Looped vs. Dense Transformers at 125M Parameters (10 TPP)

**Repo:** `sol0invictus/nanoScaling` @ `7c3f30f`
**Status:** Proposal, v1 · 2026-10-12

> **Citation note.** Paper details come from a literature-survey pass over arXiv pages.
> Items marked † were not fully confirmed against the source text. Check them before
> citing externally. All arXiv IDs are listed in §13.

---

## 1. Summary

Looped transformers, also called recurrent-depth or weight-shared models, reuse one set of
layers several times per token. This buys more effective depth without adding parameters.
Recent work reports that a param-matched looped model beats a dense one: Ouro, Parcae, MoEUT
and *Closing the Loop*. The same papers report that dense models still win at matched compute,
on perplexity and on knowledge-heavy tasks: Saunshi et al. and Schwethelm et al.

Commercial interest is also growing. In September 2026, *The Information*, citing a single
anonymous source, reported that OpenAI's GPT-6 Astra uses a constrained form of recurrent depth.
OpenAI has not confirmed this.

We will train four GPT-style models at 125M scale on FineWeb-Edu, each at **10 tokens per
parameter (TPP)**:

| Arm | What it is |
|---|---|
| **A125** | Dense 12-layer baseline |
| **B125** | **Middle-block loop.** 2 unique prelude layers, then an 8-layer shared core run ×4, then 2 unique coda layers |
| **O125** | **Whole-model loop.** All 12 layers run ×4 (Ouro-style scope) |
| **C125** | Iso-FLOP loop. 2 → [2 shared]×4 → 2 (81M params, same FLOPs/token as A125) |

**B125 and O125 both use the full, literature-backed stability and architecture recipe (§5).**
They differ only in *what* is looped. This gives a clean head-to-head on the main open design
question: loop a block or loop the whole model?

The deliverable is a write-up covering:
- loss and benchmark results;
- the knowledge-vs-reasoning split;
- test-time loop-count curves;
- latent-dynamics diagnostics;
- a recommendation on looping a block vs. the whole model.

**Compute:** ~54 h of main runs on one RTX 3090 Ti (~6 H100-hours), or ~120–130 h including
sweeps and seeds.

---

## 2. Research questions

| ID | Question |
|---|---|
| **RQ1** | With parameters and tokens fixed, does looping improve a 125M LM? (A125 vs B125, A125 vs O125) |
| **RQ2** | Which is better: looping a middle block with unique entry and exit layers, or looping the whole model? (B125 vs O125) |
| **RQ3** | With FLOPs/token fixed, how much quality does weight sharing cost? (A125 vs C125) |
| **RQ4** | Does looping help reasoning more than knowledge? |
| **RQ5** | Is the learned computation iterative? Does loss improve monotonically in r up to the trained depth, and what happens beyond it? |

---

## 3. Hypotheses and literature priors

| ID | Hypothesis | Prior evidence | Supported if |
|---|---|---|---|
| H1 | B125 < A125 in val loss | Param-matched wins: Ouro, Parcae, MoEUT, *Closing the Loop*. Schwethelm's law gives B125 an "effective" ~135M non-embedding params vs. A125's 85M | Gap > 2σ (seed noise) on ≥4/5 val domains |
| H2 | B125 ≤ O125 in val loss | MoR: Middle-Cycle sharing had the lowest loss of all sharing schemes. No paper found shows whole-model looping beating middle-block looping head-to-head | B125 ≤ O125, even though O125 uses 30% more FLOPs |
| H3 | C125 within ~0.1 nats of A125 | MoR at equal FLOPs: Nr=2 is +0.026 NLL and Nr=3 is +0.065 vs. vanilla | Δ ≤ 0.1 nats |
| H4 | Looping's gains are larger on reasoning probes than on knowledge probes | Saunshi (looped wins on reasoning primitives, loses on closed-book QA); Ouro (knowledge capacity ≈ 2 bits/param regardless of looping); Schwethelm (largest gap on parametric knowledge) | Normalised (B−A) gain: reasoning > knowledge |
| H5 | Loss falls monotonically for r = 1→4, then plateaus or degrades for r > 4 | Ouro and Parcae: gains saturate at the trained depth | Shape of the depth-sweep curve |

---

## 4. Design principles from the literature

### 4.1 Where the literature agrees (adopted)

| # | Principle | Key evidence |
|---|---|---|
| P1 | **Re-inject the input at every loop.** Models without injection fail to train. A linear map initialised to [I‖0] works | Schwethelm et al. 2604.21106. Also Huginn 2502.05171, Parcae 2604.12946, Saunshi 2502.17416 |
| P2 | **Use few loops at small scale (r ≈ 2–6).** Each extra recurrence is worth about r^0.46 of a unique param, so returns diminish | Schwethelm (φ = 0.46). Parcae (optimal mean depth ≈ 4 at small scale). Ouro (cut 8→4 loops for stability). *Closing the Loop* (loops 5–8 each changed loss ≤ 0.01 nats) |
| P3 | **Scale the shared stack's residual branch by 1/N** (N = loops). With this, the optimal LR transfers across N∈{1,2,4,8}, so the LR can be tuned at N=1. Under 1/√N scaling the optimum drifts | Wang et al. 2606.18524 |
| P4 | **Keep a final norm before the LM head, and stop residual-norm growth across loops** | *Closing the Loop* 2610.00673 (final norm required). MoEUT 2405.16039 (peri-LN) |
| P5 | **Use Muon rather than AdamW for shared matrices.** In McLeish, Muon was stable where AdamW spiked to NaN | McLeish et al. 2511.07384. Schwethelm used MuonH |
| P6 | **Use fixed depth with full backprop when r is small.** When depth is sampled, a truncated-backprop window of ≥4 loops is within 1% of full backprop | Schwethelm, Ouro, MoR (fixed). Towards Looped Models Done Right 2610.06833 (window result) |
| P7 | **Evaluate knowledge and reasoning separately, and report both iso-param and iso-FLOP baselines** | Saunshi; Ouro; Schwethelm; *Closing the Loop* (beats param-matched dense on 12/12 benchmarks, trails a FLOP-matched 3.9B dense model by 2–9 pts on knowledge) |

### 4.2 Block vs. whole model

Two separate design axes matter.

**1. What gets shared.**
- **MoR** (2507.10524) compared four sharing schemes and found **Middle-Cycle** had the lowest loss:
  - *Cycle*: the whole stack is shared, ordered ABCABC.
  - *Sequence*: each layer is repeated in place, ordered AABBCC.
  - *Middle-Cycle* / *Middle-Sequence*: the same two schemes, but with unique first and last layers.
- **MoEUT:** cycle ordering (ABAB) beat sequence ordering (AABB). AABB was about as bad as no sharing at all.
- **Relaxed Recursive Transformers** (2410.20672) also adopt CYCLE.
- Most recent from-scratch recipes loop a middle block: Huginn, Parcae, Schwethelm, McLeish, and ETD (2510.07358).
- Whole-model looping works at scale (Ouro 2510.25741; Saunshi's k⊗L), but no paper we found shows it beating middle-block looping head-to-head. **RQ2 tests this directly.**

**2. How big the shared block is.**
- **Saunshi:** at iso-FLOP, 12⊗2 had better perplexity than 4⊗6 (7.90 vs. 8.79). Reasoning gains held across block sizes.
- Diminishing returns per loop point the same way: **use a big block with few loops.**
- Huginn's 4-layer × ~32-loop design targets test-time compute scaling and needs far more training tokens.

### 4.3 Where the literature disagrees (Phase 1 resolves these)

| Question | Positions | Default | Ablation |
|---|---|---|---|
| **Block norm** | Huginn: sandwich norm needed. With pre-norm, the model ignored recurrence (same ppl at r=1 and r=32). Ouro: sandwich. *Closing the Loop*: sandwich and post-norm *plateau* (vanishing gradients); pre-norm trains | Pre-norm + RMSNorm on state entering each loop + final norm | Sandwich |
| **Injection form** | Huginn: concat + adapter is best at scale. Parcae: concat unstable, additive marginal, negative-diagonal Ā (spectral radius < 1) stable. *Closing the Loop*: concat from scratch is 0.12 nats *worse* than no injection. Schwethelm: linear [I‖0] required. OrthoInj beats Parcae by 0.3–1.4% ppl (2610.06833) | Linear, init [I‖0] | Additive · Parcae-diagonal · none |
| **Fixed vs. sampled depth** | Fixed: Ouro, Schwethelm, MoR. Sampled: Huginn, Parcae, McLeish. Gains saturate near the trained depth either way | Fixed r=4 | Sampled (Phase 4) |
| **Per-loop parameters** (LoRA / step embedding) | Helped for uptraining (Relaxed Recursive). No consistent benefit from scratch (*Closing the Loop*) | None | — |
| **Exit gate / per-loop loss** | Ouro, *Closing the Loop*: useful for adaptive compute. But the gate can collapse to exit 1 while LM loss looks normal | Final-loop loss only | Phase 4 |

---

## 5. Model specifications

### 5.1 Shared base (all arms)

| Setting | Value |
|---|---|
| Shape | d = 768, 12 heads (head_dim 64), SwiGLU hidden 2048 |
| Norms, position, bias | RMSNorm, RoPE, no bias |
| Embeddings, vocab, context | Tied embeddings, vocab 50304 (GPT-2 BPE), context 1024 |
| Layer size | One layer = 7.08M params. Embedding = 38.6M |
| **Stability, applied to every arm including dense** | **QK-norm** (RMSNorm on per-head q, k; OLMo 2, 2501.00656); **z-loss** 1e-4 on logits (PaLM, 2204.02311; OLMo 2); grad-clip 1.0; LR warmup |

Applying these to the dense baseline too keeps the comparison about looping, not about
extra stabilisers.

### 5.2 Arms

| Arm | Layout | Unique layers | Params (non-emb) | Eff. depth | FLOPs/tok vs A | Tokens @ 10 TPP | Steps @ 262K tok |
|---|---|---|---|---|---|---|---|
| **A125** | 12 dense | 12 | 123.6M (84.9M) | 12 | 1.00× | 1.24B | ~4.7K |
| **B125** | P2 → [R8]×4 → C2 | 12 | 123.6M (84.9M) + 1.2M inj | 36 | 2.46× | 1.24B | ~4.7K |
| **O125** | [12]×4 | 12 | 123.6M (84.9M) + 1.2M inj | 48 | 3.19× | 1.24B | ~4.7K |
| **C125** | P2 → [R2]×4 → C2 | 6 | 81.1M (42.5M) + 1.2M inj | 12 | 1.00× | 0.81B | ~3.1K |

Notes on the table:
- **TPP** counts unique params including embeddings. The injection matrix adds 1.2M (~1%). Report it, but it is not used in the TPP calculation.
- **10 TPP is below Chinchilla-optimal (~20).** This matters less for looped models: Schwethelm finds compute-optimal looped models prefer *fewer* tokens per unique param than dense models.

### 5.3 Full looped recipe (B125 and O125 are identical except scope)

| # | Component | Spec | Source |
|---|---|---|---|
| R1 | **Scope** | B125: unique prelude (2) + shared core (8) + unique coda (2). O125: shared = all 12 layers, no prelude or coda | MoR Middle-Cycle; Ouro (whole model) |
| R2 | **Input injection** | At the start of every loop t ≥ 2: `s ← W_inj · [RMSNorm(s) ; RMSNorm(e)]`, with W_inj ∈ ℝ^{d×2d} initialised to [I‖0]. e = prelude output (B125) or token embedding (O125) | Schwethelm (linear [I‖0]); Huginn (concat + adapter); normalised e per Parcae |
| R3 | **State normalisation** | RMSNorm on the state entering each loop. Final `ln_f` before the LM head | *Closing the Loop*; MoEUT peri-LN |
| R4 | **Block norm** | Pre-norm (default). Sandwich is the Phase 1 ablation; the winner is applied to both arms | *Closing the Loop* vs. Huginn/Ouro |
| R5 | **Residual scaling** | Both residual branches of every *shared* block are multiplied by 1/r (r=4). Unique blocks are unscaled. Standard init std 0.02, out-proj 0.02/√(2·L_unique) | Wang 2606.18524 |
| R6 | **LR transfer** | Tune LR at r=1, then verify the optimum at r=4. O125 at r=1 is A125 plus one RMSNorm on the embedding, so A125's tuned LR is O125's starting point | Wang 2606.18524 |
| R7 | **Optimizer** | Muon for 2-D matrices (shared and unique), AdamW for embeddings and 1-D params. Muon orthogonalises the summed-over-loops gradient, so update size does not grow with r | McLeish 2511.07384; Muon (Jordan 2024; Liu et al. 2502.16982) |
| R8 | **Depth schedule** | Fixed r=4 for training, with full backprop through all loops | Schwethelm; Ouro; MoR |
| R9 | **Loss** | Next-token CE on the final loop, plus z-loss | Schwethelm; MoR |
| R10 | **Memory** | Activation checkpointing per loop. Same micro-batch as A125 | — |
| R11 | **DDP** | r is derived from `iter_num` (identical on all ranks), in case sampled depth is used later | Huginn (one depth per micro-batch) |
| R12 | **KV cache (eval/generation)** | Separate KV cache per (loop, layer) | MoR (KV sharing is a quality/memory trade-off) |
| R13 | **Fallbacks if unstable** (in order) | (a) Parcae diagonal injection (spectral radius < 1). (b) Lower core LR multiplier. (c) Larger batch (Ouro). (d) r=2 | Parcae; Ouro |
| R14 | **Not adopted** | Per-loop LoRA or step embeddings; Huginn's √d embedding scale; random initial state | *Closing the Loop* (no consistent gain from scratch); fixed-depth setting |

### 5.4 Forward pass

```python
# B125 (middle block).  For O125: prelude = coda = [], core = all 12 layers, e = embed(x).
e = prelude(embed(x))                       # 2 unique pre-norm Blocks (QK-norm)
s = e
for t in range(r):                          # r = 4, fixed
    if t > 0:
        s = W_inj @ cat(rms(s), rms(e))     # [I || 0] init   (R2)
    s = rms_state(s)                        # (R3)
    for blk in core:                        # shared Blocks
        s = s + (1/r) * blk.attn(blk.ln1(s))   # (R5)
        s = s + (1/r) * blk.mlp(blk.ln2(s))
h = coda(s)                                 # 2 unique Blocks
logits = lm_head(ln_f(h))                   # final norm (R3)
loss = CE(logits, y) + 1e-4 * logsumexp(logits)**2   # z-loss
```

---

## 6. Training setup (shared)

| Item | Value |
|---|---|
| **Data** | FineWeb-Edu, `karpathy/fineweb-edu-100b-shuffle` (Penedo et al. 2406.17557). ~23 shards at ~55M tok/shard (verify after download). Identical order and seed across arms; C125 reads a prefix. Last shard held out |
| **Tokens** | 10 TPP: 1.24B (A/B/O), 0.81B (C) |
| **Batch** | 262,144 tok/step (micro 16 × accum 16 × 1024; adjust micro/accum to fit memory, keeping tokens/step fixed) |
| **Schedule** | WSD: 5% linear warmup, constant LR, linear decay to 0 over the final 20% (Hu et al. 2404.06395; Hägele et al. 2405.18392) |
| **Optimizer** | Muon (momentum 0.95, NS steps 5) + AdamW (β = 0.9/0.95, wd 0.1). LRs from the Phase 1 sweep |
| **Precision** | bf16 autocast, `torch.compile`. For fixed r the loop unrolls; for sampled r, compile per block |
| **Seeds** | A125 and B125: 2 seeds at full length. Others: 1 seed |

---

## 7. Execution plan

### Phase 0: Implementation and tests (2–3 days)

**Code changes**

| File | Change |
|---|---|
| `models/looped_gpt.py` (new) | `LoopedGPT(GPT)`: prelude/core/coda `ModuleList`s of existing `Block`s; `W_inj`; residual multiplier; `forward(idx, targets, n_loops=None, return_per_loop=False)`; per-loop KV cache; effective-depth `estimate_mfu`; `generate(..., n_loops)` |
| `models/gpt.py` | Opt-in `Block` options `resid_mult`, `sandwich_norm`, `qk_norm`. Opt-in z-loss in `GPT.forward`. Defaults off, so prior experiments are unchanged |
| `utils/config.py` | New `loop_*` fields (prelude/core/coda, n_train, sampling, bptt, injection, resid_scale, core_lr_mult), plus `qk_norm`, `z_loss`, `sandwich_norm` |
| `experiments/looped/train.py` | Copy of the rq1 trainer. Adds: same-r-on-all-ranks; core param group; per-loop diagnostics; val loss at r ∈ {1,2,4,8} every `eval_interval` |
| `experiments/looped/eval_depth_sweep.py` | Full val pass + benchmarks at r ∈ {1,2,3,4,5,6,8} |
| `experiments/looped/probes.py` | Knowledge and reasoning probes (§8) |
| `experiments/looped/configs/` | `a125.yaml`, `b125.yaml`, `o125.yaml`, `c125.yaml`, and ablations. Configs differ only in `loop_*` fields |

**Unit tests (`experiments/looped/test_looped.py`)**
1. With injection off, state norm off, resid_mult = 1 and r = 1, O125 reproduces `GPT` logits exactly.
2. Param counts match §5.2.
3. KV-cache generation equals no-cache generation for every r.
4. Every param receives a gradient.
5. ≤1 recompile when r changes.

**Smoke test:** 300 steps of B125 and O125 on OWT. Pass criteria: no NaN; loss(r=4) < loss(r=1).

### Phase 1: Sweeps (125M, 200M-token short runs)

1. **Dense LR grid:** Muon LR ∈ {5e-3, 1e-2, 2e-2} × AdamW LR ∈ {3e-4, 1e-3} on A125. This is 6 runs. The repo's LR sweep ran on OWT, so the LR is re-tuned for FineWeb-Edu with QK-norm and z-loss.
2. **LR-transfer check:** B125 at r=1 with 3 LRs, and B125 at r=4 with the same 3 LRs. O125 at r=4 with 2 LRs. If the optimum shifts, sweep `loop_core_lr_mult` ∈ {1, 0.5}.
3. **Norm:** pre-norm vs. sandwich on B125.
4. **Injection:** linear-[I‖0], additive, Parcae-diagonal and none, on B125.

Winners of 3 and 4 are applied to **both** B125 and O125.

**Exit criteria:** no loss spikes; loss falls monotonically for r = 1→4; seed noise σ estimated.

### Phase 2: Main runs (10 TPP)
A125 (×2 seeds), B125 (×2 seeds), O125, C125.

### Phase 3: Evaluation (§8)

### Phase 4: Ablations (priority order, budget permitting)
1. **Sampled depth.** Poisson-lognormal, mean 4, max 8, truncated backprop over the last 4 loops. Optional linear ramp of mean depth from 1→4 over the first 25% of training (McLeish curriculum). Tests whether extra loops help at test time.
2. **Per-loop deep supervision or exit gate.** Ouro-style: expected loss over exits + entropy term with a uniform prior, β ≥ 0.1 with warmup (*Closing the Loop*). Track the exit distribution directly.
3. **r = 2** for B125: a second point on the r-scaling curve, to fit φ on our setup.
4. **Full Ouro reproduction** of O125: no injection, sandwich norm, exit gate.

---

## 8. Evaluation protocol

All evaluations use the **final checkpoint, a full val pass, and identical code across arms**.
This repeats the lesson from the repo's CSA experiment, where the best eval-window loss was
misleading.

1. **LM quality.** Val loss and bits-per-byte on: held-out FineWeb-Edu, OWT val, WikiText-103, `code_val`, `math_val`.
2. **Zero-shot benchmarks.** HellaSwag, ARC-E, ARC-C, PIQA, Winogrande, LAMBADA. Expect values near the floor at 125M / 1.2B tokens, so treat them as secondary.
3. **Knowledge vs. reasoning probes.** All are **log-prob scored** (correct answer vs. distractors), so results stay graded even below generation-accuracy thresholds.
   - *Knowledge:* closed-book fact completion (e.g. capitals, dates, entity attributes from TriviaQA-style templates); LAMBADA.
   - *Reasoning* (no world knowledge needed; adapted from Saunshi's "reasoning primitives"):
     - multi-hop variable assignment (`a=3; b=a; c=b; c=?`), hop depth 1–8;
     - p-hop induction;
     - 2–4 digit addition;
     - bracket matching.

     Report accuracy vs. hop depth.
4. **Test-time depth sweep.** All of the above at r ∈ {1,2,3,4,5,6,8} for B125, O125 and C125.
5. **Latent diagnostics** (also logged during training):
   - logit-lens loss after each loop;
   - ‖s_t − s_{t−1}‖ / ‖s_t‖;
   - state RMS;
   - mean pairwise token cosine similarity (collapse detector, Huginn);
   - attention entropy per loop;
   - `W_inj` deviation from [I‖0].
6. **Efficiency.** Tokens/s, peak memory, MFU (effective-depth corrected), decode latency, KV memory.

**Key figures**
- Val loss vs. training FLOPs (A/B/O/C on one plot).
- Val loss vs. unique params.
- Probe accuracy vs. hop depth per arm.
- Loss vs. test-time r for B125 and O125.

---

## 9. Compute budget

Estimates:
- 3090 Ti times are scaled from the compiled 125M baseline's measured **46.6K tok/s** in the CSA experiment, assuming equal MFU.
- H100 times assume 40% MFU.
- Both are rough, ±30%.

| Item | Runs | 1× RTX 3090 Ti | H100-hours |
|---|---|---|---|
| A125 | 1.24B tok | ~7.5 h | ~0.7 |
| B125 | 1.24B tok | ~18 h | ~1.8 |
| O125 | 1.24B tok | ~24 h | ~2.4 |
| C125 | 0.81B tok | ~5 h | ~0.5 |
| Extra seeds (A125, B125) | 2 | ~26 h | ~2.5 |
| Phase 1 sweeps (200M tok each) | ~19 | ~45 h | ~4.5 |
| **Total (Phases 1–2)** | | **~125 h (≈ 5 days)** | **~12–13** |
| Phase 4 ablations | 3–4 | +~60–80 h | +~6–8 |

---

## 10. Success criteria

The experiment counts as a positive result for looping if all three hold:
1. B125 or O125 beats A125 by more than 2σ;
2. loss falls monotonically with r up to 4;
3. there was no unresolved instability.

The comparison of B125 with O125 (RQ2) settles which looping scope is better at this
scale.

---

## 11. Risks and mitigations

| Risk | Signal | Mitigation |
|---|---|---|
| Hidden-state collapse | Token cosine similarity → 1 (Huginn) | Normalised injection; Parcae diagonal injection; lower LR |
| Model ignores recurrence | loss(r=1) ≈ loss(r=4) (Huginn pre-norm failure) | Switch to sandwich norm; verify `W_inj` moves off [I‖0] |
| Loss spikes / gradient oscillation | Grad-norm spikes (repo `StabilityMonitor`) | 1/r residual scaling, QK-norm, z-loss, warmup; then core LR ×0.5, larger batch (Ouro), r=2 |
| Extrapolation collapse past r=4 | Loss rises sharply for r > 4 | Expected for fixed-r training. Phase 4 sampled depth; STARS Jacobian regulariser (2605.26733) |
| Weak-baseline confound | A125 below published 125M FineWeb-Edu numbers | Phase 1 LR grid; same stabilisers on dense |
| Benchmarks at floor | Near-random accuracies | Rely on loss/BPB and log-prob probes |
| Small effects drowned by noise | Gap < 2σ | 2 seeds for A/B; full-pass evals |

---

## 12. Deliverables

1. `experiments/looped/` (model, trainer, configs, tests, eval scripts) merged to the repo.
2. A TensorBoard/CSV log for every run, plus `metrics.json`.
3. `experiments/looped/REPORT.md`: results, the figures in §8, hypothesis verdicts, and the block-vs-whole-model recommendation.

---

## 13. References

**Looped / recurrent-depth models**

| Paper | arXiv | Used for |
|---|---|---|
| Dehghani et al., *Universal Transformers* (ICLR 2019) | 1807.03819 | Origin of weight-shared depth recurrence |
| Lan et al., *ALBERT* | 1909.11942 | Cross-layer parameter sharing |
| Graves, *Adaptive Computation Time* | 1603.08983 | Adaptive halting |
| Banino et al., *PonderNet* | 2107.05407 | Adaptive halting |
| Giannou et al., *Looped Transformers as Programmable Computers* | 2301.13196 | Theory |
| Yang et al., *Looped Transformers are Better at Learning Learning Algorithms* | 2311.12424 | Input injection on algorithmic tasks† |
| Fan et al., *Looped Transformers for Length Generalization* | 2409.15647 | Algorithmic generalisation† |
| Csordás et al., *MoEUT* (NeurIPS 2024) | 2405.16039 | Peri-LN; cycle vs. sequence grouping |
| Bae et al., *Relaxed Recursive Transformers* | 2410.20672 | CYCLE sharing; per-loop LoRA (uptraining) |
| Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning* (Huginn) | 2502.05171 | Prelude/core/coda; concat injection; sandwich norm; failure modes |
| Saunshi et al., *Reasoning with Latent Thoughts* (ICLR 2025) | 2502.17416 | Reasoning vs. memorisation; iso-FLOP results; reasoning primitives |
| Bae et al., *Mixture-of-Recursions* | 2507.10524 | Middle-Cycle best; iso-FLOP recursive baselines; KV sharing |
| Zhu et al., *Scaling Latent Reasoning via Looped LMs* (Ouro) | 2510.25741 | Whole-model looping; r=4; exit gate; stability changes |
| Koishekenov et al., *Encode-Think-Decode* | 2510.07358 | Looping selected middle layers† |
| *Parallel Loop Transformer* | 2510.24824 | Inference-latency fixes† |
| McLeish et al., *Retrofitting recurrence* | 2511.07384 | Muon stability; depth curriculum |
| Prairie et al., *Parcae* | 2604.12946 | Stable diagonal injection; optimal depth vs. scale |
| Schwethelm et al., *How Much Is One Recurrence Worth?* | 2604.21106 | φ≈0.46 law; [I‖0] injection; compute-matched gap |
| STARS | 2605.26733 | Spectral-radius regulariser against extrapolation collapse† |
| Wang et al., *On the Residual Scaling of Looped Transformers* | 2606.18524 | 1/N residual scale; LR transfer across r |
| *What Makes Recurrence Effective* | 2609.36636 | Recurrence helps reasoning, hurts knowledge† |
| Marchenko et al., *Closing the Loop* | 2610.00673 | Norm placement; injection; exit-gate collapse |
| Huang et al., *Towards Looped Models Done Right* | 2610.06833 | OrthoInj; truncated-backprop window ≥ 4 |
| Wang et al., *HRM* | 2506.21734 | Deep supervision (puzzle domain; context only)† |
| Jolicoeur-Martineau, *TRM* | 2510.04871 | Deep supervision (puzzle domain; context only)† |

**Training and stability**

| Paper | arXiv | Used for |
|---|---|---|
| Hoffmann et al., *Chinchilla* | 2203.15556 | Tokens-per-param reference |
| Chowdhery et al., *PaLM* | 2204.02311 | z-loss |
| OLMo Team, *2 OLMo 2 Furious* | 2501.00656 | QK-norm + z-loss stability |
| Jordan et al., *Muon* (blog, 2024); Liu et al., *Muon is Scalable for LLM Training* | 2502.16982 | Optimizer |
| Hu et al., *MiniCPM* | 2404.06395 | WSD schedule |
| Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations* | 2405.18392 | WSD schedule; cooldown |
| Penedo et al., *The FineWeb Datasets* | 2406.17557 | Data |

**Industry context (unconfirmed)**
- *The Information*, 2026-09-01: GPT-6 Astra reportedly uses constrained recurrent depth. Single anonymous source; not confirmed by OpenAI.
- Overview: Raschka, *GPT-6 Astra, Looped Transformers, and Hidden Reasoning*.
