"""
LoopedGPT: prelude -> [shared core] x r -> coda, built from nanoScaling parts.

Subclass of models.gpt.GPT (embeddings, tied head, init, sampling helpers are
inherited). The block stack is replaced by three ModuleLists:

    prelude  P unique blocks            (token embedding -> e)
    core     C shared blocks, run r times with input injection
    coda     Q unique blocks            (-> ln_f -> lm_head)

Dense baseline  : prelude=0, core=n_layer, coda=0, r=1   (== GPT when qk_norm,
                  z_loss, state_norm are off -- see test_looped.py)
Middle-block    : P=2, C=8, Q=2, r=4          (B125)
Whole model     : P=0, C=12, Q=0, r=4         (O125; e = token embedding)
Iso-FLOP        : P=2, C=2, Q=2, r=4          (C125)

Recipe (proposal §5.3): input injection (linear [I||0] / additive / Parcae
diagonal / none), RMSNorm on the state entering each loop, 1/r scaling of the
shared blocks' residual branches, optional sandwich norm, QK-norm, z-loss,
activation checkpointing per loop, truncated BPTT, separate KV cache per
(loop, layer).

KV cache layout (flat list, matches forward order):
    [prelude_0..P-1] + [core(t=0)_0..C-1, core(t=1)_0.., ...] + [coda_0..Q-1]
"""

import math
import os
import sys
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_here = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_here))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from models.gpt import (GPT, CausalSelfAttention, MLP, SwiGLUMLP, RMSNorm,
                        RotaryEmbedding, build_norm, apply_rope)

INJECTIONS = ('linear', 'additive', 'diag', 'none')


class FP32RotaryEmbedding(RotaryEmbedding):
    """RotaryEmbedding whose cos/sin table is always built in fp32.

    The base class builds its lazy cache with an einsum, which torch.autocast
    runs in bf16: integer positions > 256 are then rounded (cos error up to ~2 at
    position ~1000). A compiled run happens to build the table at full precision
    while an eager eval under autocast does not, so the same weights score ~0.3
    nats worse in eval_depth_sweep/probes. Building outside autocast removes the
    train/eval mismatch.
    """

    def forward(self, x, seq_len):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return super().forward(x, seq_len)


# ---------------------------------------------------------------------------
# Block with opt-in QK-norm / residual multiplier / sandwich norm
# ---------------------------------------------------------------------------

class QKNormAttention(CausalSelfAttention):
    """CausalSelfAttention with optional RMSNorm on per-head q and k (OLMo 2).

    Always uses PyTorch SDPA; supports attn_mask, KV cache and RoPE offsets.
    """

    def __init__(self, config, qk_norm: bool = True):
        super().__init__(config)
        self.head_dim = config.n_embd // config.n_head
        self.qk_norm = qk_norm
        if self.use_rope:
            self.rope = FP32RotaryEmbedding(self.head_dim)
        if qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def _qkv(self, x, position_offset=0):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.use_rope:
            cos, sin = self.rope(x, position_offset + T)
            cos = cos[:, :, position_offset:position_offset + T, :]
            sin = sin[:, :, position_offset:position_offset + T, :]
            q, k = apply_rope(q, k, cos, sin)
        return q, k, v

    def forward(self, x, attn_mask=None, kv_cache=None, position_offset=0):
        B, T, C = x.size()
        q, k, v = self._qkv(x, position_offset)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_kv = (k, v)     # full (past + current) cache
        if kv_cache is not None:
            if attn_mask is None and T > 1:
                # chunked prefill on top of a cache: causal w.r.t. offset
                S = k.size(2)
                m = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=m, is_causal=False)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=attn_mask is None)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), new_kv

    @torch.no_grad()
    def attn_entropy(self, x, n_queries: int = 128):
        """Mean attention entropy (nats) over heads for the last n_queries
        positions of the first sequence in x (diagnostic only)."""
        q, k, _ = self._qkv(x[:1])
        T = q.size(2)
        nq = min(n_queries, T)
        qs = q[:, :, -nq:].float()
        att = (qs @ k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        qpos = torch.arange(T - nq, T, device=x.device)[:, None]
        mask = torch.arange(T, device=x.device)[None, :] <= qpos
        att = att.masked_fill(~mask, float('-inf')).softmax(-1)
        ent = -(att * torch.log(att.clamp_min(1e-12))).sum(-1)
        return ent.mean().item()


class LoopBlock(nn.Module):
    """Pre-LN block: x += m*attn(ln1(x)); x += m*mlp(ln2(x)).

    m = resid_mult (1/r for shared blocks, 1 otherwise). With sandwich_norm each
    branch output is RMS-normalised before being added.
    """

    def __init__(self, config, resid_mult: float = 1.0):
        super().__init__()
        assert getattr(config, 'norm_position', 'pre') == 'pre', "looped study is Pre-LN only"
        self.resid_mult = float(resid_mult)
        self.ln_1 = build_norm(config)
        self.ln_2 = build_norm(config)
        self.attn = QKNormAttention(config, qk_norm=getattr(config, 'qk_norm', True))
        self.mlp = SwiGLUMLP(config) if getattr(config, 'use_swiglu', False) else MLP(config)
        self.sandwich = bool(getattr(config, 'sandwich_norm', False))
        if self.sandwich:
            self.post_ln_1 = build_norm(config)
            self.post_ln_2 = build_norm(config)

    def forward(self, x, attn_mask=None, kv_cache=None, position_offset=0):
        a, new_kv = self.attn(self.ln_1(x), attn_mask=attn_mask,
                              kv_cache=kv_cache, position_offset=position_offset)
        if self.sandwich:
            a = self.post_ln_1(a)
        x = x + self.resid_mult * a
        m = self.mlp(self.ln_2(x))
        if self.sandwich:
            m = self.post_ln_2(m)
        x = x + self.resid_mult * m
        return x, new_kv


# ---------------------------------------------------------------------------
# Muon with the reference shape scaling
# ---------------------------------------------------------------------------

def _make_shape_scaled_muon():
    from optimizers.muon import Muon, zeropower_via_newtonschulz5

    class ShapeScaledMuon(Muon):
        """optimizers.muon.Muon + the reference implementation's
        `update *= max(1, rows/cols) ** 0.5` (KellerJordan/Muon, muon_update),
        so lr=0.02 means the same thing as in the reference.  The repo Muon
        omits this factor (tall matrices -- fused QKV, SwiGLU in -- would get a
        1.6-1.7x smaller step)."""

        @torch.no_grad()
        def step(self):
            for group in self.param_groups:
                lr, mom = group['lr'], group['momentum']
                for p in group['params']:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if 'momentum_buffer' not in st:
                        st['momentum_buffer'] = torch.zeros_like(p.grad)
                    buf = st['momentum_buffer']
                    buf.mul_(mom).add_(p.grad)
                    g = p.grad.add(buf, alpha=mom) if group['nesterov'] else buf
                    if g.ndim == 2:
                        g = zeropower_via_newtonschulz5(g, steps=group['ns_steps'])
                        g = g * max(1.0, g.size(0) / g.size(1)) ** 0.5
                    if group['weight_decay'] != 0.0:
                        p.data.mul_(1.0 - lr * group['weight_decay'])
                    p.data.add_(g.to(p.dtype), alpha=-lr)

    return ShapeScaledMuon


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LoopedGPT(GPT):

    def __init__(self, config):
        P, C, Q = config.resolve_layout()
        inj = getattr(config, 'loop_injection', 'linear')
        assert inj in INJECTIONS, f"unknown loop_injection '{inj}'"
        assert getattr(config, 'norm_position', 'pre') == 'pre'
        assert not getattr(config, 'use_moe', False) and not getattr(config, 'use_csa', False) \
            and not getattr(config, 'use_hybrid', False), "LoopedGPT supports dense attention/MLP only"

        super().__init__(config)       # builds (and we discard) a plain block stack
        del self.transformer['h']

        self.n_prelude, self.n_core, self.n_coda = P, C, Q
        self.n_train = int(getattr(config, 'loop_n_train', 1))
        self.injection = inj
        self.use_state_norm = bool(getattr(config, 'loop_state_norm', True))
        self.use_checkpoint = bool(getattr(config, 'loop_checkpoint', True))
        self.bptt = int(getattr(config, 'loop_bptt', 0))
        self.z_loss = float(getattr(config, 'z_loss', 0.0))
        self.eval_loops = self.n_train   # default r at inference / eval
        d = config.n_embd

        core_mult = 1.0 / self.n_train if (getattr(config, 'loop_resid_scale', True)
                                            and self.n_train > 1) else 1.0
        self.prelude = nn.ModuleList([LoopBlock(config, 1.0) for _ in range(P)])
        self.core = nn.ModuleList([LoopBlock(config, core_mult) for _ in range(C)])
        self.coda = nn.ModuleList([LoopBlock(config, 1.0) for _ in range(Q)])

        if self.use_state_norm:
            self.state_norm = RMSNorm(d)
        if inj == 'linear':
            self.inj_state_norm = RMSNorm(d)
            self.inj_input_norm = RMSNorm(d)
            self.w_inj = nn.Linear(2 * d, d, bias=False)
        elif inj == 'additive':
            self.inj_input_norm = RMSNorm(d)
            self.w_inj = nn.Linear(d, d, bias=False)
        elif inj == 'diag':
            self.inj_input_norm = RMSNorm(d)
            self.inj_a = nn.Parameter(torch.zeros(d))   # decay = exp(-softplus(a)) in (0,1)
            self.inj_b = nn.Parameter(torch.zeros(d))

        # re-run the standard init on the new modules, then injection-specific init
        for blocks in (self.prelude, self.core, self.coda):
            blocks.apply(self._init_weights)
        # same rule as GPT.__init__, with L = number of unique blocks
        if getattr(config, 'norm_free_scaled_init', False):
            resid_std = 0.02 / math.sqrt(config.n_layer)
        else:
            resid_std = 0.02 / math.sqrt(2 * config.n_layer)
        for blocks in (self.prelude, self.core, self.coda):
            for pn, p in blocks.named_parameters():
                if pn.endswith('c_proj.weight'):
                    nn.init.normal_(p, mean=0.0, std=resid_std)
        self._init_injection()

        n_total = self.get_num_params()
        print(f"LoopedGPT P={P} C={C} Q={Q} r={self.n_train} inj={inj}: "
              f"{n_total / 1e6:.2f}M params "
              f"(non-emb {(n_total - config.vocab_size * d) / 1e6:.2f}M), "
              f"eff. depth {self.effective_depth(self.n_train)}")

    # -- init / bookkeeping ----------------------------------------------------

    def _init_injection(self):
        if self.injection == 'linear':
            d = self.config.n_embd
            with torch.no_grad():
                self.w_inj.weight.zero_()
                self.w_inj.weight[:, :d].copy_(torch.eye(d))
        elif self.injection == 'additive':
            nn.init.zeros_(self.w_inj.weight)
        elif self.injection == 'diag':
            with torch.no_grad():
                self.inj_a.fill_(-2.0)  # softplus(-2)=0.127 -> decay ~0.88
                self.inj_b.zero_()

    def effective_depth(self, r=None):
        r = self.n_train if r is None else r
        return self.n_prelude + r * self.n_core + self.n_coda

    def injection_deviation(self):
        """Relative Frobenius distance of W_inj from its [I||0] init (0 if n/a)."""
        if self.injection != 'linear':
            return 0.0
        d = self.config.n_embd
        ref = torch.zeros_like(self.w_inj.weight)
        ref[:, :d] = torch.eye(d, device=ref.device, dtype=ref.dtype)
        return ((self.w_inj.weight - ref).norm() / ref.norm()).item()

    def compile_blocks(self, **kw):
        """Compile each block separately (r can change without recompiles)."""
        for blocks in (self.prelude, self.core, self.coda):
            for b in blocks:
                b.compile(**kw)

    def core_param_names(self):
        return [n for n, _ in self.named_parameters()
                if n.startswith('core.') or n.startswith('w_inj') or n.startswith('inj_')
                or n.startswith('state_norm')]

    # -- forward ----------------------------------------------------------------

    def _embed(self, idx, position_offset):
        t = idx.size(1)
        x = self.transformer.wte(idx)
        if self.transformer.wpe is not None:
            pos = torch.arange(position_offset, position_offset + t, device=idx.device)
            x = x + self.transformer.wpe(pos)
        return self.transformer.drop(x)

    def _inject(self, s, e):
        if self.injection == 'linear':
            return self.w_inj(torch.cat([self.inj_state_norm(s), self.inj_input_norm(e)], dim=-1))
        if self.injection == 'additive':
            return s + self.w_inj(self.inj_input_norm(e))
        if self.injection == 'diag':
            decay = torch.exp(-F.softplus(self.inj_a)).to(s.dtype)
            return decay * s + self.inj_b.to(s.dtype) * self.inj_input_norm(e)
        return s

    def _loop_iter(self, s, e, t, attn_mask, caches, position_offset):
        """One pass through the shared core. caches: list (len C) or None."""
        if t > 0:
            s = self._inject(s, e)
            # Norm only on re-entry: at t=0 the stream is the raw embedding (std
            # ~0.02); rescaling it to RMS 1 would drown the block branches at
            # init and make the tied head echo the input token (loss ~15).
            if self.use_state_norm:
                s = self.state_norm(s)
        new = []
        for i, blk in enumerate(self.core):
            s, kv = blk(s, attn_mask=attn_mask,
                        kv_cache=None if caches is None else caches[i],
                        position_offset=position_offset)
            new.append(kv)
        return s, new

    def _run(self, idx, attn_mask=None, kv_cache=None, n_loops=None, trace=None):
        """Core of forward(). Returns (h_before_ln_f, new_kv_flat).

        trace: optional list; receives the state after each loop (detached),
        used by diagnostics().
        """
        r = self.eval_loops if n_loops is None else int(n_loops)
        assert r >= 1
        P, C, Q = self.n_prelude, self.n_core, self.n_coda
        b, t = idx.size()
        pos_off = 0 if kv_cache is None else kv_cache[0][0].size(2)
        assert pos_off + t <= self.config.block_size, \
            f"sequence {pos_off + t} > block_size {self.config.block_size}"
        if kv_cache is not None:
            assert len(kv_cache) == P + r * C + Q, "KV cache built for a different n_loops"

        new_kv = []
        x = self._embed(idx, pos_off)
        for i, blk in enumerate(self.prelude):
            x, kv = blk(x, attn_mask=attn_mask,
                        kv_cache=None if kv_cache is None else kv_cache[i],
                        position_offset=pos_off)
            new_kv.append(kv)
        e = x
        s = e

        can_ckpt = self.use_checkpoint and self.training and kv_cache is None \
            and torch.is_grad_enabled()
        for it in range(r):
            caches = None if kv_cache is None else kv_cache[P + it * C: P + (it + 1) * C]
            frozen = self.training and self.bptt > 0 and it < r - self.bptt
            ctx = torch.no_grad() if frozen else nullcontext()
            with ctx:
                if can_ckpt and not frozen:
                    s, kvs = checkpoint(
                        lambda s_, e_, it_=it: self._loop_iter(s_, e_, it_, attn_mask, None, pos_off)[0],
                        s, e, use_reentrant=False), [None] * C
                else:
                    s, kvs = self._loop_iter(s, e, it, attn_mask, caches, pos_off)
            new_kv.extend(kvs)
            if trace is not None:
                trace.append(s.detach())

        h = s
        for j, blk in enumerate(self.coda):
            h, kv = blk(h, attn_mask=attn_mask,
                        kv_cache=None if kv_cache is None else kv_cache[P + r * C + j],
                        position_offset=pos_off)
            new_kv.append(kv)
        return h, new_kv

    def _lm_loss(self, logits, targets):
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1),
                               ignore_index=-1)
        if self.z_loss > 0:
            lg = logits.float()
            z = torch.logsumexp(lg, dim=-1)
            valid = (targets != -1).view(z.shape)
            loss = loss + self.z_loss * (z.pow(2) * valid).sum() / valid.sum().clamp_min(1)
        return loss

    def forward(self, idx, targets=None, attn_mask=None, kv_cache=None, n_loops=None):
        h, new_kv = self._run(idx, attn_mask, kv_cache, n_loops)
        h = self.transformer.ln_f(h)
        if targets is not None:
            logits = self.lm_head(h)
            return logits, self._lm_loss(logits, targets), new_kv
        return self.lm_head(h[:, [-1], :]), None, new_kv

    @torch.no_grad()
    def full_logits(self, idx, n_loops=None, attn_mask=None):
        """Logits at every position (B, T, V); eval helper for probes / BPB."""
        h, _ = self._run(idx, attn_mask, None, n_loops)
        return self.lm_head(self.transformer.ln_f(h))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None,
                 use_kv_cache=True, n_loops=None):
        prev = self.eval_loops
        if n_loops is not None:
            self.eval_loops = int(n_loops)
        try:
            return super().generate(idx, max_new_tokens, temperature, top_k, top_p, use_kv_cache)
        finally:
            self.eval_loops = prev

    # -- diagnostics ------------------------------------------------------------

    @torch.no_grad()
    def diagnostics(self, idx, targets, n_loops=None, max_seqs: int = 2):
        """Per-loop latent dynamics (proposal §8.5). Returns a list of dicts, one per loop:

          loss        logit-lens CE after loop t (through coda + ln_f + head)
          delta_ratio ||s_t - s_{t-1}|| / ||s_t||   (s_0 := injected input e)
          state_rms   RMS of the state after loop t
          token_cos   mean pairwise cosine similarity between token states (collapse)
          attn_ent    mean attention entropy of the first / last core layer at loop t
        """
        was_training = self.training
        self.eval()
        idx, targets = idx[:max_seqs], targets[:max_seqs]
        r = self.eval_loops if n_loops is None else int(n_loops)
        trace = []
        # e: recompute to get the loop-0 reference
        x = self._embed(idx, 0)
        for blk in self.prelude:
            x, _ = blk(x)
        e = x
        self._run(idx, n_loops=r, trace=trace)
        out = []
        prev = e
        for t, s in enumerate(trace):
            h = s
            for blk in self.coda:
                h, _ = blk(h)
            logits = self.lm_head(self.transformer.ln_f(h))
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1),
                                   ignore_index=-1).item()
            sf = s.float()
            delta = ((sf - prev.float()).norm(dim=-1) / sf.norm(dim=-1).clamp_min(1e-6)).mean().item()
            # token cosine: sample up to 256 positions of the first sequence
            sub = F.normalize(sf[0, :: max(1, sf.size(1) // 256)], dim=-1)
            cos = ((sub @ sub.T).sum() - sub.size(0)) / max(1, sub.size(0) * (sub.size(0) - 1))
            ent = []
            for blk in (self.core[0], self.core[-1]):
                ent.append(blk.attn.attn_entropy(blk.ln_1(sf.to(s.dtype))))
            out.append({'loop': t + 1, 'loss': loss, 'delta_ratio': delta,
                        'state_rms': sf.pow(2).mean().sqrt().item(),
                        'token_cos': cos.item(),
                        'attn_ent_first': ent[0], 'attn_ent_last': ent[1]})
            prev = s
        if was_training:
            self.train()
        return out

    # -- efficiency -------------------------------------------------------------

    def flops_per_token(self, n_loops=None):
        """Training FLOPs/token (PaLM appendix B) at effective depth: shared
        blocks and the injection matrix count once per loop."""
        r = self.n_train if n_loops is None else n_loops
        cfg = self.config
        core_params = sum(p.numel() for p in self.core.parameters())
        inj_params = self.w_inj.weight.numel() if hasattr(self, 'w_inj') else 0
        n_eff = self.get_num_params() + (r - 1) * (core_params + inj_params)
        H, Q_, T = cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        return 6 * n_eff + 12 * self.effective_depth(r) * H * Q_ * T

    def estimate_mfu(self, fwdbwd_per_iter, dt, n_loops=None):
        """MFU in units of A100 bf16 peak, using effective depth."""
        flops_per_iter = self.flops_per_token(n_loops) * self.config.block_size * fwdbwd_per_iter
        return flops_per_iter / dt / 312e12

    # -- optimizer routing ------------------------------------------------------

    @staticmethod
    def _is_muon_param(name, p):
        """2-D real weight matrices -> Muon; embeddings, norms, scalars and
        injection bookkeeping vectors -> AdamW. w_inj is a real matrix."""
        if p.dim() != 2 or 'wte' in name or 'wpe' in name:
            return False
        return min(p.shape) >= 16

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        import inspect
        name = getattr(self.config, 'optimizer', 'adamw').lower()
        core_mult = float(getattr(self.config, 'loop_core_lr_mult', 1.0))
        core_names = set(self.core_param_names())

        seen, groups = set(), {}
        for n_, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            special = name in ('muon', 'scion') and self._is_muon_param(n_, p)
            groups.setdefault((special, n_ in core_names), []).append(p)

        fused = 'fused' in inspect.signature(torch.optim.AdamW).parameters and device_type == 'cuda'
        extra = dict(fused=True) if fused else {}

        def adam_groups():
            gs = []
            for (special, core), ps in groups.items():
                if not special:
                    gs.append({'params': ps, 'lr': learning_rate * (core_mult if core else 1.0)})
            return gs

        opt_adam = torch.optim.AdamW(adam_groups(), lr=learning_rate, betas=betas,
                                     weight_decay=weight_decay, **extra)
        if name == 'adamw':
            return opt_adam

        assert name in ('muon', 'scion'), f"Unknown optimizer: {name}"
        base_lr = getattr(self.config, 'muon_lr', 0.02) if name == 'muon' else learning_rate
        sp_groups = [{'params': ps, 'lr': base_lr * (core_mult if core else 1.0)}
                     for (special, core), ps in groups.items() if special]
        n_sp = sum(p.numel() for g in sp_groups for p in g['params'])
        print(f"{name.capitalize()} params: {n_sp:,}; AdamW params: "
              f"{sum(p.numel() for g in opt_adam.param_groups for p in g['params']):,}; "
              f"core_lr_mult={core_mult}")
        if name == 'muon':
            if getattr(self.config, 'muon_shape_scale', True):
                Muon = _make_shape_scaled_muon()
            else:
                from optimizers.muon import Muon
            opt_sp = Muon(sp_groups, lr=base_lr,
                          momentum=getattr(self.config, 'muon_momentum', 0.95),
                          ns_steps=getattr(self.config, 'muon_ns_steps', 5),
                          weight_decay=getattr(self.config, 'muon_weight_decay', 0.0))
        else:
            from optimizers.scion import Scion
            opt_sp = Scion(sp_groups, lr=base_lr,
                           momentum=getattr(self.config, 'scion_momentum', 1.0),
                           norm=getattr(self.config, 'scion_norm', 'Auto'),
                           scale=getattr(self.config, 'scion_scale', 1.0),
                           unconstrained=getattr(self.config, 'scion_unconstrained', False))

        class CombinedOptimizer:
            def __init__(self, optimizers):
                self.optimizers = optimizers
                self.param_groups = [g for o in optimizers for g in o.param_groups]

            def step(self):
                for o in self.optimizers:
                    o.step()

            def zero_grad(self, set_to_none=True):
                for o in self.optimizers:
                    o.zero_grad(set_to_none=set_to_none)

            def state_dict(self):
                return [o.state_dict() for o in self.optimizers]

            def load_state_dict(self, sds):
                for o, sd in zip(self.optimizers, sds):
                    o.load_state_dict(sd)

        return CombinedOptimizer([opt_sp, opt_adam])
