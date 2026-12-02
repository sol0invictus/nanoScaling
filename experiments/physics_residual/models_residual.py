"""
Residual-stream variants for the physics_residual study.

A single `ResidualGPT` model (subclass of models.gpt.GPT) whose residual
stream is parameterized by `config.residual_variant`:

  baseline        Standard Pre-LN residual: x = x + f(ln(x))
  layerscale      Per-channel learnable gain on each branch: x = x + g * f(ln(x))
                  (CaiT LayerScale, arXiv:2103.17239; init via config.ls_init)
  laurel          LAuReL RW+LR: x' = g_x*x + g_f*f(ln(x)) + B(A x), low-rank
                  learned residual, B zero-init (Menghani et al., arXiv:2411.07501)
  value_residual  ResFormer-style first-layer value residual: every layer mixes
                  its attention values with layer 0's values via a learnable
                  scalar (Zhou et al., arXiv:2410.17897)
  canon           Canon layers: causal depthwise conv (+residual) at positions
                  A (attn input), B (q/k/v), C (mlp input), D (mlp hidden)
                  (Physics of Language Models Part 4.1, Allen-Zhu 2025)
  hyper           Hyper-Connections with expansion rate n: the residual stream
                  becomes n parallel streams with learned (optionally dynamic)
                  width/depth mixing (Zhu et al., arXiv:2409.19606). Simplified
                  reimplementation, exactly equivalent to the baseline residual
                  at init (streams identical, dynamic weights zero-init).
  denseformer     Depth-Weighted Averaging after every block over all previous
                  block outputs + embedding, dilation 1 (Pagliardini et al.,
                  arXiv:2402.02622). Weights one-hot init => baseline at init.

Design constraints:
  - Pre-LN only (norm_position='pre' is asserted).
  - Training-only forward: no KV cache, no external attn_mask. Use
    model.generate(..., use_kv_cache=False) for sampling.
  - All variants are exactly or near-exactly baseline-equivalent at init
    (canon is the exception: its convs are small-random-init inside a
    residual, so it starts as a mild perturbation of the identity).
  - configure_optimizers is overridden so that Muon only receives "real"
    weight matrices (2D, min dim >= 16, not embeddings); variant bookkeeping
    params (gains, mixers, convs, low-rank adapters below the size cutoff)
    go to AdamW.
"""

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_here))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from models.gpt import (GPT, CausalSelfAttention, MLP, SwiGLUMLP,
                        build_norm, apply_rope)

VARIANTS = ('baseline', 'layerscale', 'laurel', 'value_residual',
            'canon', 'hyper', 'denseformer')


# ---------------------------------------------------------------------------
# Variant building blocks
# ---------------------------------------------------------------------------

class CanonConv(nn.Module):
    """Causal depthwise conv with residual: x + dwconv(x). Kernel k (default 4).

    Small normal init (std 0.02) keeps it a mild perturbation of the identity
    at init; the residual guarantees gradient flow.
    """

    def __init__(self, dim: int, kernel: int = 4):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel, groups=dim,
                              padding=kernel - 1, bias=False)

    def forward(self, x):
        # x: (B, T, C)
        y = self.conv(x.transpose(1, 2))[..., :x.size(1)].transpose(1, 2)
        return x + y

    def reset_variant_parameters(self):
        nn.init.normal_(self.conv.weight, mean=0.0, std=0.02)


class LaurelResidual(nn.Module):
    """LAuReL (RW + LR): out = g_x * x + g_f * fx + B(A x).

    g_x, g_f init 1; B zero-init, so this is exactly the plain residual at init.
    """

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.g_x = nn.Parameter(torch.ones(()))
        self.g_f = nn.Parameter(torch.ones(()))
        self.A = nn.Linear(dim, rank, bias=False)
        self.B = nn.Linear(rank, dim, bias=False)

    def forward(self, x, fx):
        return self.g_x * x + self.g_f * fx + self.B(self.A(x))

    def reset_variant_parameters(self):
        nn.init.zeros_(self.B.weight)


class HyperConnection(nn.Module):
    """One hyper-connection (per sub-layer), expansion rate n.

    Streams tensor H: (B, T, n, C).
      width(H)    -> module input h = sum_i alpha_i H_i            (B, T, C)
      depth(H, y) -> H' = A_r H + beta (x) y                        (B, T, n, C)

    Static init: alpha = one-hot(layer_id % n), A_r = I, beta = 1. Combined
    with identical initial streams this is exactly the standard residual.
    Dynamic mode adds per-token tanh-gated corrections computed from the
    RMS-normed streams; all dynamic projections are zero-init.

    Simplified reimplementation of arXiv:2409.19606 (verify against the
    official repo before headline runs — see RESEARCH_PLAN.md).
    """

    def __init__(self, dim: int, n: int, layer_id: int, dynamic: bool = True):
        super().__init__()
        self.n = n
        self.dynamic = dynamic
        self._layer_id = layer_id
        self.static_alpha = nn.Parameter(
            F.one_hot(torch.tensor(layer_id % n), n).float())
        self.static_Ar = nn.Parameter(torch.eye(n))
        self.static_beta = nn.Parameter(torch.ones(n))
        if dynamic:
            self.alpha_fn = nn.Linear(dim, 1, bias=False)
            self.beta_fn = nn.Linear(dim, 1, bias=False)
            self.Ar_fn = nn.Linear(dim, n, bias=False)
        self._Hn = None

    def reset_variant_parameters(self):
        with torch.no_grad():
            self.static_alpha.copy_(
                F.one_hot(torch.tensor(self._layer_id % self.n), self.n).float())
            self.static_Ar.copy_(torch.eye(self.n))
            self.static_beta.fill_(1.0)
        if self.dynamic:
            nn.init.zeros_(self.alpha_fn.weight)
            nn.init.zeros_(self.beta_fn.weight)
            nn.init.zeros_(self.Ar_fn.weight)

    @staticmethod
    def _norm(H, eps: float = 1e-6):
        return H * torch.rsqrt(H.pow(2).mean(-1, keepdim=True) + eps)

    def width(self, H):
        # H: (B, T, n, C) -> (B, T, C)
        alpha = self.static_alpha  # (n,)
        if self.dynamic:
            Hn = self._norm(H.float()).type_as(H)
            self._Hn = Hn
            alpha = alpha + torch.tanh(self.alpha_fn(Hn)).squeeze(-1)  # (B,T,n)
            return (alpha.unsqueeze(-1) * H).sum(dim=2)
        return (alpha.view(1, 1, -1, 1) * H).sum(dim=2)

    def depth(self, H, y):
        # H: (B, T, n, C); y: (B, T, C) module output -> new streams (B, T, n, C)
        if self.dynamic:
            Hn = self._Hn if self._Hn is not None else self._norm(H.float()).type_as(H)
            self._Hn = None
            # (B,T,n_src,n_dst) -> (B,T,n_dst,n_src) so A[i,j] maps stream j -> i
            dyn_Ar = torch.tanh(self.Ar_fn(Hn)).transpose(-1, -2)
            Ar = self.static_Ar.view(1, 1, self.n, self.n) + dyn_Ar
            beta = self.static_beta + torch.tanh(self.beta_fn(Hn)).squeeze(-1)
            H_res = torch.einsum('btij,btjc->btic', Ar, H)
            return H_res + beta.unsqueeze(-1) * y.unsqueeze(2)
        H_res = torch.einsum('ij,btjc->btic', self.static_Ar, H)
        return H_res + self.static_beta.view(1, 1, -1, 1) * y.unsqueeze(2)


class ResidualAttention(CausalSelfAttention):
    """CausalSelfAttention with optional canon-B convs on q/k/v and optional
    ResFormer value residual. Training-only (no KV cache path)."""

    def __init__(self, config, use_canon_b: bool = False,
                 use_value_residual: bool = False, layer_idx: int = 0):
        super().__init__(config)
        self.use_canon_b = use_canon_b
        self.use_value_residual = use_value_residual
        if use_canon_b:
            k = getattr(config, 'canon_kernel', 4)
            self.canon_q = CanonConv(config.n_embd, k)
            self.canon_k = CanonConv(config.n_embd, k)
            self.canon_v = CanonConv(config.n_embd, k)
        if use_value_residual and layer_idx > 0:
            # v <- lam * v + (1 - lam) * v1 ; scalar per layer, init 0.5.
            # Layer 0 always receives v1=None (it's the source of v1, not a
            # consumer), so it never touches vr_lambda -- skip creating it
            # there or DDP flags it as an unused parameter.
            self.vr_lambda = nn.Parameter(torch.tensor(0.5))

    def forward(self, x, v1=None):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        if self.use_canon_b:
            q, k, v = self.canon_q(q), self.canon_k(k), self.canon_v(v)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        if self.use_rope:
            cos, sin = self.rope(x, T)
            q, k = apply_rope(q, k, cos, sin)
        if self.use_value_residual:
            if v1 is None:
                v1 = v
            else:
                v = self.vr_lambda * v + (1.0 - self.vr_lambda) * v1
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0,
            is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y)), v1


class CanonSwiGLU(SwiGLUMLP):
    """SwiGLU MLP with a canon-D conv on the gated hidden activations."""

    def __init__(self, config):
        super().__init__(config)
        self.canon_d = CanonConv(self.c_proj.in_features,
                                 getattr(config, 'canon_kernel', 4))

    def forward(self, x):
        hidden = F.silu(self.w1(x)) * self.w2(x)
        hidden = self.canon_d(hidden)
        return self.dropout(self.c_proj(hidden))


class CanonMLP(MLP):
    """GELU MLP with a canon-D conv on the hidden activations."""

    def __init__(self, config):
        super().__init__(config)
        self.canon_d = CanonConv(4 * config.n_embd,
                                 getattr(config, 'canon_kernel', 4))

    def forward(self, x):
        h = self.gelu(self.c_fc(x))
        h = self.canon_d(h)
        return self.dropout(self.c_proj(h))


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """Pre-LN transformer block with a variant-parameterized residual stream.

    forward(x, v1) -> (x, v1): v1 threads the first layer's attention values
    through the stack for the value_residual variant (None otherwise).
    For 'hyper', x is the streams tensor (B, T, n, C).
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.variant = config.residual_variant
        C = config.n_embd
        self.ln_1 = build_norm(config)
        self.ln_2 = build_norm(config)

        canon_pos = ''
        if self.variant == 'canon':
            canon_pos = getattr(config, 'canon_positions', 'abcd').lower()
        kernel = getattr(config, 'canon_kernel', 4)
        self.canon_a = CanonConv(C, kernel) if 'a' in canon_pos else None
        self.canon_c = CanonConv(C, kernel) if 'c' in canon_pos else None

        self.attn = ResidualAttention(
            config,
            use_canon_b=('b' in canon_pos),
            use_value_residual=(self.variant == 'value_residual'),
            layer_idx=layer_idx)

        if getattr(config, 'use_swiglu', False):
            self.mlp = CanonSwiGLU(config) if 'd' in canon_pos else SwiGLUMLP(config)
        else:
            self.mlp = CanonMLP(config) if 'd' in canon_pos else MLP(config)

        if self.variant == 'layerscale':
            init = float(getattr(config, 'ls_init', 0.1))
            self.ls_attn = nn.Parameter(torch.full((C,), init))
            self.ls_mlp = nn.Parameter(torch.full((C,), init))
        elif self.variant == 'laurel':
            rank = int(getattr(config, 'laurel_rank', 32))
            self.laurel_attn = LaurelResidual(C, rank)
            self.laurel_mlp = LaurelResidual(C, rank)
        elif self.variant == 'hyper':
            n = int(getattr(config, 'hc_expand_rate', 4))
            dyn = bool(getattr(config, 'hc_dynamic', True))
            self.hc_attn = HyperConnection(C, n, 2 * layer_idx, dyn)
            self.hc_mlp = HyperConnection(C, n, 2 * layer_idx + 1, dyn)

    def _combine(self, x, fx, which: str):
        if self.variant == 'layerscale':
            gain = self.ls_attn if which == 'attn' else self.ls_mlp
            return x + gain * fx
        if self.variant == 'laurel':
            laurel = self.laurel_attn if which == 'attn' else self.laurel_mlp
            return laurel(x, fx)
        return x + fx

    def forward(self, x, v1=None):
        if self.variant == 'hyper':
            h = self.ln_1(self.hc_attn.width(x))
            fx, v1 = self.attn(h, v1=v1)
            x = self.hc_attn.depth(x, fx)
            h = self.ln_2(self.hc_mlp.width(x))
            fx = self.mlp(h)
            x = self.hc_mlp.depth(x, fx)
            return x, v1

        h = self.ln_1(x)
        if self.canon_a is not None:
            h = self.canon_a(h)
        fx, v1 = self.attn(h, v1=v1)
        x = self._combine(x, fx, 'attn')

        h = self.ln_2(x)
        if self.canon_c is not None:
            h = self.canon_c(h)
        fx = self.mlp(h)
        x = self._combine(x, fx, 'mlp')
        return x, v1


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ResidualGPT(GPT):
    """GPT with a variant-parameterized residual stream (see module docstring)."""

    def __init__(self, config):
        variant = getattr(config, 'residual_variant', 'baseline')
        assert variant in VARIANTS, f"unknown residual_variant '{variant}'"
        assert getattr(config, 'norm_position', 'pre') == 'pre', \
            "physics_residual study is Pre-LN only"
        super().__init__(config)
        self.variant = variant

        # Replace the baseline blocks with variant blocks; GPT.__init__ already
        # ran its init pass, so the fresh modules must be re-initialized here.
        self.transformer.h = nn.ModuleList(
            [ResidualBlock(config, i) for i in range(config.n_layer)])

        if variant == 'denseformer':
            # DWA weights after block i over [emb, out_0, ..., out_i];
            # one-hot on the current output => baseline at init.
            ws = []
            for i in range(config.n_layer):
                w = torch.zeros(i + 2)
                w[-1] = 1.0
                ws.append(nn.Parameter(w))
            self.dwa_weights = nn.ParameterList(ws)

        self.transformer.h.apply(self._init_weights)
        if getattr(config, 'norm_free_scaled_init', False):
            resid_std = 0.02 / math.sqrt(config.n_layer)
        else:
            resid_std = 0.02 / math.sqrt(2 * config.n_layer)
        for pn, p in self.transformer.h.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=resid_std)
        for m in self.modules():
            if hasattr(m, 'reset_variant_parameters'):
                m.reset_variant_parameters()

        print(f"ResidualGPT variant={variant}: "
              f"{self.get_num_params() / 1e6:.2f}M params")

    def forward(self, idx, targets=None, attn_mask=None, kv_cache=None):
        assert kv_cache is None, \
            "ResidualGPT is training-only; use generate(use_kv_cache=False)"
        assert attn_mask is None, "ResidualGPT does not support attn_mask"
        b, t = idx.size()
        assert t <= self.config.block_size

        tok_emb = self.transformer.wte(idx)
        if self.transformer.wpe is not None:
            pos = torch.arange(t, dtype=torch.long, device=idx.device)
            x = self.transformer.drop(tok_emb + self.transformer.wpe(pos))
        else:
            x = self.transformer.drop(tok_emb)

        if self.variant == 'hyper':
            n = int(getattr(self.config, 'hc_expand_rate', 4))
            x = x.unsqueeze(2).expand(-1, -1, n, -1)

        states = [x] if self.variant == 'denseformer' else None
        v1 = None
        for i, block in enumerate(self.transformer.h):
            x, v1 = block(x, v1=v1)
            if states is not None:
                states.append(x)
                w = self.dwa_weights[i].to(x.dtype)
                x = torch.einsum('l,lbtc->btc', w, torch.stack(states, dim=0))

        if self.variant == 'hyper':
            # Mean over streams; ln_f (RMS/LayerNorm) absorbs the 1/n scale.
            x = x.mean(dim=2)

        x = self.transformer.ln_f(x)
        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss, None

    # -- optimizer routing ---------------------------------------------------

    @staticmethod
    def _is_muon_param(name: str, p: torch.Tensor) -> bool:
        """Real weight matrices go to Muon/Scion; variant bookkeeping params
        (gains, scalar mixers, convs, tiny projections) go to AdamW."""
        if p.dim() != 2:
            return False
        if 'wte' in name or 'wpe' in name:
            return False
        if min(p.shape) < 16:  # HC mixers/dyn fns, other near-scalar matrices
            return False
        return True

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        import inspect
        optimizer_name = getattr(self.config, 'optimizer', 'adamw').lower()
        if optimizer_name == 'adamw':
            return super().configure_optimizers(
                weight_decay, learning_rate, betas, device_type)

        assert optimizer_name in ('muon', 'scion'), \
            f"Unknown optimizer: {optimizer_name}"
        special_params, adamw_params = [], []
        seen = set()
        for n_, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (special_params if self._is_muon_param(n_, p)
             else adamw_params).append(p)
        print(f"{optimizer_name.capitalize()} params: {len(special_params)} tensors, "
              f"{sum(p.numel() for p in special_params):,} parameters")
        print(f"AdamW params: {len(adamw_params)} tensors, "
              f"{sum(p.numel() for p in adamw_params):,} parameters")

        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        extra = dict(fused=True) if (fused_available and device_type == 'cuda') else {}
        opt_adamw = torch.optim.AdamW(adamw_params, lr=learning_rate, betas=betas,
                                      weight_decay=weight_decay, **extra)
        if optimizer_name == 'muon':
            from optimizers.muon import Muon
            opt_special = Muon(
                special_params,
                lr=getattr(self.config, 'muon_lr', 0.02),
                momentum=getattr(self.config, 'muon_momentum', 0.95),
                ns_steps=getattr(self.config, 'muon_ns_steps', 5),
                weight_decay=getattr(self.config, 'muon_weight_decay', 0.0))
        else:
            from optimizers.scion import Scion
            opt_special = Scion(
                special_params, lr=learning_rate,
                momentum=getattr(self.config, 'scion_momentum', 1.0),
                norm=getattr(self.config, 'scion_norm', 'Auto'),
                scale=getattr(self.config, 'scion_scale', 1.0),
                unconstrained=getattr(self.config, 'scion_unconstrained', False))

        class CombinedOptimizer:
            def __init__(self, optimizers):
                self.optimizers = optimizers
                self.param_groups = []
                for opt in optimizers:
                    self.param_groups.extend(opt.param_groups)

            def step(self):
                for opt in self.optimizers:
                    opt.step()

            def zero_grad(self, set_to_none=True):
                for opt in self.optimizers:
                    opt.zero_grad(set_to_none=set_to_none)

            def state_dict(self):
                return [opt.state_dict() for opt in self.optimizers]

            def load_state_dict(self, state_dicts):
                for opt, sd in zip(self.optimizers, state_dicts):
                    opt.load_state_dict(sd)

        return CombinedOptimizer([opt_special, opt_adamw])
