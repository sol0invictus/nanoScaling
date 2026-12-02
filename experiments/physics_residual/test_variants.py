"""Smoke test for all residual-stream variants.

For each variant: builds a tiny model, runs forward + backward, checks the
loss is finite, checks variant-specific parameters receive gradients, checks
generation works, and checks Muon optimizer routing covers every parameter.

    python experiments/physics_residual/test_variants.py
"""

import os
import sys

import torch

_here = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_here))
for p in (_project_root, _here):
    if p not in sys.path:
        sys.path.insert(0, p)

from exp_config import PhysicsResidualConfig
from models_residual import ResidualGPT, VARIANTS

# param-name substrings that must exist and receive grads, per variant
VARIANT_PARAM_MARKERS = {
    'baseline': [],
    'layerscale': ['ls_attn', 'ls_mlp'],
    'laurel': ['laurel_attn.A', 'laurel_attn.B', 'laurel_attn.g_x'],
    'value_residual': ['vr_lambda'],
    'canon': ['canon_a', 'canon_q', 'canon_c', 'canon_d'],
    'hyper': ['hc_attn.static_alpha', 'hc_attn.static_Ar', 'hc_attn.alpha_fn'],
    'denseformer': ['dwa_weights'],
}


def make_config(variant):
    cfg = PhysicsResidualConfig()
    cfg.residual_variant = variant
    cfg.n_layer, cfg.n_head, cfg.n_embd = 4, 4, 128
    cfg.block_size = 64
    cfg.vocab_size = 512
    cfg.dropout = 0.0
    cfg.bias = False
    cfg.use_rmsnorm = cfg.use_rope = cfg.use_swiglu = True
    cfg.hc_expand_rate = 4
    cfg.laurel_rank = 8   # < 16 on purpose: must route to AdamW under muon
    return cfg


def run_one(variant, device):
    torch.manual_seed(1337)
    cfg = make_config(variant)
    model = ResidualGPT(cfg).to(device)

    idx = torch.randint(0, cfg.vocab_size, (2, cfg.block_size), device=device)
    targets = torch.randint(0, cfg.vocab_size, (2, cfg.block_size), device=device)

    logits, loss, _ = model(idx, targets)
    assert logits.shape == (2, cfg.block_size, cfg.vocab_size)
    assert torch.isfinite(loss), f"{variant}: non-finite loss {loss}"
    loss.backward()

    # variant params exist and get gradients
    for marker in VARIANT_PARAM_MARKERS[variant]:
        hits = [(n, p) for n, p in model.named_parameters() if marker in n]
        assert hits, f"{variant}: no parameter matching '{marker}'"
        # layer 0's vr_lambda is legitimately grad-less (no v1 to mix), so
        # require a grad on at least one matching param, not all of them
        assert any(p.grad is not None for _, p in hits), \
            f"{variant}: no grad on any param matching '{marker}'"

    # every param that requires grad gets one (checks nothing is dead)
    dead = [n for n, p in model.named_parameters()
            if p.requires_grad and p.grad is None]
    # first layer's vr_lambda is legitimately unused (it has no v1 to mix)
    dead = [n for n in dead if 'h.0.attn.vr_lambda' not in n]
    assert not dead, f"{variant}: params without grad: {dead}"

    # muon routing covers every parameter exactly once
    model.zero_grad(set_to_none=True)
    cfg.optimizer = 'muon'
    opt = model.configure_optimizers(0.1, 3e-4, (0.9, 0.95), 'cpu')
    in_groups = sum(p.numel() for g in opt.param_groups for p in g['params'])
    unique = {id(p): p.numel() for p in model.parameters() if p.requires_grad}
    assert in_groups == sum(unique.values()), \
        f"{variant}: optimizer covers {in_groups} params, model has {sum(unique.values())}"

    # generation (no kv cache)
    model.eval()
    out = model.generate(idx[:, :8], max_new_tokens=4, use_kv_cache=False)
    assert out.shape == (2, 12)

    n_params = model.get_num_params()
    print(f"  OK  {variant:<16} {n_params/1e6:.3f}M params, loss {loss.item():.3f}")
    return n_params


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device}\n")
    counts = {}
    for variant in VARIANTS:
        counts[variant] = run_one(variant, device)
    base = counts['baseline']
    print("\nparameter overhead vs baseline:")
    for v, c in counts.items():
        print(f"  {v:<16} {c:>10,}  ({100.0 * (c - base) / base:+.3f}%)")
    print("\nall variants passed.")


if __name__ == '__main__':
    main()
