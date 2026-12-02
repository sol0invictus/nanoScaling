"""Unit tests for LoopedGPT (proposal §7 Phase 0). CPU-friendly (tiny model).

    python experiments/loop/test_looped.py            # all tests
    python experiments/loop/test_looped.py --full     # + 125M param-count check
"""
import os
import sys
import copy

import torch

_here = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(os.path.dirname(_here)), _here):
    if p not in sys.path:
        sys.path.insert(0, p)

from loop_config import LoopConfig
from looped_gpt import LoopedGPT
from models.gpt import GPT, GPTConfig


def tiny(**kw):
    base = dict(n_layer=4, n_head=4, n_embd=64, block_size=32, bias=False,
                use_rmsnorm=True, use_rope=True, use_swiglu=True, multiple_of=16,
                loop_prelude=1, loop_core=2, loop_coda=1, loop_n_train=3, compile=False)
    base.update(kw)
    cfg = LoopConfig(**base)
    cfg.vocab_size = 128      # set by train.py at runtime, not a dataclass field
    return cfg


def batch(cfg, B=2, T=16):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, cfg.vocab_size, (B, T), generator=g)
    return x, torch.roll(x, -1, 1)


def test_matches_gpt():
    """r=1, no injection/state-norm/qk-norm/z-loss, resid_mult 1 == plain GPT."""
    cfg = tiny(loop_prelude=0, loop_core=4, loop_coda=0, loop_n_train=1, loop_injection='none',
               loop_state_norm=False, qk_norm=False, z_loss=0.0)
    torch.manual_seed(0)
    lm = LoopedGPT(cfg).eval()
    gcfg = GPTConfig(n_layer=4, n_head=4, n_embd=64, block_size=32, vocab_size=128, bias=False,
                     use_rmsnorm=True, use_rope=True, use_swiglu=True, multiple_of=16)
    g = GPT(gcfg).eval()
    # copy weights block-by-block (core.i <-> h.i)
    sd = {}
    for k, v in lm.state_dict().items():
        if k.startswith('core.'):
            _, i, rest = k.split('.', 2)
            k = f'transformer.h.{i}.{rest}'
        sd[k] = v
    missing, unexpected = g.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    x, y = batch(cfg)
    l1, loss1, _ = lm(x, y)
    l2, loss2, _ = g(x, y)
    assert torch.allclose(l1, l2, atol=1e-5), (l1 - l2).abs().max()
    assert torch.allclose(loss1, loss2, atol=1e-5)


def test_param_counts():
    cfg = tiny(n_layer=4, loop_prelude=1, loop_core=2, loop_coda=1)
    m = LoopedGPT(cfg)
    d = cfg.n_embd
    layer = sum(p.numel() for p in m.core[0].parameters())
    emb = cfg.vocab_size * d
    expected = emb + 4 * layer + d * 2 * d + 2 * d + d   # +w_inj, +state_norm & inj norms(d each), +ln_f
    # norms: state_norm, inj_state_norm, inj_input_norm, ln_f -> 4d
    expected = emb + 4 * layer + 2 * d * d + 4 * d
    assert m.get_num_params() == expected, (m.get_num_params(), expected)
    # depth bookkeeping
    assert m.effective_depth(3) == 1 + 3 * 2 + 1


def test_kv_cache_matches_full():
    cfg = tiny()
    torch.manual_seed(1)
    m = LoopedGPT(cfg).eval()
    x, _ = batch(cfg, B=1, T=12)
    for r in (1, 2, 3):
        full, _, _ = m(x, n_loops=r)                                  # last-position logits
        _, _, kv = m(x[:, :8], n_loops=r)
        for i in range(8, 12):
            step, _, kv = m(x[:, i:i + 1], kv_cache=kv, n_loops=r)
        assert torch.allclose(full, step, atol=1e-4), (r, (full - step).abs().max())
    out_a = m.generate(x[:, :4], 6, top_k=1, use_kv_cache=True, n_loops=3)
    out_b = m.generate(x[:, :4], 6, top_k=1, use_kv_cache=False, n_loops=3)
    assert torch.equal(out_a, out_b)


def test_all_params_get_grad():
    for inj in ('linear', 'additive', 'diag'):
        cfg = tiny(loop_injection=inj, sandwich_norm=(inj == 'linear'))
        m = LoopedGPT(cfg).train()
        # additive / diag start with zero injection weights; one SGD-free backward is enough
        x, y = batch(cfg)
        _, loss, _ = m(x, y)
        loss.backward()
        none = [n for n, p in m.named_parameters() if p.grad is None]
        assert not none, (inj, none)


def test_checkpoint_and_bptt_equivalence():
    cfg = tiny()
    torch.manual_seed(2)
    m1 = LoopedGPT(cfg).train()
    cfg2 = copy.deepcopy(cfg)
    cfg2.loop_checkpoint = False
    m2 = LoopedGPT(cfg2).train()
    m2.load_state_dict(m1.state_dict())
    x, y = batch(cfg)
    m1(x, y)[1].backward()
    m2(x, y)[1].backward()
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), n
    # truncated BPTT yields different (but finite) grads for the shared core
    m2.zero_grad()
    m2.bptt = 1
    m2(x, y)[1].backward()
    assert torch.isfinite(m2.core[0].mlp.c_proj.weight.grad).all()


def test_injection_init_is_identity():
    cfg = tiny()
    m = LoopedGPT(cfg)
    assert m.injection_deviation() == 0.0
    s = torch.randn(2, 5, cfg.n_embd)
    e = torch.randn(2, 5, cfg.n_embd)
    assert torch.allclose(m._inject(s, e), m.inj_state_norm(s), atol=1e-5)


def test_diagnostics_and_optimizer():
    cfg = tiny(optimizer='muon', loop_core_lr_mult=0.5)
    m = LoopedGPT(cfg)
    x, y = batch(cfg)
    diag = m.diagnostics(x, y, n_loops=3)
    assert len(diag) == 3 and all(k in diag[0] for k in ('loss', 'delta_ratio', 'token_cos'))
    opt = m.configure_optimizers(0.1, 1e-3, (0.9, 0.95), 'cpu')
    lrs = sorted({round(g['lr'], 6) for g in opt.param_groups})
    assert len(lrs) >= 2 and 0.01 in lrs and 0.02 in lrs, lrs   # muon 0.02 and core 0.5x
    # one step runs
    _, loss, _ = m(x, y)
    loss.backward()
    opt.step()


def test_muon_shape_scale():
    """Shape-scaled Muon steps tall matrices by sqrt(rows/cols) more than plain Muon."""
    import torch.nn as nn
    from looped_gpt import _make_shape_scaled_muon
    from optimizers.muon import Muon
    torch.manual_seed(0)
    w0 = torch.randn(48, 16)
    g = torch.randn(48, 16)
    out = []
    for cls in (Muon, _make_shape_scaled_muon()):
        p = nn.Parameter(w0.clone())
        p.grad = g.clone()
        cls([p], lr=0.1, weight_decay=0.0).step()
        out.append((p.data - w0).norm().item())
    ratio = out[1] / out[0]
    assert abs(ratio - 3 ** 0.5) < 1e-3, ratio


def test_full_param_counts():
    """§5.2 table: A125 123.6M, B125/O125 123.6M + 1.2M inj, C125 81.1M + 1.2M inj."""
    from make_configs import ARMS, build
    expect = {'a125': 123.6e6, 'b125': 124.8e6, 'o125': 124.8e6, 'c125': 82.3e6}
    for arm, n in expect.items():
        cfg = build(arm)
        cfg.vocab_size = 50304
        cfg.device = 'cpu'
        m = LoopedGPT(cfg)
        got = m.get_num_params()
        assert abs(got - n) / n < 0.01, (arm, got, n)


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    if '--full' not in sys.argv:
        tests = [t for t in tests if t.__name__ != 'test_full_param_counts']
    failed = 0
    for t in tests:
        try:
            t()
            print(f'PASS  {t.__name__}')
        except Exception as ex:  # noqa
            failed += 1
            import traceback
            traceback.print_exc()
            print(f'FAIL  {t.__name__}: {ex}')
    sys.exit(1 if failed else 0)
