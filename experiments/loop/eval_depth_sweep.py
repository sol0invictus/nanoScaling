"""Full-pass evaluation of a trained looped / dense checkpoint at several
test-time depths r (proposal §8.1, §8.4).

    python experiments/loop/eval_depth_sweep.py out/loop/b125/ckpt_final.pt \
        --depths 1 2 3 4 5 6 8 --probes --out out/loop/b125/depth_sweep.json

For each r: val loss / ppl / bits-per-byte on the training-set val split plus
every dataset in config.val_datasets (identical batches for every r), and,
with --probes, accuracy on the reasoning / knowledge probes (probes.py).
Also reports efficiency numbers (FLOPs/token at depth r, decode KV memory).

Same code path for every arm (dense A125 is just r=1, so --depths 1 works).
"""

import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import fields

import torch
import torch.nn.functional as F

_here = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(_here))
for p in (project_root, _here):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.data import create_dataloader
from loop_config import LoopConfig
from looped_gpt import LoopedGPT


def load_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    d = dict(ck['config'])
    vocab = d.pop('vocab_size', 50304)
    d.pop('parametrization', None)
    names = {f.name for f in fields(LoopConfig)}
    cfg = LoopConfig(**{k: v for k, v in d.items() if k in names})
    cfg.vocab_size = vocab
    model = LoopedGPT(cfg)
    sd = {k.replace('_orig_mod.', ''): v for k, v in ck['model'].items()}
    model.load_state_dict(sd)
    return model.to(device).eval(), cfg, ck


def collect_batches(cfg, name, path, split, n, device, device_type):
    loader = create_dataloader(split, cfg, device_type, device, path)
    out = []
    for _ in range(n):
        try:
            out.append(next(loader))
        except (StopIteration, FileNotFoundError):
            break
    return out


@torch.no_grad()
def eval_batches(model, batches, r, ctx, byte_lens=None):
    nats = tokens = bytes_ = 0.0
    for X, Y in batches:
        with ctx:
            logits = model.full_logits(X, n_loops=r)
        ce = F.cross_entropy(logits.float().view(-1, logits.size(-1)), Y.view(-1),
                             reduction='none')
        valid = (Y.view(-1) != -1)
        nats += ce[valid].sum().item()
        tokens += valid.sum().item()
        if byte_lens is not None:
            bl = byte_lens[Y.view(-1).clamp_min(0).cpu()].to(ce.device)
            bytes_ += (bl * valid).sum().item()
    res = {'loss': nats / max(tokens, 1), 'tokens': int(tokens)}
    res['ppl'] = math.exp(min(res['loss'], 50))
    if bytes_ > 0:
        res['bpb'] = nats / (math.log(2) * bytes_)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('--depths', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 8])
    ap.add_argument('--max_batches', type=int, default=100,
                    help='batches per dataset (identical across depths)')
    ap.add_argument('--probes', action='store_true')
    ap.add_argument('--probe_n', type=int, default=200)
    ap.add_argument('--datasets', nargs='*', default=None,
                    help='extra dataset folders (default: config.val_datasets)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    device = args.device
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    ctx = (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
           if device_type == 'cuda' else nullcontext())
    model, cfg, ck = load_model(args.ckpt, device)
    cfg.compile = False
    print(f"arm={cfg.arm} layout P/C/Q={model.n_prelude}/{model.n_core}/{model.n_coda} "
          f"r_train={model.n_train} step={ck.get('iter_num')}")

    try:
        import tiktoken
        from evals.tasks.bpb import _build_byte_lengths
        byte_lens = _build_byte_lengths(tiktoken.get_encoding('gpt2'), 50257)
        byte_lens = torch.cat([byte_lens, torch.zeros(cfg.vocab_size - 50257)]) \
            if cfg.vocab_size > 50257 else byte_lens
    except Exception as e:                     # noqa: BLE001
        print(f"BPB disabled ({e})")
        byte_lens = None

    # datasets: training-set val split + external val sets
    sets = {}
    main_dir = os.path.join(project_root, 'data', cfg.dataset)
    sets['val'] = collect_batches(cfg, 'val', main_dir, 'val', args.max_batches, device, device_type)
    for path in (args.datasets if args.datasets is not None else cfg.val_datasets):
        ap_ = path if os.path.isabs(path) else os.path.join(project_root, path)
        key = os.path.basename(path.rstrip('/\\'))
        try:
            b = collect_batches(cfg, key, ap_, 'val', args.max_batches, device, device_type)
            if b:
                sets[key] = b
        except Exception as e:                 # noqa: BLE001
            print(f"skip {key}: {e}")
    print({k: len(v) for k, v in sets.items()})

    results = {'arm': cfg.arm, 'ckpt': args.ckpt, 'iter_num': ck.get('iter_num'),
               'n_train': model.n_train, 'depths': {}}
    for r in args.depths:
        t0 = time.time()
        row = {'flops_per_token': model.flops_per_token(r),
               'effective_depth': model.effective_depth(r)}
        for name, batches in sets.items():
            row[name] = eval_batches(model, batches, r, ctx, byte_lens)
        if args.probes:
            from probes import run_probes
            row['probes'] = run_probes(model, device, n_loops=r, n_per=args.probe_n, ctx=ctx)
        results['depths'][r] = row
        msg = ' '.join(f"{k}={v['loss']:.4f}" for k, v in row.items() if isinstance(v, dict) and 'loss' in v)
        print(f"r={r}: {msg}  ({time.time() - t0:.0f}s)")
        if args.probes:
            p = row['probes']
            print(f"      probes reasoning={p.get('reasoning_mean', float('nan')):.3f} "
                  f"knowledge={p.get('knowledge_mean', float('nan')):.3f}")

    # decode-time KV memory (bf16): one (k,v) per (loop, layer), per token
    hd = cfg.n_embd
    results['kv_bytes_per_token'] = {
        r: 2 * 2 * hd * (model.n_prelude + r * model.n_core + model.n_coda)
        for r in args.depths}

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
