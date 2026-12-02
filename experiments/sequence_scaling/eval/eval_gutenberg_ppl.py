"""Long-document perplexity on held-out Gutenberg books (Tables 7 and 17, PPL_Gut).

Documents of one parquet shard are tokenized, joined with <|endoftext|>, truncated
to --max_tokens (500k), and scored with non-overlapping windows of
T = min(2048, S_train) tokens (bf16 weights).

    python eval/eval_gutenberg_ppl.py --ckpt $OUT_ROOT/1b_40tpp/s1024_b512/ckpt_0076000.pt \
        --shard $DATA_ROOT/gutenberg/shard_00036.parquet --out $EVAL_ROOT/ppl_gut_1b_40tpp_s1024.json
"""

import argparse
import json
import math
import os
import sys

import pyarrow.parquet as pq
import tiktoken
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seqscale import load_config  # noqa: E402

from models import GPT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shard", required=True)
    ap.add_argument("--block_size", type=int, default=2048, help="capped at the training length")
    ap.add_argument("--max_tokens", type=int, default=500_000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = load_config(ck["config"])
    cfg.dropout = 0.0
    model = GPT(cfg)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()})
    model.to(device=a.device, dtype=torch.bfloat16).eval()
    T = min(a.block_size, cfg.block_size)

    enc = tiktoken.get_encoding("gpt2")
    toks = []
    for batch in pq.ParquetFile(a.shard).iter_batches(batch_size=256, columns=["text"]):
        for t in batch.column("text").to_pylist():
            if t:
                toks += enc.encode(t, allowed_special="all") + [50256]
            if len(toks) >= a.max_tokens:
                break
        if len(toks) >= a.max_tokens:
            break
    toks = toks[:a.max_tokens]

    nll, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(toks) - T - 1 + 1, T):
            x = torch.tensor([toks[s:s + T]], device=a.device)
            y = torch.tensor([toks[s + 1:s + T + 1]], device=a.device)
            _, loss, _ = model(x, y)
            nll += loss.item() * T
            n += T
    out = {"ckpt": a.ckpt, "shard": a.shard, "trained_block_size": cfg.block_size, "eval_block_size": T,
           "stride": T, "max_tokens": a.max_tokens, "n_tokens": n,
           "mean_nll_per_tok": nll / n, "perplexity": math.exp(nll / n)}
    print(f"PPL={out['perplexity']:.2f}  (NLL/tok {out['mean_nll_per_tok']:.4f}, {n:,} tokens, T={T})")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
