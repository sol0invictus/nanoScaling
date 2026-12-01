"""Document-length statistics of a parquet corpus -> mean doc length, nu, p_same.

    python data_prep/doc_length_stats.py $DATA_ROOT/fineweb_edu --out fineweb_edu_doc_stats.json
    python data_prep/doc_length_stats.py $DATA_ROOT/gutenberg   --out gutenberg_doc_stats.json

Reports (paper Sec. 4.2 / 4.4, Tables 2 and 12):
  mean document length  l_doc  (GPT-2 tokens, BOS not counted)
  nu(S)     = max(0, S/l_doc - 1)                expected document boundaries per sequence
  p_same(S) = P(two tokens of a packed length-S sequence share a document)

p_same uses the packing approximation of the paper: documents longer than S fill
a sequence on their own (same-fraction 1); shorter documents are packed together
with same-fraction  E[l^2 | l<S] / (S * E[l | l<S]). It is computed from a
log-binned token-length histogram (geometric bin centres), exactly like the
values in Table 12 (FineWeb-Edu: 0.789, 0.610, 0.444, 0.325, 0.225).

Sampling: --n_shards random shards (seed 17), up to --docs_per_shard docs each,
of which --n_tokenize are tokenized (the paper used 10 shards / 5000 docs).
"""

import argparse
import glob
import json
import os
import random

import numpy as np

S_GRID = [1024, 2048, 4096, 8192, 16384]


def p_same_from_hist(edges, counts, S):
    centers = [(lo * hi) ** 0.5 for lo, hi in zip(edges[:-1], edges[1:])]

    def moments(max_L, min_L=0.0):
        n = s = s2 = 0.0
        for lo, hi, c, cen in zip(edges[:-1], edges[1:], counts, centers):
            if min_L <= lo and hi <= max_L:
                f = 1.0
            elif lo < max_L < hi:
                f = (max_L - max(lo, min_L)) / (hi - lo)
            elif lo < min_L < hi:
                f = (min(hi, max_L) - min_L) / (hi - lo)
            else:
                continue
            n += c * f; s += c * cen * f; s2 += c * cen * cen * f
        return n, s, s2

    n_long, _, _ = moments(float("inf"), S)
    n_short, s_short, s2_short = moments(S)
    n_short_seq = s_short / S
    tot = n_long + n_short_seq
    if tot == 0:
        return 0.0
    same_short = (s2_short / n_short) / (S * (s_short / n_short)) if n_short > 0 else 0.0
    return (n_long * 1.0 + n_short_seq * same_short) / tot


def summarize(lengths, edges, counts, mean):
    return {
        "mean_doc_tokens": mean,
        "median_doc_tokens": float(np.median(lengths)) if len(lengths) else None,
        "n_docs_tokenized": int(len(lengths)),
        "nu": {S: max(0.0, S / mean - 1.0) for S in S_GRID},
        "p_same": {S: p_same_from_hist(edges, counts, S) for S in S_GRID},
        "tokens_histogram": {"bin_edges": list(map(float, edges)), "counts": list(map(int, counts))},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", nargs="?")
    ap.add_argument("--from_hist", default=None,
                    help="recompute nu/p_same from an existing stats JSON instead of sampling")
    ap.add_argument("--n_shards", type=int, default=10)
    ap.add_argument("--docs_per_shard", type=int, default=5000)
    ap.add_argument("--n_tokenize", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.from_hist:
        d = json.load(open(args.from_hist))
        h = d.get("tokens_histogram")
        edges = h.get("bin_edges") or h.get("bin_edges_log10")  # older files mislabel linear edges
        mean = d.get("mean_doc_tokens") or d["tokens_sample"]["mean"]
        out = summarize([], edges, h["counts"], mean)
    else:
        import pyarrow.parquet as pq
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        rng = random.Random(args.seed)
        shards = sorted(glob.glob(os.path.join(args.data_dir, "shard_?????.parquet")))
        assert shards, f"no shards in {args.data_dir}"
        texts = []
        for sh in rng.sample(shards, min(args.n_shards, len(shards))):
            t = [x for x in pq.read_table(sh, columns=["text"]).column("text").to_pylist() if x]
            texts += rng.sample(t, min(args.docs_per_shard, len(t)))
        texts = rng.sample(texts, min(args.n_tokenize, len(texts)))
        lengths = np.array([len(enc.encode_ordinary(t)) for t in texts])
        edges = np.logspace(np.log10(20), np.log10(lengths.max() + 1), 50)
        counts, _ = np.histogram(lengths, bins=edges)
        out = summarize(lengths, edges, counts, float(lengths.mean()))
        out["data_dir"] = os.path.abspath(args.data_dir)

    print(f"mean doc length: {out['mean_doc_tokens']:.0f} tokens")
    print(f"{'S':>7} {'nu':>7} {'p_same':>8}")
    for S in S_GRID:
        print(f"{S:>7} {out['nu'][S]:>7.2f} {out['p_same'][S]:>8.3f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
