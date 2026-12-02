"""Build the Project Gutenberg (English) corpus as parquet shards.

Source: HuggingFace `sedthh/gutenberg_english` (~48k public-domain books; the
PG-19 source). Output layout matches the FineWeb-Edu shards used by nanoScaling's
parquet dataloader: shard_00000.parquet, ... with a single `text` column. The
LAST shard is the validation split; the others are training data.

    python data_prep/prepare_gutenberg.py --out_dir $DATA_ROOT/gutenberg

Notes
  * Mean document length is ~85k GPT-2 tokens, so nu = 0 at every S_train we use.
  * The corpus is ~4B tokens. The 40-TPP runs consume 14B (350M) / 40B (1B)
    tokens, i.e. the dataloader cycles over it several times, as in the paper.
  * The long-document perplexity eval (Table 7, PPL_Gut) reads one shard
    (default shard_00036). FineWeb-trained models never see Gutenberg; for the
    Gutenberg-trained models (Table 7, bottom rows) the shard is in-distribution.
"""

import argparse
import os
import time

import pyarrow as pa
import pyarrow.parquet as pq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_dataset", default="sedthh/gutenberg_english")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--rows_per_group", type=int, default=128)
    ap.add_argument("--groups_per_shard", type=int, default=10)
    ap.add_argument("--min_chars", type=int, default=500)
    ap.add_argument("--max_chars", type=int, default=2_000_000,
                    help="drop pathological (concatenated/broken) documents")
    ap.add_argument("--max_docs", type=int, default=0, help="0 = whole dataset")
    args = ap.parse_args()

    from datasets import load_dataset

    os.makedirs(args.out_dir, exist_ok=True)
    ds = load_dataset(args.hf_dataset, split=args.split, streaming=True)
    it = iter(ds)
    probe = next(it)
    col = next((c for c in ("TEXT", "text", "content") if c in probe), None)
    if col is None:
        raise SystemExit(f"no text column in {list(probe)}")

    schema = pa.schema([pa.field("text", pa.string())])
    per_shard = args.rows_per_group * args.groups_per_shard
    buf, shard, n_docs, n_chars, t0 = [], 0, 0, 0, time.time()

    def flush():
        nonlocal buf, shard
        if not buf:
            return
        path = os.path.join(args.out_dir, f"shard_{shard:05d}.parquet")
        with pq.ParquetWriter(path, schema, compression="zstd") as w:
            for i in range(0, len(buf), args.rows_per_group):
                w.write_table(pa.Table.from_arrays([pa.array(buf[i:i + args.rows_per_group])], names=["text"]))
        print(f"shard {shard:05d}: {len(buf)} docs  ({time.time() - t0:.0f}s)", flush=True)
        buf, shard = [], shard + 1

    def rows():
        yield probe
        yield from it

    for row in rows():
        doc = row[col]
        if not isinstance(doc, str) or not (args.min_chars <= len(doc) <= args.max_chars):
            continue
        buf.append(doc)
        n_docs += 1
        n_chars += len(doc)
        if len(buf) >= per_shard:
            flush()
        if args.max_docs and n_docs >= args.max_docs:
            break
    flush()
    print(f"done: {n_docs} docs, {n_chars / 1e9:.2f}B chars (~{n_chars / 4e9:.2f}B tokens), "
          f"{shard} shards; last shard (shard_{shard - 1:05d}) is the val split")


if __name__ == "__main__":
    main()
