"""Synthetic capability probes (Physics-of-LM style) for physics_residual.

Generates plain-text documents for four capability probes and writes them as
parquet shards compatible with utils/dataloader.py (single 'text' column,
last shard = val):

  induction   Copying / induction-head formation: a random word sequence,
              a separator, then the exact same sequence again. Loss on the
              second half is only low if the model can copy from context.
  kv_recall   Multi-query associative recall: N key-value pairs, then a
              queried subset restated. Tests in-context binding/retrieval.
  hop_chain   Multi-hop composition: shuffled 1-hop facts ("a likes b"),
              then the transitive path spelled out. Tests fact chaining.
  cfg         Context-free grammar strings from a fixed small PCFG.
              Tests hierarchical/recursive structure tracking.

Each task dir gets shard_00000.parquet (train pool, usable for data mixing
later) and shard_00001.parquet (val, used via the val_datasets config field:
per-probe LM loss is logged every eval_interval as val/loss_<task>).

Usage:
    python experiments/physics_residual/probes/generate.py            # all tasks
    python experiments/physics_residual/probes/generate.py --tasks induction cfg
    python experiments/physics_residual/probes/generate.py --train_docs 20000 --val_docs 2000
"""

import argparse
import os
import random

import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))

# ~200 common single-word nouns/names; most tokenize to one GPT-2 token with
# a leading space, keeping probe sequences token-efficient and uniform.
WORDS = """apple banana cherry grape lemon mango melon peach pear plum
river ocean lake mountain valley forest desert island cliff meadow
dog cat horse sheep goat rabbit tiger lion bear wolf fox deer mouse
table chair lamp door window floor wall roof garden fence gate
red blue green yellow purple orange black white brown pink gray
alice bob carol dave erin frank grace henry irene jack karen luke
mary nancy oscar peter quinn rachel steve tina victor wendy
bread cheese butter honey sugar salt pepper rice pasta soup salad
hammer nail screw wrench ladder bucket rope wire brush blade
cloud rain snow wind storm thunder fog frost dew mist
book paper pencil letter stamp card note page cover shelf
music song dance drum flute violin piano guitar trumpet bell
coin gold silver copper iron steel stone brick glass clay
ship boat train plane truck wagon sled cart bike canoe
king queen prince knight wizard giant dwarf elf dragon ghost
spring summer autumn winter morning evening night noon dawn dusk
circle square triangle diamond arrow spiral cross star moon sun""".split()


def gen_induction(rng: random.Random) -> str:
    n = rng.randint(20, 60)
    seq = ' '.join(rng.choices(WORDS, k=n))
    return f"{seq} # {seq}"


def gen_kv_recall(rng: random.Random) -> str:
    n = rng.randint(8, 24)
    keys = rng.sample(WORDS, n)
    vals = rng.choices(WORDS, k=n)
    pairs = ' , '.join(f"{k} is {v}" for k, v in zip(keys, vals))
    n_q = rng.randint(3, min(8, n))
    idxs = rng.sample(range(n), n_q)
    queries = ' , '.join(f"{keys[i]} is {vals[i]}" for i in idxs)
    return f"{pairs} ; recall : {queries}"


def gen_hop_chain(rng: random.Random) -> str:
    n = rng.randint(4, 8)  # chain length (n-1 hops)
    ents = rng.sample(WORDS, n)
    facts = [f"{ents[i]} likes {ents[i+1]}" for i in range(n - 1)]
    rng.shuffle(facts)
    return f"{' . '.join(facts)} . path : {' '.join(ents)}"


# Small fixed PCFG (terminals are spaced single letters -> 1 token each)
CFG_RULES = {
    'S': [['A', 'B'], ['B', 'A'], ['A', 'S', 'B']],
    'A': [['a', 'A', 'b'], ['a', 'b'], ['c', 'B', 'd']],
    'B': [['e', 'B', 'f'], ['e', 'f'], ['g', 'A', 'h']],
}


def _expand(sym: str, rng: random.Random, depth: int) -> list:
    if sym not in CFG_RULES:
        return [sym]
    if depth <= 0:  # force shortest (non-recursive) rules near the depth cap
        rules = [r for r in CFG_RULES[sym]
                 if not any(t in CFG_RULES for t in r)]
        rule = rng.choice(rules) if rules else CFG_RULES[sym][1]
    else:
        rule = rng.choice(CFG_RULES[sym])
    out = []
    for t in rule:
        out.extend(_expand(t, rng, depth - 1))
    return out


def gen_cfg(rng: random.Random) -> str:
    parts = []
    while len(parts) < 40:
        parts.extend(_expand('S', rng, depth=rng.randint(4, 8)) + ['|'])
    return ' '.join(parts)


GENERATORS = {
    'induction': gen_induction,
    'kv_recall': gen_kv_recall,
    'hop_chain': gen_hop_chain,
    'cfg': gen_cfg,
}


def write_shard(path: str, docs: list):
    table = pa.table({'text': docs})
    pq.write_table(table, path, row_group_size=1024, compression='zstd')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', nargs='+', default=list(GENERATORS),
                    choices=list(GENERATORS))
    ap.add_argument('--train_docs', type=int, default=20000)
    ap.add_argument('--val_docs', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out_dir', default=os.path.join(HERE, 'data'))
    args = ap.parse_args()

    for task in args.tasks:
        rng = random.Random(f"{args.seed}-{task}")
        gen = GENERATORS[task]
        task_dir = os.path.join(args.out_dir, task)
        os.makedirs(task_dir, exist_ok=True)
        train = [gen(rng) for _ in range(args.train_docs)]
        val = [gen(rng) for _ in range(args.val_docs)]
        write_shard(os.path.join(task_dir, 'shard_00000.parquet'), train)
        write_shard(os.path.join(task_dir, 'shard_00001.parquet'), val)
        avg_chars = sum(len(d) for d in train) / len(train)
        print(f"{task}: {len(train)} train + {len(val)} val docs "
              f"(~{avg_chars:.0f} chars/doc) -> {task_dir}")


if __name__ == '__main__':
    main()
