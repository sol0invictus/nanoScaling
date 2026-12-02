"""Zero-shot multiple-choice accuracy (Tables 7 and 17): MMLU, HellaSwag, ARC-E/C.

Scoring: for each choice, the summed log-likelihood of the choice tokens given
the prompt "Question: {q}\\nAnswer: ", divided by the number of choice tokens
(length-normalized); the argmax is the prediction. Context is left-truncated to
the model's training length. This is the scorer that produced the paper's numbers.

    python eval/eval_downstream.py --ckpt $OUT_ROOT/1b_40tpp/s1024_b512/ckpt_0076000.pt \
        --eval_data_dir $DATA_ROOT/eval_data --out $EVAL_ROOT/1b_40tpp_s1024.json
"""

import argparse
import json
import os
import sys
import time

import tiktoken
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from seqscale import load_config  # noqa: E402

from models import GPT  # noqa: E402

PROMPT = "Question: {q}\nAnswer:"


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = load_config(ck["config"])
    cfg.dropout = 0.0
    model = GPT(cfg)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ck["model"].items()})
    return model.to(device).eval(), cfg


@torch.no_grad()
def continuation_ll(model, ctx, cont, device, block_size):
    if len(ctx) + len(cont) > block_size:
        ctx = ctx[len(ctx) + len(cont) - block_size:]
    x = torch.tensor([ctx + cont], dtype=torch.long, device=device)
    logits, _, _ = model(x, torch.zeros_like(x))  # dummy targets -> logits at every position
    lp = F.log_softmax(logits[0].float(), dim=-1)
    idx = torch.arange(len(ctx), x.size(1), device=device)
    return lp[idx - 1, x[0, idx]].sum().item()


def eval_task(model, path, enc, device, block_size, max_examples=None):
    rows = [json.loads(l) for l in open(path)][:max_examples]
    correct, t0 = 0, time.time()
    for i, r in enumerate(rows):
        ctx = enc.encode(PROMPT.format(q=r["question"]) + " ", disallowed_special=())
        scores = []
        for ch in r["choices"]:
            cont = enc.encode(ch, disallowed_special=())
            scores.append(continuation_ll(model, ctx, cont, device, block_size) / max(1, len(cont)))
        correct += int(max(range(len(scores)), key=scores.__getitem__) == int(r["answer"]))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(rows)} acc={correct / (i + 1):.4f}", flush=True)
    return {"n": len(rows), "accuracy": correct / max(1, len(rows)), "elapsed_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval_data_dir", required=True)
    ap.add_argument("--tasks", default="mmlu,hellaswag,arc_easy,arc_challenge")
    ap.add_argument("--block_size", type=int, default=2048, help="capped at the training length")
    ap.add_argument("--max_examples", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    model, cfg = load_model(a.ckpt, a.device)
    block = min(a.block_size, cfg.block_size)
    enc = tiktoken.get_encoding("gpt2")
    res = {}
    for t in a.tasks.split(","):
        d = os.path.join(a.eval_data_dir, t)
        path = next(os.path.join(d, f) for f in ("test.jsonl", "validation.jsonl") if os.path.exists(os.path.join(d, f)))
        res[t] = eval_task(model, path, enc, a.device, block, a.max_examples)
        print(f"{t}: {res[t]['accuracy']:.4f} (n={res[t]['n']})", flush=True)
    res["avg"] = sum(v["accuracy"] for v in res.values()) / len(res)
    print(f"avg: {res['avg']:.4f}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({"ckpt": a.ckpt, "results": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
