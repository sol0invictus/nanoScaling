"""Measure mini-batch gradient noise at a frozen checkpoint, in both frames.

For each (B, S) cell we draw N independent mini-batches of B sequences of S
tokens, compute the gradient of the mean loss with the weights FROZEN (no
optimizer step), and accumulate per-coordinate Welford statistics. From the
running mean mu_i and M2_i we report

    trace_cov_total                = sum_i M2_i / N                 = Tr(Cov(g))
    mu_sq_total                    = sum_i mu_i^2                   = ||mu||^2
    trace_cov_total_precond_adamw  = sum_i M2_i / N / (sqrt(v_i)+eps)^2   = Tr(P Cov P)
    mu_sq_total_precond_adamw      = sum_i mu_i^2 / (sqrt(v_i)+eps)^2      = ||P mu||^2

where v is AdamW's second moment read from the checkpoint, floored at its 5th
percentile (paper App. B). Per-parameter-group breakdowns are included.

Two choices are load-bearing (paper Sec. 2.3): we measure Tr(Cov(g)) = E||g-mu||^2
(not Var(||g||)), and only in-distribution lengths S <= S_train (cells with
S > S_train are skipped).

The training config is read from the checkpoint, so chopping / long-doc filtering /
intra-document masking are applied during measurement exactly as during training.
Batches come from the training stream (train split), as in the paper.

Multi-GPU: each of W ranks processes B/W sequences and gradients are averaged,
so a cell's B must be divisible by W (use 1 GPU for B < W).

Usage:
    torchrun --standalone --nproc_per_node=8 measure_noise.py \
        --checkpoint $OUT_ROOT/350m_40tpp/s2048_b256/ckpt_0026000.pt \
        --grid paper --n_samples 100 \
        --out $MEAS_ROOT/350m_40tpp/s2048_b256_trajectory/step26000/noise_v2_s2048_b256.json

Grid presets (filtered to S <= S_train):
    paper      B in {16,32,64} x S in {64,...,S_train} + B128_S1024   (all fits, both frames)
    oneb_high  B in {8,...,256} x S in {256,...,2048}                  (Fig. 2b, red)
    oneb_low   B in {1,...,32}  x S in {256,...,2048}                  (Fig. 2b, blue; 1 GPU)
or an explicit list, e.g. --grid B16_S256,B32_S1024
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch
from torch.distributed import destroy_process_group, init_process_group

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqscale  # noqa: E402
from seqscale import doc_attn_mask_for, install_data_patches, load_config  # noqa: E402

from models import GPT  # noqa: E402
from utils.data import create_dataloader  # noqa: E402

PARAM_GROUPS = [
    ("embedding", lambda n: "wte" in n and "weight" in n),
    ("layernorm", lambda n: "ln_" in n or "ln_f" in n),
    ("attention_qkv", lambda n: "attn" in n and "c_attn" in n),
    ("attention_proj", lambda n: "attn" in n and "c_proj" in n),
    ("mlp_fc", lambda n: "mlp" in n and ("c_fc" in n or "w1" in n or "w2" in n or "w3" in n)),
    ("mlp_proj", lambda n: "mlp" in n and "c_proj" in n),
    ("lm_head", lambda n: "lm_head" in n),
]


def classify(name):
    for g, pred in PARAM_GROUPS:
        if pred(name):
            return g
    return "other"


def pow2_range(lo, hi):
    out, s = [], lo
    while s <= hi:
        out.append(s)
        s *= 2
    return out


def make_grid(spec, S_train):
    if spec == "paper":
        cells = [(B, S) for B in (16, 32, 64) for S in pow2_range(64, S_train)] + [(128, 1024)]
    elif spec == "oneb_high":
        cells = [(B, S) for B in (8, 16, 32, 64, 128, 256) for S in (256, 512, 1024, 2048)]
    elif spec == "oneb_low":
        cells = [(B, S) for B in (1, 2, 4, 8, 16, 32) for S in (256, 512, 1024, 2048)]
    else:
        cells = []
        for c in spec.split(","):
            b, s = c.strip().split("_")
            cells.append((int(b[1:]), int(s[1:])))
    return sorted({(B, S) for B, S in cells if S <= S_train}, key=lambda x: (x[1], x[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None,
                    help="training YAML (default: the config stored in the checkpoint)")
    ap.add_argument("--dataset", default=None,
                    help="override the dataset path stored in the checkpoint (e.g. data moved)")
    ap.add_argument("--grid", default="paper")
    ap.add_argument("--n_samples", type=int, default=100)
    ap.add_argument("--eps", type=float, default=1e-8, help="AdamW epsilon")
    ap.add_argument("--v_floor_percentile", type=float, default=0.05,
                    help="floor v at this global percentile (0 disables)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        init_process_group(backend="nccl")
        rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
        device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
        torch.cuda.set_device(device)
    else:
        rank, world, device = 0, 1, "cuda"
    master = rank == 0
    torch.manual_seed(42 + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = load_config(args.config if args.config else ckpt["config"])
    if args.dataset:
        config.dataset = args.dataset
    install_data_patches(config)
    S_train = config.block_size
    config.vocab_size = 50304
    config.dropout = 0.0

    model = GPT(config)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()})
    model.to(device).train()  # dropout is 0, so train() == eval() numerically
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]

    # ---- AdamW preconditioner P = diag(1/(sqrt(v)+eps)), v floored at a global percentile.
    # nanoScaling's AdamW keeps every parameter in ONE group in named_parameters() order,
    # so optimizer state index i <-> i-th named parameter.
    opt_state = ckpt.get("optimizer", {}).get("state", {})
    groups = ckpt.get("optimizer", {}).get("param_groups", [])
    assert len(groups) <= 1 or not opt_state, "expected a single AdamW param group"
    denom = {}
    if opt_state:
        v_by_name = {n: opt_state[i]["exp_avg_sq"].float() for i, (n, _) in enumerate(named)
                     if i in opt_state and "exp_avg_sq" in opt_state[i]}
        for n, p in named:
            assert v_by_name[n].shape == p.shape, f"v-hat / param shape mismatch at {n}"
        floor = 0.0
        if args.v_floor_percentile > 0:
            g = torch.Generator().manual_seed(0)
            samp = [v.flatten()[torch.randint(0, v.numel(), (min(v.numel(), 100_000),), generator=g)]
                    for v in v_by_name.values()]
            floor = float(torch.quantile(torch.cat(samp), args.v_floor_percentile))
        denom = {n: (v.clamp(min=floor).sqrt() + args.eps).pow(2).to(device) for n, v in v_by_name.items()}
        if master:
            print(f"[setup] AdamW v-hat for {len(denom)}/{len(named)} params, floor p{args.v_floor_percentile * 100:.0f}={floor:.3e}")
    elif master:
        print("[setup] WARNING: no optimizer state in checkpoint -> AdamW-frame fields omitted")
    del ckpt

    device_type = "cuda"
    ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16)
    cells = make_grid(args.grid, S_train)
    if master:
        print(f"[setup] {config.out_dir}  S_train={S_train}  world={world}  cells={len(cells)}  N={args.n_samples}")

    out = {"checkpoint_path": os.path.abspath(args.checkpoint),
           "checkpoint_iter": None, "training_S": S_train, "n_samples_per_cell": args.n_samples,
           "eps": args.eps, "v_floor_percentile": args.v_floor_percentile,
           "use_doc_attn_mask": config.use_doc_attn_mask, "chop_max_doc_len": config.chop_max_doc_len,
           "min_doc_chars": config.min_doc_chars, "measurements": {}}
    out["checkpoint_iter"] = int(os.path.basename(args.checkpoint).split("_")[-1].split(".")[0]) \
        if os.path.basename(args.checkpoint).startswith("ckpt_") else None

    for B, S in cells:
        if B % world != 0:
            if master:
                print(f"[skip] B{B}_S{S}: B not divisible by world size {world}")
            continue
        micro = B // world
        cfg = load_config(config.to_dict())
        cfg.batch_size, cfg.block_size = micro, S
        loader = create_dataloader("train", cfg, device_type, device, config.dataset,
                                   ddp_rank=rank, ddp_world_size=world)
        mu = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in named}
        M2 = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in named}
        losses, t0 = [], time.time()
        for i in range(1, args.n_samples + 1):
            X, Y = next(loader)
            model.zero_grad(set_to_none=True)
            with ctx:
                if config.use_doc_attn_mask:
                    _, loss, _ = model(X, Y, attn_mask=doc_attn_mask_for(X))
                else:
                    _, loss, _ = model(X, Y)
            loss.backward()
            for n, p in named:
                g = p.grad.detach().float()
                if ddp:
                    torch.distributed.all_reduce(g, op=torch.distributed.ReduceOp.AVG)
                delta = g - mu[n]
                mu[n].add_(delta / i)
                M2[n].add_(delta * (g - mu[n]))
            lv = loss.detach()
            if ddp:
                torch.distributed.all_reduce(lv, op=torch.distributed.ReduceOp.AVG)
            losses.append(lv.item())

        if master:
            r = {"B": B, "S": S, "micro_bs": micro, "n_samples": args.n_samples,
                 "trace_cov_total": 0.0, "mu_sq_total": 0.0, "mean_loss": sum(losses) / len(losses),
                 "by_group": defaultdict(lambda: {"trace_cov": 0.0, "mu_sq": 0.0, "n_params": 0})}
            if denom:
                r.update(trace_cov_total_precond_adamw=0.0, mu_sq_total_precond_adamw=0.0,
                         by_group_precond_adamw=defaultdict(lambda: {"trace_cov": 0.0, "mu_sq": 0.0, "n_params": 0}))
            for n, p in named:
                sig, m2 = M2[n] / args.n_samples, mu[n].pow(2)
                grp = classify(n)
                tc, ms = float(sig.sum()), float(m2.sum())
                r["trace_cov_total"] += tc; r["mu_sq_total"] += ms
                bg = r["by_group"][grp]; bg["trace_cov"] += tc; bg["mu_sq"] += ms; bg["n_params"] += p.numel()
                if denom:
                    tcp, msp = float((sig / denom[n]).sum()), float((m2 / denom[n]).sum())
                    r["trace_cov_total_precond_adamw"] += tcp; r["mu_sq_total_precond_adamw"] += msp
                    bp = r["by_group_precond_adamw"][grp]; bp["trace_cov"] += tcp; bp["mu_sq"] += msp; bp["n_params"] += p.numel()
            r["by_group"] = dict(r["by_group"])
            if denom:
                r["by_group_precond_adamw"] = dict(r["by_group_precond_adamw"])
            out["measurements"][f"B{B}_S{S}"] = r
            print(f"B{B:>4}_S{S:<6} Tr(Cov)*B={r['trace_cov_total'] * B:12.2f}  "
                  f"||mu||^2={r['mu_sq_total']:.4e}  loss={r['mean_loss']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        del mu, M2, loader
        torch.cuda.empty_cache()

    if master:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"saved {args.out}")
    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
