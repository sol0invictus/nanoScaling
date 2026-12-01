"""Pre-training script for the critical-sequence-length study.

nanoScaling's train.py (GPT + RMSNorm + RoPE + SwiGLU, AdamW, cosine, DDP, bf16,
torch.compile) plus the four switches the paper needs, all set from the YAML:

  seed               model init / data-order seed (seed replicates)
  lr_schedule        "cosine" | "wsd"            (Appendix C WSD probe)
  use_doc_attn_mask  intra-document attention     (Sec. 6.3, Phase 4)
  chop_max_doc_len   chop documents to K tokens   (Sec. 4.3)
  min_doc_chars      keep only long train docs    (App. F long-doc filter)

Checkpoints (`ckpt_NNNNNNN.pt`) contain model AND optimizer state: the AdamW
second moment v̂ is needed later by measure_adamw_grid.py.

Batch convention: `gradient_accumulation_steps` is GLOBAL (divided by world size),
so tokens/step = batch_size * gradient_accumulation_steps * block_size
               = 524,288 for every diagonal config.

Usage:
    torchrun --standalone --nproc_per_node=8 train.py configs/350m_40tpp/s2048_b256.yaml
    torchrun ... train.py <cfg.yaml> --max_iters=100 --compile=False   # overrides
"""

import csv
import glob
import json
import math
import os
import shutil
import sys
import time
from contextlib import nullcontext

import torch
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqscale  # noqa: E402  (also puts the nanoScaling root on sys.path)
from seqscale import apply_cli_overrides, doc_attn_mask_for, install_data_patches, load_config  # noqa: E402

from models import GPT  # noqa: E402
from utils.data import create_dataloader  # noqa: E402
from utils.parametrization import apply_parametrization  # noqa: E402

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
cfg_paths = [a for a in sys.argv[1:] if a.endswith((".yaml", ".yml"))]
config = load_config(cfg_paths[0]) if cfg_paths else seqscale.SeqScaleConfig()
config = apply_cli_overrides(config, [a for a in sys.argv[1:] if "=" in a])
install_data_patches(config)  # must run before any dataloader is created

# -----------------------------------------------------------------------------
# DDP / device
# -----------------------------------------------------------------------------
ddp = int(os.environ.get("RANK", -1)) != -1
if ddp:
    init_process_group(backend=config.backend)
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    assert config.gradient_accumulation_steps % ddp_world_size == 0, \
        "gradient_accumulation_steps is global and must be divisible by world size"
    config.gradient_accumulation_steps //= ddp_world_size
else:
    ddp_rank, ddp_world_size, master_process = 0, 1, True
    device = config.device

tokens_per_iter = config.gradient_accumulation_steps * ddp_world_size * config.batch_size * config.block_size
if master_process:
    print(f"tokens per iteration: {tokens_per_iter:,}  "
          f"(B={config.batch_size * config.gradient_accumulation_steps * ddp_world_size}, S={config.block_size})")
    os.makedirs(config.out_dir, exist_ok=True)

torch.manual_seed(config.seed + ddp_rank)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = "cuda" if "cuda" in device else "cpu"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[config.dtype]
ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
def _resolve(p):
    return p if os.path.isabs(p) else os.path.join(seqscale.PROJECT_ROOT, "data", p)

data_dir = _resolve(config.dataset)
_loader_kw = dict(ddp_rank=ddp_rank, ddp_world_size=ddp_world_size)
_train_loader = create_dataloader("train", config, device_type, device, data_dir, **_loader_kw)
_eval_loaders = {"train": _train_loader,
                 "val": create_dataloader("val", config, device_type, device, data_dir, **_loader_kw)}
for _p in config.val_datasets:
    _key = os.path.basename(_p.rstrip("/\\"))
    try:
        _eval_loaders[_key] = create_dataloader("val", config, device_type, device, _resolve(_p), **_loader_kw)
        if master_process:
            print(f"extra val dataset: {_key} ({_p})")
    except (ValueError, FileNotFoundError) as e:
        if master_process:
            print(f"WARNING: skipping val dataset {_p}: {e}")


def forward(model, X, Y, split):
    """Doc-attention mask on the train split only (matches the original runs)."""
    if config.use_doc_attn_mask and split == "train":
        return model(X, Y, attn_mask=doc_attn_mask_for(X))
    return model(X, Y)

# -----------------------------------------------------------------------------
# Model / optimizer
# -----------------------------------------------------------------------------
iter_num, best_val_loss = 0, 1e9
config.vocab_size = 50304
if config.init_from == "scratch":
    model = GPT(config)
    apply_parametrization(model, config)
elif config.init_from == "resume":
    ckpt = torch.load(os.path.join(config.out_dir, "ckpt.pt"), map_location=device, weights_only=False)
    model = GPT(config)
    model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()})
    iter_num, best_val_loss = ckpt["iter_num"], ckpt["best_val_loss"]
else:
    raise ValueError(f"init_from must be 'scratch' or 'resume', got {config.init_from}")
model.to(device)
total_params = sum(p.numel() for p in model.parameters())

scaler = torch.amp.GradScaler("cuda", enabled=(config.dtype == "float16"))
optimizer = model.configure_optimizers(config.weight_decay, config.learning_rate,
                                       (config.beta1, config.beta2), device_type)
if config.init_from == "resume":
    optimizer.load_state_dict(ckpt["optimizer"])
    del ckpt
initial_lrs = [g["lr"] for g in optimizer.param_groups]

if config.compile:
    model = torch.compile(model)
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model


def lr_multiplier(it):
    min_ratio = config.min_lr / config.learning_rate
    if it < config.warmup_iters:
        return (it + 1) / (config.warmup_iters + 1)
    if it > config.lr_decay_iters:
        return min_ratio
    rel = (it - config.warmup_iters) / max(1, config.lr_decay_iters - config.warmup_iters)
    if config.lr_schedule == "wsd":
        if rel < config.wsd_stable_frac:
            return 1.0
        return 1.0 - (rel - config.wsd_stable_frac) / (1.0 - config.wsd_stable_frac) * (1.0 - min_ratio)
    assert config.lr_schedule == "cosine", config.lr_schedule
    return min_ratio + 0.5 * (1.0 + math.cos(math.pi * rel)) * (1.0 - min_ratio)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for name, loader in _eval_loaders.items():
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            X, Y = next(loader)
            with ctx:
                _, loss, _ = forward(model, X, Y, name)
            losses[k] = loss.item()
        m = losses.mean().item()
        if ddp:
            # weighted mean over unique parquet row-group slots (see utils.dataloader)
            eff = getattr(loader, "effective_world", ddp_world_size)
            n_share = (ddp_world_size // eff) + (1 if (ddp_rank % eff) < ddp_world_size % eff else 0)
            t = torch.tensor(m / n_share, device=device)
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
            m = t.item() / eff
        out[name] = m
    model.train()
    return out


def save_checkpoint():
    ck = {"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(),
          "config": config.to_dict(), "iter_num": iter_num, "best_val_loss": best_val_loss}
    path = os.path.join(config.out_dir, f"ckpt_{iter_num:07d}.pt")
    torch.save(ck, path)
    shutil.copy2(path, os.path.join(config.out_dir, "ckpt.pt"))
    print(f"saved {path}")
    if config.keep_last_n_checkpoints > 0:
        for old in sorted(glob.glob(os.path.join(config.out_dir, "ckpt_???????.pt")))[:-config.keep_last_n_checkpoints]:
            os.remove(old)

# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------
tb = None
if master_process:
    if config.tensorboard_log:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(log_dir=os.path.join(config.out_dir, "tensorboard"))
    loss_csv = open(os.path.join(config.out_dir, "loss_log.csv"), "a", newline="")
    loss_writer = csv.writer(loss_csv)

ckpt_interval = config.checkpoint_interval or config.eval_interval
X, Y = next(_train_loader)
t0 = time.time()
losses = {}
while True:
    mult = lr_multiplier(iter_num) if config.decay_lr else 1.0
    for g, lr0 in zip(optimizer.param_groups, initial_lrs):
        g["lr"] = lr0 * mult
    lr = optimizer.param_groups[0]["lr"]

    if iter_num % config.eval_interval == 0:
        losses = estimate_loss()
        if master_process:
            best_val_loss = min(best_val_loss, losses["val"])
            print(f"step {iter_num}: " + ", ".join(f"{k} {v:.4f}" for k, v in losses.items()))
            for k, v in losses.items():
                loss_writer.writerow([iter_num, iter_num * tokens_per_iter, f"eval/{k}", v])
                if tb:
                    tb.add_scalar(f"val/loss_{k}", v, iter_num)
            loss_csv.flush()

    if iter_num > 0 and iter_num % ckpt_interval == 0 and master_process:
        save_checkpoint()
    if iter_num == 0 and config.eval_only:
        break

    for micro_step in range(config.gradient_accumulation_steps):
        if ddp:
            model.require_backward_grad_sync = (micro_step == config.gradient_accumulation_steps - 1)
        with ctx:
            _, loss, _ = forward(model, X, Y, "train")
            loss = loss / config.gradient_accumulation_steps
        X, Y = next(_train_loader)
        scaler.scale(loss).backward()
    if config.grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    t1 = time.time(); dt, t0 = t1 - t0, t1
    if iter_num % config.log_interval == 0 and master_process:
        lossf = loss.item() * config.gradient_accumulation_steps
        print(f"iter {iter_num}: loss {lossf:.4f}, lr {lr:.2e}, {dt * 1000:.0f}ms, "
              f"tokens {(iter_num + 1) * tokens_per_iter:,}")
        loss_writer.writerow([iter_num, (iter_num + 1) * tokens_per_iter, "train/loss", lossf])
        if tb:
            tb.add_scalar("train/loss", lossf, iter_num)
            tb.add_scalar("lr", lr, iter_num)

    iter_num += 1
    if iter_num > config.max_iters:
        break

if master_process:
    # The paper's "final" checkpoint is the last multiple of checkpoint_interval
    # (e.g. step 26000 of 26720 at 350M, 76000 of 76300 at 1B), already saved above.
    with open(os.path.join(config.out_dir, "metrics.json"), "w") as f:
        json.dump({"best_val_loss": best_val_loss, "last_eval_losses": losses,
                   "iter_num": iter_num - 1, "tokens_seen": iter_num * tokens_per_iter,
                   "total_params": total_params, "config": config.to_dict()}, f, indent=2)
    loss_csv.close()
if ddp:
    destroy_process_group()
