"""
Physics of the residual stream: controlled iso-param / iso-FLOP comparison
of residual-stream variants (baseline, layerscale, laurel, value_residual,
canon, hyper-connections, denseformer).

Standard nanoScaling training loop (mirrors experiments/rq1_spectral_geometry)
with a ResidualStreamMonitor logging per-block stream statistics.

Usage:
    python experiments/physics_residual/train.py \
        experiments/physics_residual/configs/m125m_canon.yaml

    # Override params:
    python experiments/physics_residual/train.py \
        experiments/physics_residual/configs/m125m_hyper_x4.yaml \
        --hc_expand_rate=2

    torchrun --standalone --nproc_per_node=4 \
        experiments/physics_residual/train.py <config.yaml>

Every run writes metrics.json (final losses, params, tokens, variant),
TensorBoard logs (train/, val/, residual/), and CSVs under {out_dir}/logs/.
"""

import os
import sys
import time
import gc
import math
import pickle
import json
from contextlib import nullcontext

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group

# Resolve project root and experiment dir
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
for p in (project_root, current_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.parametrization import apply_parametrization
from utils.data import get_batch as get_batch_fn, create_dataloader
from exp_config import PhysicsResidualConfig
from models_residual import ResidualGPT
from residual_monitor import ResidualStreamMonitor, SimpleCSV

# ---------------------------------------------------------------------------
# Configuration loading (YAML file arg + --key=value overrides)
# ---------------------------------------------------------------------------

config = PhysicsResidualConfig()

for arg in sys.argv[1:]:
    if '=' not in arg:
        if arg.endswith('.yaml') or arg.endswith('.yml'):
            config = PhysicsResidualConfig.from_yaml(arg)
            print(f"Loaded config from {arg}")
    else:
        assert arg.startswith('--'), f"Unknown argument format: {arg}"
        key, val = arg[2:].split('=', 1)
        obj = config
        while '.' in key:
            sub, key = key.split('.', 1)
            obj = getattr(obj, sub)
        target_type = type(getattr(obj, key))
        if target_type == list:
            v = [s for s in val.split(',') if s]  # --val_datasets=a,b ('' = empty)
        elif target_type == bool:
            v = val.lower() == 'true'
        elif target_type == int:
            v = int(val)
        elif target_type == float:
            v = float(val)
        else:
            v = val
        setattr(obj, key, v)
        print(f"Overriding config: {key} = {v}")

# ---------------------------------------------------------------------------
# System setup (DDP, device, seed)
# ---------------------------------------------------------------------------

ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    init_process_group(backend=getattr(config, 'backend', 'nccl'))
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
    assert config.gradient_accumulation_steps % ddp_world_size == 0
    config.gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1
    device = config.device

tokens_per_iter = (config.gradient_accumulation_steps * ddp_world_size
                   * config.batch_size * config.block_size)
if master_process:
    print(f"tokens per iteration: {tokens_per_iter:,}")
    os.makedirs(config.out_dir, exist_ok=True)

torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16,
           'float16': torch.float16}[config.dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(
    device_type=device_type, dtype=ptdtype)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

data_dir = os.path.join(project_root, 'data', config.dataset)

import warnings as _warnings

_train_loader = create_dataloader('train', config, device_type, device, data_dir,
                                  ddp_rank=ddp_rank if ddp else 0,
                                  ddp_world_size=ddp_world_size)
_val_loaders = {}
for _split in sorted(set(config.val_splits)):
    try:
        _val_loaders[_split] = create_dataloader(_split, config, device_type,
                                                 device, data_dir,
                                                 ddp_rank=ddp_rank if ddp else 0,
                                                 ddp_world_size=ddp_world_size)
    except (ValueError, FileNotFoundError) as _e:
        _warnings.warn(f"Skipping data split '{_split}': {_e}")

_extra_val_loaders = {}  # key: basename of folder path
for _ds_path in config.val_datasets:
    _ds_abs = _ds_path if os.path.isabs(_ds_path) else os.path.join(project_root, _ds_path)
    _ds_key = os.path.basename(_ds_path.rstrip('/\\'))
    try:
        _extra_val_loaders[_ds_key] = create_dataloader(
            'val', config, device_type, device, _ds_abs,
            ddp_rank=ddp_rank if ddp else 0,
            ddp_world_size=ddp_world_size,
        )
        print(f"Loaded extra val dataset: {_ds_key} ({_ds_abs})")
    except (ValueError, FileNotFoundError) as _e:
        _warnings.warn(f"Skipping extra val dataset '{_ds_path}': {_e}")

def get_batch(split):
    if split == 'train':
        return next(_train_loader)
    loader = _val_loaders.get(split)
    if loader is not None:
        return next(loader)
    return get_batch_fn(split, config, device_type, device, data_dir)

meta_path = os.path.join(data_dir, 'meta.pkl')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    meta_vocab_size = meta['vocab_size']
    print(f"vocab_size = {meta_vocab_size}")

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

iter_num = 0
best_val_loss = 1e9

config.vocab_size = meta_vocab_size if meta_vocab_size is not None else 50304
model = ResidualGPT(config)
apply_parametrization(model, config)
model.to(device)

total_params = sum(p.numel() for p in model.parameters())
non_emb_params = model.get_num_params()
print(f"Total parameters: {total_params:,} (non-embedding: {non_emb_params:,})")

# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

scaler = torch.amp.GradScaler(device='cuda', enabled=(config.dtype == 'float16'))
optimizer = model.configure_optimizers(
    config.weight_decay, config.learning_rate,
    (config.beta1, config.beta2), device_type
)
# Initial LR per param group: LR decay is applied as a multiplier so
# CombinedOptimizer (Muon + AdamW) groups decay proportionally.
initial_lrs = [pg['lr'] for pg in optimizer.param_groups]

if config.compile:
    print("compiling the model...")
    model = torch.compile(model)

if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])

raw_model = model.module if ddp else model

# ---------------------------------------------------------------------------
# Logging: TensorBoard + residual-stream monitor + training CSV
# ---------------------------------------------------------------------------

tb_writer = None
monitor = None
train_csv = None
if master_process:
    if config.tensorboard_log:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(
            log_dir=os.path.join(config.out_dir, 'runs', config.tensorboard_run_name))
    csv_dir = os.path.join(config.out_dir, 'logs')
    train_csv = SimpleCSV(os.path.join(csv_dir, 'training.csv'),
                          ['step', 'train_loss', 'val_loss', 'lr', 'mfu',
                           'tokens_seen', 'dt_ms'])
    if config.residual_monitor:
        # Hook the underlying (uncompiled) module; hooks still fire through
        # torch.compile / DDP wrappers.
        base = raw_model
        while hasattr(base, '_orig_mod'):
            base = base._orig_mod
        monitor = ResidualStreamMonitor(base, tb_writer=tb_writer, csv_dir=csv_dir)

# ---------------------------------------------------------------------------
# LR scheduling
# ---------------------------------------------------------------------------

def get_lr_multiplier(it: int) -> float:
    min_ratio = config.min_lr / config.learning_rate
    if it < config.warmup_iters:
        return (it + 1) / (config.warmup_iters + 1)
    if it > config.lr_decay_iters:
        return min_ratio
    decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_ratio + coeff * (1.0 - min_ratio)


def apply_lr(it: int):
    if not config.decay_lr:
        return
    mult = get_lr_multiplier(it)
    for pg, init_lr in zip(optimizer.param_groups, initial_lrs):
        pg['lr'] = init_lr * mult

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _reduce(mean_loss, loader):
    """Weighted all_reduce(SUM)/effective_world (see rq1 train.py)."""
    if not ddp:
        return mean_loss
    eff_world = getattr(loader, 'effective_world', ddp_world_size)
    eff_rank = ddp_rank % eff_world
    n_sharing = (ddp_world_size // eff_world) + (1 if eff_rank < ddp_world_size % eff_world else 0)
    t = torch.tensor(mean_loss / n_sharing, device=device)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
    return t.item() / eff_world

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in sorted(set(['train'] + config.val_splits)):
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            try:
                X, Y = get_batch(split)
            except FileNotFoundError:
                continue
            with ctx:
                _, loss, _ = model(X, Y)
            losses[k] = loss.item()
        loader = _train_loader if split == 'train' else _val_loaders.get(split)
        out[split] = _reduce(losses.mean().item(), loader)
    for ds_name, loader in _extra_val_loaders.items():
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            X, Y = next(loader)
            with ctx:
                _, loss, _ = model(X, Y)
            losses[k] = loss.item()
        out[ds_name] = _reduce(losses.mean().item(), loader)
    model.train()
    return out

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

X, Y = get_batch('train')
t0 = time.time()
local_iter_num = 0
running_mfu = -1.0
tokens_seen = iter_num * tokens_per_iter
_metrics_interval = (config.metrics_log_interval
                     if config.metrics_log_interval > 0 else config.log_interval)
val_history = {}  # step -> {split: loss}, saved into metrics.json

while True:
    apply_lr(iter_num)

    if iter_num % config.eval_interval == 0:
        losses = estimate_loss()
        if device_type == 'cuda':
            gc.collect()
            torch.cuda.empty_cache()
        if master_process:
            loss_msg = f"step {iter_num}:"
            for k, v in losses.items():
                loss_msg += f" {k}_loss={v:.4f}"
            print(loss_msg)
            val_history[iter_num] = {k: float(v) for k, v in losses.items()}

            current_val_loss = losses.get('val', next(iter(losses.values())))
            if tb_writer:
                for k, v in losses.items():
                    tb_writer.add_scalar(f'val/loss_{k}', v, iter_num)
            if train_csv:
                train_csv.write({'step': iter_num, 'val_loss': current_val_loss})

            if current_val_loss < best_val_loss or config.always_save_checkpoint:
                best_val_loss = min(best_val_loss, current_val_loss)
                if iter_num > 0:
                    ckpt = {
                        'model': raw_model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'config': config.to_dict(),
                        'iter_num': iter_num,
                        'best_val_loss': best_val_loss,
                    }
                    torch.save(ckpt, os.path.join(config.out_dir, 'ckpt.pt'))
                    print(f"Saved checkpoint at step {iter_num}")

    if iter_num == 0 and config.eval_only:
        break

    is_metrics_step = iter_num % _metrics_interval == 0

    for micro_step in range(config.gradient_accumulation_steps):
        if monitor is not None:
            monitor.armed = is_metrics_step and micro_step == 0
        if ddp:
            model.require_backward_grad_sync = (
                micro_step == config.gradient_accumulation_steps - 1)
        with ctx:
            logits, loss, _ = model(X, Y)
            loss = loss / config.gradient_accumulation_steps
        X, Y = get_batch('train')
        scaler.scale(loss).backward()
    if monitor is not None:
        monitor.armed = False

    if config.grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    tokens_seen += tokens_per_iter

    lossf = loss.item() * config.gradient_accumulation_steps
    lr_now = optimizer.param_groups[0]['lr']

    if iter_num % config.log_interval == 0 and master_process:
        if local_iter_num >= 5:
            mfu = raw_model.estimate_mfu(
                config.batch_size * config.gradient_accumulation_steps, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, "
              f"mfu {running_mfu*100:.2f}%, tokens {tokens_seen:,}")

    if is_metrics_step and master_process:
        if monitor is not None:
            monitor.flush(iter_num)
        if tb_writer:
            tb_writer.add_scalar('train/loss', lossf, iter_num)
            tb_writer.add_scalar('train/lr', lr_now, iter_num)
            tb_writer.add_scalar('train/mfu', running_mfu * 100, iter_num)
            tb_writer.add_scalar('train/tokens_seen', tokens_seen, iter_num)
            tb_writer.add_scalar('train/iter_time_ms', dt * 1000, iter_num)
            tb_writer.flush()
        if train_csv:
            train_csv.write({'step': iter_num, 'train_loss': lossf, 'lr': lr_now,
                             'mfu': running_mfu, 'tokens_seen': tokens_seen,
                             'dt_ms': dt * 1000})

    iter_num += 1
    local_iter_num += 1
    if iter_num > config.max_iters:
        break

# ---------------------------------------------------------------------------
# Cleanup + final metrics
# ---------------------------------------------------------------------------

final_losses = estimate_loss() if not config.eval_only else {}

if monitor is not None:
    monitor.close()
if ddp:
    destroy_process_group()

if master_process:
    def to_serializable(val):
        return val.item() if hasattr(val, 'item') else val

    metrics = {
        'residual_variant': config.residual_variant,
        'best_val_loss': to_serializable(best_val_loss),
        'iter_num': iter_num,
        'tokens_seen': tokens_seen,
        'total_params': total_params,
        'non_embedding_params': non_emb_params,
        'final_losses': {k: to_serializable(v) for k, v in final_losses.items()},
        'val_loss': to_serializable(final_losses.get('val', float('nan'))),
        'train_loss': to_serializable(final_losses.get('train', float('nan'))),
        'val_history': val_history,
        'config': config.to_dict(),
    }
    metrics_path = os.path.join(config.out_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics to {metrics_path}")
