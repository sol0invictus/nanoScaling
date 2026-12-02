"""
Looped vs. dense transformers at 125M (10 TPP) -- training script.

Standard nanoScaling loop (mirrors experiments/physics_residual/train.py) with:
  * LoopedGPT (prelude / shared core x r / coda), see looped_gpt.py
  * WSD (warmup-stable-decay) or cosine LR schedule, applied as a multiplier
    on every param group's initial LR (core_lr_mult is preserved)
  * fixed or sampled recurrence depth; the sampled r is a deterministic
    function of (iter, micro_step) so all DDP ranks agree
  * per-depth val loss (r in loop_eval_depths) at every eval_interval
  * latent-dynamics diagnostics per loop (logit lens, state delta, collapse)

Usage:
    python experiments/loop/train.py experiments/loop/configs/b125.yaml
    python experiments/loop/train.py experiments/loop/configs/b125.yaml --muon_lr=0.02
    torchrun --standalone --nproc_per_node=4 experiments/loop/train.py <cfg>

Outputs under {out_dir}: ckpt.pt, metrics.json, runs/ (TensorBoard),
logs/training.csv, logs/loops.csv, logs/depth.csv.
"""

import gc
import json
import math
import os
import pickle
import sys
import time
import warnings as _warnings
from contextlib import nullcontext

import numpy as np
import torch
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
for p in (project_root, current_dir):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.parametrization import apply_parametrization
from utils.data import get_batch as get_batch_fn, create_dataloader
from loop_config import LoopConfig
from looped_gpt import LoopedGPT


class SimpleCSV:
    """Append-mode, line-buffered CSV writer (safe to read mid-run)."""

    def __init__(self, path, columns):
        self.columns = list(columns)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.f = open(path, 'a', buffering=1)
        if new:
            self.f.write(','.join(self.columns) + '\n')

    def write(self, row):
        self.f.write(','.join(str(row.get(c, '')) for c in self.columns) + '\n')

    def close(self):
        self.f.close()


# ---------------------------------------------------------------------------
# Config (YAML + --key=value overrides)
# ---------------------------------------------------------------------------

config = LoopConfig()
for arg in sys.argv[1:]:
    if '=' not in arg:
        if arg.endswith(('.yaml', '.yml')):
            config = LoopConfig.from_yaml(arg)
            print(f"Loaded config from {arg}")
    else:
        assert arg.startswith('--'), f"Unknown argument format: {arg}"
        key, val = arg[2:].split('=', 1)
        obj = config
        while '.' in key:
            sub, key = key.split('.', 1)
            obj = getattr(obj, sub)
        t = type(getattr(obj, key))
        if t == list:
            # element type taken from the current default (ints for loop_eval_depths)
            cur = getattr(obj, key)
            et = type(cur[0]) if cur else str
            v = [et(s) for s in val.split(',') if s]
        elif t == bool:
            v = val.lower() == 'true'
        elif t in (int, float):
            v = t(val)
        else:
            v = val
        setattr(obj, key, v)
        print(f"Overriding config: {key} = {v}")
config.loop_eval_depths = [int(r) for r in config.loop_eval_depths]
PRE, CORE, CODA = config.resolve_layout()

# ---------------------------------------------------------------------------
# System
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
    ddp_rank, ddp_world_size = 0, 1
    master_process = True
    seed_offset = 0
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

if config.compile:
    import torch._dynamo
    # whole-model compile unrolls the loop: one graph per distinct r
    torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)

# ---------------------------------------------------------------------------
# Data (identical order across arms: same dataset, same seeds)
# ---------------------------------------------------------------------------

data_dir = os.path.join(project_root, 'data', config.dataset)
_rank_kw = dict(ddp_rank=ddp_rank, ddp_world_size=ddp_world_size)

_train_loader = create_dataloader('train', config, device_type, device, data_dir, **_rank_kw)
_val_loaders = {}
for _split in sorted(set(config.val_splits)):
    try:
        _val_loaders[_split] = create_dataloader(_split, config, device_type, device,
                                                 data_dir, **_rank_kw)
    except (ValueError, FileNotFoundError) as _e:
        _warnings.warn(f"Skipping data split '{_split}': {_e}")

_extra_val_loaders = {}
for _ds_path in config.val_datasets:
    _ds_abs = _ds_path if os.path.isabs(_ds_path) else os.path.join(project_root, _ds_path)
    _ds_key = os.path.basename(_ds_path.rstrip('/\\'))
    try:
        _extra_val_loaders[_ds_key] = create_dataloader('val', config, device_type, device,
                                                        _ds_abs, **_rank_kw)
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
        meta_vocab_size = pickle.load(f)['vocab_size']

# ---------------------------------------------------------------------------
# Model / optimizer
# ---------------------------------------------------------------------------

iter_num = 0
best_val_loss = 1e9

config.vocab_size = meta_vocab_size if meta_vocab_size is not None else 50304
model = LoopedGPT(config)
apply_parametrization(model, config)
model.to(device)

total_params = sum(p.numel() for p in model.parameters())
flops_per_tok = model.flops_per_token(config.loop_n_train)
print(f"Total parameters: {total_params:,}; train FLOPs/token (eff. depth "
      f"{model.effective_depth(config.loop_n_train)}): {flops_per_tok:.3e}")

scaler = torch.amp.GradScaler(device='cuda', enabled=(config.dtype == 'float16'))
optimizer = model.configure_optimizers(config.weight_decay, config.learning_rate,
                                       (config.beta1, config.beta2), device_type)
initial_lrs = [pg['lr'] for pg in optimizer.param_groups]

# keep an uncompiled, unwrapped handle for diagnostics (no collectives involved)
base_model = model
if config.compile:
    if config.loop_compile == 'block':
        model.compile_blocks()
    else:
        print("compiling the model...")
        model = torch.compile(model)

sampled = config.loop_sampling != 'fixed'
if ddp:
    unused = sampled or (config.loop_n_train == 1 and hasattr(base_model, 'w_inj'))
    model = DDP(model, device_ids=[ddp_local_rank], find_unused_parameters=unused)
raw_model = model.module if ddp else model

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

tb_writer = train_csv = loops_csv = depth_csv = None
if master_process:
    if config.tensorboard_log:
        from torch.utils.tensorboard import SummaryWriter
        tb_writer = SummaryWriter(log_dir=os.path.join(config.out_dir, 'runs',
                                                       config.tensorboard_run_name))
    csv_dir = os.path.join(config.out_dir, 'logs')
    train_csv = SimpleCSV(os.path.join(csv_dir, 'training.csv'),
                          ['step', 'train_loss', 'val_loss', 'lr', 'mfu', 'tokens_seen',
                           'flops_seen', 'dt_ms', 'n_loops', 'grad_norm'])
    loops_csv = SimpleCSV(os.path.join(csv_dir, 'loops.csv'),
                          ['step', 'loop', 'loss', 'delta_ratio', 'state_rms', 'token_cos',
                           'attn_ent_first', 'attn_ent_last', 'w_inj_dev'])
    depth_csv = SimpleCSV(os.path.join(csv_dir, 'depth.csv'),
                          ['step', 'n_loops', 'val_loss'])

# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------

def get_lr_multiplier(it):
    min_ratio = config.min_lr / config.learning_rate
    if it < config.warmup_iters:
        return (it + 1) / (config.warmup_iters + 1)
    if config.lr_schedule == 'wsd':
        decay_start = config.lr_decay_iters * (1.0 - config.wsd_decay_frac)
        if it <= decay_start:
            return 1.0
        if it >= config.lr_decay_iters:
            return min_ratio
        frac = (it - decay_start) / (config.lr_decay_iters - decay_start)
        return 1.0 - (1.0 - min_ratio) * frac
    if it > config.lr_decay_iters:
        return min_ratio
    ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    return min_ratio + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (1.0 - min_ratio)


def apply_lr(it):
    if not config.decay_lr:
        return
    mult = get_lr_multiplier(it)
    for pg, init_lr in zip(optimizer.param_groups, initial_lrs):
        pg['lr'] = init_lr * mult


def depth_for(it, micro):
    """Recurrence depth for this micro-step; identical on every rank."""
    if not sampled:
        return config.loop_n_train
    mean = config.loop_mean_depth
    if config.loop_depth_ramp_frac > 0:
        ramp = max(1.0, config.loop_depth_ramp_frac * config.max_iters)
        mean = 1.0 + (mean - 1.0) * min(1.0, it / ramp)
    rng = np.random.default_rng([1337, it, micro])
    sigma = config.loop_sigma
    tau = rng.normal(math.log(max(mean - 1.0, 1e-3)) - 0.5 * sigma ** 2, sigma)
    r = 1 + rng.poisson(math.exp(tau))     # Huginn-style Poisson-lognormal, r >= 1
    return int(min(max(r, 1), config.loop_max_depth))

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _reduce(mean_loss, loader):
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
    """Loss at the training depth (n_train) on every split / extra val set."""
    out = {}
    model.eval()
    r = config.loop_n_train
    for split in sorted(set(['train'] + config.val_splits)):
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            try:
                X, Y = get_batch(split)
            except FileNotFoundError:
                continue
            with ctx:
                _, loss, _ = model(X, Y, n_loops=r)
            losses[k] = loss.item()
        loader = _train_loader if split == 'train' else _val_loaders.get(split)
        out[split] = _reduce(losses.mean().item(), loader)
    for name, loader in _extra_val_loaders.items():
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            X, Y = next(loader)
            with ctx:
                _, loss, _ = model(X, Y, n_loops=r)
            losses[k] = loss.item()
        out[name] = _reduce(losses.mean().item(), loader)
    model.train()
    return out


@torch.no_grad()
def depth_sweep(n_batches=None):
    """Val loss for each r in loop_eval_depths on the *same* batches."""
    n_batches = n_batches or config.loop_depth_eval_iters
    split = 'val' if 'val' in _val_loaders else next(iter(_val_loaders), None)
    if split is None:
        return {}
    batches = [get_batch(split) for _ in range(n_batches)]
    loader = _val_loaders[split]
    out = {}
    model.eval()
    for r in config.loop_eval_depths:
        tot = 0.0
        for X, Y in batches:
            with ctx:
                _, loss, _ = model(X, Y, n_loops=r)
            tot += loss.item()
        out[r] = _reduce(tot / len(batches), loader)
    model.train()
    return out

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

X, Y = get_batch('train')
t0 = time.time()
local_iter_num = 0
running_mfu = -1.0
tokens_seen = 0
flops_seen = 0.0
_metrics_interval = config.metrics_log_interval or config.log_interval
val_history, depth_history = {}, {}
grad_norm = float('nan')

while True:
    apply_lr(iter_num)

    if iter_num % config.eval_interval == 0:
        losses = estimate_loss()
        sweep = depth_sweep() if config.loop_eval_depths else {}
        if device_type == 'cuda':
            gc.collect()
            torch.cuda.empty_cache()
        if master_process:
            print(f"step {iter_num}: " + ' '.join(f"{k}_loss={v:.4f}" for k, v in losses.items()))
            if sweep:
                print("  depth sweep: " + ' '.join(f"r={r}:{v:.4f}" for r, v in sweep.items()))
            val_history[iter_num] = {k: float(v) for k, v in losses.items()}
            depth_history[iter_num] = {int(r): float(v) for r, v in sweep.items()}
            cur_val = losses.get('val', next(iter(losses.values())))
            if tb_writer:
                for k, v in losses.items():
                    tb_writer.add_scalar(f'val/loss_{k}', v, iter_num)
                for r, v in sweep.items():
                    tb_writer.add_scalar(f'depth/val_loss_r{r}', v, iter_num)
            train_csv.write({'step': iter_num, 'val_loss': cur_val})
            for r, v in sweep.items():
                depth_csv.write({'step': iter_num, 'n_loops': r, 'val_loss': v})

            if cur_val < best_val_loss or config.always_save_checkpoint:
                best_val_loss = min(best_val_loss, cur_val)
                if iter_num > 0:
                    torch.save({'model': base_model.state_dict(),
                                'optimizer': optimizer.state_dict(),
                                'config': config.to_dict(),
                                'iter_num': iter_num,
                                'best_val_loss': best_val_loss},
                               os.path.join(config.out_dir, 'ckpt.pt'))
                    print(f"Saved checkpoint at step {iter_num}")

    if iter_num == 0 and config.eval_only:
        break

    is_metrics_step = iter_num % _metrics_interval == 0
    r_logged = config.loop_n_train

    for micro_step in range(config.gradient_accumulation_steps):
        r = depth_for(iter_num, micro_step)
        r_logged = r
        if ddp:
            model.require_backward_grad_sync = (
                micro_step == config.gradient_accumulation_steps - 1)
        with ctx:
            _, loss, _ = model(X, Y, n_loops=r)
            loss = loss / config.gradient_accumulation_steps
        flops_seen += (base_model.flops_per_token(r) * config.block_size
                       * config.batch_size * ddp_world_size)
        X, Y = get_batch('train')
        scaler.scale(loss).backward()

    if config.grad_clip != 0.0:
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip).item()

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
            mfu = base_model.estimate_mfu(config.batch_size * config.gradient_accumulation_steps,
                                          dt, n_loops=r_logged)
            running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, r={r_logged}, time {dt * 1000:.0f}ms, "
              f"mfu {running_mfu * 100:.2f}%, gnorm {grad_norm:.3f}, tokens {tokens_seen:,}")

    if is_metrics_step and master_process:
        if tb_writer:
            tb_writer.add_scalar('train/loss', lossf, iter_num)
            tb_writer.add_scalar('train/lr', lr_now, iter_num)
            tb_writer.add_scalar('train/grad_norm', grad_norm, iter_num)
            tb_writer.add_scalar('train/mfu', running_mfu * 100, iter_num)
            tb_writer.add_scalar('train/tokens_seen', tokens_seen, iter_num)
            tb_writer.add_scalar('train/n_loops', r_logged, iter_num)
            tb_writer.add_scalar('train/iter_time_ms', dt * 1000, iter_num)
        train_csv.write({'step': iter_num, 'train_loss': lossf, 'lr': lr_now,
                         'mfu': running_mfu, 'tokens_seen': tokens_seen,
                         'flops_seen': flops_seen, 'dt_ms': dt * 1000,
                         'n_loops': r_logged, 'grad_norm': grad_norm})
        if config.loop_diagnostics:
            dev = base_model.injection_deviation()
            for d in base_model.diagnostics(X, Y, n_loops=config.loop_n_train):
                loops_csv.write({'step': iter_num, 'w_inj_dev': dev, **d})
                if tb_writer:
                    for k in ('loss', 'delta_ratio', 'state_rms', 'token_cos',
                              'attn_ent_first', 'attn_ent_last'):
                        tb_writer.add_scalar(f"loop/{k}/l{d['loop']}", d[k], iter_num)
            if tb_writer:
                tb_writer.add_scalar('loop/w_inj_dev', dev, iter_num)
        if tb_writer:
            tb_writer.flush()

    iter_num += 1
    local_iter_num += 1
    if iter_num > config.max_iters:
        break

# ---------------------------------------------------------------------------
# Final eval + metrics.json
# ---------------------------------------------------------------------------

final_losses = estimate_loss() if not config.eval_only else {}
final_sweep = depth_sweep(n_batches=max(config.loop_depth_eval_iters, 40)) \
    if config.loop_eval_depths else {}

if master_process:
    # final checkpoint (eval_depth_sweep.py / probes.py load this)
    torch.save({'model': base_model.state_dict(), 'config': config.to_dict(),
                'iter_num': iter_num, 'best_val_loss': best_val_loss},
               os.path.join(config.out_dir, 'ckpt_final.pt'))
    metrics = {
        'arm': config.arm,
        'layout': {'prelude': PRE, 'core': CORE, 'coda': CODA,
                   'n_train': config.loop_n_train, 'injection': config.loop_injection},
        'best_val_loss': float(best_val_loss),
        'iter_num': iter_num,
        'tokens_seen': tokens_seen,
        'train_flops': flops_seen,
        'total_params': total_params,
        'effective_depth': base_model.effective_depth(config.loop_n_train),
        'final_losses': {k: float(v) for k, v in final_losses.items()},
        'val_loss': float(final_losses.get('val', float('nan'))),
        'train_loss': float(final_losses.get('train', float('nan'))),
        'final_depth_sweep': {int(r): float(v) for r, v in final_sweep.items()},
        'w_inj_deviation': base_model.injection_deviation(),
        'val_history': val_history,
        'depth_history': depth_history,
        'config': config.to_dict(),
    }
    with open(os.path.join(config.out_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"Saved metrics to {os.path.join(config.out_dir, 'metrics.json')}")
    for c in (train_csv, loops_csv, depth_csv):
        if c:
            c.close()

if ddp:
    destroy_process_group()
