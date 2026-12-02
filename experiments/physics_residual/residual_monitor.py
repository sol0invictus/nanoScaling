"""Residual-stream physics measurements for the physics_residual study.

ResidualStreamMonitor hooks every transformer block and, on armed steps,
records per block:

  norm_in       mean token L2 norm of the block input
  norm_out      mean token L2 norm of the block output
  update_ratio  mean ||x_out - x_in|| / ||x_in||   (block contribution size)
  cos_io        mean cosine similarity between input and output tokens
                (how much the block rotates the stream vs. passes it through)

Logged to TensorBoard under residual/* and to {csv_dir}/residual.csv in long
format (one row per layer per logged step). For the 'hyper' variant the
(B, T, n, C) streams tensor is averaged over n before computing stats.

Usage in the training loop:
    monitor.armed = True      # before the first micro-step of a metrics iter
    ... forward ...
    monitor.armed = False
    monitor.flush(step)       # after the iteration

Arming only on metrics steps keeps the overhead (a few reductions + .item()
syncs per block) off the hot path.
"""

import os

import torch
import torch.nn.functional as F


class SimpleCSV:
    """Append-mode, line-buffered CSV writer (safe to read mid-run)."""

    def __init__(self, path: str, columns):
        self.columns = list(columns)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        self.f = open(path, 'a', buffering=1)
        if new:
            self.f.write(','.join(self.columns) + '\n')

    def write(self, row: dict):
        self.f.write(','.join(str(row.get(c, '')) for c in self.columns) + '\n')

    def close(self):
        self.f.close()


class ResidualStreamMonitor:

    def __init__(self, model, tb_writer=None, csv_dir=None):
        self.tb = tb_writer
        self.armed = False
        self._inputs = {}
        self._records = {}   # layer_idx -> list of stat dicts
        self._handles = []
        self.csv = None
        if csv_dir is not None:
            self.csv = SimpleCSV(
                os.path.join(csv_dir, 'residual.csv'),
                ['step', 'layer', 'norm_in', 'norm_out', 'update_ratio', 'cos_io'])
        for i, block in enumerate(model.transformer.h):
            self._handles.append(
                block.register_forward_pre_hook(self._make_pre(i)))
            self._handles.append(
                block.register_forward_hook(self._make_post(i)))

    def _make_pre(self, idx):
        def hook(module, args):
            if self.armed:
                self._inputs[idx] = args[0]
        return hook

    def _make_post(self, idx):
        def hook(module, args, output):
            if not self.armed:
                return
            x_in = self._inputs.pop(idx, None)
            if x_in is None:
                return
            x_out = output[0] if isinstance(output, tuple) else output
            with torch.no_grad():
                xi = x_in.float()
                xo = x_out.float()
                if xi.dim() == 4:   # hyper streams (B,T,n,C)
                    xi = xi.mean(dim=2)
                if xo.dim() == 4:
                    xo = xo.mean(dim=2)
                ni = xi.norm(dim=-1)
                no = xo.norm(dim=-1)
                upd = (xo - xi).norm(dim=-1)
                cos = F.cosine_similarity(xi, xo, dim=-1)
                rec = dict(
                    norm_in=ni.mean().item(),
                    norm_out=no.mean().item(),
                    update_ratio=(upd / (ni + 1e-8)).mean().item(),
                    cos_io=cos.mean().item(),
                )
            self._records.setdefault(idx, []).append(rec)
        return hook

    def flush(self, step: int):
        """Average any captured records, write them out, and reset."""
        if not self._records:
            return
        last_norm_out = first_norm_out = None
        for idx in sorted(self._records):
            recs = self._records[idx]
            avg = {k: sum(r[k] for r in recs) / len(recs) for k in recs[0]}
            if self.tb:
                for k, v in avg.items():
                    self.tb.add_scalar(f'residual/{k}/layer_{idx:02d}', v, step)
            if self.csv:
                self.csv.write({'step': step, 'layer': idx, **avg})
            if first_norm_out is None:
                first_norm_out = avg['norm_out']
            last_norm_out = avg['norm_out']
        if self.tb and first_norm_out:
            self.tb.add_scalar('residual/norm_growth_last_over_first',
                               last_norm_out / first_norm_out, step)
        self._records = {}
        self._inputs = {}

    def close(self):
        for h in self._handles:
            h.remove()
        if self.csv:
            self.csv.close()
