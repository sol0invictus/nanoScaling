"""Config for the looped-vs-dense study: ExperimentConfig + loop fields.

Layer bookkeeping: n_layer = loop_prelude + loop_core + loop_coda is the number
of *unique* transformer blocks. loop_core = 0 is shorthand for
"n_layer - prelude - coda". The dense baseline A125 is expressed as
prelude=0, core=n_layer, coda=0, n_train=1 (one pass, no injection).
"""

import os
import sys
from dataclasses import dataclass, field
from typing import List

_here = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_here))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from utils.config import ExperimentConfig


@dataclass
class LoopConfig(ExperimentConfig):
    arm: str = 'a125'                  # label only (a125 / b125 / o125 / c125 / ablation name)

    # --- scope -------------------------------------------------------------
    loop_prelude: int = 0              # unique blocks before the loop
    loop_core: int = 0                 # shared blocks run n_train times (0 = n_layer - prelude - coda)
    loop_coda: int = 0                 # unique blocks after the loop
    loop_n_train: int = 1              # r used for training (fixed depth)

    # --- recipe (proposal §5.3) -------------------------------------------
    loop_injection: str = 'linear'     # 'linear' ([I||0] init) | 'additive' | 'diag' (Parcae) | 'none'
    loop_state_norm: bool = True       # RMSNorm on the state entering each loop (R3)
    loop_resid_scale: bool = True      # multiply shared-block branches by 1/n_train (R5)
    loop_core_lr_mult: float = 1.0     # LR multiplier on shared-core params (R13b)
    loop_checkpoint: bool = True       # activation checkpointing per loop (R10)
    loop_compile: str = 'model'        # 'model' (unrolled graph) | 'block' (compile each block; no recompiles when r changes)

    # reference Muon shape scaling max(1, rows/cols)**0.5 (repo's optimizers/muon.py lacks it)
    muon_shape_scale: bool = True

    # --- stability stack applied to EVERY arm including dense (§5.1) -------
    qk_norm: bool = True
    z_loss: float = 1e-4
    sandwich_norm: bool = False        # R4 ablation: extra RMSNorm on each branch output

    # --- depth sampling (Phase 4; 'fixed' for the main runs) ---------------
    loop_sampling: str = 'fixed'       # 'fixed' | 'poisson_lognormal'
    loop_mean_depth: float = 4.0
    loop_max_depth: int = 8
    loop_sigma: float = 0.5            # lognormal sigma (Huginn)
    loop_bptt: int = 0                 # 0 = full backprop; k = grad only through last k loops
    loop_depth_ramp_frac: float = 0.0  # linearly ramp mean depth 1->mean over this fraction of training

    # --- schedule ----------------------------------------------------------
    lr_schedule: str = 'wsd'           # 'wsd' | 'cosine'
    wsd_decay_frac: float = 0.2        # fraction of training spent in the linear decay to min_lr

    # --- evaluation / diagnostics -----------------------------------------
    loop_eval_depths: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    loop_depth_eval_iters: int = 10    # batches per depth in the in-training depth sweep
    loop_diagnostics: bool = True      # logit-lens / state dynamics, every metrics_log_interval

    def resolve_layout(self):
        """Return (prelude, core, coda) with core filled in and sanity-checked."""
        core = self.loop_core or (self.n_layer - self.loop_prelude - self.loop_coda)
        assert core > 0, "loop core must contain at least one block"
        assert self.loop_prelude + core + self.loop_coda == self.n_layer, (
            f"prelude({self.loop_prelude}) + core({core}) + coda({self.loop_coda}) "
            f"!= n_layer({self.n_layer})")
        return self.loop_prelude, core, self.loop_coda
