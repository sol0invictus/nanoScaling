"""Config for the physics_residual study: ExperimentConfig + variant fields.

Loaded from YAML exactly like the base class (from_yaml is inherited); CLI
--key=value overrides work through the standard train.py override loop.
"""

import os
import sys
from dataclasses import dataclass

_here = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_here))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from utils.config import ExperimentConfig


@dataclass
class PhysicsResidualConfig(ExperimentConfig):
    # Which residual-stream variant to train (see models_residual.VARIANTS)
    residual_variant: str = 'baseline'

    # canon: which positions get a causal depthwise conv
    #   a = attention input, b = q/k/v, c = mlp input, d = mlp hidden
    canon_positions: str = 'abcd'
    canon_kernel: int = 4

    # laurel: rank of the learned low-rank residual
    laurel_rank: int = 32

    # layerscale: initial per-channel branch gain
    ls_init: float = 0.1

    # hyper-connections: expansion rate n and dynamic (per-token) weights
    hc_expand_rate: int = 4
    hc_dynamic: bool = True

    # residual-stream monitor (per-block norms / update ratios / cos sim),
    # logged every metrics_log_interval steps on the master process
    residual_monitor: bool = True
