"""Common library for the gradient-variance study.

Implements the canonical methodology agreed across Phase 1 / 3 / 4 / Appendix E:
  - 2-term fit:    Tr(Cov)*B = sigma_h^2 / S + sigma_ch^2 * (1 - 1/S)
  - 3-term fit:    +  sigma_bd^2 * nu / S
  - Window:        S in [256, S_train]; B in B_SET (default {16, 32}).
  - Standard errors via cov = sigma2 * (X^T X)^-1.
  - S* = sigma_h^2 / sigma_ch^2 propagated by delta method.
  - mu^2 read from the 'mu_sq_total' field of measurement JSONs.

Public API:
  load_measurement_json(path)
  fit_2term(pts, S_train, B_SET=DEFAULT_B_SET)
  fit_3term(runs_data, B_SET=DEFAULT_B_SET)   # multi-run with different nu
  collect_phase1(data_dir, runs)              # early/mid/late labels
  collect_trajectory(data_dir, runs)          # step{N} dirs
  iter_panels(panels_dict)                    # uniform iterator

Common data layout assumptions:
  - Each run has a {run}_trajectory/step{N}/noise_v2_{run}.json
    OR for Phase 1: noise_results/noise_v2_{run}_{label}.json (label in early|mid|late)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_B_SET: Tuple[int, ...] = (16, 32)
MEAN_DOC = {"fineweb": 1115, "gutenberg": 84841, "books": 1115, "fineweb_edu": 1115}


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------


def load_measurement_json(path: str) -> Dict:
    """Returns the raw JSON object."""
    with open(path) as f:
        return json.load(f)


def points_from_json(d: Dict) -> List[Tuple[int, int, float]]:
    """Returns list of (B, S, trace_cov_total)."""
    return [(m["B"], m["S"], m["trace_cov_total"]) for m in d["measurements"].values()]


def mu_sq_at(d: Dict, S_target: int, B_target: int = 32) -> Optional[float]:
    """Returns mu_sq_total for the cell closest to (B_target, S_target)."""
    cells = [(m["B"], m["mu_sq_total"]) for m in d["measurements"].values()
             if m["S"] == S_target and "mu_sq_total" in m]
    if not cells:
        return None
    cells.sort(key=lambda x: abs(x[0] - B_target))
    return float(cells[0][1])


def nu_of(corpus: str, S: int) -> float:
    """nu = max(0, S/mean_doc - 1). Document boundary density."""
    mean_doc = MEAN_DOC.get(corpus, MEAN_DOC["fineweb"])
    return max(0.0, S / mean_doc - 1.0)


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


@dataclass
class Fit2Term:
    sigma_h2: float
    se_h2: float
    sigma_ch2: float
    se_ch2: float
    S_star: Optional[float]
    S_star_SE: Optional[float]
    r2: float
    n: int
    S_used: List[float]
    Y_used: List[float]


@dataclass
class Fit3Term:
    sigma_h2: float
    se_h2: float
    sigma_ch2: float
    se_ch2: float
    sigma_bd2: float
    se_bd2: float
    r2: float
    n: int
    cond: float
    corr_1S_nuS: float
    t_bd2: float


def fit_2term(pts: Sequence[Tuple[int, int, float]],
              S_train: int,
              s_min: int = 256,
              B_SET: Tuple[int, ...] = DEFAULT_B_SET) -> Optional[Fit2Term]:
    use = [(B, S, tc) for B, S, tc in pts if B in B_SET and s_min <= S <= S_train]
    if len(use) < 3:
        return None
    S = np.array([p[1] for p in use], dtype=float)
    Y = np.array([p[2] * p[0] for p in use], dtype=float)
    X = np.stack([1 / S, 1 - 1 / S], axis=1)
    sol, *_ = np.linalg.lstsq(X, Y, rcond=None)
    yhat = X @ sol
    ss_res = float(np.sum((Y - yhat) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    dof = len(Y) - 2
    if dof > 0:
        sigma2 = ss_res / dof
        cov = sigma2 * np.linalg.inv(X.T @ X)
        se = np.sqrt(np.diag(cov))
    else:
        cov = np.zeros((2, 2))
        se = np.array([np.nan, np.nan])
    sh2, sch2 = float(sol[0]), float(sol[1])
    sstar, sstar_se = None, None
    if sch2 > 0 and not np.any(np.isnan(se)):
        sstar = sh2 / sch2
        var_sstar = sstar ** 2 * (cov[0, 0] / sh2 ** 2 + cov[1, 1] / sch2 ** 2
                                   - 2 * cov[0, 1] / (sh2 * sch2))
        sstar_se = float(np.sqrt(max(var_sstar, 0)))
    return Fit2Term(
        sigma_h2=sh2, se_h2=float(se[0]),
        sigma_ch2=sch2, se_ch2=float(se[1]),
        S_star=sstar, S_star_SE=sstar_se,
        r2=float(r2), n=len(Y),
        S_used=S.tolist(), Y_used=Y.tolist(),
    )


def fit_3term(runs_data: Sequence[Tuple[List[Tuple[int, int, float]], float, int]],
              s_min: int = 256,
              B_SET: Tuple[int, ...] = DEFAULT_B_SET) -> Optional[Fit3Term]:
    """runs_data: list of (pts, nu, S_train).
    Pools all (run, B, S) cells with B in B_SET and s_min <= S <= S_train.
    Fits the basis {1/S, 1 - 1/S, nu/S}."""
    Xr, Y = [], []
    for pts, nu, S_train in runs_data:
        for B, S, tc in pts:
            if B not in B_SET or S < s_min or S > S_train:
                continue
            Xr.append([1 / S, 1 - 1 / S, nu / S])
            Y.append(tc * B)
    if len(Y) < 4:
        return None
    X = np.array(Xr); Y = np.array(Y)
    sol, *_ = np.linalg.lstsq(X, Y, rcond=None)
    yhat = X @ sol
    ss_res = float(np.sum((Y - yhat) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y)) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 1.0
    dof = len(Y) - 3
    if dof <= 0:
        return None
    sigma2 = ss_res / dof
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    cond = float(np.linalg.cond(X))
    corr = float(np.corrcoef(X[:, 0], X[:, 2])[0, 1])
    t_bd2 = float(sol[2] / max(se[2], 1e-9))
    return Fit3Term(
        sigma_h2=float(sol[0]), se_h2=float(se[0]),
        sigma_ch2=float(sol[1]), se_ch2=float(se[1]),
        sigma_bd2=float(sol[2]), se_bd2=float(se[2]),
        r2=r2, n=len(Y), cond=cond,
        corr_1S_nuS=corr, t_bd2=t_bd2,
    )


# ---------------------------------------------------------------------------
# Trajectory collectors
# ---------------------------------------------------------------------------


@dataclass
class CkptResult:
    run: str
    S_train: int
    B_train: int
    label: str        # 'early', 'mid', 'late', 'step{N}'
    step: int         # checkpoint_iter
    fit: Fit2Term
    mu_sq_S_train: Optional[float]
    mu_sq_S1024: Optional[float]


def collect_phase1(data_dir: str,
                    runs: Sequence[Tuple[str, int, int]]) -> List[CkptResult]:
    """Phase 1 layout: noise_v2_{run}_{early,mid,late}.json directly in data_dir."""
    out: List[CkptResult] = []
    for run_name, S_train, B_train in runs:
        for label in ("early", "mid", "late"):
            p = os.path.join(data_dir, f"noise_v2_{run_name}_{label}.json")
            if not os.path.isfile(p):
                continue
            d = load_measurement_json(p)
            r = fit_2term(points_from_json(d), S_train)
            if r is None:
                continue
            out.append(CkptResult(
                run=run_name, S_train=S_train, B_train=B_train,
                label=label, step=int(d.get("checkpoint_iter", -1)),
                fit=r,
                mu_sq_S_train=mu_sq_at(d, S_train),
                mu_sq_S1024=mu_sq_at(d, 1024),
            ))
    return out


def collect_trajectory(data_dir: str,
                        runs: Sequence[Tuple[str, int, int]]) -> List[CkptResult]:
    """Trajectory layout: tries 3 patterns in order:
      1. {data_dir}/{run}_trajectory/step{N}/noise_v2_{run}.json     (Phase 3/4 350M layout)
      2. {data_dir}/{run}/noise/noise_v2_{run}_step{N}.json           (1B layout)
      3. {data_dir}/{run}_trajectory/noise_v2_{run}_step{N}.json      (alt flat layout)
    """
    out: List[CkptResult] = []
    for run_name, S_train, B_train in runs:
        n_added_for_run = 0

        # Pattern 1: {run}_trajectory/step{N}/noise_v2_{run}.json
        base1 = os.path.join(data_dir, f"{run_name}_trajectory")
        if os.path.isdir(base1):
            step_dirs = sorted([d for d in os.listdir(base1) if d.startswith("step")],
                                key=lambda d: int(d.replace("step", "")))
            for sd in step_dirs:
                step = int(sd.replace("step", ""))
                p = os.path.join(base1, sd, f"noise_v2_{run_name}.json")
                if not os.path.isfile(p): continue
                d = load_measurement_json(p)
                r = fit_2term(points_from_json(d), S_train)
                if r is None: continue
                out.append(CkptResult(
                    run=run_name, S_train=S_train, B_train=B_train,
                    label=f"step{step}", step=step, fit=r,
                    mu_sq_S_train=mu_sq_at(d, S_train),
                    mu_sq_S1024=mu_sq_at(d, 1024),
                ))
                n_added_for_run += 1
        if n_added_for_run > 0:
            continue

        # Pattern 2: {run}/noise/noise_v2_{run}_step{N}.json (1B layout)
        base2 = os.path.join(data_dir, run_name, "noise")
        if os.path.isdir(base2):
            for fn in sorted(os.listdir(base2)):
                m = re.match(rf"^noise_v2_{re.escape(run_name)}_step(\d+)\.json$", fn)
                if not m or "detail" in fn: continue
                step = int(m.group(1))
                p = os.path.join(base2, fn)
                d = load_measurement_json(p)
                r = fit_2term(points_from_json(d), S_train)
                if r is None: continue
                out.append(CkptResult(
                    run=run_name, S_train=S_train, B_train=B_train,
                    label=f"step{step}", step=step, fit=r,
                    mu_sq_S_train=mu_sq_at(d, S_train),
                    mu_sq_S1024=mu_sq_at(d, 1024),
                ))
                n_added_for_run += 1
        if n_added_for_run > 0:
            continue

        # Pattern 3: {run}_trajectory/noise_v2_{run}_step{N}.json (flat alt)
        if os.path.isdir(base1):
            for fn in sorted(os.listdir(base1)):
                m = re.match(rf"^noise_v2_{re.escape(run_name)}_step(\d+)\.json$", fn)
                if not m or "detail" in fn: continue
                step = int(m.group(1))
                p = os.path.join(base1, fn)
                d = load_measurement_json(p)
                r = fit_2term(points_from_json(d), S_train)
                if r is None: continue
                out.append(CkptResult(
                    run=run_name, S_train=S_train, B_train=B_train,
                    label=f"step{step}", step=step, fit=r,
                    mu_sq_S_train=mu_sq_at(d, S_train),
                    mu_sq_S1024=mu_sq_at(d, 1024),
                ))
    return out


def collect_phase1_with_b_train_inferred(data_dir: str,
                                          B_TRAIN_BY_RUN: Optional[Dict[str, int]] = None
                                          ) -> List[CkptResult]:
    """Auto-discover all noise_v2_*.json files in a Phase-1 layout."""
    if B_TRAIN_BY_RUN is None:
        B_TRAIN_BY_RUN = {}
    out: List[CkptResult] = []
    if not os.path.isdir(data_dir):
        return out
    for f in sorted(os.listdir(data_dir)):
        m = re.match(r"^noise_v2_(s(\d+)_b(\d+))_(early|mid|late)\.json$", f)
        if not m:
            continue
        run_name = m.group(1)
        S_train = int(m.group(2))
        B_train = int(m.group(3))
        label = m.group(4)
        p = os.path.join(data_dir, f)
        d = load_measurement_json(p)
        r = fit_2term(points_from_json(d), S_train)
        if r is None:
            continue
        out.append(CkptResult(
            run=run_name, S_train=S_train, B_train=B_train,
            label=label, step=int(d.get("checkpoint_iter", -1)),
            fit=r,
            mu_sq_S_train=mu_sq_at(d, S_train),
            mu_sq_S1024=mu_sq_at(d, 1024),
        ))
    return out


# ---------------------------------------------------------------------------
# Pretty-printing helpers
# ---------------------------------------------------------------------------


def fmt_ckpt_table(rows: Sequence[CkptResult],
                    panel_label: str = "",
                    corpus: str = "fineweb") -> str:
    out = []
    out.append("=" * 130)
    if panel_label:
        out.append(f"Panel: {panel_label}")
    out.append(f"{'run':<14} {'B_t':>4} {'S_t':>5} {'nu':>5} {'ckpt':>8} {'iter':>6}  "
                f"{'sh2':>10}{'+-':>5}  {'sch2':>9}{'+-':>5}  {'S*':>6}{'+-':>5}  {'mu^2':>7}  {'R2':>5} {'n':>2}")
    out.append("-" * 130)
    for r in rows:
        nu = nu_of(corpus, r.S_train)
        f = r.fit
        sstar_s = f"{f.S_star:>6.0f}" if f.S_star else "   n/a"
        sstar_se = f"+-{f.S_star_SE:.0f}".rjust(5) if f.S_star_SE else "  n/a"
        mu_s = f"{r.mu_sq_S_train:>7.3f}" if r.mu_sq_S_train is not None else "    n/a"
        out.append(f"  {r.run:<14} {r.B_train:>4} {r.S_train:>5} {nu:>5.2f} {r.label:>8} {r.step:>6}  "
                    f"{f.sigma_h2:>10.0f} +-{f.se_h2:>3.0f}  {f.sigma_ch2:>9.2f} +-{f.se_ch2:>3.1f}  "
                    f"{sstar_s} {sstar_se}  {mu_s}  {f.r2:>5.3f} {f.n:>2}")
    return "\n".join(out)


def rows_to_dicts(rows: Sequence[CkptResult]) -> List[Dict]:
    """Return JSON-friendly dicts for export."""
    return [{
        "run": r.run, "S_train": r.S_train, "B_train": r.B_train,
        "label": r.label, "step": r.step,
        "sigma_h2": r.fit.sigma_h2, "se_h2": r.fit.se_h2,
        "sigma_ch2": r.fit.sigma_ch2, "se_ch2": r.fit.se_ch2,
        "S_star": r.fit.S_star, "S_star_SE": r.fit.S_star_SE,
        "r2": r.fit.r2, "n": r.fit.n,
        "mu_sq_S_train": r.mu_sq_S_train,
        "mu_sq_S1024": r.mu_sq_S1024,
    } for r in rows]
