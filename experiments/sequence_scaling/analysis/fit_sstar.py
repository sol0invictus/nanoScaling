"""Fit the two-term decomposition to every measured checkpoint, in both frames.

    Tr(Cov)*B = sigma_h^2/S + sigma_ch^2 (1 - 1/S),     S* = sigma_h^2 / sigma_ch^2

gradient frame: Y = trace_cov_total * B                  -> sigma_h^2, sigma_ch^2, S*_grad
AdamW frame:    Y = trace_cov_total_precond_adamw * B    -> sigma~_h^2, sigma~_ch^2, S*_adam

OLS over B in {16,32} and S in [s_min, S_train]; standard errors from the OLS
covariance, delta-method SE on S* (lib_noise.fit_2term). Also reports the noise
scale B_crit = Tr(Sigma)/||mu||^2 at (B=32, S=S_train) in both frames.

Windows (paper App. D), chosen per frame with --window_grad / --window_adam:
  dense     s_min = 256                                     (S*_grad trajectories, Figs. 3/9/10)
  xsection  s_min = max(1024, S_train/4)                    (single-checkpoint gradient cross-sections)
  adamw     s_min = max(256, S_train/4) if S_train<=1024 else 1024   (canonical S*_adam, Table 5/Fig. 6)
  <int>     explicit s_min
Defaults: --window_grad dense --window_adam adamw.

Input layout (what scripts/measure_all.sh writes):
  $MEAS_ROOT/<panel>/<run>_trajectory/step<N>/noise_v2_<run>.json

Usage:
  python analysis/fit_sstar.py $MEAS_ROOT                       # all panels
  python analysis/fit_sstar.py $MEAS_ROOT --panel 350m_40tpp --final_only
  python analysis/fit_sstar.py $MEAS_ROOT --csv fits.csv
"""

import argparse
import csv
import glob
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from lib_noise import fit_2term  # noqa: E402

import json  # noqa: E402

MEAN_DOC = {"gutenberg": 84_841}  # tokens; everything else is FineWeb-Edu
FINEWEB_MEAN_DOC = 1_115


def nu(panel, S):
    ell = MEAN_DOC["gutenberg"] if "gutenberg" in panel else FINEWEB_MEAN_DOC
    return max(0.0, S / ell - 1.0)


def find_files(root, panel_filter=None):
    pat = re.compile(r"(?P<run>[^/]+)_trajectory/step(?P<step>\d+)/noise_v2_(?P=run)\.json$")
    for path in sorted(glob.glob(os.path.join(root, "*", "*_trajectory", "step*", "noise_v2_*.json"))):
        rel = os.path.relpath(path, root)
        panel = rel.split(os.sep)[0]
        m = pat.search(rel.replace(os.sep, "/"))
        if not m or (panel_filter and panel not in panel_filter):
            continue
        yield panel, m["run"], int(m["step"]), path


def s_min_for(window, S_train):
    if window == "dense":
        return 256
    if window == "xsection":
        return max(1024, S_train // 4)
    if window == "adamw":
        return max(256, S_train // 4) if S_train <= 1024 else 1024
    return int(window)


def points(d, field):
    return [(m["B"], m["S"], m[field]) for m in d["measurements"].values() if field in m]


def bcrit(d, S, tc_field, mu_field, B_target=32):
    cells = [m for m in d["measurements"].values() if m["S"] == S and tc_field in m and mu_field in m]
    if not cells:
        return None
    m = min(cells, key=lambda c: abs(c["B"] - B_target))
    return m[tc_field] * m["B"] / m[mu_field] if m[mu_field] > 0 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("meas_root")
    ap.add_argument("--panel", nargs="*", default=None)
    ap.add_argument("--window_grad", default="dense")
    ap.add_argument("--window_adam", default="adamw")
    ap.add_argument("--s_max", type=int, default=0,
                    help="cap the fit at S <= s_max (Table 8 masking comparison uses --window_adam 256 --s_max 1024)")
    ap.add_argument("--final_only", action="store_true", help="only the last measured step of each run")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rows = []
    for panel, run, step, path in find_files(args.meas_root, args.panel):
        d = json.load(open(path))
        S_train = int(d["training_S"])
        row = dict(panel=panel, run=run, S_train=S_train, nu=round(nu(panel, S_train), 2), step=step)
        for frame, tc, mu, win in [("grad", "trace_cov_total", "mu_sq_total", args.window_grad),
                                   ("adam", "trace_cov_total_precond_adamw", "mu_sq_total_precond_adamw", args.window_adam)]:
            s_min = s_min_for(win, S_train)
            f = fit_2term(points(d, tc), min(S_train, args.s_max) if args.s_max else S_train, s_min=s_min)
            row.update({f"sigma_h2_{frame}": f and f.sigma_h2, f"sigma_ch2_{frame}": f and f.sigma_ch2,
                        f"S_star_{frame}": f and f.S_star, f"S_star_SE_{frame}": f and f.S_star_SE,
                        f"R2_{frame}": f and f.r2, f"n_{frame}": f and f.n,
                        f"B_crit_{frame}": bcrit(d, S_train, tc, mu)})
        rows.append(row)

    if args.final_only:
        last = {}
        for r in rows:
            k = (r["panel"], r["run"])
            if k not in last or r["step"] > last[k]["step"]:
                last[k] = r
        rows = list(last.values())

    def fmt(v, w=9, p=0):
        if v is None:
            return f"{'-':>{w}}"
        return f"{v:>{w}.{p}f}" if isinstance(v, float) else f"{v:>{w}}"

    hdr = (f"{'panel':<22}{'run':<20}{'step':>7}{'nu':>6} | {'sig_h2':>9}{'sig_ch2':>9}{'S*_grad':>9}{'R2':>6}"
           f"{'Bcrit':>7} | {'S*_adam':>9}{'R2':>6}{'Bcrit_a':>8}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['panel']:<22}{r['run']:<20}{r['step']:>7}{r['nu']:>6.2f} | "
              f"{fmt(r['sigma_h2_grad'])}{fmt(r['sigma_ch2_grad'], 9, 2)}{fmt(r['S_star_grad'])}"
              f"{fmt(r['R2_grad'], 6, 2)}{fmt(r['B_crit_grad'], 7, 1)} | "
              f"{fmt(r['S_star_adam'])}{fmt(r['R2_adam'], 6, 2)}{fmt(r['B_crit_adam'], 8, 1)}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
