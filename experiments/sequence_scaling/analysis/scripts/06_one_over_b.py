"""The 1/B law (Sec. 3.2, Fig. 2), from the sweeps written by scripts/measure_oneb.sh.

For every measurement file in $MEAS_ROOT/oneb/ and every S_meas, prints the
per-sample noise Tr(Cov)*B normalized to its mean over B <= 32 (Fig. 2b). Under
the 1/B law this is 1 at every B. Also prints the B=16 vs B=32 agreement used to
justify the fit window B in {16, 32}.

Paper: flat to within ~5% for B <= 32; B=16 and B=32 within +-7% of their average;
per-sample noise rises at large B (in the original high-B sweep: +10..45% at B=64
and +15..64% at B >= 128, largest at long S_meas).

    python analysis/scripts/06_one_over_b.py $MEAS_ROOT
"""
import argparse
import collections
import glob
import json
import os

import numpy as np


def load_sweep(path):
    m = json.load(open(path))["measurements"]
    by_s = collections.defaultdict(dict)
    for c in m.values():
        by_s[c["S"]][c["B"]] = c["trace_cov_total"] * c["B"]  # per-sample noise
    return by_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meas_root", nargs="?", default=os.environ.get("MEAS_ROOT", "measurements"))
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.meas_root, "oneb", "*.json")))
    if not files:
        raise SystemExit(f"no sweeps in {a.meas_root}/oneb/ (run scripts/measure_oneb.sh)")

    all_B = sorted({b for f in files for s in load_sweep(f).values() for b in s})
    dev = collections.defaultdict(list)  # B -> [ratio - 1]
    pair = []
    print("Tr(Cov)*B / mean over B<=32")
    print(f"{'file':<44}{'S':>6}" + "".join(f"{b:>7}" for b in all_B))
    for f in files:
        for S, row in sorted(load_sweep(f).items()):
            ref = [v for b, v in row.items() if b <= 32]
            if not ref:
                continue
            ref = np.mean(ref)
            r = {b: v / ref for b, v in row.items()}
            cells = "".join(f"{r[b]:>7.3f}" if b in r else f"{'':>7}" for b in all_B)
            print(f"{os.path.basename(f)[:43]:<44}{S:>6}{cells}")
            for b, v in r.items():
                dev[b].append(v - 1)
            if 16 in row and 32 in row:
                pair.append(abs(row[16] - row[32]) / (row[16] + row[32]))

    print("\ndeviation from the 1/B law by batch size (over all files and S_meas):")
    for b in sorted(dev):
        d = np.array(dev[b])
        print(f"  B={b:<4} median {np.median(d):+6.1%}   range {d.min():+6.1%} .. {d.max():+6.1%}   (n={len(d)})")
    if pair:
        print(f"B=16 vs B=32: max deviation from their average = {max(pair):.1%}")


if __name__ == "__main__":
    main()
