"""Masking mechanism (App. "The masking mechanism", Tables 18 and 19).

350M @ 40 TPP, masked (350m_40tpp_docmask) vs unmasked (350m_40tpp), matched steps.

Table 18 (per parameter group, final checkpoint, step 26000):
    noise  = by-group Tr(Cov) at B in {16,32}, S in {64,128,256}   (sigma_h^2-dominated)
    signal = by-group ||mu||^2 at B in {16,32}, S = S_train
    Entries are masked/unmasked ratios of the means pooled over the four S_train runs.

Table 19 (trajectory, totals): at each matched step, the masked/unmasked ratio of the
    two-term sigma_h^2 and sigma_ch^2 (s_min = 256) and of ||mu||^2 at S_train,
    averaged over the four S_train runs.

    python analysis/scripts/05_masking_mechanism.py $MEAS_ROOT
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib_noise import fit_2term, load_measurement_json, points_from_json  # noqa: E402

RUNS = [("s1024_b512", 1024), ("s2048_b256", 2048), ("s4096_b128", 4096), ("s8192_b64", 8192)]
STEPS = [4000, 8000, 12000, 16000, 20000, 24000, 26000]
GROUPS = ["mlp_proj", "attention_qkv", "mlp_fc", "attention_proj", "embedding", "layernorm"]
FIT_B = (16, 32)
NOISE_S = (64, 128, 256)


def load(root, panel, run, step):
    p = os.path.join(root, panel, f"{run}_trajectory", f"step{step}", f"noise_v2_{run}.json")
    return load_measurement_json(p)["measurements"] if os.path.exists(p) else None


def group_mu_sq(g):
    return g["mu_sq"] if "mu_sq" in g else g["mean_norm"] ** 2


def per_group_table(root, step):
    noise, sig = {}, {}
    for run, St in RUNS:
        du, dm = load(root, "350m_40tpp", run, step), load(root, "350m_40tpp_docmask", run, step)
        if du is None or dm is None:
            print(f"  [skip] {run} step {step}: missing measurement")
            continue
        for k in set(du) & set(dm):
            cu, cm = du[k], dm[k]
            if cu["B"] not in FIT_B:
                continue
            for g in set(cu.get("by_group", {})) & set(cm.get("by_group", {})):
                gu, gm = cu["by_group"][g], cm["by_group"][g]
                if cu["S"] in NOISE_S:
                    noise.setdefault(g, []).append((gu["trace_cov"], gm["trace_cov"]))
                if cu["S"] == St:
                    sig.setdefault(g, []).append((group_mu_sq(gu), group_mu_sq(gm)))
    tot_noise = sum(np.mean([u for u, _ in v]) for v in noise.values()) or np.nan
    print(f"\nTable 18: per-group masked/unmasked ratios, step {step}")
    print(f"{'group':<15}{'noise m/u':>11}{'signal m/u':>12}{'share of noise':>16}")
    for g in GROUPS + sorted(set(noise) - set(GROUPS)):
        if g not in noise or g not in sig:
            continue
        n, s = np.array(noise[g]), np.array(sig[g])
        nr = n[:, 1].mean() / n[:, 0].mean()
        sr = s[:, 1].mean() / s[:, 0].mean()
        print(f"{g:<15}{nr:>11.2f}{sr:>12.2f}{n[:, 0].mean() / tot_noise:>15.0%}")


def mu_sq_total_at(d, St):
    v = [c["mu_sq_total"] for c in d.values() if c["S"] == St and c["B"] in FIT_B]
    return float(np.mean(v)) if v else np.nan


def trajectory_table(root):
    print("\nTable 19: masked/unmasked ratios at matched steps (mean over S_train)")
    print(f"{'step':>7}{'sigma_h2':>10}{'||mu||^2':>10}{'sigma_ch2':>11}{'n_runs':>8}")
    for step in STEPS:
        shr, mur, scr = [], [], []
        for run, St in RUNS:
            du, dm = load(root, "350m_40tpp", run, step), load(root, "350m_40tpp_docmask", run, step)
            if du is None or dm is None:
                continue
            fu = fit_2term(points_from_json({"measurements": du}), St, s_min=256)
            fm = fit_2term(points_from_json({"measurements": dm}), St, s_min=256)
            if fu and fm and fu.sigma_h2 > 0:
                shr.append(fm.sigma_h2 / fu.sigma_h2)
                if fu.sigma_ch2 > 0 and fm.sigma_ch2 > 0:
                    scr.append(fm.sigma_ch2 / fu.sigma_ch2)
            mu, mm = mu_sq_total_at(du, St), mu_sq_total_at(dm, St)
            if mu > 0:
                mur.append(mm / mu)
        if not shr:
            print(f"{step:>7}   (no matched measurements)")
            continue
        print(f"{step:>7}{np.mean(shr):>10.2f}{np.nanmean(mur):>10.2f}{np.mean(scr) if scr else np.nan:>11.2f}{len(shr):>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meas_root", nargs="?", default=os.environ.get("MEAS_ROOT", "measurements"))
    ap.add_argument("--step", type=int, default=26000, help="checkpoint for Table 18")
    a = ap.parse_args()
    per_group_table(a.meas_root, a.step)
    trajectory_table(a.meas_root)


if __name__ == "__main__":
    main()
