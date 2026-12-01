"""Appendix E — WSD probe at 350M @ 20 TPP vs cosine 40 TPP.

Tests whether mu^2 growth is LR-decay-driven by comparing constant-LR stable phase
to LR-decay phase, then comparing WSD-final to cosine at matched step.

Run:
    python scripts/04_wsd_vs_cosine.py
    python scripts/04_wsd_vs_cosine.py --json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))

from lib_noise import (collect_trajectory, fmt_ckpt_table, rows_to_dicts)

# Measurement root written by scripts/measure_all.sh ($MEAS_ROOT/<panel>/<run>_trajectory/step<N>/...)
DATA = os.environ.get("MEAS_ROOT") or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "measurements")


WSD = (
    os.path.join(DATA, "350m_20tpp_wsd"),
    [("s1024_b512", 1024, 512), ("s2048_b256", 2048, 256),
     ("s4096_b128", 4096, 128), ("s8192_b64", 8192, 64)],
)
COSINE = (
    os.path.join(DATA, "350m_40tpp"),
    [("s1024_b512", 1024, 512), ("s2048_b256", 2048, 256),
     ("s4096_b128", 4096, 128), ("s8192_b64", 8192, 64)],
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("meas_root", nargs="?", help="measurement root (or set $MEAS_ROOT)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    rows_wsd = collect_trajectory(*WSD)
    rows_cos = collect_trajectory(*COSINE)
    print()
    print(fmt_ckpt_table(rows_wsd, "WSD @ 20 TPP — trajectory"))
    print()
    print(fmt_ckpt_table(rows_cos, "Cosine @ 40 TPP — trajectory"))

    # Stable phase only (WSD steps <= 10000, where LR is at peak)
    print()
    print("=" * 100)
    print("WSD STABLE-PHASE (steps 2k-10k, LR=peak) — does mu^2 stay flat?")
    print("=" * 100)
    print(f"{'S':>5}  {'step':>5}  {'sigma_h2':>10} {'sigma_ch2':>9} {'mu^2':>8}")
    for S in [1024, 2048, 4096, 8192]:
        for r in sorted([x for x in rows_wsd if x.S_train == S and x.step <= 10000],
                        key=lambda x: x.step):
            mu = f"{r.mu_sq_S_train:>8.3f}" if r.mu_sq_S_train is not None else "    n/a"
            print(f"  {S:>5}  {r.step:>5}  {r.fit.sigma_h2:>10.0f} {r.fit.sigma_ch2:>9.2f} {mu}")
        print()

    # Decay-phase jump
    print()
    print("=" * 100)
    print("WSD DECAY-PHASE jump (step 10k -> step 12k): does mu^2 spike?")
    print("=" * 100)
    print(f"{'S':>5}  {'sigma_h2_fold':>13} {'sigma_ch2_fold':>14} {'mu^2_fold':>10}")
    decay_summary = {}
    for S in [1024, 2048, 4096, 8192]:
        a = next((r for r in rows_wsd if r.S_train == S and r.step == 10000), None)
        b = next((r for r in rows_wsd if r.S_train == S and r.step == 12000), None)
        if not a or not b: continue
        sh = b.fit.sigma_h2 / a.fit.sigma_h2
        sc = b.fit.sigma_ch2 / a.fit.sigma_ch2 if a.fit.sigma_ch2 > 0 else float("nan")
        mu = (b.mu_sq_S_train / a.mu_sq_S_train) if (a.mu_sq_S_train and b.mu_sq_S_train) else float("nan")
        print(f"  {S:>5}  {sh:>13.2f} {sc:>14.2f} {mu:>10.2f}")
        decay_summary[S] = {"sigma_h2_fold": sh, "sigma_ch2_fold": sc, "mu_sq_fold": mu}

    if args.json:
        outdir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
        os.makedirs(outdir, exist_ok=True)
        out = {
            "wsd_trajectory": rows_to_dicts(rows_wsd),
            "cosine_trajectory": rows_to_dicts(rows_cos),
            "decay_phase_jump": decay_summary,
        }
        with open(os.path.join(outdir, "wsd_results.json"), "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {os.path.join(outdir, 'wsd_results.json')}")


if __name__ == "__main__":
    main()
