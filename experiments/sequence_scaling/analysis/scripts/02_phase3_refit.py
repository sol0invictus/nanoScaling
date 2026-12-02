"""Part 3 / Phase 3 refit — cross-scale 40 TPP across 125M/350M/1B + Gutenberg.

Per-run 2-term fit + joint 3-term fit per panel with SE / cond / r(1/S, nu/S) / t-stat.

Run:
    python scripts/02_phase3_refit.py
    python scripts/02_phase3_refit.py --json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))

from lib_noise import (collect_trajectory, fit_2term, fit_3term,
                        load_measurement_json, points_from_json,
                        nu_of, fmt_ckpt_table, rows_to_dicts)

# Measurement root written by scripts/measure_all.sh ($MEAS_ROOT/<panel>/<run>_trajectory/step<N>/...)
DATA = os.environ.get("MEAS_ROOT") or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "measurements")


PANELS = {
    "125M_FW": (
        os.path.join(DATA, "125m_40tpp"),
        [("s1024_b512", 1024, 512), ("s2048_b256", 2048, 256),
         ("s4096_b128", 4096, 128), ("s8192_b64", 8192, 64)],
        "fineweb",
    ),
    "350M_FW": (
        os.path.join(DATA, "350m_40tpp"),
        [("s1024_b512", 1024, 512), ("s2048_b256", 2048, 256),
         ("s4096_b128", 4096, 128), ("s8192_b64", 8192, 64)],
        "fineweb",
    ),
    "350M_Gut": (
        os.path.join(DATA, "350m_40tpp_gutenberg"),
        [("s1024_b512", 1024, 512), ("s2048_b256", 2048, 256),
         ("s4096_b128", 4096, 128), ("s8192_b64", 8192, 64)],
        "gutenberg",
    ),
    "1B_FW": (
        os.path.join(DATA, "1b_40tpp"),
        [("s1024_b512", 1024, 512), ("s2048_b256", 2048, 256),
         ("s4096_b128", 4096, 128), ("s8192_b64", 8192, 64)],
        "fineweb",
    ),
    "1B_Gut": (
        os.path.join(DATA, "1b_40tpp_gutenberg"),
        [("s1024_b512", 1024, 512), ("s4096_b128", 4096, 128)],
        "gutenberg",
    ),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("meas_root", nargs="?", help="measurement root (or set $MEAS_ROOT)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    print()
    print("#" * 60 + "\n# Phase 3 refit — per-run 2-term + joint 3-term\n" + "#" * 60)

    out_all = {}

    for panel_name, (data_dir, runs, corpus) in PANELS.items():
        rows = collect_trajectory(data_dir, runs)
        print()
        print(fmt_ckpt_table(rows, f"{panel_name} — trajectory", corpus=corpus))
        out_all[f"{panel_name}_per_ckpt"] = rows_to_dicts(rows)

    print()
    print("=" * 130)
    print("Joint 3-term fits per panel (final ckpt only): basis {1/S, 1-1/S, nu/S}")
    print("=" * 130)
    print(f"{'panel':<10}  {'sigma_h2':>10}{'+-':>5}  {'sigma_ch2':>9}{'+-':>5}  "
          f"{'sigma_bd2':>9}{'+-':>5}  {'R2':>5}  {'cond':>6}  {'r(1S,nuS)':>9}  {'t_bd2':>6}")

    for panel_name, (data_dir, runs, corpus) in PANELS.items():
        # need >=2 nu values for 3-term
        nus = [nu_of(corpus, S) for _, S, _ in runs]
        if len(set(nus)) < 2:
            continue
        # Use the LATEST trajectory ckpt per run via the same loader as the per-ckpt table.
        # This ensures we hit all 3 layout patterns.
        rows = collect_trajectory(data_dir, runs)
        # latest ckpt per run
        latest_by_run = {}
        for r in rows:
            if r.run not in latest_by_run or r.step > latest_by_run[r.run].step:
                latest_by_run[r.run] = r
        runs_data = []
        for r in latest_by_run.values():
            # need to re-read the JSON to get points
            # walk known patterns to find the file
            base1 = os.path.join(data_dir, f"{r.run}_trajectory", f"step{r.step}",
                                  f"noise_v2_{r.run}.json")
            base2 = os.path.join(data_dir, r.run, "noise",
                                  f"noise_v2_{r.run}_step{r.step}.json")
            base3 = os.path.join(data_dir, f"{r.run}_trajectory",
                                  f"noise_v2_{r.run}_step{r.step}.json")
            p_path = next((b for b in (base1, base2, base3) if os.path.isfile(b)), None)
            if p_path is None:
                continue
            d = load_measurement_json(p_path)
            runs_data.append((points_from_json(d), nu_of(corpus, r.S_train), r.S_train))
        if len(runs_data) < 3:
            continue
        j3 = fit_3term(runs_data)
        if j3 is None:
            continue
        verdict = "sig" if abs(j3.t_bd2) > 2 else "NOT sig"
        print(f"  {panel_name:<10}  {j3.sigma_h2:>10.0f} +-{j3.se_h2:>3.0f}  "
              f"{j3.sigma_ch2:>9.2f} +-{j3.se_ch2:>3.1f}  "
              f"{j3.sigma_bd2:>9.0f} +-{j3.se_bd2:>3.0f}  "
              f"{j3.r2:>5.3f}  {j3.cond:>6.0f}  {j3.corr_1S_nuS:>9.3f}  "
              f"{j3.t_bd2:>+6.1f}  {verdict}")
        out_all[f"{panel_name}_3term"] = {
            "sigma_h2": j3.sigma_h2, "se_h2": j3.se_h2,
            "sigma_ch2": j3.sigma_ch2, "se_ch2": j3.se_ch2,
            "sigma_bd2": j3.sigma_bd2, "se_bd2": j3.se_bd2,
            "r2": j3.r2, "cond": j3.cond,
            "corr_1S_nuS": j3.corr_1S_nuS, "t_bd2": j3.t_bd2,
        }

    if args.json:
        outdir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "phase3_results.json"), "w") as f:
            json.dump(out_all, f, indent=2)
        print(f"\nWrote {os.path.join(outdir, 'phase3_results.json')}")


if __name__ == "__main__":
    main()
