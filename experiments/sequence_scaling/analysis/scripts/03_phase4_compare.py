"""Phase 4 — masked vs unmasked at 350M @ 40 TPP, FineWeb.

For each S_train, compares 2-term fit on the unmasked (Phase 3) and masked (Phase 4) trajectories.
Reports sigma_h^2, sigma_ch^2, mu^2, R^2, and the per-S_train delta.

Run:
    python scripts/03_phase4_compare.py
    python scripts/03_phase4_compare.py --json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))

from lib_noise import (collect_trajectory, fmt_ckpt_table, rows_to_dicts)

# Measurement root written by scripts/measure_all.sh ($MEAS_ROOT/<panel>/<run>_trajectory/step<N>/...)
DATA = os.environ.get("MEAS_ROOT") or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "measurements")


PANEL_UNMASKED = (
    os.path.join(DATA, "350m_40tpp"),
    [("s1024_b512", 1024, 512), ("s2048_b256", 2048, 256),
     ("s4096_b128", 4096, 128), ("s8192_b64", 8192, 64)],
)
PANEL_MASKED = (
    os.path.join(DATA, "350m_40tpp_docmask"),
    [("s1024_b512", 1024, 512), ("s2048_b256", 2048, 256),
     ("s4096_b128", 4096, 128), ("s8192_b64", 8192, 64)],
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("meas_root", nargs="?", help="measurement root (or set $MEAS_ROOT)")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    rows_unm = collect_trajectory(*PANEL_UNMASKED)
    rows_msk = collect_trajectory(*PANEL_MASKED)

    print()
    print(fmt_ckpt_table(rows_unm, "350M @ 40 TPP UNMASKED — trajectory"))
    print()
    print(fmt_ckpt_table(rows_msk, "350M @ 40 TPP MASKED (Phase 4) — trajectory"))

    print()
    print("=" * 110)
    print("FINAL CKPT comparison (per S_train): masked vs unmasked")
    print("=" * 110)
    print(f"{'S_train':>7}  {'sigma_h2 unm':>12} {'sigma_h2 msk':>12} {'delta':>7}  "
          f"{'sigma_ch2 unm':>13} {'sigma_ch2 msk':>13}  {'mu^2 unm':>9} {'mu^2 msk':>9}")

    # group by S_train, take final (largest step) checkpoint
    def final_by_S(rows):
        out = {}
        for r in rows:
            cur = out.get(r.S_train)
            if cur is None or r.step > cur.step:
                out[r.S_train] = r
        return out

    unm = final_by_S(rows_unm); msk = final_by_S(rows_msk)
    finals = {}
    for S in sorted(set(unm.keys()) | set(msk.keys())):
        u = unm.get(S); m = msk.get(S)
        if u is None or m is None: continue
        delta = (m.fit.sigma_h2 - u.fit.sigma_h2) / u.fit.sigma_h2 * 100
        mu_u = f"{u.mu_sq_S_train:>9.3f}" if u.mu_sq_S_train is not None else "      n/a"
        mu_m = f"{m.mu_sq_S_train:>9.3f}" if m.mu_sq_S_train is not None else "      n/a"
        print(f"  {S:>7}  {u.fit.sigma_h2:>12.0f} {m.fit.sigma_h2:>12.0f} {delta:>+6.1f}%  "
              f"{u.fit.sigma_ch2:>13.2f} {m.fit.sigma_ch2:>13.2f}  {mu_u} {mu_m}")
        finals[S] = {
            "unmasked": rows_to_dicts([u])[0],
            "masked":   rows_to_dicts([m])[0],
            "delta_sigma_h2_pct": delta,
        }

    if args.json:
        outdir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
        os.makedirs(outdir, exist_ok=True)
        out = {
            "unmasked_trajectory": rows_to_dicts(rows_unm),
            "masked_trajectory": rows_to_dicts(rows_msk),
            "final_compare_by_S": finals,
        }
        with open(os.path.join(outdir, "phase4_results.json"), "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {os.path.join(outdir, 'phase4_results.json')}")


if __name__ == "__main__":
    main()
