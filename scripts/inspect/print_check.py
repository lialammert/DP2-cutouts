# print_check.py
# Anna Preto
# AstroDeep Project
# Prints the key numbers of check_* evaluations (summary.json under <deblend>/evaluations/), several side by side:
# Rubin paths (REGAUSS e1 / e2 by S/N_i: n, R^2, rho^2, m, c; chi2, size, flux bias per band), VIS paths (moments
# m, c, size) and the latent spaces (active dimensions, KL, dimensions for 90 % of the KL). Login node, no model.
# Usage: python scripts/inspect/print_check.py check_k2_val check_k2_val_dbl2

import json
import os
import sys

NAN = float("nan")


def show(tag, root):
    p = os.path.join(root, tag, "summary.json")
    if not os.path.exists(p):
        print(f"\n######## {tag}: absent ({p})")
        return
    s = json.load(open(p))
    print(f"\n######## {tag}: n {s.get('n')}")
    for name, r in (s.get("paths") or {}).items():
        print(f"{name} (Rubin): chi2 {r.get('chi2_per_pixel_median', NAN):.2f}  size {r['size']['bias']:+.3f}  flux "
              + " ".join(f"{b} {r[f'flux_{b}']['bias']:+.3f}" for b in "ugrizy" if f"flux_{b}" in r))
        for q in ("e1", "e2"):
            for b, v in (r.get(f"{q}_regauss_by_snr") or {}).items():
                if v.get("n", 0) >= 10:
                    print(f"  {q} S/N {b:>8s} n {v['n']:5d} R2 {v.get('R2', NAN):+.3f} rho2 {v.get('rho2', NAN):.3f} "
                          f"m {v.get('m', NAN):+.3f} c {v.get('c', NAN):+.4f}")
    for name, v in (s.get("vis_paths") or {}).items():
        print(f"{name} (VIS, moments): m1,c1 {v['e1_mc']}  m2,c2 {v['e2_mc']}  size {v['size']['bias']:+.3f}")
    for name, v in (s.get("latent") or {}).items():
        print(f"latent {name}: active {v['active_dims']}, KL {v['kl_total']:.1f}, dims for 90 % {v['n_dims_90pct']}")


def main():
    root = os.path.join(os.path.expandvars("$DP2_ML_ROOT") if os.environ.get("DP2_ML_ROOT")
                        else os.path.expandvars("$SCRATCH/dp2-ml-full"), "deblend", "evaluations")
    for tag in sys.argv[1:] or ["check_k2_val", "check_k2_val_dbl2"]:
        show(tag, root)


if __name__ == "__main__":
    main()
