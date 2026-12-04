# central_snr.py
# Anna Preto
# AstroDeep Project
# The S/N of the central galaxy alone (2026-12-04, Anna: comparison with Figure 6 of Arcelin et al. 2021, whose S/N is
# that of the ISOLATED target, while S/N_i = i_cModelFlux / i_cModelFluxErr of the DP2 catalogue is the BLEND's in D2:
# a bright companion moves a faint central to a high S/N bin). From the A / B evaluation caches of ab_predict, CPU only,
# no network run, in the Rubin i band:
#   snr_teacher   Arcelin's definition (their eq. 7), sqrt(sum_p T_p^2 / sigma_p^2), T the noiseless Rubin image of the
#                 central given by the teacher (K2 decoding of K1's posterior mean of the VIS target: rubin_teacher of
#                 the cache, in the frame of the observation), sigma_p^2 the variance of the observed pixel (rubin_w =
#                 1 / sigma^2: sky + the sources' Poisson noise, the companion's included in D2), valid pixels only;
#   snr_obs       the same formula on the observed image with the noise term removed, sqrt(max(sum O^2 w - N, 0)) (N
#                 valid pixels): the S/N of everything in the stamp (D1: the isolated galaxy; D2: the blend), the
#                 check of the formula against S/N_i on the same objects;
#   flux_ratio    sum T O w / sum T^2 w: the amplitude of the observation in the teacher's template (D1: the teacher's
#                 flux error; 1 if the teacher's flux is right);
#   snr_mf        sum T O w / sqrt(sum T^2 w): matched-filter S/N of the observed data in the teacher's template
#                 (D2: contaminated by the companion where the two overlap).
# Biases of the teacher-based estimate (written in the summary): the teacher's i flux is predicted from the VIS
# morphology (K1 -> K2: colour and flux errors, measured on D1 by flux_ratio); a smoother / rounder teacher lowers
# sum T^2 at fixed flux (S/N underestimated); in D2 a teacher contaminated by the companion's light (K1 run on a scene,
# deblend.B.teacher_input = scene) raises it; selecting bins on a teacher quantity correlates the bins with the teacher's
# own errors (the teacher-vs-VIS series is the most exposed); the variance includes the companion's Poisson noise
# (Arcelin: the isolated galaxy's signal + sky), a small effect when the sky dominates.
# Writes <out>/central_snr_<tag>.npz (rows and the four quantities per set, keys <set>__<name>) and prints medians.
# Usage: python scripts/inspect/central_snr.py --cache DIR_AB_PREDICT [--tag NAME] [--out DIR] [--sets d2_val d1_test]

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402


def snr_of(t, o, w):
    # t, o, w (n, N, N): teacher, observation, inverse variance in one band -> dict of (n,) arrays
    ok = (w > 0) & np.isfinite(w) & np.isfinite(o) & np.isfinite(t)
    w = np.where(ok, w, 0.0)
    t, o = np.where(ok, t, 0.0), np.where(ok, o, 0.0)
    ax = (-2, -1)
    tt = (t * t * w).sum(ax)
    to = (t * o * w).sum(ax)
    oo = (o * o * w).sum(ax)
    n = ok.sum(ax)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(snr_teacher=np.sqrt(tt), snr_obs=np.sqrt(np.clip(oo - n, 0, None)),
                    flux_ratio=np.where(tt > 0, to / tt, np.nan), snr_mf=np.where(tt > 0, to / np.sqrt(tt), np.nan))


def run(cache, out=None, tag=None, sets=("d2_val", "d1_test"), chunk=256):
    cache = Path(cache)
    out = Path(out or cache)
    out.mkdir(parents=True, exist_ok=True)
    flat, summ = {}, {}
    for s in sets:
        dset, sp = s.split("_", 1)
        p = ac.cache_path(cache, dset, sp)
        if not p.exists():
            continue
        z = np.load(p)
        rows = z["rows"]
        res = {k: np.full(len(rows), np.nan) for k in ("snr_teacher", "snr_obs", "flux_ratio", "snr_mf")}
        for a in range(0, len(rows), chunk):
            sl = slice(a, a + chunk)
            r = snr_of(np.asarray(z["rubin_teacher"][sl][..., ac.IB], np.float64),
                       np.asarray(z["rubin_obs"][sl][..., ac.IB], np.float64),
                       np.asarray(z["rubin_w"][sl][..., ac.IB], np.float64))
            for k, v in r.items():
                res[k][sl] = v
        snr_i = z["meta_snr_i"].astype(float) if "meta_snr_i" in z.files else np.full(len(rows), np.nan)
        flat[f"{s}__rows"] = rows
        flat[f"{s}__snr_i"] = snr_i
        for k, v in res.items():
            flat[f"{s}__{k}"] = v
        q = lambda a: [float(x) for x in np.nanpercentile(a, (16, 50, 84))]  # noqa: E731
        summ[s] = dict(n=int(len(rows)), teacher_over_snr_i=q(res["snr_teacher"] / snr_i),
                       obs_over_snr_i=q(res["snr_obs"] / snr_i), flux_ratio=q(res["flux_ratio"]),
                       teacher_over_obs=q(res["snr_teacher"] / res["snr_obs"]))
        print(f"{s}: n={len(rows)}  16/50/84 %: snr_teacher/S/N_i {np.round(summ[s]['teacher_over_snr_i'], 3)}  "
              f"snr_obs/S/N_i {np.round(summ[s]['obs_over_snr_i'], 3)}  flux_ratio {np.round(summ[s]['flux_ratio'], 3)}"
              f"  snr_teacher/snr_obs {np.round(summ[s]['teacher_over_obs'], 3)}", flush=True)
    f = out / (f"central_snr_{tag}.npz" if tag else "central_snr.npz")
    np.savez_compressed(f, **flat)
    print(f"-> {f}", flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="ab_predict cache folder (cache_<dset>_<split>.npz)")
    ap.add_argument("--tag")
    ap.add_argument("--out")
    ap.add_argument("--sets", nargs="+", default=["d2_val", "d1_test"])
    a = ap.parse_args()
    run(a.cache, a.out, a.tag, tuple(a.sets))


if __name__ == "__main__":
    main()
