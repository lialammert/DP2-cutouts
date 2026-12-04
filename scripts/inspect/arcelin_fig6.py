# arcelin_fig6.py
# Anna Preto
# AstroDeep Project
# Figure 6 of Arcelin et al. 2021 (DebVader, MNRAS 500, 531; arXiv:2005.12039) redrawn on our D2 results (2026-12-04,
# Anna), from the existing shape files of psf_eval (true PSFs, ngmix; no new inference): the error on the modulus of
# the ellipticity of the central as a function of S/N, top the S/N histogram, middle boxes (percentiles of +-1 sigma of
# a Gaussian: 15.87-84.13) and whiskers (+-2 sigma: 2.28-97.72) with the median line, bottom the median, log S/N axis.
# Their convention, applied to our shapes:
#   |e| = (a - b) / (a + b) (reduced shear, the modulus of g): our shapes are distortions (a^2 - b^2) / (a^2 + b^2)
#        (psf_eval converts ngmix's g with e = 2 g / (1 + |g|^2)), turned back into |g| = |e| / (1 + sqrt(1 - |e|^2));
#   error = |g_pred| - |g_ref| (theirs: deblender output - noiseless target; negative = rounder);
#   one output per galaxy: a single draw of the model (draw 0, --draw) as their deblender gives one image; the mean of
#        the draws' shapes (our usual point estimate) is reported in the json, not drawn (it is rounder by construction:
#        the modulus of a mean of vectors);
#   no calibration in their figure; ours shown before and after the two calibrations of psf_eval (common: VIS obs =
#        alpha teacher_Rubin + c; model: VIS obs = alpha model + c; fitted per S/N_i x VIS resolution cell on one half
#        of D1, S/N_i >= 20 only: the calibrated columns start at S/N 20).
# Differences that stay (written in the json): their PSF-corrected KSB (GalSim HSM) on the LSST r band of simulated,
#   noiseless targets, S/N = sqrt(sum_p I_p^2 / (I_p + sky)) in r on the isolated galaxy; ours ngmix (Gaussian model,
#   true PSF) on Rubin i decodings, the reference the OBSERVED (noisy) VIS of the central, or the noiseless teacher
#   K2(K1) in Rubin i (the closest to their noiseless target in the same band), S/N_i = i_cModelFlux / i_cModelFluxErr of
#   the DP2 catalogue, which in D2 is the BLEND (central + companion): --target-snr divides it by 1 + contrast (VIS
#   flux ratio companion / central) as an estimate of the central's own S/N.
# --digitized CSV (columns snr, lo, hi, p2, p16, median, p84, p98): values read off their LSST ugrizy curve of the
#   S/N panel of Figure 6a (by eye on the published figure: +-0.01 on the box edges, +-0.002 on the medians; bin edges
#   10 log bins 20-3000 inferred from the median steps), drawn in grey behind ours (scripts/inspect/data/
#   arcelin21_fig6a_snr_lsst.csv).
# Usage: python scripts/inspect/arcelin_fig6.py --eval DIR_PSF_BENCH_EVAL --models B=B16F,"B'"=Bp [--draw 0]
#        [--target-snr] [--digitized FILE] [--out DIR]

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# below S/N 20 (where most D2 blends are) our own log bins; from 20 to 3000 the ten log bins of their figure, so
# that the boxes compare bin by bin
EDGES = (3, 5, 8, 12, 20, 33, 54.5, 89.9, 148, 245, 404, 667, 1100, 1817, 3000)
Q = (2.275, 15.865, 50.0, 84.135, 97.725)
COLORS = ("#257de0", "#f47230", "#2a9d5c", "#9b59b6")
COLUMNS = (("vis", "none", "ref. VIS observed, uncalibrated"),
           ("vis", "common", "ref. VIS observed, common calibration"),
           ("vis", "model", "ref. VIS observed, model calibration"),
           ("teacher", "none", "ref. teacher Rubin i (noiseless), uncalibrated"))


def load(f):
    z = np.load(f)
    out = {}
    for k in z.files:
        if "__" in k:
            s, n = k.split("__", 1)
            out.setdefault(s, {})[n] = z[k]
    return out


def point(a):
    a = np.asarray(a, float)
    if a.ndim == 2:
        return a
    bad = ~(np.hypot(a[..., 0], a[..., 1]) < 1)
    return np.nanmean(np.where(bad[..., None], np.nan, a), axis=1)


def g_mod(e):
    # |g| from a distortion vector (..., 2); NaN where |e| >= 1 or not finite
    m = np.hypot(e[..., 0], e[..., 1])
    with np.errstate(invalid="ignore"):
        return np.where(m < 1, m / (1 + np.sqrt(np.clip(1 - m * m, 0, None))), np.nan)


def calibrations(d1, key, seed=1):
    # psf_eval's two calibrations, fitted on one half of D1 (fixed seed)
    import psf_eval as pe
    snr, res = d1["snr_i"], d1["resolution_vis"]
    y = point(d1["vis_obs_ngmix"])
    half = np.random.default_rng(seed).permutation(len(snr)) < len(snr) // 2
    return dict(common=pe.calib_fit(point(d1["rubin_teacher_ngmix"])[half], y[half], snr[half], res[half]),
                model=pe.calib_fit(point(d1[key])[half], y[half], snr[half], res[half]))


def apply(e, snr, res, fit):
    import psf_eval as pe
    if fit is None:
        return e
    if e.ndim == 2:
        return pe.calib_apply(e, snr, res, fit)
    return np.stack([pe.calib_apply(e[:, k], snr, res, fit) for k in range(e.shape[1])], 1)


def bins_of(x, d):
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (x >= lo) & (x < hi) & np.isfinite(d)
        q = np.percentile(d[m], Q) if m.sum() >= 10 else [np.nan] * 5
        out.append(dict(lo=lo, hi=hi, n=int(m.sum()), p2=float(q[0]), p16=float(q[1]), median=float(q[2]),
                        p84=float(q[3]), p98=float(q[4])))
    return out


def run(eval_dir, models, out=None, draw=0, target_snr=False, digitized=None, panel=None, split="d2_val"):
    eval_dir = Path(eval_dir)
    od = Path(out or eval_dir / "arcelin_fig6")
    od.mkdir(parents=True, exist_ok=True)
    res = dict(convention=dict(
        ours="|g| = |e|/(1+sqrt(1-|e|^2)) from ngmix distortions (true PSFs), Rubin i decodings of the draws; error = "
             "|g_pred| - |g_ref|; one draw per galaxy (draw %d)" % draw,
        arcelin="|e| = (a-b)/(a+b), KSB (GalSim HSM EstimateShear) PSF-corrected, LSST r, deblender output - "
                "noiseless target, S/N = sqrt(sum I^2 / (I + sky)) in r on the isolated target, no calibration",
        snr=("S/N_i / (1 + contrast): the central's share of the blend's cModel S/N_i (estimate)" if target_snr else
             "S/N_i = i_cModelFlux / i_cModelFluxErr of the DP2 object (the blend in D2)"),
        boxes="15.87-84.13 percentiles, whiskers 2.28-97.72, median"), models={})
    data = {}
    for name, tag in models.items():
        sh = load(eval_dir / f"shapes_eval_{tag}.npz")
        d2, d1 = sh[split], sh.get("d1_test")
        if split == "d1_test":
            # the calibrations are fitted on one half of D1 (calibrations, seed 1): D1 is evaluated on the other half
            n = len(d1["snr_i"])
            ev = ~(np.random.default_rng(1).permutation(n) < n // 2)
            d2 = {k: (v[ev] if np.ndim(v) and len(v) == n else v) for k, v in d1.items()}
        key = next(k for k in d2 if k.startswith("rubin_") and k.endswith("_ngmix") and k not in
                   ("rubin_obs_ngmix", "rubin_teacher_ngmix"))
        snr, rv = d2["snr_i"].astype(float), d2["resolution_vis"].astype(float)
        x = snr / (1 + d2["contrast"].astype(float)) if target_snr else snr
        fits = calibrations(d1, key) if d1 is not None else {}
        dr = np.asarray(d2[key], float)
        one = dr[:, min(draw, dr.shape[1] - 1)]
        pt = point(dr)
        cols = {}
        for ref, cal, lab in COLUMNS:
            if cal != "none" and cal not in fits:
                continue
            y = point(d2["vis_obs_ngmix"]) if ref == "vis" else point(d2["rubin_teacher_ngmix"])
            f = fits.get(cal)
            d_one = g_mod(apply(one, snr, rv, f)) - g_mod(y)
            d_pt = g_mod(apply(pt, snr, rv, f)) - g_mod(y)
            cols[lab] = dict(one=d_one, point=d_pt)
            res["models"].setdefault(name, {})[lab] = dict(
                n_valid=int(np.isfinite(d_one).sum()), bins=bins_of(x, d_one), bins_point_estimate=bins_of(x, d_pt),
                median_all=float(np.nanmedian(d_one)), median_all_point_estimate=float(np.nanmedian(d_pt)))
        data[name] = (x, cols)
    dig = None
    if digitized and Path(digitized).exists():
        import pandas as pd
        dig = pd.read_csv(digitized)
    sfx = ("_target_snr" if target_snr else "") + ("" if split == "d2_val" else "_" + split.split("_")[0])
    figure(data, od / f"arcelin_fig6{sfx}", target_snr, dig)
    name, cal = (panel or f"{next(iter(data))}:none,model").split(":")
    single(data[name], name, cal.split(","), od / f"arcelin_fig6a_snr{sfx}", target_snr, dig,
           blend=split == "d2_val")
    f = od / f"arcelin_fig6{sfx}.json"
    f.write_text(json.dumps(res, indent=1, default=float))
    print(f"-> {f}", flush=True)
    return res


def figure(data, stem, target_snr, dig=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labs = [c[2] for c in COLUMNS if any(c[2] in cols for _, cols in data.values())]
    nm = list(data)
    fig, axes = plt.subplots(3, len(labs), figsize=(4.2 * len(labs), 7.2), sharex=True,
                             gridspec_kw=dict(height_ratios=(1, 2.6, 1.3), hspace=0.06, wspace=0.08), squeeze=False)
    lo_e, hi_e = np.asarray(EDGES[:-1], float), np.asarray(EDGES[1:], float)
    hi_e[-1] = 3000.0
    cen = np.sqrt(lo_e * hi_e)
    wl = np.log10(hi_e / lo_e)
    for j, lab in enumerate(labs):
        a0, a1, a2 = axes[0, j], axes[1, j], axes[2, j]
        x0 = data[nm[0]][0]
        a0.hist(np.clip(x0[np.isfinite(x0)], 3, 2999), bins=np.logspace(np.log10(3), np.log10(3000), 40),
                color="#9aa3ad")
        a0.set_title(lab, fontsize=8)
        for k, name in enumerate(nm):
            x, cols = data[name]
            if lab not in cols:
                continue
            d = cols[lab]["one"]
            b = bins_of(x, d)
            off = (k - (len(nm) - 1) / 2) * 0.22
            for i, bb in enumerate(b):
                if not np.isfinite(bb["median"]):
                    continue
                xc = 10 ** (np.log10(cen[i]) + off * wl[i])
                w = 10 ** (np.log10(xc) + 0.09 * wl[i]) - 10 ** (np.log10(xc) - 0.09 * wl[i])
                a1.add_patch(plt.Rectangle((xc - w / 2, bb["p16"]), w, bb["p84"] - bb["p16"], fill=False,
                                           ec=COLORS[k], lw=1.2))
                a1.plot([xc - w / 2, xc + w / 2], [bb["median"]] * 2, color=COLORS[k], lw=1.6)
                a1.plot([xc, xc], [bb["p2"], bb["p16"]], color=COLORS[k], lw=0.9)
                a1.plot([xc, xc], [bb["p84"], bb["p98"]], color=COLORS[k], lw=0.9)
            med = [bb["median"] for bb in b]
            a2.plot(cen, med, "-o", ms=3, color=COLORS[k], label=name)
        if dig is not None and "snr" in dig:
            # their LSST ugrizy boxes (grey, full bin width, behind ours) and median steps
            for _, r in dig.iterrows():
                a1.add_patch(plt.Rectangle((r["lo"], r["p16"]), r["hi"] - r["lo"], r["p84"] - r["p16"], color="k",
                                           alpha=0.10, lw=0, zorder=0))
                a1.plot([r["lo"], r["hi"]], [r["p2"]] * 2, color="#555555", lw=0.7, ls=":", zorder=0)
                a1.plot([r["lo"], r["hi"]], [r["p98"]] * 2, color="#555555", lw=0.7, ls=":", zorder=0)
                a2.plot([r["lo"], r["hi"]], [r["median"]] * 2, color="k", lw=1.4)
            a2.plot([], [], color="k", lw=1.4, label="Arcelin+21 LSST ugrizy (digitised)")
        a2.axhspan(-0.015, 0.015, color="#5b4fc7", alpha=0.10, lw=0)
        for a in (a1, a2):
            a.axhline(0, color="k", lw=0.6)
            a.grid(axis="y", lw=0.3, alpha=0.5)
        a1.set_ylim(-0.5, 0.5)
        a2.set_ylim(-0.2, 0.05)
        a2.set_xscale("log")
        a2.set_xlim(3, 3000)
        a2.set_xlabel("S/N of the target (central share of S/N_i)" if target_snr else "S/N_i (DP2 cModel, blend)")
        if j == 0:
            a0.set_ylabel("count")
            a1.set_ylabel(r"$\Delta|e|$ (|e| = (a-b)/(a+b))")
            a2.set_ylabel("median")
        else:
            for a in (a0, a1, a2):
                a.tick_params(labelleft=False)
    axes[2, 0].legend(fontsize=7, frameon=False, loc="lower right")
    axes[2, -1].text(0.98, 0.05, "violet band: |median| < 0.015 (Arcelin+21, whole sample, text); grey: their LSST "
                     "boxes, dotted: their 2 sigma", fontsize=6, ha="right", va="bottom", transform=axes[2, -1].transAxes)
    fig.savefig(f"{stem}.png", dpi=140, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def single(model, name, cals, stem, target_snr, dig=None, blend=True):
    # their panel as it is (Fig. 6a, S/N): one column, their LSST ugrizy (digitised) next to one of our models, with the
    # calibrations asked (none / common / model; reference: the observed VIS of the central); calibrated series start at
    # S/N 20 (the calibration is fitted there only), the range below shaded
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x, cols = model
    series = []
    if dig is not None:
        series.append(("Arcelin+21, LSST ugrizy (digitised)", "#6b7280",
                       [dict(lo=r["lo"], hi=r["hi"], **{k: r[k] for k in ("p2", "p16", "median", "p84", "p98")})
                        for _, r in dig.iterrows()]))
    txts = dict(none="uncalibrated", common="common calibration", model="model calibration")
    for k, cal in enumerate(cals):
        lab = next(c[2] for c in COLUMNS if c[0] == "vis" and c[1] == cal)
        if lab in cols:
            series.append((f"{name}, {txts[cal]}", COLORS[k], bins_of(x, cols[lab]["one"])))
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(6.0, 7.4), sharex=True,
                                     gridspec_kw=dict(height_ratios=(1, 2.6, 1.3), hspace=0.05))
    a0.hist(np.clip(x[np.isfinite(x)], 3, 2999), bins=np.logspace(np.log10(3), np.log10(3000), 40), color="#9aa3ad")
    a0.set_ylabel("count")
    ns = len(series)
    for k, (txt, c, b) in enumerate(series):
        off = (k - (ns - 1) / 2) * 0.27
        med_x, med_y = [], []
        for bb in b:
            if not np.isfinite(bb["median"]):
                continue
            lo, hi = np.log10(bb["lo"]), np.log10(bb["hi"])
            xc = 10 ** ((lo + hi) / 2 + off * (hi - lo))
            hw = 0.11 * (hi - lo)
            x_l, x_r = 10 ** (np.log10(xc) - hw), 10 ** (np.log10(xc) + hw)
            a1.add_patch(plt.Rectangle((x_l, bb["p16"]), x_r - x_l, bb["p84"] - bb["p16"], fill=False, ec=c, lw=1.3))
            a1.plot([x_l, x_r], [bb["median"]] * 2, color=c, lw=1.8)
            a1.plot([xc, xc], [bb["p2"], bb["p16"]], color=c, lw=0.9)
            a1.plot([xc, xc], [bb["p84"], bb["p98"]], color=c, lw=0.9)
            med_x.append(10 ** ((lo + hi) / 2))
            med_y.append(bb["median"])
        a2.plot(med_x, med_y, "-o", ms=4, color=c, label=txt)
    for a in (a1, a2):
        a.axhline(0, color="k", lw=0.6)
        a.grid(axis="y", lw=0.3, alpha=0.5)
    if any(c != "none" for c in cals):
        for a in (a0, a1, a2):
            a.axvspan(3, 20, color="#9aa3ad", alpha=0.12, lw=0)
        a1.text(0.02, 0.03, "S/N < 20: no calibration (fitted at S/N >= 20 only)", fontsize=6.5, ha="left",
                va="bottom", transform=a1.transAxes)
    a1.set_ylim(-0.6, 0.5)
    a1.set_ylabel(r"$\Delta|e|$,  $|e| = (a-b)/(a+b)$")
    a2.set_ylabel("median")
    lows = [bb["median"] for _, _, b in series for bb in b if np.isfinite(bb["median"])]
    a2.set_ylim(min(-0.1, min(lows, default=0) - 0.03), 0.06)
    a2.set_xscale("log")
    a2.set_xlim(3, 3000)
    a2.set_xlabel("S/N of the target (central share of S/N_i)" if target_snr else
                  "S/N_i (DP2 cModel of the blend)" if blend else "S/N_i (DP2 cModel, isolated galaxies D1)")
    a2.legend(fontsize=7, frameon=False, loc="lower right")
    a1.text(0.02, 0.97, "boxes: +-1 sigma, whiskers: +-2 sigma; ours: ref. observed VIS, one draw per galaxy",
            fontsize=6.5, ha="left", va="top", transform=a1.transAxes)
    fig.savefig(f"{stem}.png", dpi=150, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="psf_bench/eval folder with the shapes_eval_<tag>.npz files")
    ap.add_argument("--models", default="B=B16F,B'=Bp", help="NAME=TAG,NAME=TAG")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--target-snr", action="store_true")
    ap.add_argument("--digitized")
    ap.add_argument("--out")
    ap.add_argument("--set", default="d2_val", choices=("d2_val", "d1_test"),
                    help="d1_test: the half of D1 not used by the calibrations")
    ap.add_argument("--panel", help="NAME:CAL[,CAL] for the single panel (CAL none|common|model), e.g. \"B':model\"")
    a = ap.parse_args()
    run(a.eval, dict(p.split("=", 1) for p in a.models.split(",")), a.out, a.draw, a.target_snr, a.digitized, a.panel, a.set)


if __name__ == "__main__":
    main()
