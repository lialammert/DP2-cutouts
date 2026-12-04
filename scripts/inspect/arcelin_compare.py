# arcelin_compare.py
# Anna Preto
# AstroDeep Project
# Figure 6a of Arcelin et al. 2021 (DebVader; ellipticity error against S/N) for every reference of our chain
# (2026-12-04, Anna), from the existing psf_eval shape files (ngmix, true PSFs; no network run):
#   Rubin obs vs VIS (D1)       the empirical disagreement between the instruments on isolated galaxies;
#   teacher K1-K2 (D2)          K2(mu_K1) in Rubin i (shapes_eval_<B tag>), no inference from the blend;
#   teacher K1'-K2' (D2)        the same with K1' / K2' (shapes_eval_<B' tag>; K1' reads the VIS scene in D2);
#   DebVaderReal (D2)           shapes_eval_<DVR tag> (its draws: rubin_A_ngmix), when the file exists;
#   Rubin VAE alone (D2)        the observed Rubin image through the frozen Rubin VAE (psf_eval --rubin-vae,
#                               shapes_eval_<RVAE tag>: rubin_RV_ngmix), an isolated-galaxy VAE as implicit deblender;
#   B, B' (D2)                  their CFM draws;
#   B' 25 % D1 / 75 % D2        Arcelin's scenes hold 1 to 4 galaxies (uniform, independent of the target's S/N): a
#                               quarter of every S/N bin is isolated; B' on the held-out half of D1 and on D2,
#                               weighted 1 : 3 within each bin (mix_bins), the counts of both written in the figure
#                               (top: n_D1 over n_D2) and the table;
#   Arcelin+21 LSST ugrizy      the digitised values (grey boxes behind ours).
# Reference: the observed VIS of the central (Arcelin: the noiseless target); --rubin-ref also draws D1 against the
# observed Rubin i of the isolated galaxy (same band as the models, noisy).
# Convention: |e| = (a - b) / (a + b) = |g| (our distortions converted), error |g_pred| - |g_ref|, boxes 15.87-84.13,
# whiskers 2.28-97.72, median; their ten log bins from 20 to 3000, ours below.
# Columns: one draw per galaxy (draw 0: Arcelin passes every test image once through the network, the latent sampled:
# their appendix C) and the mean of the draws' shapes, each uncalibrated and calibrated. Calibrations (psf_eval's
# calib_fit: ref = alpha x + c per S/N_i x VIS resolution cell, S/N_i >= 20) fitted on one half of D1 only (seed 1, the
# half psf_eval fits on), separately for the single draw and for the mean, and for every series on its own D1 output;
# D1 series are evaluated on the other half only.
# S/N axes: blend = S/N_i of the DP2 object (the blend in D2); contrast = S/N_i / (1 + contrast) (VIS flux ratio
# companion / central: the central's share of a sky-limited S/N); teacher = Arcelin's eq. 7 on the teacher's noiseless
# Rubin i image of the central with the observed variance (central_snr.py, --csnr), on D1 and D2 alike.
# Writes arcelin_compare_<axis>.png / .pdf (+ _d1_rubinref), arcelin_compare.json and arcelin_compare.md (per bin: n,
# median, p2, p16, p84, p98, RMSE, +-1 sigma half-width with its bootstrap 95 % interval).
# Usage: python scripts/inspect/arcelin_compare.py --eval DIR [--b B16F] [--bp Bp] [--dvr DVR] [--csnr FILE.npz]
#        [--digitized CSV] [--rubin-ref] [--out DIR]

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arcelin_fig6 import EDGES, g_mod, load, point  # noqa: E402

Q = (2.275, 15.865, 50.0, 84.135, 97.725)
# fixed categorical order (one hue per series, never cycled)
PALETTE = ("#2a9d5c", "#8e6bbf", "#c0617a", "#d99a1e", "#7a8c1c", "#257de0", "#f47230", "#1b9aaa")
MODES = (("one", False, "1 draw, uncalibrated"), ("one", True, "1 draw, calibrated"),
         ("mean", False, "mean of draws, uncalibrated"), ("mean", True, "mean of draws, calibrated"))


def wpct(x, w, q):
    # weighted percentiles (q in %), linear in the cumulative weight
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    return np.interp(np.asarray(q) / 100.0 * w.sum(), c, x)


def stats(d, w=None, n_boot=200, seed=0):
    m = np.isfinite(d)
    d = d[m]
    w = np.ones(len(d)) if w is None else np.asarray(w, float)[m]
    if len(d) < 10:
        return dict(n=int(len(d)))
    q = wpct(d, w, Q)
    rng = np.random.default_rng(seed)
    hw = []
    for _ in range(n_boot):
        i = rng.integers(0, len(d), len(d))
        a = wpct(d[i], w[i], (Q[1], Q[3]))
        hw.append((a[1] - a[0]) / 2)
    return dict(n=int(len(d)), p2=float(q[0]), p16=float(q[1]), median=float(q[2]), p84=float(q[3]), p98=float(q[4]),
                rmse=float(np.sqrt(np.sum(w * d * d) / np.sum(w))), hw1=float((q[3] - q[1]) / 2),
                hw1_ci=[float(np.percentile(hw, 2.5)), float(np.percentile(hw, 97.5))])


def bins(x, d, w=None):
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (x >= lo) & (x < hi)
        s = stats(d[m], None if w is None else w[m])
        out.append(dict(lo=lo, hi=hi, **s))
    return out


def mix_bins(x1, e1, x2, e2, f1=0.25, n_min=5):
    # Arcelin's scenes: the number of galaxies drawn independently of the target's S/N, so about a quarter of every S/N
    # bin is isolated; here the isolated share is set to f1 IN EACH BIN (D1 weight f1 / n_D1, D2 weight (1 - f1) /
    # n_D2), with the counts of both; a bin with fewer than n_min galaxies of either set is not mixed (counts only)
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m1 = (x1 >= lo) & (x1 < hi) & np.isfinite(e1)
        m2 = (x2 >= lo) & (x2 < hi) & np.isfinite(e2)
        n1, n2 = int(m1.sum()), int(m2.sum())
        s = {}
        if n1 >= n_min and n2 >= n_min:
            s = stats(np.concatenate([e1[m1], e2[m2]]), np.concatenate([np.full(n1, f1 / n1), np.full(n2, (1 - f1) / n2)]))
        out.append(dict(lo=lo, hi=hi, **s, n_d1=n1, n_d2=n2))
    return out


def sets_of(sh):
    d1 = next(v for k, v in sh.items() if k.startswith("d1_"))
    d2 = next(v for k, v in sh.items() if k.startswith("d2_"))
    return d1, d2


def half_of(n, seed=1):
    # psf_eval's calibration half of D1 (analyse: default_rng(seed + 1) with seed 0)
    return np.random.default_rng(seed).permutation(n) < n // 2


def modes(a, draw=0):
    a = np.asarray(a, float)
    if a.ndim == 2:
        return dict(one=a, mean=a)
    return dict(one=a[:, min(draw, a.shape[1] - 1)], mean=point(a))


def series_errors(pred1, ref1, pred2, ref2, d1, d2, draw=0):
    # errors of one series per mode and calibration: D1 held-out half (pred1 given) and D2 (pred2 given)
    import psf_eval as pe
    h = half_of(len(d1["snr_i"]))
    s1, r1 = d1["snr_i"].astype(float), d1["resolution_vis"].astype(float)
    m1 = modes(pred1, draw)
    out = {}
    for mo in ("one", "mean"):
        fit = pe.calib_fit(m1[mo][h], ref1[h], s1[h], r1[h])
        for cal in (False, True):
            e = {}
            p = m1[mo] if not cal else pe.calib_apply(m1[mo], s1, r1, fit)
            e["d1"] = np.where(~h, g_mod(p) - g_mod(ref1), np.nan)
            if pred2 is not None:
                s2, r2 = d2["snr_i"].astype(float), d2["resolution_vis"].astype(float)
                p2 = modes(pred2, draw)[mo]
                p2 = p2 if not cal else pe.calib_apply(p2, s2, r2, fit)
                e["d2"] = g_mod(p2) - g_mod(ref2)
            out[(mo, cal)] = e
    return out


def build(eval_dir, b="B16F", bp="Bp", dvr=None, draw=0, rvae=None):
    eval_dir = Path(eval_dir)
    shb, shp = load(eval_dir / f"shapes_eval_{b}.npz"), load(eval_dir / f"shapes_eval_{bp}.npz")
    d1, d2 = sets_of(shb)
    p1, p2 = sets_of(shp)
    for a, c in ((d1, p1), (d2, p2)):
        if not np.array_equal(a["rows"], c["rows"]):
            raise RuntimeError("B and B' shape files hold other galaxies")
    v1, v2 = point(d1["vis_obs_ngmix"]), point(d2["vis_obs_ngmix"])
    S = {}
    S["Rubin obs vs VIS (D1)"] = ("d1", series_errors(d1["rubin_obs_ngmix"], v1, None, None, d1, d2, draw))
    S["teacher K1-K2 (D2)"] = ("d2", series_errors(d1["rubin_teacher_ngmix"], v1, d2["rubin_teacher_ngmix"], v2,
                                                   d1, d2, draw))
    S["teacher K1'-K2' (D2)"] = ("d2", series_errors(p1["rubin_teacher_ngmix"], v1, p2["rubin_teacher_ngmix"], v2,
                                                     d1, d2, draw))
    if dvr and (eval_dir / f"shapes_eval_{dvr}.npz").exists():
        q1, q2 = sets_of(load(eval_dir / f"shapes_eval_{dvr}.npz"))
        if not (np.array_equal(q1["rows"], d1["rows"]) and np.array_equal(q2["rows"], d2["rows"])):
            raise RuntimeError("the DebVaderReal shape file holds other galaxies than B's")
        S["DebVaderReal (D2)"] = ("d2", series_errors(q1["rubin_A_ngmix"], v1, q2["rubin_A_ngmix"], v2, d1, d2, draw))
    if rvae and (eval_dir / f"shapes_eval_{rvae}.npz").exists():
        u1, u2 = sets_of(load(eval_dir / f"shapes_eval_{rvae}.npz"))
        if not (np.array_equal(u1["rows"], d1["rows"]) and np.array_equal(u2["rows"], d2["rows"])):
            raise RuntimeError("the Rubin VAE shape file holds other galaxies than B's")
        S["Rubin VAE alone (D2)"] = ("d2", series_errors(u1["rubin_RV_ngmix"], v1, u2["rubin_RV_ngmix"], v2, d1, d2,
                                                         draw))
    S["B (D2)"] = ("d2", series_errors(d1["rubin_B_ngmix"], v1, d2["rubin_B_ngmix"], v2, d1, d2, draw))
    S["B' (D2)"] = ("d2", series_errors(p1["rubin_B_ngmix"], v1, p2["rubin_B_ngmix"], v2, d1, d2, draw))
    S["B' 25 % D1 / 75 % D2 per bin"] = ("mix", S["B' (D2)"][1])
    # D1 against the observed Rubin i (same band, noisy)
    R = {}
    rr = point(d1["rubin_obs_ngmix"])
    R["VIS obs vs Rubin obs (D1)"] = ("d1", series_errors(d1["vis_obs_ngmix"], rr, None, None, d1, d2, draw))
    R["teacher K1-K2 (D1)"] = ("d1", series_errors(d1["rubin_teacher_ngmix"], rr, None, None, d1, d2, draw))
    R["teacher K1'-K2' (D1)"] = ("d1", series_errors(p1["rubin_teacher_ngmix"], rr, None, None, d1, d2, draw))
    if "DebVaderReal (D2)" in S:
        R["DebVaderReal (D1)"] = ("d1", series_errors(q1["rubin_A_ngmix"], rr, None, None, d1, d2, draw))
    if "Rubin VAE alone (D2)" in S:
        R["Rubin VAE alone (D1)"] = ("d1", series_errors(u1["rubin_RV_ngmix"], rr, None, None, d1, d2, draw))
    R["B (D1)"] = ("d1", series_errors(d1["rubin_B_ngmix"], rr, None, None, d1, d2, draw))
    R["B' (D1)"] = ("d1", series_errors(p1["rubin_B_ngmix"], rr, None, None, d1, d2, draw))
    return S, R, d1, d2


def axes_of(d1, d2, csnr=None):
    # S/N axes: name -> (x on D1, x on D2, label)
    s1, s2 = d1["snr_i"].astype(float), d2["snr_i"].astype(float)
    ax = {"blend": (s1, s2, "S/N_i (DP2 cModel; D2: the blend)"),
          "contrast": (s1, s2 / (1 + d2["contrast"].astype(float)),
                       "S/N central: S/N_i / (1 + contrast)")}
    if csnr is not None and Path(csnr).exists():
        z = np.load(csnr)
        xs = []
        for d, pre in ((d1, "d1_"), (d2, "d2_")):
            k = next(n.split("__")[0] for n in z.files if n.startswith(pre))
            pos = {int(r): i for i, r in enumerate(z[f"{k}__rows"])}
            v = z[f"{k}__snr_teacher"]
            xs.append(np.array([v[pos[int(r)]] if int(r) in pos else np.nan for r in d["rows"]], float))
        ax["teacher"] = (xs[0], xs[1], "S/N central (Arcelin eq. 7, teacher, Rubin i)")
    return ax


def evaluate(S, x1, x2):
    res = {}
    for name, (kind, E) in S.items():
        res[name] = {}
        for mo, cal, lab in MODES:
            e = E[(mo, cal)]
            if kind == "d1":
                b = bins(x1, e["d1"])
            elif kind == "d2":
                b = bins(x2, e["d2"])
            else:
                b = mix_bins(x1, e["d1"], x2, e["d2"])
            res[name][lab] = b
    return res


def figure(res, hist, stem, xlabel, dig=None, title="", shade=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res)
    nr = len(names) + 2
    fig, axes = plt.subplots(nr, 4, figsize=(15.5, 1.55 * nr + 0.6), sharex=True, squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.0] + [1.25] * len(names) + [1.5], hspace=0.08,
                                              wspace=0.05))
    lo_e, hi_e = np.asarray(EDGES[:-1], float), np.asarray(EDGES[1:], float)
    for j, (_, _, lab) in enumerate(MODES):
        a0 = axes[0, j]
        for (h, c, l_) in hist:
            a0.hist(np.clip(h[np.isfinite(h)], 3, 2999), bins=np.logspace(np.log10(3), np.log10(3000), 40),
                    histtype="step", color=c, lw=1.2, label=l_)
        a0.set_title(lab, fontsize=9)
        am = axes[-1, j]
        for i, name in enumerate(names):
            a = axes[1 + i, j]
            col = PALETTE[i % len(PALETTE)]
            if dig is not None:
                for _, r in dig.iterrows():
                    a.add_patch(plt.Rectangle((r["lo"], r["p16"]), r["hi"] - r["lo"], r["p84"] - r["p16"],
                                              color="k", alpha=0.10, lw=0, zorder=0))
            mx, my = [], []
            for k, bb in enumerate(res[name][lab]):
                if "median" not in bb:
                    continue
                xc = np.sqrt(lo_e[k] * hi_e[k])
                hw = 0.28 * np.log10(hi_e[k] / lo_e[k])
                xl, xr = xc * 10 ** -hw, xc * 10 ** hw
                a.add_patch(plt.Rectangle((xl, bb["p16"]), xr - xl, bb["p84"] - bb["p16"], fill=False, ec=col, lw=1.1))
                a.plot([xl, xr], [bb["median"]] * 2, color=col, lw=1.6)
                a.plot([xc, xc], [bb["p2"], bb["p16"]], color=col, lw=0.8)
                a.plot([xc, xc], [bb["p84"], bb["p98"]], color=col, lw=0.8)
                mx.append(xc)
                my.append(bb["median"])
            for k, bb in enumerate(res[name][lab]):
                if "n_d1" in bb and (bb["n_d1"] or bb["n_d2"]):
                    a.text(np.sqrt(lo_e[k] * hi_e[k]), 0.47, f"{bb['n_d1']}\n{bb['n_d2']}", fontsize=5, ha="center",
                           va="top", color="#444444")
            a.axhline(0, color="k", lw=0.5)
            a.set_ylim(-0.6, 0.5)
            a.grid(axis="y", lw=0.3, alpha=0.4)
            if j == 0:
                a.set_ylabel(name, fontsize=7.5, rotation=0, ha="right", va="center")
            else:
                a.tick_params(labelleft=False)
            am.plot(mx, my, "-o", ms=3, color=col, lw=1.2, label=name)
        if dig is not None:
            for _, r in dig.iterrows():
                am.plot([r["lo"], r["hi"]], [r["median"]] * 2, color="k", lw=1.6)
            am.plot([], [], color="k", lw=1.6, label="Arcelin+21 LSST ugrizy (digitised)")
        am.axhline(0, color="k", lw=0.5)
        am.set_ylim(-0.35, 0.1)
        am.grid(axis="y", lw=0.3, alpha=0.4)
        am.set_xscale("log")
        am.set_xlim(3, 3000)
        am.set_xlabel(xlabel, fontsize=8)
        if j == 0:
            am.set_ylabel("median", fontsize=8)
            a0.set_ylabel("count", fontsize=8)
            a0.legend(fontsize=6.5, frameon=False)
        else:
            am.tick_params(labelleft=False)
            a0.tick_params(labelleft=False)
        if shade:
            for a in axes[1:, j]:
                if MODES[j][1]:
                    a.axvspan(3, 20, color="#9aa3ad", alpha=0.12, lw=0)
    axes[-1, -1].legend(fontsize=6.5, frameon=False, loc="lower right", ncol=2)
    fig.suptitle(title + "  |  y: Delta|e| (|e| = (a-b)/(a+b)); boxes +-1 sigma, whiskers +-2 sigma; grey: Arcelin+21 "
                 "LSST +-1 sigma; calibrations exist at S/N_i (DP2) >= 20 only" + (" (shaded)" if shade else ""), fontsize=8.5)
    fig.subplots_adjust(top=1 - 0.75 / fig.get_figheight())
    fig.savefig(f"{stem}.png", dpi=130, bbox_inches="tight")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def table(allres):
    L = []
    for key, res in allres.items():
        L.append(f"\n## {key}\n")
        for name, cols in res.items():
            L.append(f"\n### {name}\n")
            L.append("| S/N | " + " | ".join(lab for _, _, lab in MODES) + " |")
            L.append("|---|" + "---|" * len(MODES))
            for k in range(len(EDGES) - 1):
                cells = []
                for _, _, lab in MODES:
                    bb = cols[lab][k]
                    nn = f"n_D1={bb['n_d1']} n_D2={bb['n_d2']} " if "n_d1" in bb else ""
                    cells.append(nn + "-" if "median" not in bb else nn +
                                 f"n={bb['n']} med {bb['median']:+.3f}, ±1σ [{bb['p16']:+.2f}, {bb['p84']:+.2f}] "
                                 f"hw {bb['hw1']:.3f} ({bb['hw1_ci'][0]:.3f}-{bb['hw1_ci'][1]:.3f}), ±2σ "
                                 f"[{bb['p2']:+.2f}, {bb['p98']:+.2f}], RMSE {bb['rmse']:.3f}")
                if any(c != "-" for c in cells):
                    L.append(f"| {EDGES[k]}-{EDGES[k + 1]} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def run(eval_dir, out=None, b="B16F", bp="Bp", dvr="DVR", csnr=None, digitized=None, rubin_ref=False, draw=0,
        rvae="RVAE"):
    eval_dir = Path(eval_dir)
    od = Path(out or eval_dir / "arcelin_compare")
    od.mkdir(parents=True, exist_ok=True)
    S, R, d1, d2 = build(eval_dir, b, bp, dvr, draw, rvae)
    dig = None
    if digitized and Path(digitized).exists():
        import pandas as pd
        dig = pd.read_csv(digitized)
    allres = {}
    for axn, (x1, x2, xl) in axes_of(d1, d2, csnr).items():
        res = evaluate(S, x1, x2)
        allres[f"VIS reference, S/N axis: {axn}"] = res
        figure(res, [(x2, "#5f6b7a", "D2 (blends)"), (x1[~half_of(len(x1))], "#2a9d5c", "D1 held-out half")],
               od / f"arcelin_compare_{axn}", xl, dig, f"Reference: observed VIS of the central; S/N axis: {axn}",
               shade=axn == "blend")
        if rubin_ref:
            rr = evaluate(R, x1, x2)
            allres[f"D1, Rubin obs reference, S/N axis: {axn}"] = rr
            if axn == "blend":
                figure(rr, [(x1[~half_of(len(x1))], "#2a9d5c", "D1 held-out half")], od / "arcelin_compare_d1_rubinref",
                       "S/N_i (DP2 cModel, isolated galaxies D1)", dig,
                       "D1, reference: observed Rubin i of the isolated galaxy")
    (od / "arcelin_compare.json").write_text(json.dumps(allres, indent=1, default=float))
    (od / "arcelin_compare.md").write_text("# Arcelin+21 Fig. 6a comparison: per-bin statistics of Delta|e|\n" +
                                           table(allres), encoding="utf-8")
    print(f"-> {od / 'arcelin_compare.json'}", flush=True)
    return allres


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True, help="psf_bench/eval folder with the shapes_eval_<tag>.npz files")
    ap.add_argument("--b", default="B16F")
    ap.add_argument("--bp", default="Bp")
    ap.add_argument("--dvr", default="DVR")
    ap.add_argument("--rvae", default="RVAE", help="tag of the psf_eval --rubin-vae shape file")
    ap.add_argument("--csnr", help="central_snr_<tag>.npz (central_snr.py) for the teacher-based S/N axis")
    ap.add_argument("--digitized")
    ap.add_argument("--rubin-ref", action="store_true")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    run(a.eval, a.out, a.b, a.bp, a.dvr, a.csnr, a.digitized, a.rubin_ref, a.draw, a.rvae)


if __name__ == "__main__":
    main()
