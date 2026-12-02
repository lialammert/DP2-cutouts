# shape_calibration.py
# Anna Preto
# AstroDeep Project
# Residual shape biases after a calibration, and predicted vs reference ellipticities by S/N_i (2026-12-02, Anna), on
# the shape_compare models (same caches, draws, reference and point estimate: the mean of the first k draws'
# ellipticities against the observed VIS adaptive moments e1_vis / e2_vis; CPU only).
#   Calibration: e = (1 + m_b) e_ref + c_b per component, fitted in S/N_i bins b (--cal-edges), inverted:
#   e_cal = (e - c_b) / (1 + m_b).
#   (1) cross-validation within a set (--folds, galaxies split at random): every galaxy calibrated by the bins fitted
#       on the other folds (the realistic case: calibration on the Euclid-overlap blends, applied to blends of the same
#       population);
#   (2) transfer D1 -> D2: the bins fitted on all the D1 galaxies applied to D2 (calibration on isolated galaxies).
#   Residual m, c (bootstrap 95 % intervals) of the calibrated estimates by S/N_i, size / PSF (resolution_i), separation
#   and contrast (D2), and on cumulative S/N_i cuts: a controlled bias leaves residuals consistent with 0 in every
#   bin, including the variables the calibration does not use. The intervals give the precision reachable with these
#   samples (a few 1e-2 on a few hundred galaxies), far from the weak-lensing requirements (|m| ~ 1e-3).
#   Caveat: m is the slope against the OBSERVED (noisy) VIS reference: at low VIS S/N the reference noise also
#   flattens it (regression dilution), the calibration absorbs that too.
#   Figures: estimate vs reference by S/N_i bin, one row per model, e1 and e2, R^2 / m / n per panel, before and after
#   calibration (cross-validated).
# Usage: python scripts/inspect/shape_calibration.py <ML config> --b DIR_B [--o DIR_ORACLE] [--n DIR_NORECON]
#        [--extra NAME=DIR:KEY ...] [--out DIR]

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import central_shapes as cs  # noqa: E402
import shape_compare as sc  # noqa: E402
import shape_thresholds as st  # noqa: E402

SNR_EDGES = (0, 10, 20, 50, 80, 1e9)
CUTS = (10, 20, 50, 70, 80)
Q = ("e1", "e2")
C_E1, C_E2, C_REF, C_TXT, C_TXT2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


# ----------------------------------------------------------------------------- fits
def fit_mc(e, y):
    # e = (1 + m) y + c, least squares (finite pairs, |.| < 1); (nan, nan) under 10 galaxies
    ok = np.isfinite(e) & np.isfinite(y) & (np.abs(e) < 1) & (np.abs(y) < 1)
    if ok.sum() < 10:
        return np.nan, np.nan
    x, z = y[ok], e[ok]
    xm, zm = x.mean(), z.mean()
    vx = np.sum((x - xm) ** 2)
    if vx <= 0:
        return np.nan, np.nan
    a = np.sum((x - xm) * (z - zm)) / vx
    return float(a - 1), float(zm - a * xm)


def fit_bins(e, y, snr, edges):
    # {component: [(m, c) per bin]} fitted on the given galaxies
    idx = np.digitize(snr, edges[1:-1])
    return {j: [fit_mc(e[idx == b, j], y[idx == b, j]) for b in range(len(edges) - 1)] for j in (0, 1)}


def apply_bins(e, snr, edges, mc):
    # e_cal = (e - c_b) / (1 + m_b); NaN where the bin has no calibration or 1 + m_b <= 0.02
    idx = np.digitize(snr, edges[1:-1])
    out = np.full_like(e, np.nan)
    for j in (0, 1):
        for b, (m, c) in enumerate(mc[j]):
            s = idx == b
            if np.isfinite(m) and 1 + m > 0.02:
                out[s, j] = (e[s, j] - c) / (1 + m)
    return out


def cross_calibrate(e, y, snr, edges, folds, rng):
    fold = rng.permutation(len(e)) % int(folds)
    out = np.full_like(e, np.nan)
    for f in range(int(folds)):
        tr = fold != f
        out[~tr] = apply_bins(e[~tr], snr[~tr], edges, fit_bins(e[tr], y[tr], snr[tr], edges))
    return out


def boot_mc(e, y, rng, n_boot):
    m, c = fit_mc(e, y)
    ok = np.isfinite(e) & np.isfinite(y) & (np.abs(e) < 1) & (np.abs(y) < 1)
    res = dict(n=int(ok.sum()), m=m, c=c)
    if ok.sum() < 20:
        return res
    e, y = e[ok], y[ok]
    bs = np.array([fit_mc(e[i], y[i]) for i in rng.integers(0, len(e), (int(n_boot), len(e)))])
    for k, v in (("m", bs[:, 0]), ("c", bs[:, 1])):
        v = v[np.isfinite(v)]
        if len(v):
            res[f"{k}_ci"] = [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return res


def residuals(e, y, variables, rng, n_boot):
    # residual m, c per component: all, cumulative S/N_i cuts, bins of every variable
    out = {"all": {q: boot_mc(e[:, j], y[:, j], rng, n_boot) for j, q in enumerate(Q)}}
    snr = variables["snr_i"][0]
    out["cuts"] = {f">={t:g}": {q: boot_mc(e[snr >= t, j], y[snr >= t, j], rng, n_boot) for j, q in enumerate(Q)}
                   for t in CUTS}
    for name, (v, edges) in variables.items():
        out[name] = cs.binned(lambda s: {q: boot_mc(e[s, j], y[s, j], rng, n_boot) for j, q in enumerate(Q)}, v, edges)
    return out


# ----------------------------------------------------------------------------- figure
def figure(plt, est, y, snr, edges, title, path):
    models = list(est)
    nb = len(edges) - 1
    fig, axs = plt.subplots(len(models), nb, figsize=(2.3 * nb, 2.3 * len(models)), sharex=True, sharey=True,
                            squeeze=False)
    idx = np.digitize(snr, edges[1:-1])
    lim = 0.8
    for i, m in enumerate(models):
        for b in range(nb):
            ax = axs[i, b]
            s = idx == b
            ax.plot([-lim, lim], [-lim, lim], ls="--", lw=0.8, color=C_REF, zorder=1)
            ax.axhline(0, lw=0.4, color=C_REF, alpha=0.5, zorder=0)
            ax.axvline(0, lw=0.4, color=C_REF, alpha=0.5, zorder=0)
            txt = []
            for j, (q, col) in enumerate(zip(Q, (C_E1, C_E2))):
                ax.scatter(y[s, j], est[m][s, j], s=2.5, lw=0, alpha=0.35, color=col, zorder=2, rasterized=True)
                r = cs.metrics(est[m][s, j], y[s, j])
                mm, cc = fit_mc(est[m][s, j], y[s, j])
                if np.isfinite(mm):
                    ax.plot([-lim, lim], [(1 + mm) * -lim + cc, (1 + mm) * lim + cc], lw=1.2, color=col, zorder=3)
                txt.append(f"{q}: $R^2$ {r.get('R2', np.nan):+.2f}  m {mm:+.2f}")
            ax.text(0.03, 0.97, "\n".join(txt + [f"n {int(s.sum())}"]), transform=ax.transAxes, va="top", ha="left",
                    fontsize=6, color=C_TXT)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            if i == 0:
                lo, hi = edges[b], edges[b + 1]
                ax.set_title(f"S/N$_i$ {lo:g}-{hi:g}" if hi < 1e9 else f"S/N$_i \\geq$ {lo:g}", fontsize=8, color=C_TXT)
            if b == 0:
                ax.set_ylabel(f"{m}: estimate", fontsize=8, color=C_TXT)
            if i == len(models) - 1:
                ax.set_xlabel("VIS reference", fontsize=8, color=C_TXT)
            ax.tick_params(labelsize=6, colors=C_TXT2)
    h = [plt.Line2D([], [], marker="o", ls="", color=C_E1, label="e1"),
         plt.Line2D([], [], marker="o", ls="", color=C_E2, label="e2"),
         plt.Line2D([], [], ls="--", color=C_REF, label="identity")]
    fig.legend(handles=h, loc="upper right", ncol=3, fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=9, color=C_TXT, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- run
def load_set(cfg, b, o, n, extra, dset, sp, k):
    rows, models = st.load_models(b, o, n, extra, dset, sp, k)
    if rows is None:
        return None
    e1, e2, res_i, snr = sc.reference(cfg, dset, rows)
    y = np.stack([e1, e2], 1)
    variables = dict(snr_i=(snr, cs.SNR_EDGES), resolution_i=(res_i, sc.RES_EDGES))
    if dset == "d2":
        cb = dict(np.load(ac.cache_path(b, dset, sp)))
        fr = 10 ** (-0.4 * (cb["meta_partner_vis_mag"].astype(float) - cb["meta_euclid_vis_mag"].astype(float)))
        variables.update(separation=(cb["sep_arcsec"].astype(float), cs.SEP_EDGES), contrast=(fr, cs.FR_EDGES))
    est = {m: np.nanmean(D, axis=1) for m, (D, _) in models.items()}
    return dict(y=y, snr=snr, variables=variables, est=est)


def run(cfg, b, o=None, n=None, extra=(), k=16, out=None, folds=5, n_boot=300, seed=0, cal_edges=SNR_EDGES,
        sets=sc.SETS, figures=True):
    rng = np.random.default_rng(seed)
    out = Path(out or b) / "shape_compare"
    data_ = {f"{d}_{s}": load_set(cfg, b, o, n, extra, d, s, k) for d, s in sets}
    data_ = {key: v for key, v in data_.items() if v is not None}
    res = dict(cal_edges=[float(x) for x in cal_edges], folds=int(folds), sets={})
    plt = ac.style() if figures else None
    for key, d in data_.items():
        r = dict(n=int(len(d["y"])), models={})
        for m, e in d["est"].items():
            mc = fit_bins(e, d["y"], d["snr"], cal_edges)
            ecal = cross_calibrate(e, d["y"], d["snr"], cal_edges, folds, np.random.default_rng(seed))
            r["models"][m] = dict(
                calibration={q: [dict(m=a, c=c) for a, c in mc[j]] for j, q in enumerate(Q)},
                before=residuals(e, d["y"], d["variables"], rng, n_boot),
                after_cv=residuals(ecal, d["y"], d["variables"], rng, n_boot),
                calibrated_frac=float(np.mean(np.all(np.isfinite(ecal), 1))))
            d.setdefault("cal", {})[m] = ecal
        res["sets"][key] = r
        if figures:
            figure(plt, d["est"], d["y"], d["snr"], SNR_EDGES, f"{key}: estimate (mean of the draws) vs VIS reference",
                   out / "figures" / f"shape_pred_vs_ref_{key}.png")
            figure(plt, d["cal"], d["y"], d["snr"], SNR_EDGES,
                   f"{key}: after calibration in S/N$_i$ bins ({folds}-fold cross-validation)",
                   out / "figures" / f"shape_pred_vs_ref_{key}_calibrated.png")
    # transfer: D1 calibration applied to D2
    k1 = next((x for x in data_ if x.startswith("d1_")), None)
    k2 = next((x for x in data_ if x.startswith("d2_")), None)
    if k1 and k2:
        d1, d2 = data_[k1], data_[k2]
        res["transfer_d1_to_d2"] = {}
        for m in d2["est"]:
            if m not in d1["est"]:
                continue
            mc = fit_bins(d1["est"][m], d1["y"], d1["snr"], cal_edges)
            ecal = apply_bins(d2["est"][m], d2["snr"], cal_edges, mc)
            res["transfer_d1_to_d2"][m] = residuals(ecal, d2["y"], d2["variables"], rng, n_boot)
    out.mkdir(parents=True, exist_ok=True)
    (out / "shape_calibration.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    print(f"-> {out / 'shape_calibration.json'}" + (f", {out / 'figures'}/shape_pred_vs_ref_*.png" if figures else ""))
    return res


def _mc(v, key):
    if v.get(key) is None or not np.isfinite(v[key]):
        return "      -        "
    ci = v.get(f"{key}_ci")
    flag = "*" if ci and not (ci[0] <= 0 <= ci[1]) else " "
    return f"{v[key]:+.3f}" + (f" [{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "") + flag


def _block(r, label):
    print(f"    {label}")
    rows = [("all", r["all"])] + [(f"S/N {t}", v) for t, v in r["cuts"].items()]
    for name in ("snr_i", "resolution_i", "separation", "contrast"):
        rows += [(f"{name} {b_}", v) for b_, v in r.get(name, {}).items()]
    for lab, v in rows:
        print(f"      {lab:22s} n {v['e1']['n']:5d} | m " + " / ".join(_mc(v[q], "m") for q in Q)
              + " | c " + " / ".join(_mc(v[q], "c") for q in Q))


def print_res(res):
    print("(* : the 95 % bootstrap interval excludes 0)")
    for key, r in res["sets"].items():
        print(f"\n===== {key}: {r['n']} galaxies; calibration in S/N_i bins {res['cal_edges']} =====")
        for m, x in r["models"].items():
            print(f"  --- {m} (calibrated {100 * x['calibrated_frac']:.1f} %)")
            _block(x["before"], "before calibration")
            _block(x["after_cv"], f"after calibration ({res['folds']}-fold cross-validation)")
    for m, r in res.get("transfer_d1_to_d2", {}).items():
        print(f"\n===== transfer: {m} calibrated on D1, applied to D2 =====")
        _block(r, "residuals on D2")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--b", required=True, help="ab_predict cache of B (adaptive moments of the draws)")
    ap.add_argument("--o", help="ab_predict cache of B-Oracle, same rows")
    ap.add_argument("--n", help="folder of NoRecon's draws (norecon_<set>_<split>.npz)")
    ap.add_argument("--extra", nargs="*", default=[], help="NAME=DIR:KEY, e.g. A=.../ab_eval_ABam:A")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--cal-edges", nargs="+", type=float, default=list(SNR_EDGES))
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, a.set)
    extra = [(e.split("=", 1)[0],) + tuple(e.split("=", 1)[1].rsplit(":", 1)) for e in a.extra]
    run(cfg, a.b, a.o, a.n, extra, a.k, a.out, a.folds, a.n_boot, cal_edges=tuple(a.cal_edges))


if __name__ == "__main__":
    main()
