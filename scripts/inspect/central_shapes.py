# central_shapes.py
# Anna Preto
# AstroDeep Project
# Do A and B improve the shapes of the D2 centrals over the blended Rubin stamp? (2026-11-30, Anna.) From the cache of
# ab_predict.py only (no model is run; CPU). On the same D2 galaxies, the i-band REGAUSS shape (catalogue Gaussian
# PSF) at the target's catalogue position of:
#   blend    the Rubin input itself (what one measures without deblending),
#   teacher  K2 o K1 (privileged VIS information),
#   A, B     the means of their K draws decoded by K2 (Rubin only), and, as a second estimator, the mean of the shapes
#            of their single draws (A_draws, B_draws: no rounding by the averaging of images),
# against the Euclid reference: the VIS REGAUSS shape of the target (Gaussian VIS PSF; neighbours masked). Both
# instruments in the same frame (x column = west, y row = north), the same distortion definition, each corrected for
# its own PSF. R^2_id, rho^2, RMSE, m, c by S/N_i, separation, flux ratio (partner / target, VIS) and Rubin blending
# entropy (sb_rubin), and the paired changes (method - blend, 95 % bootstrap over galaxies valid for both). Ceiling:
# the same Rubin vs VIS agreement on isolated D1 galaxies (the cache of D1).
# Outputs <deblend>/diagnostics/ab_eval/central_shapes.json and figures/central_*.png.
# Usage: python scripts/inspect/central_shapes.py <ML config> [--d2 test] [--d1 test]

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

SNR_EDGES = (0, 10, 20, 50, 80, 1e9)
SEP_EDGES = (0, 1.0, 1.5, 2.0, 1e9)
FR_EDGES = (0, 0.3, 0.6, 1.0, 1e9)
SB_EDGES = (0, 0.1, 0.3, 0.6, 1e9)
METHODS = ("blend", "teacher", "A", "B", "A_draws", "B_draws")
KEYS = ("R2", "rho2", "rmse", "m", "c")


def metrics(y, x):
    from dp2_cutouts.deblend.evaluate import linear_mc
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x) & (np.abs(y) < 1) & (np.abs(x) < 1)
    out = dict(n=int(ok.sum()))
    if ok.sum() < 10:
        return out
    y, x = y[ok], x[ok]
    ss = np.sum((x - x.mean()) ** 2)
    out.update(R2=float(1 - np.sum((y - x) ** 2) / ss) if ss > 0 else np.nan,
               rho2=float(np.corrcoef(x, y)[0, 1] ** 2), rmse=float(np.sqrt(np.mean((y - x) ** 2))))
    out["m"], out["c"] = (float(v) for v in linear_mc(y, x))
    return out


def paired(ya, yb, x, n_boot, rng):
    # metric(ya) - metric(yb) on the galaxies valid for ya, yb and x; 95 % bootstrap
    ok = np.isfinite(ya) & np.isfinite(yb) & np.isfinite(x) & (np.abs(ya) < 1) & (np.abs(yb) < 1) & (np.abs(x) < 1)
    if ok.sum() < 20:
        return None
    ya, yb, x = ya[ok], yb[ok], x[ok]
    pt = {k: metrics(ya, x).get(k, np.nan) - metrics(yb, x).get(k, np.nan) for k in KEYS}
    bs = {k: [] for k in KEYS}
    for _ in range(int(n_boot)):
        i = rng.integers(0, len(x), len(x))
        ma, mb = metrics(ya[i], x[i]), metrics(yb[i], x[i])
        for k in KEYS:
            bs[k].append(ma.get(k, np.nan) - mb.get(k, np.nan))
    return {k: dict(value=float(pt[k]), ci=[float(v) for v in np.nanpercentile(bs[k], [2.5, 97.5])]) for k in KEYS} | \
        dict(n=int(ok.sum()))


def shapes(c):
    import ab_eval
    meas = ab_eval.measure(c)
    out = {"blend": meas["rubin_obs"], "teacher": meas["rubin_teacher"], "A": meas["rubin_A"], "B": meas["rubin_B"],
           "euclid": meas["vis_obs"]}
    for r in ("A", "B"):
        if f"cal_rubin_{r}_e1_rg" in c:
            out[f"{r}_draws"] = {q: np.nanmean(np.where(np.abs(c[f"cal_rubin_{r}_{q}"]) < 1, c[f"cal_rubin_{r}_{q}"],
                                                        np.nan), 1) for q in ("e1_rg", "e2_rg")}
    return out


def binned(fn, v, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (v >= lo) & (v < hi)
        out[f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = fn(s)
    return out


def run(cfg, d2="test", d1="test", out=None, n_boot=300, usetex=False):
    d = ac.cache_dir(cfg, out)
    c = ac.load_cache(d, "d2", d2)
    if c is None:
        raise SystemExit(f"no D2 {d2} cache: run ab_predict.py")
    S = shapes(c)
    eu = S["euclid"]
    variables = dict(snr_i=(c["meta_snr_i"].astype(float), SNR_EDGES), separation=(c["sep_arcsec"], SEP_EDGES),
                     flux_ratio=(10 ** (-0.4 * (c["meta_partner_vis_mag"] - c["meta_euclid_vis_mag"])), FR_EDGES),
                     blending_entropy=(c.get("meta_sb_rubin", np.full(len(c["rows"]), np.nan)).astype(float), SB_EDGES))
    rng = np.random.default_rng(0)
    res = dict(n=int(len(c["rows"])), d2=d2, unfinished=c["unfinished"].tolist(), methods=[m for m in METHODS if m in S],
               reference="Euclid VIS REGAUSS of the target (Gaussian VIS PSF, neighbours masked)")
    for vname, (v, edges) in variables.items():
        r = {}
        for q in ("e1", "e2"):
            x = eu[f"{q}_rg"]
            r[q] = binned(lambda s, q=q, x=x: {m: metrics(S[m][f"{q}_rg"][s], x[s]) for m in res["methods"]} |
                          {f"d_{m}": paired(S[m][f"{q}_rg"][s], S["blend"][f"{q}_rg"][s], x[s], n_boot, rng)
                           for m in res["methods"] if m != "blend"}, v, edges)
        res[vname] = r
    res["all"] = {q: {m: metrics(S[m][f"{q}_rg"], eu[f"{q}_rg"]) for m in res["methods"]} |
                  {f"d_{m}": paired(S[m][f"{q}_rg"], S["blend"][f"{q}_rg"], eu[f"{q}_rg"], n_boot, rng)
                   for m in res["methods"] if m != "blend"} for q in ("e1", "e2")}
    c1 = ac.load_cache(d, "d1", d1)
    if c1 is not None:                           # the ceiling: isolated D1, Rubin vs VIS
        S1 = shapes(c1)
        s1 = c1["meta_snr_i"].astype(float)
        res["d1_ceiling_rubin_vs_vis"] = {q: binned(lambda s, q=q: metrics(S1["blend"][f"{q}_rg"][s],
                                                                           S1["euclid"][f"{q}_rg"][s]), s1, SNR_EDGES)
                                          for q in ("e1", "e2")}
    (d / "central_shapes.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    figures(ac.style(usetex), S, c, d / "figures")
    print(f"-> {d / 'central_shapes.json'}, figures/central_*.png")
    return res


def figures(plt, S, c, figs, gridsize=25):
    import plot_k1_ellipticity as pk
    figs.mkdir(exist_ok=True)
    snr = c["meta_snr_i"].astype(float)
    bins = ((10, 20), (20, 50), (50, 80), (80, np.inf))
    rows = [m for m in ("blend", "teacher", "A", "B") if m in S]
    for q in ("e1", "e2"):
        x = S["euclid"][f"{q}_rg"]
        fig, axs = plt.subplots(len(rows), len(bins), figsize=(3.0 * len(bins) + 0.8, 3.1 * len(rows)),
                                constrained_layout=True, squeeze=False)
        hb = None
        for i, m in enumerate(rows):
            y = S[m][f"{q}_rg"]
            ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < 1) & (np.abs(y) < 1)
            for j, (lo, hi) in enumerate(bins):
                s = ok & (snr >= lo) & (snr < hi)
                hb, _ = pk.panel(axs[i, j], y[s], x[s], q, lo, hi, 10, gridsize, ylabel=j == 0)
                axs[i, j].set_xlabel(f"Euclid VIS $e_{q[-1]}$")
                if j == 0:
                    axs[i, j].set_ylabel(f"Rubin {m} $e_{q[-1]}$")
        fig.colorbar(hb, ax=axs, fraction=0.012, pad=0.01, label="counts")
        for ext in ("pdf", "png"):
            fig.savefig(figs / f"central_{q}_vs_euclid.{ext}")
        plt.close(fig)


def print_res(res):
    f = lambda v, fm="{:+.3f}": "-" if v is None or not np.isfinite(v) else fm.format(v)  # noqa: E731
    print(f"\n========== D2 centrals ({res['d2']}, {res['n']} galaxies): Rubin shapes vs the Euclid reference "
          f"{'(UNFINISHED: ' + ', '.join(res['unfinished']) + ')' if res['unfinished'] else ''} ==========")
    print("  R2 / rho2 / RMSE / m / c (e1 | e2); then the paired changes vs the blend: dR2, dRMSE, dm [95 %]")
    for vname in ("all", "snr_i", "separation", "flux_ratio", "blending_entropy"):
        groups = {"all": {"e1": res["all"]["e1"], "e2": res["all"]["e2"]}} if vname == "all" else None
        print(f"\n  by {vname}:")
        bins = ["all"] if vname == "all" else list(res[vname]["e1"])
        for b in bins:
            e1 = res["all"]["e1"] if vname == "all" else res[vname]["e1"][b]
            e2 = res["all"]["e2"] if vname == "all" else res[vname]["e2"][b]
            print(f"    [{b}]")
            for m in res["methods"]:
                a1, a2 = e1[m], e2[m]
                line = (f"      {m:8s} n {a1.get('n', 0):4d}  " + " ".join(f(a1.get(k)) for k in KEYS) + " | "
                        + " ".join(f(a2.get(k)) for k in KEYS))
                d1_, d2_ = e1.get(f"d_{m}"), e2.get(f"d_{m}")
                if d1_ and d2_:
                    line += ("   d vs blend: R2 " + "/".join(f"{d[ 'R2']['value']:+.2f}[{d['R2']['ci'][0]:+.2f},"
                                                         f"{d['R2']['ci'][1]:+.2f}]" for d in (d1_, d2_))
                             + "  m " + "/".join(f"{d['m']['value']:+.2f}[{d['m']['ci'][0]:+.2f},{d['m']['ci'][1]:+.2f}]"
                                                 for d in (d1_, d2_)))
                print(line)
        _ = groups
    if "d1_ceiling_rubin_vs_vis" in res:
        cc = res["d1_ceiling_rubin_vs_vis"]
        print("\n  ceiling, isolated D1, Rubin vs VIS: " + "; ".join(
            f"S/N {b} R2 {f(cc['e1'][b].get('R2'), '{:.2f}')}/{f(cc['e2'][b].get('R2'), '{:.2f}')} m "
            f"{f(cc['e1'][b].get('m'), '{:+.2f}')}/{f(cc['e2'][b].get('m'), '{:+.2f}')}" for b in cc["e1"]))


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--d2", default="test")
    ap.add_argument("--d1", default="test")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.d2, a.d1, a.out, a.boot, a.usetex)


if __name__ == "__main__":
    main()
