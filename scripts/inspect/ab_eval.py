# ab_eval.py
# Anna Preto
# AstroDeep Project
# Central galaxy and VIS decoding of the student latents (2026-11-30, Anna's evaluation plan, parts 1, 2), from the
# cache of ab_predict.py only (no model is run; CPU):
#   1. Rubin: K1 -> K2 (teacher), A -> K2, B -> K2 (means of the K draws) against the observation where it is the
#      truth (D1, isolated galaxies: i-band REGAUSS shapes with the catalogue Gaussian PSF, sizes, aperture fluxes per
#      band, chi2 per band of the residuals); on D2 the blended Rubin stamp is never the truth of the central: A and B
#      are compared with the teacher there (agreement), and the per-band residuals blend - model are described only.
#   2. VIS: the latents of A and B (and the teacher's) decoded by K1's frozen VIS decoder, against the observed VIS
#      target (masked central E_c: the observational reference) and against the teacher's VIS reconstruction
#      (agreement with the teacher), kept apart: e1, e2 (REGAUSS, Gaussian VIS PSF), size, centroid; R^2_id, rho^2, m, c
#      by S/N_i, separation, flux ratio (partner / target, VIS catalogue magnitudes) and Rubin blendedness.
#   Calibration of the predicted shape distributions: coverage and PIT of the observed shape within the shapes of the
#   single draws (k_cal per galaxy; the observation's own noise is not in the draws, so coverage below nominal is
#   expected at low S/N). Distributions of e1, e2, |e| of A, B, teacher and observation; bias and scatter.
#   Figures (house style / SciencePlots): predicted vs observed per S/N bin, distributions, PIT, galleries of the
#   first --n-gallery examples of the cache (a random draw, not chosen) with Rubin blend, Euclid VIS unmasked (target
#   and partner marked), VIS of the teacher / A / B, Rubin of the teacher / A / B, spread of A, residuals; per-band
#   residuals of a few examples.
# Outputs <deblend>/diagnostics/ab_eval/eval_<dataset>_<split>.json and figures/.
# Usage: python scripts/inspect/ab_eval.py <ML config> [--sets d2_test d1_test] [--n-gallery 12]

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

SNR_EDGES = (0, 10, 20, 50, 80, 1e9)
SEP_EDGES = (0, 1.0, 1.5, 2.0, 3.0, 1e9)
FR_EDGES = (0, 0.1, 0.3, 0.6, 1.0, 1e9)
SB_EDGES = (0, 0.1, 0.3, 0.6, 1e9)
RUNS = ("teacher", "A", "B")
ALL_RUNS = RUNS


def runs_in(c):
    # the teacher and the students present in the cache (2026-12-01: the B2 / B3 / A2 / DebVAder-Real caches hold
    # one student)
    return tuple(r for r in ALL_RUNS if r == "teacher" or f"rubin_{r}_mean" in c)


def set_runs(c):
    # the runs evaluated on this cache (every function below follows RUNS)
    global RUNS
    RUNS = runs_in(c)
    return RUNS


def students():
    return tuple(r for r in RUNS if r != "teacher")


def measure(c):
    # shapes of every image of interest at the target position -> {name: DataFrame-like dict of arrays}
    runs = runs_in(c)
    N = len(c["rows"])
    sig = c["meta_psf_sigma_i"] / ac.RS if "meta_psf_sigma_i" in c else np.full(N, 3.5)
    pe1 = c.get("meta_psf_e1_i", np.zeros(N))
    pe2 = c.get("meta_psf_e2_i", np.zeros(N))
    vpsf = float(c["vis_psf_px"])
    jobs, keys = [], []
    for i in range(N):
        tr, te = c["pos_t_r"][i], c["pos_t_e"][i]
        wr = c["rubin_w"][i, ..., ac.IB] > 0
        we = c["vis_w_target"][i] > 0
        ones_r, ones_e = np.ones_like(wr), np.ones_like(we)
        jobs.append((c["rubin_obs"][i, ..., ac.IB].astype(np.float64), wr, tr, float(sig[i]), float(pe1[i]),
                     float(pe2[i])))
        keys.append(("rubin_obs", i))
        for r in runs:
            img = c["rubin_teacher"][i] if r == "teacher" else c[f"rubin_{r}_mean"][i]
            jobs.append((img[..., ac.IB].astype(np.float64), ones_r, tr, float(sig[i]), float(pe1[i]), float(pe2[i])))
            keys.append((f"rubin_{r}", i))
        jobs.append((c["vis_raw"][i].astype(np.float64), we, te, vpsf))
        keys.append(("vis_obs", i))
        for r in runs:
            img = c["vis_teacher"][i] if r == "teacher" else c[f"vis_{r}_mean"][i]
            jobs.append((img.astype(np.float64), ones_e, te, vpsf))
            keys.append((f"vis_{r}", i))
    res = ac.shapes_at_many(jobs)
    out = {}
    for (name, i), s in zip(keys, res):
        d = out.setdefault(name, {q: np.full(N, np.nan) for q in ("e1", "e2", "sigma", "x", "y", "flux", "e1_rg",
                                                                    "e2_rg")})
        for q in d:
            d[q][i] = s[q] if s[q] is not None else np.nan
    return out


def aperture_fluxes(c, radius_r=6.0, radius_e=12.0):
    # aperture flux per Rubin band at the target (obs and models) and VIS
    N, n = c["rubin_obs"].shape[:2]
    yy, xx = np.indices((n, n))
    ne = c["vis_raw"].shape[1]
    ye, xe = np.indices((ne, ne))
    out = {}
    for i in range(N):
        a = np.hypot(xx - c["pos_t_r"][i, 0], yy - c["pos_t_r"][i, 1]) <= radius_r
        ae = np.hypot(xe - c["pos_t_e"][i, 0], ye - c["pos_t_e"][i, 1]) <= radius_e
        for name, img in [("obs", c["rubin_obs"][i]), ("teacher", c["rubin_teacher"][i])] + \
                [(r, c[f"rubin_{r}_mean"][i]) for r in students()]:
            out.setdefault(f"rubin_{name}", np.zeros((N, img.shape[-1])))[i] = (img * a[..., None]).sum((0, 1))
        we = c["vis_w_target"][i] > 0
        for name, img in [("obs", np.where(we, c["vis_raw"][i], 0))] + \
                [(r, c["vis_teacher"][i] if r == "teacher" else c[f"vis_{r}_mean"][i]) for r in RUNS]:
            out.setdefault(f"vis_{name}", np.zeros(N))[i] = float((img * ae).sum())
    return out


def chi2_bands(c):
    # chi2 per pixel and band of obs - model on the valid pixels (D1: the truth; D2: the blend, partner included)
    out = {}
    w = c["rubin_w"]
    npx = np.maximum((w > 0).sum((1, 2)), 1)
    for r in RUNS:
        m = c["rubin_teacher"] if r == "teacher" else c[f"rubin_{r}_mean"]
        out[r] = (w * (c["rubin_obs"] - m.astype(np.float32)) ** 2).sum((1, 2)) / npx
    return out


def metrics(y, x):
    from dp2_cutouts.deblend.evaluate import shape_metrics
    s = shape_metrics(y, x)
    if s.get("n", 0) >= 10:
        d = np.asarray(y, float) - np.asarray(x, float)
        ok = np.isfinite(d) & (np.abs(y) < 1) & (np.abs(x) < 1)
        s.update(rmse=float(np.sqrt(np.mean(d[ok] ** 2))), bias=float(np.mean(d[ok])), scatter=float(np.std(d[ok])))
    return s


def binned(fn, var, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (var >= lo) & (var < hi)
        out[f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = fn(sel)
    return out


def coverage_pit(samples, ref):
    from dp2_cutouts.deblend.evaluate import coverage
    ok = np.isfinite(ref) & (np.isfinite(samples).sum(1) >= 3)
    pit = np.array([np.mean(samples[i][np.isfinite(samples[i])] <= ref[i]) for i in np.flatnonzero(ok)])
    return dict(coverage(samples, ref), n=int(ok.sum()), pit_hist=np.histogram(pit, bins=10, range=(0, 1))[0].tolist())


def evaluate_set(c, dset):
    meas = measure(c)
    flux = aperture_fluxes(c)
    chi2 = chi2_bands(c)
    snr = c.get("meta_snr_i", np.full(len(c["rows"]), np.nan)).astype(float)
    res = dict(n=int(len(c["rows"])), k=int(c["k"]), unfinished=c["unfinished"].tolist())
    vs = float(c["vs"])
    # 1. Rubin
    rub = {}
    for r in RUNS:
        m = meas[f"rubin_{r}"]
        if dset == "d1":                         # against the truth
            o = meas["rubin_obs"]
            rub[r] = dict(
                by_snr={q: binned(lambda s, q=q: metrics(m[f"{q}_rg"][s], o[f"{q}_rg"][s]), snr, SNR_EDGES)
                        for q in ("e1", "e2")},
                size_bias=binned(lambda s: float(np.nanmedian(m["sigma"][s] / o["sigma"][s] - 1)), snr, SNR_EDGES),
                flux_bias_per_band=np.nanmedian(flux[f"rubin_{r}"] / flux["rubin_obs"] - 1, 0).tolist(),
                chi2_per_band_median=np.median(chi2[r], 0).tolist())
        else:                                    # agreement with the teacher (no Rubin truth of the central)
            t = meas["rubin_teacher"]
            rub[r] = dict(vs_teacher={q: binned(lambda s, q=q: metrics(m[f"{q}_rg"][s], t[f"{q}_rg"][s]), snr,
                                                SNR_EDGES) for q in ("e1", "e2")} if r != "teacher" else None,
                          blend_minus_model_chi2_per_band_median=np.median(chi2[r], 0).tolist())
    res["rubin"] = rub
    # 2. VIS: observational reference and teacher, kept apart
    o, t = meas["vis_obs"], meas["vis_teacher"]
    variables = {"snr_i": (snr, SNR_EDGES)}
    if dset == "d2":
        variables["separation_arcsec"] = (c["sep_arcsec"], SEP_EDGES)
        fr = 10 ** (-0.4 * (c["meta_partner_vis_mag"] - c["meta_euclid_vis_mag"]))
        variables["flux_ratio"] = (fr, FR_EDGES)
        variables["blendedness"] = (c.get("meta_sb_rubin", np.full(len(snr), np.nan)), SB_EDGES)
    vis = {}
    for r in RUNS:
        m = meas[f"vis_{r}"]
        cen_obs = np.hypot(m["x"] - o["x"], m["y"] - o["y"]) * vs
        cen_t = np.hypot(m["x"] - t["x"], m["y"] - t["y"]) * vs
        d = {}
        for vname, (v, edges) in variables.items():
            d[vname] = dict(
                vs_obs={q: binned(lambda s, q=q: metrics(m[f"{q}_rg"][s], o[f"{q}_rg"][s]), v, edges)
                        for q in ("e1", "e2")},
                vs_teacher=None if r == "teacher" else
                {q: binned(lambda s, q=q: metrics(m[f"{q}_rg"][s], t[f"{q}_rg"][s]), v, edges) for q in ("e1", "e2")},
                size_vs_obs=binned(lambda s: float(np.nanmedian(m["sigma"][s] / o["sigma"][s] - 1)), v, edges),
                centroid_vs_obs_arcsec=binned(lambda s: float(np.nanmedian(cen_obs[s])), v, edges),
                centroid_vs_teacher_arcsec=None if r == "teacher" else
                binned(lambda s: float(np.nanmedian(cen_t[s])), v, edges))
        d["flux_vs_obs_median"] = float(np.nanmedian(flux[f"vis_{r}"] / flux["vis_obs"] - 1))
        vis[r] = d
    res["vis"] = vis
    # calibration of the predicted shape distributions
    cal = {}
    for r in students():
        cal[r] = {f"vis_{q}": coverage_pit(c[f"cal_vis_{r}_{q}_rg"], o[f"{q}_rg"]) for q in ("e1", "e2")}
        if dset == "d1":
            cal[r].update({f"rubin_{q}": coverage_pit(c[f"cal_rubin_{r}_{q}_rg"], meas["rubin_obs"][f"{q}_rg"])
                           for q in ("e1", "e2")})
    res["calibration"] = cal
    # distributions
    dist = {}
    for side in ("vis", "rubin"):
        names = ["obs"] + list(RUNS) if (side == "vis" or dset == "d1") else list(RUNS)
        for nm in names:
            mm = meas[f"{side}_{nm}"]
            e = np.hypot(mm["e1_rg"], mm["e2_rg"])
            ok = np.isfinite(e) & (e < 1)
            dist[f"{side}_{nm}"] = dict(n=int(ok.sum()), mean_e1=float(np.nanmean(mm["e1_rg"][ok])),
                                        mean_e2=float(np.nanmean(mm["e2_rg"][ok])), std_e1=float(np.nanstd(mm["e1_rg"][ok])),
                                        std_e2=float(np.nanstd(mm["e2_rg"][ok])), median_abs_e=float(np.nanmedian(e[ok])))
    res["distributions"] = dist
    return res, meas, flux


# ----------------------------------------------------------------------------- figures
def fig_pred_vs_obs(plt, meas, c, side, ref, names, out, tag, gridsize=30):
    import plot_k1_ellipticity as pk
    snr = c["meta_snr_i"].astype(float)
    bins = ((10, 20), (20, 50), (50, 80), (80, np.inf))
    for q in ("e1", "e2"):
        x = meas[f"{side}_{ref}"][f"{q}_rg"]
        fig, axs = plt.subplots(len(names), len(bins), figsize=(3.0 * len(bins) + 0.8, 3.1 * len(names)),
                                constrained_layout=True, squeeze=False)
        hb = None
        for i, nm in enumerate(names):
            y = meas[f"{side}_{nm}"][f"{q}_rg"]
            ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < 1) & (np.abs(y) < 1)
            for j, (lo, hi) in enumerate(bins):
                s = ok & (snr >= lo) & (snr < hi)
                hb, _ = pk.panel(axs[i, j], y[s], x[s], q, lo, hi, 20, gridsize, ylabel=j == 0)
                if j == 0:
                    axs[i, j].set_ylabel(f"{nm} predicted $e_{q[-1]}$")
                axs[i, j].set_xlabel(f"{ref} $e_{q[-1]}$")
        fig.colorbar(hb, ax=axs, fraction=0.012, pad=0.01, label="counts")
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{tag}_{side}_{q}_vs_{ref}.{ext}")
        plt.close(fig)


def fig_distributions(plt, meas, out, tag, sides):
    fig, axs = plt.subplots(len(sides), 3, figsize=(10, 3.2 * len(sides)), constrained_layout=True, squeeze=False)
    for i, (side, names) in enumerate(sides):
        for j, q in enumerate(("e1", "e2", "|e|")):
            ax = axs[i, j]
            for nm in names:
                mm = meas[f"{side}_{nm}"]
                v = np.hypot(mm["e1_rg"], mm["e2_rg"]) if q == "|e|" else mm[f"{q}_rg"]
                v = v[np.isfinite(v) & (np.abs(v) < 1)]
                ax.hist(v, bins=40, range=(0, 1) if q == "|e|" else (-1, 1), histtype="step", density=True, label=nm)
            ax.set_xlabel(f"{side} {q}")
        axs[i, 0].legend(fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{tag}_distributions.{ext}")
    plt.close(fig)


def fig_pit(plt, res, out, tag):
    cal = res["calibration"]
    keys = sorted({k for r in cal.values() for k in r})
    fig, axs = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3), constrained_layout=True, squeeze=False)
    for j, k in enumerate(keys):
        for r in students():
            h = cal[r].get(k, {}).get("pit_hist")
            if h:
                axs[0, j].step(np.linspace(0.05, 0.95, 10), np.asarray(h) / max(sum(h), 1) * 10, where="mid", label=r)
        axs[0, j].axhline(1, ls="--", c="k", lw=0.8)
        axs[0, j].set_title(k)
        axs[0, j].set_xlabel("PIT")
    axs[0, 0].legend(fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{tag}_pit.{ext}")
    plt.close(fig)


def fig_gallery(plt, c, out, tag, n):
    n = min(int(n), len(c["rows"]))
    cols = ["Rubin $i$ (input)", "Euclid VIS (unmasked)", "VIS teacher", "VIS A", "VIS B", "Rubin teacher",
            "Rubin A mean", "Rubin B mean", "A spread", "input $-$ A", "input $-$ B"]
    fig, axs = plt.subplots(n, len(cols), figsize=(1.6 * len(cols), 1.7 * n), squeeze=False)
    for i in range(n):
        obs = c["rubin_obs"][i, ..., ac.IB]
        w = c["rubin_w"][i, ..., ac.IB]
        s = float(np.median(1 / np.sqrt(w[w > 0]))) if (w > 0).any() else 1.0
        top = max(float(np.nanmax(obs)), 5 * s)
        vr = c["vis_raw"][i]
        vi = c["vis_ivar"][i]
        es = float(np.median(1 / np.sqrt(vi[vi > 0]))) if (vi > 0).any() else 1.0
        etop = max(float(np.nanmax(c["vis_teacher"][i])), 5 * es)
        panels = [("r", obs), ("e", vr), ("e", c["vis_teacher"][i]), ("e", c["vis_A_mean"][i]),
                  ("e", c["vis_B_mean"][i]), ("r", c["rubin_teacher"][i, ..., ac.IB]),
                  ("r", c["rubin_A_mean"][i, ..., ac.IB]), ("r", c["rubin_B_mean"][i, ..., ac.IB]),
                  ("s", c["rubin_A_std"][i, ..., ac.IB].astype(float)),
                  ("d", obs - c["rubin_A_mean"][i, ..., ac.IB]), ("d", obs - c["rubin_B_mean"][i, ..., ac.IB])]
        for j, (kind, img) in enumerate(panels):
            ax = axs[i, j]
            if kind == "r":
                ax.imshow(ac.asinh_stretch(img, top, max(top / 10, s)), origin="lower", cmap="gray_r", vmin=0, vmax=1)
            elif kind == "e":
                ax.imshow(ac.asinh_stretch(img, etop, max(etop / 10, es)), origin="lower", cmap="gray_r", vmin=0,
                          vmax=1)
            elif kind == "s":
                ax.imshow(img, origin="lower", cmap="magma", vmin=0, vmax=3 * s)
            else:
                ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-5 * s, vmax=5 * s)
            if kind in ("r", "s", "d"):
                ax.plot(*c["pos_t_r"][i], "+", c="orange", ms=6, mew=0.8)
                if "pos_p_r" in c:
                    ax.plot(*c["pos_p_r"][i], "x", c="cyan", ms=6, mew=0.8)
            elif j == 1:
                ax.plot(*c["pos_t_e"][i], "+", c="orange", ms=6, mew=0.8)
                if "pos_p_e" in c:
                    ax.plot(*c["pos_p_e"][i], "x", c="cyan", ms=6, mew=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j], fontsize=7)
        lab = f"S/N$_i$ {c['meta_snr_i'][i]:.0f}"
        if "sep_arcsec" in c:
            lab += f"\nsep {c['sep_arcsec'][i]:.2f}\""
        axs[i, 0].set_ylabel(lab, fontsize=6)
    fig.text(0.01, 0.005, "+ target (catalogue), x partner (Euclid catalogue); residuals and spread on +-5 sigma / 0-3 sigma "
             "of the Rubin noise", fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{tag}_gallery.{ext}", dpi=150)
    plt.close(fig)


def fig_band_residuals(plt, c, out, tag, n=3):
    bands = "ugrizy"
    n = min(n, len(c["rows"]))
    fig, axs = plt.subplots(3 * n, 6, figsize=(9, 4.8 * n), squeeze=False)
    for i in range(n):
        for b in range(6):
            obs, w = c["rubin_obs"][i, ..., b], c["rubin_w"][i, ..., b]
            s = float(np.median(1 / np.sqrt(w[w > 0]))) if (w > 0).any() else 1.0
            top = max(float(np.nanmax(obs)), 5 * s)
            for k, (img, kind) in enumerate([(obs, "r"), (c["rubin_A_mean"][i, ..., b], "r"),
                                             (obs - c["rubin_A_mean"][i, ..., b], "d")]):
                ax = axs[3 * i + k, b]
                if kind == "r":
                    ax.imshow(ac.asinh_stretch(img, top, max(top / 10, s)), origin="lower", cmap="gray_r", vmin=0,
                              vmax=1)
                else:
                    ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-5 * s, vmax=5 * s)
                ax.set_xticks([])
                ax.set_yticks([])
                if b == 0:
                    ax.set_ylabel(["input", "A mean", "input $-$ A"][k], fontsize=7)
                if i == 0 and k == 0:
                    ax.set_title(bands[b], fontsize=8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{tag}_band_residuals.{ext}", dpi=150)
    plt.close(fig)


def run(cfg, sets=("d2_test", "d1_test"), n_gallery=12, out=None, usetex=False):
    d = ac.cache_dir(cfg, out)
    figs = d / "figures"
    figs.mkdir(exist_ok=True)
    plt = ac.style(usetex)
    allres = {}
    for s in sets:
        dset, split = s.split("_", 1)
        c = ac.load_cache(d, dset, split)
        if c is None:
            print(f"{s}: no cache (run ab_predict.py)")
            continue
        set_runs(c)
        res, meas, _ = evaluate_set(c, dset)
        (d / f"eval_{s}.json").write_text(json.dumps(res, indent=1, default=float))
        allres[s] = res
        print_summary(s, res)
        fig_pred_vs_obs(plt, meas, c, "vis", "obs", list(RUNS), figs, s)
        if dset == "d1":
            fig_pred_vs_obs(plt, meas, c, "rubin", "obs", list(RUNS), figs, s)
        else:
            fig_pred_vs_obs(plt, meas, c, "vis", "teacher", list(students()), figs, s)
            fig_pred_vs_obs(plt, meas, c, "rubin", "teacher", list(students()), figs, s)
        fig_distributions(plt, meas, figs, s, [("vis", ["obs"] + list(RUNS))] +
                          [("rubin", (["obs"] if dset == "d1" else []) + list(RUNS))])
        fig_pit(plt, res, figs, s)
        if students() == ("A", "B"):
            fig_gallery(plt, c, figs, s, n_gallery)
        if "A" in students():
            fig_band_residuals(plt, c, figs, s)
        print(f"{s}: figures in {figs}")
    return allres


def print_summary(s, res):
    g = lambda d, k: "-" if not d or d.get(k) is None or not np.isfinite(d.get(k)) else f"{d[k]:+.3f}"  # noqa: E731
    print(f"\n========== {s}: {res['n']} examples, K = {res['k']} draws "
          f"{'(UNFINISHED: ' + ', '.join(res['unfinished']) + ')' if res['unfinished'] else ''} ==========")
    print("  VIS (REGAUSS) vs the observed target, by S/N_i: R2 / rho2 / m / c of e1 | e2")
    for r, v in res["vis"].items():
        for b in v["snr_i"]["vs_obs"]["e1"]:
            e1, e2 = v["snr_i"]["vs_obs"]["e1"][b], v["snr_i"]["vs_obs"]["e2"][b]
            print(f"    {r:8s} {b:>8s} n {e1.get('n', 0):4d}  " + " ".join(g(e1, k) for k in ("R2", "rho2", "m", "c"))
                  + " | " + " ".join(g(e2, k) for k in ("R2", "rho2", "m", "c"))
                  + f"  size {g(v['snr_i']['size_vs_obs'], b)}  centroid {v['snr_i']['centroid_vs_obs_arcsec'][b]:.3f}\"")
    if any(v["snr_i"]["vs_teacher"] for v in res["vis"].values()):
        print("  VIS vs the teacher's VIS (agreement with the teacher), by S/N_i: R2 / m of e1 | e2")
        for r, v in res["vis"].items():
            if not v["snr_i"]["vs_teacher"]:
                continue
            for b in v["snr_i"]["vs_teacher"]["e1"]:
                e1, e2 = v["snr_i"]["vs_teacher"]["e1"][b], v["snr_i"]["vs_teacher"]["e2"][b]
                print(f"    {r:8s} {b:>8s} {g(e1, 'R2')} {g(e1, 'm')} | {g(e2, 'R2')} {g(e2, 'm')}")
    for r, v in res["rubin"].items():
        if "by_snr" in v:
            print(f"  Rubin i vs truth (D1) {r}: " + "; ".join(
                f"{b} R2 {g(v['by_snr']['e1'][b], 'R2')}/{g(v['by_snr']['e2'][b], 'R2')} m "
                f"{g(v['by_snr']['e1'][b], 'm')}/{g(v['by_snr']['e2'][b], 'm')}" for b in v["by_snr"]["e1"])
                  + f"; flux bias per band {np.round(v['flux_bias_per_band'], 3).tolist()}")
    for r, cal in res["calibration"].items():
        print(f"  calibration {r}: " + "; ".join(f"{k} cov68 {v.get('cov68', np.nan):.2f} cov95 "
                                                  f"{v.get('cov95', np.nan):.2f} (n {v['n']})" for k, v in cal.items()))


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--sets", nargs="+", default=["d2_test", "d1_test"])
    ap.add_argument("--n-gallery", type=int, default=12)
    ap.add_argument("--out")
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    run(MLConfig.load(a.config), tuple(a.sets), a.n_gallery, a.out, a.usetex)


if __name__ == "__main__":
    main()
