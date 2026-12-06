# teacher_bands.py
# Anna Preto
# AstroDeep Project
# The teachers' Rubin images in every band (2026-12-06, Anna: "et les bandes que Euclid n'a pas ?"). K2 decodes the six
# Rubin bands ugrizy from a latent read from VIS alone (550-900 nm: no u, little g, no y); until now only Rubin i was
# measured, and the other bands had a single number per band (ab_eval: median of model / obs - 1 of an aperture flux,
# whose noisy denominator biases the median in the shallow bands u and y). Nothing is retrained or decoded: the
# teacher images stored by ab_predict in its caches (rubin_teacher, all bands; cache of B for K1-K2, of B' for
# K1'-K2') against the observed isolated galaxies of D1 (the truth), per band:
#   flux       aperture (radius 6 px at the target, valid pixels) of obs and teacher; S/N_b = F_obs / sigma_F; by S/N_b
#              bin: median of F_t / F_o - 1, sum ratio sum F_t / sum F_o - 1 (not biased by a noisy denominator),
#              pull (F_t - F_o) / sigma_F (median, NMAD: 0 and 1 for a perfect noiseless model);
#   colours    u-g, g-r, r-i, i-z, z-y (aperture magnitudes) where both bands have S/N_b >= 10: median and NMAD of
#              colour_teacher - colour_obs, R^2 (identity) and rho^2, by the pair's lower S/N_b;
#   chi2       per pixel of (obs - teacher) * sqrt(ivar) on the valid pixels, aperture and whole stamp (1 for a perfect
#              model), against the null model (no galaxy);
#   shapes     ngmix (psf_benchmark.ngmix_shape, the true local PSF of the band: psf_bands_eval.npz) of obs and
#              teacher in every band; teacher_b against obs_b (R^2, rho^2, OLS slope of obs on teacher, median |e|,
#              failures) by S/N_b, teacher_b and obs_b against VIS obs (ngmix, its true PSF), and how much the
#              teacher's shape changes from band to band (rho^2 of teacher_b against teacher_i, the same for the
#              observations at S/N_b >= 30).
# Writes <deblend>/diagnostics/teacher_bands/teacher_bands.npz (measurements only, no pixels), .json, .md, .png.
# CPU only (a process pool for ngmix).
# Usage: python scripts/inspect/teacher_bands.py <ML config> --teacher LABEL=CACHE_DIR [--teacher ...] [--set d1 test]
#        [--psf-dir DIR] [--workers N] [--max-n N] [--out DIR] [--analyse-only]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import psf_benchmark as pb  # noqa: E402
import psf_eval as pe  # noqa: E402

BANDS = "ugrizy"
COLOURS = (("u", "g"), ("g", "r"), ("r", "i"), ("i", "z"), ("z", "y"))
SNR_B = (0, 5, 10, 30, 100, 1e9)
COL_SNR = (10, 30, 100, 1e9)
RADIUS = 6.0
T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def lab(lo, hi):
    return f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"


def nmad(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


# ----------------------------------------------------------------------------- inputs
def psf_tables(d, tag):
    # every band's Rubin kernel and the VIS PSF of the rows of one evaluation set (dataset_split tag)
    R = np.load(d / "psf_bands_eval.npz")
    V = np.load(d / "vis_psf_eval.npz")
    bands = [str(b) for b in R["bands"]]
    if bands != list(BANDS):
        raise RuntimeError(f"unexpected Rubin bands {bands}")
    rds, rrow = pe.datasets_of(R), np.asarray(R["row"])
    sel = np.flatnonzero(rds == tag)
    ok = np.asarray(R["ok"])[sel]
    kern = np.asarray(R["kernel"][sel], np.float64)                         # (n, 6, k, k)
    rk = {int(rrow[i]): j for j, i in enumerate(sel)}
    vds, vrow, vok = pe.datasets_of(V), np.asarray(V["row"]), np.asarray(V["ok"])
    vsel = np.flatnonzero((vds == tag) & vok)
    vpsf = np.asarray(V["psf"][vsel], np.float64)
    vk = {int(vrow[i]): j for j, i in enumerate(vsel)}
    return ok, kern, rk, vpsf, vk


def load_teachers(teachers, dset, sp):
    names = ["rows", "rubin_obs", "rubin_w", "rubin_teacher", "pos_t_r", "vis_raw", "vis_ivar", "vis_fill", "pos_t_e",
             "meta_snr_i"]
    caches = {}
    for label, d in teachers.items():
        p = ac.cache_path(d, dset, sp)
        if not p.exists():
            raise FileNotFoundError(p)
        caches[label] = pe.cache_keys(p, names if not caches else ["rows", "rubin_teacher"])
    first = next(iter(caches.values()))
    for label, c in caches.items():
        if not np.array_equal(c["rows"], first["rows"]):
            raise RuntimeError(f"the cache of {label} holds other galaxies than {next(iter(caches))}'s")
    return first, {k: c["rubin_teacher"] for k, c in caches.items()}


# ----------------------------------------------------------------------------- measurement
def measure(cfg, teachers, dset, sp, psf_dir, workers, max_n=None, chunk=128):
    tag = f"{dset}_{sp}"
    c, tch = load_teachers(teachers, dset, sp)
    ok, kern, rk, vpsf, vk = psf_tables(psf_dir, tag)
    rows = c["rows"].astype(np.int64)
    keep = np.array([int(r) in rk and int(r) in vk for r in rows])
    if max_n:
        keep &= np.arange(len(rows)) < int(max_n)
    idx = np.flatnonzero(keep)
    note(f"{tag}: {len(rows)} galaxies in the caches, {len(idx)} with the Rubin and VIS PSFs; teachers {list(tch)}")
    n, nb, labels = len(idx), len(BANDS), list(tch)
    n_r = c["rubin_obs"].shape[1]
    yy, xx = np.indices((n_r, n_r))
    out = dict(rows=rows[idx], snr_i=c["meta_snr_i"][idx].astype(float),
               flux_obs=np.full((n, nb), np.nan), sigma_flux=np.full((n, nb), np.nan),
               chi2_null_ap=np.full((n, nb), np.nan), chi2_null_stamp=np.full((n, nb), np.nan),
               e_obs=np.full((n, nb, 2), np.nan), e_vis=np.full((n, 2), np.nan), psf_ok=np.zeros((n, nb), bool))
    for t in labels:
        out[f"flux_{t}"] = np.full((n, nb), np.nan)
        out[f"chi2_ap_{t}"] = np.full((n, nb), np.nan)
        out[f"chi2_stamp_{t}"] = np.full((n, nb), np.nan)
        out[f"e_{t}"] = np.full((n, nb, 2), np.nan)
    for a in range(0, n, chunk):
        jobs, slots = [], []
        for j in range(a, min(n, a + chunk)):
            g = idx[j]
            r_ = int(rows[g])
            pr = rk[r_]
            xy = c["pos_t_r"][g]
            ap = np.hypot(xx - xy[0], yy - xy[1]) <= RADIUS
            obs = np.nan_to_num(c["rubin_obs"][g].astype(np.float64))
            w = np.nan_to_num(c["rubin_w"][g].astype(np.float64))
            for b in range(nb):
                wb = w[..., b]
                valid = (wb > 0) & np.isfinite(c["rubin_obs"][g][..., b])
                va = valid & ap
                if va.sum() < 5:
                    continue
                ob = obs[..., b]
                out["flux_obs"][j, b] = float(ob[va].sum())
                out["sigma_flux"][j, b] = float(np.sqrt((1.0 / wb[va]).sum()))
                out["chi2_null_ap"][j, b] = float((wb[va] * ob[va] ** 2).mean())
                out["chi2_null_stamp"][j, b] = float((wb[valid] * ob[valid] ** 2).mean())
                for t in labels:
                    tb = np.nan_to_num(tch[t][g][..., b].astype(np.float64))
                    out[f"flux_{t}"][j, b] = float(tb[va].sum())
                    out[f"chi2_ap_{t}"][j, b] = float((wb[va] * (ob[va] - tb[va]) ** 2).mean())
                    out[f"chi2_stamp_{t}"][j, b] = float((wb[valid] * (ob[valid] - tb[valid]) ** 2).mean())
                if not ok[pr, b]:
                    continue
                out["psf_ok"][j, b] = True
                kb = kern[pr, b]
                seed = 1000 * r_ + b
                jobs.append(((pe.item(ob, wb, ~valid, xy, kb, 1, seed)), ("ngmix",)))
                slots.append(("e_obs", j, b))
                for t in labels:
                    tb = np.nan_to_num(tch[t][g][..., b].astype(np.float64))
                    jobs.append(((pe.item(tb, wb, ~valid, xy, kb, 1, seed)), ("ngmix",)))
                    slots.append((f"e_{t}", j, b))
            viv = c["vis_ivar"][g].astype(np.float64)
            vbad = ~(viv > 0) | c["vis_fill"][g].astype(bool) | ~np.isfinite(c["vis_raw"][g])
            jobs.append((pe.item(np.nan_to_num(c["vis_raw"][g]), viv, vbad, c["pos_t_e"][g], vpsf[vk[r_]], 1,
                                 1000 * r_ + 99), ("ngmix",)))
            slots.append(("e_vis", j, None))
        for (k, j, b), res in zip(slots, pe._pool_map(jobs, workers)):
            if b is None:
                out[k][j] = res["ngmix"]
            else:
                out[k][j, b] = res["ngmix"]
        note(f"{tag}: {min(n, a + chunk)}/{n} galaxies ({len(jobs)} ngmix fits in this chunk)")
    out["teachers"] = np.asarray(labels)
    return out


# ----------------------------------------------------------------------------- analysis
def rel(x, y):
    # y (observation) against x (noiseless model), per component: R^2 (identity), rho^2, OLS slope of y on x
    r = {}
    for j, q in enumerate(("e1", "e2")):
        s = pb.relation(x[:, j], y[:, j])
        r[q] = {k: s.get(k, np.nan) for k in ("n", "R2", "rho2", "slope_ols", "bias")}
    return r


def analyse(z):
    labels = [str(t) for t in z["teachers"]]
    Fo, sF = z["flux_obs"], z["sigma_flux"]
    snr_b = Fo / sF
    res = dict(n=int(len(z["rows"])), teachers=labels, bands=list(BANDS), snr_bins=[lab(*e) for e in
                                                                                   zip(SNR_B[:-1], SNR_B[1:])])
    ev = z["e_vis"]
    for t in labels:
        Ft, et = z[f"flux_{t}"], z[f"e_{t}"]
        T = res[t] = dict(flux={}, chi2={}, shapes={}, colours={})
        for b, bn in enumerate(BANDS):
            fl, ch, sh = {}, {}, {}
            for lo, hi in zip(SNR_B[:-1], SNR_B[1:]):
                s = np.isfinite(snr_b[:, b]) & (snr_b[:, b] >= lo) & (snr_b[:, b] < hi)
                k = lab(lo, hi)
                pos = s & (Fo[:, b] > 0)
                fl[k] = dict(n=int(s.sum()), median_ratio_m1=med(Ft[pos, b] / Fo[pos, b] - 1),
                             sum_ratio_m1=float(Ft[s, b].sum() / Fo[s, b].sum() - 1) if s.sum() and Fo[s, b].sum() > 0
                             else np.nan,
                             pull_median=med((Ft[s, b] - Fo[s, b]) / sF[s, b]),
                             pull_nmad=nmad((Ft[s, b] - Fo[s, b]) / sF[s, b]))
                ch[k] = dict(n=int(s.sum()), ap_median=med(z[f"chi2_ap_{t}"][s, b]),
                             stamp_median=med(z[f"chi2_stamp_{t}"][s, b]),
                             null_ap_median=med(z["chi2_null_ap"][s, b]),
                             frac_ap_below_1p5=float(np.mean(z[f"chi2_ap_{t}"][s, b] < 1.5)) if s.sum() else np.nan)
                v = s & np.all(np.isfinite(et[:, b]), 1) & np.all(np.isfinite(z["e_obs"][:, b]), 1)
                vv = v & np.all(np.isfinite(ev), 1)
                sh[k] = dict(n=int(s.sum()), n_valid=int(v.sum()),
                             fail_teacher=float(np.mean(~np.all(np.isfinite(et[s, b]), 1))) if s.sum() else np.nan,
                             fail_obs=float(np.mean(~np.all(np.isfinite(z["e_obs"][s, b]), 1))) if s.sum() else np.nan,
                             vs_obs=rel(et[v, b], z["e_obs"][v, b]),
                             teacher_vs_vis=rel(et[vv, b], ev[vv]), obs_vs_vis=rel(z["e_obs"][vv, b], ev[vv]),
                             med_abs_e_teacher=med(np.hypot(*et[v, b].T)), med_abs_e_obs=med(np.hypot(*z["e_obs"][v, b].T)),
                             med_abs_e_vis=med(np.hypot(*ev[vv].T)))
            ib = BANDS.index("i")
            vt = np.all(np.isfinite(et[:, b]), 1) & np.all(np.isfinite(et[:, ib]), 1)
            vo = vt & np.all(np.isfinite(z["e_obs"][:, b]), 1) & np.all(np.isfinite(z["e_obs"][:, ib]), 1) & \
                (snr_b[:, b] >= 30) & (snr_b[:, ib] >= 30)
            sh["band_to_i"] = dict(
                teacher_rho2=[float(np.corrcoef(et[vt, b, j], et[vt, ib, j])[0, 1] ** 2) if vt.sum() > 10 else np.nan
                              for j in (0, 1)],
                teacher_rms_de=float(np.sqrt(np.mean((et[vt, b] - et[vt, ib]) ** 2))) if vt.sum() else np.nan,
                obs_snr30_rho2=[float(np.corrcoef(z["e_obs"][vo, b, j], z["e_obs"][vo, ib, j])[0, 1] ** 2)
                                if vo.sum() > 10 else np.nan for j in (0, 1)],
                obs_snr30_rms_de=float(np.sqrt(np.mean((z["e_obs"][vo, b] - z["e_obs"][vo, ib]) ** 2)))
                if vo.sum() else np.nan,
                teacher_snr30_rms_de=float(np.sqrt(np.mean((et[vo, b] - et[vo, ib]) ** 2))) if vo.sum() else np.nan,
                n_snr30=int(vo.sum()))
            T["flux"][bn], T["chi2"][bn], T["shapes"][bn] = fl, ch, sh
        for a_, b_ in COLOURS:
            ia, ib_ = BANDS.index(a_), BANDS.index(b_)
            smin = np.fmin(snr_b[:, ia], snr_b[:, ib_])
            good = (Fo[:, ia] > 0) & (Fo[:, ib_] > 0) & (Ft[:, ia] > 0) & (Ft[:, ib_] > 0)
            co = -2.5 * np.log10(np.where(good, Fo[:, ia] / np.where(good, Fo[:, ib_], 1), np.nan))
            ct = -2.5 * np.log10(np.where(good, Ft[:, ia] / np.where(good, Ft[:, ib_], 1), np.nan))
            C = {}
            for lo, hi in zip(COL_SNR[:-1], COL_SNR[1:]):
                s = good & (smin >= lo) & (smin < hi)
                d = ct[s] - co[s]
                r = pb.relation(ct[s], co[s]) if s.sum() >= 10 else dict(n=int(s.sum()))
                C[lab(lo, hi)] = dict(n=int(s.sum()), d_median=med(d), d_nmad=nmad(d), R2=r.get("R2", np.nan),
                                      rho2=r.get("rho2", np.nan), obs_nmad=nmad(co[s]))
            T["colours"][f"{a_}-{b_}"] = C
    return res


# ----------------------------------------------------------------------------- report
def f2(v, fmt="{:+.2f}"):
    return fmt.format(v) if v is not None and np.isfinite(v) else "–"


def markdown(res):
    L = [f"# Teachers' Rubin bands on D1 ({res['n']} galaxies)", ""]
    for t in res["teachers"]:
        T = res[t]
        L += [f"## {t}", "", "### Flux (aperture 6 px): median F_t/F_o - 1 | sum ratio - 1 | pull median (NMAD) | n",
              "", "| band | " + " | ".join(f"S/N_b {b}" for b in res["snr_bins"]) + " |",
              "|---|" + "---|" * len(res["snr_bins"])]
        for bn in BANDS:
            L.append(f"| {bn} | " + " | ".join(
                f"{f2(v['median_ratio_m1'])} \\| {f2(v['sum_ratio_m1'])} \\| {f2(v['pull_median'])} "
                f"({f2(v['pull_nmad'], '{:.2f}')}) \\| {v['n']}" for v in T["flux"][bn].values()) + " |")
        L += ["", "### chi2 / px (obs - teacher), aperture | stamp | null model aperture", "",
              "| band | " + " | ".join(f"S/N_b {b}" for b in res["snr_bins"]) + " |",
              "|---|" + "---|" * len(res["snr_bins"])]
        for bn in BANDS:
            L.append(f"| {bn} | " + " | ".join(
                f"{f2(v['ap_median'], '{:.2f}')} \\| {f2(v['stamp_median'], '{:.2f}')} \\| "
                f"{f2(v['null_ap_median'], '{:.1f}')}" for v in T["chi2"][bn].values()) + " |")
        L += ["", "### Shapes (ngmix, true PSF of the band): teacher_b vs obs_b R2 e1/e2 (rho2) | teacher_b vs VIS R2 "
              "| obs_b vs VIS R2 | median |e| teacher / obs / VIS | n valid", "",
              "| band | " + " | ".join(f"S/N_b {b}" for b in res["snr_bins"]) + " |",
              "|---|" + "---|" * len(res["snr_bins"])]
        for bn in BANDS:
            cells = []
            for k in res["snr_bins"]:
                v = T["shapes"][bn][k]
                o, tv, ov = v["vs_obs"], v["teacher_vs_vis"], v["obs_vs_vis"]
                cells.append(f"{f2(o['e1']['R2'])}/{f2(o['e2']['R2'])} ({f2(o['e1']['rho2'], '{:.2f}')}/"
                             f"{f2(o['e2']['rho2'], '{:.2f}')}) \\| {f2(tv['e1']['R2'])}/{f2(tv['e2']['R2'])} \\| "
                             f"{f2(ov['e1']['R2'])}/{f2(ov['e2']['R2'])} \\| {f2(v['med_abs_e_teacher'], '{:.2f}')}/"
                             f"{f2(v['med_abs_e_obs'], '{:.2f}')}/{f2(v['med_abs_e_vis'], '{:.2f}')} \\| {v['n_valid']}")
            L.append(f"| {bn} | " + " | ".join(cells) + " |")
        L += ["", "### Band-to-band shape change against i: teacher rho2 e1/e2, rms |e_b - e_i| teacher (all) | "
              "S/N_b, S/N_i >= 30: obs rho2, rms obs, rms teacher, n", "", "| band | teacher | S/N >= 30 |", "|---|---|---|"]
        for bn in BANDS:
            v = T["shapes"][bn]["band_to_i"]
            L.append(f"| {bn} | {f2(v['teacher_rho2'][0], '{:.2f}')}/{f2(v['teacher_rho2'][1], '{:.2f}')}, "
                     f"{f2(v['teacher_rms_de'], '{:.3f}')} | {f2(v['obs_snr30_rho2'][0], '{:.2f}')}/"
                     f"{f2(v['obs_snr30_rho2'][1], '{:.2f}')}, {f2(v['obs_snr30_rms_de'], '{:.3f}')}, "
                     f"{f2(v['teacher_snr30_rms_de'], '{:.3f}')}, {v['n_snr30']} |")
        L += ["", "### Colours (both bands S/N_b >= 10, by the lower one): median (NMAD) of colour_t - colour_o | R2 | "
              "rho2 | NMAD of the observed colour | n", "", "| colour | " + " | ".join(
                  f"S/N {lab(*e)}" for e in zip(COL_SNR[:-1], COL_SNR[1:])) + " |",
              "|---|" + "---|" * (len(COL_SNR) - 1)]
        for cn, C in T["colours"].items():
            L.append(f"| {cn} | " + " | ".join(
                f"{f2(v['d_median'])} ({f2(v['d_nmad'], '{:.2f}')}) \\| {f2(v['R2'])} \\| {f2(v['rho2'], '{:.2f}')} "
                f"\\| {f2(v['obs_nmad'], '{:.2f}')} \\| {v['n']}" for v in C.values()) + " |")
        L.append("")
    return "\n".join(L)


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = dict(zip(BANDS, ("#5b4bb7", "#2a7fd4", "#2e9e5b", "#d9a400", "#e0662b", "#b23a48")))
    lss = ("-", "--", ":", "-.")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    xb = np.arange(len(res["snr_bins"]))
    for it, t in enumerate(res["teachers"]):
        T = res[t]
        for bn in BANDS:
            ls = lss[it % len(lss)]
            ax[0].plot(xb, [v["sum_ratio_m1"] for v in T["flux"][bn].values()], ls, color=col[bn], lw=1.6,
                       marker="o", ms=4, label=f"{bn} {t}" if it == 0 or bn == "u" else None)
            ax[1].plot(xb, [np.nanmean([v["vs_obs"]["e1"]["R2"], v["vs_obs"]["e2"]["R2"]])
                            for v in T["shapes"][bn].values() if isinstance(v, dict) and "vs_obs" in v], ls,
                       color=col[bn], lw=1.6, marker="o", ms=4)
        names = list(T["colours"])
        for jc, cn in enumerate(names):
            v = T["colours"][cn]
            ks = list(v)
            ax[2].errorbar(np.arange(len(ks)) + 0.08 * jc + 0.3 * it, [v[k]["d_median"] for k in ks],
                           yerr=[v[k]["d_nmad"] for k in ks], fmt="o" if it == 0 else "s", ms=4, lw=1.2,
                           color=col[cn[0]], label=f"{cn} {t}")
    for a in ax[:2]:
        a.set_xticks(xb)
        a.set_xticklabels(res["snr_bins"])
        a.set_xlabel("S/N of the band (aperture, observation)")
        a.axhline(0, color="0.6", lw=0.8)
    ax[0].set_ylabel("sum F_teacher / sum F_obs - 1")
    ax[0].set_title("Flux per band")
    ax[1].set_ylabel("R2 (mean of e1, e2), teacher vs obs")
    ax[1].set_title("Ellipticity per band (ngmix, true PSF)")
    ax[1].set_ylim(-1, 1)
    ks = [lab(*e) for e in zip(COL_SNR[:-1], COL_SNR[1:])]
    ax[2].set_xticks(np.arange(len(ks)) + 0.2)
    ax[2].set_xticklabels(ks)
    ax[2].set_xlabel("lower S/N of the two bands")
    ax[2].set_ylabel("colour teacher - obs (mag), median +- NMAD")
    ax[2].set_title("Colours")
    ax[2].axhline(0, color="0.6", lw=0.8)
    ax[0].legend(fontsize=7, ncol=2)
    ax[2].legend(fontsize=6, ncol=2)
    fig.suptitle(f"Teachers' Rubin bands on D1 ({res['n']} galaxies); line / marker style = teacher "
                 f"({', '.join(res['teachers'])})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- driver
def run(cfg, teachers, dset="d1", sp="test", psf_dir=None, workers=None, max_n=None, out=None, analyse_only=False):
    from dp2_cutouts.deblend import data
    d = Path(out or data.deblend_dir(cfg) / "diagnostics" / "teacher_bands")
    d.mkdir(parents=True, exist_ok=True)
    fz = d / "teacher_bands.npz"
    if not analyse_only:
        pdir = Path(psf_dir) if psf_dir else pb.out_dir(cfg) / "eval"
        w = int(workers or os.environ.get("SLURM_CPUS_PER_TASK") or 4)
        np.savez_compressed(fz, **measure(cfg, teachers, dset, sp, pdir, w, max_n))
        note(f"measurements -> {fz}")
    z = np.load(fz)
    res = analyse(z)
    (d / "teacher_bands.json").write_text(json.dumps(res, indent=1, default=float))
    md = markdown(res)
    (d / "teacher_bands.md").write_text(md, encoding="utf-8")
    figure(res, d / "teacher_bands.png")
    print(md)
    note(f"-> {d / 'teacher_bands.json'}, .md, .png")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--teacher", action="append", default=[], help="LABEL=CACHE_DIR (ab_predict cache)")
    ap.add_argument("--set", nargs=2, default=("d1", "test"), metavar=("DATASET", "SPLIT"))
    ap.add_argument("--psf-dir", help="folder of psf_bands_eval.npz / vis_psf_eval.npz (default psf_bench/eval)")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--max-n", type=int)
    ap.add_argument("--out")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    teachers = dict(t.split("=", 1) for t in a.teacher)
    if not teachers and not a.analyse_only:
        ap.error("at least one --teacher LABEL=CACHE_DIR")
    run(MLConfig.load(a.config), teachers, a.set[0], a.set[1], a.psf_dir, a.workers, a.max_n, a.out, a.analyse_only)


if __name__ == "__main__":
    main()
