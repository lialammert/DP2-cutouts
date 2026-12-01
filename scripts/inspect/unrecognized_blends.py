# unrecognized_blends.py
# Anna Preto
# AstroDeep Project
# Recovery of unrecognized blends in the residuals (2026-11-30, Anna's evaluation plan, parts 3-6), from the cache of
# ab_predict.py only (no model is run; CPU). D2 targets of groups with two Euclid objects and one Rubin object: the
# partner is detected by Euclid, not separately by Rubin.
#   Residuals (i band first): R_A = Rubin - mean of the A reconstructions, R_B likewise, R_teacher = Rubin -
#   K2(K1(E_c)) (control with the privileged VIS information); the Rubin observation itself is the baseline.
#   3. Blind detection on each (ab_common.detect: LSST-like PSF-matched filter, catalogue Gaussian PSF, the stamp's
#      inverse variance and mask, thresholds --thresholds in sigma; no Euclid position is given to the detector).
#      Then one-to-one matching (Hungarian) of the detections to the catalogue target and partner within a radius
#      fixed on the val split (--fit-radius on the val cache: the radius maximising the excess of partner matches
#      over matches at random directions at the same separation; written to radius.json and read for test).
#      Recovery rate of the partners, position error (arcsec), unmatched detections, by separation, flux ratio, S/N_i,
#      partner size (VIS) and blendedness, with Wilson intervals; recovery against the false-detection rate measured
#      by the same procedure on isolated D1 galaxies (artefacts of the central subtraction), over the thresholds.
#   4. Morphology of the recovered partners: REGAUSS (catalogue Gaussian PSF, i band) on the residual at the detection,
#      against the partner measured on the unmasked VIS stamp (REGAUSS, Gaussian VIS PSF; the partner's own segment
#      and the half-plane on its side of the target: no model involved); the same frames (x column = west), distortion
#      e = (a^2 - b^2) / (a^2 + b^2) on both, sizes as PSF-deconvolved moment radii in arcsec, orientation 0.5 atan2.
#      R^2_id, rho^2, RMSE, m, c; by separation, S/N_i, flux ratio. Separately, forced measurements at the Euclid
#      positions for every partner (detected or not). Baseline: the Rubin / VIS agreement of isolated D1 galaxies.
#   5. Stacking: the residual significance maps resampled in the frame of the target - partner axis (catalogue
#      positions), lengths in units of the separation (the partner at (1, 0)); mean maps and the mean significance in
#      an aperture at the partner against the same with random directions (control), A / B / teacher / observation,
#      by separation and flux ratio.
#   6. Controls: the same subtraction and detection on D1 isolated galaxies (artefacts), the distribution of the
#      residual significance away from the sources (is the residual variance the observational one?).
# Caveats kept in the outputs: a detection without a Euclid counterpart is not necessarily false; the residual noise
# is not exactly the observational one (the prediction depends on the observation); Rubin and Euclid morphologies
# differ (PSF, noise, wavelength); every example of the cache is used (no selection of successes).
# Usage: python scripts/inspect/unrecognized_blends.py <ML config> --fit-radius   (val, once)
#        python scripts/inspect/unrecognized_blends.py <ML config>                (test + D1 control)

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

METHODS = ("obs", "teacher", "A", "B")


def set_methods(c):
    # the students present in the cache (2026-12-01: B2 / B3 caches hold B alone)
    global METHODS
    METHODS = tuple(m for m in ("obs", "teacher", "A", "B") if m in ("obs", "teacher") or f"rubin_{m}_mean" in c)
    return METHODS
SEP_EDGES = (0, 1.0, 1.5, 2.0, 3.0, 1e9)
FR_EDGES = (0, 0.1, 0.3, 0.6, 1.0, 1e9)
SNR_EDGES = (0, 10, 20, 50, 1e9)
SB_EDGES = (0, 0.1, 0.3, 0.6, 1e9)
SIZE_EDGES = (0, 0.1, 0.2, 0.4, 1e9)


def residual(c, m, band=ac.IB):
    obs = c["rubin_obs"][..., band].astype(np.float64)
    if m == "obs":
        return obs
    mod = c["rubin_teacher"] if m == "teacher" else c[f"rubin_{m}_mean"]
    return obs - mod[..., band].astype(np.float64)


def psfs(c):
    N = len(c["rows"])
    sig = c["meta_psf_sigma_i"] / ac.RS if "meta_psf_sigma_i" in c else np.full(N, 3.5)
    pe1 = c.get("meta_psf_e1_i", np.zeros(N))
    pe2 = c.get("meta_psf_e2_i", np.zeros(N))
    return sig, pe1, pe2, [ac.psf_image(sig[i], pe1[i], pe2[i]) for i in range(N)]


def detections(c, thresholds, band=ac.IB):
    # {method: {thr: [array (k, 3) x, y, snr per example]}}, {method: [significance maps]}
    sig, pe1, pe2, P = psfs(c)
    N = len(c["rows"])
    w = c["rubin_w"][..., band]
    out, smaps = {}, {}
    for m in METHODS:
        img = residual(c, m, band)
        out[m] = {t: [] for t in thresholds}
        smaps[m] = []
        for i in range(N):
            snr = ac.significance(img[i], w[i], w[i] > 0, P[i])
            smaps[m].append(snr)
            for t in thresholds:
                d, _ = ac.detect(img[i], w[i], w[i] > 0, P[i], t, snr=snr)
                out[m][t].append(np.array([[q["x"], q["y"], q["snr"]] for q in d]).reshape(-1, 3))
    return out, smaps


def match_all(dets, cat, radius_px):
    # per example: matches of the detections to the catalogue sources (rows of cat (N, S, 2)) -> dict of arrays
    N, S = cat.shape[:2]
    got = np.zeros((N, S), bool)
    err = np.full((N, S, 2), np.nan)
    unmatched = np.zeros(N, int)
    unmatched_near = np.zeros(N, int)
    for i in range(N):
        d = dets[i]
        ok = np.all(np.isfinite(cat[i]), 1)
        idx = np.flatnonzero(ok)
        mm = ac.match(d[:, :2], cat[i][idx], radius_px) if len(d) else []
        used = set()
        for a, b, _ in mm:
            got[i, idx[b]] = True
            err[i, idx[b]] = d[a, :2] - cat[i][idx[b]]
            used.add(a)
        rest = [a for a in range(len(d)) if a not in used]
        unmatched[i] = len(rest)
        if len(rest) and ok[0]:
            unmatched_near[i] = int((np.hypot(*(d[rest, :2] - cat[i][0]).T) <= 2.0 / ac.RS).sum())
    return dict(got=got, err=err, unmatched=unmatched, unmatched_near=unmatched_near)


def fit_radius(c, dets, thr=5.0, seed=0):
    # radius (arcsec) maximising the excess of partner-to-nearest-detection matches over random directions
    rng = np.random.default_rng(seed)
    t, p = c["pos_t_r"], c["pos_p_r"]
    ang = rng.uniform(0, 2 * np.pi, len(t))
    sep = np.hypot(*(p - t).T)
    pr = t + np.stack([sep * np.cos(ang), sep * np.sin(ang)], 1)
    grid = np.arange(0.1, 2.01, 0.05)
    excess = np.zeros(len(grid))
    near = {}
    for m in [m_ for m_ in METHODS if m_ != "obs"]:
        dt, drn = [], []
        for i, d in enumerate(dets[m][thr]):
            if not len(d) or not np.all(np.isfinite(p[i])):
                dt.append(np.inf)
                drn.append(np.inf)
                continue
            dt.append(np.min(np.hypot(*(d[:, :2] - p[i]).T)) * ac.RS)
            drn.append(np.min(np.hypot(*(d[:, :2] - pr[i]).T)) * ac.RS)
        dt, drn = np.asarray(dt), np.asarray(drn)
        near[m] = dt
        excess += np.array([np.mean(dt <= r) - np.mean(drn <= r) for r in grid])
    r = float(grid[int(np.argmax(excess))])
    return dict(radius_arcsec=r, threshold=thr, grid=grid.tolist(), excess=(excess / 3).tolist(), n=int(len(t)),
                note="partner to nearest residual detection vs random directions at the same separation, mean of "
                     "teacher / A / B residuals")


def partner_reference(c):
    # the partner measured on the unmasked VIS stamp (its segment + its half-plane; no model), and the target
    N = len(c["rows"])
    vpsf = float(c["vis_psf_px"])
    jobs = []
    for i in range(N):
        img = c["vis_raw"][i].astype(np.float64)
        ok = c["vis_ivar"][i] > 0
        fill = c["vis_fill"][i].astype(bool)
        own = ac.component_at(fill, c["pos_p_e"][i])
        half = ac.voronoi_weight(img.shape, c["pos_p_e"][i], c["pos_t_e"][i])
        wgt = ok & half & (own | ~fill)
        jobs.append((img, wgt, c["pos_p_e"][i], vpsf))
    return ac.shapes_at_many(jobs)


def partner_rubin(c, m, xy_all, band=ac.IB):
    # REGAUSS on the residual (or the observation) at xy (detections or forced Euclid positions); NaN rows skipped
    sig, pe1, pe2, _ = psfs(c)
    img = residual(c, m, band)
    w = c["rubin_w"][..., band] > 0
    jobs, idx = [], []
    for i, xy in enumerate(xy_all):
        if np.all(np.isfinite(xy)):
            jobs.append((img[i], w[i], xy, float(sig[i]), float(pe1[i]), float(pe2[i])))
            idx.append(i)
    res = ac.shapes_at_many(jobs)
    N = len(xy_all)
    out = {q: np.full(N, np.nan) for q in ("e1_rg", "e2_rg", "sigma", "x", "y", "flux")}
    for i, s in zip(idx, res):
        for q in out:
            out[q][i] = s[q] if s[q] is not None else np.nan
    out["fail"] = np.array([np.all(np.isfinite(xy)) for xy in xy_all]) & ~np.isfinite(out["e1_rg"])
    return out


def aperture(img, ivar, xy, r):
    yy, xx = np.indices(img.shape)
    a = (np.hypot(xx - xy[0], yy - xy[1]) <= r) & (ivar > 0)
    return float(img[a].sum()) if a.any() else np.nan


def deconv_size(sigma_px, psf_px, scale):
    return np.sqrt(np.clip(np.asarray(sigma_px, float) ** 2 - np.asarray(psf_px, float) ** 2, 0, None)) * scale


def compare_shapes(rub, euc, rub_psf_px, vis_psf_px, vs, sel):
    import ab_eval
    out = {q: ab_eval.metrics(rub[f"{q}_rg"][sel], euc[f"{q}_rg"][sel]) for q in ("e1", "e2")}
    sr = deconv_size(rub["sigma"][sel], rub_psf_px[sel], ac.RS)
    se = deconv_size(euc["sigma"][sel], vis_psf_px, vs)
    ok = np.isfinite(sr) & np.isfinite(se) & (se > 0)
    out["size_ratio_median"] = float(np.median(sr[ok] / se[ok])) if ok.sum() >= 5 else None
    ee = np.hypot(euc["e1_rg"][sel], euc["e2_rg"][sel])
    dth = np.degrees(np.abs(np.angle(np.exp(2j * (ac.orientation(rub["e1_rg"][sel], rub["e2_rg"][sel]) -
                                                  ac.orientation(euc["e1_rg"][sel], euc["e2_rg"][sel])))) / 2))
    okt = np.isfinite(dth) & (ee > 0.2)
    out["orientation_abs_diff_deg_median"] = float(np.median(dth[okt])) if okt.sum() >= 5 else None
    out["n_orientation"] = int(okt.sum())
    return out


def binned(fn, v, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (v >= lo) & (v < hi)
        out[f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = fn(s)
    return out


def stack(c, smaps, m, angles, sel, umin=-1.5, umax=2.5, vmax=1.5, step=0.05):
    # mean significance in the target - partner frame, lengths in units of the separation
    from scipy.ndimage import map_coordinates
    u = np.arange(umin, umax + 1e-9, step)
    v = np.arange(-vmax, vmax + 1e-9, step)
    U, V = np.meshgrid(u, v)
    acc = np.zeros_like(U)
    cnt = np.zeros_like(U)
    t, p = c["pos_t_r"], c["pos_p_r"]
    sep = np.hypot(*(p - t).T)
    vals = []
    for i in np.flatnonzero(sel):
        if not (np.isfinite(sep[i]) and sep[i] > 0):
            continue
        ca, sa = np.cos(angles[i]), np.sin(angles[i])
        X = t[i, 0] + sep[i] * (U * ca - V * sa)
        Y = t[i, 1] + sep[i] * (U * sa + V * ca)
        z = map_coordinates(np.asarray(smaps[m][i]), [Y, X], order=1, cval=np.nan)
        ok = np.isfinite(z)
        acc[ok] += z[ok]
        cnt[ok] += 1
        ap = (np.hypot(U - 1, V) <= 0.2) & ok
        vals.append(float(z[ap].mean()) if ap.any() else np.nan)
    mean = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    vals = np.asarray(vals)
    vals = vals[np.isfinite(vals)]
    rng = np.random.default_rng(1)
    bs = [rng.choice(vals, len(vals)).mean() for _ in range(300)] if len(vals) > 2 else [np.nan]
    return dict(map=mean, u=u, v=v, aperture_mean=float(vals.mean()) if len(vals) else np.nan,
                aperture_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(len(vals)))


# ----------------------------------------------------------------------------- main analysis
def analyse(cfg, d, thresholds, radius, d2, d1, n_gallery, plt, figs):
    res = dict(thresholds=list(thresholds), radius_arcsec=radius,
               caveats=["a detection without a Euclid counterpart is not necessarily a false source",
                        "the residual noise is not exactly the observational one (the prediction depends on the "
                        "observation)", "Rubin and Euclid morphologies differ (PSF, noise, wavelength)",
                        "every cached example is used, none selected", "Gaussian catalogue PSF (no PSF images)"])
    rp = radius / ac.RS
    vs = float(d2["vs"])
    # 3. detection and matching on D2 (target, partner) and D1 (target only)
    dets2, smaps2 = detections(d2, thresholds)
    cat2 = np.stack([d2["pos_t_r"], d2["pos_p_r"]], 1)
    m2 = {m: {t: match_all(dets2[m][t], cat2, rp) for t in thresholds} for m in METHODS}
    if d1 is not None:
        dets1, smaps1 = detections(d1, thresholds)
        cat1 = d1["pos_t_r"][:, None, :]
        m1 = {m: {t: match_all(dets1[m][t], cat1, rp) for t in thresholds} for m in METHODS}
    fr = 10 ** (-0.4 * (d2["meta_partner_vis_mag"] - d2["meta_euclid_vis_mag"]))
    snr = d2["meta_snr_i"].astype(float)
    sb = d2.get("meta_sb_rubin", np.full(len(snr), np.nan)).astype(float)
    ref = partner_reference(d2)
    euc = {q: np.array([s[q] for s in ref], float) for q in ("e1_rg", "e2_rg", "sigma", "x", "y", "flux")}
    psize = deconv_size(euc["sigma"], float(d2["vis_psf_px"]), vs)
    det = {}
    for m in METHODS:
        r = {}
        for t in thresholds:
            mm = m2[m][t]
            rec = mm["got"][:, 1]
            k, n = int(rec.sum()), int(len(rec))
            p, lo, hi = ac.wilson(k, n)
            e = mm["err"][rec, 1] * ac.RS
            x = dict(recovery=p, recovery_ci=[lo, hi], n=n, central_leftover=float(mm["got"][:, 0].mean()),
                     unmatched_per_stamp=float(mm["unmatched"].mean()),
                     unmatched_within_2arcsec=float(mm["unmatched_near"].mean()),
                     position_error_median_arcsec=float(np.median(np.hypot(*e.T))) if len(e) else None,
                     position_offset_mean_arcsec=np.nanmean(e, 0).tolist() if len(e) else None)
            if d1 is not None:
                mc = m1[m][t]
                x["d1_false_per_stamp"] = float(mc["unmatched"].mean())
                x["d1_false_within_2arcsec"] = float(mc["unmatched_near"].mean())
                x["d1_central_leftover"] = float(mc["got"][:, 0].mean())
            r[f"{t:g}"] = x
        t0 = 5.0 if 5.0 in thresholds else thresholds[len(thresholds) // 2]
        rec = m2[m][t0]["got"][:, 1]
        for name, v, edges in (("separation", d2["sep_arcsec"], SEP_EDGES), ("flux_ratio", fr, FR_EDGES),
                               ("snr_i", snr, SNR_EDGES), ("partner_size_arcsec", psize, SIZE_EDGES),
                               ("blendedness", sb, SB_EDGES)):
            r[f"by_{name}"] = binned(lambda s: dict(zip(("recovery", "lo", "hi"), ac.wilson(int(rec[s].sum()),
                                                                                         int(s.sum()))),
                                                    n=int(s.sum())), v, edges)
        det[m] = r
    res["detection"] = det
    # 4. morphology: detected (at the matched detection) and forced (at the Euclid position), kept apart
    t0 = 5.0 if 5.0 in thresholds else thresholds[len(thresholds) // 2]
    sig, _, _, _ = psfs(d2)
    morph = {}
    rub_meas = {}
    for m in METHODS:
        xy_det = np.where(m2[m][t0]["got"][:, 1:2], d2["pos_p_r"] + np.nan_to_num(m2[m][t0]["err"][:, 1]), np.nan)
        md = partner_rubin(d2, m, xy_det)
        mf = partner_rubin(d2, m, d2["pos_p_r"])
        rub_meas[m] = (md, mf)
        out = {}
        for kind, mr in (("detected", md), ("forced", mf)):
            sel = np.isfinite(mr["e1_rg"]) & np.isfinite(euc["e1_rg"])
            o = dict(all=compare_shapes(mr, euc, sig, float(d2["vis_psf_px"]), vs, sel),
                     measurement_failures=int(mr["fail"].sum()), n=int(sel.sum()))
            for name, v, edges in (("separation", d2["sep_arcsec"], SEP_EDGES), ("snr_i", snr, SNR_EDGES),
                                   ("flux_ratio", fr, FR_EDGES)):
                o[f"by_{name}"] = binned(lambda s: compare_shapes(mr, euc, sig, float(d2["vis_psf_px"]), vs, sel & s),
                                         v, edges)
            out[kind] = o
        out["residual_flux_i_at_partner_median"] = float(np.nanmedian(
            [aperture(residual(d2, m)[i], d2["rubin_w"][i, ..., ac.IB], d2["pos_p_r"][i], 4.0)
             for i in range(len(snr))]))
        morph[m] = out
    res["morphology"] = morph
    # D1 baseline: Rubin vs VIS shapes of isolated galaxies (the inter-instrument agreement available)
    if d1 is not None:
        import ab_eval
        meas1 = ab_eval.measure(d1)
        s1 = d1["meta_snr_i"].astype(float)
        res["d1_rubin_vs_vis_baseline"] = {q: binned(lambda s, q=q: ab_eval.metrics(meas1["rubin_obs"][f"{q}_rg"][s],
                                                                                     meas1["vis_obs"][f"{q}_rg"][s]),
                                                     s1, (0, 10, 20, 50, 80, 1e9)) for q in ("e1", "e2")}
    # 5. stacking (all partners), A / B / teacher / observation, random directions as control
    rng = np.random.default_rng(3)
    rand = rng.uniform(-np.pi, np.pi, len(snr))
    stk = {}
    maps = {}
    for bname, v, edges in (("all", np.zeros(len(snr)), (-1, 1)), ("separation", d2["sep_arcsec"], (0, 1.0, 1.5, 2.5, 1e9)),
                            ("flux_ratio", fr, (0, 0.3, 1.0, 1e9))):
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (v >= lo) & (v < hi) & np.isfinite(d2["angle"])
            key = bname if bname == "all" else f"{bname} {lo:g}-{hi:g}"
            stk[key] = {}
            for m in METHODS:
                s_true = stack(d2, smaps2, m, d2["angle"], sel)
                s_rand = stack(d2, smaps2, m, rand, sel)
                stk[key][m] = dict(partner=s_true["aperture_mean"], partner_ci=s_true["aperture_ci"],
                                   random=s_rand["aperture_mean"], random_ci=s_rand["aperture_ci"], n=s_true["n"])
                if bname == "all":
                    maps[m] = (s_true, s_rand)
    res["stacking"] = stk
    # 6. residual significance away from the sources (D1): is the residual noise the observational one?
    if d1 is not None:
        noise = {}
        for m in METHODS:
            vals = []
            for i, z in enumerate(smaps1[m]):
                yy, xx = np.indices(z.shape)
                far = np.hypot(xx - d1["pos_t_r"][i, 0], yy - d1["pos_t_r"][i, 1]) > 3.0 / ac.RS
                core = ~far & (np.hypot(xx - d1["pos_t_r"][i, 0], yy - d1["pos_t_r"][i, 1]) <= 1.0 / ac.RS)
                vals.append((np.std(z[far & (z != 0)]), np.mean(z[core]), np.std(z[core])))
            vals = np.asarray(vals)
            noise[m] = dict(std_far_median=float(np.nanmedian(vals[:, 0])), mean_core_median=float(np.nanmedian(vals[:, 1])),
                            std_core_median=float(np.nanmedian(vals[:, 2])))
        res["d1_residual_significance"] = noise
    figures(plt, figs, d2, d1, dets2, m2, m1 if d1 is not None else None, euc, rub_meas, maps, res, thresholds,
            n_gallery, fr)
    return res


# ----------------------------------------------------------------------------- figures
def figures(plt, figs, d2, d1, dets2, m2, m1, euc, rub_meas, maps, res, thresholds, n_gallery, fr):
    import plot_k1_ellipticity as pk
    t0 = 5.0 if 5.0 in thresholds else thresholds[len(thresholds) // 2]
    colors = dict(obs="0.4", teacher="C2", A="C0", B="C3")
    # 1. gallery
    n = min(int(n_gallery), len(d2["rows"]))
    studs = [m for m in METHODS if m in ("A", "B")]               # the students present in the cache
    cols = (["Rubin $i$", "Euclid VIS (unmasked)", f"central {studs[0]}"] + [f"$R_{m}$" for m in studs]
            + ["$R_{\\rm teacher}$"])
    fig, axs = plt.subplots(n, len(cols), figsize=(1.8 * len(cols), 1.8 * n), squeeze=False)
    for i in range(n):
        obs = d2["rubin_obs"][i, ..., ac.IB]
        w = d2["rubin_w"][i, ..., ac.IB]
        s = float(np.median(1 / np.sqrt(w[w > 0]))) if (w > 0).any() else 1.0
        top = max(float(np.nanmax(obs)), 5 * s)
        vi = d2["vis_ivar"][i]
        es = float(np.median(1 / np.sqrt(vi[vi > 0]))) if (vi > 0).any() else 1.0
        vr = d2["vis_raw"][i]
        q = vr.shape[0] // 3
        etop = max(float(np.nanmax(vr[q:-q, q:-q])), 5 * es)
        imgs = ([("r", obs, "obs"), ("e", vr, None), ("r", d2[f"rubin_{studs[0]}_mean"][i, ..., ac.IB], None)]
                + [("d", residual(d2, m)[i], m) for m in studs] + [("d", residual(d2, "teacher")[i], "teacher")])
        for j, (kind, img, m) in enumerate(imgs):
            ax = axs[i, j]
            if kind == "r":
                ax.imshow(ac.asinh_stretch(img, top, max(top / 10, s)), origin="lower", cmap="gray_r", vmin=0, vmax=1)
            elif kind == "e":
                ax.imshow(ac.asinh_stretch(img, etop, max(etop / 10, es)), origin="lower", cmap="gray_r", vmin=0, vmax=1)
                ax.plot(*d2["pos_t_e"][i], "+", c="orange", ms=6, mew=0.8)
                ax.plot(*d2["pos_p_e"][i], "x", c="cyan", ms=6, mew=0.8)
            else:
                ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-5 * s, vmax=5 * s)
            if kind != "e":
                ax.plot(*d2["pos_t_r"][i], "+", c="orange", ms=6, mew=0.8)
                ax.plot(*d2["pos_p_r"][i], "x", c="cyan", ms=6, mew=0.8)
                if m is not None:
                    dd = dets2[m][t0][i]
                    if len(dd):
                        ax.plot(dd[:, 0], dd[:, 1], "o", mfc="none", mec="gold", ms=7, mew=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j], fontsize=7)
        axs[i, 0].set_ylabel(f"sep {d2['sep_arcsec'][i]:.2f}\"\nFR {fr[i]:.2f}", fontsize=6)
    fig.text(0.01, 0.003, f"+ target, x partner (Euclid catalogue), o blind detections ({t0:g} sigma); residuals on +-5 "
             "sigma; the first examples of the cache, not selected", fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"ub_gallery.{ext}", dpi=150)
    plt.close(fig)
    # 2. recovery vs separation and flux ratio; recovery vs false rate
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for j, key in enumerate(("by_separation", "by_flux_ratio")):
        for m in METHODS:
            b = res["detection"][m][key]
            labs = list(b)
            y = np.array([b[k]["recovery"] for k in labs], float)
            lo = np.array([b[k]["lo"] for k in labs], float)
            hi = np.array([b[k]["hi"] for k in labs], float)
            xx = np.arange(len(labs)) + {"obs": -0.15, "teacher": -0.05, "A": 0.05, "B": 0.15}[m]
            axs[j].errorbar(xx, y, yerr=[np.nan_to_num(y - lo), np.nan_to_num(hi - y)], fmt="o-", ms=3,
                            color=colors[m], label=m)
            axs[j].set_xticks(range(len(labs)), labs, rotation=30)
        axs[j].set_xlabel("separation (arcsec)" if j == 0 else "flux ratio (partner / target, VIS)")
        axs[j].set_ylabel(f"partner recovery ({t0:g}$\\sigma$)")
        axs[j].set_ylim(0, 1)
    if m1 is not None:
        for m in METHODS:
            fx = [res["detection"][m][f"{t:g}"]["d1_false_within_2arcsec"] for t in thresholds]
            ry = [res["detection"][m][f"{t:g}"]["recovery"] for t in thresholds]
            axs[2].plot(fx, ry, "o-", color=colors[m], label=m, ms=3)
        axs[2].set_xlabel("D1 false detections within 2\" per stamp")
        axs[2].set_ylabel("partner recovery")
        axs[2].set_xscale("symlog", linthresh=0.01)
    axs[0].legend(fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"ub_recovery.{ext}")
    plt.close(fig)
    # 3. astrometric scatter
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    for j, m in enumerate(METHODS):
        e = m2[m][t0]["err"][:, 1] * ac.RS
        ok = np.all(np.isfinite(e), 1)
        axs[j].scatter(e[ok, 0], e[ok, 1], s=4, alpha=0.6, color=colors[m])
        lim = res["radius_arcsec"]
        axs[j].add_patch(plt.Circle((0, 0), lim, fill=False, ls="--", color="k", lw=0.8))
        axs[j].set_xlim(-lim * 1.2, lim * 1.2)
        axs[j].set_ylim(-lim * 1.2, lim * 1.2)
        axs[j].set_aspect("equal")
        axs[j].set_title(f"{m}: n {ok.sum()}")
        axs[j].set_xlabel("$\\Delta x$ (arcsec, west)")
    axs[0].set_ylabel("$\\Delta y$ (arcsec, north)")
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"ub_astrometry.{ext}")
    plt.close(fig)
    # 4. e1 / e2 of the partners, residual vs Euclid (detected and forced, separate figures)
    for kind, k in (("detected", 0), ("forced", 1)):
        fig, axs = plt.subplots(2, 4, figsize=(13, 6.6), constrained_layout=True)
        for j, m in enumerate(METHODS):
            mr = rub_meas[m][k]
            for i, q in enumerate(("e1", "e2")):
                y, x = mr[f"{q}_rg"], euc[f"{q}_rg"]
                ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < 1) & (np.abs(y) < 1)
                ax = axs[i, j]
                ax.scatter(x[ok], y[ok], s=4, alpha=0.6, color=colors[m])
                ax.plot([-1, 1], [-1, 1], "k--", lw=0.8)
                ax.set_xlim(-1, 1)
                ax.set_ylim(-1, 1)
                ax.set_aspect("equal")
                st = res["morphology"][m][kind]["all"][q]
                ax.text(0.04, 0.96, f"$N={st.get('n', 0)}$\n$R^2={st.get('R2', np.nan):.2f}$\n"
                        f"$\\rho^2={st.get('rho2', np.nan):.2f}$\n$m={st.get('m', np.nan):+.2f}$",
                        transform=ax.transAxes, va="top", fontsize=8,
                        bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=0.9))
                ax.set_xlabel(f"Euclid VIS $e_{q[-1]}$")
                if j == 0:
                    ax.set_ylabel(f"Rubin residual $e_{q[-1]}$")
                if i == 0:
                    ax.set_title(m)
        fig.suptitle(f"partners, {kind} ({'blind detections' if k == 0 else 'forced at the Euclid positions'})")
        for ext in ("pdf", "png"):
            fig.savefig(figs / f"ub_partner_shapes_{kind}.{ext}")
        plt.close(fig)
    # 5. stacked maps
    vmax = max(np.nanmax(np.abs(maps[m][0]["map"])) for m in METHODS) if maps else 1
    fig, axs = plt.subplots(2, 4, figsize=(13, 5.4), constrained_layout=True)
    for j, m in enumerate(METHODS):
        for i, (lab, s) in enumerate((("partner direction", maps[m][0]), ("random direction", maps[m][1]))):
            ax = axs[i, j]
            im = ax.imshow(s["map"], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                           extent=(s["u"][0], s["u"][-1], s["v"][0], s["v"][-1]))
            ax.plot([0], [0], "+", c="orange")
            ax.plot([1], [0], "x", c="k")
            ax.set_title(f"{m}: {lab}\nap. {s['aperture_mean']:.2f} [{s['aperture_ci'][0]:.2f}, {s['aperture_ci'][1]:.2f}]",
                         fontsize=8)
            ax.set_xlabel("$u$ (separations)")
    fig.colorbar(im, ax=axs, fraction=0.02, label="mean significance")
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"ub_stacks.{ext}")
    plt.close(fig)
    # 6. A vs B vs teacher summary
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), constrained_layout=True)
    for j, (lab, fn) in enumerate((("recovery", lambda m: res["detection"][m][f"{t0:g}"]["recovery"]),
                                   ("position error (\")", lambda m: res["detection"][m][f"{t0:g}"]
                                    ["position_error_median_arcsec"] or np.nan),
                                   ("$R^2$ e1 (detected)", lambda m: res["morphology"][m]["detected"]["all"]["e1"]
                                    .get("R2", np.nan)))):
        axs[j].bar(range(len(METHODS)), [fn(m) for m in METHODS], color=[colors[m] for m in METHODS])
        axs[j].set_xticks(range(len(METHODS)), METHODS)
        axs[j].set_title(lab)
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"ub_summary.{ext}")
    plt.close(fig)
    _ = pk


def run(cfg, fit=False, thresholds=(3.0, 4.0, 5.0, 6.0, 8.0), n_gallery=12, out=None, usetex=False,
        val="val", test="test", d1_split="test"):
    d = ac.cache_dir(cfg, out)
    figs = d / "figures"
    figs.mkdir(exist_ok=True)
    plt = ac.style(usetex)
    if fit:
        c = ac.load_cache(d, "d2", val)
        if c is None:
            raise SystemExit(f"no D2 {val} cache: run ab_predict.py")
        set_methods(c)
        dets, _ = detections(c, (5.0,))
        r = fit_radius(c, dets, 5.0)
        (d / "radius.json").write_text(json.dumps(r, indent=1))
        print(f"matching radius fixed on D2 {val}: {r['radius_arcsec']:.2f}\" (n {r['n']}) -> {d / 'radius.json'}")
        return r
    rj = d / "radius.json"
    if not rj.exists():
        raise SystemExit("no radius.json: run with --fit-radius on the val cache first")
    radius = float(json.loads(rj.read_text())["radius_arcsec"])
    d2 = ac.load_cache(d, "d2", test)
    d1 = ac.load_cache(d, "d1", d1_split)
    if d2 is None:
        raise SystemExit(f"no D2 {test} cache")
    set_methods(d2)
    res = analyse(cfg, d, tuple(thresholds), radius, d2, d1, n_gallery, plt, figs)
    res.update(n_d2=int(len(d2["rows"])), n_d1=int(len(d1["rows"])) if d1 is not None else 0,
               unfinished=d2["unfinished"].tolist())
    (d / "unrecognized_blends.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    return res


def print_res(res):
    f = lambda v, fmt="{:.3f}": "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)  # noqa: E731
    print(f"\n========== unrecognized blends: D2 {res['n_d2']} partners, D1 control {res['n_d1']}, matching radius "
          f"{res['radius_arcsec']:.2f}\" {'(UNFINISHED: ' + ', '.join(res['unfinished']) + ')' if res['unfinished'] else ''} ==========")
    print("  blind detection: recovery [95 %] | central leftover | unmatched / stamp (within 2\") | D1 false within 2\" | "
          "position error")
    for m, r in res["detection"].items():
        for t in res["thresholds"]:
            x = r[f"{t:g}"]
            print(f"    {m:8s} {t:4g} sigma  {f(x['recovery'])} [{f(x['recovery_ci'][0])}, {f(x['recovery_ci'][1])}] | "
                  f"{f(x['central_leftover'])} | {f(x['unmatched_per_stamp'], '{:.2f}')} "
                  f"({f(x['unmatched_within_2arcsec'], '{:.2f}')}) | {f(x.get('d1_false_within_2arcsec'), '{:.2f}')} | "
                  f"{f(x['position_error_median_arcsec'])}\"")
    print("  partner morphology, Rubin residual vs Euclid VIS (all): R2 / rho2 / m / c of e1 | e2, size ratio, "
          "orientation |d theta|")
    for m, r in res["morphology"].items():
        for kind in ("detected", "forced"):
            a = r[kind]["all"]
            print(f"    {m:8s} {kind:8s} n {r[kind]['n']:4d}  " + " ".join(f(a['e1'].get(k)) for k in ("R2", "rho2", "m", "c"))
                  + " | " + " ".join(f(a['e2'].get(k)) for k in ("R2", "rho2", "m", "c"))
                  + f"  size {f(a['size_ratio_median'], '{:.2f}')}  dtheta {f(a['orientation_abs_diff_deg_median'], '{:.0f}')} deg"
                  + f"  failures {r[kind]['measurement_failures']}")
    if "d1_rubin_vs_vis_baseline" in res:
        b = res["d1_rubin_vs_vis_baseline"]
        print("  D1 baseline Rubin i vs VIS (isolated): " + "; ".join(
            f"S/N {k} R2 {f(b['e1'][k].get('R2'), '{:.2f}')}/{f(b['e2'][k].get('R2'), '{:.2f}')} m "
            f"{f(b['e1'][k].get('m'), '{:+.2f}')}" for k in b["e1"]))
    print("  stacking, mean significance in an aperture at the partner vs random directions:")
    for key, v in res["stacking"].items():
        print(f"    {key:22s} " + "; ".join(f"{m} {f(x['partner'], '{:.2f}')} vs {f(x['random'], '{:.2f}')}"
                                            for m, x in v.items()) + f" (n {next(iter(v.values()))['n']})")
    if "d1_residual_significance" in res:
        print("  D1 residual significance (std far from the source / mean and std in the core): " + "; ".join(
            f"{m} {f(x['std_far_median'], '{:.2f}')} / {f(x['mean_core_median'], '{:+.2f}')} {f(x['std_core_median'], '{:.2f}')}"
            for m, x in res["d1_residual_significance"].items()))


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fit-radius", action="store_true")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[3.0, 4.0, 5.0, 6.0, 8.0])
    ap.add_argument("--n-gallery", type=int, default=12)
    ap.add_argument("--out")
    ap.add_argument("--usetex", action="store_true")
    ap.add_argument("--val", default="val")
    ap.add_argument("--test", default="test", help="the D2 split evaluated (2026-12-01: val for the B / B2 / B3 comparison)")
    ap.add_argument("--d1-split", default="test")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.fit_radius, tuple(a.thresholds), a.n_gallery, a.out, a.usetex, a.val, a.test,
        a.d1_split)


if __name__ == "__main__":
    main()
