# alignment_origin.py
# Anna Preto
# AstroDeep Project
# Where does the alignment of the A / B centrals with their companion come from? (2026-11-30, Anna.) The D2 targets
# are anti-aligned with the central-companion axis (selection, then K1: mask_bias.py), yet the students' shapes are
# aligned with it (audit_frugal.py). CPU only, no model is run: the caches of ab_predict.py (ab_eval_3000) hold the
# same 16 latent draws per galaxy decoded by both frozen decoders (cal_vis_* by K1, cal_rubin_* by K2), two full
# Rubin draws, the mean images and the teacher reconstructions in both instruments; the shapes the audit measured
# are reused (audit_frugal/shapes_d2_test.npz), the missing ones (VIS teacher and VIS mean images, D1) measured once
# and saved. Conventions everywhere: x column, y row, theta = direction target -> partner in the stamp (the same in
# Rubin and VIS), e_parallel = e1 cos 2 theta + e2 sin 2 theta (+: elongated along the axis), e_cross, and the
# audit's cos 2 (phi - theta); REGAUSS with the catalogue Gaussian PSF of each instrument.
#   Test 1  lineage of the D2 targets from the copaings parent groups (two Euclid members, >= 1 Rubin object): Rubin
#           blended (S_b > sb_rubin_min), Euclid isolation (overlap <= sb_euclid_max), built into D2, Rubin-centred
#           target, read-time selection (d2_keep), one Rubin object (the audit's population). Catalogue shapes
#           (Euclid MER position angle and axis ratio, euclid.pa_convention "measured"), checked against the VIS
#           REGAUSS shapes where both exist; raw and reweighted to the parent's separation x flux ratio x size x
#           magnitude distribution; shifts against the parent with paired bootstrap (nested subsets).
#   Test 2  the same student draws decoded by K1 (VIS) and K2 (Rubin) against the teacher K1 (VIS) and K2 (Rubin),
#           the blend and the observed Euclid central: is the alignment already in the predicted latent (VIS
#           decodings aligned) or added by K2 (difference in differences)?
#   Test 3  mean image against the mean of the single-draw shapes, both instruments; centroid scatter of the draws
#           along / across the axis and its flux coupling (the two stored draws); the elongation of the mean image
#           predicted by the centroid scatter (unweighted moments, flux-weighted) against the one observed.
#   Test 4  flux - morphology coupling: student - reference errors of flux (aperture), e_parallel, e_cross, size and
#           centroid shift towards the companion; Spearman and partial Spearman (separation, flux ratio, S/N_i,
#           resolution) with bootstrap intervals, quartiles of the flux error. D2: reference K1 -> K2 (the teacher;
#           an indirect photometric reference, not an isolated Rubin truth); D1: the true isolated Rubin stamp.
# Outputs <out>/alignment_origin.json, figures (pixel-free) and a printed summary.
# Usage: python scripts/inspect/alignment_origin.py <ML config> [--tests 1 2 3 4] [--max-patches 150] [--out DIR]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()
SEP_BINS = {"all": None, "sep<1\"": (0, 1.0), "sep 1-2\"": (1.0, 2.0), "S/N_i>=50": "snr"}
AP_R = 6.0                                   # aperture radius for the i-band fluxes (Rubin pixels), as ab_eval


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def nanmean(a, axis=None):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def boot_mean(v, rng, n_boot=500):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return dict(mean=np.nan, ci=[np.nan, np.nan], n=int(len(v)))
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return dict(mean=float(v.mean()), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], n=int(len(v)))


def proj(e1, e2, theta):
    # e_par, e_cross, cos 2 (phi - theta); e arrays (N,) or (N, K), theta (N,)
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    th = np.asarray(theta, float).reshape((-1,) + (1,) * (e1.ndim - 1))
    c, s = np.cos(2 * th), np.sin(2 * th)
    ee = np.hypot(e1, e2)
    ok = np.isfinite(ee) & (ee > 0) & (ee < 1)
    ep = np.where(ok, e1 * c + e2 * s, np.nan)
    ex = np.where(ok, -e1 * s + e2 * c, np.nan)
    c2 = np.where(ok, ep / np.where(ok, ee, 1.0), np.nan)
    if e1.ndim == 2:                          # draws: per-galaxy means
        return nanmean(ep, 1), nanmean(ex, 1), nanmean(c2, 1)
    return ep, ex, c2


def subsets(c):
    snr = c["meta_snr_i"].astype(float)
    sep = c["sep_arcsec"].astype(float)
    return {"all": np.ones(len(sep), bool), "sep<1\"": sep < 1.0, "sep 1-2\"": (sep >= 1.0) & (sep < 2.0),
            "S/N_i>=50": snr >= 50}


def spearman(a, b):
    from scipy.stats import rankdata
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


def partial_spearman(a, b, Z):
    # Spearman of a and b after removing a linear fit on the ranks of the covariates Z (N, k)
    from scipy.stats import rankdata
    ok = np.isfinite(a) & np.isfinite(b) & np.all(np.isfinite(Z), 1)
    if ok.sum() < 20:
        return np.nan
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    Zr = np.c_[np.ones(ok.sum()), np.stack([rankdata(z) for z in Z[ok].T], 1)]
    res = lambda y: y - Zr @ np.linalg.lstsq(Zr, y, rcond=None)[0]  # noqa: E731
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def boot_stat(fn, arrays, rng, n_boot=300):
    n = len(arrays[0])
    pt = fn(*arrays)
    bs = []
    for _ in range(int(n_boot)):
        i = rng.integers(0, n, n)
        bs.append(fn(*[a[i] for a in arrays]))
    bs = np.asarray(bs, float)
    return dict(value=float(pt), ci=[float(x) for x in np.nanpercentile(bs, [2.5, 97.5])] if np.isfinite(bs).any()
                else [np.nan, np.nan], n=int(n))


def aperture_flux(imgs, xy, r=AP_R):
    n = imgs.shape[-1]
    yy, xx = np.indices((n, n))
    m = np.hypot(xx[None] - xy[:, 0, None, None], yy[None] - xy[:, 1, None, None]) <= r
    return (np.asarray(imgs, float) * m).sum((1, 2))


def window_moments(imgs, centre, r=10.0):
    # flux-weighted centroid and unweighted second moments of the positive light within r pixels of `centre`
    n = imgs.shape[-1]
    yy, xx = np.indices((n, n))
    w = np.hypot(xx[None] - centre[:, 0, None, None], yy[None] - centre[:, 1, None, None]) <= r
    a = np.where(w, np.clip(np.asarray(imgs, float), 0, None), 0.0)
    f = a.sum((1, 2))
    with np.errstate(all="ignore"):
        cx, cy = (a * xx).sum((1, 2)) / f, (a * yy).sum((1, 2)) / f
        dx, dy = xx[None] - cx[:, None, None], yy[None] - cy[:, None, None]
        qxx, qyy, qxy = ((a * dx * dx).sum((1, 2)) / f, (a * dy * dy).sum((1, 2)) / f,
                         (a * dx * dy).sum((1, 2)) / f)
    return f, np.stack([cx, cy], 1), np.stack([qxx, qyy, qxy], 1)


def q_to_e(q):
    t = q[..., 0] + q[..., 1]
    with np.errstate(all="ignore"):
        return (q[..., 0] - q[..., 1]) / t, 2 * q[..., 2] / t


# ----------------------------------------------------------------------------- data
def load_d2(cfg, cache, split, outd):
    import audit_frugal as af
    keys = ("rows", "pos_t_r", "pos_p_r", "pos_t_e", "pos_p_e", "sep_arcsec", "rubin_obs", "rubin_w", "rubin_teacher",
            "rubin_A_mean", "rubin_B_mean", "rubin_A_draws", "rubin_B_draws", "vis_raw", "vis_ivar", "vis_w_target",
            "vis_teacher", "vis_A_mean", "vis_B_mean", "vis_psf_px") + \
        tuple(f"meta_{k}" for k in ("snr_i", "euclid_vis_mag", "partner_vis_mag", "psf_sigma_i", "psf_e1_i", "psf_e2_i",
                                    "resolution_i", "sb_rubin", "euclid_object_id")) + \
        tuple(f"cal_{s}_{r}_{q}" for s in ("rubin", "vis") for r in ("A", "B") for q in ("e1_rg", "e2_rg", "sigma"))
    c = af.load(cache, "d2", split, keys)
    if c is None:
        raise SystemExit(f"no D2 {split} cache in {cache}")
    audit = Path(cache).parent / "audit_frugal" / f"shapes_d2_{split}.npz"
    S = af.shapes_cached(c, ("blend", "teacher", "A", "B", "euclid", "companion"),
                         audit if audit.exists() else outd / f"shapes_d2_{split}.npz")
    p = outd / f"shapes_vis_d2_{split}.npz"
    if p.exists() and np.array_equal(np.load(p)["rows"], c["rows"]):
        z = np.load(p)
        V = {nm: {q: z[f"{nm}__{q}"] for q in ("e1_rg", "e2_rg", "sigma", "x", "y")} for nm in ("teacherK1", "A", "B")}
        note(f"VIS shapes reused from {p}")
    else:
        vpsf = float(c["vis_psf_px"])
        n_e = c["vis_teacher"].shape[1]
        ones = np.ones((n_e, n_e), bool)
        items = []
        for i in range(len(c["rows"])):
            te = c["pos_t_e"][i]
            items += [(np.asarray(c[k][i], np.float64), ones, te, vpsf) for k in ("vis_teacher", "vis_A_mean", "vis_B_mean")]
        res = ac.shapes_at_many(items)
        V = {}
        for j, nm in enumerate(("teacherK1", "A", "B")):
            V[nm] = {q: np.array([r[q] if r[q] is not None else np.nan for r in res[j::3]], float)
                     for q in ("e1_rg", "e2_rg", "sigma", "x", "y")}
            bad = ~(np.hypot(V[nm]["e1_rg"], V[nm]["e2_rg"]) < 1)
            V[nm]["e1_rg"][bad] = np.nan
            V[nm]["e2_rg"][bad] = np.nan
        np.savez_compressed(p, rows=c["rows"], **{f"{nm}__{q}": V[nm][q] for nm in V for q in V[nm]})
        note(f"VIS shapes measured ({len(items)})")
    dv = c["pos_p_r"] - c["pos_t_r"]
    c["theta"] = np.arctan2(dv[:, 1], dv[:, 0])
    c["u"] = np.stack([np.cos(c["theta"]), np.sin(c["theta"])], 1)
    return c, S, V


def draws(c, side, r):
    k1, k2 = f"cal_{side}_{r}_e1_rg", f"cal_{side}_{r}_e2_rg"
    if k1 not in c:
        return None
    e1, e2 = c[k1].astype(float), c[k2].astype(float)
    bad = ~(np.hypot(e1, e2) < 1)
    return np.where(bad, np.nan, e1), np.where(bad, np.nan, e2)


# ----------------------------------------------------------------------------- Test 2
def test2(c, S, V, rng, n_boot):
    th = c["theta"]
    M = {"blend (Rubin)": (S["blend"]["e1_rg"], S["blend"]["e2_rg"]),
         "Euclid central (VIS)": (S["euclid"]["e1_rg"], S["euclid"]["e2_rg"]),
         "teacher K1 (VIS)": (V["teacherK1"]["e1_rg"], V["teacherK1"]["e2_rg"]),
         "teacher K2 (Rubin)": (S["teacher"]["e1_rg"], S["teacher"]["e2_rg"])}
    for r in ("A", "B"):
        for side, lab in (("vis", "VIS"), ("rubin", "Rubin")):
            d = draws(c, side, r)
            if d is not None:
                M[f"{r} draws ({lab})"] = d
        M[f"{r} mean image (VIS)"] = (V[r]["e1_rg"], V[r]["e2_rg"])
        M[f"{r} mean image (Rubin)"] = (S[r]["e1_rg"], S[r]["e2_rg"])
    P = {m: proj(e1, e2, th) for m, (e1, e2) in M.items()}
    subs = subsets(c)
    tab = {m: {s: dict(e_par=boot_mean(P[m][0][sel], rng, n_boot), e_cross=boot_mean(P[m][1][sel], rng, n_boot),
                       cos2=boot_mean(P[m][2][sel], rng, n_boot)) for s, sel in subs.items()} for m in M}
    pairs = []
    for r in ("A", "B"):
        pairs += [(f"{r} draws (VIS)", "teacher K1 (VIS)"), (f"{r} draws (Rubin)", "teacher K2 (Rubin)"),
                  (f"{r} draws (Rubin)", f"{r} draws (VIS)"), (f"{r} mean image (Rubin)", "teacher K2 (Rubin)"),
                  (f"{r} mean image (VIS)", "teacher K1 (VIS)")]
    pairs += [("teacher K2 (Rubin)", "teacher K1 (VIS)"), ("teacher K1 (VIS)", "Euclid central (VIS)")]
    paired = {}
    for a, b in pairs:
        if a in P and b in P:
            paired[f"{a} - {b}"] = {s: dict(e_par=boot_mean((P[a][0] - P[b][0])[sel], rng, n_boot),
                                             cos2=boot_mean((P[a][2] - P[b][2])[sel], rng, n_boot))
                                    for s, sel in subs.items()}
    did = {}
    for r in ("A", "B"):
        a, b = f"{r} draws (Rubin)", f"{r} draws (VIS)"
        if a in P and b in P:
            # K2 transfer of the student draws beyond the teacher's own K2 transfer
            did[r] = {s: dict(e_par=boot_mean(((P[a][0] - P[b][0]) - (P["teacher K2 (Rubin)"][0]
                                                                       - P["teacher K1 (VIS)"][0]))[sel], rng, n_boot),
                              cos2=boot_mean(((P[a][2] - P[b][2]) - (P["teacher K2 (Rubin)"][2]
                                                                     - P["teacher K1 (VIS)"][2]))[sel], rng, n_boot))
                      for s, sel in subs.items()}
    return dict(table=tab, paired=paired, k2_difference_in_differences=did,
                n={s: int(sel.sum()) for s, sel in subs.items()})


# ----------------------------------------------------------------------------- Test 3
def test3(c, S, V, rng, n_boot):
    th, u = c["theta"], c["u"]
    subs = subsets(c)
    out = {}
    for r in ("A", "B"):
        o = {}
        for side, img_shape, lab in (("rubin", S[r], "Rubin"), ("vis", V[r], "VIS")):
            d = draws(c, side, r)
            if d is None:
                continue
            pm = proj(img_shape["e1_rg"], img_shape["e2_rg"], th)
            pd_ = proj(d[0], d[1], th)
            am = np.hypot(img_shape["e1_rg"], img_shape["e2_rg"])
            ad = nanmean(np.hypot(d[0], d[1]), 1)
            o[lab] = {s: dict(mean_image_minus_mean_of_draws=dict(
                e_par=boot_mean((pm[0] - pd_[0])[sel], rng, n_boot), cos2=boot_mean((pm[2] - pd_[2])[sel], rng, n_boot),
                abs_e=boot_mean((am - ad)[sel], rng, n_boot))) for s, sel in subs.items()}
        # the two stored Rubin draws (i band): centroid scatter, its direction and flux coupling
        key = f"rubin_{r}_draws"
        if key in c and c[key].shape[1] >= 2:
            D = c[key][:, :2]
            t_r = c["pos_t_r"]
            f0, c0, q0 = window_moments(D[:, 0], t_r)
            f1, c1, q1 = window_moments(D[:, 1], t_r)
            dlt = c0 - c1
            dpar, dperp = (dlt * u).sum(1), dlt[:, 0] * -u[:, 1] + dlt[:, 1] * u[:, 0]
            fm, cm, qm = window_moments(c[f"rubin_{r}_mean"], t_r)
            # predicted mean-image moments: flux-weighted draw moments + centroid scatter (two draws, unbiased)
            wsum = f0 + f1
            with np.errstate(all="ignore"):
                qbar = (f0[:, None] * q0 + f1[:, None] * q1) / wsum[:, None]
                cbar = (f0[:, None] * c0 + f1[:, None] * c1) / wsum[:, None]
                scat = (f0[:, None, None] * np.einsum("ni,nj->nij", c0 - cbar, c0 - cbar)
                        + f1[:, None, None] * np.einsum("ni,nj->nij", c1 - cbar, c1 - cbar)) / wsum[:, None, None] * 2.0
            qpred = qbar + np.stack([scat[:, 0, 0], scat[:, 1, 1], scat[:, 0, 1]], 1)
            ep_bar = proj(*q_to_e(qbar), th)[0]
            ep_pred = proj(*q_to_e(qpred), th)[0]
            ep_mean = proj(*q_to_e(qm), th)[0]
            ep_draws = nanmean(np.stack([proj(*q_to_e(q0), th)[0], proj(*q_to_e(q1), th)[0]], 1), 1)
            off_mean = ((cm - t_r) * u).sum(1)
            o["centroids_two_draws"] = {s: dict(
                scatter_var_par_px2=boot_mean(0.5 * dpar[sel] ** 2, rng, n_boot),
                scatter_var_perp_px2=boot_mean(0.5 * dperp[sel] ** 2, rng, n_boot),
                scatter_anisotropy_par_minus_perp=boot_mean(0.5 * (dpar ** 2 - dperp ** 2)[sel], rng, n_boot),
                flux_diff_vs_shift_along_axis_spearman=boot_stat(spearman, [(f0 - f1)[sel], dpar[sel]], rng),
                mean_image_centroid_towards_companion_px=boot_mean(off_mean[sel], rng, n_boot),
                unweighted_e_par=dict(mean_image=boot_mean(ep_mean[sel], rng, n_boot),
                                      mean_of_two_draws=boot_mean(ep_draws[sel], rng, n_boot),
                                      predicted_without_scatter=boot_mean(ep_bar[sel], rng, n_boot),
                                      predicted_with_scatter=boot_mean(ep_pred[sel], rng, n_boot),
                                      scatter_contribution=boot_mean((ep_pred - ep_bar)[sel], rng, n_boot),
                                      observed_mean_image_minus_draws=boot_mean((ep_mean - ep_draws)[sel], rng, n_boot)))
                for s, sel in subs.items()}
        out[r] = o
    return out


# ----------------------------------------------------------------------------- Test 4
def errors_d2(c, S, r):
    t_r, u = c["pos_t_r"], c["u"]
    th = c["theta"]
    fs, ft = aperture_flux(c[f"rubin_{r}_mean"], t_r), aperture_flux(c["rubin_teacher"], t_r)
    _, cs, _ = window_moments(c[f"rubin_{r}_mean"], t_r)
    _, ct, _ = window_moments(c["rubin_teacher"], t_r)
    ps, pt = proj(S[r]["e1_rg"], S[r]["e2_rg"], th), proj(S["teacher"]["e1_rg"], S["teacher"]["e2_rg"], th)
    d = draws(c, "rubin", r)
    pdw = proj(d[0], d[1], th) if d is not None else (np.full(len(th), np.nan),) * 3
    with np.errstate(all="ignore"):
        return dict(d_flux=fs / ft - 1.0, d_e_par=ps[0] - pt[0], d_e_cross=ps[1] - pt[1],
                    d_e_par_draws=pdw[0] - pt[0], d_size=S[r]["sigma"] / S["teacher"]["sigma"] - 1.0,
                    d_centroid_towards_companion_px=((cs - ct) * u).sum(1))


def coupling(E, Z, sel, rng):
    # the flux error against every other error, and the shape error against the centroid shift
    names = list(E)
    pairs = [("d_flux", b) for b in names if b != "d_flux"]
    shape = next((k for k in ("d_e_par", "d_abs_e") if k in E), None)
    cen = next((k for k in names if k.startswith("d_centroid")), None)
    if shape and cen:
        pairs.append((shape, cen))
    out = {}
    for a, b in pairs:
        out[f"{a} ~ {b}"] = dict(
            spearman=boot_stat(spearman, [E[a][sel], E[b][sel]], rng),
            partial=boot_stat(partial_spearman, [E[a][sel], E[b][sel], Z[sel]], rng) if Z is not None else None)
    return out


def quartiles(E, key, sel, rng, n_boot):
    v = E[key]
    ok = sel & np.isfinite(v)
    if ok.sum() < 40:
        return None
    q = np.nanpercentile(v[ok], [25, 50, 75])
    lab = np.digitize(v, q)
    out = {}
    for k in range(4):
        m = ok & (lab == k)
        out[f"Q{k + 1}"] = {kk: boot_mean(E[kk][m], rng, n_boot) for kk in E if kk != key} | \
            dict(range=[float(np.nanmin(v[m])), float(np.nanmax(v[m]))] if m.any() else None, n=int(m.sum()))
    hi, lo = ok & (lab == 3), ok & (lab == 0)
    out["Q4_minus_Q1"] = {}
    for kk in E:
        if kk == key:
            continue
        a, b = E[kk][hi], E[kk][lo]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) > 5 and len(b) > 5:
            bs = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
                  for _ in range(n_boot)]
            out["Q4_minus_Q1"][kk] = dict(value=float(a.mean() - b.mean()),
                                          ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])])
    return out


def test4(c, S, c1, rng, n_boot):
    fr = 10 ** (-0.4 * (c["meta_partner_vis_mag"] - c["meta_euclid_vis_mag"]))
    Z = np.stack([c["sep_arcsec"], fr, c["meta_snr_i"].astype(float),
                  c.get("meta_resolution_i", np.full(len(fr), np.nan)).astype(float)], 1)
    if not np.isfinite(Z[:, 3]).any():
        Z = Z[:, :3]
    subs = subsets(c)
    out = dict(d2={}, d1={}, reference_d2="K1 -> K2 (teacher): an indirect photometric reference, not an isolated "
                                          "Rubin truth", reference_d1="the true isolated Rubin stamp")
    for r in ("A", "B"):
        E = errors_d2(c, S, r)
        out["d2"][r] = {s: dict(n=int(sel.sum()), coupling=coupling(E, Z, sel, rng),
                                flux_quartiles=quartiles(E, "d_flux", sel, rng, n_boot))
                        for s, sel in subs.items() if s in ("all", "sep<1\"", "sep 1-2\"")}
    if c1 is not None:
        S1 = c1["_shapes"]
        t_r = c1["pos_t_r"]
        rnd = rng.uniform(0, np.pi, len(t_r))                      # a random axis: the null for e_parallel
        fo = aperture_flux(np.where(c1["rubin_w"] > 0, c1["rubin_obs"], 0.0), t_r)
        _, co, _ = window_moments(c1["rubin_obs"], t_r)
        for r in ("A", "B"):
            fs = aperture_flux(c1[f"rubin_{r}_mean"], t_r)
            _, cs, _ = window_moments(c1[f"rubin_{r}_mean"], t_r)
            po, ps = proj(S1["obs"]["e1_rg"], S1["obs"]["e2_rg"], rnd), proj(S1[r]["e1_rg"], S1[r]["e2_rg"], rnd)
            with np.errstate(all="ignore"):
                E = dict(d_flux=fs / fo - 1.0,
                         d_abs_e=np.hypot(S1[r]["e1_rg"], S1[r]["e2_rg"]) - np.hypot(S1["obs"]["e1_rg"], S1["obs"]["e2_rg"]),
                         d_e_par_random_axis=ps[0] - po[0], d_size=S1[r]["sigma"] / S1["obs"]["sigma"] - 1.0,
                         d_centroid_px=np.hypot(*(cs - co).T))
            Z1 = np.stack([c1["meta_snr_i"].astype(float),
                           c1.get("meta_resolution_i", np.full(len(t_r), np.nan)).astype(float)], 1)
            if not np.isfinite(Z1[:, 1]).any():
                Z1 = Z1[:, :1]
            sel = np.ones(len(t_r), bool)
            out["d1"][r] = dict(n=int(len(t_r)), coupling=coupling(E, Z1, sel, rng),
                                flux_quartiles=quartiles(E, "d_flux", sel, rng, n_boot))
    return out


def load_d1(cfg, cache, split, outd):
    import audit_frugal as af
    keys = ("rows", "pos_t_r", "rubin_obs", "rubin_w", "rubin_A_mean", "rubin_B_mean", "vis_psf_px") + \
        tuple(f"meta_{k}" for k in ("snr_i", "psf_sigma_i", "psf_e1_i", "psf_e2_i", "resolution_i"))
    c1 = af.load(cache, "d1", split, keys)
    if c1 is None:
        return None
    p = outd / f"shapes_d1_{split}.npz"
    names = ("obs", "A", "B")
    if p.exists() and np.array_equal(np.load(p)["rows"], c1["rows"]):
        z = np.load(p)
        c1["_shapes"] = {nm: {q: z[f"{nm}__{q}"] for q in ("e1_rg", "e2_rg", "sigma")} for nm in names}
        return c1
    N = len(c1["rows"])
    sig = c1["meta_psf_sigma_i"] / ac.RS if "meta_psf_sigma_i" in c1 else np.full(N, 3.5)
    pe1, pe2 = c1.get("meta_psf_e1_i", np.zeros(N)), c1.get("meta_psf_e2_i", np.zeros(N))
    items = []
    for i in range(N):
        tr = c1["pos_t_r"][i]
        ones = np.ones(c1["rubin_obs"].shape[1:], bool)
        items += [(c1["rubin_obs"][i].astype(np.float64), c1["rubin_w"][i] > 0, tr, float(sig[i]), float(pe1[i]), float(pe2[i])),
                  (c1["rubin_A_mean"][i].astype(np.float64), ones, tr, float(sig[i]), float(pe1[i]), float(pe2[i])),
                  (c1["rubin_B_mean"][i].astype(np.float64), ones, tr, float(sig[i]), float(pe1[i]), float(pe2[i]))]
    res = ac.shapes_at_many(items)
    sh = {}
    for j, nm in enumerate(names):
        sh[nm] = {q: np.array([r[q] if r[q] is not None else np.nan for r in res[j::3]], float)
                  for q in ("e1_rg", "e2_rg", "sigma")}
        bad = ~(np.hypot(sh[nm]["e1_rg"], sh[nm]["e2_rg"]) < 1)
        sh[nm]["e1_rg"][bad] = np.nan
        sh[nm]["e2_rg"][bad] = np.nan
    np.savez_compressed(p, rows=c1["rows"], **{f"{nm}__{q}": sh[nm][q] for nm in sh for q in sh[nm]})
    c1["_shapes"] = sh
    note(f"D1 shapes measured ({len(items)})")
    return c1


# ----------------------------------------------------------------------------- Test 1
def _patch_job(job):
    return job[1]["name"], _patch_targets(job)


def _patch_targets(job):
    # catalogue-level D2 candidates of one patch (dataset2.candidate_targets), with target / partner geometry
    cfg_path, patch = job
    import pandas as pd

    from dp2_cutouts.mlconfig import MLConfig
    from dp2_cutouts.pairs import dataset2
    from dp2_cutouts.pipeline.patches import patch_case
    from dp2_cutouts.stages.catalog_table import copaings_dir
    cfg = MLConfig.load(cfg_path)
    case = patch_case(cfg.pipeline(), patch)
    if not (copaings_dir(case) / "lsst_sb.parquet").exists():
        return None
    try:
        cand, e = dataset2.candidate_targets(case, cfg, patch)
    except Exception as ex:                      # noqa: BLE001 (reported per patch)
        return dict(error=repr(ex), patch=patch["name"])
    if not len(cand):
        return None
    rows = []
    for r in cand.itertuples(index=False):
        grp = [int(x) for x in str(r.group_euclid_rows).split(",")]
        if len(grp) != 2:
            continue
        pr = grp[1] if grp[0] == int(r.euclid_row) else grp[0]
        t, p = e.loc[int(r.euclid_row)], e.loc[pr]
        q = float(t["size_minor_true"]) / float(t["size_true"]) if float(t["size_true"]) > 0 else np.nan
        rows.append(dict(euclid_object_id=int(r.euclid_object_id), group_id=r.group_id, sb_rubin=float(r.sb_rubin),
                         overlap=float(r.euclid_overlap_frac), n_rubin=int(r.n_rubin_in_group),
                         dx=float(p["px"] - t["px"]), dy=float(p["py"] - t["py"]), theta_cat_deg=float(t["theta"]),
                         q_cat=q, size_true=float(t["size_true"]), vis_mag=float(t.get("vis_mag", np.nan)),
                         partner_vis_mag=float(p.get("vis_mag", np.nan)),
                         flux_ratio=float(p.get("vis_flux", np.nan)) / float(t.get("vis_flux", np.nan))
                         if float(t.get("vis_flux", np.nan) or np.nan) > 0 else np.nan))
    return pd.DataFrame(rows)


def lineage_analysis(T, s, rng, n_boot, n_patches=0, n_errors=0):
    from dp2_cutouts.pairs.common import RUBIN_SCALE
    # catalogue shape against the axis (theta: angle of the major axis from x west towards y north, as the
    # overlap test uses it; axis from target to partner in the same plane)
    phi = np.radians(T["theta_cat_deg"].to_numpy(float))
    ax = np.arctan2(T["dy"].to_numpy(float), T["dx"].to_numpy(float))
    qv = T["q_cat"].to_numpy(float)
    e_abs = (1 - qv ** 2) / (1 + qv ** 2)
    c2 = np.cos(2 * (phi - ax))
    epar, ecross = e_abs * c2, e_abs * np.sin(2 * (phi - ax))
    sep = np.hypot(T["dx"], T["dy"]).to_numpy(float) * RUBIN_SCALE
    fr = T["flux_ratio"].to_numpy(float)
    size = T["size_true"].to_numpy(float)
    mag = T["vis_mag"].to_numpy(float)
    cell_edges = [(sep, [1.0, 1.5, 2.5]), (fr, [0.3, 1.0]), (size, list(np.nanpercentile(size, [33, 67]))),
                  (mag, list(np.nanpercentile(mag, [33, 67])))]
    cell = np.zeros(len(T), np.int64)
    for v, ed in cell_edges:
        b = np.digitize(np.nan_to_num(v, nan=-1e9), ed)
        cell = cell * (len(ed) + 2) + b
    base = next(iter(s.values()))              # the parent: the first stage

    def stat(idx, m, weighted):
        mm = m[idx]
        if mm.sum() < 5:
            return np.nan, np.nan, np.nan
        v = np.c_[c2[idx], epar[idx], ecross[idx]][mm]
        if not weighted:
            return tuple(nanmean(v, 0))
        cb, cm = cell[idx][base[idx]], cell[idx][mm]
        ub, nb = np.unique(cb, return_counts=True)
        um, inv, nm = np.unique(cm, return_inverse=True, return_counts=True)
        pos = np.clip(np.searchsorted(ub, um), 0, len(ub) - 1)
        p0 = np.where(ub[pos] == um, nb[pos] / nb.sum(), 0.0)
        w = (p0 / (nm / nm.sum()))[inv]
        ok = np.isfinite(v).all(1)
        return tuple((v[ok] * w[ok, None]).sum(0) / max(w[ok].sum(), 1e-12))

    out = dict(n_patches=n_patches, patch_errors=n_errors, stages={}, by_separation={})
    for wname, weighted in (("raw", False), ("reweighted_to_parent", True)):
        for sname, m in s.items():
            pt = stat(np.arange(len(T)), m, weighted)
            bs = [stat(i, m, weighted) for i in (rng.integers(0, len(T), len(T)) for _ in range(n_boot))]
            bs = np.asarray(bs, float)
            out["stages"].setdefault(sname, dict(n=int(m.sum())))[wname] = {
                q: dict(mean=float(pt[j]), ci=[float(x) for x in np.nanpercentile(bs[:, j], [2.5, 97.5])])
                for j, q in enumerate(("cos2", "e_par", "e_cross"))}
    # shift of each stage against the parent, paired over the parent rows (nested subsets)
    for sname, m in s.items():
        diffs = []
        for _ in range(n_boot):
            i = rng.integers(0, len(T), len(T))
            diffs.append(np.subtract(stat(i, m, False), stat(i, base, False)))
        diffs = np.asarray(diffs, float)
        pt = np.subtract(stat(np.arange(len(T)), m, False), stat(np.arange(len(T)), base, False))
        out["stages"][sname]["shift_vs_parent_raw"] = {
            q: dict(mean=float(pt[j]), ci=[float(x) for x in np.nanpercentile(diffs[:, j], [2.5, 97.5])])
            for j, q in enumerate(("cos2", "e_par", "e_cross"))}
    for lo, hi in ((0, 1.0), (1.0, 2.0), (2.0, 1e9)):
        b = (sep >= lo) & (sep < hi)
        lab = f"{lo:g}-{hi:g}\"" if hi < 1e9 else f">={lo:g}\""
        out["by_separation"][lab] = {sname: dict(n=int((m & b).sum()), cos2=boot_mean(c2[m & b], rng, n_boot))
                                     for sname, m in s.items()}
    out["population_medians"] = {sname: dict(sep=float(np.nanmedian(sep[m])), flux_ratio=float(np.nanmedian(fr[m])),
                                             size_true=float(np.nanmedian(size[m])), vis_mag=float(np.nanmedian(mag[m])))
                                 for sname, m in s.items() if m.any()}
    out['_phi'], out['_q'] = phi, qv
    return out


def lineage(cfg, max_patches, workers, rng, n_boot, cache, split, outd=".", patch_timeout_s=900.0):
    import pandas as pd

    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs.store import Store
    from dp2_cutouts.pipeline.patches import load_patches
    pcfg = cfg.pipeline()
    shards = cfg.dataset_dir("d2") / "shards"
    names = {p.name for p in shards.iterdir()} if shards.exists() else None
    patches = [p for p in load_patches(pcfg) if names is None or p["name"] in names]
    if max_patches and len(patches) > max_patches:
        patches = [patches[i] for i in sorted(rng.choice(len(patches), max_patches, replace=False))]
    note(f"Test 1: {len(patches)} patches")
    # every patch read is kept on disk (a rerun resumes); a patch slower than patch_timeout_s, or a worker lost (a
    # killed worker's task never comes back to the pool), ends the reading with the patches done so far
    pdir = Path(outd) / "test1_patches"
    pdir.mkdir(parents=True, exist_ok=True)
    parts, todo = [], []
    for p in patches:
        f = pdir / f"{p['name']}.pkl"
        if f.exists():
            parts.append(pd.read_pickle(f))
        else:
            todo.append(p)
    note(f"Test 1: {len(parts)} patches already read, {len(todo)} to read")
    jobs = [(str(cfg.path), p) for p in todo]
    n_lost = 0

    def keep_part(name, part):
        pd.to_pickle(part, pdir / f"{name}.pkl")
        parts.append(part)
        if len(parts) % 10 == 0 or len(parts) == len(patches):
            note(f"Test 1: {len(parts)}/{len(patches)} patches read")
    if workers > 1 and jobs:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(workers)
        try:
            it = pool.imap_unordered(_patch_job, jobs, chunksize=1)
            for _ in range(len(jobs)):
                try:
                    name, part = it.next(timeout=float(patch_timeout_s))
                except mp.TimeoutError:
                    n_lost = len(patches) - len(parts)
                    note(f"Test 1: no patch finished in {patch_timeout_s:.0f} s (lost worker or huge patch): "
                         f"{n_lost} patches left out, analysis on the {len(parts)} read")
                    break
                keep_part(name, part)
        finally:
            pool.terminate()
    else:
        for j in jobs:
            keep_part(*_patch_job(j))
    errors = [p for p in parts if isinstance(p, dict)]
    T = pd.concat([p for p in parts if p is not None and not isinstance(p, dict)], ignore_index=True) \
        if any(p is not None and not isinstance(p, dict) for p in parts) else None
    if T is None or not len(T):
        return dict(missing="no catalogue-level candidate (copaings outputs not found)", errors=errors[:5])
    d2c = cfg["dataset2"]
    st = Store(cfg.dataset_dir("d2"), list(dict.fromkeys(list(data.train_columns(cfg, "d2")) + [
        "group_id", "euclid_object_id", "split", "n_rubin_in_group", "rc_offset_x_px", "rc_offset_y_px"])), shared=True)
    meta = st.meta
    keep, _ = data.d2_keep(cfg, meta)
    key = lambda df: df["group_id"].astype(str) + "|" + df["euclid_object_id"].astype("int64").astype(str)  # noqa: E731
    kT = key(T)
    in_d2 = kT.isin(set(key(meta)))
    centred = set()
    kept = set()
    for sp in ("train", "val", "test"):
        r = data.d2_rows(meta, sp, cfg["deblend"]["d2_centering"], None)
        centred |= set(key(meta.iloc[r]))
        kept |= set(key(meta.iloc[r[keep[r]]]))
    s = {}
    s["0 parent (2 Euclid, >= 1 Rubin)"] = np.ones(len(T), bool)
    s["1 Rubin blended"] = T["sb_rubin"].to_numpy(float) > float(d2c["sb_rubin_min"])
    s["2 + Euclid isolation"] = s["1 Rubin blended"] & (T["overlap"].to_numpy(float) <= float(d2c["sb_euclid_max"]))
    s["3 + built into D2"] = s["2 + Euclid isolation"] & in_d2.to_numpy()
    s["4 + Rubin-centred target"] = s["3 + built into D2"] & kT.isin(centred).to_numpy()
    s["5 + read-time selection"] = s["4 + Rubin-centred target"] & kT.isin(kept).to_numpy()
    s["6 + one Rubin object"] = s["5 + read-time selection"] & (T["n_rubin"].to_numpy(int) == 1)
    out = lineage_analysis(T, s, rng, n_boot, len(patches) - n_lost, len(errors))
    phi, qv = out.pop('_phi'), out.pop('_q')
    # catalogue vs pixel orientation where both exist (the audit's D2 test targets)
    try:
        import audit_frugal as af
        cz = af.load(cache, "d2", split, ("rows", "meta_euclid_object_id"))
        sp = Path(cache).parent / "audit_frugal" / f"shapes_d2_{split}.npz"
        if cz is not None and sp.exists():
            z = np.load(sp)
            ids = cz["meta_euclid_object_id"].astype(np.int64)
            e1p, e2p = z["euclid__e1_rg"], z["euclid__e2_rg"]
            look = dict(zip(T["euclid_object_id"].to_numpy(np.int64), np.arange(len(T))))
            j = np.array([look.get(int(x), -1) for x in ids])
            ok = (j >= 0) & np.isfinite(e1p) & (np.hypot(e1p, e2p) > 0.2)
            j2 = j[ok]
            ok2 = qv[j2] < 0.8
            d = np.cos(2 * (0.5 * np.arctan2(e2p[ok][ok2], e1p[ok][ok2]) - phi[j2][ok2]))
            out["catalogue_vs_pixel_orientation"] = dict(n=int(len(d)), mean_cos2=boot_mean(d, rng, n_boot),
                                                         note="+1: same orientation, -1: mirrored / perpendicular")
    except Exception as ex:                      # noqa: BLE001
        out["catalogue_vs_pixel_orientation"] = dict(error=repr(ex))
    return out


# ----------------------------------------------------------------------------- figures
def figures(plt, res, figs):
    figs.mkdir(parents=True, exist_ok=True)
    if "test1" in res and "stages" in res["test1"]:
        st = res["test1"]["stages"]
        fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
        for k, (w, mk) in enumerate((("raw", "o"), ("reweighted_to_parent", "s"))):
            y = [st[s][w]["cos2"]["mean"] for s in st]
            lo = [st[s][w]["cos2"]["ci"][0] for s in st]
            hi = [st[s][w]["cos2"]["ci"][1] for s in st]
            x = np.arange(len(st)) + 0.12 * (k - 0.5)
            ax.errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt=mk, ms=4, capsize=2, label=w)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(st)), [s.split(" ", 1)[1] for s in st], rotation=30, ha="right", fontsize=7)
        ax.set_ylabel(r"$\langle\cos 2(\phi-\theta)\rangle$ (catalogue)")
        ax.legend(fontsize=7)
        fig.savefig(figs / "align_t1_lineage.png")
        fig.savefig(figs / "align_t1_lineage.pdf")
        plt.close(fig)
    if "test2" in res:
        tab = res["test2"]["table"]
        fig, axs = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True, sharey=True)
        for ax, s in zip(axs, ("all", "sep<1\"")):
            ms = list(tab)
            y = [tab[m][s]["cos2"]["mean"] for m in ms]
            lo = [tab[m][s]["cos2"]["ci"][0] for m in ms]
            hi = [tab[m][s]["cos2"]["ci"][1] for m in ms]
            ax.errorbar(y, range(len(ms)), xerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt="o", ms=4, capsize=2)
            ax.axvline(0, color="k", lw=0.6)
            ax.set_yticks(range(len(ms)), ms, fontsize=7)
            ax.set_title(s)
            ax.set_xlabel(r"$\langle\cos 2(\phi-\theta)\rangle$")
        fig.savefig(figs / "align_t2_decoders.png")
        fig.savefig(figs / "align_t2_decoders.pdf")
        plt.close(fig)
    if "test3" in res:
        fig, ax = plt.subplots(figsize=(6, 3.6), constrained_layout=True)
        labs, ys, los, his = [], [], [], []
        for r, o in res["test3"].items():
            for side in ("Rubin", "VIS"):
                if side in o:
                    for s in ("all", "sep<1\""):
                        v = o[side][s]["mean_image_minus_mean_of_draws"]["e_par"]
                        labs.append(f"{r} {side} {s}")
                        ys.append(v["mean"])
                        los.append(v["ci"][0])
                        his.append(v["ci"][1])
            if "centroids_two_draws" in o:
                for s in ("all", "sep<1\""):
                    v = o["centroids_two_draws"][s]["unweighted_e_par"]["scatter_contribution"]
                    labs.append(f"{r} scatter-predicted {s}")
                    ys.append(v["mean"])
                    los.append(v["ci"][0])
                    his.append(v["ci"][1])
        ax.errorbar(ys, range(len(labs)), xerr=[np.subtract(ys, los), np.subtract(his, ys)], fmt="o", ms=4, capsize=2)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(range(len(labs)), labs, fontsize=7)
        ax.set_xlabel(r"$\Delta e_\parallel$: mean image $-$ mean of draws")
        fig.savefig(figs / "align_t3_aggregation.png")
        fig.savefig(figs / "align_t3_aggregation.pdf")
        plt.close(fig)
    if "test4" in res:
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
        for ax, key in zip(axs, ("d_e_par", "d_centroid_towards_companion_px")):
            for r, col in (("A", "C0"), ("B", "C3")):
                q = res["test4"]["d2"].get(r, {}).get("all", {}).get("flux_quartiles")
                if not q:
                    continue
                ks = [k for k in q if k.startswith("Q") and "_" not in k]
                y = [q[k][key]["mean"] for k in ks]
                lo = [q[k][key]["ci"][0] for k in ks]
                hi = [q[k][key]["ci"][1] for k in ks]
                ax.errorbar(range(4), y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt="o-", color=col, ms=4,
                            capsize=2, label=r)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(4), ["Q1", "Q2", "Q3", "Q4"])
            ax.set_xlabel("quartile of the flux error (student / teacher - 1)")
            ax.set_ylabel(key.replace("_", " "))
            ax.legend(fontsize=7)
        fig.savefig(figs / "align_t4_flux_coupling.png")
        fig.savefig(figs / "align_t4_flux_coupling.pdf")
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def run(cfg, tests=("1", "2", "3", "4"), cache=None, split="test", out=None, max_patches=150, workers=None,
        n_boot=300, usetex=False, seed=0):
    from dp2_cutouts.deblend import data
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    cache = Path(cache or base / "ab_eval_3000")
    outd = Path(out or base / "alignment_origin")
    outd.mkdir(parents=True, exist_ok=True)
    workers = int(workers or os.environ.get("DP2_SHAPE_WORKERS", 1))
    res = dict(cache=str(cache), split=split, population="D2: unrecognized blends of ab_predict (kept)")
    if any(t in tests for t in ("2", "3", "4")):
        c, S, V = load_d2(cfg, cache, split, outd)
        note(f"D2 {split}: {len(c['rows'])} galaxies")
        if "2" in tests:
            res["test2"] = test2(c, S, V, rng, n_boot)
            note("Test 2 done")
        if "3" in tests:
            res["test3"] = test3(c, S, V, rng, n_boot)
            note("Test 3 done")
        if "4" in tests:
            c1 = load_d1(cfg, cache, split, outd)
            res["test4"] = test4(c, S, c1, rng, n_boot)
            note("Test 4 done")
        del c
    if "1" in tests:
        try:
            res["test1"] = lineage(cfg, max_patches, workers, rng, min(n_boot, 200), cache, split, outd)
        except Exception as ex:                  # noqa: BLE001 (the other tests are kept)
            res["test1"] = dict(error=repr(ex))
        note("Test 1 done")
    (outd / "alignment_origin.json").write_text(json.dumps(res, indent=1, default=float))
    try:
        figures(ac.style(usetex), res, outd / "figures")
    except Exception as ex:                      # noqa: BLE001
        note(f"figures failed: {ex!r}")
    print_res(res)
    note(f"written to {outd}")
    return res


def _ci(o, fm="{:+.3f}"):
    if not o:
        return "-"
    m = o.get("mean", o.get("value", np.nan))
    if m is None or not np.isfinite(m):
        return "-"
    return (fm + " [" + fm + "," + fm + "]").format(m, *o["ci"])


def print_res(res):
    if "test1" in res:
        t = res["test1"]
        print("\n========== Test 1: lineage of the D2 targets (catalogue shapes; cos2, e_par, e_cross) ==========")
        if "stages" not in t:
            print(f"  {t}")
        else:
            print(f"  {t['n_patches']} patches ({t['patch_errors']} errors); catalogue vs pixel orientation: "
                  f"{t.get('catalogue_vs_pixel_orientation')}")
            for s, x in t["stages"].items():
                print(f"  {s:34s} n {x['n']:7d} raw cos2 {_ci(x['raw']['cos2'])} e_par {_ci(x['raw']['e_par'])} | "
                      f"reweighted cos2 {_ci(x['reweighted_to_parent']['cos2'])} | shift vs parent cos2 "
                      f"{_ci(x['shift_vs_parent_raw']['cos2'])} e_par {_ci(x['shift_vs_parent_raw']['e_par'])}")
            for b, x in t["by_separation"].items():
                print(f"  sep {b:8s} " + "; ".join(f"{s.split(' ')[0]} {_ci(v['cos2'])} (n {v['n']})" for s, v in x.items()))
            for s, x in t["population_medians"].items():
                print(f"  medians {s:34s} {json.dumps({k: round(v, 3) for k, v in x.items()})}")
    if "test2" in res:
        t = res["test2"]
        print(f"\n========== Test 2: e_par / cos2 per decoder (n {t['n']}) ==========")
        for m, x in t["table"].items():
            print(f"  {m:24s} " + " | ".join(f"{s} cos2 {_ci(v['cos2'])} e_par {_ci(v['e_par'])}"
                                              for s, v in x.items() if s in ("all", "sep<1\"")))
        print("  paired differences (cos2 | e_par):")
        for k, x in t["paired"].items():
            print(f"    {k:48s} " + " | ".join(f"{s} {_ci(v['cos2'])} / {_ci(v['e_par'])}"
                                               for s, v in x.items() if s in ("all", "sep<1\"", "S/N_i>=50")))
        for r, x in t["k2_difference_in_differences"].items():
            print(f"  K2 transfer of {r} beyond the teacher's (DiD): " + " | ".join(
                f"{s} cos2 {_ci(v['cos2'])} e_par {_ci(v['e_par'])}" for s, v in x.items() if s in ("all", "sep<1\"")))
    if "test3" in res:
        print("\n========== Test 3: aggregation of the draws ==========")
        for r, o in res["test3"].items():
            for side in ("Rubin", "VIS"):
                if side in o:
                    print(f"  {r} {side}: mean image - mean of draws: " + " | ".join(
                        f"{s} e_par {_ci(v['mean_image_minus_mean_of_draws']['e_par'])} cos2 "
                        f"{_ci(v['mean_image_minus_mean_of_draws']['cos2'])} |e| {_ci(v['mean_image_minus_mean_of_draws']['abs_e'])}"
                        for s, v in o[side].items() if s in ("all", "sep<1\"")))
            if "centroids_two_draws" in o:
                for s, v in o["centroids_two_draws"].items():
                    if s not in ("all", "sep<1\""):
                        continue
                    u = v["unweighted_e_par"]
                    print(f"  {r} centroids {s}: scatter var par {_ci(v['scatter_var_par_px2'])} perp "
                          f"{_ci(v['scatter_var_perp_px2'])} px2; flux diff ~ shift along axis "
                          f"{_ci(v['flux_diff_vs_shift_along_axis_spearman'])}; mean-image centroid towards companion "
                          f"{_ci(v['mean_image_centroid_towards_companion_px'])} px")
                    print(f"      unweighted e_par: mean image {_ci(u['mean_image'])}, two draws {_ci(u['mean_of_two_draws'])}, "
                          f"observed mean - draws {_ci(u['observed_mean_image_minus_draws'])}, scatter-predicted "
                          f"{_ci(u['scatter_contribution'])}")
    if "test4" in res:
        print("\n========== Test 4: flux - morphology coupling (Spearman [95 %], partial | covariates) ==========")
        print(f"  D2 reference: {res['test4']['reference_d2']}; D1 reference: {res['test4']['reference_d1']}")
        for dset in ("d2", "d1"):
            for r, x in res["test4"][dset].items():
                blocks = x.items() if dset == "d2" else [("all", x)]
                for s, v in blocks:
                    print(f"  {dset} {r} {s} (n {v['n']}):")
                    for k, cc in v["coupling"].items():
                        if "d_flux" in k:
                            print(f"    {k:50s} rho {_ci(cc['spearman'])} partial {_ci(cc['partial'])}")
                    q = v.get("flux_quartiles")
                    if q:
                        print("    flux-error quartiles: " + "; ".join(
                            f"{k} " + ", ".join(f"{kk} {_ci(vv)}" for kk, vv in q[k].items()
                                                if isinstance(vv, dict) and "ci" in vv and kk in
                                                ("d_e_par", "d_centroid_towards_companion_px", "d_abs_e", "d_size"))
                            for k in ("Q1", "Q4")) + " | Q4-Q1 " + ", ".join(
                            f"{kk} {_ci(vv)}" for kk, vv in q["Q4_minus_Q1"].items()))


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--tests", nargs="*", default=["1", "2", "3", "4"])
    ap.add_argument("--cache")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out")
    ap.add_argument("--max-patches", type=int, default=150)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    run(MLConfig.load(a.config), tuple(a.tests), a.cache, a.split, a.out, a.max_patches, a.workers, a.n_boot, a.usetex)


if __name__ == "__main__":
    main()
