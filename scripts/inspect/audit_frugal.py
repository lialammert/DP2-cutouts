# audit_frugal.py
# Anna Preto
# AstroDeep Project
# Frugal audit of the frozen students A / B (2026-11-30, Anna). CPU only, from the caches of ab_predict.py
# (<deblend>/diagnostics/ab_eval_3000) and the dataset metadata / arrays: no model is run, no training, no features.
# It separates three explanations of the shrunk, badly oriented student shapes:
#   conditioning   the energy score of the A / B latent draws against the teacher posterior (K1 of the VIS target),
#                  matched vs permuted between galaxies of similar S/N and difficulty (D1 and D2); the teacher's own
#                  posterior draws give the ideal gap. Gap ~ 0: the students predict a population, not the galaxy.
#   confusion      spin-2 alignment <cos 2(phi_draw - psi)> of the single draws (Rubin i and VIS decodings) with the
#                  Euclid central, the Euclid companion and the central-companion axis; centroids of the decoded
#                  images relative to the central and the companion (target inversions).
#   supervision    D2 target choice (the Euclid member nearest to the Rubin object, on integer stamp offsets) vs the
#                  exact catalogue positions; target brightness; teacher anomaly at S/N_i >= 80; baselines (zero,
#                  val mean, affine calibrations fitted on the val cache) on the same galaxies.
#   implementation D4 conventions (synthetic sheared Gaussian: images, ellipticities, PSF features); a training batch
#                  of D2 and of D1 re-derived from the stored arrays (rotation / flip inferred independently from the
#                  Rubin input and from the Euclid teacher input, PSF features recomputed from the inferred one);
#                  Rubin / VIS orientation agreement on augmented vs plain D1 batches; D2 identifiers (cache vs
#                  store, Rubin object position vs rc_offset, partner in the same group, uniqueness, split leakage).
# The REGAUSS shapes of the cached images are re-measured (the per-galaxy shapes had not been saved; ~3 x 10^4 fits)
# and saved in <out>/shapes_d2_<split>.npz, reused on a rerun.
# Outputs <out>/audit_frugal.json and a printed summary.
# Usage: python scripts/inspect/audit_frugal.py <ML config> [--cache DIR] [--split test] [--val-split val]
#                                                [--skip conditioning confusion supervision implementation]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import central_shapes as cs  # noqa: E402

T0 = time.time()
SEP_EDGES = (0, 1.0, 2.0, 1e9)
AMB_EDGES = (-1.01, 0.0, 0.2, 0.5, 0.8, 1.01)
SHAPE_Q = ("e1_rg", "e2_rg", "sigma", "x", "y")


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def nanmean(a, axis=None):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def ci_mean(v, rng, n_boot=500):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return dict(mean=np.nan, ci=[np.nan, np.nan], n=int(len(v)))
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return dict(mean=float(v.mean()), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], n=int(len(v)))


def frac(k, n):
    p, lo, hi = ac.wilson(int(k), int(n))
    return dict(frac=float(p) if n else np.nan, ci=[float(lo), float(hi)], k=int(k), n=int(n))


def bins_of(v, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        out[f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = (v >= lo) & (v < hi)
    return out


def load(d, dataset, split, keys):
    p = ac.cache_path(d, dataset, split)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    c = {}
    for k in keys:
        if k not in z.files:
            continue
        v = z[k]
        if k in ("rubin_obs", "rubin_w", "rubin_teacher", "rubin_A_mean", "rubin_B_mean"):
            v = np.ascontiguousarray(v[..., ac.IB])                     # i band only
        elif k in ("rubin_A_draws", "rubin_B_draws"):
            v = np.ascontiguousarray(v[..., ac.IB]).astype(np.float32)
        c[k] = v
    c["_files"] = list(z.files)
    return c


# ----------------------------------------------------------------------------- shapes (REGAUSS, cached images)
def measure(c, names, chunk=400):
    N = len(c["rows"])
    sig = c["meta_psf_sigma_i"] / ac.RS if "meta_psf_sigma_i" in c else np.full(N, 3.5)
    pe1 = c.get("meta_psf_e1_i", np.zeros(N))
    pe2 = c.get("meta_psf_e2_i", np.zeros(N))
    vpsf = float(c["vis_psf_px"])
    out = {nm: {q: np.full(N, np.nan) for q in SHAPE_Q} for nm in names}
    src = dict(blend="rubin_obs", teacher="rubin_teacher", A="rubin_A_mean", B="rubin_B_mean")
    for s in range(0, N, chunk):
        jobs, keys = [], []
        for i in range(s, min(N, s + chunk)):
            tr, te = c["pos_t_r"][i], c["pos_t_e"][i]
            for nm in names:
                if nm in src:
                    if src[nm] not in c:
                        continue
                    img = c[src[nm]][i].astype(np.float64)
                    w = c["rubin_w"][i] > 0 if nm == "blend" else np.ones(img.shape, bool)
                    jobs.append((img, w, tr, float(sig[i]), float(pe1[i]), float(pe2[i])))
                elif nm == "euclid":
                    jobs.append((c["vis_raw"][i].astype(np.float64), c["vis_w_target"][i] > 0, te, vpsf))
                elif nm == "companion":
                    pe = c["pos_p_e"][i]
                    if not np.all(np.isfinite(pe)):
                        continue
                    w = (c["vis_ivar"][i] > 0) & ac.voronoi_weight(c["vis_raw"][i].shape, pe, te)
                    jobs.append((c["vis_raw"][i].astype(np.float64), w, pe, vpsf))
                else:
                    continue
                keys.append((nm, i))
        for (nm, i), r in zip(keys, ac.shapes_at_many(jobs)):
            for q in SHAPE_Q:
                out[nm][q][i] = r[q] if r[q] is not None else np.nan
        note(f"shapes: {min(N, s + chunk)}/{N}")
    for nm in out:                                  # |e| >= 1: failure (ab_common.shape_at convention)
        bad = ~(np.hypot(out[nm]["e1_rg"], out[nm]["e2_rg"]) < 1)
        out[nm]["e1_rg"][bad] = np.nan
        out[nm]["e2_rg"][bad] = np.nan
    return out


def shapes_cached(c, names, path):
    if path.exists():
        z = np.load(path)
        if np.array_equal(z["rows"], c["rows"]) and all(f"{nm}__e1_rg" in z.files for nm in names):
            note(f"shapes reused from {path}")
            return {nm: {q: z[f"{nm}__{q}"] for q in SHAPE_Q} for nm in names}
    S = measure(c, names)
    np.savez_compressed(path, rows=c["rows"], **{f"{nm}__{q}": S[nm][q] for nm in S for q in SHAPE_Q})
    return S


def draws_shapes(c, side, run):
    k1, k2 = f"cal_{side}_{run}_e1_rg", f"cal_{side}_{run}_e2_rg"
    if k1 not in c:
        return None
    e1, e2 = c[k1].astype(float), c[k2].astype(float)
    bad = ~(np.hypot(e1, e2) < 1)
    return np.where(bad, np.nan, e1), np.where(bad, np.nan, e2)


# ----------------------------------------------------------------------------- 1. conditioning
def es_parts(F, Y, chunk=200):
    # energy score of the forecast draws F (N, K, d) for the observations Y (N, M, d), averaged over the M:
    # fit = E|F - y|, spread = 0.5 E|F - F'|, ES = fit - spread
    N = len(F)
    fit, spread = np.empty(N), np.empty(N)
    for s in range(0, N, chunk):
        a, y = F[s:s + chunk], Y[s:s + chunk]
        fit[s:s + chunk] = np.linalg.norm(a[:, :, None] - y[:, None], axis=-1).mean((1, 2))
        spread[s:s + chunk] = 0.5 * np.linalg.norm(a[:, :, None] - a[:, None], axis=-1).mean((1, 2))
    return fit, spread


def es_fit_perm(F, Y, perm, chunk=200):
    out = np.empty(len(F))
    for s in range(0, len(F), chunk):
        i = np.arange(s, min(len(F), s + chunk))
        out[i] = np.linalg.norm(F[perm[i]][:, :, None] - Y[i][:, None], axis=-1).mean((1, 2))
    return out


def stratum_perm(labels, rng):
    # a derangement inside every stratum (strata of one galaxy: identity, flagged)
    perm = np.arange(len(labels))
    ok = np.zeros(len(labels), bool)
    for lab in np.unique(labels):
        idx = np.flatnonzero(labels == lab)
        if len(idx) < 2:
            continue
        sh = rng.permutation(idx)
        perm[sh] = np.roll(sh, 1)
        ok[idx] = True
    return perm, ok


def strata_labels(cols):
    lab = np.zeros(len(cols[0][0]), np.int64)
    for v, edges in cols:
        v = np.asarray(v, float)
        b = np.digitize(v, np.asarray(edges)[1:-1])
        b[~np.isfinite(v)] = len(edges)
        lab = lab * (len(edges) + 1) + b
    return lab


def conditioning(c, dset, rng, n_perm=5, M=8):
    if c is None or "z_teacher_mu" not in c:
        return dict(missing="cache or teacher posterior absent")
    mu, lv = c["z_teacher_mu"].astype(np.float64), c["z_teacher_lv"].astype(np.float64)
    N, d = mu.shape
    snr = c["meta_snr_i"].astype(float)
    if dset == "d2":
        sb = c.get("meta_sb_rubin", np.full(N, np.nan)).astype(float)
        cols = [(snr, cs.SNR_EDGES), (sb, cs.SB_EDGES), (c.get("sep_arcsec", np.full(N, np.nan)), SEP_EDGES)]
        what = "S/N_i x blending entropy x separation"
    else:
        res = c.get("meta_resolution_i", np.full(N, np.nan)).astype(float)
        q = np.nanquantile(res, [1 / 3, 2 / 3]) if np.isfinite(res).any() else [0, 0]
        cols = [(snr, cs.SNR_EDGES), (res, (-np.inf, q[0], q[1], np.inf))]
        what = "S/N_i x resolution_i tertiles"
    lab = strata_labels(cols)
    scale = np.sqrt(mu.var(0) + np.exp(lv).mean(0))            # marginal std of the teacher draws, per dimension
    Y = (mu[:, None] + np.exp(0.5 * lv)[:, None] * rng.standard_normal((N, M, d))) / scale
    forecasts = {"teacher_self (ideal)": (mu[:, None] + np.exp(0.5 * lv)[:, None] *
                                          rng.standard_normal((N, 32, d))) / scale}
    for r in ("A", "B"):
        if f"z_{r}" in c:
            forecasts[r] = c[f"z_{r}"].astype(np.float64) / scale
    perms = [stratum_perm(lab, rng) for _ in range(n_perm)]
    glob = [rng.permutation(N) for _ in range(n_perm)]
    out = dict(n=int(N), strata=what, n_strata=int(len(np.unique(lab))), latent_dims=int(d), teacher_draws=M,
               runs={})
    for name, F in forecasts.items():
        fit, spread = es_parts(F, Y)
        es = fit - spread
        es_s = np.mean([es_fit_perm(F, Y, p) - spread[p] for p, _ in perms], 0)
        ok_s = np.all([o for _, o in perms], 0)
        es_g = np.mean([es_fit_perm(F, Y, p) - spread[p] for p in glob], 0)
        gap_s, gap_g = es_s - es, es_g - es
        mean_err = np.linalg.norm(F.mean(1) - mu / scale, axis=1)
        mean_err_s = np.mean([np.linalg.norm(F.mean(1)[p] - mu / scale, axis=1) for p, _ in perms], 0)
        r = dict(es_matched=ci_mean(es[ok_s], rng), es_perm_strata=ci_mean(es_s[ok_s], rng),
                 es_perm_global=ci_mean(es_g, rng), gap_strata=ci_mean(gap_s[ok_s], rng),
                 gap_global=ci_mean(gap_g, rng), skill_strata=float(1 - es[ok_s].mean() / es_s[ok_s].mean()),
                 frac_galaxies_matched_better=frac((gap_s[ok_s] > 0).sum(), ok_s.sum()),
                 mean_latent_err_matched=float(mean_err.mean()), mean_latent_err_perm_strata=float(mean_err_s.mean()),
                 spread=float(spread.mean()))
        r["gap_strata_by_snr"] = {k: ci_mean(gap_s[s & ok_s], rng) for k, s in bins_of(snr, cs.SNR_EDGES).items()}
        out["runs"][name] = r
    ideal = out["runs"]["teacher_self (ideal)"]["gap_strata"]["mean"]
    for r in ("A", "B"):
        if r in out["runs"]:
            out["runs"][r]["frac_of_ideal_gap"] = float(out["runs"][r]["gap_strata"]["mean"] / ideal) \
                if ideal else np.nan
    return out


# ----------------------------------------------------------------------------- 2. confusion
def phi(e1, e2):
    return 0.5 * np.arctan2(e2, e1)


def align(e1, e2, psi):
    # per galaxy: mean over draws of cos 2 (phi - psi) (spin 2: 1 aligned, -1 perpendicular, 0 random)
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    if e1.ndim == 1:
        e1, e2 = e1[:, None], e2[:, None]
    ok = np.isfinite(e1) & np.isfinite(e2) & (np.hypot(e1, e2) > 0)
    v = np.where(ok, np.cos(2 * (phi(e1, e2) - np.asarray(psi, float)[:, None])), np.nan)
    return nanmean(v, 1)


def centroid(imgs, window):
    # light-weighted centroid of the positive pixels above 10 % of the peak inside `window` (N, H, W) bool
    a = np.where(window, np.clip(imgs, 0, None), 0.0)
    peak = a.reshape(len(a), -1).max(1)
    a = np.where(a >= 0.1 * peak[:, None, None], a, 0.0)
    s = a.sum((1, 2))
    yy, xx = np.indices(imgs.shape[1:])
    with np.errstate(all="ignore"):
        return np.stack([(a * xx).sum((1, 2)) / s, (a * yy).sum((1, 2)) / s], 1)


def confusion(c, S, rng, amb):
    N = len(c["rows"])
    t_r, p_r = c["pos_t_r"], c["pos_p_r"]
    dv = p_r - t_r
    axis = np.arctan2(dv[:, 1], dv[:, 0])                     # same pixel axes in the Rubin and VIS stamps
    eu, co = S["euclid"], S.get("companion")
    psi_c = np.where(np.hypot(eu["e1_rg"], eu["e2_rg"]) >= 0.1, phi(eu["e1_rg"], eu["e2_rg"]), np.nan)
    psi_p = np.where(np.hypot(co["e1_rg"], co["e2_rg"]) >= 0.1, phi(co["e1_rg"], co["e2_rg"]), np.nan) \
        if co is not None else np.full(N, np.nan)
    refs = dict(central=psi_c, companion=psi_p, axis=axis)
    methods = {}
    for r in ("A", "B"):
        for side in ("rubin", "vis"):
            dd = draws_shapes(c, side, r)
            if dd is not None:
                methods[f"{r}_draws_{side}"] = dd
        if r in S:
            methods[f"{r}_mean_image"] = (S[r]["e1_rg"], S[r]["e2_rg"])
    methods["teacher"] = (S["teacher"]["e1_rg"], S["teacher"]["e2_rg"])
    methods["blend"] = (S["blend"]["e1_rg"], S["blend"]["e2_rg"])
    methods["euclid_central"] = (eu["e1_rg"], eu["e2_rg"])
    if co is not None:
        methods["euclid_companion"] = (co["e1_rg"], co["e2_rg"])
    snr = c["meta_snr_i"].astype(float)
    sep = c["sep_arcsec"].astype(float)
    fr = 10 ** (-0.4 * (c["meta_partner_vis_mag"] - c["meta_euclid_vis_mag"]))
    subsets = {"all": np.ones(N, bool), "S/N_i>=50": snr >= 50, "sep<1\"": sep < 1, "sep>=1\"": sep >= 1,
               "companion brighter (VIS)": fr > 1, "ambiguous target (a<0.3)": amb < 0.3}
    out = dict(n=int(N), companion_shape_measured=co is not None,
               n_ref=dict(central=int(np.isfinite(psi_c).sum()), companion=int(np.isfinite(psi_p).sum())),
               spin2={})
    for m, (e1, e2) in methods.items():
        o = {}
        for sname, s in subsets.items():
            o[sname] = {ref: ci_mean(align(e1, e2, psi)[s], rng, 300) for ref, psi in refs.items()
                        if not (m == "euclid_central" and ref == "central")
                        and not (m == "euclid_companion" and ref == "companion")}
        out["spin2"][m] = o
    # centroids of the decoded images: closer to the companion than to the central?
    yy, xx = np.indices(c["rubin_obs"].shape[1:])
    mid = 0.5 * (t_r + p_r)
    rad = np.hypot(dv[:, 0], dv[:, 1]) + 4.0
    window = np.hypot(xx[None] - mid[:, 0, None, None], yy[None] - mid[:, 1, None, None]) <= rad[:, None, None]
    imgs = {"teacher": c["rubin_teacher"], "blend": c["rubin_obs"]}
    for r in ("A", "B"):
        if f"rubin_{r}_mean" in c:
            imgs[f"{r}_mean_image"] = c[f"rubin_{r}_mean"]
        if f"rubin_{r}_draws" in c:
            for j in range(c[f"rubin_{r}_draws"].shape[1]):
                imgs[f"{r}_draw{j}"] = c[f"rubin_{r}_draws"][:, j]
    cen = {}
    sep_px = np.hypot(dv[:, 0], dv[:, 1])
    for name, im in imgs.items():
        xy = centroid(np.asarray(im, np.float32), window)
        dt = np.hypot(*(xy - t_r).T)
        dp = np.hypot(*(xy - p_r).T)
        ok = np.isfinite(dt) & np.isfinite(dp) & np.all(np.isfinite(p_r), 1)
        o = dict(closer_to_companion=frac((dp < dt)[ok].sum(), ok.sum()),
                 beyond_half_separation=frac((dt > 0.5 * sep_px)[ok].sum(), ok.sum()),
                 median_dist_central_px=float(np.median(dt[ok])) if ok.any() else np.nan,
                 median_offset_xy_px=[float(v) for v in np.median((xy - t_r)[ok], 0)] if ok.any() else None)
        o["closer_to_companion_by_sep"] = {k: frac((dp < dt)[ok & s].sum(), (ok & s).sum())
                                          for k, s in bins_of(sep, SEP_EDGES).items()}
        cen[name] = o
    out["centroids"] = cen
    return out


# ----------------------------------------------------------------------------- 3. supervision
def rubin_position(c, meta_rows):
    # Rubin object in the Rubin input stamp: t_r + sky offset (Euclid target -> Rubin object) / 0.2"
    if meta_rows is None or "rubin_ra" not in meta_rows:
        return None
    w, n = ac.sky_offset(meta_rows["euclid_ra"].to_numpy(float), meta_rows["euclid_dec"].to_numpy(float),
                         meta_rows["rubin_ra"].to_numpy(float), meta_rows["rubin_dec"].to_numpy(float))
    return c["pos_t_r"] + np.stack([w, n], 1) / ac.RS


def ambiguity(c, pos_R):
    n_r = c["rubin_obs"].shape[1]
    centre = np.full((len(c["rows"]), 2), (n_r - 1) / 2.0)
    R = centre if pos_R is None else pos_R
    dt = np.hypot(*(c["pos_t_r"] - R).T)
    dp = np.hypot(*(c["pos_p_r"] - R).T)
    sep = np.hypot(*(c["pos_p_r"] - c["pos_t_r"]).T)
    with np.errstate(all="ignore"):
        return (dp - dt) / sep, dt, dp


def affine(y_val, x_val):
    ok = np.isfinite(y_val) & np.isfinite(x_val)
    if ok.sum() < 20:
        return None
    b, a = np.polyfit(y_val[ok], x_val[ok], 1)
    return float(a), float(b)


def supervision(c, S, cv, Sv, rng, amb, pos_R, n_boot):
    N = len(c["rows"])
    snr = c["meta_snr_i"].astype(float)
    eu = S["euclid"]
    out = dict(n=int(N))
    ok_a = np.isfinite(amb)
    out["target_choice"] = dict(
        rubin_position_from_catalogue=pos_R is not None,
        target_not_nearest_exact=frac((amb < 0)[ok_a].sum(), ok_a.sum()),
        ambiguous_a_lt_0p2=frac((amb < 0.2)[ok_a].sum(), ok_a.sum()),
        target_brighter_vis=frac((c["meta_euclid_vis_mag"] < c["meta_partner_vis_mag"]).sum(), N),
        amb_quantiles=[float(v) for v in np.nanpercentile(amb, [5, 25, 50, 75, 95])])
    # error vs ambiguity (vector |e - e_Euclid|, RMS) and A / B alignment with central vs companion
    err = {m: np.hypot(S[m]["e1_rg"] - eu["e1_rg"], S[m]["e2_rg"] - eu["e2_rg"])
           for m in ("blend", "teacher", "A", "B") if m in S}
    tab = {}
    for k, s in bins_of(amb, AMB_EDGES).items():
        tab[k] = dict(n=int(s.sum()), **{m: float(np.sqrt(nanmean(e[s] ** 2))) if s.sum() >= 10 else None
                                         for m, e in err.items()})
    out["rms_err_vs_ambiguity"] = tab
    bright = c["meta_euclid_vis_mag"] < c["meta_partner_vis_mag"]
    out["rms_err_by_brightness"] = {lab: dict(n=int(s.sum()), **{m: float(np.sqrt(nanmean(e[s] ** 2)))
                                                                for m, e in err.items()})
                                    for lab, s in (("target brighter", bright), ("companion brighter", ~bright))}
    # baselines on the same galaxies (valid Euclid, blend, teacher, A, B)
    common = np.isfinite(eu["e1_rg"])
    for m in ("blend", "teacher", "A", "B"):
        if m in S:
            common &= np.isfinite(S[m]["e1_rg"])
    pred = {}
    for q in ("e1", "e2"):
        x = eu[f"{q}_rg"]
        P = {"zero": np.zeros(N)}
        if Sv is not None:
            xv = Sv["euclid"][f"{q}_rg"]
            P["val_mean"] = np.full(N, nanmean(xv))
        for m in ("blend", "teacher", "A", "B"):
            if m in S:
                P[m] = S[m][f"{q}_rg"]
        for r in ("A", "B"):
            dd = draws_shapes(c, "rubin", r)
            if dd is not None:
                P[f"{r}_draws"] = nanmean(dd[0 if q == "e1" else 1], 1)
        if Sv is not None:
            for m in ("blend", "A", "B"):
                if m in Sv:
                    ab = affine(Sv[m][f"{q}_rg"], Sv["euclid"][f"{q}_rg"])
                    if ab is not None:
                        P[f"{m}_cal"] = ab[0] + ab[1] * S[m][f"{q}_rg"]
                        out.setdefault("calibrations_fitted_on_val", {})[f"{m}_{q}"] = dict(a=ab[0], b=ab[1])
        pred[q] = (x, P)
    res = {}
    for q, (x, P) in pred.items():
        r = {}
        for sname, s in (("all", common), ("S/N_i>=50", common & (snr >= 50)), ("S/N_i 20-50", common & (snr >= 20)
                                                                               & (snr < 50))):
            r[sname] = {m: cs.metrics(p[s], x[s]) for m, p in P.items()}
            ref = "blend_cal" if "blend_cal" in P else "blend"
            for m in ("A", "B", "A_cal", "B_cal"):
                if m in P:
                    r[sname][f"d_{m}_vs_{ref}"] = cs.paired(P[m][s], P[ref][s], x[s], n_boot, rng)
        res[q] = r
    out["baselines"] = res
    out["baselines_note"] = ("same galaxies (Euclid, blend, teacher, A, B all valid); val_mean and *_cal fitted on "
                             "the val cache (D2 val, not train)")
    # teacher anomaly at S/N_i >= 80
    vis_w = c["vis_w_target"] > 0
    n_e = vis_w.shape[1]
    ye, xe = np.indices((n_e, n_e))
    sig_e = np.where(np.isfinite(eu["sigma"]), eu["sigma"], 4.0)
    rr = np.hypot(xe[None] - c["pos_t_e"][:, 0, None, None], ye[None] - c["pos_t_e"][:, 1, None, None])
    inner = rr <= np.clip(2 * sig_e, 3, 30)[:, None, None]
    mask_frac = ((~vis_w) & inner).sum((1, 2)) / np.maximum(inner.sum((1, 2)), 1)
    fr = 10 ** (-0.4 * (c["meta_partner_vis_mag"] - c["meta_euclid_vis_mag"]))
    snr_vis = c.get("meta_snr_vis", np.full(N, np.nan)).astype(float)
    dte = err.get("teacher")
    an = {}
    for k, s in (("20-50", (snr >= 20) & (snr < 50)), ("50-80", (snr >= 50) & (snr < 80)), (">=80", snr >= 80)):
        okt = s & np.isfinite(dte) & np.isfinite(eu["e1_rg"])
        o = dict(n=int(s.sum()), n_valid=int(okt.sum()),
                 euclid_failure=frac((~np.isfinite(eu["e1_rg"]) & s).sum(), s.sum()),
                 teacher_failure=frac((~np.isfinite(S["teacher"]["e1_rg"]) & s).sum(), s.sum()),
                 blend_failure=frac((~np.isfinite(S["blend"]["e1_rg"]) & s).sum(), s.sum()),
                 teacher_rms_err=float(np.sqrt(nanmean(dte[okt] ** 2))) if okt.any() else np.nan,
                 blend_rms_err=float(np.sqrt(nanmean(err["blend"][okt] ** 2))) if okt.any() else np.nan,
                 euclid_e_std=[float(np.nanstd(eu["e1_rg"][okt])), float(np.nanstd(eu["e2_rg"][okt]))],
                 teacher_outliers_gt_0p5=frac((dte[okt] > 0.5).sum(), okt.sum()),
                 teacher_R2=[cs.metrics(S["teacher"][f"{q}_rg"][okt], eu[f"{q}_rg"][okt]).get("R2") for q in ("e1", "e2")],
                 teacher_R2_without_outliers_diagnostic_only=[
                     cs.metrics(S["teacher"][f"{q}_rg"][okt & (dte < 0.5)], eu[f"{q}_rg"][okt & (dte < 0.5)]).get("R2")
                     for q in ("e1", "e2")],
                 median=dict(snr_vis=float(np.nanmedian(snr_vis[s])), euclid_sigma_vis_px=float(np.nanmedian(eu["sigma"][s])),
                             abs_e_euclid=float(np.nanmedian(np.hypot(eu["e1_rg"], eu["e2_rg"])[s])),
                             flux_ratio=float(np.nanmedian(fr[s])), sep_arcsec=float(np.nanmedian(c["sep_arcsec"][s])),
                             sb_rubin=float(np.nanmedian(c.get("meta_sb_rubin", np.full(N, np.nan))[s])),
                             vis_masked_frac_2sigma=float(np.nanmedian(mask_frac[s]))))
        an[k] = o
    hi = np.flatnonzero((snr >= 80) & np.isfinite(dte))
    top = hi[np.argsort(-dte[hi])][:8]
    an["worst_at_snr80"] = [dict(row=int(c["rows"][i]), euclid_object_id=int(c["meta_euclid_object_id"][i]),
                                 snr_i=float(snr[i]), snr_vis=float(snr_vis[i]), sep=float(c["sep_arcsec"][i]),
                                 flux_ratio=float(fr[i]), sigma_vis=float(eu["sigma"][i]),
                                 vis_masked_frac=float(mask_frac[i]), amb=float(amb[i]),
                                 e_euclid=[float(eu["e1_rg"][i]), float(eu["e2_rg"][i])],
                                 e_teacher=[float(S["teacher"]["e1_rg"][i]), float(S["teacher"]["e2_rg"][i])],
                                 e_blend=[float(S["blend"]["e1_rg"][i]), float(S["blend"]["e2_rg"][i])])
                            for i in top]
    out["teacher_anomaly"] = an
    return out


# ----------------------------------------------------------------------------- 4. implementation
COMBOS = [(k, f) for k in range(4) for f in (False, True)]


def conventions():
    # a sheared Gaussian turned by every D4 element: measured moments vs aug_ellipticity vs psf_features
    from dp2_cutouts.deblend.data import psf_features
    from dp2_cutouts.ml.data import aug_ellipticity, aug_images
    from dp2_cutouts.pairs import common
    n = 59
    yy, xx = np.indices((n, n)) - (n - 1) / 2.0
    e1, e2, T = 0.3, 0.15, 2 * 4.0 ** 2
    C = np.array([[T / 2 * (1 + e1), T / 2 * e2], [T / 2 * e2, T / 2 * (1 - e1)]])
    Ci = np.linalg.inv(C)
    img = np.exp(-0.5 * (Ci[0, 0] * xx ** 2 + 2 * Ci[0, 1] * xx * yy + Ci[1, 1] * yy ** 2))
    m0 = common.moments(img, None, ((n - 1) / 2, (n - 1) / 2))
    worst = dict(images_vs_aug_ellipticity=0.0, psf_features_vs_aug_ellipticity=0.0)
    for k, f in COMBOS:
        a = aug_images(img[..., None], k, f)[..., 0]
        m = common.moments(np.ascontiguousarray(a), None, ((n - 1) / 2, (n - 1) / 2))
        ex = aug_ellipticity(m0["e1"], m0["e2"], k, f)
        pf = psf_features(np.array([[[1.0, m0["e1"], m0["e2"]]]]), [k], [f], dict(mean=np.zeros(3), std=np.ones(3)))[0]
        worst["images_vs_aug_ellipticity"] = max(worst["images_vs_aug_ellipticity"],
                                                 float(np.hypot(m["e1"] - ex[0], m["e2"] - ex[1])))
        worst["psf_features_vs_aug_ellipticity"] = max(worst["psf_features_vs_aug_ellipticity"],
                                                       float(np.hypot(pf[1] - ex[0], pf[2] - ex[1])))
    worst["ok"] = bool(worst["images_vs_aug_ellipticity"] < 1e-3 and worst["psf_features_vs_aug_ellipticity"] < 1e-6)
    return worst


def best_combo(batch_f, batch_w, raw_f, raw_w):
    from dp2_cutouts.ml.data import aug_images
    errs = []
    for k, f in COMBOS:
        a, aw = aug_images(raw_f, k, f), aug_images(raw_w, k, f)
        v = (batch_w > 0) & (aw > 0)
        errs.append(float(np.max(np.abs(batch_f[v] - a[v])) / (np.max(np.abs(a[v])) + 1e-30)) if v.any() else np.inf)
    errs = np.asarray(errs)
    j = int(np.argmin(errs))
    return j, errs


def sync_check(cfg, dset, rng, n=48):
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.compact import euclid_fw, rubin_fw
    cls = data.D2Batches if dset == "d2" else data.D1Batches
    cols = list(dict.fromkeys(list(data.train_columns(cfg, dset)) + list(data.psf_columns(cfg))
                              + ["snr_i", "euclid_object_id", "rubin_object_id", "object_id"]))
    base = cls(cfg, "train", 1, False, meta_columns=cols)
    cand = np.asarray(base.rows_all)
    if "snr_i" in base.st.meta and (base.st.meta["snr_i"].to_numpy(float)[cand] >= 50).sum() >= n:
        cand = cand[base.st.meta["snr_i"].to_numpy(float)[cand] >= 50]      # orientations measurable in Rubin
    pick = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
    ds = cls(cfg, "train", len(pick), True, seed=20261130, indices=pick, meta_columns=cols)
    x, _ = ds[0]
    rows = np.asarray(ds.rows(0))
    ks, fl = ds.augment(ds.rng(0), len(rows))
    st = ds.st
    p = "x" if dset == "d2" else "r"
    rk = ds.rkeys if dset == "d2" else ("rubin_flux", "rubin_ivar", "rubin_mask")
    rf, rw = rubin_fw(*(st.take(k, rows) for k in rk))
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    fill = st.take("euclid_fill", rows) if "euclid_fill" in st.names() else None
    ef, ew = euclid_fw(st.take("euclid_flux", rows), st.take("euclid_ivar", rows), st.take("euclid_mask", rows), fill, vis)
    res = dict(n=int(len(rows)), source="compact copy" if ds.sides else "stored arrays",
               aug_drawn=dict(rotations=np.bincount(ks, minlength=4).tolist(), flips=int(np.sum(fl))))
    agree_r = agree_e = agree_re = 0
    err_true_r, err_other_r, err_true_e, err_other_e = [], [], [], []
    psf_max = 0.0
    inferred = []
    for i in range(len(rows)):
        jr, er = best_combo(x[f"{p}_flux"][i], x[f"{p}_w"][i], rf[i], rw[i])
        je, ee = best_combo(x["e_flux"][i], x["e_w"][i], ef[i], ew[i])
        t = COMBOS.index((int(ks[i]), bool(fl[i])))
        agree_r += jr == t
        agree_e += je == t
        agree_re += jr == je
        err_true_r.append(er[t])
        err_other_r.append(np.min(np.delete(er, t)))
        err_true_e.append(ee[t])
        err_other_e.append(np.min(np.delete(ee, t)))
        inferred.append(COMBOS[je])
    if f"{p}_psf" in x and ds.psf is not None:
        ki = np.array([k for k, _ in inferred])
        fi = np.array([f for _, f in inferred])
        ref = data.psf_features(ds.psf[rows], ki, fi, ds.psf_stats)
        psf_max = float(np.max(np.abs(np.asarray(x[f"{p}_psf"]) - ref)))
        res["psf_features_from_teacher_side_orientation_max_abs_diff"] = psf_max
    res.update(rubin_input_matches_drawn=f"{agree_r}/{len(rows)}", teacher_input_matches_drawn=f"{agree_e}/{len(rows)}",
               rubin_and_teacher_same_orientation=f"{agree_re}/{len(rows)}",
               rel_err_true=dict(rubin=float(np.max(err_true_r)), euclid=float(np.max(err_true_e))),
               rel_err_best_wrong=dict(rubin=float(np.min(err_other_r)), euclid=float(np.min(err_other_e))))
    res["ok"] = bool(agree_r == agree_e == agree_re == len(rows) and psf_max < 1e-5)
    if dset == "d1":
        res["orientation_rubin_vs_vis"] = d1_orientation(cfg, x, pick, rows, ks, fl, cls, cols, ds)
    return res


def d1_orientation(cfg, x, pick, rows, ks, fl, cls, cols, ds):
    # physical check: Rubin i and VIS orientations agree as well on the augmented batch as on the plain one
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    from dp2_cutouts.ml.data import aug_ellipticity
    plain = cls(cfg, "train", len(pick), False, indices=rows, meta_columns=cols)
    x0, _ = plain[0]
    meta = ds.st.meta.iloc[rows]
    sig = meta["psf_sigma_i"].to_numpy(float) / ac.RS
    pe1, pe2 = meta["psf_e1_i"].to_numpy(float), meta["psf_e2_i"].to_numpy(float)
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / float(cfg["euclid"]["pixel_scale"])
    out = {}
    for name, xx, k_, f_ in (("augmented", x, ks, fl), ("plain", x0, np.zeros(len(rows), int), np.zeros(len(rows), bool))):
        nr, ne = xx["r_flux"].shape[1], xx["e_flux"].shape[1]
        items_r, items_e = [], []
        for i in range(len(rows)):
            a1, a2 = aug_ellipticity(pe1[i], pe2[i], int(k_[i]), bool(f_[i]))
            items_r.append((np.asarray(xx["r_flux"][i, ..., ac.IB], np.float64), np.asarray(xx["r_w"][i, ..., ac.IB]) > 0,
                            np.array([(nr - 1) / 2, (nr - 1) / 2]), float(sig[i]), float(a1), float(a2)))
            items_e.append((np.asarray(xx["e_flux"][i, ..., 0], np.float64), np.asarray(xx["e_w"][i, ..., 0]) > 0,
                            np.array([(ne - 1) / 2, (ne - 1) / 2]), float(vpsf)))
        sr, se = ac.shapes_at_many(items_r), ac.shapes_at_many(items_e)
        r1, r2 = np.array([s["e1_rg"] for s in sr], float), np.array([s["e2_rg"] for s in sr], float)
        v1, v2 = np.array([s["e1_rg"] for s in se], float), np.array([s["e2_rg"] for s in se], float)
        okv = np.hypot(v1, v2) >= 0.15
        a = align(r1, r2, np.where(okv, phi(v1, v2), np.nan))
        out[name] = dict(mean_cos2dphi=float(nanmean(a)), n=int(np.isfinite(a).sum()))
    return out


def d2_ids(cfg, c):
    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs.store import Store
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d2")) + [
        "split", "group_id", "euclid_object_id", "rubin_object_id", "partner_euclid_object_id", "euclid_ra",
        "euclid_dec", "rubin_ra", "rubin_dec", "rc_offset_x_px", "rc_offset_y_px", "rubin_subpixel_dx",
        "rubin_subpixel_dy", "n_rubin_in_group", "n_euclid_in_group", "euclid_vis_mag", "partner_vis_mag"]))
    st = Store(cfg.dataset_dir("d2"), cols, shared=True)
    meta = st.meta
    out = {}
    keep, _ = data.d2_keep(cfg, meta)
    centering = cfg["deblend"]["d2_centering"]
    sel = {sp: data.d2_rows(meta, sp, centering, keep) for sp in ("train", "val", "test")}
    out["selected_rows"] = {sp: int(len(r)) for sp, r in sel.items()}
    if c is not None:
        rows = c["rows"]
        m = meta.iloc[rows]
        out["cache_vs_store"] = {k: int((m[k].to_numpy(np.int64) != c[f"meta_{k}"].astype(np.int64)).sum())
                                 for k in ("euclid_object_id", "rubin_object_id") if f"meta_{k}" in c and k in m}
        out["cache_rows_in_selection"] = int(np.isin(rows, sel.get(str(c.get("_split", "test")), rows)).sum())
    # per selected row: Rubin object inside the Rubin stamp where rc_offset puts it; partner in the same group
    alls = np.concatenate(list(sel.values()))
    m = meta.iloc[alls]
    if "rubin_ra" in m:
        w, n = ac.sky_offset(m["euclid_ra"].to_numpy(float), m["euclid_dec"].to_numpy(float),
                             m["rubin_ra"].to_numpy(float), m["rubin_dec"].to_numpy(float))
        res_x = m["rubin_subpixel_dx"].to_numpy(float) + w / ac.RS - m["rc_offset_x_px"].to_numpy(float)
        res_y = m["rubin_subpixel_dy"].to_numpy(float) + n / ac.RS - m["rc_offset_y_px"].to_numpy(float)
        r = np.hypot(res_x, res_y)
        out["rubin_object_in_rc_stamp_px"] = dict(median=float(np.nanmedian(r)), p99=float(np.nanpercentile(r, 99)),
                                                  max=float(np.nanmax(r)), frac_gt_1px=float(np.nanmean(r > 1)))
    if "partner_euclid_object_id" not in m:
        out["partner"] = "no partner_euclid_object_id column"
        return out
    pid = m["partner_euclid_object_id"].to_numpy(np.int64)
    single = pid != -1
    by_id = meta.drop_duplicates("euclid_object_id").set_index("euclid_object_id")
    found = np.isin(pid, by_id.index.to_numpy())
    same_grp = np.zeros(len(m), bool)
    idx = np.flatnonzero(single & found)
    same_grp[idx] = by_id.loc[pid[idx], "group_id"].to_numpy() == m["group_id"].to_numpy()[idx]
    out["partner"] = dict(single_partner=int(single.sum()), partner_row_found=int((single & found).sum()),
                          partner_in_same_group=int(same_grp.sum()),
                          partner_equals_target=int((pid == m["euclid_object_id"].to_numpy(np.int64)).sum()))
    # exact nearest member (catalogue positions) vs the integer-offset choice of d2_rows
    if "rubin_ra" in m:
        ok = single & found
        pr = by_id.loc[pid[ok], ["euclid_ra", "euclid_dec"]]
        rr = m[ok]
        dtw, dtn = ac.sky_offset(rr["rubin_ra"].to_numpy(float), rr["rubin_dec"].to_numpy(float),
                                 rr["euclid_ra"].to_numpy(float), rr["euclid_dec"].to_numpy(float))
        dpw, dpn = ac.sky_offset(rr["rubin_ra"].to_numpy(float), rr["rubin_dec"].to_numpy(float),
                                 pr["euclid_ra"].to_numpy(float), pr["euclid_dec"].to_numpy(float))
        dt, dp = np.hypot(dtw, dtn), np.hypot(dpw, dpn)
        out["target_farther_than_partner_exact"] = frac((dp < dt).sum(), len(dt))
        out["target_farther_by_more_than_0p1arcsec"] = frac((dp < dt - 0.1).sum(), len(dt))
    for sp, r in sel.items():
        mm = meta.iloc[r]
        out.setdefault("duplicates", {})[sp] = {k: int(mm[k].duplicated().sum()) for k in
                                                ("group_id", "euclid_object_id", "rubin_object_id") if k in mm}
    leak = {}
    for k in ("group_id", "euclid_object_id", "rubin_object_id"):
        s = {sp: set(meta.iloc[r][k].tolist()) for sp, r in sel.items()}
        leak[k] = dict(train_val=len(s["train"] & s["val"]), train_test=len(s["train"] & s["test"]),
                       val_test=len(s["val"] & s["test"]))
    out["split_overlap"] = leak
    return out


def implementation(cfg, c, rng, skip_data=False):
    out = dict(conventions=conventions(),
               code=("students at inference: RunASampler / CFMSampler(x_in, K, cond=x_psf) only (evaluate.py, "
                     "ab_predict.py); in training the teacher posterior is K1(e_in) of the same batch dict, after the "
                     "same (k, flip) as x_in and x_psf (models.RunAModel / RunBModel.call, data.D2Batches / D1Batches)"))
    if skip_data:
        return out
    for name, fn in (("sync_d2", lambda: sync_check(cfg, "d2", rng)), ("sync_d1", lambda: sync_check(cfg, "d1", rng)),
                     ("ids_d2", lambda: d2_ids(cfg, c))):
        try:
            out[name] = fn()
            note(f"implementation: {name} done")
        except Exception as ex:                     # reported, the rest of the audit goes on
            out[name] = dict(error=repr(ex))
            note(f"implementation: {name} failed: {ex!r}")
    return out


# ----------------------------------------------------------------------------- main
KEYS_TEST = ("rows", "pos_t_r", "pos_p_r", "pos_t_e", "pos_p_e", "sep_arcsec", "partner_exact", "rubin_obs", "rubin_w",
             "rubin_teacher", "rubin_A_mean", "rubin_B_mean", "rubin_A_draws", "rubin_B_draws", "vis_raw", "vis_ivar",
             "vis_w_target", "vis_psf_px", "z_A", "z_B", "z_teacher_mu", "z_teacher_lv")
KEYS_VAL = ("rows", "pos_t_r", "pos_t_e", "rubin_obs", "rubin_w", "rubin_A_mean", "rubin_B_mean", "vis_raw",
            "vis_w_target", "vis_psf_px")
KEYS_D1 = ("rows", "z_A", "z_B", "z_teacher_mu", "z_teacher_lv", "meta_snr_i", "meta_resolution_i")
META = ("euclid_object_id", "rubin_object_id", "snr_i", "snr_vis", "sb_rubin", "euclid_vis_mag", "partner_vis_mag",
        "psf_sigma_i", "psf_e1_i", "psf_e2_i", "rc_offset_x_px", "rc_offset_y_px")


def run(cfg, cache=None, split="test", val_split="val", out=None, skip=(), n_boot=200, seed=0):
    from dp2_cutouts.deblend import data
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    d = ac.cache_dir(cfg, cache or base / "ab_eval_3000")
    outd = Path(out or base / "audit_frugal")
    outd.mkdir(parents=True, exist_ok=True)
    res = dict(cache=str(d), split=split, val_split=val_split,
               population="D2: unrecognized blends of ab_predict (one Rubin object, one located Euclid partner)")
    meta_keys = tuple(f"meta_{k}" for k in META) + ("meta_cal",)
    cal_keys = tuple(f"cal_{s}_{r}_{q}" for s in ("rubin", "vis") for r in ("A", "B") for q in ("e1_rg", "e2_rg", "sigma"))
    c = load(d, "d2", split, KEYS_TEST + meta_keys + cal_keys)
    if c is None:
        raise SystemExit(f"no D2 {split} cache in {d}")
    c["_split"] = split
    note(f"D2 {split} cache: {len(c['rows'])} galaxies")
    if "conditioning" not in skip:
        res["conditioning"] = dict(d2=conditioning(c, "d2", rng))
        c1 = load(d, "d1", split, KEYS_D1)
        res["conditioning"]["d1"] = conditioning(c1, "d1", rng) if c1 is not None else dict(missing=f"no D1 {split} cache")
        del c1
        note("conditioning done")
    need_shapes = any(s not in skip for s in ("confusion", "supervision"))
    if need_shapes:
        S = shapes_cached(c, ("blend", "teacher", "A", "B", "euclid", "companion"), outd / f"shapes_d2_{split}.npz")
        meta_rows = None
        try:
            from dp2_cutouts.pairs.store import Store
            st = Store(cfg.dataset_dir("d2"), ["euclid_ra", "euclid_dec", "rubin_ra", "rubin_dec"], shared=True)
            meta_rows = st.meta.iloc[c["rows"]].reset_index(drop=True)
        except Exception as ex:
            note(f"D2 metadata not read ({ex!r}): Rubin object taken at the stamp centre")
        pos_R = rubin_position(c, meta_rows)
        amb, _, _ = ambiguity(c, pos_R)
        if "confusion" not in skip:
            res["confusion"] = confusion(c, S, rng, amb)
            note("confusion done")
        if "supervision" not in skip:
            Sv = None
            cv = load(d, "d2", val_split, KEYS_VAL + meta_keys)
            if cv is not None:
                Sv = shapes_cached(cv, ("blend", "A", "B", "euclid"), outd / f"shapes_d2_{val_split}.npz")
            res["supervision"] = supervision(c, S, cv, Sv, rng, amb, pos_R, n_boot)
            del cv
            note("supervision done")
    if "implementation" not in skip:
        res["implementation"] = implementation(cfg, c, rng)
        note("implementation done")
    (outd / "audit_frugal.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    note(f"written to {outd / 'audit_frugal.json'}")
    return res


def _ci(o, fm="{:+.3f}"):
    if not o or not np.isfinite(o.get("mean", np.nan)):
        return "-"
    return (fm + " [" + fm + "," + fm + "]").format(o["mean"], *o["ci"]) + f" n={o['n']}"


def _fr(o):
    return "-" if not o or not o.get("n") else f"{o['frac']:.3f} [{o['ci'][0]:.3f},{o['ci'][1]:.3f}] ({o['k']}/{o['n']})"


def _rl(v):
    return [None if x is None or not np.isfinite(x) else round(float(x), 3) for x in v]


def print_res(res):
    if "conditioning" in res:
        print("\n========== 1. conditioning: latent energy score, matched vs permuted (same S/N / difficulty) ==========")
        for dset, o in res["conditioning"].items():
            if "missing" in o:
                print(f"  {dset}: {o['missing']}")
                continue
            print(f"  {dset}: n {o['n']}, strata {o['strata']} ({o['n_strata']})")
            for r, x in o["runs"].items():
                print(f"    {r:22s} ES matched {_ci(x['es_matched'])} | permuted in strata {_ci(x['es_perm_strata'])} | "
                      f"global {_ci(x['es_perm_global'])}")
                print(f"    {'':22s} gap (perm - matched) strata {_ci(x['gap_strata'])}, global {_ci(x['gap_global'])}; "
                      f"skill {x['skill_strata']:+.3f}; matched better on {_fr(x['frac_galaxies_matched_better'])}"
                      + (f"; fraction of the ideal gap {x['frac_of_ideal_gap']:.2f}" if "frac_of_ideal_gap" in x else ""))
                print(f"    {'':22s} gap by S/N: " + "; ".join(f"{k} {v['mean']:+.3f} (n {v['n']})"
                                                               for k, v in x["gap_strata_by_snr"].items()))
    if "confusion" in res:
        o = res["confusion"]
        print("\n========== 2. confusion: spin-2 alignment <cos 2(phi - psi)> (0 random, 1 aligned) ==========")
        print(f"  references with |e| >= 0.1: central {o['n_ref']['central']}, companion {o['n_ref']['companion']}")
        for m, v in o["spin2"].items():
            for sname in ("all", "S/N_i>=50", "sep<1\"", "companion brighter (VIS)", "ambiguous target (a<0.3)"):
                if sname in v:
                    print(f"    {m:20s} {sname:26s} " + " | ".join(f"{ref} {_ci(x)}" for ref, x in v[sname].items()))
        print("  centroids of the decoded images (window around the pair):")
        for m, x in o["centroids"].items():
            print(f"    {m:14s} closer to the companion {_fr(x['closer_to_companion'])}; beyond half the separation "
                  f"{_fr(x['beyond_half_separation'])}; median |c - central| {x['median_dist_central_px']:.2f} px, "
                  f"offset {x['median_offset_xy_px']}")
            print(f"    {'':14s} closer to the companion by separation: " + "; ".join(
                f"{k} {_fr(v)}" for k, v in x["closer_to_companion_by_sep"].items()))
    if "supervision" in res:
        o = res["supervision"]
        t = o["target_choice"]
        print("\n========== 3. supervision ==========")
        print(f"  target farther than the companion from the Rubin object (exact positions): {_fr(t['target_not_nearest_exact'])}")
        print(f"  ambiguous (a < 0.2): {_fr(t['ambiguous_a_lt_0p2'])}; target brighter in VIS: {_fr(t['target_brighter_vis'])}; "
              f"a quantiles 5/25/50/75/95 % {_rl(t['amb_quantiles'])}")
        print("  RMS |e - e_Euclid| by ambiguity a = (d_companion - d_central) / separation:")
        for k, v in o["rms_err_vs_ambiguity"].items():
            print(f"    a {k:10s} " + ", ".join(f"{m} {('-' if x is None else f'{x:.3f}') if m != 'n' else x}"
                                              for m, x in v.items()))
        for k, v in o["rms_err_by_brightness"].items():
            print(f"    {k:18s} " + ", ".join(f"{m} {x:.3f}" if m != "n" else f"n {x}" for m, x in v.items()))
        print(f"  baselines ({o['baselines_note']}):")
        for q, r in o["baselines"].items():
            for sname, x in r.items():
                print(f"    {q} {sname}:")
                for m, v in x.items():
                    if m.startswith("d_"):
                        if v:
                            print(f"      {m:22s} dR2 {v['R2']['value']:+.3f} [{v['R2']['ci'][0]:+.3f},{v['R2']['ci'][1]:+.3f}] "
                                  f"dRMSE {v['rmse']['value']:+.3f} [{v['rmse']['ci'][0]:+.3f},{v['rmse']['ci'][1]:+.3f}] (n {v['n']})")
                        continue
                    print(f"      {m:12s} n {v.get('n'):5d} R2 {v.get('R2', np.nan):+.3f} rho2 {v.get('rho2', np.nan):.3f} "
                          f"RMSE {v.get('rmse', np.nan):.3f} m {v.get('m', np.nan):+.3f} c {v.get('c', np.nan):+.4f}")
        print("  teacher by S/N_i (outliers kept; 'without outliers' for diagnosis only):")
        for k, v in o["teacher_anomaly"].items():
            if k == "worst_at_snr80":
                continue
            print(f"    {k:6s} n {v['n']} valid {v['n_valid']}; R2 {_rl(v['teacher_R2'])} "
                  f"(w/o |de|>0.5: {_rl(v['teacher_R2_without_outliers_diagnostic_only'])}); "
                  f"RMS err teacher {v['teacher_rms_err']:.3f} blend {v['blend_rms_err']:.3f}; std e_Euclid "
                  f"{_rl(v['euclid_e_std'])}; outliers {_fr(v['teacher_outliers_gt_0p5'])}")
            print(f"           failures Euclid {_fr(v['euclid_failure'])}, teacher {_fr(v['teacher_failure'])}; "
                  f"medians {json.dumps({kk: round(vv, 3) for kk, vv in v['median'].items()})}")
        for w in o["teacher_anomaly"]["worst_at_snr80"]:
            print(f"    worst: {json.dumps(w, default=float)}")
    if "implementation" in res:
        o = res["implementation"]
        print("\n========== 4. implementation ==========")
        print(f"  D4 conventions (synthetic): {o['conventions']}")
        print(f"  code: {o['code']}")
        for k in ("sync_d2", "sync_d1", "ids_d2"):
            if k in o:
                print(f"  {k}: {json.dumps(o[k], default=float)}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", help="ab_predict cache directory (default <deblend>/diagnostics/ab_eval_3000)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--out")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--skip", nargs="*", default=[], help="conditioning confusion supervision implementation")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.cache, a.split, a.val_split, a.out, tuple(a.skip), a.n_boot)


if __name__ == "__main__":
    main()
