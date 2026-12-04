# fisher_vispt.py
# Anna Preto
# AstroDeep Project
# The Fisher analysis again AT THE VIS POINT, no new free Rubin Sérsic fit (2026-12-04, Anna, after fisher_info: the
# Rubin MLE of the central is at a box bound in 88 % of D2, its bounds are not usable). CPU, from the outputs of
# fisher_info (sersic_*, latent_*, and when the small job has run vispt_* and latent_vispt_d2_*), the psf_eval shape
# file (B, teacher, VIS ngmix) and central_snr (the central's own S/N, Arcelin's eq. 7 on the teacher's i image).
#   model    does the VIS-point model (VIS morphology, Rubin fluxes refitted per band) reproduce Rubin? chi2 / pixel per
#            band, all pixels and the central's pixels, the fraction of the signal left in the residual there
#            (chi2 / null chi2) and Delta chi2 = chi2(VIS point) - chi2(Rubin MLE) against the number of morphological
#            parameters the MLE frees (6 per source): needs vispt_*.npz.
#   bounds   per galaxy, on (e1, e2) of the central, the neighbours isolated (its own photon noise; vispt_*), known
#            (observed variance, the partner's parameters fixed) or unknown (marginalised):
#              CRB       sqrt([I^-1]_jj), I the marginal Fisher information on e: the variance of an UNBIASED
#                        estimator, local (at the VIS point), no prior; it can exceed the population's width;
#              Laplace   sqrt([(I + J_P)^-1]_jj), J_P = diag(1 / prior_var) the population's information on e: the
#                        linearised posterior width of THIS galaxy with the prior (the Bayes MSE if the model were
#                        linear-Gaussian around the VIS point); not a bound, a per-galaxy prediction;
#              Van Trees [(Schur_e(E[F]) + J_P)^-1]_jj per stratum, E[F] the mean of the full Fisher matrices over the
#                        stratum (the stratum's population as the prior on every parameter, flat on the nuisances):
#                        a true lower bound on the population-averaged MSE of ANY estimator (biased ones included), if
#                        the prior on e were Gaussian (a non-Gaussian prior of the same variance has a larger J_P and a
#                        lower bound); E[F] is dominated by the stratum's most informative galaxies (Jensen: it is
#                        below the RMS of the Laplace widths), hence a weak bound on a heterogeneous stratum.
#            B and the teacher: RMSE against the observed VIS (ngmix, true PSFs) with the VIS measurement noise and the
#            instrument floor removed in quadrature (once), against the RMS of the Laplace widths and Van Trees.
#   latent   K1-K2 latent (32-D), the prior N(0, I): posterior precisions P_V = F_V + I (VIS), P_R = S_R + I (Rubin,
#            the partner's Sérsic marginalised, at its VIS point when latent_vispt exists). Generalised eigenvectors
#            P_V u = gamma P_R u (u^T P_R u = 1): gamma > 1 the directions VIS constrains better than Rubin (variance
#            ratio gamma), gamma < 1 the converse. In that basis Var_R(e) = sum_k (G u_k)^2, Var_V(e) = sum_k (G u_k)^2
#            / gamma_k (G the gradient of the ellipticity decoded by K2, PSF-corrected Rubin i moments; also K1's raw
#            VIS moments): the Euclid -> Rubin loss of the decoded ellipticity, direction by direction. B: its
#            latent error c_k = u_k^T P_R (z_B - z*) against the linear-Gaussian expectation of (Rubin posterior mean -
#            VIS posterior mean), its draw variance u_k^T P_R Cov_B P_R u_k against the Rubin posterior (1) and the
#            teacher's own variance against the VIS posterior (1 / gamma_k), per gamma bin; the linear prediction G dz
#            of B's ellipticity shift against the measured one (ngmix B - teacher).
# Strata: the central's own S/N (central_snr), S/N_i of the catalogue (the blend's in D2), contrast, separation, VIS
# resolution. Writes <out>/fisher_vispt.json and .md.
# Usage: python scripts/inspect/fisher_vispt.py --fisher DIR [--shapes shapes_eval_B16F.npz] [--csnr
#        central_snr_B16F.npz] [--out DIR]

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

E_IDX = (4, 5)
P6 = 12
IB = 3
GAMMA_BINS = ((0.0, 0.5), (0.5, 2.0), (2.0, 10.0), (10.0, 100.0), (100.0, np.inf))
MIN_N = 5                       # smallest stratum reported
GAP = 2.0                       # gamma above which a direction counts as "VIS-informative, not Rubin"


def fz():
    from dp2_cutouts.deblend import fisher
    return fisher


def flat(f):
    z = np.load(f)
    out = {}
    for k in z.files:
        if "__" in k:
            s, n = k.split("__", 1)
            out.setdefault(s, {})[n] = z[k]
    return out


def take(d, key, rows, nan_shape=None):
    # d[key] reordered on `rows` (d["rows"] the index), NaN where absent
    if d is None or key not in d:
        return None
    pos = {int(r): i for i, r in enumerate(d["rows"])}
    j = np.array([pos.get(int(r), -1) for r in rows])
    a = np.asarray(d[key], float)[np.maximum(j, 0)].copy()
    a[j < 0] = np.nan
    return a


def point(a):
    # mean of the draws (|e| < 1) or the point itself
    if a is None:
        return None
    a = np.asarray(a, float)
    if a.ndim == 2:
        return a
    bad = ~(np.hypot(a[..., 0], a[..., 1]) < 1)
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.where(bad[..., None], np.nan, a), axis=1)


def rms2(s):
    return np.sqrt(0.5 * (s[..., 0] ** 2 + s[..., 1] ** 2))


def q(x, p=(25, 50, 75)):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if not len(x):
        return None
    return [float(v) for v in np.percentile(np.where(np.isfinite(x), x, np.inf), p)]


def r3(x):
    if x is None:
        return "-"
    if isinstance(x, (list, tuple)):
        return "/".join(r3(v) for v in x)
    return "inf" if not np.isfinite(x) else f"{x:.3g}"


# ----------------------------------------------------------------------------- bounds
def info_e(F):
    return fz().marginal_info(F, list(E_IDX))


def crb_sigma(I):
    return fz().crb(I)[0]


def laplace(I, prior_var):
    return np.sqrt(np.diag(np.linalg.inv(I + np.diag(1.0 / prior_var))))


def van_trees(Fs, prior_var):
    Fs = np.asarray(Fs)
    if not len(Fs) or not np.all(np.isfinite(Fs)):
        return np.array([np.nan, np.nan])
    return laplace(info_e(Fs.mean(0)), prior_var)


def strata(meta, blend):
    out = [("all", np.ones(len(meta["snr_i"]), bool))]
    c = meta.get("snr_c")
    if c is not None and np.isfinite(c).any():
        out += [("S/N_c<20", c < 20), ("S/N_c 20-50", (c >= 20) & (c < 50)), ("S/N_c 50-100", (c >= 50) & (c < 100)),
                ("S/N_c>=100", c >= 100)]
    s = meta["snr_i"]
    out += [("S/N_i<20", s < 20), ("S/N_i 20-50", (s >= 20) & (s < 50)), ("S/N_i>=50", s >= 50)]
    r = meta["res"]
    out += [("R2<0.5", r < 0.5), ("R2 0.5-0.7", (r >= 0.5) & (r < 0.7)), ("R2>=0.7", r >= 0.7)]
    if blend:
        k, d = meta["con"], meta["sep"]
        out += [("contrast<0.3", k < 0.3), ("contrast 0.3-0.6", (k >= 0.3) & (k < 0.6)), ("contrast>=0.6", k >= 0.6),
                ("sep<1\"", d < 1.0), ("sep 1-1.5\"", (d >= 1.0) & (d < 1.5)), ("sep>=1.5\"", d >= 1.5)]
        if c is not None:
            out += [("S/N_c>=50 & sep<1\"", (c >= 50) & (d < 1.0)), ("S/N_c>=50 & contrast>=0.6", (c >= 50) & (k >= 0.6))]
    return out


def prior_and_floor(sets):
    # the prior on e (VIS ngmix of the selected galaxies, the VIS Fisher noise removed) and the instrument floor
    # (D1, S/N_i >= 50, R2 >= 0.5: Rubin obs vs VIS obs minus both measurement noises), as fisher_info.analyse
    ys, nv = [], []
    for P in sets.values():
        ok = np.all(np.isfinite(P["y_vis"]), 1) & np.all(np.isfinite(P["sig_vis"]), 1)
        ys.append(P["y_vis"][ok])
        nv.append(P["sig_vis"][ok])
    y, v = np.concatenate(ys), np.concatenate(nv)
    prior_var = np.maximum(np.var(y, 0) - np.mean(v ** 2, 0), 0.01) if len(y) >= 2 else np.array([0.09, 0.09])
    floor = np.zeros(2)
    P = sets.get("d1_test")
    if P is not None and P.get("y_rubin") is not None:
        m = (P["meta"]["snr_i"] >= 50) & (P["meta"]["res"] >= 0.5) & np.all(np.isfinite(P["y_rubin"]), 1) & \
            np.all(np.isfinite(P["y_vis"]), 1) & np.all(np.isfinite(P["crb_i_iso"]), 1) & \
            np.all(np.isfinite(P["sig_vis"]), 1)
        if m.sum() >= 20:
            mse = np.mean((P["y_rubin"][m] - P["y_vis"][m]) ** 2, 0)
            floor = np.sqrt(np.maximum(mse - np.mean(P["crb_i_iso"][m] ** 2 + P["sig_vis"][m] ** 2, 0), 0.0))
    return prior_var, floor


# ----------------------------------------------------------------------------- latent
def latent_galaxy(L, q, blend):
    import scipy.linalg as sl
    d = L["F_R"].shape[1]
    Id = np.eye(d)
    if blend and "F_Rp" in L:
        F = np.block([[L["F_R"][q], L["F_Rp"][q]], [L["F_Rp"][q].T, L["F_pp"][q]]])
        S_R = fz().marginal_info(F, list(range(d)))
    else:
        S_R = L["F_R"][q]
    PR = 0.5 * (S_R + S_R.T) + Id
    PV = 0.5 * (L["F_V"][q] + L["F_V"][q].T) + Id
    gam, U = sl.eigh(PV, PR)                                     # U^T PR U = I, U^T PV U = diag(gam)
    gam = np.maximum(gam, 1e-12)
    out = dict(gam=gam)
    for gk in ("G_K2", "G_K1"):
        g = np.asarray(L[gk][q], float) @ U                     # (2, d)
        out[gk] = dict(var_R=(g ** 2).sum(1), var_V=(g ** 2 / gam).sum(1), dvar=g ** 2 * (1 - 1 / gam),
                       var_prior=(np.asarray(L[gk][q], float) ** 2).sum(1), g=g)
    W = PR @ U                                                    # c = W^T z: coordinates in the u basis
    dz = L["zB_mean"][q] - L["z_star"][q]
    c = W.T @ dz
    out["c2"] = c ** 2
    out["var_B"] = np.einsum("ik,ij,jk->k", W, L["zB_cov"][q], W)
    out["var_T"] = np.einsum("ik,i,ik->k", W, np.exp(L["lv_star"][q]), W)
    # linear-Gaussian expectation of (Rubin posterior mean - VIS posterior mean), z ~ N(0, I):
    # Cov = (P_V^-1 - P_R^-1)^2 + P_R^-1 - P_R^-2 + P_V^-1 - P_V^-2
    iR, iV = np.linalg.inv(PR), np.linalg.inv(PV)
    D = iV - iR
    C = D @ D + iR - iR @ iR + iV - iV @ iV
    out["exp_c2"] = np.einsum("ik,ij,jk->k", W, C, W)
    for gk in ("G_K2", "G_K1"):
        G_ = np.asarray(L[gk][q], float)
        out[gk]["shift_exp"] = np.diag(G_ @ C @ G_.T)               # E[(e(m_R) - e(m_V))^2], linear
    out["de_lin"] = np.asarray(L["G_K2"][q], float) @ dz
    out["de_lin_gap"] = (out["G_K2"]["g"][:, gam > GAP] * c[None, gam > GAP]).sum(1)
    out["de_lin_K1"] = np.asarray(L["G_K1"][q], float) @ dz
    return out


def latent_block(L, blend, strat, dB_T):
    n = L["F_R"].shape[0]
    G = [latent_galaxy(L, q, blend) for q in range(n)]
    gam = np.stack([g["gam"] for g in G])
    rep = dict(n=int(n), partner_at=L.get("_partner", "-"),
               n_gamma_gt_2=q((gam > 2).sum(1)), n_gamma_gt_10=q((gam > 10).sum(1)),
               n_gamma_lt_0p5=q((gam < 0.5).sum(1)),
               info_gain_nats=q(0.5 * np.log(np.maximum(gam, 1)).sum(1)),
               gamma_sorted_median=np.median(np.sort(gam, 1)[:, ::-1], 0)[:8].tolist())
    # per gamma bin: B's error, draw variance, the teacher's variance against the linear-Gaussian expectations
    per = {}
    for lo, hi in GAMMA_BINS:
        m = (gam >= lo) & (gam < hi)
        if not m.any():
            continue
        c2 = np.stack([g["c2"] for g in G])[m]
        ec2 = np.stack([g["exp_c2"] for g in G])[m]
        vb = np.stack([g["var_B"] for g in G])[m]
        vt = np.stack([g["var_T"] for g in G])[m]
        gg = gam[m]
        per[f"{lo:g}-{hi:g}"] = dict(
            directions_per_galaxy=float(m.sum() / n), gamma_median=float(np.median(gg)),
            B_err2_over_expected=float(c2.sum() / ec2.sum()),
            B_draw_var_over_rubin_posterior=float(vb.mean()), B_draw_var_over_vis_posterior=float((vb * gg).mean()),
            teacher_var_over_vis_posterior=float((vt * gg).mean()),
            teacher_var_over_rubin_posterior=float(vt.mean()))
    rep["per_gamma_bin"] = per
    # decoded ellipticity: Euclid -> Rubin loss and the share carried by the gap directions (gamma > GAP)
    rep["strata"] = {}
    for lab, m in strat:
        if m.sum() < MIN_N:
            continue
        r = dict(n=int(m.sum()))
        for gk in ("G_K2", "G_K1"):
            vR = np.stack([G[i][gk]["var_R"] for i in np.flatnonzero(m)])
            vV = np.stack([G[i][gk]["var_V"] for i in np.flatnonzero(m)])
            vP = np.stack([G[i][gk]["var_prior"] for i in np.flatnonzero(m)])
            dv = [G[i][gk]["dvar"] for i in np.flatnonzero(m)]
            gm = [gam[i] > GAP for i in np.flatnonzero(m)]
            # dvar_k = (G u_k)^2 (1 - 1 / gamma_k): > 0 where VIS is the better (a loss going to Rubin), < 0 where Rubin
            # is (a gain); the gap directions gamma > GAP
            dgap = np.stack([d_[:, g_].sum(1) for d_, g_ in zip(dv, gm)])
            dpos = np.stack([np.clip(d_, 0, None).sum(1) for d_ in dv])
            dneg = np.stack([-np.clip(d_, None, 0).sum(1) for d_ in dv])
            top = np.stack([np.clip(d_, 0, None).sum(0).max() / max(np.clip(d_, 0, None).sum(), 1e-300) for d_ in dv])
            sh = np.stack([G[i][gk]["shift_exp"] for i in np.flatnonzero(m)])
            r[gk] = dict(sigma_e_prior=q(rms2(np.sqrt(vP))), sigma_e_rubin=q(rms2(np.sqrt(vR))),
                         sigma_e_vis=q(rms2(np.sqrt(vV))),
                         sigma_e_lost_gap=q(rms2(np.sqrt(np.maximum(dgap, 0)))),
                         sigma_e_lost_all=q(rms2(np.sqrt(dpos))), sigma_e_gained_rubin_only=q(rms2(np.sqrt(dneg))),
                         gap_share_of_loss=q(dgap.sum(1) / np.maximum(dpos.sum(1), 1e-300)),
                         top_direction_share_of_loss=q(top),
                         rms_sigma_e_rubin=float(np.sqrt(np.mean(vR))), rms_sigma_e_vis=float(np.sqrt(np.mean(vV))),
                         rms_sigma_e_lost_gap=float(np.sqrt(np.mean(np.maximum(dgap, 0)))),
                         rms_expected_shift_optimal=float(np.sqrt(np.mean(sh))))
        de = np.stack([G[i]["de_lin"] for i in np.flatnonzero(m)])
        dg = np.stack([G[i]["de_lin_gap"] for i in np.flatnonzero(m)])
        r["B_shift_linear_K2"] = dict(rms_total=float(np.sqrt(np.mean(de ** 2))), rms_gap=float(np.sqrt(np.mean(dg ** 2))))
        if dB_T is not None:
            meas = dB_T[m]
            ok = np.all(np.isfinite(meas), 1) & np.all(np.isfinite(de), 1)
            if ok.sum() >= MIN_N:
                from scipy.stats import spearmanr
                r["B_shift_linear_K2"]["measured_rms_ngmix_B_minus_teacher"] = float(np.sqrt(np.mean(meas[ok] ** 2)))
                r["B_shift_linear_K2"]["spearman_lin_vs_measured"] = [
                    float(spearmanr(de[ok, j], meas[ok, j])[0]) for j in (0, 1)]
                r["B_shift_linear_K2"]["slope_measured_on_lin"] = [
                    float(np.sum(de[ok, j] * meas[ok, j]) / max(np.sum(de[ok, j] ** 2), 1e-300)) for j in (0, 1)]
        rep["strata"][lab] = r
    return rep


# ----------------------------------------------------------------------------- run
def load_set(fd, name, shapes, csnr):
    fs = fd / f"sersic_{name}.npz"
    if not fs.exists():
        return None
    s = dict(np.load(fs))
    blend = s["theta"].shape[1] == 2
    fv = fd / f"vispt_{name}.npz"
    v = dict(np.load(fv)) if fv.exists() else None
    if v is not None and not np.array_equal(v["rows"], s["rows"]):
        raise RuntimeError(f"{fv}: rows differ from {fs}")
    rows = s["rows"]
    sh = (shapes or {}).get(name)
    cs = (csnr or {}).get(name)
    meta = dict(snr_i=take(sh, "snr_i", rows), res=take(sh, "resolution_vis", rows),
                snr_c=take(cs, "snr_teacher", rows))
    if meta["snr_i"] is None:
        meta["snr_i"] = take(cs, "snr_i", rows) if cs is not None else np.full(len(rows), np.nan)
    if meta["res"] is None:
        meta["res"] = np.full(len(rows), np.nan)
    if blend:
        meta["con"] = take(sh, "contrast", rows) if sh is not None and "contrast" in sh else np.full(len(rows), np.nan)
        meta["sep"] = take(sh, "sep_arcsec", rows) if sh is not None and "sep_arcsec" in sh else \
            np.full(len(rows), np.nan)
    P = dict(s=s, v=v, blend=blend, rows=rows, meta=meta,
             y_vis=point(take(sh, "vis_obs_ngmix", rows)) if sh else np.full((len(rows), 2), np.nan),
             y_rubin=point(take(sh, "rubin_obs_ngmix", rows)) if sh else None,
             dB=take(sh, "rubin_B_ngmix", rows) if sh else None,
             yT=point(take(sh, "rubin_teacher_ngmix", rows)) if sh else None)
    P["sig_vis"] = np.stack([crb_sigma(info_e(F)) for F in s["F_vis"]])
    Fi_iso = v["Fi_iso_vispt"] if v is not None else s["Fi_iso"]
    P["crb_i_iso"] = np.stack([crb_sigma(info_e(F)) for F in Fi_iso])
    return P


def bounds_block(P, prior_var, floor, strat):
    s, v = P["s"], P["v"]
    F_unk = s["F6_vispt"]
    kinds = {"unknown": F_unk}
    if P["blend"]:
        kinds["known"] = F_unk[:, :P6, :P6]
    if v is not None:
        kinds["isolated"] = v["F6_iso_vispt"]
    elif not P["blend"]:
        kinds["isolated"] = F_unk
    per = {}
    for k, Fs in kinds.items():
        I = [info_e(F) for F in Fs]
        per[k] = dict(crb=np.stack([crb_sigma(x) for x in I]), lap=np.stack([laplace(x, prior_var) for x in I]))
    # the old MLE bound (fisher_info) next to it, for the record
    per["unknown_at_MLE"] = dict(crb=np.stack([crb_sigma(info_e(F)) for F in s["F6"]]))
    y, pB, pT = P["y_vis"], point(P["dB"]), P["yT"]
    psd = np.sqrt(prior_var)
    rep = {}
    for lab, m in strat:
        if m.sum() < MIN_N:
            continue
        r = dict(n=int(m.sum()))
        for k, B_ in per.items():
            cr = rms2(B_["crb"][m])
            r[k] = dict(crb_median=q(cr), crb_over_prior_frac=float(np.mean(cr > float(rms2(psd)))))
            if "lap" in B_:
                r[k]["laplace_median"] = q(B_["lap"][m])
                r[k]["laplace_rms"] = float(np.sqrt(np.mean(B_["lap"][m] ** 2)))
                r[k]["van_trees"] = float(rms2(van_trees(kinds[k][m], prior_var)))
        for who, p in (("B", pB), ("teacher", pT)):
            if p is None:
                continue
            ok = m & np.all(np.isfinite(y), 1) & np.all(np.isfinite(p), 1) & np.all(np.isfinite(P["sig_vis"]), 1)
            if ok.sum() < MIN_N:
                continue
            mse = np.mean((p[ok] - y[ok]) ** 2, 0)
            corr = np.maximum(mse - np.mean(P["sig_vis"][ok] ** 2, 0) - floor ** 2, 0.0)
            lap_u = per["unknown"]["lap"][ok]
            r[who] = dict(n=int(ok.sum()), rmse=float(rms2(np.sqrt(mse))), rmse_corrected=float(rms2(np.sqrt(corr))),
                          vis_noise_rms=float(rms2(np.sqrt(np.mean(P["sig_vis"][ok] ** 2, 0)))),
                          over_laplace_rms_unknown=float(rms2(np.sqrt(corr)) / np.sqrt(np.mean(lap_u ** 2))),
                          over_van_trees_unknown=float(rms2(np.sqrt(corr)) / rms2(van_trees(F_unk[ok], prior_var))))
        rep[lab] = r
    return rep


def model_block(P, strat):
    v = P["v"]
    if v is None:
        return None
    k_free = 6 * P["s"]["theta"].shape[1]
    dchi = v["chi2_band_vispt"].sum(1) - v["chi2_band_mle"].sum(1)
    rep = {}
    for lab, m in strat:
        if m.sum() < MIN_N:
            continue
        r = dict(n=int(m.sum()), k_free=k_free)
        r["chi2_pix_all_vispt"] = [q(v["chi2_band_vispt"][m, b] / np.maximum(v["npix_band"][m, b], 1))[1]
                                   for b in range(6)]
        r["chi2_pix_all_mle"] = [q(v["chi2_band_mle"][m, b] / np.maximum(v["npix_band"][m, b], 1))[1]
                                 for b in range(6)]
        ns = np.maximum(v["npix_src"][m], 1)
        r["npix_src_median"] = [float(np.median(v["npix_src"][m, b])) for b in range(6)]
        r["chi2_pix_src_vispt"] = [q(np.where(v["npix_src"][m, b] > 0, v["chi2_src_vispt"][m, b] / ns[:, b], np.nan))
                                   for b in range(6)]
        med = [q(np.where(v["npix_src"][m, b] > 0, v["chi2_src_mle"][m, b] / ns[:, b], np.nan)) for b in range(6)]
        r["chi2_pix_src_mle"] = [x[1] if x else None for x in med]
        with np.errstate(invalid="ignore", divide="ignore"):
            r["residual_fraction_src"] = [q(np.where(v["chi2_src_null"][m, b] > 0, (v["chi2_src_vispt"][m, b] -
                                                                                    v["npix_src"][m, b]) /
                                                     v["chi2_src_null"][m, b], np.nan)) for b in range(6)]
        r["dchi2_vispt_minus_mle"] = q(dchi[m])
        r["dchi2_over_k_gt_3_frac"] = float(np.mean(dchi[m] / k_free > 3.0))
        rep[lab] = r
    return rep


def run(fisher_dir, shapes=None, csnr=None, out=None, sets=("d2_val", "d1_test"), min_n=5):
    global MIN_N
    MIN_N = int(min_n)
    fd = Path(fisher_dir)
    out = Path(out or fd)
    out.mkdir(parents=True, exist_ok=True)
    sh = flat(shapes) if shapes and Path(shapes).exists() else None
    cs = flat(csnr) if csnr and Path(csnr).exists() else None
    P = {n: load_set(fd, n, sh, cs) for n in sets}
    P = {n: p for n, p in P.items() if p is not None}
    prior_var, floor = prior_and_floor(P)
    rep = dict(prior_var=prior_var.tolist(), prior_sigma_rms=float(rms2(np.sqrt(prior_var))), floor=floor.tolist(),
               floor_rms=float(rms2(floor)), sets={})
    for name, p in P.items():
        st = strata(p["meta"], p["blend"])
        r = dict(n=int(len(p["rows"])), has_vispt=p["v"] is not None,
                 model=model_block(p, st), bounds=bounds_block(p, prior_var, floor, st))
        fl = fd / f"latent_vispt_{name}.npz"
        if not (p["blend"] and fl.exists()):
            fl = fd / f"latent_{name}.npz"
        if fl.exists():
            L = dict(np.load(fl))
            if not np.array_equal(L["rows"], p["rows"]):
                raise RuntimeError(f"{fl}: rows differ from the sersic file")
            L["_partner"] = ("VIS point" if "vispt" in fl.name else "Rubin MLE (degenerate)") if p["blend"] else "-"
            dBT = None
            if p["dB"] is not None and p["yT"] is not None:
                dBT = point(p["dB"]) - p["yT"]
            r["latent"] = latent_block(L, p["blend"], st, dBT)
        rep["sets"][name] = r
    # the factor quoted on 2026-12-04 (0.29 / sqrt(0.127^2 + 0.116^2) = 1.7): B's RMSE had the floor ALREADY removed
    # (rmse_corrected), the denominator added it back: the floor was counted twice
    rep["factor_1p7_note"] = ("B rmse_corrected = sqrt(MSE - sigma_VIS^2 - floor^2) has the instrument floor removed "
                              "once; dividing by sqrt(CRB^2 + floor^2) removed it a second time. The consistent "
                              "comparisons are rmse_corrected against the CRB / Laplace / Van Trees alone, or the raw "
                              "RMSE against sqrt(bound^2 + sigma_VIS^2 + floor^2); and an RMS against an RMS (the old "
                              "CRB was a median).")
    (out / "fisher_vispt.json").write_text(json.dumps(rep, indent=1, default=float))
    (out / "fisher_vispt.md").write_text(markdown(rep))
    print(f"-> {out / 'fisher_vispt.json'}", flush=True)
    return rep


def markdown(rep):
    L = ["# Fisher at the VIS point (no free Rubin fit)", "",
         f"prior sigma(e) rms {rep['prior_sigma_rms']:.3f}, instrument floor rms {rep['floor_rms']:.3f}", "",
         rep["factor_1p7_note"], ""]
    for name, r in rep["sets"].items():
        L += [f"## {name} (n = {r['n']}, vispt file: {r['has_vispt']})", ""]
        if r["model"]:
            L += ["### VIS-point model vs Rubin (median chi2 per pixel, ugrizy)", "",
                  "| stratum | n | all pix VIS pt | all pix MLE | src pix VIS pt (median) | src pix MLE | residual / signal"
                  " i (q25/50/75) | dchi2 VIS pt - MLE (q25/50/75) | frac dchi2/k > 3 |", "|---|---|---|---|---|---|---|---|---|"]
            for lab, m in r["model"].items():
                L.append(f"| {lab} | {m['n']} | {r3(m['chi2_pix_all_vispt'])} | {r3(m['chi2_pix_all_mle'])} | "
                         f"{r3([x[1] if x else None for x in m['chi2_pix_src_vispt']])} | {r3(m['chi2_pix_src_mle'])} | "
                         f"{r3(m['residual_fraction_src'][IB])} | {r3(m['dchi2_vispt_minus_mle'])} | "
                         f"{m['dchi2_over_k_gt_3_frac']:.2f} |")
            L.append("")
        L += ["### Bounds on e of the central at the VIS point (rms of e1, e2)", "",
              "| stratum | n | CRB iso | CRB known | CRB unknown | CRB unk. at MLE | frac CRB > prior | Laplace unk. "
              "(median / rms) | Van Trees unk. | B corr. | B / Laplace rms | B / VT | teacher corr. |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for lab, b in r["bounds"].items():
            g = lambda k, f: (b.get(k) or {}).get(f)  # noqa: E731
            med = lambda x: None if x is None else x[1]  # noqa: E731
            L.append(f"| {lab} | {b['n']} | {r3(med(g('isolated', 'crb_median')))} | {r3(med(g('known', 'crb_median')))}"
                     f" | {r3(med(g('unknown', 'crb_median')))} | {r3(med(g('unknown_at_MLE', 'crb_median')))} | "
                     f"{r3(g('unknown', 'crb_over_prior_frac'))} | {r3(med(g('unknown', 'laplace_median')))} / "
                     f"{r3(g('unknown', 'laplace_rms'))} | {r3(g('unknown', 'van_trees'))} | "
                     f"{r3(g('B', 'rmse_corrected'))} | {r3(g('B', 'over_laplace_rms_unknown'))} | "
                     f"{r3(g('B', 'over_van_trees_unknown'))} | {r3(g('teacher', 'rmse_corrected'))} |")
        L.append("")
        la = r.get("latent")
        if la:
            L += [f"### Latent (partner at: {la['partner_at']})", "",
                  f"directions gamma > 2 (VIS >> Rubin), q25/50/75: {r3(la['n_gamma_gt_2'])}; gamma > 10: "
                  f"{r3(la['n_gamma_gt_10'])}; gamma < 0.5 (Rubin >> VIS): {r3(la['n_gamma_lt_0p5'])}; information "
                  f"VIS beyond Rubin (nats): {r3(la['info_gain_nats'])}; median sorted gamma: "
                  f"{r3(la['gamma_sorted_median'])}", "",
                  "| gamma bin | dirs / gal | B err^2 / expected | B draw var / Rubin post. | B draw var / VIS post. | "
                  "teacher var / VIS post. | teacher var / Rubin post. |", "|---|---|---|---|---|---|---|"]
            for k, v in la["per_gamma_bin"].items():
                L.append(f"| {k} | {v['directions_per_galaxy']:.2f} | {v['B_err2_over_expected']:.2f} | "
                         f"{v['B_draw_var_over_rubin_posterior']:.2f} | {v['B_draw_var_over_vis_posterior']:.2f} | "
                         f"{v['teacher_var_over_vis_posterior']:.2f} | {v['teacher_var_over_rubin_posterior']:.2f} |")
            L += ["", "Linearised posterior widths of the decoded ellipticity (median over galaxies, rms of e1/e2); "
                  "lost = sqrt(sum of the positive terms), gained = Rubin-only directions; shifts: B's z_B - z* "
                  "through G_K2 (rms), against the expected (Rubin posterior mean - VIS posterior mean) shift of an "
                  "optimal Rubin estimator and the measured ngmix(B) - ngmix(teacher)", "",
                  "| stratum | n | K2 prior | K2 Rubin | K2 VIS | K2 lost (gap dirs) | K2 gained (Rubin-only) | gap "
                  "share | top dir share | K1 Rubin / VIS | B shift lin. (gap) | optimal shift | measured | spearman |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for lab, s in la["strata"].items():
                k2, k1, bs = s["G_K2"], s["G_K1"], s["B_shift_linear_K2"]
                L.append(f"| {lab} | {s['n']} | {r3(k2['sigma_e_prior'][1])} | {r3(k2['sigma_e_rubin'][1])} | "
                         f"{r3(k2['sigma_e_vis'][1])} | {r3(k2['sigma_e_lost_all'][1])} ({r3(k2['sigma_e_lost_gap'][1])})"
                         f" | {r3(k2['sigma_e_gained_rubin_only'][1])} | {r3(k2['gap_share_of_loss'][1])} | "
                         f"{r3(k2['top_direction_share_of_loss'][1])} | {r3(k1['sigma_e_rubin'][1])} / "
                         f"{r3(k1['sigma_e_vis'][1])} | {r3(bs['rms_total'])} ({r3(bs['rms_gap'])}) | "
                         f"{r3(k2['rms_expected_shift_optimal'])} | "
                         f"{r3(bs.get('measured_rms_ngmix_B_minus_teacher'))} | "
                         f"{r3(bs.get('spearman_lin_vs_measured'))} |")
            L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fisher", required=True, help="fisher_info output folder")
    ap.add_argument("--shapes", help="psf_eval shape file (shapes_eval_<tag>.npz)")
    ap.add_argument("--csnr", help="central_snr_<tag>.npz")
    ap.add_argument("--out")
    ap.add_argument("--sets", nargs="+", default=["d2_val", "d1_test"])
    a = ap.parse_args()
    run(a.fisher, a.shapes, a.csnr, a.out, tuple(a.sets))


if __name__ == "__main__":
    main()
