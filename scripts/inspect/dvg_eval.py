# dvg_eval.py
# Anna Preto
# AstroDeep Project
# Post-training evaluation of the Gaussian DebVAder baseline (2026-12-06, Anna; train stage dvg, deblend.runs.dvg:
# the Rubin VAE encoder trained on the real D2 blends against K2 pseudo ground truths, frozen flat8 decoder), on the
# galaxies of an ab_predict cache of the HOLDOUT (D2 holdout blends, D1 holdout isolated galaxies: read by no
# training nor choice). Two steps:
#   --measure (GPU for the decoding, CPU pool for ngmix): per galaxy, B's posterior (mu, log variance), D(mu), K
#     draws and their pixel mean decoded by its frozen decoder in the six bands, in the frame of the input; on D2 the
#     stored pseudo ground truths (pseudo_gt.py, the holdout generated for the evaluation only: --pseudo-gt TAG) in
#     the same frame; aperture fluxes (r <= 6 Rubin px around the catalogue position) of the observation (D1: the
#     true isolated galaxy; D2: the blend), the teacher K2(mu_K1) (cache), D(mu), the draws' mean image, each draw,
#     the pseudo-GT mean and draws; ngmix per band with the TRUE local PSF of the band (psf_bands_eval_<suffix>.npz;
#     k2_draws.fit_set: Gaussian model, PSF by 3 coelliptic Gaussians) on the same images (--ks / --kp draws): e1,
#     e2, T, centroid, flux and their errors; chi2 per band of the reconstruction against the observation (D1) or
#     inside the core of the blend (D2, contaminated by the neighbours: a consistency check, not a truth); the
#     blending difficulty: separation / Rubin PSF FWHM, VIS flux ratio companion / central, S/N_i, number of masked
#     VIS neighbours (connected components of the neighbour map), masked VIS flux fraction in the aperture, the
#     pseudo-GT eligibility fraction. Writes measure_<set>_<k>of<n>.npz (no pixels).
#   --analyse (CPU): the references kept apart, never mixed:
#     [independent]  D1: the true isolated Rubin galaxy (observed, noisy); D2 and D1: the Euclid VIS shapes
#                    (psf_eval shape file, --shapes: an observation with another bandpass and resolution);
#     [generated]    D2: the K2 pseudo ground truths (B compared to their mean, their spread and their distribution,
#                    never to one draw) and the teacher K2(mu_K1);
#     photometry per band (relative bias, NMAD, by S/N_i), colours (bias, NMAD, R2), sizes (sqrt T ratio), centroids
#     (rms offset), ngmix shapes per band, uncertainties (coverage 50 / 68 / 90 / 95 and PIT of the references by
#     B's draws: on D1 with the observation's noise added to the draws, the posterior predictive), the blending
#     difficulty bins of D2 with counts; e1 / e2 against the VIS reference per S/N_i bin for B (one draw, mean of
#     draws, D(mu)) and the baselines of the shape file (B-CFM, DebVAder-Real standing for A, the Rubin VAE alone,
#     the blend itself, the teacher; the pseudo-GT mean as [generated]): R2, Theil-Sen slope, bias, RMSE, dispersion
#     (NMAD of the residual), before and after calibration (psf_eval.calib_fit per model, fitted on one half of D1
#     holdout, applied to the other half and to D2), paired bootstrap intervals of the RMSE difference B - baseline
#     per bin; NoRecon in its own convention (adaptive moments of the observed VIS, --norecon: its draws from
#     shape_compare.py --predict on the cache galaxies) against the catalogue e1_vis / e2_vis, apart.
#     Writes dvg_eval.json, dvg_eval.md and figures (PNG, no pixels), W&B group dvg_eval (figures, tables, report).
# Usage: python scripts/inspect/dvg_eval.py <ML config> --cache DIR --out DIR [--sets d2_holdout d1_holdout]
#            [--pseudo-gt TAG] [--psf-suffix holdout] [--k 16] [--ks 8] [--kp 8] [--shard k/n] [--workers N]
#            [--max-n N]
#        python scripts/inspect/dvg_eval.py <ML config> --analyse --out DIR [--shapes shapes_eval_<tag>.npz]
#            [--norecon DIR]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import k2_draws as kd  # noqa: E402
import psf_benchmark as pb  # noqa: E402
import psf_eval as pe  # noqa: E402

BANDS = ("u", "g", "r", "i", "z", "y")
IB = BANDS.index("i")
COLOURS = (("u", "g"), ("g", "r"), ("r", "i"), ("i", "z"), ("z", "y"))
RADIUS = 6.0                     # Rubin aperture radius (px), as teacher_bands / k2_draws
LEVELS = (0.50, 0.68, 0.90, 0.95)
SNR_EDGES = (0, 10, 20, 50, 80, 1e9)
SEP_EDGES = (0, 1.0, 1.5, 2.0, 1e9)             # separation / Rubin i PSF FWHM
CONTRAST_EDGES = (0, 0.3, 0.6, 1.0, 1e9)         # VIS flux companion / central
NEIGH_EDGES = (0, 1, 2, 3, 1e9)                  # masked VIS neighbours (connected components)
MASKED_EDGES = (0, 0.02, 0.05, 0.10, 0.15, 1e9)  # masked VIS flux fraction in the aperture
F = kd.FIELDS
E1, E2, T_, DX, DY, FL = (F.index(k) for k in ("e1", "e2", "T", "dx", "dy", "flux"))
PALETTE = ("#2a9d5c", "#8e6bbf", "#c0617a", "#d99a1e", "#7a8c1c", "#257de0", "#f47230", "#1b9aaa", "#6b6b6b")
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


# ----------------------------------------------------------------------------- measurement
def rubin_psfs(d, suffix):
    # {(dataset, row): (kernels (6, k, k), ok (6,))} from psf_bands_eval_<suffix>.npz
    sfx = f"_{suffix}" if suffix else ""
    R = np.load(d / f"psf_bands_eval{sfx}.npz")
    bands = [str(b) for b in R["bands"]]
    order = [bands.index(b) for b in BANDS]
    kern = np.asarray(R["kernel"], np.float64)[:, order]
    ok = np.asarray(R["ok"], bool)[:, order]
    keys = zip(pe.datasets_of(R), np.asarray(R["row"]))
    return {(str(a), int(b)): (kern[i], ok[i]) for i, (a, b) in enumerate(keys)}


def aperture(n, xy, radius=RADIUS):
    yy, xx = np.mgrid[0:n, 0:n]
    return np.hypot(xx - xy[0], yy - xy[1]) <= radius


def neighbours(fill):
    from scipy import ndimage
    return int(ndimage.label(np.asarray(fill, bool))[1])


def measure(cfg, cache, dset, sp, out, psf_suffix=None, pgt=None, K=16, Ks=8, Kp=8, workers=4, max_n=None,
            chunk=32, seed=0, shard=(0, 1), psf_bench=None):
    # psf_bench: the psf_bench folder (default <deblend>/diagnostics/psf_bench) whose eval/ holds the PSF files
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.evaluate import Campaign
    tag = f"{dset}_{sp}"
    c = np.load(ac.cache_path(cache, dset, sp))
    rows_all = c["rows"].astype(np.int64)
    n_all = len(rows_all)
    sel = np.arange(n_all)
    if max_n:
        sel = sel[:int(max_n)]
    k_, n_ = shard
    sel = sel[len(sel) * k_ // n_:len(sel) * (k_ + 1) // n_]
    rows = rows_all[sel]
    note(f"{tag}: {len(rows)} galaxies (shard {k_ + 1}/{n_} of {n_all})")
    psfs = rubin_psfs(pb.out_dir(cfg, psf_bench) / "eval", psf_suffix)
    camp = Campaign(cfg, students=False)
    enc, dec, rd, dname = pe.load_dvg(cfg)
    note(f"DVG {rd} (decoder {dname})")
    pg = None
    if pgt and dset == "d2":
        from dp2_cutouts.deblend.pseudo_gt import PseudoGT
        pg = PseudoGT(cfg, pgt, sp, images=True)
        Kp = min(int(Kp), pg.N)
    Kp = Kp if pg is not None else 0
    Kpa = min(16, pg.N) if pg is not None else 0               # pseudo-GT draws for the aperture fluxes
    n_r = int(cfg["rubin"]["stamp_px"])
    B6 = len(BANDS)
    cls, key = (data.D2Batches, "x") if dset == "d2" else (data.D1Batches, "r")
    ds = cls(cfg, sp, int(chunk), False, indices=rows, fields=("blend",) if dset == "d2" else ("rubin",))
    n = len(rows)
    o = dict(rows=rows, cache_index=sel,
             F_obs=np.full((n, B6), np.nan), sF_obs=np.full((n, B6), np.nan), F_teacher=np.full((n, B6), np.nan),
             F_mu=np.full((n, B6), np.nan), F_mean=np.full((n, B6), np.nan), F_draw=np.full((n, K, B6), np.nan),
             F_pgmean=np.full((n, B6), np.nan), F_pg=np.full((n, max(Kpa, 1), B6), np.nan),
             chi2_mean=np.full((n, B6), np.nan), chi2_mu=np.full((n, B6), np.nan),
             chi2_pg_vs_mean=np.full((n, B6), np.nan),
             ng_obs=np.full((n, B6, len(F)), np.nan), ng_mu=np.full((n, B6, len(F)), np.nan),
             ng_mean=np.full((n, B6, len(F)), np.nan), ng_draw=np.full((n, Ks, B6, len(F)), np.nan),
             ng_teacher=np.full((n, B6, len(F)), np.nan), ng_pgmean=np.full((n, B6, len(F)), np.nan),
             ng_pg=np.full((n, max(Kp, 1), B6, len(F)), np.nan), psf_ok=np.zeros((n, B6), bool),
             mu=np.full((n, int(cfg["deblend"]["latent_dim"])), np.nan, np.float32),
             lv=np.full((n, int(cfg["deblend"]["latent_dim"])), np.nan, np.float32),
             n_neigh=np.full(n, -1), masked_flux_frac=np.full(n, np.nan), frac_ap=np.full(n, np.nan),
             has_pg=np.zeros(n, bool))
    for k in ("meta_snr_i", "sep_arcsec", "meta_partner_vis_mag", "meta_euclid_vis_mag", "meta_psf_sigma_i",
              "meta_resolution_i", "meta_e1_vis", "meta_e2_vis", "meta_hsm_vis_ok"):
        if k in c.files:
            o[k] = c[k][sel]
    if pg is not None:
        o["has_pg"] = np.isin(rows, pg.rows)
        i_ = np.searchsorted(pg.sorted, rows)
        i_ = np.minimum(i_, len(pg.sorted) - 1)
        o["frac_ap"] = np.where(o["has_pg"], pg.frac_ap[i_], np.nan)
    pos = 0
    t_gpu = t_cpu = 0.0
    for bi in range(len(ds)):
        t0 = time.time()
        x, _ = ds[bi]
        br = np.asarray(ds.rows(bi), int)
        J = np.arange(pos, pos + len(br))
        gi = sel[J]
        assert np.array_equal(rows_all[gi], br), "loader rows out of the cache order"
        cond = x.get(f"{key}_psf")
        if dset == "d2":
            rcx, rcy = c["meta_rc_offset_x_px"][gi], c["meta_rc_offset_y_px"][gi]
            to_in = lambda a: ac.to_rc_frame(a, rcx, rcy, axes=(-3, -2))  # noqa: E731
        else:
            to_in = lambda a: a  # noqa: E731
        mu, lv = camp.post(enc, np.asarray(x[f"{key}_in"], np.float32), cond=cond, w=x.get(f"{key}_w"))
        o["mu"][J], o["lv"][J] = mu, lv
        # the draws of psf_eval --dvg (same seeds): eps = default_rng([seed, row, 77]).standard_normal((K, d))
        eps = np.stack([np.random.default_rng([seed, int(r_), 77]).standard_normal((K, mu.shape[-1])) for r_ in br])
        zz = np.concatenate([mu[:, None], mu[:, None] + np.exp(0.5 * lv)[:, None] * eps], 1)
        im = camp.decode(dec, zz.reshape(-1, mu.shape[-1]).astype(np.float32), camp.sr,
                         None if cond is None else np.repeat(np.asarray(cond), K + 1, 0))
        im = to_in(np.asarray(im, np.float32).reshape(len(br), K + 1, n_r, n_r, B6))
        img_mu, draws = im[:, 0], im[:, 1:]
        img_mean = draws.mean(1)
        pgi = None
        if pg is not None:
            pgi = np.full((len(br), Kpa, n_r, n_r, B6), np.nan, np.float32)
            s_ = np.flatnonzero(o["has_pg"][J])
            for kk in range(Kpa):
                if len(s_):
                    pgi[s_, kk] = pg.take(br[s_], np.full(len(s_), kk))["img"] * camp.sr
            pgi = to_in(pgi)
        t_gpu += time.time() - t0
        t0 = time.time()
        r_obs = np.asarray(c["rubin_obs"][gi], np.float64)
        r_w = np.asarray(c["rubin_w"][gi], np.float64)
        teach = np.asarray(c["rubin_teacher"][gi], np.float64)
        valid = r_w > 0
        jobs, slots = [], []
        for jj, j in enumerate(J):
            g = int(gi[jj])
            xy = c["pos_t_r"][g]
            ap = aperture(n_r, xy)
            apv = ap[..., None] & valid[jj]
            sumap = lambda a: np.where(apv, np.nan_to_num(a), 0).sum((0, 1))  # noqa: E731
            o["F_obs"][j] = sumap(r_obs[jj])
            o["sF_obs"][j] = np.sqrt(np.where(apv, 1.0 / np.where(valid[jj], r_w[jj], 1.0), 0).sum((0, 1)))
            o["F_teacher"][j] = sumap(teach[jj])
            o["F_mu"][j] = sumap(img_mu[jj])
            o["F_mean"][j] = sumap(img_mean[jj])
            o["F_draw"][j] = np.stack([sumap(draws[jj, k]) for k in range(K)])
            nv = np.maximum(valid[jj].sum((0, 1)), 1)
            o["chi2_mean"][j] = np.where(valid[jj], r_w[jj] * (r_obs[jj] - img_mean[jj]) ** 2, 0).sum((0, 1)) / nv
            o["chi2_mu"][j] = np.where(valid[jj], r_w[jj] * (r_obs[jj] - img_mu[jj]) ** 2, 0).sum((0, 1)) / nv
            if dset == "d2":
                # the core of the blend only (r <= 3 px): the neighbours' light elsewhere is not B's job
                core = aperture(n_r, xy, 3.0)[..., None] & valid[jj]
                nc = np.maximum(core.sum((0, 1)), 1)
                o["chi2_mean"][j] = np.where(core, r_w[jj] * (r_obs[jj] - img_mean[jj]) ** 2, 0).sum((0, 1)) / nc
                o["chi2_mu"][j] = np.where(core, r_w[jj] * (r_obs[jj] - img_mu[jj]) ** 2, 0).sum((0, 1)) / nc
            if pgi is not None and o["has_pg"][j]:
                pm = np.nanmean(pgi[jj], 0)
                o["F_pgmean"][j] = sumap(pm)
                o["F_pg"][j, :Kpa] = np.stack([sumap(pgi[jj, k]) for k in range(Kpa)])
                o["chi2_pg_vs_mean"][j] = np.where(valid[jj], r_w[jj] * (pm - img_mean[jj]) ** 2, 0).sum((0, 1)) / nv
            # difficulty: masked VIS neighbours and their flux share inside the target's VIS aperture
            fill = np.asarray(c["vis_fill"][g], bool)
            o["n_neigh"][j] = neighbours(fill)
            vr = np.nan_to_num(np.asarray(c["vis_raw"][g], np.float64))
            ape = aperture(vr.shape[0], c["pos_t_e"][g], 2 * RADIUS)
            tot = np.clip(vr, 0, None)[ape].sum()
            o["masked_flux_frac"][j] = float(np.clip(vr, 0, None)[ape & fill].sum() / tot) if tot > 0 else np.nan
            # ngmix per band with the band's true PSF
            pk = psfs.get((f"{dset}_{sp}", int(br[jj])))
            if pk is None:
                continue
            for b in range(B6):
                if not pk[1][b] or valid[jj, ..., b].sum() < 10:
                    continue
                o["psf_ok"][j, b] = True
                ims = [r_obs[jj, ..., b], img_mu[jj, ..., b], img_mean[jj, ..., b], teach[jj, ..., b]] + \
                    [draws[jj, k, ..., b] for k in range(Ks)]
                lay = [("ng_obs", None), ("ng_mu", None), ("ng_mean", None), ("ng_teacher", None)] + \
                    [("ng_draw", k) for k in range(Ks)]
                if pgi is not None and o["has_pg"][j]:
                    ims += [np.nanmean(pgi[jj, ..., b], 0)] + [pgi[jj, k, ..., b] for k in range(Kp)]
                    lay += [("ng_pgmean", None)] + [("ng_pg", k) for k in range(Kp)]
                jobs.append(dict(imgs=np.nan_to_num(np.stack(ims)).astype(np.float32), wt=r_w[jj, ..., b],
                                 xy=c["pos_t_r"][g], psf=pk[0][b], seed=1000 * int(br[jj]) + b))
                slots.append((j, b, lay))
        for (j, b, lay), res in zip(slots, kd.pool_map(jobs, workers)):
            for (k_name, sub), row in zip(lay, res):
                if sub is None:
                    o[k_name][j, b] = row
                else:
                    o[k_name][j, sub, b] = row
        t_cpu += time.time() - t0
        pos += len(br)
        note(f"{tag}: batch {bi + 1}/{len(ds)} ({len(jobs)} ngmix sets; GPU {t_gpu:.0f} s, CPU {t_cpu:.0f} s)")
    o.update(dset=np.array(dset), split=np.array(sp), K=np.int64(K), Ks=np.int64(Ks), Kp=np.int64(Kp),
             Kpa=np.int64(Kpa), seed=np.int64(seed), dvg_run=np.array(str(rd)), dvg_decoder=np.array(dname),
             pseudo_gt=np.array(str(pgt or "")), cache=np.array(str(cache)), radius=np.float64(RADIUS),
             rubin_scale=np.asarray(camp.sr, np.float64))
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"measure_{tag}_{k_ + 1}of{n_}.npz"
    np.savez_compressed(p, **o)
    note(f"{tag}: -> {p}")
    return p


# ----------------------------------------------------------------------------- analysis helpers
def load_measures(out):
    sets = {}
    for p in sorted(out.glob("measure_*_*of*.npz")):
        tag = p.stem[len("measure_"):].rsplit("_", 1)[0]
        sets.setdefault(tag, []).append(np.load(p))
    res = {}
    for tag, zs in sets.items():
        z0 = zs[0]
        d = {}
        for k in z0.files:
            a = z0[k]
            if a.ndim == 0:
                d[k] = a.item() if a.dtype.kind != "U" else str(a)
            else:
                d[k] = np.concatenate([z_[k] for z_ in zs]) if a.ndim and k != "rubin_scale" else a
        o = np.argsort(d["cache_index"])
        for k, v in list(d.items()):
            if isinstance(v, np.ndarray) and v.ndim and len(v) == len(o) and k != "rubin_scale":
                d[k] = v[o]
        res[tag] = d
    return res


def relbias(x, ref):
    ok = np.isfinite(x) & np.isfinite(ref) & (ref > 0)
    r = (x[ok] - ref[ok]) / ref[ok]
    return dict(n=int(ok.sum()), median=med(r), nmad=nmad(r), p16=float(np.percentile(r, 16)) if len(r) else np.nan,
                p84=float(np.percentile(r, 84)) if len(r) else np.nan)


def colour(Fa, Fb):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((Fa > 0) & (Fb > 0), -2.5 * np.log10(Fa / Fb), np.nan)


def rel_stats(x, y, rng=None):
    # y (reference) against x (B): pb.relation (R2 of y = x, RMSE, slopes, bias = mean(x - y)) + dispersion
    r = pb.boot_relation(np.asarray(x, float), np.asarray(y, float), rng, n_boot=200) if rng is not None else \
        pb.relation(np.asarray(x, float), np.asarray(y, float))
    ok = np.isfinite(x) & np.isfinite(y)
    r["dispersion_nmad"] = nmad(np.asarray(x, float)[ok] - np.asarray(y, float)[ok])
    return r


def by_bins(v, edges, fn):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = np.isfinite(v) & (v >= lo) & (v < hi)
        out[lab(lo, hi)] = fn(s)
    return out


def cov(samples, ref):
    return kd.cov_samples(samples, ref)


def snr_of(d):
    return np.asarray(d.get("meta_snr_i", np.full(len(d["rows"]), np.nan)), float)


# ----------------------------------------------------------------------------- analysis: photometry, sizes, centroids
def analyse_measures(M, rng):
    res = {}
    for tag, d in M.items():
        R = {}
        dset = str(d["dset"])
        snr = snr_of(d)
        Kdr = d["F_draw"].shape[1]
        refs = [("independent: observed isolated Rubin", "F_obs", "ng_obs")] if dset == "d1" else []
        if dset == "d2" and np.any(d["has_pg"]):
            refs.append(("generated: pseudo-GT mean", "F_pgmean", "ng_pgmean"))
        refs.append(("generated: teacher K2(mu_K1)", "F_teacher", "ng_teacher"))
        if dset == "d2":
            refs.append(("observation: the blend (contaminated upper bound)", "F_obs", "ng_obs"))
        for rname, fkey, nkey in refs:
            P = {}
            for b, bn in enumerate(BANDS):
                fb = {}
                for est, fk in (("mean image", "F_mean"), ("D(mu)", "F_mu")):
                    fb[est] = dict(all=relbias(d[fk][:, b], d[fkey][:, b]),
                                   by_snr_i=by_bins(snr, SNR_EDGES, lambda s, fk=fk: relbias(d[fk][s, b],
                                                                                              d[fkey][s, b])))
                P[bn] = fb
            C = {}
            for a, b_ in COLOURS:
                ia, ib = BANDS.index(a), BANDS.index(b_)
                cm = colour(d["F_mean"][:, ia], d["F_mean"][:, ib])
                cr = colour(d[fkey][:, ia], d[fkey][:, ib])
                good = snr >= 20
                C[f"{a}-{b_}"] = dict(all=rel_stats(cm[good], cr[good]),
                                      by_snr_i=by_bins(snr, (20, 50, 100, 1e9),
                                                       lambda s, cm=cm, cr=cr: rel_stats(cm[s], cr[s])))
            S, Cn, Sh = {}, {}, {}
            for b, bn in enumerate(BANDS):
                tm, tr = d["ng_mean"][:, b, T_], d[nkey][:, b, T_]
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratio = np.sqrt(tm / tr)
                S[bn] = dict(n=int(np.isfinite(ratio).sum()), median_sqrtT_ratio=med(ratio), nmad=nmad(ratio),
                             by_snr_i=by_bins(snr, SNR_EDGES, lambda s, ratio=ratio: dict(
                                 n=int(np.isfinite(ratio[s]).sum()), median=med(ratio[s]), nmad=nmad(ratio[s]))))
                ddx = (d["ng_mean"][:, b, DX] - d[nkey][:, b, DX]) * ac.RS
                ddy = (d["ng_mean"][:, b, DY] - d[nkey][:, b, DY]) * ac.RS
                rr = np.hypot(ddx, ddy)
                Cn[bn] = dict(n=int(np.isfinite(rr).sum()), median_dx_arcsec=med(ddx), median_dy_arcsec=med(ddy),
                              rms_arcsec=float(np.sqrt(np.nanmean(rr ** 2))) if np.isfinite(rr).any() else np.nan,
                              median_r_arcsec=med(rr))
                Sh[bn] = {q: rel_stats(d["ng_mean"][:, b, j], d[nkey][:, b, j]) for q, j in (("e1", E1), ("e2", E2))}
            R[rname] = dict(flux=P, colours=C, size=S, centroid=Cn, shapes_ngmix=Sh)
        # uncertainties: coverage of the references by B's draws
        U = {}
        sF = d["sF_obs"]
        noise = rng.standard_normal(d["F_draw"].shape) * sF[:, None]
        for b, bn in enumerate(BANDS):
            u = {}
            if dset == "d1":
                u["flux: draws + obs noise vs observed (posterior predictive)"] = cov(
                    d["F_draw"][:, :, b] + noise[:, :, b], d["F_obs"][:, b])
                for q, j in (("e1", E1), ("e2", E2)):
                    # the observed shape's ngmix error added to each draw (Gaussian): a predictive check
                    se = d["ng_obs"][:, b, F.index("s" + q)]
                    dr = d["ng_draw"][:, :, b, j] + rng.standard_normal(d["ng_draw"][:, :, b, j].shape) * se[:, None]
                    u[f"{q}: draws + obs error vs observed"] = cov(dr, d["ng_obs"][:, b, j])
            if dset == "d2" and np.any(d["has_pg"]):
                u["flux: draws vs pseudo-GT mean [generated]"] = cov(d["F_draw"][:, :, b], d["F_pgmean"][:, b])
                sp_b, sp_pg = np.nanstd(d["F_draw"][:, :, b], 1), np.nanstd(d["F_pg"][:, :, b], 1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    u["flux: spread ratio B / pseudo-GT (median)"] = med(sp_b / sp_pg)
                for q, j in (("e1", E1), ("e2", E2)):
                    u[f"{q}: draws vs pseudo-GT mean [generated]"] = cov(d["ng_draw"][:, :, b, j],
                                                                         d["ng_pgmean"][:, b, j])
                    with np.errstate(invalid="ignore", divide="ignore"):
                        u[f"{q}: spread ratio B / pseudo-GT (median)"] = med(
                            np.nanstd(d["ng_draw"][:, :, b, j], 1) / np.nanstd(d["ng_pg"][:, :, b, j], 1))
            U[bn] = u
        R["uncertainties"] = U
        R["posterior"] = dict(sigma_median=med(np.exp(0.5 * d["lv"])), sigma_q=[float(v) for v in np.nanpercentile(
            np.exp(0.5 * d["lv"]), [5, 50, 95])], active_dims=int(np.sum(np.nanvar(d["mu"], 0) > 0.01)),
            chi2_median=[med(d["chi2_mean"][:, b]) for b in range(len(BANDS))],
            chi2_mu_median=[med(d["chi2_mu"][:, b]) for b in range(len(BANDS))])
        R["n"], R["draws_flux"], R["draws_ngmix"] = int(len(d["rows"])), int(Kdr), int(d["Ks"])
        if dset == "d2":
            R["difficulty"] = difficulty(d, rng)
        res[tag] = R
    return res


def difficulty_axes(d):
    sig = np.asarray(d.get("meta_psf_sigma_i", np.full(len(d["rows"]), np.nan)), float)
    fwhm = 2.3548 * sig                       # arcsec (psf_sigma_i of the catalogue, arcsec)
    with np.errstate(invalid="ignore", divide="ignore"):
        sep = np.asarray(d.get("sep_arcsec"), float) / fwhm
        contrast = 10 ** (-0.4 * (np.asarray(d.get("meta_partner_vis_mag"), float) -
                                  np.asarray(d.get("meta_euclid_vis_mag"), float)))
    return dict(sep_over_fwhm=(sep, SEP_EDGES), contrast=(contrast, CONTRAST_EDGES),
                snr_i=(snr_of(d), SNR_EDGES), n_masked_neighbours=(d["n_neigh"].astype(float), NEIGH_EDGES),
                masked_vis_flux_frac=(d["masked_flux_frac"], MASKED_EDGES),
                pseudo_gt_masked_ap_pix_frac=(d["frac_ap"], MASKED_EDGES))


def difficulty(d, rng):
    # D2 per difficulty bin, against the pseudo-GT mean [generated]: i-band flux bias, |delta e| (ngmix), chi2 of
    # the blend core, and the counts
    out = {}
    pg = np.any(d["has_pg"])
    de = np.hypot(d["ng_mean"][:, IB, E1] - d["ng_pgmean"][:, IB, E1], d["ng_mean"][:, IB, E2] -
                  d["ng_pgmean"][:, IB, E2]) if pg else np.full(len(d["rows"]), np.nan)
    for name, (v, edges) in difficulty_axes(d).items():
        out[name] = by_bins(v, edges, lambda s: dict(
            n=int(s.sum()), flux_i_bias_vs_pg=relbias(d["F_mean"][s, IB], d["F_pgmean"][s, IB])["median"] if pg
            else np.nan, abs_de_i_vs_pg_median=med(de[s]), chi2_core_i_median=med(d["chi2_mean"][s, IB]),
            flux_i_frac_of_blend=med(d["F_mean"][s, IB] / np.where(d["F_obs"][s, IB] > 0, d["F_obs"][s, IB],
                                                                   np.nan))))
    return out


# ----------------------------------------------------------------------------- analysis: e1 / e2 against VIS
SHAPE_MODELS = (("B (DVG) one draw", "rubin_DVG", "one"), ("B (DVG) mean of draws", "rubin_DVG", "mean"),
                ("B (DVG) D(mu)", "rubin_DVGmu", "point"), ("B-CFM", "rubin_B", "mean"),
                ("DebVAder-Real", "rubin_A", "mean"), ("Rubin VAE alone", "rubin_RV", "mean"),
                ("blend (no deblending)", "rubin_obs", "point"), ("teacher K2(mu_K1) [generated]", "rubin_teacher",
                                                                 "point"),
                ("pseudo-GT mean [generated]", "rubin_PG", "mean"))


def est_of(S, kind, mode, est):
    k = f"{kind}_{est}"
    if k not in S:
        return None
    a = np.asarray(S[k], float)
    if a.ndim == 2:
        return a
    if mode == "one":
        return np.where(np.hypot(a[:, 0, 0], a[:, 0, 1])[:, None] < 1, a[:, 0], np.nan)
    return pe.point(a)


def shapes_report(shapes_file, rng, est="ngmix"):
    z = np.load(shapes_file)
    sh = {}
    for k in z.files:
        if "__" in k:
            s, n_ = k.split("__", 1)
            sh.setdefault(s, {})[n_] = z[k]
    d1 = next((v for k, v in sh.items() if k.startswith("d1_")), None)
    d2 = next((v for k, v in sh.items() if k.startswith("d2_")), None)
    out = dict(sets=sorted(sh), estimator=est)
    if d2 is None:
        return out
    half = None
    if d1 is not None:
        n1 = len(d1["snr_i"])
        half = np.random.default_rng(1).permutation(n1) < n1 // 2       # psf_eval's half (seed + 1)
    for side, S, ref_name in (("D2", d2, "vis_obs"), ("D1", d1, "vis_obs"), ("D1 vs Rubin", d1, "rubin_obs")):
        if S is None:
            continue
        ref = pe.point(S[f"{ref_name}_{est}"])
        snr, res_ = S["snr_i"], S["resolution_vis"]
        T = {}
        for label, kind, mode in SHAPE_MODELS:
            if side.startswith("D1") and ("generated" in label and "teacher" not in label):
                continue
            x = est_of(S, kind, mode, est)
            if x is None or (side == "D1 vs Rubin" and kind == "rubin_obs"):
                continue
            ent = {}
            for cal in ("uncalibrated", "calibrated"):
                xx = x
                sel = np.ones(len(x), bool)
                if cal == "calibrated":
                    if d1 is None:
                        continue
                    x1 = est_of(d1, kind, mode, est)
                    if x1 is None:
                        continue
                    fit = pe.calib_fit(x1[half], pe.point(d1[f"vis_obs_{est}"])[half] if ref_name == "vis_obs" else
                                       pe.point(d1[f"rubin_obs_{est}"])[half], d1["snr_i"][half],
                                       d1["resolution_vis"][half])
                    xx = pe.calib_apply(x, snr, res_, fit)
                    if side.startswith("D1"):
                        sel = ~half                                      # the other half only
                ent[cal] = {q: dict(all=rel_stats(xx[sel, j], ref[sel, j], rng),
                                    by_snr_i=by_bins(np.where(sel, snr, np.nan), SNR_EDGES,
                                                     lambda s, j=j, xx=xx: rel_stats(xx[s, j], ref[s, j])))
                            for j, q in enumerate(("e1", "e2"))}
            T[label] = ent
        # paired bootstrap of the RMSE difference B (mean of draws) - baseline, per S/N_i bin, uncalibrated
        xb = est_of(S, "rubin_DVG", "mean", est)
        P = {}
        if xb is not None:
            for label, kind, mode in SHAPE_MODELS[3:]:
                xo = est_of(S, kind, mode, est)
                if xo is None or (side == "D1 vs Rubin" and kind == "rubin_obs"):
                    continue
                P[label] = by_bins(snr, SNR_EDGES, lambda s, xo=xo: paired_rmse(xb[s], xo[s], ref[s], rng))
        out[side] = dict(reference=ref_name, models=T, paired_rmse_B_minus=P)
    return out


def paired_rmse(xa, xb, ref, rng, n_boot=500):
    ok = np.all(np.isfinite(xa), 1) & np.all(np.isfinite(xb), 1) & np.all(np.isfinite(ref), 1)
    r = dict(n=int(ok.sum()))
    if r["n"] < 20:
        return r
    ea = np.sum((xa[ok] - ref[ok]) ** 2, 1)
    eb = np.sum((xb[ok] - ref[ok]) ** 2, 1)
    i = rng.integers(0, len(ea), (n_boot, len(ea)))
    dlt = np.sqrt(ea[i].mean(1) / 2) - np.sqrt(eb[i].mean(1) / 2)
    r.update(diff=float(np.sqrt(ea.mean() / 2) - np.sqrt(eb.mean() / 2)),
             ci95=[float(v) for v in np.percentile(dlt, [2.5, 97.5])])
    return r


def norecon_report(norecon_dir, M, rng):
    # NoRecon in its own convention: its (e1, e2) draws against the catalogue adaptive moments of the observed VIS
    out = {}
    for tag, d in M.items():
        p = Path(norecon_dir) / f"norecon_{tag}.npz"
        if not p.exists() or "meta_e1_vis" not in d:
            continue
        z = np.load(p)
        rows = z["rows"].astype(np.int64)
        pos_ = {int(r): i for i, r in enumerate(rows)}
        ii = np.array([pos_.get(int(r), -1) for r in d["rows"]])
        e = np.full((len(ii), 2), np.nan)
        ok = ii >= 0
        e[ok] = np.nanmean(np.asarray(z["e"], float)[ii[ok]], 1)
        ref = np.stack([d["meta_e1_vis"], d["meta_e2_vis"]], 1).astype(float)
        if "meta_hsm_vis_ok" in d:
            ref[~d["meta_hsm_vis_ok"].astype(bool)] = np.nan
        snr = snr_of(d)
        out[tag] = {q: dict(all=rel_stats(e[:, j], ref[:, j], rng), by_snr_i=by_bins(
            snr, SNR_EDGES, lambda s, j=j: rel_stats(e[s, j], ref[s, j]))) for j, q in enumerate(("e1", "e2"))}
    return out


# ----------------------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_shapes(rep, d, side="D2"):
    plt = _plt()
    S = rep.get(side)
    pngs = []
    if not S:
        return pngs
    bins = [lab(a, b) for a, b in zip(SNR_EDGES[:-1], SNR_EDGES[1:])]
    for cal in ("uncalibrated", "calibrated"):
        fig, ax = plt.subplots(2, 5, figsize=(17, 6.4), sharex=True)
        for mi, (label, ent) in enumerate(S["models"].items()):
            if cal not in ent:
                continue
            for r, q in enumerate(("e1", "e2")):
                bb = ent[cal][q]["by_snr_i"]
                for cidx, (mk, nm) in enumerate((("R2", "R²"), ("slope_theil_sen", "slope (Theil-Sen)"),
                                                 ("bias", "bias  mean(B − ref)"), ("rmse", "RMSE"),
                                                 ("dispersion_nmad", "dispersion (NMAD)"))):
                    y = [bb[b].get(mk, np.nan) for b in bins]
                    ax[r, cidx].plot(range(len(bins)), y, "-o", ms=3, lw=1.5, color=PALETTE[mi % len(PALETTE)],
                                     label=label if (r == 0 and cidx == 0) else None,
                                     ls="--" if "generated" in label else "-")
                    ax[r, cidx].set_title(f"{q}: {nm}", fontsize=9)
                    ax[r, cidx].grid(alpha=0.25, lw=0.5)
        for a in ax[-1]:
            a.set_xticks(range(len(bins)))
            a.set_xticklabels(bins, fontsize=7)
            a.set_xlabel("S/N_i", fontsize=8)
        fig.legend(loc="lower center", ncol=5, fontsize=7, frameon=False)
        fig.suptitle(f"{side}: ngmix shapes against {S['reference']} ({cal}; calibration fitted on one half of D1)",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0.07, 1, 0.96))
        p = d / f"shapes_vs_snr_{side.replace(' ', '_')}_{cal}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        pngs.append(p)
    return pngs


def fig_scatter(shapes_file, d, est="ngmix"):
    # B (mean of draws) against the VIS reference per S/N_i bin, D2
    plt = _plt()
    z = np.load(shapes_file)
    k2 = next((k.split("__")[0] for k in z.files if k.startswith("d2_") and "__" in k), None)
    if k2 is None or f"{k2}__rubin_DVG_{est}" not in z.files:
        return []
    x = pe.point(z[f"{k2}__rubin_DVG_{est}"])
    y = pe.point(z[f"{k2}__vis_obs_{est}"])
    snr = z[f"{k2}__snr_i"]
    bins = list(zip(SNR_EDGES[:-1], SNR_EDGES[1:]))
    fig, ax = plt.subplots(2, len(bins), figsize=(3 * len(bins), 6), sharex=True, sharey=True)
    for c_, (lo, hi) in enumerate(bins):
        s = (snr >= lo) & (snr < hi)
        for r, q in enumerate(("e1", "e2")):
            ok = s & np.isfinite(x[:, r]) & np.isfinite(y[:, r])
            ax[r, c_].scatter(y[ok, r], x[ok, r], s=3, alpha=0.4, color=PALETTE[0], lw=0)
            ax[r, c_].plot([-1, 1], [-1, 1], color="#888888", lw=0.8)
            st = pb.relation(x[ok, r], y[ok, r])
            ax[r, c_].set_title(f"{q} S/N {lab(lo, hi)}  n {st.get('n', 0)}\nR² {st.get('R2', np.nan):.2f} "
                                f"slope {st.get('slope_theil_sen', np.nan):.2f}", fontsize=8)
            ax[r, c_].set_xlim(-1, 1)
            ax[r, c_].set_ylim(-1, 1)
            if c_ == 0:
                ax[r, c_].set_ylabel(f"B (DVG) {q}, mean of draws", fontsize=8)
            if r == 1:
                ax[r, c_].set_xlabel(f"VIS observed {q}", fontsize=8)
    fig.suptitle("D2: B (Gaussian DebVAder) against the Euclid VIS shape (ngmix, true PSFs; uncalibrated)", fontsize=10)
    fig.tight_layout()
    p = d / "dvg_vs_vis_scatter.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return [p]


def fig_photometry(res, d):
    plt = _plt()
    pngs = []
    for tag, R in res.items():
        refs = [k for k in R if k.startswith(("independent", "generated", "observation"))]
        if not refs:
            continue
        fig, ax = plt.subplots(2, len(refs), figsize=(4.6 * len(refs), 6.2), squeeze=False)
        bins = [lab(a, b) for a, b in zip(SNR_EDGES[:-1], SNR_EDGES[1:])]
        for c_, rn in enumerate(refs):
            for bi_, bn in enumerate(BANDS):
                bb = R[rn]["flux"][bn]["mean image"]["by_snr_i"]
                ax[0, c_].plot(range(len(bins)), [bb[b]["median"] for b in bins], "-o", ms=3, lw=1.5,
                               color=PALETTE[bi_], label=bn)
                ax[1, c_].plot(range(len(bins)), [bb[b]["nmad"] for b in bins], "-o", ms=3, lw=1.5,
                               color=PALETTE[bi_])
            ax[0, c_].axhline(0, color="#888888", lw=0.8)
            ax[0, c_].set_title(f"{tag}: vs {rn}", fontsize=8)
            ax[0, c_].set_ylabel("median (F_B − F_ref) / F_ref", fontsize=8)
            ax[1, c_].set_ylabel("NMAD", fontsize=8)
            for a in ax[:, c_]:
                a.set_xticks(range(len(bins)))
                a.set_xticklabels(bins, fontsize=7)
                a.grid(alpha=0.25, lw=0.5)
            ax[1, c_].set_xlabel("S/N_i", fontsize=8)
        ax[0, 0].legend(fontsize=7, ncol=3, frameon=False)
        fig.tight_layout()
        p = d / f"photometry_{tag}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        pngs.append(p)
    return pngs


def fig_coverage(res, d):
    plt = _plt()
    rows = []
    for tag, R in res.items():
        for bn in ("r", "i"):
            for name, v in R["uncertainties"][bn].items():
                if isinstance(v, dict) and "cov68" in v:
                    rows.append((f"{tag} {bn}: {name}", [v.get(f"cov{int(round(100 * l_))}") for l_ in LEVELS]))
    if not rows:
        return []
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(rows) + 1.5))
    for i, (name, cv) in enumerate(rows):
        for l_, c_ in zip(LEVELS, cv):
            if c_ is not None:
                ax.plot(c_ - l_, i, "o", ms=4, color=PALETTE[LEVELS.index(l_)],
                        label=f"{int(100 * l_)} %" if i == 0 else None)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=6)
    ax.set_xlabel("coverage − nominal (negative: B's draws too narrow)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, title="interval", title_fontsize=7)
    fig.tight_layout()
    p = d / "coverage.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return [p]


def fig_difficulty(res, d):
    plt = _plt()
    D = next((R["difficulty"] for R in res.values() if "difficulty" in R), None)
    if not D:
        return []
    axes = list(D)
    fig, ax = plt.subplots(3, len(axes), figsize=(3.2 * len(axes), 7.5), squeeze=False)
    for c_, name in enumerate(axes):
        bins = list(D[name])
        for r, (mk, nm) in enumerate((("abs_de_i_vs_pg_median", "median |Δe| i vs pseudo-GT [gen.]"),
                                      ("flux_i_bias_vs_pg", "flux i bias vs pseudo-GT [gen.]"),
                                      ("chi2_core_i_median", "χ² core of the blend, i"))):
            y = [D[name][b].get(mk, np.nan) for b in bins]
            ax[r, c_].bar(range(len(bins)), y, color=PALETTE[r], width=0.7)
            ax[r, c_].set_xticks(range(len(bins)))
            ax[r, c_].set_xticklabels([f"{b}\nn {D[name][b]['n']}" for b in bins], fontsize=6)
            if c_ == 0:
                ax[r, c_].set_ylabel(nm, fontsize=7)
        ax[0, c_].set_title(name, fontsize=8)
    fig.tight_layout()
    p = d / "difficulty.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return [p]


# ----------------------------------------------------------------------------- report
def f2(v, fm="{:+.3f}"):
    return fm.format(v) if isinstance(v, (int, float)) and np.isfinite(v) else "–"


def markdown(res):
    L = ["# Gaussian DebVAder (B) — post-training evaluation", "",
         "References are kept apart: **[independent]** observations (true isolated Rubin galaxy on D1, Euclid VIS "
         "shapes) and **[generated]** references (K2 pseudo ground truths, the teacher K2(μ_K1)). Coverage against "
         "the pseudo-GT does not prove calibration against the true central.", ""]
    S = res.get("shapes") or {}
    for side in ("D2", "D1", "D1 vs Rubin"):
        if side not in S:
            continue
        L += [f"## e1 / e2 — {side} against {S[side]['reference']} (ngmix, true PSFs)", "",
              "| model | cal | e1 R² | e1 slope | e1 bias | e1 RMSE | e2 R² | e2 slope | e2 bias | e2 RMSE |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for label, ent in S[side]["models"].items():
            for cal, v in ent.items():
                a1, a2 = v["e1"]["all"], v["e2"]["all"]
                L.append(f"| {label} | {cal} | " + " | ".join(
                    f2(a.get(k), "{:+.2f}" if k in ("R2", "slope_theil_sen") else "{:+.3f}")
                    for a in (a1, a2) for k in ("R2", "slope_theil_sen", "bias", "rmse")) + " |")
        L += ["", "Per S/N_i bin (uncalibrated, e1 R² / e2 R²):", "",
              "| model | " + " | ".join(lab(a, b) for a, b in zip(SNR_EDGES[:-1], SNR_EDGES[1:])) + " |",
              "|---|" + "---|" * (len(SNR_EDGES) - 1)]
        for label, ent in S[side]["models"].items():
            if "uncalibrated" not in ent:
                continue
            u = ent["uncalibrated"]
            L.append(f"| {label} | " + " | ".join(
                f"{f2(u['e1']['by_snr_i'][b].get('R2'), '{:+.2f}')} / {f2(u['e2']['by_snr_i'][b].get('R2'), '{:+.2f}')}"
                f" (n {u['e1']['by_snr_i'][b].get('n', 0)})" for b in u["e1"]["by_snr_i"]) + " |")
        P = S[side].get("paired_rmse_B_minus") or {}
        if P:
            L += ["", "RMSE(B mean of draws) − RMSE(baseline), paired bootstrap 95 % (negative: B better):", "",
                  "| baseline | " + " | ".join(lab(a, b) for a, b in zip(SNR_EDGES[:-1], SNR_EDGES[1:])) + " |",
                  "|---|" + "---|" * (len(SNR_EDGES) - 1)]
            for label, bb in P.items():
                L.append(f"| {label} | " + " | ".join(
                    (f"{v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" if "diff" in v else "–")
                    for v in bb.values()) + " |")
        L.append("")
    for tag, R in (res.get("measures") or {}).items():
        L += [f"## {tag}: photometry, sizes, centroids (n {R['n']})", ""]
        for rn in [k for k in R if k.startswith(("independent", "generated", "observation"))]:
            v = R[rn]
            L += [f"### vs {rn}", "", "| band | flux bias (median) | flux NMAD | sqrt(T) ratio | centroid rms ["
                  "\"] | e1 R² | e2 R² |", "|---|---|---|---|---|---|---|"]
            for bn in BANDS:
                fb = v["flux"][bn]["mean image"]["all"]
                L.append(f"| {bn} | {f2(fb['median'])} | {f2(fb['nmad'], '{:.3f}')} | "
                         f"{f2(v['size'][bn]['median_sqrtT_ratio'], '{:.3f}')} | "
                         f"{f2(v['centroid'][bn]['rms_arcsec'], '{:.3f}')} | "
                         f"{f2(v['shapes_ngmix'][bn]['e1'].get('R2'), '{:+.2f}')} | "
                         f"{f2(v['shapes_ngmix'][bn]['e2'].get('R2'), '{:+.2f}')} |")
            L += ["", "| colour | bias | NMAD | R² |", "|---|---|---|---|"]
            for cn, cv in v["colours"].items():
                a = cv["all"]
                L.append(f"| {cn} | {f2(a.get('bias'))} | {f2(a.get('dispersion_nmad'), '{:.3f}')} | "
                         f"{f2(a.get('R2'), '{:+.2f}')} |")
            L.append("")
        L += ["### Uncertainties (coverage 50 / 68 / 90 / 95 %)", ""]
        for bn in ("g", "r", "i", "z"):
            for name, cv in R["uncertainties"][bn].items():
                if isinstance(cv, dict):
                    L.append(f"* {bn} {name}: n {cv.get('n')}, " + ", ".join(
                        f2(cv.get(f"cov{int(round(100 * l_))}"), "{:.2f}") for l_ in LEVELS) +
                        f", PIT median {f2(cv.get('pit_median'), '{:.2f}')}")
                else:
                    L.append(f"* {bn} {name}: {f2(cv, '{:.2f}')}")
        p_ = R["posterior"]
        L += ["", f"Posterior: σ median {f2(p_['sigma_median'], '{:.3f}')}, q5/50/95 "
              f"{', '.join(f2(v, '{:.3f}') for v in p_['sigma_q'])}, active dimensions {p_['active_dims']}; "
              f"χ² median per band (mean image) {', '.join(f2(v, '{:.2f}') for v in p_['chi2_median'])}", ""]
        if "difficulty" in R:
            L += ["### Blending difficulty (D2, against the pseudo-GT mean [generated])", ""]
            for name, bb in R["difficulty"].items():
                L.append(f"* {name}: " + "; ".join(
                    f"{b}: n {v['n']}, |Δe| {f2(v['abs_de_i_vs_pg_median'], '{:.3f}')}, flux "
                    f"{f2(v['flux_i_bias_vs_pg'])}, χ² {f2(v['chi2_core_i_median'], '{:.2f}')}"
                    for b, v in bb.items()))
            L.append("")
    if res.get("norecon"):
        L += ["## NoRecon (its own convention: adaptive moments of the observed VIS, catalogue e1_vis / e2_vis)", ""]
        for tag, v in res["norecon"].items():
            L.append(f"* {tag}: e1 R² {f2(v['e1']['all'].get('R2'), '{:+.2f}')}, e2 R² "
                     f"{f2(v['e2']['all'].get('R2'), '{:+.2f}')} (n {v['e1']['all'].get('n')})")
    return "\n".join(L) + "\n"


def to_wandb(res, d, pngs):
    from dp2_cutouts.deblend import tracking
    if not tracking.enabled():
        return
    wandb = tracking._import_wandb()
    if wandb is None:
        return
    os.environ.setdefault("WANDB_MODE", "offline")
    try:
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"),
                         entity=os.environ.get("WANDB_ENTITY") or None, group="dvg_eval", job_type="evaluation",
                         name=f"dvg_eval_{d.name}", dir=os.environ.get("WANDB_DIR") or None)
        log = {f"figures/{p.stem}": wandb.Image(str(p)) for p in pngs}
        S = res.get("shapes") or {}
        rows = []
        for side, v in S.items():
            if not isinstance(v, dict) or "models" not in v:
                continue
            for label, ent in v["models"].items():
                for cal, e in ent.items():
                    for q in ("e1", "e2"):
                        for b, st in e[q]["by_snr_i"].items():
                            rows.append([side, label, cal, q, b, st.get("n"), st.get("R2"), st.get("slope_theil_sen"),
                                         st.get("bias"), st.get("rmse"), st.get("dispersion_nmad")])
        if rows:
            log["tables/shapes_by_snr"] = wandb.Table(columns=["set", "model", "calibration", "component", "snr_i",
                                                               "n", "R2", "slope", "bias", "rmse", "dispersion"],
                                                      data=rows)
        rows = []
        for tag, R in (res.get("measures") or {}).items():
            for rn in [k for k in R if k.startswith(("independent", "generated", "observation"))]:
                for bn in BANDS:
                    fb = R[rn]["flux"][bn]["mean image"]["all"]
                    rows.append([tag, rn, bn, fb["n"], fb["median"], fb["nmad"],
                                 R[rn]["size"][bn]["median_sqrtT_ratio"], R[rn]["centroid"][bn]["rms_arcsec"]])
        if rows:
            log["tables/photometry"] = wandb.Table(columns=["set", "reference", "band", "n", "flux_bias", "flux_nmad",
                                                            "sqrtT_ratio", "centroid_rms_arcsec"], data=rows)
        run.log(log)
        art = wandb.Artifact("dvg_eval_report", type="report")
        for f in ("dvg_eval.json", "dvg_eval.md"):
            art.add_file(str(d / f))
        run.log_artifact(art)
        run.finish()
        print(f"[wandb] dvg_eval logged ({len(pngs)} figures)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[wandb] dvg_eval not logged: {e}", flush=True)


def analyse(out, shapes=None, norecon=None, seed=0):
    rng = np.random.default_rng(seed)
    M = load_measures(out)
    res = dict(measures=analyse_measures(M, rng) if M else {})
    pngs = []
    if shapes:
        res["shapes"] = shapes_report(shapes, rng)
        res["shapes_file"] = str(shapes)
        for side in ("D2", "D1", "D1 vs Rubin"):
            pngs += fig_shapes(res["shapes"], out, side)
        pngs += fig_scatter(shapes, out)
    if norecon and M:
        res["norecon"] = norecon_report(norecon, M, rng)
    if res["measures"]:
        pngs += fig_photometry(res["measures"], out) + fig_coverage(res["measures"], out) + \
            fig_difficulty(res["measures"], out)
    (out / "dvg_eval.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "dvg_eval.md").write_text(markdown(res), encoding="utf8")
    note(f"-> {out / 'dvg_eval.md'} ({len(pngs)} figures)")
    to_wandb(res, out, pngs)
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=["d2_holdout", "d1_holdout"])
    ap.add_argument("--pseudo-gt")
    ap.add_argument("--psf-suffix", default="holdout")
    ap.add_argument("--psf-bench", help="psf_bench folder (default <deblend>/diagnostics/psf_bench)")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--ks", type=int, default=8)
    ap.add_argument("--kp", type=int, default=8)
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--max-n", type=int)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--shapes", help="psf_eval shape file (shapes_eval_<tag>.npz) with rubin_DVG and the baselines")
    ap.add_argument("--norecon", help="folder of NoRecon's draws (norecon_<set>.npz, shape_compare.py --predict)")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    out = Path(a.out)
    if a.analyse:
        analyse(out, a.shapes, a.norecon)
        return
    if not a.cache:
        raise SystemExit("--cache is required for the measurement")
    cfg = MLConfig.load(a.config, a.set)
    k, n = (int(v) for v in a.shard.split("/"))
    w = int(a.workers or os.environ.get("SLURM_CPUS_PER_TASK") or 4)
    for s in a.sets:
        dset, sp = s.split("_", 1)
        if ac.cache_path(a.cache, dset, sp).exists():
            measure(cfg, a.cache, dset, sp, out, a.psf_suffix, a.pseudo_gt, a.k, a.ks, a.kp, w, a.max_n, a.chunk,
                    shard=(k - 1, n), psf_bench=a.psf_bench)
        else:
            note(f"no cache for {s}: skipped")


if __name__ == "__main__":
    main()
