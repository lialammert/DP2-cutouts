# subpixel_check.py
# Anna Preto
# AstroDeep Project
# Origin of K2's 0.06" centroid offset and its correction (2026-12-06, Anna). Hypothesis: the D1 Rubin stamp is cut at
# the integer pixel nearest the Rubin catalogue position, so the galaxy lies rubin_subpixel_dx / dy (uniform in
# [-0.5, 0.5) px) from the centre; K2 reads only the VIS stamp (its own grid), cannot know that sub-pixel position and
# draws the galaxy at a mean place: rms 1/sqrt(12) px = 0.058" per axis. Nothing is retrained.
#   D1 (the 3 000 galaxies of k2_draws: the ab_predict cache, D1 test; the same K1 input and eps as k2_draws clean)
#     ngmix (true PSF, every band) on the observation, K2(mu), K draws, each translated (pseudo_gt.fourier_shift) to
#     "rubin": the Rubin position (rubin_subpixel_dx / dy, D1 only) or "euclid": the Euclid position in the Rubin grid
#     (+ the astrometric offset: pseudo_gt.subpixel_shift "rubin", what D2 gets). The first run (2026-12-06) also had
#     "frame" (K2 copies the VIS position): it is "rubin" + 0.25 px (constant VIS half-pixel), dropped on D1; the
#     Rubin VAE (flat8): amortised reconstruction of the observation, MAP with and without the prior (the decoder's
#     own reach), MAP of the corrected K2(mu) (what Option R would store); the shift that best matches K2(mu) to the
#     observation (grid search, free amplitude, i band) as a measurement independent of ngmix; chi2 per pixel (stamp,
#     6 px aperture), the normalised core residual, aperture fluxes.
#   D2 (D2 val targets with a partner >= --min-sep arcsec away) the shift that best matches K2(mu), moved into the
#     blend's frame by the integer rc_offset only, to the real Rubin blend (bands g r i z, free amplitudes, 3 px
#     aperture on the central), against the shifts the models predict: the correction checked in the true blend grid.
# --analyse: regressions of the centroid offsets (obs - model, both axes, cross terms, the VIS sub-pixel term and the
# astrometric offset as extra regressors) by band and S/N, before / after, chi2 fraction explained, fluxes, shapes,
# sizes, coverage; the Rubin VAE; the D2 check; figures, md, json; W&B (group subpixel_check: figures, tables,
# report, image panels with DP2_WANDB_IMAGES).
# Writes <deblend>/diagnostics/subpixel/meas_<d1|d2>_<k>of<n>.npz (measurements only), panels/ (pixels: stay on Jean
# Zay), subpixel.json / .md / *.png.
# Usage: python scripts/inspect/subpixel_check.py <cfg> --cache DIR --part d1|d2 [--shard K/N] [--draws 8]
#            [--map-steps 300] [--n-d2 3000] [--min-sep 1.5] [--workers N] [--max-n N]
#        python scripts/inspect/subpixel_check.py <cfg> --analyse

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
import teacher_bands as tb  # noqa: E402

BANDS = kd.BANDS
IB = kd.IB
NF, DX, DY, E1, E2, T_, SDX, SDY, SE1 = kd.NF, kd.DX, kd.DY, kd.E1, kd.E2, kd.T_, kd.SDX, kd.SDY, kd.SE1
MODELS = ("before", "rubin", "euclid")          # D1: rubin = the Rubin position, euclid = + the astrometric offset
MODELS_D2 = ("before", "rubin", "frame")       # D2: the pseudo_gt.subpixel_shift modes
RV_KINDS = ("rv_amort", "rv_map", "rv_map_noprior", "rv_k2rubin", "rv_k2euclid")
SNR_B = (0, 10, 30, 100, 1e9)
RADIUS = kd.RADIUS
T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def out_dir(cfg, out=None):
    from dp2_cutouts.deblend import data
    d = Path(out or data.deblend_dir(cfg) / "diagnostics" / "subpixel")
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------- best shift (grid search)
def best_shift(model, obs, w, centre, radius, grid=((-1.5, 1.5, 0.25), (-0.25, 0.25, 0.05))):
    # model, obs, w (B, n, n, C); centre (B, 2) (x, y). For every example the translation s of the model (pseudo_gt
    # fourier_shift) minimising sum_C sum_aperture w (obs - a_C model_s)^2 with a free amplitude a_C per band (least
    # squares), coarse then fine grid around the coarse best -> (s (B, 2), chi2 at s, chi2 at 0) chi2 per valid pixel.
    from dp2_cutouts.deblend.pseudo_gt import fourier_shift
    B, n, _, C = model.shape
    yy, xx = np.indices((n, n))
    ap = (np.hypot(xx[None] - centre[:, 0, None, None], yy[None] - centre[:, 1, None, None]) <= radius)[..., None]
    wa = np.where(ap, w, 0.0).astype(np.float64)
    npix = np.maximum((wa > 0).sum((1, 2, 3)), 1)

    def chi2_of(sx, sy):
        # sx, sy (B, S) -> (B, S)
        S = sx.shape[1]
        m = fourier_shift(np.repeat(model, S, axis=0), sx.ravel(), sy.ravel()).reshape(B, S, n, n, C)
        num = np.einsum("bxyc,bsxyc->bsc", wa * obs, m)
        den = np.einsum("bxyc,bsxyc->bsc", wa, m * m)
        a = np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)
        r = obs[:, None] - a[:, :, None, None, :] * m
        return np.einsum("bxyc,bsxyc->bs", wa, r * r) / npix[:, None]

    c0 = np.zeros((B, 2))
    for lo, hi, st in grid:
        g = np.arange(lo, hi + 1e-9, st)
        gx, gy = np.meshgrid(g, g)
        sx, sy = c0[:, :1] + gx.ravel()[None], c0[:, 1:] + gy.ravel()[None]
        ch = chi2_of(sx, sy)
        k = np.argmin(ch, axis=1)
        c0 = np.stack([sx[np.arange(B), k], sy[np.arange(B), k]], 1)
    return c0, chi2_of(c0[:, :1], c0[:, 1:])[:, 0], chi2_of(np.zeros((B, 1)), np.zeros((B, 1)))[:, 0]


def chi2_ap(a, ref, w, centre, radius):
    # (B, C) chi2 per valid pixel within `radius` of centre
    n = a.shape[1]
    yy, xx = np.indices((n, n))
    ap = (np.hypot(xx[None] - centre[:, 0, None, None], yy[None] - centre[:, 1, None, None]) <= radius)[..., None]
    ok = (w > 0) & ap
    return np.where(ok, w * (a - ref) ** 2, 0.0).sum((1, 2)) / np.maximum(ok.sum((1, 2)), 1)


def core_resid(a, ref, w, centre, radius=2.0):
    # (B, C) mean normalised residual (ref - a) sqrt(w) within `radius` px of the centre
    n = a.shape[1]
    yy, xx = np.indices((n, n))
    ap = (np.hypot(xx[None] - centre[:, 0, None, None], yy[None] - centre[:, 1, None, None]) <= radius)[..., None]
    ok = (w > 0) & ap
    return np.where(ok, (ref - a) * np.sqrt(np.maximum(w, 0)), 0.0).sum((1, 2)) / np.maximum(ok.sum((1, 2)), 1)


# ----------------------------------------------------------------------------- D1 measurement
def measure_d1(cfg, cache, shard=(0, 1), K=8, workers=4, max_n=None, chunk=32, seed=0, map_steps=300, n_panels=12,
               psf_dir=None):
    import ab_predict as ap_
    from dp2_cutouts.deblend import data, evaluate
    from dp2_cutouts.deblend.compact import euclid_fw
    from dp2_cutouts.deblend.pseudo_gt import fourier_shift, make_map_fitter, subpixel_shift
    tag = "d1_test" if (Path(cache) / "cache_d1_test.npz").exists() else "d1_val"
    dset, sp = tag.split("_")
    c = pe.cache_keys(ac.cache_path(cache, dset, sp), ["rows", "pos_t_r", "meta_snr_i"])
    rows_all = c["rows"].astype(np.int64)
    ok_r, kern, rk, _, vk = tb.psf_tables(Path(psf_dir) if psf_dir else pb.out_dir(cfg) / "eval", tag)
    keep = np.array([int(r) in rk and int(r) in vk for r in rows_all])
    if max_n:
        keep &= np.arange(len(rows_all)) < int(max_n)
    idx_all = np.flatnonzero(keep)
    idx = np.array_split(idx_all, int(shard[1]))[int(shard[0])]
    note(f"D1 {tag}: {len(idx_all)} galaxies with both PSFs (the k2_draws set); shard {shard[0] + 1}/{shard[1]}: "
         f"{len(idx)}")
    camp = evaluate.Campaign(cfg, students=False)
    k1e, _ = camp.parts["k1"]
    k2d = camp.parts["k2"]
    if "rvae" not in camp.parts:
        raise RuntimeError("the Rubin VAE (deblend.runs.rubin_vae) must be a finished run")
    rve, rvd = camp.parts["rvae"]
    fit1 = make_map_fitter(rvd, camp.sr, map_steps, prior=1.0, chunk=256)
    fit0 = make_map_fitter(rvd, camp.sr, map_steps, prior=0.0, chunk=256)
    d = camp.d
    rows_sh = rows_all[idx]
    cols = ap_.columns(cfg, "d1")
    ds = data.D1Batches(cfg, sp, int(chunk), False, indices=rows_sh, fields=("rubin",), meta_columns=cols)
    st, vis = ds.st, ds.prep.vis
    meta = st.meta
    n, n_r = len(idx), int(cfg["rubin"]["stamp_px"])
    g = lambda col: meta[col].to_numpy(float)[rows_sh] if col in meta else np.full(n, np.nan)  # noqa: E731
    # rubin: the Rubin position (what K2 cannot know, D1 only); euclid: the Euclid position in the Rubin grid, i.e.
    # pseudo_gt.subpixel_shift "rubin" on D1 (what D2 gets: its rubin_subpixel_dx / dy is the Euclid target's)
    shifts = {"rubin": np.nan_to_num(np.stack([g("rubin_subpixel_dx"), g("rubin_subpixel_dy")], 1)).astype(np.float32),
              "euclid": subpixel_shift(cfg, meta, rows_sh, "rubin", "d1")}
    snr_all = c["meta_snr_i"][idx_all].astype(float)
    order = np.argsort(-np.nan_to_num(snr_all, nan=-1.0))
    pick = list(order[:max(1, n_panels // 2)]) + [order[int(q * (len(order) - 1))] for q in
                                                   np.linspace(0.05, 0.6, n_panels - n_panels // 2)]
    panel_rows = {int(rows_all[idx_all[i]]) for i in pick}
    A = lambda *s: np.full(s, np.nan, np.float32)  # noqa: E731
    out = dict(rows=rows_sh, snr_i=c["meta_snr_i"][idx].astype(float), pos_t_r=c["pos_t_r"][idx],
               xr=g("rubin_subpixel_dx"), yr=g("rubin_subpixel_dy"), ex=g("euclid_subpixel_dx"),
               ey=g("euclid_subpixel_dy"), west=g("astrometric_west_arcsec"), north=g("astrometric_north_arcsec"),
               shift_rubin=shifts["rubin"], shift_euclid=shifts["euclid"], vis_scale=np.float64(vis_scale(cfg)),
               F_obs=A(n, 6), sF=A(n, 6), best_shift=A(n, 2), chi2_best=A(n), chi2_best0=A(n))
    sets = ("obs",) + tuple(f"mu_{m}" for m in MODELS) + RV_KINDS
    for s_ in sets:
        out[f"ng_{s_}"] = A(n, 6, NF)
    for m in MODELS:
        out[f"ng_draw_{m}"] = A(n, K, 6, NF)
        for q in ("chi2", "chi2ap", "core", "F"):
            out[f"{q}_mu_{m}"] = A(n, 6)
        out[f"chi2_mean_{m}"] = A(n, 6)
        out[f"F_draw_{m}"] = A(n, K, 6)
    for k_ in RV_KINDS:
        for q in ("chi2", "chi2ap", "core", "F"):
            out[f"{q}_{k_}"] = A(n, 6)
    out["chi2_rvk2euclid_vs_k2euclid"] = A(n, 6)
    out["chi2_rvk2rubin_vs_k2rubin"] = A(n, 6)
    pos_of = {int(r): j for j, r in enumerate(rows_sh)}
    panels = []
    yy, xx = np.indices((n_r, n_r))
    for bi in range(len(ds)):
        t0 = time.time()
        x, _ = ds[bi]
        br = np.asarray(ds.rows(bi), np.int64)
        J = np.array([pos_of[int(r)] for r in br])
        B = len(br)
        rng = np.random.default_rng([seed, 7, int(br[0])])            # k2_draws clean: the same K1 input
        r_flux, r_w = np.asarray(x["r_flux"], np.float32), np.asarray(x["r_w"], np.float32)
        r_psf = x.get("r_psf")
        f, iv, m_ = (st.take(k_, br) for k_ in ("euclid_flux", "euclid_ivar", "euclid_mask"))
        own = st.take("euclid_fill", br).astype(bool) if "euclid_fill" in st.names() else np.zeros(f.shape[:3], bool)
        fe, we = euclid_fw(f, iv, m_, own, vis)
        mu, lv = camp.post(k1e, ds.prep.euclid_w(fe, we, rng, filled=False)[0])
        eps = np.stack([np.random.default_rng([seed, int(r)]).standard_normal((32, d))[:K] for r in br])
        z = (mu[:, None] + np.exp(0.5 * lv)[:, None] * eps.astype(np.float32)).reshape(B * K, d)
        cond_k = None if r_psf is None else np.repeat(np.asarray(r_psf, np.float32), K, axis=0)
        draws = {"before": camp.decode(k2d, z, camp.sr, cond_k).reshape(B, K, n_r, n_r, 6)}
        mus = {"before": camp.decode(k2d, mu, camp.sr, r_psf)}
        for m in ("rubin", "euclid"):
            s = shifts[m][J]
            mus[m] = fourier_shift(mus["before"], s[:, 0], s[:, 1])
            draws[m] = fourier_shift(draws["before"].reshape(B * K, n_r, n_r, 6), np.repeat(s[:, 0], K),
                                     np.repeat(s[:, 1], K)).reshape(B, K, n_r, n_r, 6)
        # Rubin VAE: amortised, MAP with / without the prior (from the amortised mean), MAP of the corrected K2(mu)
        mu_o, _ = camp.post(rve, x["r_in"], cond=r_psf, w=r_w)
        rv = {"rv_amort": camp.decode(rvd, mu_o, camp.sr, r_psf),
              "rv_map": camp.decode(rvd, fit1(mu_o, r_flux, r_w, r_psf), camp.sr, r_psf),
              "rv_map_noprior": camp.decode(rvd, fit0(mu_o, r_flux, r_w, r_psf), camp.sr, r_psf)}
        for m in ("rubin", "euclid"):
            x0 = ds.prep.rubin_w(mus[m], r_w, rng, filled=True)[0]
            z0, _ = camp.post(rve, x0, cond=r_psf, w=r_w)
            rv[f"rv_k2{m}"] = camp.decode(rvd, fit1(z0, mus[m], r_w, r_psf), camp.sr, r_psf)
        out["chi2_rvk2euclid_vs_k2euclid"][J] = kd.chi2_bands(rv["rv_k2euclid"], mus["euclid"], r_w)
        out["chi2_rvk2rubin_vs_k2rubin"][J] = kd.chi2_bands(rv["rv_k2rubin"], mus["rubin"], r_w)
        t_gpu = time.time() - t0
        ctr = c["pos_t_r"][idx][J]
        valid = r_w > 0
        apm = (np.hypot(xx[None] - ctr[:, 0, None, None], yy[None] - ctr[:, 1, None, None]) <= RADIUS)[..., None] \
            & valid
        out["F_obs"][J] = np.where(apm, r_flux, 0).sum((1, 2))
        out["sF"][J] = np.sqrt(np.where(apm, 1.0 / np.where(valid, r_w, 1.0), 0).sum((1, 2)))
        imgs = dict(**{f"mu_{m}": mus[m] for m in MODELS}, **rv)
        for k_, a in imgs.items():
            out[f"chi2_{k_}"][J] = kd.chi2_bands(a, r_flux, r_w)
            out[f"chi2ap_{k_}"][J] = chi2_ap(a, r_flux, r_w, ctr, RADIUS)
            out[f"core_{k_}"][J] = core_resid(a, r_flux, r_w, ctr)
            out[f"F_{k_}"][J] = np.where(apm, a, 0).sum((1, 2))
        for m in MODELS:
            out[f"chi2_mean_{m}"][J] = kd.chi2_bands(draws[m].mean(1), r_flux, r_w)
            out[f"F_draw_{m}"][J] = np.einsum("bkxyc,bxyc->bkc", draws[m], apm.astype(np.float32))
        bs, cb, c0 = best_shift(mus["before"][..., IB:IB + 1], r_flux[..., IB:IB + 1], r_w[..., IB:IB + 1], ctr, 4.0)
        out["best_shift"][J], out["chi2_best"][J], out["chi2_best0"][J] = bs, cb, c0
        for jj in range(B):
            if int(br[jj]) in panel_rows:
                panels.append(dict(row=int(br[jj]), snr_i=float(out["snr_i"][J[jj]]), obs=r_flux[jj], w=r_w[jj],
                                   ctr=ctr[jj], shift_rubin=shifts["rubin"][J[jj]],
                                   shift_euclid=shifts["euclid"][J[jj]],
                                   **{k_: a[jj] for k_, a in imgs.items()}))
        # ngmix
        jobs, slots = [], []
        t1 = time.time()
        for jj, j in enumerate(J):
            r_ = int(br[jj])
            pr = rk[r_]
            for b in range(6):
                if not ok_r[pr, b] or valid[jj, ..., b].sum() < 10:
                    continue
                ims = [r_flux[jj, ..., b]] + [imgs[s_][jj, ..., b] for s_ in sets[1:]]
                lay = [(f"ng_{s_}", None) for s_ in sets]
                for m in MODELS:
                    ims += [draws[m][jj, k_, ..., b] for k_ in range(K)]
                    lay += [(f"ng_draw_{m}", k_) for k_ in range(K)]
                jobs.append(dict(imgs=np.stack(ims).astype(np.float32), wt=r_w[jj, ..., b], xy=ctr[jj],
                                 psf=kern[pr, b], seed=1000 * r_ + b))
                slots.append((j, b, lay))
        for (j, b, lay), res in zip(slots, kd.pool_map(jobs, workers)):
            for (key, sub), row in zip(lay, res):
                if sub is None:
                    out[key][j, b] = row
                else:
                    out[key][j, sub, b] = row
        note(f"D1 shard {shard[0] + 1}/{shard[1]}: batch {bi + 1}/{len(ds)} (GPU {t_gpu:.0f} s, ngmix "
             f"{time.time() - t1:.0f} s for {len(jobs)} sets)")
    out.update(K=np.int64(K), map_steps=np.int64(map_steps), seed=np.int64(seed), cache=np.array(str(cache)))
    return out, panels


def vis_scale(cfg):
    return float(cfg["euclid"]["pixel_scale"])


# ----------------------------------------------------------------------------- D2 measurement
def measure_d2(cfg, shard=(0, 1), n_d2=3000, min_sep=1.5, chunk=32, seed=0, max_n=None, n_panels=8):
    import ab_predict as ap_
    from dp2_cutouts.deblend import data, evaluate
    from dp2_cutouts.deblend.pseudo_gt import fourier_shift, subpixel_shift
    camp = evaluate.Campaign(cfg, students=False)
    k1e, _ = camp.parts["k1"]
    k2d = camp.parts["k2"]
    cols = ap_.columns(cfg, "d2")
    ds0 = data.D2Batches(cfg, "val", int(chunk), False, fields=("blend", "euclid"), meta_columns=cols)
    rows = np.asarray(ds0.rows_all, np.int64)                  # the D2 val targets of the selection (d2_keep)
    m0 = ds0.st.meta
    sep = m0["partner_sep_arcsec"].to_numpy(float) if "partner_sep_arcsec" in m0 else np.full(len(m0), np.nan)
    rows = rows[np.nan_to_num(sep[rows], nan=0.0) >= float(min_sep)]
    rows = np.sort(np.random.default_rng([seed, 21]).choice(rows, min(int(max_n or n_d2), len(rows)), replace=False))
    rows = np.array_split(rows, int(shard[1]))[int(shard[0])]
    note(f"D2 val: {len(rows)} targets with a partner >= {min_sep}\" (shard {shard[0] + 1}/{shard[1]})")
    ds = data.D2Batches(cfg, "val", int(chunk), False, indices=rows, fields=("blend", "euclid"), meta_columns=cols)
    meta = ds.st.meta
    n, n_r = len(rows), int(cfg["rubin"]["stamp_px"])
    c = (n_r - 1) / 2.0
    g = lambda col: meta[col].to_numpy(float)[rows] if col in meta else np.full(n, np.nan)  # noqa: E731
    rc = np.stack([g("rc_offset_x_px"), g("rc_offset_y_px")], 1) if ds.centering == "rubin" else np.zeros((n, 2))
    sh = {m: subpixel_shift(cfg, meta, rows, m, "d2") for m in ("rubin", "frame")}
    A = lambda *s: np.full(s, np.nan, np.float32)  # noqa: E731
    out = dict(rows=rows, rc=rc, xr=g("rubin_subpixel_dx"), yr=g("rubin_subpixel_dy"), ex=g("euclid_subpixel_dx"),
               ey=g("euclid_subpixel_dy"), sep=g("partner_sep_arcsec"), snr_i=g("snr_i"), shift_rubin=sh["rubin"],
               shift_frame=sh["frame"], best_shift=A(n, 2), chi2_best=A(n), snr_model=A(n),
               vis_scale=np.float64(vis_scale(cfg)),
               **{f"chi2_{m}": A(n) for m in MODELS_D2}, **{f"amp_{m}": A(n, 4) for m in MODELS_D2})
    use = [BANDS.index(b) for b in "griz"]
    pos_of = {int(r): j for j, r in enumerate(rows)}
    panels = []
    for bi in range(len(ds)):
        x, _ = ds[bi]
        br = np.asarray(ds.rows(bi), np.int64)
        J = np.array([pos_of[int(r)] for r in br])
        mu, _ = camp.post(k1e, x["e_in"])
        img = camp.decode(k2d, mu, camp.sr, x.get("x_psf"))                    # K2 frame
        img = ac.to_rc_frame(img, rc[J, 0], rc[J, 1])                         # blend frame: integer rc_offset only
        obs, w = np.asarray(x["x_flux"], np.float32), np.asarray(x["x_w"], np.float32)
        ctr = np.stack([c + out["xr"][J] - rc[J, 0], c + out["yr"][J] - rc[J, 1]], 1)   # ab_common.positions_d2
        mo, ob, ww = img[..., use], obs[..., use], w[..., use]
        bs, cb, c0 = best_shift(mo, ob, ww, ctr, 3.0)
        out["best_shift"][J], out["chi2_best"][J], out["chi2_before"][J] = bs, cb, c0
        for m in ("rubin", "frame"):
            s = sh[m][J]
            ms = fourier_shift(mo, s[:, 0], s[:, 1])
            yy, xx = np.indices((n_r, n_r))
            ap = (np.hypot(xx[None] - ctr[:, 0, None, None], yy[None] - ctr[:, 1, None, None]) <= 3.0)[..., None]
            wa = np.where(ap, ww, 0.0)
            num, den = (wa * ob * ms).sum((1, 2)), (wa * ms * ms).sum((1, 2))
            a = np.where(den > 0, num / np.where(den > 0, den, 1), 0)
            out[f"chi2_{m}"][J] = (wa * (ob - a[:, None, None] * ms) ** 2).sum((1, 2, 3)) / \
                np.maximum((wa > 0).sum((1, 2, 3)), 1)
            out[f"amp_{m}"][J] = a
        yy, xx = np.indices((n_r, n_r))
        ap = np.hypot(xx[None] - ctr[:, 0, None, None], yy[None] - ctr[:, 1, None, None]) <= RADIUS
        wi = w[..., IB]
        out["snr_model"][J] = np.where(ap, img[..., IB], 0).sum((1, 2)) / \
            np.sqrt(np.where(ap & (wi > 0), 1.0 / np.where(wi > 0, wi, 1), 0).sum((1, 2)))
        for jj in range(len(br)):
            if len(panels) < n_panels and jj == 0:
                s = sh["frame"][J[jj]]
                panels.append(dict(row=int(br[jj]), obs=obs[jj], w=w[jj], ctr=ctr[jj], k2_before=img[jj],
                                   k2_frame=fourier_shift(img[jj:jj + 1], s[:1], s[1:])[0],
                                   k2_best=fourier_shift(img[jj:jj + 1], bs[jj:jj + 1, 0], bs[jj:jj + 1, 1])[0]))
        note(f"D2 shard {shard[0] + 1}/{shard[1]}: batch {bi + 1}/{len(ds)}")
    return out, panels


# ----------------------------------------------------------------------------- analysis
def ols(y, X, names):
    # y (n,), X (n, p) without the intercept -> coefficients with 95 % intervals (normal SE), R2, residual std, n
    y = np.asarray(y, float).ravel()
    X = np.asarray(X, float)
    X = X.reshape(len(y), -1) if X.ndim != 2 else X
    if len(y) == 0:
        return dict(n=0)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X = y[ok], X[ok]
    r = dict(n=int(ok.sum()))
    if len(y) < 20:
        return r
    Xi = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xi, y, rcond=None)
    res = y - Xi @ beta
    dof = max(len(y) - Xi.shape[1], 1)
    s2 = float(res @ res / dof)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(Xi.T @ Xi)))
    tss = float(((y - y.mean()) ** 2).sum())
    r.update(coef={nm: dict(value=float(b), ci95=[float(b - 1.96 * s), float(b + 1.96 * s)])
                   for nm, b, s in zip(("intercept",) + tuple(names), beta, se)},
             R2=float(1 - res @ res / tss) if tss > 0 else np.nan, resid_std_px=float(np.std(res)),
             resid_std_arcsec=float(np.std(res)) * ac.RS, y_std_px=float(np.std(y)))
    return r


def load(d, part):
    fs = sorted(Path(d).glob(f"meas_{part}_*of*.npz"))
    if not fs:
        return None
    zs = [dict(np.load(f, allow_pickle=False)) for f in fs]
    out = {}
    for k in zs[0]:
        a = zs[0][k]
        out[k] = np.concatenate([z[k] for z in zs]) if a.ndim >= 1 and a.shape[0] == len(zs[0]["rows"]) else a
    return out


def band_snr(z):
    with np.errstate(all="ignore"):
        return z["F_obs"] / z["sF"]


def offsets(z, key):
    # obs - model centroid (pixels), (n, 6, 2); NaN where a fit failed or |offset| > 2 px (a failed fit)
    o, m = z["ng_obs"], z[key]
    d = np.stack([o[..., DX] - m[..., DX], o[..., DY] - m[..., DY]], -1)
    return np.where(np.abs(d) < 2.0, d, np.nan)


def regressions(z, key, sel_b, vs):
    # the regressions asked for, for one model's offsets in one band selection
    d = offsets(z, key)
    rs = ac.RS
    res = {}
    for b, s in sel_b.items():
        dx, dy = d[s, b, 0], d[s, b, 1]
        xr, yr, ex, ey = z["xr"][s], z["yr"][s], z["ex"][s] * vs / rs, z["ey"][s] * vs / rs
        wst, nth = z["west"][s] / rs, z["north"][s] / rs
        res[BANDS[b]] = dict(
            dx_vs_xr=ols(dx, xr[:, None], ("xr",)), dy_vs_yr=ols(dy, yr[:, None], ("yr",)),
            dx_vs_yr=ols(dx, yr[:, None], ("yr",)), dy_vs_xr=ols(dy, xr[:, None], ("xr",)),
            dx_full=ols(dx, np.column_stack([xr, yr, ex, wst]), ("xr", "yr", "vis_dx_rubinpx", "west_rubinpx")),
            dy_full=ols(dy, np.column_stack([yr, xr, ey, nth]), ("yr", "xr", "vis_dy_rubinpx", "north_rubinpx")),
            rms_offset_arcsec=float(np.sqrt(np.nanmean(dx ** 2 + dy ** 2) / 2)) * rs, n=int(np.isfinite(dx).sum()))
    return res


def analyse(d):
    res = dict(d1=None, d2=None)
    z = load(d, "d1")
    if z is not None:
        res["d1"] = analyse_d1(z)
    z2 = load(d, "d2")
    if z2 is not None:
        res["d2"] = analyse_d2(z2)
    res["decision"] = decide(res)
    return res


def analyse_d1(z):
    vs = float(z["vis_scale"])
    snr = band_snr(z)
    r = dict(n=int(len(z["rows"])))
    # Euclid - Rubin catalogue offset: both corrections put K2 at the Euclid position (all D2 knows), so this is left
    # as the irreducible residual on D1
    r["astrometric_rms_arcsec"] = dict(west=float(np.nanstd(z["west"])), north=float(np.nanstd(z["north"])))
    hi = {b: np.isfinite(snr[:, b]) & (snr[:, b] >= 30) for b in range(6)}
    vhi = {b: np.isfinite(snr[:, b]) & (snr[:, b] >= 100) for b in range(6)}
    r["regressions_snr30"] = {m: regressions(z, f"ng_mu_{m}", hi, vs) for m in MODELS}
    r["regressions_snr100"] = {m: regressions(z, f"ng_mu_{m}", vhi, vs) for m in MODELS}
    r["regressions_rvae_snr30"] = {k: regressions(z, f"ng_{k}", hi, vs) for k in ("rv_amort", "rv_map",
                                                                                 "rv_map_noprior")}
    # the best shift (i band, grid search, free amplitude): needed translation measured without ngmix
    s_i = np.isfinite(snr[:, IB]) & (snr[:, IB] >= 30)
    bs = z["best_shift"]
    r["best_shift_i_snr30"] = dict(
        x_vs_xr=ols(bs[s_i, 0], z["xr"][s_i, None], ("xr",)), y_vs_yr=ols(bs[s_i, 1], z["yr"][s_i, None], ("yr",)),
        x_vs_rubin_model=ols(bs[s_i, 0], z["shift_rubin"][s_i, :1], ("shift_rubin_x",)),
        x_vs_euclid_model=ols(bs[s_i, 0], z["shift_euclid"][s_i, :1], ("shift_euclid_x",)),
        y_vs_rubin_model=ols(bs[s_i, 1], z["shift_rubin"][s_i, 1:], ("shift_rubin_y",)),
        y_vs_euclid_model=ols(bs[s_i, 1], z["shift_euclid"][s_i, 1:], ("shift_euclid_y",)),
        chi2_at_best_median=kd.med(z["chi2_best"][s_i]), chi2_at_zero_median=kd.med(z["chi2_best0"][s_i]))
    # before / after by band and S/N
    tab = {}
    for b in range(6):
        for lo, hi_ in zip(SNR_B[:-1], SNR_B[1:]):
            s = np.isfinite(snr[:, b]) & (snr[:, b] >= lo) & (snr[:, b] < hi_)
            if s.sum() < 10:
                continue
            row = dict(n=int(s.sum()))
            obs = z["ng_obs"][s, b]
            for m in MODELS:
                dd = offsets(z, f"ng_mu_{m}")[s, b]
                c2, c2a = z[f"chi2_mu_{m}"][s, b], z[f"chi2ap_mu_{m}"][s, b]
                mm = z[f"ng_mu_{m}"][s, b]
                dr = z[f"ng_draw_{m}"][s, :, b]
                cen = kd.nanmean_k(dr[..., DX])
                sdx = np.sqrt(kd.spread(dr[..., DX]) ** 2 + obs[:, SDX] ** 2)
                e1m = kd.nanmean_k(dr[..., E1])
                se1 = np.sqrt(kd.spread(dr[..., E1]) ** 2 + obs[:, SE1] ** 2)
                Fm, Fo = z[f"F_mu_{m}"][s, b], z["F_obs"][s, b]
                with np.errstate(all="ignore"):
                    row[m] = dict(centroid_rms_arcsec=float(np.sqrt(np.nanmean(dd ** 2))) * ac.RS,
                                  chi2_stamp_median=kd.med(c2), chi2_ap_median=kd.med(c2a),
                                  chi2_ap_mean=float(np.nanmean(c2a)),
                                  core_resid_median=kd.med(z[f"core_mu_{m}"][s, b]),
                                  flux_sum_ratio=float(np.nansum(Fm) / np.nansum(Fo) - 1),
                                  R2_e1=kd.rel(mm[:, E1], obs[:, E1]).get("R2"),
                                  R2_e2=kd.rel(mm[:, E2], obs[:, E2]).get("R2"),
                                  size_ratio=kd.med(np.sqrt(mm[:, T_] / obs[:, T_])),
                                  cov_dx=kd.cov_gauss(cen, sdx, obs[:, DX]), cov_e1=kd.cov_gauss(e1m, se1, obs[:, E1]))
            for m in ("rubin", "euclid"):
                b0 = z["chi2ap_mu_before"][s, b]
                a0 = z[f"chi2ap_mu_{m}"][s, b]
                ex = np.isfinite(b0) & np.isfinite(a0) & (b0 > 1)
                row[m]["chi2_excess_explained"] = float(np.sum(b0[ex] - a0[ex]) / np.sum(b0[ex] - 1)) \
                    if ex.sum() > 5 else np.nan
            tab[f"{BANDS[b]} {kd.lab(lo, hi_)}"] = row
    r["before_after"] = tab
    # Rubin VAE: centroid rms, chi2, and the corrected K2 through the Rubin VAE MAP (Option R)
    rv = {}
    for b in range(6):
        for lo, hi_ in zip(SNR_B[:-1], SNR_B[1:]):
            s = np.isfinite(snr[:, b]) & (snr[:, b] >= lo) & (snr[:, b] < hi_)
            if s.sum() < 10:
                continue
            row = dict(n=int(s.sum()))
            for k_ in RV_KINDS:
                ref = "ng_obs" if k_ in ("rv_amort", "rv_map", "rv_map_noprior") else \
                    ("ng_mu_euclid" if k_ == "rv_k2euclid" else "ng_mu_rubin")
                o, m_ = z[ref][s, b], z[f"ng_{k_}"][s, b]
                dd = np.stack([o[:, DX] - m_[:, DX], o[:, DY] - m_[:, DY]], -1)
                dd = np.where(np.abs(dd) < 2, dd, np.nan)
                row[k_] = dict(vs=ref[3:], centroid_rms_arcsec=float(np.sqrt(np.nanmean(dd ** 2))) * ac.RS,
                               chi2_vs_obs_median=kd.med(z[f"chi2_{k_}"][s, b]),
                               chi2ap_vs_obs_median=kd.med(z[f"chi2ap_{k_}"][s, b]),
                               R2_e1_vs_ref=kd.rel(m_[:, E1], o[:, E1]).get("R2"))
            row["rv_k2euclid"]["chi2_vs_k2euclid_median"] = kd.med(z["chi2_rvk2euclid_vs_k2euclid"][s, b])
            row["rv_k2rubin"]["chi2_vs_k2rubin_median"] = kd.med(z["chi2_rvk2rubin_vs_k2rubin"][s, b])
            rv[f"{BANDS[b]} {kd.lab(lo, hi_)}"] = row
    r["rubin_vae"] = rv
    # does the Rubin VAE MAP keep the translation applied to K2? (rv_k2euclid - K2 before) against the applied shift
    s = np.isfinite(snr[:, IB]) & (snr[:, IB] >= 30)
    mv = z["ng_rv_k2euclid"][s, IB]
    k0 = z["ng_mu_before"][s, IB]
    r["rubin_vae_keeps_shift_i_snr30"] = dict(
        x=ols(mv[:, DX] - k0[:, DX], z["shift_euclid"][s, :1], ("applied_shift_x",)),
        y=ols(mv[:, DY] - k0[:, DY], z["shift_euclid"][s, 1:], ("applied_shift_y",)))
    return r


def analyse_d2(z):
    r = dict(n=int(len(z["rows"])))
    for lo, hi_ in ((10, 30), (30, 100), (100, 1e9), (30, 1e9)):
        s = np.isfinite(z["snr_model"]) & (z["snr_model"] >= lo) & (z["snr_model"] < hi_)
        bs = z["best_shift"][s]
        row = dict(n=int(s.sum()))
        for m in ("rubin", "frame"):
            p = z[f"shift_{m}"][s]
            row[m] = dict(x=ols(bs[:, 0], p[:, :1], ("pred_x",)), y=ols(bs[:, 1], p[:, 1:], ("pred_y",)),
                          rms_best_minus_pred_px=float(np.sqrt(np.nanmean((bs - p) ** 2))),
                          chi2_median=kd.med(z[f"chi2_{m}"][s]))
        k_ = float(z["vis_scale"]) / ac.RS                       # VIS sub-pixel offsets in Rubin pixels
        row["x_full"] = ols(bs[:, 0], np.column_stack([z["xr"][s], k_ * z["ex"][s]]),
                            ("rubin_subpixel_x", "vis_subpixel_x"))
        row["y_full"] = ols(bs[:, 1], np.column_stack([z["yr"][s], k_ * z["ey"][s]]),
                            ("rubin_subpixel_y", "vis_subpixel_y"))
        row["chi2_before_median"] = kd.med(z["chi2_before"][s])
        row["chi2_best_median"] = kd.med(z["chi2_best"][s])
        row["rms_best_px"] = float(np.sqrt(np.nanmean(bs ** 2)))
        r[kd.lab(lo, hi_)] = row
    return r


def decide(res):
    # D1: which translation the needed shift (best shift, i, S/N >= 30) follows; D2 (what pseudo_gt can apply): the
    # model whose predicted shift best matches the blend (slope closest to 1, then smallest rms)
    out = {}
    if res.get("d1"):
        b = res["d1"]["best_shift_i_snr30"]
        for m in ("rubin", "euclid"):
            cx, cy = b[f"x_vs_{m}_model"], b[f"y_vs_{m}_model"]
            out[f"d1_{m}"] = dict(slope_x=cx.get("coef", {}).get(f"shift_{m}_x", {}).get("value"),
                                  slope_y=cy.get("coef", {}).get(f"shift_{m}_y", {}).get("value"),
                                  resid_x=cx.get("resid_std_px"), resid_y=cy.get("resid_std_px"))
    sc = {}
    if res.get("d2") and ">=30" in res["d2"]:
        for m in ("rubin", "frame"):
            v = res["d2"][">=30"][m]
            sx = v["x"].get("coef", {}).get("pred_x", {}).get("value")
            sy = v["y"].get("coef", {}).get("pred_y", {}).get("value")
            out[f"d2_{m}"] = dict(slope_x=sx, slope_y=sy, rms_px=v["rms_best_minus_pred_px"],
                                  chi2_median=v["chi2_median"])
            sc[m] = (abs((sx or np.nan) - 1) + abs((sy or np.nan) - 1), v["rms_best_minus_pred_px"])
    out["d2_score_(|slope-1|, rms)"] = sc
    ok = {m: v for m, v in sc.items() if np.all(np.isfinite(v))}
    out["chosen_for_pseudo_gt"] = min(ok, key=lambda m: (round(ok[m][0], 2), ok[m][1])) if ok else None
    return out


def fnum(v, f="{:+.3f}"):
    return "–" if v is None or not np.isfinite(v) else f.format(v)


def coef_s(r, name):
    c = (r.get("coef") or {}).get(name)
    if not c:
        return "–"
    return f"{c['value']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"


def markdown(res):
    f2, f3, s2, s3 = "{:.2f}", "{:.3f}", "{:+.2f}", "{:+.3f}"
    L = ["# Sub-pixel origin of K2's centroid offset (D1 test, k2_draws galaxies) and its correction", ""]
    d1 = res.get("d1")
    if d1:
        ar = d1["astrometric_rms_arcsec"]
        L += [f"n = {d1['n']}. Offsets = observation - model centroid (ngmix, true PSF), Rubin pixels (0.2\"). "
              f"Euclid - Rubin catalogue offset std west {fnum(ar['west'], f3)}\", north {fnum(ar['north'], f3)}\" "
              "(left by both corrections: they put K2 at the Euclid position, as on D2).", "",
              "## Regressions, K2(mu) before correction, band S/N >= 30", "",
              "| band | n | dx~xr slope [95 %] | intercept | R2 | resid \" | dy~yr slope [95 %] | intercept | R2 "
              "| resid \" | dx~yr | dy~xr | slope at S/N >= 100 x / y |", "|" + "---|" * 13]
        for bn, v in d1["regressions_snr30"]["before"].items():
            hx, hy = v["dx_vs_xr"], v["dy_vs_yr"]
            v1 = d1["regressions_snr100"]["before"].get(bn, {})
            sx = (v1.get("dx_vs_xr", {}).get("coef") or {}).get("xr", {}).get("value")
            sy = (v1.get("dy_vs_yr", {}).get("coef") or {}).get("yr", {}).get("value")
            cells = [bn, v["n"], coef_s(hx, "xr"), coef_s(hx, "intercept"), fnum(hx.get("R2"), f2),
                     fnum(hx.get("resid_std_arcsec"), f3), coef_s(hy, "yr"), coef_s(hy, "intercept"),
                     fnum(hy.get("R2"), f2), fnum(hy.get("resid_std_arcsec"), f3), coef_s(v["dx_vs_yr"], "yr"),
                     coef_s(v["dy_vs_xr"], "xr"), f"{fnum(sx, s2)} / {fnum(sy, s2)}"]
            L.append("| " + " | ".join(str(c) for c in cells) + " |")
        L += ["", "Multiple regression (Rubin pixels): offset ~ own-axis Rubin sub-pixel + other axis + VIS sub-pixel "
              "(x scale) + astrometric offset Euclid - Rubin (west / north)", ""]
        for bn, v in d1["regressions_snr30"]["before"].items():
            fx, fy = v["dx_full"], v["dy_full"]
            L.append(f"- {bn}: dx = {coef_s(fx, 'xr')} xr {coef_s(fx, 'yr')} yr {coef_s(fx, 'vis_dx_rubinpx')} vis "
                     f"{coef_s(fx, 'west_rubinpx')} west (R2 {fnum(fx.get('R2'), f2)}); "
                     f"dy = {coef_s(fy, 'yr')} yr {coef_s(fy, 'xr')} xr {coef_s(fy, 'vis_dy_rubinpx')} vis "
                     f"{coef_s(fy, 'north_rubinpx')} north (R2 {fnum(fy.get('R2'), f2)})")
        b = d1["best_shift_i_snr30"]
        L += ["", "## Needed translation measured directly (i band, grid search of K2(mu) against the observation)", "",
              f"- x ~ xr: {coef_s(b['x_vs_xr'], 'xr')}, intercept {coef_s(b['x_vs_xr'], 'intercept')}, R2 "
              f"{fnum(b['x_vs_xr'].get('R2'), f2)}; y ~ yr: {coef_s(b['y_vs_yr'], 'yr')}, R2 "
              f"{fnum(b['y_vs_yr'].get('R2'), f2)}"]
        for m in ("rubin", "euclid"):
            cx, cy = b[f"x_vs_{m}_model"], b[f"y_vs_{m}_model"]
            L.append(f"- against the '{m}' model: x {coef_s(cx, f'shift_{m}_x')} (resid "
                     f"{fnum(cx.get('resid_std_px'), f3)} px), y {coef_s(cy, f'shift_{m}_y')} (resid "
                     f"{fnum(cy.get('resid_std_px'), f3)} px)")
        L += [f"- chi2 per pixel (4 px aperture, free amplitude): at no shift {fnum(b['chi2_at_zero_median'], f2)}, "
              f"at the best shift {fnum(b['chi2_at_best_median'], f2)}", "",
              "## Before / after correction (K2(mu); draws for the coverage). b = before, r = 'rubin' (Rubin "
              "position), e = 'euclid' (Euclid position, as on D2)", "",
              "| band S/N | n | centroid rms \" b/r/e | chi2 ap median b/r/e | chi2 excess explained r/e "
              "| core resid b/r/e | flux ratio b/r/e | R2 e1 b/r/e | size b/r/e | cov68 dx b/r/e | cov68 e1 b/r/e |",
              "|" + "---|" * 11]
        for k, v in d1["before_after"].items():
            def trio(q, f=f3):
                return "/".join(fnum(v[m].get(q), f) for m in MODELS)

            def cov(q):
                return "/".join(fnum(v[m][q].get("cov68"), f2) for m in MODELS)
            ex = "/".join(fnum(v[m].get("chi2_excess_explained"), f2) for m in ("rubin", "euclid"))
            cells = [k, v["n"], trio("centroid_rms_arcsec"), trio("chi2_ap_median", f2), ex,
                     trio("core_resid_median", s2), trio("flux_sum_ratio", s3), trio("R2_e1", f2),
                     trio("size_ratio"), cov("cov_dx"), cov("cov_e1")]
            L.append("| " + " | ".join(str(c) for c in cells) + " |")
        L += ["", "## Rubin VAE (flat8): sub-pixel positions", "",
              "Offset regressions against the Rubin sub-pixel position (band S/N >= 30): slope dx~xr / dy~yr", ""]
        for k_, v in d1["regressions_rvae_snr30"].items():
            for bn, w in v.items():
                L.append(f"- {k_} {bn}: {coef_s(w['dx_vs_xr'], 'xr')} / {coef_s(w['dy_vs_yr'], 'yr')}, rms offset "
                         f"{fnum(w['rms_offset_arcsec'], f3)}\"")
        L += ["", "| band S/N | n | rms \" amort / MAP / MAP no prior | chi2 ap amort / MAP / no prior "
              "| MAP of corrected K2 (euclid): rms \" vs it / chi2 vs it |", "|---|---|---|---|---|"]
        kinds = ("rv_amort", "rv_map", "rv_map_noprior")
        for k, v in d1["rubin_vae"].items():
            rms = " / ".join(fnum(v[q]["centroid_rms_arcsec"], f3) for q in kinds)
            chi = " / ".join(fnum(v[q]["chi2ap_vs_obs_median"], f2) for q in kinds)
            kf = v["rv_k2euclid"]
            L.append(f"| {k} | {v['n']} | {rms} | {chi} | {fnum(kf['centroid_rms_arcsec'], f3)} / "
                     f"{fnum(kf.get('chi2_vs_k2euclid_median'), f3)} |")
        kp = d1["rubin_vae_keeps_shift_i_snr30"]
        L += ["", "Rubin VAE MAP of the corrected K2(mu), i band S/N >= 30: (its centroid - uncorrected K2) against "
              f"the applied shift: x {coef_s(kp['x'], 'applied_shift_x')}, y {coef_s(kp['y'], 'applied_shift_y')} "
              "(1 = the translation is kept)"]
    d2 = res.get("d2")
    if d2:
        L += ["", "## D2: translation of K2(mu) that best matches the real blend (g r i z, 3 px aperture on the "
              "central)", "",
              "| central S/N (model) | n | rubin model slope x / y | rms best - pred px | frame model slope x / y "
              "| rms px | chi2 none / rubin / frame / best | x ~ Rubin sub + VIS sub |", "|" + "---|" * 8]
        for k, v in d2.items():
            if not isinstance(v, dict) or "rubin" not in v:
                continue
            r_, f_ = v["rubin"], v["frame"]
            chi = " / ".join(fnum(c, f2) for c in (v["chi2_before_median"], r_["chi2_median"], f_["chi2_median"],
                                                   v["chi2_best_median"]))
            cells = [k, v["n"], f"{coef_s(r_['x'], 'pred_x')} / {coef_s(r_['y'], 'pred_y')}",
                     fnum(r_["rms_best_minus_pred_px"], f3),
                     f"{coef_s(f_['x'], 'pred_x')} / {coef_s(f_['y'], 'pred_y')}",
                     fnum(f_["rms_best_minus_pred_px"], f3), chi,
                     f"{coef_s(v['x_full'], 'rubin_subpixel_x')} + {coef_s(v['x_full'], 'vis_subpixel_x')}"]
            L.append("| " + " | ".join(str(c) for c in cells) + " |")
    L += ["", f"Decision (slope closest to 1 on the measured needed shift): {json.dumps(res.get('decision'))}"]
    return "\n".join(L) + "\n"


def figures(res, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pngs = []
    z = load(d, "d1")
    if z is not None:
        snr = band_snr(z)
        s = np.isfinite(snr[:, IB]) & (snr[:, IB] >= 30)
        fig, ax = plt.subplots(2, 4, figsize=(17, 8))
        cols_ = (("ng_mu_before", "K2 before"), ("ng_mu_rubin", "K2 + 'rubin' shift"),
                 ("ng_mu_euclid", "K2 + 'euclid' shift"), ("ng_rv_amort", "Rubin VAE amortised"))
        for col, (key, ttl) in enumerate(cols_):
            dd = offsets(z, key)[s, IB]
            for row, (q, lab_) in enumerate((("xr", "x"), ("yr", "y"))):
                a = ax[row, col]
                a.scatter(z[q][s], dd[:, row], s=3, alpha=0.4)
                a.plot([-0.5, 0.5], [-0.5, 0.5], "k--", lw=0.8, label="slope 1")
                a.axhline(0, color="grey", lw=0.6)
                a.set_xlabel(f"rubin_subpixel_d{lab_} (px)")
                a.set_ylabel(f"obs - model centroid {lab_} (px)")
                a.set_ylim(-1.2, 1.2)
                a.set_title(f"{ttl}, i, S/N >= 30", fontsize=9)
        ax[0, 0].legend(fontsize=7)
        fig.tight_layout()
        p = d / "subpixel_regressions.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        pngs.append(p)
        tab = res["d1"]["before_after"]
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        for b in range(6):
            ks = [k for k in tab if k.startswith(BANDS[b] + " ")]
            if not ks:
                continue
            xs = np.arange(len(ks))
            for m, ls in zip(MODELS, ("-", ":", "--")):
                ax[0].plot(xs, [tab[k][m]["centroid_rms_arcsec"] for k in ks], ls, color=f"C{b}",
                           label=f"{BANDS[b]} {m}" if ls == "-" or b == IB else None)
                ax[1].plot(xs, [tab[k][m]["chi2_ap_median"] for k in ks], ls, color=f"C{b}")
            ax[2].plot(xs, [tab[k]["euclid"]["chi2_excess_explained"] for k in ks], "-o", color=f"C{b}", label=BANDS[b])
            ax[2].plot(xs, [tab[k]["rubin"]["chi2_excess_explained"] for k in ks], ":x", color=f"C{b}")
        for a, t in zip(ax, ("centroid rms (\"): solid before, dotted 'rubin', dashed 'euclid'",
                             "chi2 per pixel in the 6 px aperture (median)",
                             "fraction of the chi2 excess explained (o euclid, x rubin)")):
            a.set_title(t, fontsize=9)
            a.set_xticks(range(len(SNR_B) - 1))
            a.set_xticklabels([kd.lab(lo, hi) for lo, hi in zip(SNR_B[:-1], SNR_B[1:])])
            a.set_xlabel("S/N of the band")
        ax[1].set_yscale("log")
        ax[0].legend(fontsize=6, ncol=2)
        ax[2].legend(fontsize=7)
        fig.tight_layout()
        p = d / "subpixel_before_after.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        pngs.append(p)
    z2 = load(d, "d2")
    if z2 is not None:
        s = np.isfinite(z2["snr_model"]) & (z2["snr_model"] >= 30)
        fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
        for i, m in enumerate(("rubin", "frame")):
            for j, q in enumerate("xy"):
                a = ax[2 * i + j]
                a.scatter(z2[f"shift_{m}"][s, j], z2["best_shift"][s, j], s=4, alpha=0.4)
                a.plot([-1, 1], [-1, 1], "k--", lw=0.8)
                a.set_xlabel(f"predicted shift {q} ('{m}' model, px)")
                a.set_ylabel(f"best shift {q} in the blend (px)")
                a.set_title(f"D2 val, central S/N >= 30 (n {int(s.sum())})", fontsize=9)
        fig.tight_layout()
        p = d / "subpixel_d2.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        pngs.append(p)
    return pngs


def panel_figures(d, n_max=12):
    # observed | K2 before | K2 'rubin' | K2 'euclid' | Rubin VAE | Rubin VAE MAP of corrected K2 | residuals (same
    # normalised scale) + a zoom on the core (i band); DP2 pixels: written under panels/ only
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = []
    for f in sorted((d / "panels").glob("panels_d1_*.npz"))[:4]:
        P = np.load(f, allow_pickle=True)["panels"]
        for pn in P[:n_max]:
            o, w = pn["obs"][..., IB], pn["w"][..., IB]
            sd = np.sqrt(np.where(w > 0, 1 / np.where(w > 0, w, 1), 0))
            ims = [("obs", o), ("K2 before", pn["mu_before"][..., IB]), ("K2 rubin", pn["mu_rubin"][..., IB]),
                   ("K2 euclid", pn["mu_euclid"][..., IB]), ("Rubin VAE", pn["rv_amort"][..., IB]),
                   ("RV MAP(K2 euclid)", pn["rv_k2euclid"][..., IB])]
            res = [(f"(obs - {k}) / sigma", np.where(w > 0, (o - a) / np.where(sd > 0, sd, 1), 0)) for k, a in ims[1:]]
            fig, ax = plt.subplots(3, 6, figsize=(15, 7.6))
            vmax = np.nanpercentile(np.abs(o), 99.5)
            st = lambda a: np.arcsinh(a / (0.05 * vmax))  # noqa: E731
            for j, (t, a) in enumerate(ims):
                ax[0, j].imshow(st(a), origin="lower", cmap="gray", vmin=st(-0.02 * vmax), vmax=st(vmax))
                ax[0, j].set_title(t, fontsize=8)
            ax[1, 0].axis("off")
            for j, (t, a) in enumerate(res):
                ax[1, j + 1].imshow(a, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
                ax[1, j + 1].set_title(t, fontsize=7)
            cx, cy = int(round(pn["ctr"][0])), int(round(pn["ctr"][1]))
            sl = (slice(max(cy - 7, 0), cy + 8), slice(max(cx - 7, 0), cx + 8))
            zm = [("obs core", o, "gray"), ("K2 before core", pn["mu_before"][..., IB], "gray"),
                  ("K2 euclid core", pn["mu_euclid"][..., IB], "gray"), (res[0][0] + " core", res[0][1], "RdBu_r"),
                  (res[2][0] + " core", res[2][1], "RdBu_r"), (res[4][0] + " core", res[4][1], "RdBu_r")]
            for j, (t, a, cm) in enumerate(zm):
                kw = dict(vmin=-5, vmax=5) if cm == "RdBu_r" else dict(vmin=st(-0.02 * vmax), vmax=st(vmax))
                ax[2, j].imshow(a[sl] if cm == "RdBu_r" else st(a[sl]), origin="lower", cmap=cm, **kw)
                ax[2, j].set_title(t, fontsize=7)
            for a in ax.ravel():
                a.set_xticks([])
                a.set_yticks([])
            fig.suptitle(f"D1 row {pn['row']}  S/N_i {pn['snr_i']:.0f}  shift rubin {np.round(pn['shift_rubin'], 2)} "
                         f"euclid {np.round(pn['shift_euclid'], 2)} px", fontsize=9)
            fig.tight_layout()
            p = d / "panels" / f"subpixel_d1_{pn['row']}.png"
            fig.savefig(p, dpi=100)
            plt.close(fig)
            out.append((p, f"D1 row {pn['row']} S/N_i {pn['snr_i']:.0f}"))
    for f in sorted((d / "panels").glob("panels_d2_*.npz"))[:4]:
        P = np.load(f, allow_pickle=True)["panels"]
        for pn in P[:4]:
            o, w = pn["obs"][..., IB], pn["w"][..., IB]
            sd = np.sqrt(np.where(w > 0, 1 / np.where(w > 0, w, 1), 0))
            fig, ax = plt.subplots(1, 6, figsize=(15, 2.9))
            vmax = np.nanpercentile(np.abs(o), 99.5)
            st = lambda a: np.arcsinh(a / (0.05 * vmax))  # noqa: E731
            ax[0].imshow(st(o), origin="lower", cmap="gray")
            ax[0].set_title("blend i", fontsize=8)
            for j, k in enumerate(("k2_before", "k2_frame", "k2_best")):
                ax[1 + j].imshow(st(pn[k][..., IB]), origin="lower", cmap="gray", vmin=st(-0.02 * vmax), vmax=st(vmax))
                ax[1 + j].set_title(k, fontsize=8)
            for j, k in enumerate(("k2_before", "k2_frame")):
                ax[4 + j].imshow(np.where(w > 0, (o - pn[k][..., IB]) / np.where(sd > 0, sd, 1), 0), origin="lower",
                                 cmap="RdBu_r", vmin=-5, vmax=5)
                ax[4 + j].set_title(f"(blend - {k}) / sigma", fontsize=7)
            for a in ax:
                a.plot(pn["ctr"][0], pn["ctr"][1], "+", color="orange", ms=6)
                a.set_xticks([])
                a.set_yticks([])
            fig.tight_layout()
            p = d / "panels" / f"subpixel_d2_{pn['row']}.png"
            fig.savefig(p, dpi=100)
            plt.close(fig)
            out.append((p, f"D2 val row {pn['row']}"))
    return out


def to_wandb(res, d, pngs, panels):
    from dp2_cutouts.deblend import tracking
    if not tracking.enabled():
        return
    wandb = tracking._import_wandb()
    if wandb is None:
        return
    os.environ.setdefault("WANDB_MODE", "offline")
    try:
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"),
                         entity=os.environ.get("WANDB_ENTITY") or None, group="subpixel_check", job_type="diagnostic",
                         name="subpixel_check", dir=os.environ.get("WANDB_DIR") or None)
        log = {f"figures/{p.stem}": wandb.Image(str(p)) for p in pngs}
        d1 = res.get("d1")
        if d1:
            rows = []
            for m in MODELS:
                for bn, v in d1["regressions_snr30"][m].items():
                    for q, nm in (("dx_vs_xr", "xr"), ("dy_vs_yr", "yr")):
                        c = (v[q].get("coef") or {}).get(nm, {})
                        ci = (v[q].get("coef") or {}).get("intercept", {})
                        rows.append([m, bn, q, v[q].get("n"), c.get("value"), *(c.get("ci95") or [None, None]),
                                     ci.get("value"), v[q].get("R2"), v[q].get("resid_std_arcsec")])
            log["tables/regressions_snr30"] = wandb.Table(columns=["model", "band", "fit", "n", "slope", "lo95", "hi95",
                                                                   "intercept", "R2", "resid_arcsec"], data=rows)
            rows = [[k, v["n"], *[v[m].get(q) for m in MODELS for q in ("centroid_rms_arcsec", "chi2_ap_median")],
                     v["rubin"].get("chi2_excess_explained"), v["euclid"].get("chi2_excess_explained")]
                    for k, v in d1["before_after"].items()]
            log["tables/before_after"] = wandb.Table(
                columns=["band_snr", "n"] + [f"{m}_{q}" for m in MODELS for q in ("cen_rms", "chi2ap")] +
                ["explained_rubin", "explained_euclid"], data=rows)
        if tracking.images_enabled():
            log["panels"] = [wandb.Image(str(p), caption=c_) for p, c_ in panels]
        run.log(log)
        art = wandb.Artifact("subpixel_report", type="report")
        for f in ("subpixel.json", "subpixel.md"):
            art.add_file(str(d / f))
        run.log_artifact(art)
        run.finish()
        print(f"[wandb] subpixel_check logged ({len(pngs)} figures, {len(panels)} panels)", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[wandb] subpixel_check not logged ({e})", flush=True)


# ----------------------------------------------------------------------------- driver
def run_part(cfg, part, shard=(0, 1), out=None, cache=None, **kw):
    # one measurement shard -> meas_<part>_<k>of<n>.npz (no pixels) and panels/panels_<part>_<k>of<n>.npz (pixels)
    d = out_dir(cfg, out)
    if part == "d1":
        if not cache:
            raise SystemExit("--cache (the ab_predict cache of k2_draws) is required for --part d1")
        z, panels = measure_d1(cfg, cache, shard, **kw)
    else:
        z, panels = measure_d2(cfg, shard, **kw)
    k, n = shard[0] + 1, shard[1]
    p = d / f"meas_{part}_{k}of{n}.npz"
    np.savez_compressed(p, **z)
    (d / "panels").mkdir(exist_ok=True)
    np.savez_compressed(d / "panels" / f"panels_{part}_{k}of{n}.npz", panels=np.array(panels, dtype=object))
    note(f"measurements -> {p} (panels -> {d / 'panels'})")
    return p


def run_analyse(cfg, out=None):
    d = out_dir(cfg, out)
    res = analyse(d)
    (d / "subpixel.json").write_text(json.dumps(res, indent=1, default=lambda o: None if o is None else float(o)))
    (d / "subpixel.md").write_text(markdown(res))
    pngs = figures(res, d)
    panels = panel_figures(d)
    print(markdown(res), flush=True)
    to_wandb(res, d, pngs, panels)
    note(f"-> {d / 'subpixel.json'}, .md, {len(pngs)} figures, {len(panels)} panels")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--part", choices=["d1", "d2"], default="d1")
    ap.add_argument("--shard", default="1/1")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--map-steps", type=int, default=300)
    ap.add_argument("--n-d2", type=int, default=3000)
    ap.add_argument("--min-sep", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--out", default=None)
    ap.add_argument("--psf-dir", default=None)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, a.set)
    if a.analyse:
        run_analyse(cfg, a.out)
        return
    k, n = (int(v) for v in a.shard.split("/"))
    if a.part == "d1":
        w = int(a.workers or os.environ.get("SLURM_CPUS_PER_TASK") or 4)
        run_part(cfg, "d1", (k - 1, n), a.out, a.cache, K=a.draws, workers=w, max_n=a.max_n, chunk=a.chunk,
                 map_steps=a.map_steps, psf_dir=a.psf_dir)
    else:
        run_part(cfg, "d2", (k - 1, n), a.out, n_d2=a.n_d2, min_sep=a.min_sep, chunk=a.chunk, max_n=a.max_n)


if __name__ == "__main__":
    main()
