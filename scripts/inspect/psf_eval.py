# psf_eval.py
# Anna Preto
# AstroDeep Project
# Step 2 of the shape-evaluation protocol (2026-12-02, Anna): the existing models evaluated with the estimators kept by
# the PSF benchmark (psf_benchmark.py; REGAUSS and ngmix) and the TRUE local PSFs of both instruments, nothing
# retrained, on the galaxies of the A / B evaluation caches (ab_predict: D2 val, D1 test) and their PSFs
# (psf_bench/eval/psf_bands_eval.npz from the Rubin Science Platform, vis_psf_eval.npz from Euclid Q1 MER).
# Images measured (PSF-corrected distortions, psf_benchmark.measure conventions: VIS HSM on a 2x finer grid, the
# neighbours' pixels and the invalid ones excluded, start at the catalogue position):
#   observed   Rubin i (D1: the isolated galaxy; D2: the blend, the no-deblending baseline), VIS (the target, its
#              neighbours' segments masked: D2's masked central);
#   teacher    K2(mu_K1) in Rubin i and K1's VIS decoding of mu_K1 (noiseless; mu_K1 = z_teacher_mu of the cache);
#   A, B       --k-draws single draws of their latents (z_A, z_B of the cache: the latents ab_predict drew, decoded
#              again here by the frozen K2 / K1 decoders, no student is run), Rubin i and VIS; point estimate = mean
#              of the draws' shapes.
# Comparisons (y against x; the noiseless quantity on x whenever one is noiseless: the noise of y does not bias the
# slope), per estimator, on the galaxies valid for every image of the comparison, overall, by S/N_i and by the VIS
# resolution factor R2 = 1 - sigma_PSF^2 / sigma_obs^2 (adaptive moments of the observed VIS target with its true PSF:
# not contaminated by the blend, the same on D1 and D2), with failure rates and bootstrap 95 % intervals:
#   D1  Rubin obs (x) vs VIS obs (y)        instrument disagreement
#   D1  teacher Rubin (x) vs Rubin obs (y)  error of K1 -> K2
#   D1  K1 VIS (x) vs VIS obs (y)           error of K1 alone
#   D2  teacher Rubin (x) vs VIS obs (y)    reconstruction without inference from the Rubin blend
#   D2  teacher Rubin (x) vs B (y)          the extra error of inferring the latent from the blend (A too)
#   D2  B (x) vs VIS obs (y)                final performance (A, and the blend itself as the baseline)
#   D1  B (x) vs VIS obs (y)                the same on isolated galaxies
# Calibrations (Anna: reported next to the uncalibrated results, never instead of them; kept apart so that a defect of
# a network is not hidden), fitted per S/N_i x R2 cell on one half of D1 (random, fixed seed) and evaluated on the
# other half of D1 (independent) and on D2, only at S/N_i >= 20 (below, a slope correction mostly amplifies noise:
# straightening a slope is neither a better shape estimate nor a shear calibration):
#   common  VIS obs = alpha teacher_Rubin + c: the biases every K1 -> K2 output inherits (instrument + K1 / K2),
#           applied to teacher, A and B alike;
#   model   VIS obs = alpha M + c fitted on the model M itself (A, B) on D1: its own shrinkage on isolated galaxies,
#           a model correction, reported apart from the common one.
# No |e| < 1 cut on calibrated values.
# Probabilistic models: coverage of the reference by the central 68 / 90 % intervals of the draws (the teacher's
# Rubin shape: both noiseless; and the VIS observed shape, whose noise the draws lack: a lower bound).
# Writes <psf_bench>/eval/psf_eval.json, shapes_eval.npz (shapes only, no pixels) and figures. GPU for the decoding
# (seconds), CPU pool for the measurements.
# --rubin-vae (2026-12-04): the observed Rubin image (D1 isolated, D2 blend) through the frozen Rubin VAE, K posterior
# draws decoded by its own decoder (rubin_RV_<est>); --no-students: the cached A / B draws not measured.
# --set: config overrides (2026-12-03, B': deblend.runs.k1=dbl4_k1d deblend.runs.k2=dbl4_k2d, the draws decoded by K1' /
# K2'); --tag: psf_eval_<tag>.json / shapes_eval_<tag>.npz next to the step-2 files (same PSF folder), not over them.
# --dvg (2026-12-06, the Gaussian DebVAder baseline, train stage dvg, deblend.runs.dvg): its encoder on the observed
# Rubin image (D2 blend, D1 isolated galaxy), K draws of q(z | x) and its posterior mean decoded by its frozen decoder
# (run.json: the Rubin VAE's or K2), in the K2 frame, moved into the frame of the input on D2 like A / B
# (rubin_DVG_<est> draws, rubin_DVGmu_<est> = D(mu)); per galaxy the posterior mean and log variance (dvg_mu, dvg_lv).
# --pseudo-gt TAG (D2 only): the stored K2 pseudo ground truths of the cache galaxies (pseudo_gt.py, same split,
# e.g. the holdout generated for the evaluation only), K draws in the input frame (rubin_PG_<est>): GENERATED
# references, reported apart from the observed ones (comparisons labelled [generated]).
# --sets d2_holdout d1_holdout (default d2_val d1_test) and --psf-suffix holdout (psf_bands_eval_holdout.npz /
# vis_psf_eval_holdout.npz, from targets_eval_holdout.csv: psf_benchmark.py export-eval --sets ... --suffix holdout).
# Usage: python scripts/inspect/psf_eval.py <ML config> --cache DIR_AB_PREDICT [--k-draws 16] [--estimators REGAUSS
#        ngmix] [--workers N] [--max-n N] [--measure-only | --analyse-only] [--set KEY=VALUE] [--tag NAME]
#        [--dvg] [--pseudo-gt TAG] [--sets d2_holdout d1_holdout] [--psf-suffix holdout]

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

SETS = (("d2", "val"), ("d1", "test"))
SNR_EDGES = (0, 10, 20, 50, 80, 1e9)
RES_EDGES = (0.0, 0.3, 0.5, 0.7, 1e9)
CAL_SNR = (20, 50, 80, 1e9)
CAL_RES = (0.0, 0.4, 0.7, 1e9)
T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


# ----------------------------------------------------------------------------- inputs
def datasets_of(z, d1="d1_test", d2="d2_val"):
    # the dataset of every row of a PSF file; the first vis_psf_eval.npz (2026-12-02) stored it as an object array,
    # which numpy does not load without pickle: rebuilt from d1_row (the D1 row for D1, -1 for D2)
    try:
        return np.asarray(z["dataset"]).astype(str)
    except ValueError:
        return np.where(np.asarray(z["d1_row"]) >= 0, d1, d2)


def psf_maps(d, suffix=None):
    # {(dataset, row): (Rubin i kernel, VIS psf)} for the galaxies whose two PSFs are valid
    sfx = f"_{suffix}" if suffix else ""
    R = np.load(d / f"psf_bands_eval{sfx}.npz")
    V = np.load(d / f"vis_psf_eval{sfx}.npz")
    ib = list(R["bands"]).index("i")
    # every array read ONCE (an NpzFile decompresses the whole array at each item access: 2026-12-02, job 1138923
    # spent its time re-reading the 309 MB Rubin file once per galaxy)
    r_ok, v_ok = np.asarray(R["ok"])[:, ib], np.asarray(V["ok"])
    kern, vpsf = np.asarray(R["kernel"][:, ib], np.float64), np.asarray(V["psf"], np.float64)
    rk = {(str(a), int(b)): i for i, (a, b) in enumerate(zip(datasets_of(R), np.asarray(R["row"]))) if r_ok[i]}
    vk = {(str(a), int(b)): i for i, (a, b) in enumerate(zip(datasets_of(V), np.asarray(V["row"]))) if v_ok[i]}
    J = np.nanmedian(np.asarray(R["wcs_jacobian_arcsec"])[:, ib], axis=0)
    if not (J[0, 0] < 0 and J[1, 1] > 0):
        raise RuntimeError(f"unexpected Rubin frame {J.tolist()}")
    return {k: (kern[rk[k]], vpsf[vk[k]]) for k in rk if k in vk}


def cache_keys(p, names):
    z = np.load(p)
    return {k: z[k] for k in names if k in z.files}


# ----------------------------------------------------------------------------- measurement
def item(img, ivar, bad, xy, psf, k, seed):
    return dict(img=np.asarray(img, np.float64), ivar=np.asarray(ivar, np.float64), bad=np.asarray(bad, bool),
                xy=(float(xy[0]), float(xy[1])), psf=psf, upsample=k, seed=seed)


def measure(job):
    # one image, every estimator -> {est: (e1, e2)} (nan on failure), and the raw moments' sigma
    it, estimators = job
    out = {}
    bad, img, k = it["bad"], it["img"], it["upsample"]
    wt = np.where(bad, 0.0, it["ivar"])
    if k > 1:
        h_img, h_bad = pb.upsample(np.where(bad, 0.0, img), k), pb.fine_mask(bad, k)
        h_xy, h_psf = pb.fine_xy(it["xy"], k, img.shape[0]), pb.upsample(it["psf"], k)
    else:
        h_img, h_bad, h_xy, h_psf = img, bad, it["xy"], it["psf"]
    for est in estimators:
        if est == "ngmix":
            e1, e2, _ = pb.ngmix_shape(img, wt, it["xy"], it["psf"], it["seed"])
        else:
            e1, e2, _ = pb.hsm_shape(h_img, h_bad, h_xy, h_psf, est)
        out[est] = (e1, e2)
    return out


_POOL = None


def _pool_map(jobs, workers):
    # one process pool for the whole run (spawning it per batch re-imported GalSim / ngmix and recompiled numba)
    global _POOL
    if workers <= 1 or len(jobs) < 16:
        return [measure(j) for j in jobs]
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn"))
    return list(_POOL.map(measure, jobs, chunksize=16))


def load_dvg(cfg):
    # the trained Gaussian DebVAder (deblend.runs.dvg): (encoder, frozen decoder, run folder, decoder name)
    from dp2_cutouts.deblend import train
    rd = train.run_dir(cfg, "dvg")
    if not (rd / "DONE").exists():
        raise RuntimeError(f"--dvg: {rd} is not a finished run")
    rj = json.loads((rd / "run.json").read_text())
    m, deps = rj["settings"]["model"], rj.get("dependencies") or {}
    dname = str(m.get("decoder") or ("k2" if m.get("option") == "K" else "rubin_vae"))
    d = int(cfg["deblend"]["latent_dim"])
    n_r, b_r, _ = train.sizes(cfg)
    enc = train.load_rubin_encoder(cfg, rd, d)
    dec = train.load_decoder(Path(deps[dname]) / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    return enc, dec, rd, dname


def measure_set(cfg, cache, dset, sp, psfs, k_draws, estimators, workers, max_n=None, chunk=32, redecode=False,
                rubin_vae=False, students=True, seed=0, dvg=None, pgt=None):
    # dvg: load_dvg(cfg) or None; pgt: the pseudo-GT tag (D2 sets only) or None
    # shapes of every image of one evaluation set -> dict of arrays (n, 2) / (n, K, 2) per image kind and estimator
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.evaluate import Campaign
    p = ac.cache_path(cache, dset, sp)
    names = ["rows", "rubin_obs", "rubin_w", "vis_raw", "vis_ivar", "vis_fill", "rubin_teacher", "vis_teacher",
             "z_teacher_mu", "z_A", "z_B", "pos_t_r", "pos_t_e", "meta_snr_i", "meta_rc_offset_x_px",
             "meta_rc_offset_y_px", "sep_arcsec", "meta_partner_vis_mag", "meta_euclid_vis_mag"]
    c = cache_keys(p, names)
    rows = c["rows"].astype(np.int64)
    tag = f"{dset}_{sp}"
    keep = np.array([(tag, int(r)) in psfs for r in rows])
    if max_n:
        keep &= np.arange(len(rows)) < int(max_n)
    idx = np.flatnonzero(keep)
    note(f"{tag}: {len(rows)} galaxies in the cache, {len(idx)} with both true PSFs")
    runs = [r for r in ("A", "B") if f"z_{r}" in c] if students else []
    camp = Campaign(cfg, students=False)
    if rubin_vae and "rvae" not in camp.parts:
        raise RuntimeError("--rubin-vae: no finished Rubin VAE run (deblend.runs.rubin_vae)")
    rv_rng = np.random.default_rng(seed)
    k1e, k1d = camp.parts["k1"]
    k2d = camp.parts["k2"]
    cls, key = (data.D2Batches, "x") if dset == "d2" else (data.D1Batches, "r")
    fields = ("blend",) if dset == "d2" else ("rubin",)
    ds = cls(cfg, sp, int(chunk), False, indices=rows[idx], fields=fields)
    n_r, n_e = int(cfg["rubin"]["stamp_px"]), int(cfg["euclid"]["stamp_px"])
    K = min(int(k_draws), *(c[f"z_{r}"].shape[1] for r in runs)) if runs else int(k_draws)
    kinds = ["rubin_obs", "vis_obs", "rubin_teacher", "vis_teacher"] + [f"{s}_{r}" for r in runs for s in ("rubin", "vis")]
    draws = list(runs)
    if rubin_vae:
        kinds.append("rubin_RV")
        draws.append("RV")
    if dvg is not None:
        kinds += ["rubin_DVG", "rubin_DVGmu"]
        draws.append("DVG")
    pg = None
    if pgt and dset == "d2":
        from dp2_cutouts.deblend.pseudo_gt import PseudoGT
        pg = PseudoGT(cfg, pgt, sp, images=True)
        if not pg.has_images:
            raise RuntimeError(f"pseudo-GT {pgt} {sp}: no stored images")
        has_pg = np.isin(rows[idx], pg.rows)
        note(f"{tag}: {int(has_pg.sum())}/{len(idx)} galaxies with a pseudo-GT ({pgt}, N {pg.N})")
        kinds.append("rubin_PG")
        draws.append("PG")
    out = {f"{kd}_{est}": np.full((len(idx), K, 2) if kd.split("_")[-1] in draws else (len(idx), 2), np.nan)
           for kd in kinds for est in estimators}
    if dvg is not None:
        out["dvg_mu"] = np.full((len(idx), int(cfg["deblend"]["latent_dim"])), np.nan, np.float32)
        out["dvg_lv"] = np.full_like(out["dvg_mu"], np.nan)
    out["vis_raw_sigma_px"] = np.full(len(idx), np.nan)
    pos = 0
    for bi in range(len(ds)):
        x, _ = ds[bi]
        br = np.asarray(ds.rows(bi), int)
        gi = idx[pos:pos + len(br)]
        assert np.array_equal(rows[gi], br), "loader rows out of the cache order"
        cond = x.get(f"{key}_psf")
        jobs, slots = [], []

        def add(kind, j, kk, img, ivar, bad, xy, psf, k):
            jobs.append((item(img, ivar, bad, xy, psf, k, 1000 * int(br[j]) + (kk if kk is not None else 999)),
                         tuple(estimators)))
            slots.append((kind, pos + j, kk))
        # decoded draws of A and B (Rubin i in the input frame of D2, VIS)
        dec = {}
        for r in runs:
            z = c[f"z_{r}"][gi][:, :K].astype(np.float32)
            imr = camp.decode(k2d, z.reshape(-1, z.shape[-1]), camp.sr,
                              None if cond is None else np.repeat(np.asarray(cond), K, 0))
            imr = imr.reshape(len(br), K, n_r, n_r, -1)[..., ac.IB]
            if dset == "d2" and "meta_rc_offset_x_px" in c:
                imr = ac.to_rc_frame(imr, c["meta_rc_offset_x_px"][gi], c["meta_rc_offset_y_px"][gi], axes=(-2, -1))
            imv = camp.decode(k1d, z.reshape(-1, z.shape[-1]), camp.se).reshape(len(br), K, n_e, n_e)
            dec[r] = (imr, imv)
        # Rubin VAE alone (2026-12-04, Anna): the observed Rubin image (D1: the isolated galaxy; D2: the blend) through
        # the frozen Rubin VAE (deblend.runs.rubin_vae), K draws of its posterior q(z | x) decoded by its own decoder,
        # in the frame of its input (the frame of the observation): an isolated-galaxy VAE as an implicit deblender
        if rubin_vae:
            rv_e, rv_d = camp.parts["rvae"]
            mu_, lv_ = camp.post(rv_e, np.asarray(x[f"{key}_in"], np.float32), cond=cond, w=x.get(f"{key}_w"))
            zz = mu_[:, None] + np.exp(0.5 * lv_)[:, None] * rv_rng.standard_normal((len(br), K, mu_.shape[-1]))
            imv_ = camp.decode(rv_d, zz.reshape(-1, mu_.shape[-1]).astype(np.float32), camp.sr,
                               None if cond is None else np.repeat(np.asarray(cond), K, 0))
            dec["RV"] = (np.asarray(imv_).reshape(len(br), K, n_r, n_r, -1)[..., ac.IB], None)
        to_in = (lambda a: ac.to_rc_frame(a, c["meta_rc_offset_x_px"][gi], c["meta_rc_offset_y_px"][gi],
                                          axes=(-2, -1))) if dset == "d2" and "meta_rc_offset_x_px" in c else \
            (lambda a: a)
        # Gaussian DebVAder (2026-12-06): its encoder on the input, its frozen decoder, K2 frame -> input frame;
        # draws seeded per galaxy (default_rng([seed, row, 77]): the same draws at every run)
        if dvg is not None:
            dv_e, dv_d = dvg[0], dvg[1]
            mu_, lv_ = camp.post(dv_e, np.asarray(x[f"{key}_in"], np.float32), cond=cond, w=x.get(f"{key}_w"))
            out["dvg_mu"][pos:pos + len(br)], out["dvg_lv"][pos:pos + len(br)] = mu_, lv_
            eps = np.stack([np.random.default_rng([seed, int(r_), 77]).standard_normal((K, mu_.shape[-1]))
                            for r_ in br])
            zz = np.concatenate([mu_[:, None], mu_[:, None] + np.exp(0.5 * lv_)[:, None] * eps], 1)
            im_ = camp.decode(dv_d, zz.reshape(-1, mu_.shape[-1]).astype(np.float32), camp.sr,
                              None if cond is None else np.repeat(np.asarray(cond), K + 1, 0))
            im_ = to_in(np.asarray(im_).reshape(len(br), K + 1, n_r, n_r, -1)[..., ac.IB])
            dec["DVG"], dec["DVGmu"] = (im_[:, 1:], None), im_[:, 0]
        # pseudo ground truths (generated): K stored draws, decoder units x the Rubin scale, K2 frame -> input frame
        if pg is not None:
            sel = np.flatnonzero(np.isin(br, pg.rows))
            imp = np.full((len(br), K, n_r, n_r), np.nan, np.float32)
            Kp = min(K, pg.N)
            for kk in range(Kp):
                if len(sel):
                    t_ = pg.take(br[sel], np.full(len(sel), kk))["img"][..., ac.IB] * camp.sr[ac.IB]
                    imp[sel, kk] = t_
            dec["PG"] = (to_in(imp), None)
        # redecode (2026-12-03, K2'-Shape / -Moments): the teacher decoded again from the cached z_teacher_mu by the
        # configured K2 / K1 decoders (deblend.runs.k2 / k1), not the images the cache stored
        tdec = None
        if redecode:
            zt = c["z_teacher_mu"][gi].astype(np.float32)
            tr_ = np.asarray(camp.decode(k2d, zt, camp.sr, cond))[..., ac.IB]
            if dset == "d2" and "meta_rc_offset_x_px" in c:
                tr_ = ac.to_rc_frame(tr_[:, None], c["meta_rc_offset_x_px"][gi], c["meta_rc_offset_y_px"][gi],
                                     axes=(-2, -1))[:, 0]
            tdec = (tr_, np.asarray(camp.decode(k1d, zt, camp.se))[..., 0])
        for j, g in enumerate(gi):
            kr, kv = psfs[(tag, int(rows[g]))]
            rw = c["rubin_w"][g][..., ac.IB].astype(np.float64)
            rbad = ~(rw > 0)
            viv = c["vis_ivar"][g].astype(np.float64)
            vbad = ~(viv > 0) | c["vis_fill"][g].astype(bool) | ~np.isfinite(c["vis_raw"][g])
            tr, te = c["pos_t_r"][g], c["pos_t_e"][g]
            nob = np.zeros_like(rbad)
            add("rubin_obs", j, None, np.nan_to_num(c["rubin_obs"][g][..., ac.IB]), rw, rbad, tr, kr, 1)
            add("vis_obs", j, None, np.nan_to_num(c["vis_raw"][g]), viv, vbad, te, kv, 2)
            add("rubin_teacher", j, None, (tdec[0][j] if redecode else c["rubin_teacher"][g][..., ac.IB]), rw, nob, tr,
                kr, 1)
            add("vis_teacher", j, None, (tdec[1][j] if redecode else c["vis_teacher"][g]), viv, np.zeros_like(vbad),
                te, kv, 2)
            for r in runs:
                for kk in range(K):
                    add(f"rubin_{r}", j, kk, dec[r][0][j, kk], rw, nob, tr, kr, 1)
                    add(f"vis_{r}", j, kk, dec[r][1][j, kk], viv, np.zeros_like(vbad), te, kv, 2)
            if rubin_vae:
                for kk in range(K):
                    add("rubin_RV", j, kk, dec["RV"][0][j, kk], rw, nob, tr, kr, 1)
            if dvg is not None:
                add("rubin_DVGmu", j, None, dec["DVGmu"][j], rw, nob, tr, kr, 1)
                for kk in range(K):
                    add("rubin_DVG", j, kk, dec["DVG"][0][j, kk], rw, nob, tr, kr, 1)
            if pg is not None:
                for kk in range(K):
                    if np.isfinite(dec["PG"][0][j, kk]).all():
                        add("rubin_PG", j, kk, dec["PG"][0][j, kk], rw, nob, tr, kr, 1)
            e1, e2, sig, _ = pb.raw_moments(np.nan_to_num(c["vis_raw"][g]), vbad, te)
            out["vis_raw_sigma_px"][pos + j] = sig
        res = _pool_map(jobs, workers)
        for (kind, gpos, kk), r_ in zip(slots, res):
            for est, e in r_.items():
                a = out[f"{kind}_{est}"]
                if kk is None:
                    a[gpos] = e
                else:
                    a[gpos, kk] = e
        pos += len(br)
        note(f"{tag}: batch {bi + 1}/{len(ds)} ({len(jobs)} images)")
    vpsf = np.array([pb.raw_moments(psfs[(tag, int(rows[g]))][1], np.zeros((21, 21), bool), (10.0, 10.0))[2]
                     for g in idx])
    out["vis_psf_sigma_px"] = vpsf
    out["resolution_vis"] = 1.0 - vpsf ** 2 / out["vis_raw_sigma_px"] ** 2
    out["rows"] = rows[idx]
    out["snr_i"] = c["meta_snr_i"][idx].astype(float)
    if dset == "d2":
        nan = np.full(len(idx), np.nan)
        out["sep_arcsec"] = c["sep_arcsec"][idx].astype(float) if "sep_arcsec" in c else nan
        out["contrast"] = (10 ** (-0.4 * (c["meta_partner_vis_mag"][idx].astype(float) -
                                          c["meta_euclid_vis_mag"][idx].astype(float)))
                           if "meta_partner_vis_mag" in c and "meta_euclid_vis_mag" in c else nan)
    out["k_draws"] = np.int64(K)
    if dvg is not None:
        out["dvg_run"] = np.array(str(dvg[2]))
        out["dvg_decoder"] = np.array(str(dvg[3]))
    if pg is not None:
        out["pseudo_gt_tag"] = np.array(str(pgt))
    return out


# ----------------------------------------------------------------------------- analysis
def point(a):
    # (n, 2) or (n, K, 2) -> (n, 2): the mean of the valid draws' shapes (|e| < 1)
    a = np.asarray(a, float)
    if a.ndim == 2:
        return a
    bad = ~(np.hypot(a[..., 0], a[..., 1]) < 1)
    return np.nanmean(np.where(bad[..., None], np.nan, a), axis=1)


def cover(draws, ref, levels=(0.68, 0.90)):
    out = {}
    for j, q in enumerate(("e1", "e2")):
        d, x = draws[..., j], ref[:, j]
        ok = np.isfinite(x) & (np.isfinite(d).sum(1) >= max(4, d.shape[1] // 2))
        res = dict(n=int(ok.sum()))
        for c_ in levels:
            if ok.any():
                lo, hi = np.nanpercentile(d[ok], [50 * (1 - c_), 50 * (1 + c_)], axis=1)
                res[f"cov{int(round(100 * c_))}"] = float(np.mean((x[ok] >= lo) & (x[ok] <= hi)))
        out[q] = res
    return out


def compare(x, y, snr, res, rng, extra=None):
    # y against x per component: overall (bootstrap), by S/N_i and by the VIS resolution; valid = both finite
    ok = np.all(np.isfinite(x), 1) & np.all(np.isfinite(y), 1)
    r = dict(n_valid=int(ok.sum()), failure=float(1 - ok.mean()) if len(ok) else np.nan)
    r["all"] = {q: pb.boot_relation(x[ok, j], y[ok, j], rng) for j, q in enumerate(("e1", "e2"))}
    for name, v, edges in [("by_snr_i", snr, SNR_EDGES), ("by_resolution_vis", res, RES_EDGES)] + (extra or []):
        r[name] = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = ok & (v >= lo) & (v < hi)
            r[name][f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = {
                q: pb.boot_relation(x[s, j], y[s, j], rng, n_boot=200) for j, q in enumerate(("e1", "e2"))}
    return r


def calib_fit(x, y, snr, res):
    # y = alpha x + c per S/N_i x resolution cell (OLS, x noiseless) -> {cell: [(alpha, c) per component]}
    out = {}
    ci, ri = np.digitize(snr, CAL_SNR[1:-1]), np.digitize(res, CAL_RES[1:-1])
    ci = np.where(snr >= CAL_SNR[0], ci, -1)                # below S/N 20: no calibration
    for a in range(len(CAL_SNR) - 1):
        for b in range(len(CAL_RES) - 1):
            s = (ci == a) & (ri == b)
            cell = []
            for j in (0, 1):
                ok = s & np.isfinite(x[:, j]) & np.isfinite(y[:, j])
                cell.append(tuple(float(v) for v in np.polyfit(x[ok, j], y[ok, j], 1)) if ok.sum() >= 15 else (1.0, 0.0))
            out[(a, b)] = cell
    return out


def calib_apply(x, snr, res, fit):
    # NaN below S/N_i 20 (not calibrated: left out of the calibrated comparisons)
    ci, ri = np.digitize(snr, CAL_SNR[1:-1]), np.digitize(res, CAL_RES[1:-1])
    ci = np.where(snr >= CAL_SNR[0], ci, -1)
    out = np.full_like(x, np.nan)
    for (a, b), cell in fit.items():
        s = (ci == a) & (ri == b)
        for j in (0, 1):
            out[s, j] = cell[j][0] * x[s, j] + cell[j][1]
    return out


def analyse(sh, estimators, seed=0):
    rng = np.random.default_rng(seed)
    res = {}
    d1 = next((v for k, v in sh.items() if k.startswith("d1_")), None)
    d2 = next((v for k, v in sh.items() if k.startswith("d2_")), None)
    runs = [r for r in ("A", "B", "RV", "DVG") if d2 is not None and f"rubin_{r}_{estimators[0]}" in d2]
    has_pg = d2 is not None and f"rubin_PG_{estimators[0]}" in d2
    for est in estimators:
        g = lambda S, k: point(S[f"{k}_{est}"])  # noqa: E731
        R = {}
        extra2 = [("by_separation", d2["sep_arcsec"], (0, 1.0, 1.5, 1e9)),
                  ("by_contrast", d2["contrast"], (0, 0.3, 0.6, 1e9))] if d2 is not None else []
        if d1 is not None:
            s1, r1 = d1["snr_i"], d1["resolution_vis"]
            R["D1 Rubin obs vs VIS obs"] = compare(g(d1, "rubin_obs"), g(d1, "vis_obs"), s1, r1, rng)
            R["D1 teacher Rubin vs Rubin obs"] = compare(g(d1, "rubin_teacher"), g(d1, "rubin_obs"), s1, r1, rng)
            R["D1 K1 VIS vs VIS obs"] = compare(g(d1, "vis_teacher"), g(d1, "vis_obs"), s1, r1, rng)
            for r in runs:
                if f"rubin_{r}_{est}" not in d1:
                    continue
                R[f"D1 {r} vs VIS obs"] = compare(g(d1, f"rubin_{r}"), g(d1, "vis_obs"), s1, r1, rng)
                # the true isolated Rubin galaxy (observed, noisy: on y) against the model (2026-12-06)
                R[f"D1 {r} vs Rubin obs"] = compare(g(d1, f"rubin_{r}"), g(d1, "rubin_obs"), s1, r1, rng)
            if f"rubin_DVGmu_{est}" in d1:
                R["D1 DVGmu vs Rubin obs"] = compare(g(d1, "rubin_DVGmu"), g(d1, "rubin_obs"), s1, r1, rng)
        if d2 is not None:
            s2, r2 = d2["snr_i"], d2["resolution_vis"]
            R["D2 teacher Rubin vs VIS obs"] = compare(g(d2, "rubin_teacher"), g(d2, "vis_obs"), s2, r2, rng, extra2)
            R["D2 blend Rubin obs vs VIS obs"] = compare(g(d2, "rubin_obs"), g(d2, "vis_obs"), s2, r2, rng, extra2)
            for r in runs:
                R[f"D2 teacher Rubin vs {r}"] = compare(g(d2, "rubin_teacher"), g(d2, f"rubin_{r}"), s2, r2, rng, extra2)
                R[f"D2 {r} vs VIS obs"] = compare(g(d2, f"rubin_{r}"), g(d2, "vis_obs"), s2, r2, rng, extra2)
                R[f"D2 {r} coverage of teacher Rubin"] = cover(d2[f"rubin_{r}_{est}"], g(d2, "rubin_teacher"))
                R[f"D2 {r} coverage of VIS obs (lower bound)"] = cover(d2[f"rubin_{r}_{est}"], g(d2, "vis_obs"))
                R[f"D2 blend Rubin obs vs {r}"] = compare(g(d2, "rubin_obs"), g(d2, f"rubin_{r}"), s2, r2, rng,
                                                          extra2)
            if f"rubin_DVGmu_{est}" in d2:
                R["D2 DVGmu vs VIS obs"] = compare(g(d2, "rubin_DVGmu"), g(d2, "vis_obs"), s2, r2, rng, extra2)
            # GENERATED references (the K2 pseudo ground truths): never mixed with the observed ones
            if has_pg:
                pgm = g(d2, "rubin_PG")
                R["D2 [generated] PG mean vs VIS obs"] = compare(pgm, g(d2, "vis_obs"), s2, r2, rng, extra2)
                for r in runs:
                    R[f"D2 [generated] PG mean vs {r}"] = compare(pgm, g(d2, f"rubin_{r}"), s2, r2, rng, extra2)
                    R[f"D2 [generated] {r} coverage of PG mean"] = cover(d2[f"rubin_{r}_{est}"], pgm)
                R["D2 [generated] PG coverage of VIS obs (lower bound)"] = cover(d2[f"rubin_PG_{est}"],
                                                                                 g(d2, "vis_obs"))
        # calibrations on half of D1, evaluated on the other half and on D2 (S/N_i >= 20)
        if d1 is not None:
            n1 = len(d1["snr_i"])
            half = np.random.default_rng(seed + 1).permutation(n1) < n1 // 2
            ho = ~half

            def fit_on(kind):
                return calib_fit(g(d1, kind)[half], g(d1, "vis_obs")[half], d1["snr_i"][half],
                                 d1["resolution_vis"][half])
            r1s = [r for r in runs if f"rubin_{r}_{est}" in d1]
            plan = [("common (teacher D1)", fit_on("rubin_teacher"), ["rubin_teacher"] + [f"rubin_{r}" for r in r1s])]
            plan += [(f"model ({r} on D1)", fit_on(f"rubin_{r}"), [f"rubin_{r}"]) for r in r1s]
            for label, fit, kinds in plan:
                C = {"fit": {f"snr{a}_res{b}": v for (a, b), v in fit.items()}, "n_fit": int(half.sum())}
                for kind in kinds:
                    xc = calib_apply(g(d1, kind)[ho], d1["snr_i"][ho], d1["resolution_vis"][ho], fit)
                    C[f"D1 held-out {kind} vs VIS obs"] = compare(xc, g(d1, "vis_obs")[ho], d1["snr_i"][ho],
                                                                  d1["resolution_vis"][ho], rng)
                    if d2 is not None:
                        xc = calib_apply(g(d2, kind), d2["snr_i"], d2["resolution_vis"], fit)
                        C[f"D2 {kind} vs VIS obs"] = compare(xc, g(d2, "vis_obs"), d2["snr_i"], d2["resolution_vis"],
                                                             rng, extra2)
                R[f"calibration {label}"] = C
        res[est] = R
    return res


def _fmt(v, k="R2"):
    if k not in v:
        return "  -  "
    s = f"{v[k]:+.2f}"
    return s + (f" [{v[k + '_ci'][0]:+.2f},{v[k + '_ci'][1]:+.2f}]" if k + "_ci" in v else "")


def print_res(res):
    for est, R in res.items():
        print(f"\n===================== {est} =====================")
        items = [(k, v) for k, v in R.items() if not k.startswith("calibration")]
        for ck, cal in R.items():
            if ck.startswith("calibration"):
                items += [(f"[{ck}] {k}", v) for k, v in cal.items() if isinstance(v, dict) and "all" in v]
        for name, r in items:
            if not isinstance(r, dict) or "all" not in r:
                if "coverage" in name:
                    print(f"  {name}: " + " | ".join(f"{q}: " + ", ".join(f"{k} {v:.2f}" for k, v in r[q].items()
                                                                         if k != "n") for q in r))
                continue
            a = r["all"]
            print(f"  {name}  (n {r['n_valid']}, failures {r['failure']:.3f})")
            print("      all     " + " | ".join(f"{q}: R2 {_fmt(a[q])} slope {_fmt(a[q], 'slope_theil_sen')} "
                                                f"bias {a[q].get('bias', float('nan')):+.3f}" for q in ("e1", "e2")))
            for b, v in r["by_snr_i"].items():
                print(f"      S/N {b:6s}" + " | ".join(f"{q}: n {v[q]['n']} R2 {_fmt(v[q])} slope "
                                                      f"{_fmt(v[q], 'slope_theil_sen')}" for q in ("e1", "e2")))
            for b, v in r["by_resolution_vis"].items():
                print(f"      R2v {b:6s}" + " | ".join(f"{q}: n {v[q]['n']} R2 {_fmt(v[q])} slope "
                                                      f"{_fmt(v[q], 'slope_theil_sen')}" for q in ("e1", "e2")))


def run(cfg, cache, k_draws=16, estimators=("ngmix", "REGAUSS"), workers=None, max_n=None, measure_only=False,
        analyse_only=False, out=None, sets=SETS, tag=None, redecode=False, rubin_vae=False, students=True,
        dvg=False, pgt=None, psf_suffix=None):
    d = pb.out_dir(cfg, out) / "eval"
    d.mkdir(parents=True, exist_ok=True)
    w = int(workers or os.environ.get("SLURM_CPUS_PER_TASK") or 4)
    sfx = f"_{tag}" if tag else ""
    fs = d / f"shapes_eval{sfx}.npz"
    if not analyse_only:
        psfs = psf_maps(d, psf_suffix)
        note(f"{len(psfs)} galaxies with both true PSFs")
        dv = load_dvg(cfg) if dvg else None
        if dv is not None:
            note(f"DVG {dv[2]} (decoder {dv[3]})")
        flat = {}
        for dset, sp in sets:
            if ac.cache_path(cache, dset, sp).exists():
                for k, v in measure_set(cfg, cache, dset, sp, psfs, k_draws, estimators, w, max_n,
                                        redecode=redecode, rubin_vae=rubin_vae, students=students, dvg=dv,
                                        pgt=pgt).items():
                    flat[f"{dset}_{sp}__{k}"] = v
        np.savez_compressed(fs, **flat, estimators=np.asarray(estimators))
        note(f"shapes -> {fs}")
        if measure_only:
            return None
    z = np.load(fs)
    est = tuple(str(e) for e in z["estimators"])
    sh = {}
    for k in z.files:
        if "__" in k:
            s, n = k.split("__", 1)
            sh.setdefault(s, {})[n] = z[k]
    res = analyse(sh, est)
    (d / f"psf_eval{sfx}.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    note(f"-> {d / f'psf_eval{sfx}.json'}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--k-draws", type=int, default=16)
    ap.add_argument("--estimators", nargs="+", default=["ngmix", "REGAUSS"])
    ap.add_argument("--workers", type=int)
    ap.add_argument("--max-n", type=int)
    ap.add_argument("--measure-only", action="store_true")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[], help="config override key=value")
    ap.add_argument("--tag", help="suffix of the output files (psf_eval_<tag>.json)")
    ap.add_argument("--redecode-teacher", action="store_true",
                    help="decode the teacher again from z_teacher_mu with deblend.runs.k2 / k1 (another decoder)")
    ap.add_argument("--rubin-vae", action="store_true",
                    help="also the observed Rubin image through the frozen Rubin VAE (rubin_RV_<est>: K posterior draws)")
    ap.add_argument("--no-students", action="store_true", help="do not decode / measure the cached A / B draws")
    ap.add_argument("--dvg", action="store_true", help="the Gaussian DebVAder (deblend.runs.dvg): rubin_DVG_<est>")
    ap.add_argument("--pseudo-gt", help="pseudo-GT tag: its stored draws of the D2 cache galaxies (rubin_PG_<est>)")
    ap.add_argument("--sets", nargs="+", default=[f"{a}_{b}" for a, b in SETS],
                    help="evaluation sets <d1|d2>_<split> (caches cache_<set>.npz), e.g. d2_holdout d1_holdout")
    ap.add_argument("--psf-suffix", help="true PSF files psf_bands_eval_<suffix>.npz / vis_psf_eval_<suffix>.npz")
    a = ap.parse_args()
    sets = tuple(tuple(v.split("_", 1)) for v in a.sets)
    run(MLConfig.load(a.config, a.set), a.cache, a.k_draws, tuple(a.estimators), a.workers, a.max_n, a.measure_only,
        a.analyse_only, a.out, sets=sets, tag=a.tag, redecode=a.redecode_teacher, rubin_vae=a.rubin_vae,
        students=not a.no_students, dvg=a.dvg, pgt=a.pseudo_gt, psf_suffix=a.psf_suffix)


if __name__ == "__main__":
    main()
