# k2_draws.py
# Anna Preto
# AstroDeep Project
# Probabilistic diagnostic of the teacher K1 -> K2 (2026-12-06, Anna: before using K2 as a generator of pseudo ground
# truths for a DebVAder trained on real blends). On the isolated D1 galaxies of an ab_predict cache (the 3 000 D1 test
# galaxies of ab_eval_B16F), nothing retrained:
#   draws      K independent draws z_k ~ q_K1(z | VIS) (the posterior of K1's encoder; the K2 decoder is deterministic,
#              so the whole stochasticity of the Rubin images comes from that VIS posterior), decoded by K2 (6 bands,
#              Rubin PSF of the object) and by K1's VIS decoder; eps seeded by the D1 row, identical between variants;
#   variants   clean   the VIS stamp as K1 always reads it (D1's own neighbour masks only);
#              masked  the same galaxies with a real D2 neighbour mask added (euclid_fill of a kept D2 target of
#                      --mask-split, matched in VIS size; the D1 and D2 VIS stamps are both centred on the Euclid
#                      target): the masked pixels get weight 0 and a noise draw (Prepare.euclid_w), as D2 inputs. The
#                      Rubin reference stays the true isolated Rubin galaxy. No blend is synthesised.
#   measured   per band (ugrizy) with the true local PSF (psf_bands_eval.npz) and for VIS (vis_psf_eval.npz): ngmix
#              Gaussian model (PSF fitted once per galaxy and band): e1, e2, T (size), centroid, their errors; aperture
#              flux (6 Rubin px, 12 VIS px); on the observation, the image decoded at mu, the mean of the K decoded
#              images, each of the first --shape-draws draws, and --noisy-bands draws with the observation's noise
#              added (draw + N(0, 1/ivar): the posterior predictive of the measured observation, estimator noise
#              included); the same for VIS (--vis-draws);
#   Rubin VAE  (clean, deblend.runs.rubin_vae): compatibility of K1-K2 with the frozen Rubin VAE: K1's latent fed to
#              the Rubin VAE decoder; the Rubin VAE encoder on a K2 draw (noiseless, and with the observation's noise)
#              decoded again; the K2 draw fitted by the Rubin decoder (MAP: 1/2 sum ivar (y - D(z))^2 + 1/2 |z|^2,
#              Adam from the amortised latent, --rvae-steps): how well the frozen decoder represents the pseudo-target.
# Measurement in shards (--shard K/N, one GPU job each), then --analyse merges every shard of the output folder:
#   distinction  property of the mean image | mean of the draws' properties | intra-galaxy spread | inter-galaxy
#                spread | the observation;
#   flux, colours (u-g ... z-y), shapes, sizes, centroids, by the band's own S/N; coverage of the 50/68/90/95 %
#   central intervals of the posterior predictive (draws + the observation's noise: exact for fluxes and colours,
#   ngmix on noisy draws for --noisy-bands, Gaussian with the observation's ngmix errors otherwise), PIT, variance of
#   the z-scores; colour widths (population of single draws against the observed colours with their noise removed);
#   band-to-band correlations (morphology and photometry, between galaxies and between draws); the correlation matrix
#   of morphological and photometric quantities across the draws of one galaxy; origin of the stochasticity (K1's
#   posterior width against VIS S/N, the VIS posterior predictive, the Rubin spread against the residuals);
#   masks: the change against the clean variant by masked VIS flux fraction (K1's clean VIS model), masked pixel
#   fraction, distance of the mask to the centre (in VIS sigma), direction against the major axis, S/N, size, |e|.
# Writes <deblend>/diagnostics/k2_draws/meas_<variant>_<k>of<n>.npz (measurements and latents only, no pixels) and
# k2_draws.json / .md / *.png.
# Usage: python scripts/inspect/k2_draws.py <ML config> --cache DIR [--variant clean|masked] [--shard K/N]
#            [--draws 32] [--shape-draws 32] [--vis-draws 16] [--noisy-bands i] [--rvae-steps 200]
#            [--mask-split val] [--psf-dir DIR] [--workers N] [--max-n N] [--out DIR] [--set KEY=VALUE]
#        python scripts/inspect/k2_draws.py <ML config> --analyse [--out DIR]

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
import teacher_bands as tb  # noqa: E402

BANDS = tb.BANDS
IB = BANDS.index("i")
COLOURS = tb.COLOURS
SNR_B = tb.SNR_B
RADIUS = tb.RADIUS                     # Rubin aperture (px); VIS: twice (0.1" pixels)
LEVELS = (0.50, 0.68, 0.90, 0.95)
# ngmix fields
FIELDS = ("e1", "e2", "T", "dx", "dy", "flux", "se1", "se2", "sT", "sdx", "sdy")
NF = len(FIELDS)
E1, E2, T_, DX, DY, FL, SE1, SE2, ST, SDX, SDY = range(NF)
RV_KINDS = ("rv_obs", "rv_k1", "rv_amort_noisy", "rv_amort_clean", "rv_map")
RV_CHI2 = ("rvae(obs) vs obs", "K2 draw vs obs", "rvae dec(mu_K1) vs obs", "rvae amortised(noisy draw) vs draw",
           "rvae amortised(clean draw) vs draw", "rvae MAP vs draw")
SNR_I = (0, 10, 20, 50, 100, 1e9)
SNR_VIS = (0, 20, 50, 100, 300, 1e9)
PANEL_Q = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97)
T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


lab = tb.lab
nmad = tb.nmad
med = tb.med


# ----------------------------------------------------------------------------- ngmix (one galaxy, one band)
def fit_set(job):
    # the PSF fitted once (3 coelliptic Gaussians), then the PSF-convolved Gaussian on every image of the set (same
    # weight, position, PSF) -> (m, NF), NaN rows on failure. Conventions of psf_benchmark.ngmix_shape (e from g,
    # x column, y row).
    import ngmix
    imgs, wt, xy, psf = job["imgs"], np.asarray(job["wt"], np.float64), job["xy"], np.asarray(job["psf"], np.float64)
    out = np.full((len(imgs), NF), np.nan)
    rng = np.random.default_rng(job["seed"])
    try:
        pc = (psf.shape[0] - 1) / 2
        pobs = ngmix.Observation(psf, weight=np.full(psf.shape, 1.0 / (1e-4 * float(np.max(psf))) ** 2),
                                 jacobian=ngmix.DiagonalJacobian(row=pc, col=pc, scale=1.0))
        jac = ngmix.DiagonalJacobian(row=float(xy[1]), col=float(xy[0]), scale=1.0)
        o0 = ngmix.Observation(np.asarray(imgs[0], np.float64), weight=wt, jacobian=jac, psf=pobs)
        ngmix.runners.PSFRunner(fitter=ngmix.fitting.CoellipFitter(ngauss=3),
                                guesser=ngmix.guessers.CoellipPSFGuesser(rng=rng, ngauss=3), ntry=4).go(obs=o0)
        if not pobs.has_gmix():
            return out
        run = ngmix.runners.Runner(fitter=ngmix.fitting.Fitter(model="gauss"),
                                   guesser=ngmix.guessers.TPSFFluxGuesser(rng=rng, T=4.0), ntry=4)
    except Exception:  # noqa: BLE001
        return out
    for m, img in enumerate(imgs):
        try:
            r = run.go(obs=ngmix.Observation(np.asarray(img, np.float64), weight=wt, jacobian=jac, psf=pobs))
            if r["flags"]:
                continue
            g1, g2 = r["g"]
            e1, e2 = pb.g_to_e(g1, g2)
            if not np.hypot(e1, e2) < 1:
                continue
            g2_ = g1 * g1 + g2 * g2
            fac = 2 * (1 - g2_) / (1 + g2_) ** 2            # de / dg
            pc_ = np.asarray(r.get("pars_cov", np.full((6, 6), np.nan)))
            out[m] = (e1, e2, r["T"], r["pars"][1], r["pars"][0], r["flux"], fac * np.sqrt(pc_[2, 2]),
                      fac * np.sqrt(pc_[3, 3]), np.sqrt(pc_[4, 4]), np.sqrt(pc_[1, 1]), np.sqrt(pc_[0, 0]))
        except Exception:  # noqa: BLE001
            continue
    return out


_POOL = None


def pool_map(jobs, workers):
    global _POOL
    if workers <= 1 or len(jobs) < 8:
        return [fit_set(j) for j in jobs]
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
            os.environ[v] = "1"                             # one thread per worker (inherited at spawn)
        _POOL = ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn"))
    return list(_POOL.map(fit_set, jobs, chunksize=4))


# ----------------------------------------------------------------------------- inputs
def hsm_vis(f, w, xy):
    # adaptive moments of the VIS stamps (sigma in VIS px, e1, e2) for the size matching and the mask geometry
    from dp2_cutouts.pairs.common import moments
    n = len(f)
    sig, e = np.full(n, np.nan), np.full((n, 2), np.nan)
    for j in range(n):
        r = moments(np.nan_to_num(f[j]).astype(np.float64), (w[j] > 0).astype(np.int32), (float(xy[j, 0]),
                                                                                        float(xy[j, 1])))
        if r["ok"]:
            sig[j], e[j] = r["sigma"], (r["e1"], r["e2"])
    return sig, e


def load_patterns(cfg, split, n_pool, rng):
    # real neighbour masks (euclid_fill) of kept D2 targets of the campaign (data.D2Batches selection and target
    # choice), their target's VIS size and the pair separation
    from dp2_cutouts.deblend import data
    cols = list(data.train_columns(cfg, "d2")) + ["sigma_vis_px", "partner_sep_arcsec", "euclid_object_id"]
    ds2 = data.D2Batches(cfg, split, 1, False, fields=("euclid",), meta_columns=cols)
    rows = np.asarray(ds2.rows_all, np.int64)
    rows = np.sort(rng.choice(rows, min(int(n_pool), len(rows)), replace=False))
    m = ds2.st.meta.iloc[rows]
    g = lambda c: m[c].to_numpy(float) if c in m else np.full(len(rows), np.nan)  # noqa: E731
    fill = ds2.st.take("euclid_fill", rows).astype(bool)
    keep = fill.any(axis=(1, 2))
    return dict(rows=rows[keep], fill=fill[keep], sigma=g("sigma_vis_px")[keep], sep=g("partner_sep_arcsec")[keep])


def match_patterns(sig_d1, pat, rng):
    # greedy nearest VIS size (log sigma), without replacement while the pool lasts, the D1 galaxies in random order
    ls = np.log(np.where(pat["sigma"] > 0, pat["sigma"], np.nan))
    out = np.full(len(sig_d1), -1, int)
    used = np.zeros(len(ls), bool)
    have = np.isfinite(ls)
    for j in rng.permutation(len(sig_d1)):
        if used.all():
            used[:] = False
        if np.isfinite(sig_d1[j]) and have.any():
            d = np.abs(ls - np.log(sig_d1[j]))
            d[~have | used] = np.inf
            k = int(np.argmin(d)) if np.isfinite(d).any() else int(rng.choice(np.flatnonzero(~used)))
        else:
            k = int(rng.choice(np.flatnonzero(~used)))
        out[j] = k
        used[k] = True
    return out


def mask_features(need, valid, model, xy, sigma, e):
    # masked pixel fractions, masked share of the (noiseless, clean) VIS model flux, closest masked pixel in VIS
    # sigma, direction of the mask against the galaxy's major axis (cos 2(theta_mask - phi_gal): +1 along it)
    n = need.shape[-1]
    yy, xx = np.indices((n, n))
    r = np.hypot(xx - xy[0], yy - xy[1])
    s = sigma if np.isfinite(sigma) and sigma > 0 else 3.0
    ap = valid & (r <= 3 * s)
    mp = np.clip(model, 0, None)
    tot = float(mp[valid].sum())
    f = dict(frac_pix=float(need.sum() / max(valid.sum(), 1)),
             frac_pix_ap=float((need & ap).sum() / max(ap.sum(), 1)),
             frac_flux=float(mp[need].sum() / tot) if tot > 0 else np.nan,
             dmin_sigma=float(r[need].min() / s) if need.any() else np.nan, cos2_axis=np.nan)
    if need.any() and np.all(np.isfinite(e)) and np.hypot(*e) > 0:
        th = np.arctan2(yy[need].mean() - xy[1], xx[need].mean() - xy[0])
        ph = 0.5 * np.arctan2(e[1], e[0])
        f["cos2_axis"] = float(np.cos(2 * (th - ph)))
    return f


# ----------------------------------------------------------------------------- Rubin VAE MAP fit
def make_map_fitter(dec, scale):
    import jax
    import jax.numpy as jnp
    sc = jnp.asarray(np.asarray(scale, np.float32))

    def loss(z, y, w, c):
        img = dec(z, cond=c) * sc
        return jnp.sum(0.5 * jnp.sum(w * (y - img) ** 2, axis=(1, 2, 3)) + 0.5 * jnp.sum(z * z, axis=1))

    grad = jax.jit(jax.grad(loss))

    def fit(z0, y, w, c, steps, lr=0.05):
        z = jnp.asarray(z0, jnp.float32)
        y, w = jnp.asarray(y, jnp.float32), jnp.asarray(w, jnp.float32)
        c = None if c is None else jnp.asarray(c, jnp.float32)
        m, v = jnp.zeros_like(z), jnp.zeros_like(z)
        for t in range(1, int(steps) + 1):
            g = grad(z, y, w, c)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            a = lr if t <= steps // 2 else lr / 5
            z = z - a * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        return np.asarray(z)
    return fit


# ----------------------------------------------------------------------------- measurement
def chi2_bands(a, ref, w):
    # (B, n, n, C) -> (B, C) chi2 per valid pixel
    ok = w > 0
    num = np.where(ok, w * (a - ref) ** 2, 0.0).sum((1, 2))
    return num / np.maximum(ok.sum((1, 2)), 1)


def measure(cfg, cache, variant="clean", shard=(0, 1), K=32, Ks=32, Kv=16, noisy_bands="i", rvae_steps=200,
            mask_split="val", psf_dir=None, workers=4, max_n=None, chunk=32, seed=0, n_pool=8000, n_panels=8):
    import ab_predict as ap
    from dp2_cutouts.deblend import data, evaluate
    from dp2_cutouts.deblend.compact import euclid_fw
    from dp2_cutouts.ml.debvader_bridge import weights_fingerprint
    tag = "d1_test" if (Path(cache) / "cache_d1_test.npz").exists() else "d1_val"
    dset, sp = tag.split("_")
    c = pe.cache_keys(ac.cache_path(cache, dset, sp), ["rows", "pos_t_r", "pos_t_e", "meta_snr_i"])
    rows_all = c["rows"].astype(np.int64)
    pdir = Path(psf_dir) if psf_dir else pb.out_dir(cfg) / "eval"
    ok_r, kern, rk, vpsf, vk = tb.psf_tables(pdir, tag)
    keep = np.array([int(r) in rk and int(r) in vk for r in rows_all])
    if max_n:
        keep &= np.arange(len(rows_all)) < int(max_n)
    idx_all = np.flatnonzero(keep)
    k_sh, n_sh = shard
    idx = np.array_split(idx_all, int(n_sh))[int(k_sh)]
    note(f"{tag}: {len(rows_all)} galaxies in the cache, {len(idx_all)} with both PSFs; shard {k_sh + 1}/{n_sh}: "
         f"{len(idx)} galaxies, variant {variant}")
    nb_noisy = [BANDS.index(b) for b in noisy_bands]
    camp = evaluate.Campaign(cfg, students=False)
    if "k1" not in camp.parts or "k2" not in camp.parts:
        raise RuntimeError("K1 and K2 must be finished runs (deblend.runs.k1 / k2)")
    k1e, k1d = camp.parts["k1"]
    k2d = camp.parts["k2"]
    rvae = camp.parts.get("rvae") if variant == "clean" and rvae_steps >= 0 else None
    fitter = make_map_fitter(rvae[1], camp.sr) if rvae is not None and rvae_steps > 0 else None
    d = camp.d
    cols = ap.columns(cfg, "d1")
    rows_sh = rows_all[idx]
    ds = data.D1Batches(cfg, sp, int(chunk), False, indices=rows_sh, fields=("rubin",), meta_columns=cols)
    st = ds.st
    vis = ds.prep.vis
    n, n_r, n_e = len(idx), int(cfg["rubin"]["stamp_px"]), int(cfg["euclid"]["stamp_px"])
    meta = st.meta
    gm = lambda col: meta[col].to_numpy(float)[rows_sh] if col in meta else np.full(n, np.nan)  # noqa: E731
    # VIS sizes of every galaxy of the cache (the matching must not depend on the shard)
    rows_k = rows_all[idx_all]
    f_all, iv_all, m_all = (st.take(k_, rows_k) for k_ in ("euclid_flux", "euclid_ivar", "euclid_mask"))
    fill_all = st.take("euclid_fill", rows_k).astype(bool) if "euclid_fill" in st.names() else \
        np.zeros(f_all.shape[:3], bool)
    fe_all, we_all = euclid_fw(f_all, iv_all, m_all, fill_all, vis)
    sig_all, ehsm_all = hsm_vis(fe_all[..., 0], we_all[..., 0], c["pos_t_e"][idx_all])
    del f_all, iv_all, m_all
    pos_in_all = {int(i): j for j, i in enumerate(idx_all)}
    # image panels: a fixed, reproducible set (S/N_i quantiles of the whole sample, identical for both variants)
    snr_all = c["meta_snr_i"][idx_all].astype(float)
    order = np.argsort(np.nan_to_num(snr_all, nan=-1.0))
    panel_rows = {int(rows_all[idx_all[order[min(len(order) - 1, int(q * len(order)))]]])
                  for q in PANEL_Q[:int(n_panels)]}
    panels = []
    sh = np.array([pos_in_all[int(i)] for i in idx])
    pat, pick = None, None
    if variant == "masked":
        rng_p = np.random.default_rng([seed, 11])
        pat = load_patterns(cfg, mask_split, n_pool, rng_p)
        pick_all = match_patterns(sig_all, pat, np.random.default_rng([seed, 12]))
        pick = pick_all[sh]
        note(f"masks: {len(pat['rows'])} D2 {mask_split} patterns, {len(np.unique(pick_all))} used for "
             f"{len(idx_all)} galaxies")
    Kn = Ks
    A = lambda *s: np.full(s, np.nan, np.float32)  # noqa: E731
    out = dict(rows=rows_sh, snr_i=c["meta_snr_i"][idx].astype(float), snr_vis=gm("snr_vis_aper"),
               vis_mag=gm("euclid_vis_mag"), sigma_vis=sig_all[sh], e_vis_hsm=ehsm_all[sh],
               pos_t_r=c["pos_t_r"][idx], pos_t_e=c["pos_t_e"][idx], psf_ok=np.zeros((n, 6), bool),
               F_obs=A(n, 6), sF=A(n, 6), F_mu=A(n, 6), F_mean=A(n, 6), F_draw=A(n, K, 6),
               chi2_null=A(n, 6), chi2_mu=A(n, 6), chi2_mean=A(n, 6), chi2_draw=A(n, 6),
               ng_obs=A(n, 6, NF), ng_mu=A(n, 6, NF), ng_mean=A(n, 6, NF), ng_draw=A(n, Ks, 6, NF),
               ng_noisy=A(n, Kn, len(nb_noisy), NF),
               Fv_obs=A(n), sFv=A(n), Fv_mu=A(n), Fv_draw=A(n, K), chi2_vis_mu=A(n),
               ng_vis_obs=A(n, NF), ng_vis_mu=A(n, NF), ng_vis_mean=A(n, NF), ng_vis_draw=A(n, Kv, NF),
               ng_vis_noisy=A(n, Kv, NF), mu=A(n, d), lv=A(n, d))
    if rvae is not None:
        out.update(chi2_rv=A(n, len(RV_CHI2), 6), F_rv=A(n, len(RV_KINDS), 6), ng_rv=A(n, len(RV_KINDS), NF),
                   rv_mu_noisy=A(n, d), rv_lv_noisy=A(n, d), rv_mu_clean=A(n, d), rv_z_map=A(n, d),
                   rv_mu_obs=A(n, d))
    if variant == "masked":
        out.update(mu_clean=A(n, d), lv_clean=A(n, d), chi2_vis_masked=A(n), pat_row=pat["rows"][pick],
                   pat_sep=pat["sep"][pick], pat_sigma=pat["sigma"][pick],
                   **{k_: A(n) for k_ in ("frac_pix", "frac_pix_ap", "frac_flux", "dmin_sigma", "cos2_axis")})
    yy, xx = np.indices((n_r, n_r))
    ye, xe = np.indices((n_e, n_e))
    pos_of = {int(r): j for j, r in enumerate(rows_sh)}
    t_gpu = t_cpu = t_map = 0.0
    n_map = 0
    for bi in range(len(ds)):
        t0 = time.time()
        x, _ = ds[bi]
        br = np.asarray(ds.rows(bi), np.int64)
        J = np.array([pos_of[int(r)] for r in br])
        B = len(br)
        rng = np.random.default_rng([seed, 7, int(br[0])])
        r_flux, r_w = np.asarray(x["r_flux"], np.float32), np.asarray(x["r_w"], np.float32)
        r_psf = x.get("r_psf")
        f, iv, m = (st.take(k_, br) for k_ in ("euclid_flux", "euclid_ivar", "euclid_mask"))
        own = st.take("euclid_fill", br).astype(bool) if "euclid_fill" in st.names() else np.zeros(f.shape[:3], bool)
        fe, we = euclid_fw(f, iv, m, own, vis)
        valid_e = we[..., 0] > 0
        we_in = we
        if variant == "masked":
            need = pat["fill"][pick[J]] & valid_e
            we_in = np.where(need[..., None], 0.0, we).astype(np.float32)
            e_c = ds.prep.euclid_w(fe, we, rng, filled=False)[0]
            mu_c, lv_c = camp.post(k1e, e_c)
            out["mu_clean"][J], out["lv_clean"][J] = mu_c, lv_c
            vis_c = camp.decode(k1d, mu_c, camp.se)[..., 0]
        e_in = ds.prep.euclid_w(fe, we_in, rng, filled=False)[0]
        mu, lv = camp.post(k1e, e_in)
        out["mu"][J], out["lv"][J] = mu, lv
        eps = np.stack([np.random.default_rng([seed, int(r)]).standard_normal((K, d)) for r in br]).astype(np.float32)
        z = (mu[:, None] + np.exp(0.5 * lv)[:, None] * eps).reshape(B * K, d)
        cond_k = None if r_psf is None else np.repeat(np.asarray(r_psf, np.float32), K, axis=0)
        imgs = camp.decode(k2d, z, camp.sr, cond_k).reshape(B, K, n_r, n_r, 6)
        img_mu = camp.decode(k2d, mu, camp.sr, r_psf)
        img_mean = imgs.mean(1)
        vimg = camp.decode(k1d, z, camp.se)[..., 0].reshape(B, K, n_e, n_e)
        vis_mu = camp.decode(k1d, mu, camp.se)[..., 0]
        vis_mean = vimg.mean(1)
        rv = None
        if rvae is not None:
            rve, rvd = rvae
            mu_o, _ = camp.post(rve, x["r_in"], cond=r_psf, w=r_w)
            y = imgs[:, 0]
            noise = np.where(r_w > 0, rng.standard_normal(y.shape).astype(np.float32) /
                             np.sqrt(np.where(r_w > 0, r_w, 1.0)), 0.0).astype(np.float32)
            in_noisy = ds.prep.rubin_w(y + noise, r_w, rng, filled=False)[0]
            in_clean = ds.prep.rubin_w(y, r_w, rng, filled=True)[0]
            mu_a, lv_a = camp.post(rve, in_noisy, cond=r_psf, w=r_w)
            mu_cl, _ = camp.post(rve, in_clean, cond=r_psf, w=r_w)
            t1 = time.time()
            z_map = fitter(mu_a, y, r_w, r_psf, rvae_steps) if fitter is not None else mu_a
            if bi > 0:                                  # the first batch compiles
                t_map += time.time() - t1
                n_map += B
            rv = [camp.decode(rvd, zz, camp.sr, r_psf) for zz in (mu_o, mu, mu_a, mu_cl, z_map)]
            out["rv_mu_obs"][J], out["rv_mu_noisy"][J], out["rv_lv_noisy"][J] = mu_o, mu_a, lv_a
            out["rv_mu_clean"][J], out["rv_z_map"][J] = mu_cl, z_map
            pairs = [(rv[0], r_flux), (y, r_flux), (rv[1], r_flux), (rv[2], y), (rv[3], y), (rv[4], y)]
            out["chi2_rv"][J] = np.stack([chi2_bands(a, b, r_w) for a, b in pairs], 1)
        t_gpu += time.time() - t0
        t0 = time.time()
        # fluxes, chi2 (vectorised)
        valid_r = r_w > 0
        ap_r = np.stack([np.hypot(xx - p[0], yy - p[1]) <= RADIUS for p in c["pos_t_r"][idx][J]])[..., None] & valid_r
        out["F_obs"][J] = np.where(ap_r, r_flux, 0).sum((1, 2))
        out["sF"][J] = np.sqrt(np.where(ap_r, 1.0 / np.where(valid_r, r_w, 1.0), 0).sum((1, 2)))
        out["F_mu"][J] = np.where(ap_r, img_mu, 0).sum((1, 2))
        out["F_mean"][J] = np.where(ap_r, img_mean, 0).sum((1, 2))
        out["F_draw"][J] = np.einsum("bkxyc,bxyc->bkc", imgs, ap_r.astype(np.float32))
        out["chi2_null"][J] = chi2_bands(np.zeros_like(r_flux), r_flux, r_w)
        out["chi2_mu"][J] = chi2_bands(img_mu, r_flux, r_w)
        out["chi2_mean"][J] = chi2_bands(img_mean, r_flux, r_w)
        out["chi2_draw"][J] = np.mean([chi2_bands(imgs[:, k_], r_flux, r_w) for k_ in range(min(K, 8))], 0)
        if rv is not None:
            out["F_rv"][J] = np.stack([np.where(ap_r, a, 0).sum((1, 2)) for a in rv], 1)
        pe_ = c["pos_t_e"][idx][J]
        ap_e = np.stack([np.hypot(xe - p[0], ye - p[1]) <= 2 * RADIUS for p in pe_]) & valid_e
        fe0 = np.nan_to_num(fe[..., 0])
        out["Fv_obs"][J] = np.where(ap_e, fe0, 0).sum((1, 2))
        out["sFv"][J] = np.sqrt(np.where(ap_e, 1.0 / np.where(valid_e, we[..., 0], 1.0), 0).sum((1, 2)))
        out["Fv_mu"][J] = np.where(ap_e, vis_mu, 0).sum((1, 2))
        out["Fv_draw"][J] = np.einsum("bkxy,bxy->bk", vimg, ap_e.astype(np.float32))
        w_in0 = we_in[..., 0]
        ok_in = w_in0 > 0
        out["chi2_vis_mu"][J] = np.where(ok_in, w_in0 * (fe0 - vis_mu) ** 2, 0).sum((1, 2)) / \
            np.maximum(ok_in.sum((1, 2)), 1)
        if variant == "masked":
            out["chi2_vis_masked"][J] = np.where(need, we[..., 0] * (fe0 - vis_mu) ** 2, 0).sum((1, 2)) / \
                np.maximum(need.sum((1, 2)), 1)
            for jj, j in enumerate(J):
                mf = mask_features(need[jj], valid_e[jj], vis_c[jj], pe_[jj], out["sigma_vis"][j],
                                   out["e_vis_hsm"][j])
                for k_, v_ in mf.items():
                    out[k_][j] = v_
        for jj in range(B):
            if int(br[jj]) in panel_rows:
                pnl = dict(row=int(br[jj]), snr_i=float(out["snr_i"][J[jj]]), vis_mag=float(out["vis_mag"][J[jj]]),
                           vis_obs=fe0[jj], vis_w=w_in0[jj], vis_mean=vis_mean[jj], rubin_obs=r_flux[jj],
                           rubin_w=r_w[jj], k2_mean=img_mean[jj], k2_mu=img_mu[jj], k2_draws=imgs[jj, :3],
                           k2_std=imgs[jj].std(0))
                if variant == "masked":
                    pnl.update(need=need[jj], frac_flux=float(out["frac_flux"][J[jj]]),
                               pat_sep=float(out["pat_sep"][J[jj]]))
                panels.append(pnl)
        # ngmix jobs: one per (galaxy, band), and one VIS set per galaxy
        jobs, slots = [], []
        for jj, j in enumerate(J):
            r_ = int(br[jj])
            pr = rk[r_]
            xy = c["pos_t_r"][idx][j]
            for b in range(6):
                if not ok_r[pr, b] or valid_r[jj, ..., b].sum() < 10:
                    continue
                out["psf_ok"][j, b] = True
                wb = r_w[jj, ..., b]
                ims = [r_flux[jj, ..., b], img_mu[jj, ..., b], img_mean[jj, ..., b]] + \
                    [imgs[jj, k_, ..., b] for k_ in range(min(Ks, K))]
                lay = [("ng_obs", None), ("ng_mu", None), ("ng_mean", None)] + [("ng_draw", k_) for k_ in
                                                                                range(min(Ks, K))]
                if b in nb_noisy:
                    rn = np.random.default_rng([seed, r_, 100 + b])
                    sd = np.where(wb > 0, 1.0 / np.sqrt(np.where(wb > 0, wb, 1.0)), 0.0)
                    for k_ in range(min(Kn, K)):
                        ims.append(imgs[jj, k_, ..., b] + sd * rn.standard_normal(wb.shape))
                        lay.append(("ng_noisy", (k_, nb_noisy.index(b))))
                if rv is not None and b == IB:
                    for q in range(len(RV_KINDS)):
                        ims.append(rv[q][jj, ..., b])
                        lay.append(("ng_rv", q))
                jobs.append(dict(imgs=np.stack(ims).astype(np.float32), wt=wb, xy=xy, psf=kern[pr, b],
                                 seed=1000 * r_ + b))
                slots.append((j, b, lay))
            wv = w_in0[jj]
            rn = np.random.default_rng([seed, r_, 200])
            sdv = np.where(wv > 0, 1.0 / np.sqrt(np.where(wv > 0, wv, 1.0)), 0.0)
            kv = min(Kv, K)
            ims = [fe0[jj], vis_mu[jj], vis_mean[jj]] + [vimg[jj, k_] for k_ in range(kv)] + \
                [vimg[jj, k_] + sdv * rn.standard_normal(wv.shape) for k_ in range(kv)]
            lay = [("ng_vis_obs", None), ("ng_vis_mu", None), ("ng_vis_mean", None)] + \
                [("ng_vis_draw", k_) for k_ in range(kv)] + [("ng_vis_noisy", k_) for k_ in range(kv)]
            jobs.append(dict(imgs=np.stack(ims).astype(np.float32), wt=wv, xy=pe_[jj], psf=vpsf[vk[r_]],
                             seed=1000 * r_ + 99))
            slots.append((j, None, lay))
        for (j, b, lay), res in zip(slots, pool_map(jobs, workers)):
            for (key, sub), row in zip(lay, res):
                if b is None:
                    if sub is None:
                        out[key][j] = row
                    else:
                        out[key][j, sub] = row
                elif key in ("ng_obs", "ng_mu", "ng_mean"):
                    out[key][j, b] = row
                elif key == "ng_draw":
                    out[key][j, sub, b] = row
                elif key == "ng_noisy":
                    out[key][j, sub[0], sub[1]] = row
                elif key == "ng_rv":
                    out[key][j, sub] = row
        t_cpu += time.time() - t0
        note(f"shard {k_sh + 1}/{n_sh}: batch {bi + 1}/{len(ds)} ({len(jobs)} ngmix sets; GPU {t_gpu:.0f} s, "
             f"CPU {t_cpu:.0f} s)")
    out.update(variant=np.array(variant), K=np.int64(K), Ks=np.int64(min(Ks, K)), Kv=np.int64(min(Kv, K)),
               Kn=np.int64(min(Kn, K)), noisy_bands=np.array(list(noisy_bands)), seed=np.int64(seed),
               k1_run=np.array(str(evaluate.train.run_dir(cfg, "k1"))),
               k2_run=np.array(str(evaluate.train.run_dir(cfg, "k2"))),
               k1_fingerprint=np.array(str(weights_fingerprint(k1e))),
               k2_fingerprint=np.array(str(weights_fingerprint(k2d))),
               rvae_run=np.array(str(evaluate.train.run_dir(cfg, "rubin_vae")) if rvae is not None else ""),
               rvae_steps=np.int64(rvae_steps), t_map_per_galaxy=np.float64(t_map / max(n_map, 1)),
               mask_split=np.array(mask_split), cache=np.array(str(cache)))
    return out, panels


# ----------------------------------------------------------------------------- analysis helpers
def rel(x, y):
    # y (reference, noisy) against x (model): R^2 (identity), rho^2, OLS slope of y on x, bias, n
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r = dict(n=int(ok.sum()))
    if len(x) < 10:
        return r
    ss = np.sum((y - y.mean()) ** 2)
    vx = np.var(x)
    r.update(R2=float(1 - np.sum((y - x) ** 2) / ss) if ss > 0 else np.nan,
             rho2=float(np.corrcoef(x, y)[0, 1] ** 2) if vx > 0 else np.nan,
             slope=float(np.cov(x, y)[0, 1] / vx) if vx > 0 else np.nan, bias=float(np.mean(x - y)))
    return r


def cov_gauss(mean, sd, ref):
    # coverage of the central Gaussian intervals mean +- z sd, and the variance of the z-scores (1 if calibrated)
    from scipy.stats import norm
    z = (np.asarray(ref, float) - mean) / sd
    ok = np.isfinite(z) & (np.asarray(sd) > 0)
    z = z[ok]
    r = dict(n=int(len(z)))
    if len(z) < 10:
        return r
    for lv in LEVELS:
        r[f"cov{int(round(100 * lv))}"] = float(np.mean(np.abs(z) <= norm.ppf(0.5 + lv / 2)))
    r["z_var"] = float(np.var(z))
    r["z_nmad2"] = float(nmad(z) ** 2)
    r["z_mean"] = float(np.mean(z))
    return r


def cov_samples(s, ref, rng=None):
    # coverage of the central intervals of samples s (n, K) (empirical quantiles), PIT = fraction of samples below
    # the reference (ties split), fractions of references outside every sample
    s, ref = np.asarray(s, float), np.asarray(ref, float)
    nk = np.isfinite(s).sum(1)
    ok = np.isfinite(ref) & (nk >= max(8, s.shape[1] // 2))
    r = dict(n=int(ok.sum()))
    if r["n"] < 10:
        return r
    s, ref = s[ok], ref[ok]
    for lv in LEVELS:
        lo, hi = np.nanpercentile(s, [50 * (1 - lv), 50 * (1 + lv)], axis=1)
        r[f"cov{int(round(100 * lv))}"] = float(np.mean((ref >= lo) & (ref <= hi)))
    below = np.nansum(s < ref[:, None], 1) + 0.5 * np.nansum(s == ref[:, None], 1)
    pit = below / np.isfinite(s).sum(1)
    r["pit_median"] = float(np.median(pit))
    r["pit_hist"] = [float(v) for v in np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit)]
    r["frac_above_all"] = float(np.mean(pit >= 1))
    r["frac_below_all"] = float(np.mean(pit <= 0))
    return r


def mag(F):
    F = np.asarray(F, float)
    with np.errstate(all="ignore"):
        return np.where(F > 0, -2.5 * np.log10(np.where(F > 0, F, 1.0)), np.nan)


def bins(v, edges):
    return {lab(lo, hi): (v >= lo) & (v < hi) for lo, hi in zip(edges[:-1], edges[1:])}


def quantile_bins(v, q=(0, 1 / 3, 2 / 3, 1)):
    v = np.asarray(v, float)
    e = np.nanquantile(v, q) if np.isfinite(v).any() else np.array([0.0, 1.0])
    e[-1] = np.inf
    return {f"{lo:.3g}-{hi:.3g}" if np.isfinite(hi) else f">={lo:.3g}": (v >= lo) & (v < hi)
            for lo, hi in zip(e[:-1], e[1:])}


def spread(a, axis=1):
    # standard deviation of the finite values along the draws (NaN with fewer than 4)
    a = np.asarray(a, float)
    nk = np.isfinite(a).sum(axis)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.where(nk >= 4, np.nanstd(a, axis=axis, ddof=1), np.nan)


def nanmean_k(a, axis=1):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def predictive(F, sF, rng):
    # draws' aperture fluxes + the observation's Gaussian noise (independent per draw)
    return F + sF[:, None] * rng.standard_normal(F.shape)


# ----------------------------------------------------------------------------- analysis
def load_all(d, variant):
    fs = sorted(Path(d).glob(f"meas_{variant}_*of*.npz"))
    if not fs:
        return None
    zs = [dict(np.load(f, allow_pickle=False)) for f in fs]
    n_sh = {int(str(f.stem).split("of")[-1]) for f in fs}
    out = {}
    for k in zs[0]:
        v0 = zs[0][k]
        out[k] = np.concatenate([z[k] for z in zs]) if (v0.ndim >= 1 and v0.shape[0] == len(zs[0]["rows"])) else v0
    if len(np.unique(out["rows"])) != len(out["rows"]):
        raise RuntimeError(f"{variant}: the same galaxy in two shards")
    out["_shards"] = np.array([f.name for f in fs])
    out["_complete"] = np.array(len(n_sh) == 1 and len(fs) == next(iter(n_sh)))
    return out


def analyse_flux(z, rng):
    Fo, sF, Fm, Fd = z["F_obs"], z["sF"], z["F_mean"], z["F_draw"]
    snr = Fo / sF
    res = {}
    for b, bn in enumerate(BANDS):
        rb = res[bn] = {}
        for k, s in bins(snr[:, b], SNR_B).items():
            if s.sum() < 5:
                rb[k] = dict(n=int(s.sum()))
                continue
            fo, sf, fm, fd = Fo[s, b], sF[s, b], Fm[s, b], Fd[s, :, b]
            pred = predictive(fd, sf, rng)
            q = np.percentile(fd, [5, 50, 95], axis=1)
            intra = spread(fd)
            rb[k] = dict(n=int(s.sum()), sum_ratio_mean_img=float(fm.sum() / fo.sum() - 1),
                         sum_ratio_draw_q05=float(q[0].sum() / fo.sum() - 1),
                         sum_ratio_draw_q95=float(q[2].sum() / fo.sum() - 1),
                         frac_obs_above_draw_q95=float(np.mean(fo > q[2])),
                         intra_rel_median=med(intra / np.abs(fm)), noise_rel_median=med(sf / np.abs(fo)),
                         intra_over_noise_median=med(intra / sf),
                         coverage=cov_samples(pred, fo), gauss=cov_gauss(fm, np.sqrt(intra ** 2 + sf ** 2), fo))
    return res


def analyse_colours(z, rng):
    Fo, sF, Fd, Fm = z["F_obs"], z["sF"], z["F_draw"], z["F_mean"]
    snr = Fo / sF
    res = {}
    for a_, b_ in COLOURS:
        a, b = BANDS.index(a_), BANDS.index(b_)
        lo = np.minimum(snr[:, a], snr[:, b])
        co = mag(Fo[:, a]) - mag(Fo[:, b])
        sc = 1.0857 * np.hypot(sF[:, a] / Fo[:, a], sF[:, b] / Fo[:, b])
        cd = mag(Fd[:, :, a]) - mag(Fd[:, :, b])
        cmi = mag(Fm[:, a]) - mag(Fm[:, b])
        pa, pb_ = predictive(Fd[:, :, a], sF[:, a], rng), predictive(Fd[:, :, b], sF[:, b], rng)
        cp = mag(pa) - mag(pb_)
        rc = res[f"{a_}-{b_}"] = {}
        for k, s in bins(lo, (10, 30, 100, 1e9)).items():
            s = s & np.isfinite(co)
            if s.sum() < 10:
                rc[k] = dict(n=int(s.sum()))
                continue
            cm = nanmean_k(cd[s])
            intra = spread(cd[s])
            var_true = np.var(co[s]) - np.mean(sc[s] ** 2)
            one = cd[s][np.isfinite(cd[s])]
            resid = co[s] - cm
            rc[k] = dict(n=int(s.sum()), R2_mean_of_draws=rel(cm, co[s]).get("R2"),
                         rho2_mean_of_draws=rel(cm, co[s]).get("rho2"), R2_mean_img=rel(cmi[s], co[s]).get("R2"),
                         R2_single_draw=rel(cd[s][:, 0], co[s]).get("R2"),
                         median_offset=med(cm - co[s]), std_obs=float(np.std(co[s])), noise_rms=float(
                             np.sqrt(np.mean(sc[s] ** 2))),
                         std_true_est=float(np.sqrt(var_true)) if var_true > 0 else 0.0,
                         std_pop_single_draws=float(np.std(one)) if len(one) else np.nan,
                         std_between_means=float(np.nanstd(cm)), std_within_median=med(intra),
                         std_within_rms=float(np.sqrt(np.nanmean(intra ** 2))),
                         resid_var_over_expected=float(np.var(resid) / (np.nanmean(intra ** 2) + np.mean(sc[s] ** 2))),
                         missing_std=float(np.sqrt(max(np.var(resid) - np.nanmean(intra ** 2) - np.mean(sc[s] ** 2),
                                                       0.0))),
                         coverage=cov_samples(cp[s], co[s]))
    return res


def analyse_shapes(z):
    o, mi, mm, dr = z["ng_obs"], z["ng_mu"], z["ng_mean"], z["ng_draw"]
    snr = z["F_obs"] / z["sF"]
    res = {}
    for b, bn in enumerate(BANDS):
        rb = res[bn] = {}
        for k, s in bins(snr[:, b], SNR_B).items():
            if s.sum() < 10:
                rb[k] = dict(n=int(s.sum()))
                continue
            r = rb[k] = dict(n=int(s.sum()))
            for qi, q in ((E1, "e1"), (E2, "e2")):
                eo, emd = o[s, b, qi], nanmean_k(dr[s, :, b, qi])
                intra = spread(dr[s, :, b, qi])
                r[q] = dict(R2_mu_img=rel(mi[s, b, qi], eo).get("R2"), R2_mean_img=rel(mm[s, b, qi], eo).get("R2"),
                            R2_mean_of_draws=rel(emd, eo).get("R2"), rho2_mean_of_draws=rel(emd, eo).get("rho2"),
                            slope_mean_of_draws=rel(emd, eo).get("slope"),
                            R2_single_draw=rel(dr[s, 0, b, qi], eo).get("R2"),
                            mean_img_minus_mean_of_draws_rms=float(np.sqrt(np.nanmean((mm[s, b, qi] - emd) ** 2))),
                            within_median=med(intra), obs_err_median=med(o[s, b, SE1 if q == "e1" else SE2]),
                            between_mean_of_draws=float(np.nanstd(emd)), between_obs=float(np.nanstd(eo)),
                            gauss=cov_gauss(emd, np.sqrt(intra ** 2 + o[s, b, SE1 if q == "e1" else SE2] ** 2), eo))
            Tm, To = nanmean_k(dr[s, :, b, T_]), o[s, b, T_]
            good = (To > 0) & (Tm > 0)
            r["size"] = dict(n=int(good.sum()), sqrtT_ratio_median=med(np.sqrt(Tm[good] / To[good])) if good.any()
                             else np.nan, sqrtT_ratio_nmad=nmad(np.sqrt(Tm[good] / To[good])) if good.any() else
                             np.nan, R2_logT=rel(np.log(Tm[good]), np.log(To[good])).get("R2") if good.sum() > 10
                             else np.nan, within_rel_median=med(spread(dr[s, :, b, T_])[good] / Tm[good]),
                             gauss=cov_gauss(Tm, np.sqrt(spread(dr[s, :, b, T_]) ** 2 + o[s, b, ST] ** 2), To))
            cen = {}
            for qi, sq, q in ((DX, SDX, "dx"), (DY, SDY, "dy")):
                cm_ = nanmean_k(dr[s, :, b, qi])
                cen[q] = dict(median_offset_arcsec=med(cm_ - o[s, b, qi]) * 0.2,
                              rms_offset_arcsec=float(np.sqrt(np.nanmean((cm_ - o[s, b, qi]) ** 2))) * 0.2,
                              within_median_arcsec=med(spread(dr[s, :, b, qi])) * 0.2,
                              obs_err_median_arcsec=med(o[s, b, sq]) * 0.2,
                              gauss=cov_gauss(cm_, np.sqrt(spread(dr[s, :, b, qi]) ** 2 + o[s, b, sq] ** 2),
                                              o[s, b, qi]))
            r["centroid"] = cen
    # the posterior predictive of the measured shape, ngmix on draw + noise
    nz = z["ng_noisy"]
    for bi_, bn in enumerate(str(v) for v in z["noisy_bands"]):
        b = BANDS.index(bn)
        for k, s in bins(snr[:, b], SNR_B).items():
            if s.sum() < 10 or "e1" not in res[bn][k]:
                continue
            for qi, q in ((E1, "e1"), (E2, "e2")):
                res[bn][k][q]["noisy_draws"] = cov_samples(nz[s, :, bi_, qi], o[s, b, qi])
                res[bn][k][q]["noisy_minus_noiseless_mean"] = med(nanmean_k(nz[s, :, bi_, qi]) -
                                                                  nanmean_k(z["ng_draw"][s, :, b, qi]))
            res[bn][k]["size"]["noisy_draws"] = cov_samples(nz[s, :, bi_, T_], o[s, b, T_])
    return res


def analyse_bands(z):
    # band-to-band correlations: shapes (between galaxies: obs at S/N_b and S/N_i >= 30, the mean of the draws, one
    # draw; between the draws of a galaxy), photometry (colour-colour between galaxies; log fluxes between draws)
    o, dr = z["ng_obs"], z["ng_draw"]
    snr = z["F_obs"] / z["sF"]
    res = dict(shapes={}, photometry={})
    for b, bn in enumerate(BANDS):
        if b == IB:
            continue
        s = (snr[:, b] >= 30) & (snr[:, IB] >= 30)
        r = res["shapes"][bn] = dict(n=int(s.sum()))
        if s.sum() < 10:
            continue
        for qi, q in ((E1, "e1"), (E2, "e2")):
            md_b, md_i = nanmean_k(dr[s, :, b, qi]), nanmean_k(dr[s, :, IB, qi])
            wc = []
            for j in np.flatnonzero(s):
                a_, c_ = dr[j, :, b, qi], dr[j, :, IB, qi]
                ok = np.isfinite(a_) & np.isfinite(c_)
                if ok.sum() >= 8 and np.std(a_[ok]) > 0 and np.std(c_[ok]) > 0:
                    wc.append(np.corrcoef(a_[ok], c_[ok])[0, 1])
            r[q] = dict(rho2_obs=rel(o[s, b, qi], o[s, IB, qi]).get("rho2"),
                        rho2_mean_of_draws=rel(md_b, md_i).get("rho2"),
                        rho2_single_draw=rel(dr[s, 0, b, qi], dr[s, 0, IB, qi]).get("rho2"),
                        rms_diff_obs=float(np.sqrt(np.nanmean((o[s, b, qi] - o[s, IB, qi]) ** 2))),
                        rms_diff_mean_of_draws=float(np.sqrt(np.nanmean((md_b - md_i) ** 2))),
                        within_corr_median=med(wc))
    Fo, Fd = z["F_obs"], z["F_draw"]
    lfo = mag(Fo)
    lfd = mag(Fd)
    for (a1, b1), (a2, b2) in zip(COLOURS[:-1], COLOURS[1:]):
        ia, ib_, ic = BANDS.index(a1), BANDS.index(b1), BANDS.index(b2)
        s = (snr[:, ia] >= 30) & (snr[:, ib_] >= 30) & (snr[:, ic] >= 30)
        key = f"({a1}-{b1}) vs ({a2}-{b2})"
        if s.sum() < 10:
            res["photometry"][key] = dict(n=int(s.sum()))
            continue
        c1o, c2o = lfo[s, ia] - lfo[s, ib_], lfo[s, ib_] - lfo[s, ic]
        c1d, c2d = lfd[s, :, ia] - lfd[s, :, ib_], lfd[s, :, ib_] - lfd[s, :, ic]
        ok = np.isfinite(c1o) & np.isfinite(c2o)
        okd = np.isfinite(c1d) & np.isfinite(c2d)
        res["photometry"][key] = dict(
            n=int(s.sum()), corr_obs=float(np.corrcoef(c1o[ok], c2o[ok])[0, 1]) if ok.sum() > 10 else np.nan,
            corr_mean_of_draws=float(np.corrcoef(nanmean_k(c1d)[ok], nanmean_k(c2d)[ok])[0, 1]) if ok.sum() > 10
            else np.nan,
            corr_single_draws=float(np.corrcoef(c1d[okd], c2d[okd])[0, 1]) if okd.sum() > 10 else np.nan)
    wc = {}
    s = snr[:, IB] >= 10
    for b, bn in enumerate(BANDS):
        if b == IB:
            continue
        cc = []
        for j in np.flatnonzero(s):
            a_, c_ = lfd[j, :, b], lfd[j, :, IB]
            ok = np.isfinite(a_) & np.isfinite(c_)
            if ok.sum() >= 8 and np.std(a_[ok]) > 0 and np.std(c_[ok]) > 0:
                cc.append(np.corrcoef(a_[ok], c_[ok])[0, 1])
        wc[bn] = med(cc)
    res["photometry"]["within_corr_mag_b_vs_i_median"] = wc
    return res


MP_NAMES = ("mag_i", "g-r", "r-i", "e1_i", "e2_i", "|e|_i", "logT_i", "dx_i", "dy_i")


def mp_vectors(F, ng):
    # (..., 6) aperture fluxes and (..., 6, NF) ngmix -> (..., 9) morphological / photometric quantities
    m = mag(F)
    e1, e2, T = ng[..., IB, E1], ng[..., IB, E2], ng[..., IB, T_]
    with np.errstate(all="ignore"):
        lt = np.where(T > 0, np.log(np.where(T > 0, T, 1.0)), np.nan)
    return np.stack([m[..., IB], m[..., 1] - m[..., 2], m[..., 2] - m[..., 3], e1, e2, np.hypot(e1, e2), lt,
                     ng[..., IB, DX], ng[..., IB, DY]], -1)


def analyse_cov(z):
    # correlation matrix of morphological / photometric quantities across the draws of one galaxy (median over
    # galaxies, by S/N_i), and between galaxies for the observations and the mean of the draws (S/N_i >= 30)
    Ks = int(z["Ks"])
    v = mp_vectors(z["F_draw"][:, :Ks], z["ng_draw"])
    snr_i = z["F_obs"][:, IB] / z["sF"][:, IB]
    res = dict(names=list(MP_NAMES), within={}, between={})
    for k, s in bins(snr_i, (10, 30, 100, 1e9)).items():
        mats = []
        for j in np.flatnonzero(s):
            a = v[j]
            ok = np.all(np.isfinite(a), 1)
            if ok.sum() >= 12:
                a = a[ok]
                sd = a.std(0)
                if np.all(sd > 0):
                    mats.append(np.corrcoef(a.T))
        res["within"][k] = dict(n=len(mats), median=np.median(mats, 0).round(3).tolist() if mats else None)
    vo = mp_vectors(z["F_obs"], z["ng_obs"])
    vm = nanmean_k(v)
    s = (snr_i >= 30) & (z["F_obs"][:, 1] / z["sF"][:, 1] >= 30) & (z["F_obs"][:, 3] / z["sF"][:, 3] >= 30)
    for name, a in (("obs", vo[s]), ("mean_of_draws", vm[s])):
        ok = np.all(np.isfinite(a), 1)
        res["between"][name] = dict(n=int(ok.sum()), corr=np.corrcoef(a[ok].T).round(3).tolist() if ok.sum() > 12
                                    else None)
    return res


def analyse_origin(z):
    # where the stochasticity comes from: K1's posterior width per dimension against the population spread of the
    # posterior means, by VIS S/N; the VIS posterior predictive (is K1 calibrated on its own data?); the Rubin i
    # spread against the residuals
    mu, lv = z["mu"], z["lv"]
    pop = np.std(mu, 0)
    ratio = np.exp(0.5 * lv) / np.where(pop > 0, pop, np.nan)
    kl = 0.5 * np.sum(np.exp(lv) + mu ** 2 - 1 - lv, 1)
    res = dict(latent={}, vis={}, rubin_i={})
    sv = z["snr_vis"] if np.isfinite(z["snr_vis"]).any() else z["Fv_obs"] / z["sFv"]
    active = pop > 0.1
    res["latent"]["active_dims"] = int(active.sum())
    for k, s in bins(sv, SNR_VIS).items():
        if s.sum() < 5:
            continue
        res["latent"][k] = dict(n=int(s.sum()), sigma_post_over_pop_median=float(np.median(ratio[s][:, active])),
                                kl_median=med(kl[s]))
    vo, vd, vn = z["ng_vis_obs"], z["ng_vis_draw"], z["ng_vis_noisy"]
    for k, s in bins(sv, SNR_VIS).items():
        if s.sum() < 10:
            continue
        r = res["vis"][k] = dict(n=int(s.sum()))
        for qi, sq, q in ((E1, SE1, "e1"), (E2, SE2, "e2")):
            md = nanmean_k(vd[s, :, qi])
            r[q] = dict(within_median=med(spread(vd[s, :, qi])), obs_err_median=med(vo[s, sq]),
                        R2_mean_of_draws=rel(md, vo[s, qi]).get("R2"),
                        noisy_draws=cov_samples(vn[s, :, qi], vo[s, qi]))
        fv = z["Fv_draw"][s]
        r["flux"] = dict(within_rel_median=med(spread(fv) / np.abs(nanmean_k(fv))),
                         noise_rel_median=med(z["sFv"][s] / np.abs(z["Fv_obs"][s])),
                         sum_ratio=float(np.nansum(nanmean_k(fv)) / np.nansum(z["Fv_obs"][s]) - 1),
                         coverage=cov_samples(predictive(fv, z["sFv"][s], np.random.default_rng(3)), z["Fv_obs"][s]))
    o, dr = z["ng_obs"], z["ng_draw"]
    snr_i = z["F_obs"][:, IB] / z["sF"][:, IB]
    for k, s in bins(snr_i, SNR_B).items():
        if s.sum() < 10:
            continue
        intra = spread(dr[s, :, IB, E1])
        resid = nanmean_k(dr[s, :, IB, E1]) - o[s, IB, E1]
        err = o[s, IB, SE1]
        ok = np.isfinite(intra) & np.isfinite(resid) & np.isfinite(err)
        res["rubin_i"][k] = dict(
            n=int(ok.sum()), within_rms=float(np.sqrt(np.mean(intra[ok] ** 2))) if ok.any() else np.nan,
            obs_err_rms=float(np.sqrt(np.mean(err[ok] ** 2))) if ok.any() else np.nan,
            resid_rms=float(np.sqrt(np.mean(resid[ok] ** 2))) if ok.any() else np.nan,
            missing_rms=float(np.sqrt(max(np.mean(resid[ok] ** 2) - np.mean(intra[ok] ** 2) - np.mean(err[ok] ** 2),
                                          0))) if ok.any() else np.nan)
    return res


def analyse_rvae(z):
    if "chi2_rv" not in z:
        return None
    snr_i = z["snr_i"]
    res = dict(kinds=list(RV_KINDS), chi2_cases=list(RV_CHI2), by_snr_i={})
    ref_draw = z["ng_draw"][:, 0, IB]
    for k, s in bins(snr_i, SNR_I).items():
        if s.sum() < 5:
            continue
        r = res["by_snr_i"][k] = dict(n=int(s.sum()), chi2_i_median={}, chi2_all_median={}, shapes={}, flux_i={})
        for ci, name in enumerate(RV_CHI2):
            r["chi2_i_median"][name] = med(z["chi2_rv"][s, ci, IB])
            r["chi2_all_median"][name] = med(np.nanmean(z["chi2_rv"][s, ci], 1))
        for q, name in enumerate(RV_KINDS):
            refn = "obs" if name in ("rv_obs", "rv_k1") else "K2 draw"
            ref = z["ng_obs"][s, IB] if refn == "obs" else ref_draw[s]
            Fref = z["F_obs"][s, IB] if refn == "obs" else z["F_draw"][s, 0, IB]
            r["shapes"][name] = dict(ref=refn, e1=rel(z["ng_rv"][s, q, E1], ref[:, E1]).get("R2"),
                                     e2=rel(z["ng_rv"][s, q, E2], ref[:, E2]).get("R2"))
            r["flux_i"][name] = float(np.nansum(z["F_rv"][s, q, IB]) / np.nansum(Fref) - 1)
        r["shapes"]["K2 draw vs obs"] = dict(ref="obs", e1=rel(ref_draw[s, E1], z["ng_obs"][s, IB, E1]).get("R2"),
                                             e2=rel(ref_draw[s, E2], z["ng_obs"][s, IB, E2]).get("R2"))
    res["map_seconds_per_galaxy"] = float(z.get("t_map_per_galaxy", np.nan))
    res["map_steps"] = int(z.get("rvae_steps", -1))
    res["kl_rvae_amortised_noisy_median"] = med(0.5 * np.sum(np.exp(z["rv_lv_noisy"]) + z["rv_mu_noisy"] ** 2 - 1 -
                                                             z["rv_lv_noisy"], 1))
    d_ = z["mu"].shape[1]
    cc = np.corrcoef(z["mu"].T, z["rv_z_map"].T)[:d_, d_:]
    res["latent_corr_K1_vs_rvae"] = float(np.nanmax(np.abs(cc)))
    # the best linear map K1 latent -> Rubin VAE latent (MAP of the K2 draw): R^2 per Rubin VAE dimension, median
    X = np.c_[z["mu"], np.ones(len(z["mu"]))]
    Y = z["rv_z_map"]
    ok = np.all(np.isfinite(X), 1) & np.all(np.isfinite(Y), 1)
    if ok.sum() > 3 * X.shape[1]:
        coef, *_ = np.linalg.lstsq(X[ok], Y[ok], rcond=None)
        r2 = 1 - ((Y[ok] - X[ok] @ coef) ** 2).sum(0) / ((Y[ok] - Y[ok].mean(0)) ** 2).sum(0)
        res["linear_map_K1_to_rvae_R2_median"] = float(np.median(r2))
    return res


def analyse_masks(zc, zm):
    # masked against clean, same galaxies (rows), same eps
    pos = {int(r): j for j, r in enumerate(zc["rows"])}
    jm = np.array([j for j, r in enumerate(zm["rows"]) if int(r) in pos])
    jc = np.array([pos[int(zm["rows"][j])] for j in jm])
    if len(jm) < 10:
        return dict(n=int(len(jm)))
    g = lambda z, k, j: z[k][j]  # noqa: E731
    mu_c, lv_c, mu_m, lv_m = zm["mu_clean"][jm], zm["lv_clean"][jm], zm["mu"][jm], zm["lv"][jm]
    dmu = np.sqrt(np.mean((mu_m - mu_c) ** 2 / np.exp(lv_c), 1))
    kl = 0.5 * np.sum(np.exp(lv_m - lv_c) + (mu_m - mu_c) ** 2 / np.exp(lv_c) - 1 - (lv_m - lv_c), 1)
    width = np.median(np.exp(0.5 * (lv_m - lv_c)), 1)
    eo = g(zc, "ng_obs", jc)[:, IB, :2]
    ec = nanmean_k(g(zc, "ng_draw", jc)[:, :, IB, :2])
    em = nanmean_k(g(zm, "ng_draw", jm)[:, :, IB, :2])
    sc_, sm_ = spread(g(zc, "ng_draw", jc)[:, :, IB, E1]), spread(g(zm, "ng_draw", jm)[:, :, IB, E1])
    Fc, Fm_ = g(zc, "F_mean", jc), g(zm, "F_mean", jm)
    Tc, Tm = nanmean_k(g(zc, "ng_draw", jc)[:, :, IB, T_]), nanmean_k(g(zm, "ng_draw", jm)[:, :, IB, T_])
    cc = [nanmean_k(g(zc, "ng_draw", jc)[:, :, IB, q]) for q in (DX, DY)]
    cm = [nanmean_k(g(zm, "ng_draw", jm)[:, :, IB, q]) for q in (DX, DY)]
    ve_c, ve_m = g(zc, "ng_vis_mu", jc)[:, :2], g(zm, "ng_vis_mu", jm)[:, :2]
    vtrue = g(zc, "ng_vis_obs", jc)[:, :2]
    err_o = g(zc, "ng_obs", jc)[:, IB, SE1]
    snr_i = g(zc, "F_obs", jc)[:, IB] / g(zc, "sF", jc)[:, IB]
    col = lambda z, j, a, b: mag(z["F_mean"][j][:, a]) - mag(z["F_mean"][j][:, b])  # noqa: E731

    def block(s):
        if s.sum() < 10:
            return dict(n=int(s.sum()))
        out = dict(n=int(s.sum()), dmu_over_sigma_median=med(dmu[s]), kl_masked_clean_median=med(kl[s]),
                   width_ratio_median=med(width[s]), chi2_vis_masked_px_median=med(zm["chi2_vis_masked"][jm][s]))
        for qi, q in enumerate(("e1", "e2")):
            out[f"R2_{q}_clean"] = rel(ec[s, qi], eo[s, qi]).get("R2")
            out[f"R2_{q}_masked"] = rel(em[s, qi], eo[s, qi]).get("R2")
            out[f"R2_{q}_masked_vs_clean"] = rel(em[s, qi], ec[s, qi]).get("R2")
            out[f"vis_R2_{q}_masked_vs_truth"] = rel(ve_m[s, qi], vtrue[s, qi]).get("R2")
            out[f"vis_R2_{q}_clean_vs_truth"] = rel(ve_c[s, qi], vtrue[s, qi]).get("R2")
        out["rms_de_i"] = float(np.sqrt(np.nanmean(np.sum((em[s] - ec[s]) ** 2, 1))))
        out["spread_e1_ratio_median"] = med(sm_[s] / sc_[s])
        out["flux_ratio_i_median"] = med(Fm_[s, IB] / Fc[s, IB] - 1)
        out["flux_ratio_by_band_median"] = {bn: med(Fm_[s, b] / Fc[s, b] - 1) for b, bn in enumerate(BANDS)}
        out["d_colour_median"] = {f"{a}-{b}": med(col(zm, jm, BANDS.index(a), BANDS.index(b))[s] -
                                                  col(zc, jc, BANDS.index(a), BANDS.index(b))[s])
                                  for a, b in COLOURS[1:4]}
        with np.errstate(all="ignore"):
            out["sqrtT_ratio_median"] = med(np.sqrt(Tm[s] / Tc[s]))
        out["centroid_shift_rms_arcsec"] = float(np.sqrt(np.nanmean((cm[0][s] - cc[0][s]) ** 2 +
                                                                    (cm[1][s] - cc[1][s]) ** 2))) * 0.2
        sd_m = np.sqrt(sm_[s] ** 2 + err_o[s] ** 2)
        sd_c = np.sqrt(sc_[s] ** 2 + err_o[s] ** 2)
        out["cov_e1_i_clean"] = cov_gauss(ec[s, 0], sd_c, eo[s, 0])
        out["cov_e1_i_masked"] = cov_gauss(em[s, 0], sd_m, eo[s, 0])
        return out
    feats = dict(frac_flux=(zm["frac_flux"][jm], (0, 0.01, 0.03, 0.1, 0.3, 1.01)),
                 frac_pix_ap=(zm["frac_pix_ap"][jm], (0, 0.01, 0.05, 0.15, 0.3, 1.01)),
                 frac_pix=(zm["frac_pix"][jm], (0, 0.02, 0.05, 0.1, 0.2, 1.01)),
                 dmin_sigma=(zm["dmin_sigma"][jm], (0, 1, 2, 3, 5, 1e9)),
                 cos2_axis=(zm["cos2_axis"][jm], (-1.01, -0.5, 0.5, 1.01)),
                 snr_i=(snr_i, SNR_B[1:]), sep_pattern_arcsec=(zm["pat_sep"][jm], (0, 1, 1.5, 2, 3, 1e9)))
    res = dict(n=int(len(jm)), all=block(np.ones(len(jm), bool)), by={})
    for name, (v, e) in feats.items():
        res["by"][name] = {k: block(s) for k, s in bins(v, e).items()}
    res["by"]["sigma_vis"] = {k: block(s) for k, s in quantile_bins(zm["sigma_vis"][jm]).items()}
    res["by"]["abs_e_vis"] = {k: block(s) for k, s in quantile_bins(np.hypot(*zm["e_vis_hsm"][jm].T)).items()}
    res["frac_flux_quantiles"] = [float(v) for v in np.nanpercentile(zm["frac_flux"][jm], [10, 25, 50, 75, 90])]
    return res


def analyse(d):
    zc, zm = load_all(d, "clean"), load_all(d, "masked")
    if zc is None:
        raise SystemExit(f"no clean measurement in {d}")
    rng = np.random.default_rng(1)
    res = dict(n_clean=int(len(zc["rows"])), complete_clean=bool(zc["_complete"]), shards_clean=zc["_shards"].tolist(),
               K=int(zc["K"]), Ks=int(zc["Ks"]), Kv=int(zc["Kv"]), noisy_bands=[str(b) for b in zc["noisy_bands"]],
               k1_run=str(zc["k1_run"]), k2_run=str(zc["k2_run"]), rvae_run=str(zc["rvae_run"]),
               snr_bins=[lab(*e) for e in zip(SNR_B[:-1], SNR_B[1:])])
    note("flux")
    res["flux"] = analyse_flux(zc, rng)
    note("colours")
    res["colours"] = analyse_colours(zc, rng)
    note("shapes, sizes, centroids")
    res["shapes"] = analyse_shapes(zc)
    note("bands")
    res["bands"] = analyse_bands(zc)
    note("covariance")
    res["covariance"] = analyse_cov(zc)
    note("origin")
    res["origin"] = analyse_origin(zc)
    res["chi2"] = {bn: {k: dict(mean_img=med(zc["chi2_mean"][s, b]), mu_img=med(zc["chi2_mu"][s, b]),
                                single_draw=med(zc["chi2_draw"][s, b]), null=med(zc["chi2_null"][s, b]))
                        for k, s in bins(zc["F_obs"][:, b] / zc["sF"][:, b], SNR_B).items() if s.sum() >= 5}
                   for b, bn in enumerate(BANDS)}
    note("Rubin VAE")
    res["rubin_vae"] = analyse_rvae(zc)
    if zm is not None:
        note("masks")
        res["n_masked"] = int(len(zm["rows"]))
        res["complete_masked"] = bool(zm["_complete"])
        res["masks"] = analyse_masks(zc, zm)
        zm2 = dict(zm)
        res["masked_variant"] = dict(flux=analyse_flux(zm2, rng), colours=analyse_colours(zm2, rng),
                                     origin=analyse_origin(zm2))
    return res


# ----------------------------------------------------------------------------- report
def f2(v, fm="{:+.2f}"):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fm.format(v)


def markdown(res):
    L = [f"# K1 -> K2 draws on D1 ({res['n_clean']} galaxies clean"
         + (f", {res.get('n_masked')} masked" if "n_masked" in res else "") + ")", "",
         f"K = {res['K']} draws (shapes on {res['Ks']}, VIS on {res['Kv']}), noisy draws in "
         f"{','.join(res['noisy_bands'])}. K1 {res['k1_run']}, K2 {res['k2_run']}.", ""]
    if not res["complete_clean"]:
        L.append("**Incomplete: not every clean shard is there.**\n")
    sb = res["snr_bins"]
    L += ["## Flux (aperture): mean image sum ratio | draws q05 / q95 sum ratio | obs > q95 | intra / noise | "
          "cov68 / cov90 (predictive)", "", "| band | " + " | ".join(f"S/N {k}" for k in sb) + " |",
          "|---|" + "---|" * len(sb)]
    for bn in BANDS:
        cells = []
        for k in sb:
            v = res["flux"][bn].get(k, {})
            if "sum_ratio_mean_img" not in v:
                cells.append("–")
                continue
            cv = v["coverage"]
            cells.append(f"{f2(v['sum_ratio_mean_img'])} \\| {f2(v['sum_ratio_draw_q05'])}/"
                         f"{f2(v['sum_ratio_draw_q95'])} \\| {f2(v['frac_obs_above_draw_q95'], '{:.2f}')} \\| "
                         f"{f2(v['intra_over_noise_median'], '{:.2f}')} \\| {f2(cv.get('cov68'), '{:.2f}')}/"
                         f"{f2(cv.get('cov90'), '{:.2f}')} (n {v['n']})")
        L.append(f"| {bn} | " + " | ".join(cells) + " |")
    L += ["", "## Colours (both bands S/N >= lower bound): R2 mean of draws | R2 mean image | true std (noise "
          "removed) | std of single draws (population) | within-galaxy std | resid var / expected | cov68 / cov90", "",
          "| colour | S/N | R2 draws | R2 mean img | std true | std pop draws | std within | resid/exp | cov68/90 "
          "| n |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for cn, rc in res["colours"].items():
        for k, v in rc.items():
            if "R2_mean_of_draws" not in v:
                continue
            cv = v["coverage"]
            L.append(f"| {cn} | {k} | {f2(v['R2_mean_of_draws'])} | {f2(v['R2_mean_img'])} | "
                     f"{f2(v['std_true_est'], '{:.3f}')} | {f2(v['std_pop_single_draws'], '{:.3f}')} | "
                     f"{f2(v['std_within_median'], '{:.3f}')} | {f2(v['resid_var_over_expected'], '{:.2f}')} | "
                     f"{f2(cv.get('cov68'), '{:.2f}')}/{f2(cv.get('cov90'), '{:.2f}')} | {v['n']} |")
    L += ["", "## Shapes (ngmix, true PSF): R2 e1/e2 of mu image | mean image | mean of draws | one draw; within "
          "std / obs error; cov68 / cov90 (Gaussian, obs errors)", "",
          "| band | S/N | R2 mu img | R2 mean img | R2 mean draws | R2 one draw | within / obs err | cov68/90 e1 | "
          "noisy draws cov68/90 e1 | n |", "|---|---|---|---|---|---|---|---|---|---|"]
    for bn in BANDS:
        for k in sb:
            v = res["shapes"][bn].get(k, {})
            if "e1" not in v:
                continue
            a, b = v["e1"], v["e2"]
            nz = a.get("noisy_draws", {})
            L.append(f"| {bn} | {k} | {f2(a['R2_mu_img'])}/{f2(b['R2_mu_img'])} | {f2(a['R2_mean_img'])}/"
                     f"{f2(b['R2_mean_img'])} | {f2(a['R2_mean_of_draws'])}/{f2(b['R2_mean_of_draws'])} | "
                     f"{f2(a['R2_single_draw'])}/{f2(b['R2_single_draw'])} | {f2(a['within_median'], '{:.3f}')}/"
                     f"{f2(a['obs_err_median'], '{:.3f}')} | {f2(a['gauss'].get('cov68'), '{:.2f}')}/"
                     f"{f2(a['gauss'].get('cov90'), '{:.2f}')} | {f2(nz.get('cov68'), '{:.2f}')}/"
                     f"{f2(nz.get('cov90'), '{:.2f}')} | {v['n']} |")
    L += ["", "## Size and centroid (i band): sqrt(T_draws / T_obs) median (NMAD), R2 log T, within rel. spread; "
          "centroid rms offset / within / obs error (arcsec), cov68", "",
          "| S/N_i | size ratio | R2 logT | within | cov68 T | centroid rms | within | obs err | cov68 dx |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in sb:
        v = res["shapes"]["i"].get(k, {})
        if "size" not in v:
            continue
        s_, c_ = v["size"], v["centroid"]["dx"]
        L.append(f"| {k} | {f2(s_['sqrtT_ratio_median'], '{:.2f}')} ({f2(s_['sqrtT_ratio_nmad'], '{:.2f}')}) | "
                 f"{f2(s_['R2_logT'])} | {f2(s_['within_rel_median'], '{:.3f}')} | "
                 f"{f2(s_['gauss'].get('cov68'), '{:.2f}')} | {f2(c_['rms_offset_arcsec'], '{:.3f}')} | "
                 f"{f2(c_['within_median_arcsec'], '{:.3f}')} | {f2(c_['obs_err_median_arcsec'], '{:.3f}')} | "
                 f"{f2(c_['gauss'].get('cov68'), '{:.2f}')} |")
    L += ["", "## Band-to-band (S/N_b and S/N_i >= 30): rho2 of e1_b vs e1_i obs | mean of draws | one draw; "
          "median correlation between draws", "", "| band | obs | mean draws | one draw | within corr |",
          "|---|---|---|---|---|"]
    for bn, v in res["bands"]["shapes"].items():
        if "e1" in v:
            a = v["e1"]
            L.append(f"| {bn} | {f2(a['rho2_obs'], '{:.2f}')} | {f2(a['rho2_mean_of_draws'], '{:.2f}')} | "
                     f"{f2(a['rho2_single_draw'], '{:.2f}')} | {f2(a['within_corr_median'], '{:.2f}')} |")
    L += ["", "Colour-colour correlations (S/N >= 30 in the three bands): obs | mean of draws | single draws", ""]
    for kk, v in res["bands"]["photometry"].items():
        if isinstance(v, dict) and "corr_obs" in v:
            L.append(f"- {kk}: {f2(v['corr_obs'])} | {f2(v['corr_mean_of_draws'])} | {f2(v['corr_single_draws'])} "
                     f"(n {v['n']})")
    wc = res["bands"]["photometry"].get("within_corr_mag_b_vs_i_median", {})
    L.append("- correlation of mag_b with mag_i between the draws of a galaxy (median): " +
             ", ".join(f"{b} {f2(v, '{:.2f}')}" for b, v in wc.items()))
    cv = res["covariance"]
    L += ["", f"## Correlations across the draws of one galaxy ({', '.join(cv['names'])}), median matrix", ""]
    for k, v in cv["within"].items():
        if v["median"] is not None:
            L.append(f"S/N_i {k} (n {v['n']}):")
            L.append("```")
            L += ["        " + " ".join(f"{n_:>7s}" for n_ in cv["names"])] + \
                [f"{cv['names'][i]:>7s} " + " ".join(f"{x:+7.2f}" for x in row) for i, row in enumerate(v["median"])]
            L.append("```")
    o = res["origin"]
    L += ["", "## Origin of the stochasticity", "",
          f"K1 latent: {o['latent'].get('active_dims')} active dimensions; posterior sigma / population std "
          "(median) and KL by VIS S/N:", ""]
    for k, v in o["latent"].items():
        if isinstance(v, dict):
            L.append(f"- VIS S/N {k}: {f2(v['sigma_post_over_pop_median'], '{:.3f}')}, "
                     f"KL {f2(v['kl_median'], '{:.1f}')} (n {v['n']})")
    L += ["", "VIS posterior predictive (K1 on its own data): within-galaxy std of e1 / obs error | cov68 / cov90 of "
          "e1 among the noisy VIS draws | VIS flux cov68 / cov90", ""]
    for k, v in o["vis"].items():
        a = v["e1"]
        nz = a["noisy_draws"]
        fc = v["flux"]["coverage"]
        L.append(f"- VIS S/N {k}: {f2(a['within_median'], '{:.3f}')} / {f2(a['obs_err_median'], '{:.3f}')} | "
                 f"{f2(nz.get('cov68'), '{:.2f}')} / {f2(nz.get('cov90'), '{:.2f}')} | "
                 f"{f2(fc.get('cov68'), '{:.2f}')} / {f2(fc.get('cov90'), '{:.2f}')} (n {v['n']})")
    L += ["", "Rubin i, e1: rms within-galaxy spread | obs error | residual of the mean of draws | missing (residual "
          "not explained by spread + noise)", ""]
    for k, v in o["rubin_i"].items():
        L.append(f"- S/N_i {k}: {f2(v['within_rms'], '{:.3f}')} | {f2(v['obs_err_rms'], '{:.3f}')} | "
                 f"{f2(v['resid_rms'], '{:.3f}')} | {f2(v['missing_rms'], '{:.3f}')} (n {v['n']})")
    rv = res.get("rubin_vae")
    if rv:
        L += ["", "## Compatibility with the frozen Rubin VAE (chi2 per pixel, i band, median; R2 e1/e2 i band)", "",
              "| S/N_i | " + " | ".join(rv["chi2_cases"]) + " |", "|---|" + "---|" * len(rv["chi2_cases"])]
        for k, v in rv["by_snr_i"].items():
            L.append(f"| {k} | " + " | ".join(f2(v['chi2_i_median'][c_], '{:.2f}') for c_ in rv["chi2_cases"]) + " |")
        first = rv["by_snr_i"][next(iter(rv["by_snr_i"]))]["shapes"]
        L += ["", "| S/N_i | " + " | ".join(f"{n_} (vs {first[n_]['ref']})"
                                             for n_ in list(RV_KINDS) + ["K2 draw vs obs"]) + " |",
              "|---|" + "---|" * (len(RV_KINDS) + 1)]
        for k, v in rv["by_snr_i"].items():
            L.append(f"| {k} | " + " | ".join(f"{f2(v['shapes'][n_]['e1'])}/{f2(v['shapes'][n_]['e2'])}"
                                              for n_ in list(RV_KINDS) + ["K2 draw vs obs"]) + " |")
        L += ["", "Flux i (sum ratio - 1 against its reference): " + "; ".join(
            f"{k}: " + ", ".join(f"{n_} {f2(x)}" for n_, x in v["flux_i"].items()) for k, v in rv["by_snr_i"].items()),
            "", f"Largest |correlation| between a K1 latent dimension and a Rubin VAE MAP dimension: "
            f"{f2(rv['latent_corr_K1_vs_rvae'], '{:.2f}')}; R2 of the best linear map K1 latent -> Rubin VAE latent "
            f"(median over dimensions): {f2(rv.get('linear_map_K1_to_rvae_R2_median'), '{:.2f}')}",
            "", f"MAP fit: {rv['map_steps']} steps, {f2(rv['map_seconds_per_galaxy'], '{:.4f}')} GPU s per galaxy "
            "and draw (compilation excluded)"]
    m = res.get("masks")
    if m and "all" in m:
        L += ["", f"## Masks (real D2 neighbour masks on the same galaxies, n = {m['n']}; masked VIS flux fraction "
              f"q10/25/50/75/90 = {', '.join(f'{v:.3f}' for v in m['frac_flux_quantiles'])})", "",
              "| feature | bin | n | dmu/sigma | width ratio | R2 e1 clean / masked | R2 e1 masked vs clean "
              "| rms de_i | flux i | sqrtT | centroid shift \" | cov68 e1 clean/masked | VIS R2 e1 masked |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

        def row(name, k, v):
            if "dmu_over_sigma_median" not in v:
                return f"| {name} | {k} | {v['n']} |" + " – |" * 10
            return (f"| {name} | {k} | {v['n']} | {f2(v['dmu_over_sigma_median'], '{:.2f}')} | "
                    f"{f2(v['width_ratio_median'], '{:.2f}')} | {f2(v['R2_e1_clean'])} / {f2(v['R2_e1_masked'])} | "
                    f"{f2(v['R2_e1_masked_vs_clean'])} | {f2(v['rms_de_i'], '{:.3f}')} | "
                    f"{f2(v['flux_ratio_i_median'])} | {f2(v['sqrtT_ratio_median'], '{:.2f}')} | "
                    f"{f2(v['centroid_shift_rms_arcsec'], '{:.3f}')} | "
                    f"{f2(v['cov_e1_i_clean'].get('cov68'), '{:.2f}')} / "
                    f"{f2(v['cov_e1_i_masked'].get('cov68'), '{:.2f}')} | {f2(v['vis_R2_e1_masked_vs_truth'])} |")
        L.append(row("all", "", m["all"]))
        for name, bb in m["by"].items():
            for k, v in bb.items():
                L.append(row(name, k, v))
    return "\n".join(L) + "\n"


def figures(res, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lv = [int(round(100 * v)) for v in LEVELS]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for bn in BANDS:
        xs, ys = [], []
        for k in res["snr_bins"]:
            v = res["flux"][bn].get(k, {}).get("coverage", {})
            if "cov68" in v:
                xs.append(k)
                ys.append([v[f"cov{x}"] for x in lv])
        for k_, y in zip(xs, ys):
            ax[0].plot(lv, y, "o-", lw=0.8, ms=3, label=f"{bn} {k_}" if k_ in ("10-30", "30-100") else None)
    for cn, rc in res["colours"].items():
        for k, v in rc.items():
            cv = v.get("coverage", {})
            if "cov68" in cv:
                ax[1].plot(lv, [cv[f"cov{x}"] for x in lv], "o-", lw=0.8, ms=3, label=f"{cn} {k}")
    for bn in BANDS:
        for k in ("10-30", "30-100", ">=100"):
            v = res["shapes"][bn].get(k, {}).get("e1", {})
            g = v.get("gauss", {})
            if "cov68" in g:
                ax[2].plot(lv, [g[f"cov{x}"] for x in lv], "o-", lw=0.8, ms=3, label=f"{bn} {k}")
            nz = v.get("noisy_draws", {})
            if "cov68" in nz:
                ax[2].plot(lv, [nz[f"cov{x}"] for x in lv], "s--", lw=1.2, ms=4, label=f"{bn} {k} noisy draws")
    for a, t in zip(ax, ("Flux (draws + obs noise)", "Colours (draws + obs noise)", "e1 (Gaussian / noisy draws)")):
        a.plot([40, 100], [0.4, 1.0], color="0.5", lw=0.8)
        a.plot(lv, [x / 100 for x in lv], "k:", lw=1)
        a.set_xlabel("nominal central interval (%)")
        a.set_ylabel("empirical coverage")
        a.set_title(t)
        a.set_ylim(0, 1)
        a.legend(fontsize=5, ncol=2)
    fig.suptitle("K1 -> K2 draws on D1: coverage of the posterior predictive")
    fig.tight_layout()
    fig.savefig(d / "k2_draws_coverage.png", dpi=130)
    plt.close(fig)
    # colour widths
    fig, ax = plt.subplots(1, 1, figsize=(9, 4.2))
    names, rows = [], []
    for cn, rc in res["colours"].items():
        for k, v in rc.items():
            if "std_true_est" in v:
                names.append(f"{cn}\n{k}")
                rows.append([v["std_true_est"], v["std_pop_single_draws"], v["std_between_means"],
                             v["std_within_median"], v["missing_std"]])
    if rows:
        rows = np.array(rows, float)
        x = np.arange(len(names))
        for i, (lbl, c_) in enumerate(zip(("observed (noise removed)", "single draws (population)",
                                           "means of draws (between galaxies)", "within a galaxy (median)",
                                           "missing (resid - within - noise)"),
                                          ("k", "C0", "C1", "C2", "C3"))):
            ax.bar(x + (i - 2) * 0.16, rows[:, i], 0.16, color=c_, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=6)
        ax.set_ylabel("std of the colour (mag)")
        ax.legend(fontsize=7)
        ax.set_title("Colour widths: does K2 generate average colours?")
    fig.tight_layout()
    fig.savefig(d / "k2_draws_colours.png", dpi=130)
    plt.close(fig)
    m = res.get("masks")
    if m and "by" in m:
        fig, ax = plt.subplots(1, 4, figsize=(17, 4))
        for a, feat in zip(ax, ("frac_flux", "dmin_sigma", "snr_i", "sigma_vis")):
            bb = m["by"][feat]
            ks = [k for k, v in bb.items() if "rms_de_i" in v]
            x = np.arange(len(ks))
            a.plot(x, [bb[k]["R2_e1_clean"] for k in ks], "o-", label="R2 e1 clean vs obs")
            a.plot(x, [bb[k]["R2_e1_masked"] for k in ks], "s-", label="R2 e1 masked vs obs")
            a.plot(x, [bb[k]["rms_de_i"] for k in ks], "^-", label="rms |de_i| masked - clean")
            a.plot(x, [bb[k]["flux_ratio_i_median"] for k in ks], "v-", label="flux i masked / clean - 1")
            a.plot(x, [bb[k]["dmu_over_sigma_median"] / 10 for k in ks], "d-", label="dmu / sigma / 10")
            a.set_xticks(x)
            a.set_xticklabels(ks, fontsize=7, rotation=20)
            a.set_title(feat)
            a.axhline(0, color="0.6", lw=0.8)
        ax[0].legend(fontsize=7)
        fig.suptitle("Real D2 masks on D1 galaxies: K1 -> K2 against the clean input")
        fig.tight_layout()
        fig.savefig(d / "k2_draws_masks.png", dpi=130)
        plt.close(fig)


def summary_figure(res, d):
    # fluxes, shapes, sizes, band-to-band correlations and PIT histograms on one page
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sb = res["snr_bins"]
    x = np.arange(len(sb))
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    for bn in BANDS:
        v = [res["flux"][bn].get(k, {}) for k in sb]
        y = [a.get("sum_ratio_mean_img", np.nan) for a in v]
        lo = [a.get("sum_ratio_draw_q05", np.nan) for a in v]
        hi = [a.get("sum_ratio_draw_q95", np.nan) for a in v]
        ln, = ax[0, 0].plot(x, y, "o-", label=bn)
        ax[0, 0].fill_between(x, lo, hi, color=ln.get_color(), alpha=0.12)
        r_m = [res["shapes"][bn].get(k, {}).get("e1", {}).get("R2_mean_of_draws", np.nan) for k in sb]
        r_1 = [res["shapes"][bn].get(k, {}).get("e1", {}).get("R2_single_draw", np.nan) for k in sb]
        ax[0, 1].plot(x, r_m, "o-", color=ln.get_color(), label=f"{bn} mean of draws")
        ax[0, 1].plot(x, r_1, "x:", color=ln.get_color())
        sz = [res["shapes"][bn].get(k, {}).get("size", {}).get("sqrtT_ratio_median", np.nan) for k in sb]
        ax[0, 2].plot(x, sz, "o-", color=ln.get_color(), label=bn)
    ax[0, 0].set_ylabel("sum F_K2 / sum F_obs - 1 (mean image; band: draws q05-q95)")
    ax[0, 1].set_ylabel("R2 e1 vs obs (o mean of draws, x one draw)")
    ax[0, 1].set_ylim(-1, 1)
    ax[0, 2].set_ylabel("median sqrt(T_K2 / T_obs) (ngmix)")
    for a in ax[0]:
        a.set_xticks(x)
        a.set_xticklabels(sb, fontsize=7)
        a.set_xlabel("S/N of the band (observation)")
        a.axhline(0 if a is not ax[0, 2] else 1, color="0.6", lw=0.8)
        a.legend(fontsize=6, ncol=2)
    bs = [b for b, v in res["bands"]["shapes"].items() if "e1" in v]
    xb = np.arange(len(bs))
    for i, (key, lbl) in enumerate((("rho2_obs", "obs"), ("rho2_mean_of_draws", "mean of draws"),
                                    ("rho2_single_draw", "one draw"))):
        ax[1, 0].bar(xb + (i - 1) * 0.25, [res["bands"]["shapes"][b]["e1"][key] for b in bs], 0.25, label=lbl)
    ax[1, 0].set_xticks(xb)
    ax[1, 0].set_xticklabels(bs)
    ax[1, 0].set_ylabel("rho2(e1_b, e1_i), S/N >= 30")
    ax[1, 0].legend(fontsize=7)
    ax[1, 0].set_title("Band-to-band shape correlation")
    pits = []
    for bn in ("u", "g", "i", "y"):
        for k in ("5-10", "10-30", "30-100"):
            h = res["flux"][bn].get(k, {}).get("coverage", {}).get("pit_hist")
            if h:
                pits.append((f"flux {bn} {k}", h))
    for cn in ("u-g", "g-r", "r-i"):
        for k in ("10-30", "30-100"):
            h = res["colours"].get(cn, {}).get(k, {}).get("coverage", {}).get("pit_hist")
            if h:
                pits.append((f"{cn} {k}", h))
    ctr = np.arange(10) / 10 + 0.05
    for lbl, h in pits[:8]:
        ax[1, 1].plot(ctr, h, "o-", ms=3, label=lbl)
    for bn in res["noisy_bands"]:
        for k in ("10-30", "30-100", ">=100"):
            h = res["shapes"][bn].get(k, {}).get("e1", {}).get("noisy_draws", {}).get("pit_hist")
            if h:
                ax[1, 2].plot(ctr, h, "o-", ms=3, label=f"e1 {bn} {k} (noisy draws)")
    for a, t in ((ax[1, 1], "PIT of the observed flux / colour"), (ax[1, 2], "PIT of the observed e1")):
        a.axhline(0.1, color="k", ls=":", lw=1)
        a.set_xlabel("PIT (fraction of predictive draws below the observation)")
        a.set_ylabel("fraction of galaxies")
        a.set_title(t + " (flat = calibrated)")
        a.legend(fontsize=6)
    fig.suptitle(f"K1 -> K2, {res['K']} draws per galaxy, {res['n_clean']} isolated D1 galaxies")
    fig.tight_layout()
    fig.savefig(d / "k2_draws_summary.png", dpi=130)
    plt.close(fig)


def _stretch(a, s):
    return np.arcsinh(np.asarray(a, float) / s)


def image_panels(d):
    # one PNG per panel galaxy (pixels: stays on Jean Zay, sent to W&B only with DP2_WANDB_IMAGES=1): the VIS row
    # (observed, masked input and mask, K1's VIS mean of draws), then u, g, r, i, z, y and a g/r/i composite:
    # observed Rubin | K2 mean of draws | K2 decoded at mu | 3 draws | pixel std of the draws | obs - mean |
    # (obs - mean) / sigma, and the same for the masked input. One arcsinh stretch per band row (softening = the sky
    # sigma of that band), shared by every image of the row; residuals linear, diverging, +-5 sky sigma; normalised
    # residuals +-5. Units: the Rubin / VIS stamp fluxes as stored (decoder outputs x scale), not renormalised.
    fs = sorted((Path(d) / "panels").glob("panels_*.npz"))
    if not fs:
        return []
    P = {"clean": {}, "masked": {}}
    for f in fs:
        var = f.stem.split("_")[1]
        z = np.load(f)
        for k in z.files:
            row, key = k.split("__", 1)
            P[var].setdefault(int(row), {})[key] = z[k]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = []
    for row, c in sorted(P["clean"].items()):
        m = P["masked"].get(row)
        cols = ["Rubin obs (observed)", "K2 mean of draws", "K2 at mu", "K2 draw 1", "K2 draw 2", "K2 draw 3",
                "K2 pixel std", "obs - K2 mean", "(obs - mean)/sigma"]
        if m is not None:
            cols += ["masked: K2 mean", "masked: K2 pixel std", "masked: (obs - mean)/sigma",
                     "masked mean - clean mean"]
        nr = 8
        fig, ax = plt.subplots(nr, len(cols), figsize=(1.55 * len(cols), 1.6 * nr), squeeze=False)
        for a in ax.ravel():
            a.set_xticks([])
            a.set_yticks([])
        # VIS row
        vw = c["vis_w"]
        vs_ = float(np.median(1 / np.sqrt(vw[vw > 0]))) if (vw > 0).any() else 1.0
        vmax = _stretch(np.percentile(c["vis_obs"][vw > 0], 99.7) if (vw > 0).any() else 1.0, vs_)
        vis_items = [("VIS observed", c["vis_obs"]), ("K1 VIS mean of draws", c["vis_mean"])]
        if m is not None:
            vm = np.where(m["need"], np.nan, m["vis_obs"])
            vis_items += [("VIS masked input", vm), ("mask (D2 pattern)", None), ("K1 VIS mean (masked)",
                                                                                  m["vis_mean"])]
        for i, (t, a_) in enumerate(vis_items):
            if a_ is None:
                ax[0, i].imshow(m["need"], cmap="Greys", origin="lower")
            else:
                ax[0, i].imshow(_stretch(a_, vs_), vmin=_stretch(-3 * vs_, vs_), vmax=vmax, cmap="magma",
                                origin="lower")
            ax[0, i].set_title(t, fontsize=6)
        for b, bn in enumerate(BANDS):
            w = c["rubin_w"][..., b]
            ok = w > 0
            sky = float(np.median(1 / np.sqrt(w[ok]))) if ok.any() else 1.0
            obs = c["rubin_obs"][..., b]
            hi = _stretch(max(np.percentile(obs[ok], 99.7) if ok.any() else 1.0, 5 * sky), sky)
            lo = _stretch(-3 * sky, sky)
            ims = [obs, c["k2_mean"][..., b], c["k2_mu"][..., b]] + [c["k2_draws"][k, ..., b] for k in range(3)] + \
                [c["k2_std"][..., b]]
            res_ = [obs - c["k2_mean"][..., b], (obs - c["k2_mean"][..., b]) * np.sqrt(w)]
            if m is not None:
                ims_m = [m["k2_mean"][..., b], m["k2_std"][..., b]]
                res_m = [(obs - m["k2_mean"][..., b]) * np.sqrt(w), m["k2_mean"][..., b] - c["k2_mean"][..., b]]
            r = b + 1
            for i, a_ in enumerate(ims):
                ax[r, i].imshow(_stretch(a_, sky), vmin=lo, vmax=hi, cmap="magma", origin="lower")
            ax[r, 7].imshow(np.where(ok, res_[0], np.nan), vmin=-5 * sky, vmax=5 * sky, cmap="RdBu_r", origin="lower")
            ax[r, 8].imshow(np.where(ok, res_[1], np.nan), vmin=-5, vmax=5, cmap="RdBu_r", origin="lower")
            if m is not None:
                ax[r, 9].imshow(_stretch(ims_m[0], sky), vmin=lo, vmax=hi, cmap="magma", origin="lower")
                ax[r, 10].imshow(_stretch(ims_m[1], sky), vmin=lo, vmax=hi, cmap="magma", origin="lower")
                ax[r, 11].imshow(np.where(ok, res_m[0], np.nan), vmin=-5, vmax=5, cmap="RdBu_r", origin="lower")
                ax[r, 12].imshow(res_m[1], vmin=-5 * sky, vmax=5 * sky, cmap="RdBu_r", origin="lower")
            ax[r, 0].set_ylabel(f"{bn}\nsky {sky:.3g}", fontsize=7)
        # g / r / i composite, one stretch for the three bands (i band's sky and peak)
        wi = c["rubin_w"][..., IB]
        sky_i = float(np.median(1 / np.sqrt(wi[wi > 0]))) if (wi > 0).any() else 1.0
        top = _stretch(max(np.percentile(c["rubin_obs"][..., IB], 99.7), 5 * sky_i), sky_i)

        def rgb(a):
            return np.clip(np.stack([_stretch(a[..., k], sky_i) for k in (IB, 2, 1)], -1) / top, 0, 1)
        comp = [c["rubin_obs"], c["k2_mean"], c["k2_mu"]] + [c["k2_draws"][k] for k in range(3)]
        for i, a_ in enumerate(comp):
            ax[7, i].imshow(rgb(a_), origin="lower")
        if m is not None:
            ax[7, 9].imshow(rgb(m["k2_mean"]), origin="lower")
        ax[7, 0].set_ylabel("g/r/i", fontsize=7)
        for i, t in enumerate(cols):
            ax[1, i].set_title(t, fontsize=6)
        extra = "" if m is None else (f", masked VIS flux {m['frac_flux']:.1%}, D2 pattern sep "
                                      f"{m['pat_sep']:.2f}\"")
        cap = (f"D1 row {row}, S/N_i {float(c['snr_i']):.0f}, VIS mag {float(c['vis_mag']):.2f}{extra}. Observed: "
               "Rubin obs, VIS; generated: K2 / K1. Stamp flux units, arcsinh stretch per band row (softening = sky "
               "sigma), residuals +-5 sky sigma")
        for a in ax.ravel():
            if not a.images:
                a.set_axis_off()
        fig.suptitle(cap, fontsize=7)
        fig.tight_layout()
        p = Path(d) / "panels" / f"panel_{row}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        out.append((p, cap))
    return out


def to_wandb(res, d, pngs):
    # W&B run (group k2_diagnostic): the scientific figures, the key tables, the report as an artifact, and the
    # image panels with DP2_WANDB_IMAGES=1 (tracking.py conventions: offline on Jean Zay, synced from prepost)
    from dp2_cutouts.deblend import tracking
    if not tracking.enabled():
        return
    wandb = tracking._import_wandb()
    if wandb is None:
        return
    os.environ.setdefault("WANDB_MODE", "offline")
    try:
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"),
                         entity=os.environ.get("WANDB_ENTITY") or None, group="k2_diagnostic", job_type="diagnostic",
                         name=f"k2_draws {Path(res['k1_run']).name}-{Path(res['k2_run']).name}",
                         config={k: res.get(k) for k in ("n_clean", "n_masked", "K", "Ks", "Kv", "noisy_bands",
                                                         "k1_run", "k2_run", "rvae_run")},
                         dir=os.environ.get("WANDB_DIR") or None)
        log = {}
        for f in sorted(Path(d).glob("k2_draws_*.png")):
            log[f"figures/{f.stem}"] = wandb.Image(str(f))
        rows = [[cn, k, v.get("n"), v.get("R2_mean_of_draws"), v.get("std_true_est"), v.get("std_pop_single_draws"),
                 v.get("std_within_median"), v.get("coverage", {}).get("cov68"), v.get("coverage", {}).get("cov90")]
                for cn, rc in res["colours"].items() for k, v in rc.items() if "R2_mean_of_draws" in v]
        log["tables/colours"] = wandb.Table(columns=["colour", "S/N", "n", "R2", "std_true", "std_pop_draws",
                                                     "std_within", "cov68", "cov90"], data=rows)
        rows = [[bn, k, v.get("n"), v.get("sum_ratio_mean_img"), v.get("sum_ratio_draw_q05"),
                 v.get("sum_ratio_draw_q95"), v.get("coverage", {}).get("cov68"), v.get("coverage", {}).get("cov90")]
                for bn, rb in res["flux"].items() for k, v in rb.items() if "sum_ratio_mean_img" in v]
        log["tables/flux"] = wandb.Table(columns=["band", "S/N", "n", "sum_ratio", "q05", "q95", "cov68", "cov90"],
                                         data=rows)
        if tracking.images_enabled():
            log["panels"] = [wandb.Image(str(p), caption=cap) for p, cap in pngs]
        run.log(log)
        art = wandb.Artifact("k2_draws_report", type="report")
        for f in ("k2_draws.json", "k2_draws.md"):
            art.add_file(str(Path(d) / f))
        run.log_artifact(art)
        run.finish()
        print(f"[wandb] k2_draws logged (mode {os.environ.get('WANDB_MODE')}, {len(pngs)} panels)", flush=True)
    except Exception as e:  # noqa: BLE001 - tracking is a convenience
        print(f"[wandb] k2_draws not logged ({e})", flush=True)


# ----------------------------------------------------------------------------- driver
def out_dir(cfg, out=None):
    from dp2_cutouts.deblend import data
    d = Path(out or data.deblend_dir(cfg) / "diagnostics" / "k2_draws")
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(cfg, cache=None, variant="clean", shard=(0, 1), out=None, analyse_only=False, workers=None, **kw):
    d = out_dir(cfg, out)
    if not analyse_only:
        w = int(workers or os.environ.get("SLURM_CPUS_PER_TASK") or 4)
        z, panels = measure(cfg, cache, variant, shard, workers=w, **kw)
        p = d / f"meas_{variant}_{int(shard[0]) + 1}of{int(shard[1])}.npz"
        np.savez_compressed(p, **z)
        note(f"measurements -> {p}")
        if panels:
            # pixels of a few galaxies, for the W&B image panels only: kept apart from the measurements
            (d / "panels").mkdir(exist_ok=True)
            pp = d / "panels" / f"panels_{variant}_{int(shard[0]) + 1}of{int(shard[1])}.npz"
            np.savez_compressed(pp, **{f"{q['row']}__{k}": np.asarray(v) for q in panels for k, v in q.items()})
            note(f"{len(panels)} image panels -> {pp}")
        return p
    res = analyse(d)
    (d / "k2_draws.json").write_text(json.dumps(res, indent=1, default=float))
    md = markdown(res)
    (d / "k2_draws.md").write_text(md, encoding="utf-8")
    figures(res, d)
    summary_figure(res, d)
    pngs = image_panels(d)
    to_wandb(res, d, pngs)
    print(md)
    note(f"-> {d / 'k2_draws.json'}, .md, .png")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", help="ab_predict cache folder (its D1 galaxies)")
    ap.add_argument("--variant", choices=("clean", "masked"), default="clean")
    ap.add_argument("--shard", default="1/1", help="K/N: the K-th of N parts of the galaxies")
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--shape-draws", type=int, default=32)
    ap.add_argument("--vis-draws", type=int, default=16)
    ap.add_argument("--noisy-bands", default="i")
    ap.add_argument("--rvae-steps", type=int, default=200, help="MAP steps of the Rubin VAE fit (-1: no Rubin VAE)")
    ap.add_argument("--mask-split", default="val")
    ap.add_argument("--psf-dir")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--max-n", type=int)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--out")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, a.set)
    if a.analyse:
        run(cfg, out=a.out, analyse_only=True)
        return
    if not a.cache:
        ap.error("--cache is required for the measurement")
    k, n = (int(v) for v in a.shard.split("/"))
    run(cfg, a.cache, a.variant, (k - 1, n), a.out, workers=a.workers, K=a.draws, Ks=a.shape_draws, Kv=a.vis_draws,
        noisy_bands=a.noisy_bands, rvae_steps=a.rvae_steps, mask_split=a.mask_split, psf_dir=a.psf_dir,
        max_n=a.max_n, chunk=a.chunk)


if __name__ == "__main__":
    main()
