# fisher_info.py
# Anna Preto
# AstroDeep Project
# How much information does Rubin carry on the central's ellipticity? (2026-12-04, Anna: after the negative results
# of the architectures, is our limit mathematical or architectural? After Sánchez et al. 2021, arXiv:2103.02078.)
# Nothing is trained and no blend is simulated: the real stamps, variance maps, masks and TRUE pixelised PSFs of the
# A / B evaluation galaxies (ab_predict cache; psf_bench/eval psf_bands_eval.npz, vis_psf_eval.npz) and the existing
# predictions of B (psf_eval shapes file, NoRecon's draws when given). Subcommands (run in this order; `all` does it):
#   select   ~500 D2 blends and ~500 D1 galaxies of the cache whose six Rubin PSFs and VIS PSF are valid, stratified:
#            D2 in S/N_i (terciles) x VIS resolution x contrast x separation (medians), D1 in S/N_i x resolution
#            (terciles); the same number per cell, short cells completed at random (fixed seed).
#   sersic   (JAX float64, GPU) per scene, every source an elliptical Sérsic (x, y, ln r_e, n, e1, e2, one flux per
#            band; deblend/fisher.py: Gaussian-mixture profile, exact Fourier rendering with the true PSF kernels):
#              1. VIS fit (Euclid only initialises: moments of the central / partner segments, then a joint VIS fit with
#                 the VIS PSF, the other neighbours' segments masked), two starts (n = 1, 3);
#              2. Rubin fit on the real blend, six bands jointly (shape parameters shared by the bands, one flux per
#                 band), from the VIS solution mapped to Rubin pixels and four starts (VIS; central e rotated by 90 deg;
#                 central n changed; D2: both sources moved / partner rotated, D1: rounder central), the true inverse
#                 variances and the invalid pixels (weight 0): the best chi2 is kept, every start saved;
#              3. Fisher matrices F = J^T W J at the Rubin solution: six bands and i alone; the joint matrix of all
#                 sources (observed variance), the central alone with the variance its neighbour's photon noise
#                 removed (the slope of the variance plane on the model light, poisson_slope); the joint matrix at the
#                 VIS-mapped starting point (locality); the VIS Fisher matrix of the central (the reference's noise:
#                 central alone, its neighbours masked, as the VIS shapes are measured);
#              4. profile likelihood on --n-profile scenes: e1 / e2 of the central fixed at +-1, +-2 Cramér-Rao
#                 standard deviations, every other parameter refitted: the actual chi2 rise against the quadratic
#                 Fisher prediction (non-Gaussian likelihood, locality).
#   latent   (Keras / JAX float32, GPU) the K1-K2 latent space (32-D) at the teacher's posterior mean z*: Jacobians of
#            K2 (Rubin, 6 bands, the PSF scalars of the galaxy fixed) and of K1's VIS decoder; F_R = J_R^T W_R J_R
#            (Rubin weights of the blend), F_V = J_V^T W_V J_V (the central's VIS weights); D2: the partner as its
#            fitted Rubin Sérsic (12 parameters), the cross terms F_Rp, F_pp (its marginalisation); the gradients of
#            the decoded ellipticities (K1: raw VIS moments, vis_raw_eval's convention; K2: the PSF-corrected Rubin i
#            moments with the true i kernel, shape_proxy); B's draws z_B (mean, covariance), the teacher's variance.
#   vispt    (after sersic and latent, not in `all`; 2026-12-04, no new Rubin fit) at the VIS point (VIS morphology,
#            Rubin fluxes refitted linearly per band): chi2 per band on all pixels and on the central's pixels against
#            the MLE's and the null model's, the isolated central's Fisher matrices; then the latent step again with
#            the D2 partner's Jacobian at its VIS point (latent_vispt_d2_*.npz). Analysed by fisher_vispt.py.
#   analyse  (CPU) Cramér-Rao bounds on e1 / e2 of the central: isolated (its own photon noise only), neighbours known
#            (observed variance, the neighbours' parameters fixed), neighbours unknown (all marginalised), six bands
#            and i; the degradation factors; n fixed (model dependence); identifiability (infinite bounds are counted,
#            never regularised); Van Trees (Bayesian) bound per stratum with a Gaussian prior on e from the VIS
#            population; B's RMSE against the observed VIS (ngmix, true PSFs) raw and with the VIS reference noise
#            (VIS Fisher) and the instrument floor (D1: Rubin obs vs VIS obs at high S/N) removed; spread of B's draws;
#            coverage 68 / 90 raw and with the reference noise added to the draws; NoRecon in its own convention
#            (adaptive moments of the observed VIS) next to B in the same convention; by S/N, VIS resolution,
#            contrast, separation; latent: spectra, Euclid -> Rubin and blending losses of the ellipticity variance,
#            the part carried by weakly observed directions, B's latent errors and draw spread against the posterior
#            covariance per eigen-direction. Writes fisher_report.json, fisher_report.md and figures.
# Output: <deblend>/diagnostics/fisher (or --out). No pixel is written: parameters, matrices, scalars.
# Usage: python scripts/inspect/fisher_info.py <ML config> all --cache DIR_AB_PREDICT [--psf-dir DIR] [--shapes-tag B16F]
#        [--norecon DIR] [--n-d2 500] [--n-d1 500] [--n-profile 100] [--batch 16] [--out DIR] [--set KEY=VALUE]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

T0 = time.time()
RS, VS = 0.2, 0.1                    # Rubin / VIS arcsec per pixel
IB = 3                               # i in ugrizy
SETS = (("d2", "val"), ("d1", "test"))
P6, PI = 12, 7                       # parameters per source: 6 bands, i alone
E_IDX = (4, 5)


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def out_dir(cfg, out=None):
    if out:
        d = Path(out)
    else:
        from dp2_cutouts.deblend import data
        d = Path(data.deblend_dir(cfg)) / "diagnostics" / "fisher"
    d.mkdir(parents=True, exist_ok=True)
    return d


def psf_dir_of(cfg, psf_dir=None):
    if psf_dir:
        return Path(psf_dir)
    from dp2_cutouts.deblend import data
    return Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval"


def _datasets(z, d1="d1_test", d2="d2_val"):
    try:
        return np.asarray(z["dataset"]).astype(str)
    except ValueError:
        return np.where(np.asarray(z["d1_row"]) >= 0, d1, d2)


def psf_index(psf_dir, sets=SETS):
    # {(dataset, row): index} of the galaxies whose six Rubin kernels and VIS PSF are valid; the arrays (read once)
    R = np.load(Path(psf_dir) / "psf_bands_eval.npz")
    Vz = np.load(Path(psf_dir) / "vis_psf_eval.npz")
    d1n = next((f"{a}_{b}" for a, b in sets if a == "d1"), "d1_test")
    d2n = next((f"{a}_{b}" for a, b in sets if a == "d2"), "d2_val")
    ds_r, ds_v = _datasets(R, d1n, d2n), _datasets(Vz, d1n, d2n)
    r_ok, v_ok = np.asarray(R["ok"]).all(1), np.asarray(Vz["ok"]).astype(bool)
    rk = {(str(a), int(b)): i for i, (a, b) in enumerate(zip(ds_r, np.asarray(R["row"]))) if r_ok[i]}
    vk = {(str(a), int(b)): i for i, (a, b) in enumerate(zip(ds_v, np.asarray(Vz["row"]))) if v_ok[i]}
    bands = [str(b) for b in R["bands"]]
    if bands != list("ugrizy"):
        raise RuntimeError(f"unexpected band order {bands}")
    return rk, vk, R, Vz


def load_cache(cache, dset, sp):
    p = Path(cache) / f"cache_{dset}_{sp}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return z


def shapes_file(psf_dir, tag):
    f = Path(psf_dir) / (f"shapes_eval_{tag}.npz" if tag else "shapes_eval.npz")
    if not f.exists():
        return None
    z = np.load(f)
    out = {}
    for k in z.files:
        if "__" in k:
            s, n = k.split("__", 1)
            out.setdefault(s, {})[n] = z[k]
    return out


def contrast_of(c):
    mp, mc = c["meta_partner_vis_mag"].astype(float), c["meta_euclid_vis_mag"].astype(float)
    return 10 ** (-0.4 * (mp - mc))


# ----------------------------------------------------------------------------- select
def quantile_bins(x, q):
    x = np.asarray(x, float)
    if not np.isfinite(x).any():
        return np.zeros(len(x), int), np.full(len(q), np.nan)
    edges = np.atleast_1d(np.nanquantile(x, q))
    return np.clip(np.searchsorted(edges, x, side="right"), 0, len(q)), edges


def stratified(cells, eligible, n, rng):
    # the same number per cell, short cells completed at random from the other eligible galaxies
    idx = np.flatnonzero(eligible)
    labs = cells[idx]
    u = np.unique(labs)
    q = max(1, int(n) // max(len(u), 1))
    pick = []
    for c in u:
        cand = idx[labs == c]
        pick.extend(rng.choice(cand, min(q, len(cand)), replace=False).tolist())
    rest = np.setdiff1d(idx, pick)
    need = int(n) - len(pick)
    if need > 0 and len(rest):
        pick.extend(rng.choice(rest, min(need, len(rest)), replace=False).tolist())
    return np.sort(np.asarray(pick[:int(n)] if len(pick) > n else pick, int))


def select(cfg, cache, psf_dir, out, n_d2=500, n_d1=500, shapes_tag="B16F", seed=0, sets=SETS):
    rk, vk, _, _ = psf_index(psf_dir, sets)
    sh = shapes_file(psf_dir, shapes_tag) or {}
    rng = np.random.default_rng(seed)
    res = {}
    for dset, sp in sets:
        c = load_cache(cache, dset, sp)
        if c is None:
            continue
        name = f"{dset}_{sp}"
        rows = c["rows"].astype(np.int64)
        ok = np.array([(name, int(r)) in rk and (name, int(r)) in vk for r in rows], bool)
        why = dict(psf_ok=int(ok.sum()))
        snr = c["meta_snr_i"].astype(float)
        s_ = sh.get(name, {})
        if "rows" in s_ and np.array_equal(s_["rows"], rows) and "resolution_vis" in s_:
            res_v = np.asarray(s_["resolution_vis"], float)
        else:
            res_v = c["meta_resolution_i"].astype(float) if "meta_resolution_i" in c.files else np.zeros(len(rows))
        ok &= np.isfinite(snr) & np.isfinite(res_v)
        if dset == "d2":
            sep = c["sep_arcsec"].astype(float)
            con = contrast_of(c)
            ok &= np.isfinite(sep) & np.isfinite(con) & np.all(np.isfinite(c["pos_p_r"]), 1)
            why["partner_located"] = int(ok.sum())
            b1, e1 = quantile_bins(snr[ok], [1 / 3, 2 / 3])
            cells = np.zeros(len(rows), int)
            sub = np.zeros((ok.sum(), 4), int)
            sub[:, 0] = b1
            edges = dict(snr=e1.tolist())
            for j, (k, x) in enumerate((("resolution", res_v), ("contrast", con), ("sep", sep))):
                b, e = quantile_bins(x[ok], [0.5])
                sub[:, j + 1] = b
                edges[k] = e.tolist()
            cells[ok] = sub[:, 0] * 8 + sub[:, 1] * 4 + sub[:, 2] * 2 + sub[:, 3]
            pick = stratified(cells, ok, n_d2, rng)
        else:
            b1, e1 = quantile_bins(snr[ok], [1 / 3, 2 / 3])
            b2, e2 = quantile_bins(res_v[ok], [1 / 3, 2 / 3])
            cells = np.zeros(len(rows), int)
            cells[ok] = b1 * 3 + b2
            edges = dict(snr=e1.tolist(), resolution=e2.tolist())
            pick = stratified(cells, ok, n_d1, rng)
        res[name] = dict(n_cache=int(len(rows)), eligible=int(ok.sum()), steps=why, selected=int(len(pick)),
                         n_cells=int(len(np.unique(cells[ok]))), edges=edges)
        np.savez(out / f"selection_{name}.npz", idx=pick, rows=rows[pick], cells=cells[pick])
        note(f"select {name}: {res[name]}")
    (out / "selection.json").write_text(json.dumps(res, indent=1))
    return res


# ----------------------------------------------------------------------------- sersic
def _vis_masks(c, i, dset):
    import ab_common as ac
    iv = np.nan_to_num(c["vis_ivar"][i].astype(np.float64))
    raw = c["vis_raw"][i].astype(np.float64)
    valid = (iv > 0) & np.isfinite(raw)
    wt = np.nan_to_num(c["vis_w_target"][i].astype(np.float64)) * valid
    if dset != "d2":
        return np.nan_to_num(raw), wt, wt, None
    fill = c["vis_fill"][i].astype(bool)
    seg_p = ac.component_at(fill, c["pos_p_e"][i], 4.0)
    w_fit = iv * valid * (~fill | seg_p)
    w_p = iv * valid * seg_p
    return np.nan_to_num(raw), wt, w_fit, w_p


def x64():
    # float64 for the Sérsic fits and Fisher matrices only (a context: the Keras models of the latent step stay float32)
    import jax
    ctx = getattr(jax, "enable_x64", None)
    if ctx is None:
        from jax.experimental import enable_x64 as ctx
    return ctx(True)


def sersic(cfg, cache, psf_dir, out, batch=16, n_iter_vis=60, n_iter=80, n_profile=100, n_iter_prof=40, seed=0,
           sets=SETS):
    with x64():
        return _sersic(cfg, cache, psf_dir, out, batch, n_iter_vis, n_iter, n_profile, n_iter_prof, seed, sets)


def _sersic(cfg, cache, psf_dir, out, batch, n_iter_vis, n_iter, n_profile, n_iter_prof, seed, sets):
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import fisher as fz
    T = jnp.asarray(fz.sersic_table())
    rk, vk, R, Vz = psf_index(psf_dir, sets)
    kern_all = np.asarray(R["kernel"])
    vpsf_all = np.asarray(Vz["psf"])
    res = {}
    for dset, sp in sets:
        name = f"{dset}_{sp}"
        fsel = out / f"selection_{name}.npz"
        c = load_cache(cache, dset, sp)
        if c is None or not fsel.exists():
            continue
        f_done, f_part = out / f"sersic_{name}.npz", out / f"sersic_{name}_partial.npz"
        if f_done.exists():
            # a set already finished (a job resumed after the time limit): kept as is
            note(f"{name}: {f_done} exists, skipped")
            res[name] = dict(file=str(f_done), skipped=True)
            continue
        sel = np.load(fsel)["idx"].astype(int)
        rows = c["rows"].astype(np.int64)
        S = 2 if dset == "d2" else 1
        n_r = c["rubin_obs"].shape[1]
        n_e = c["vis_raw"].shape[1]
        kr = kern_all[[rk[(name, int(rows[i]))] for i in sel]].astype(np.float64)      # (n, 6, k, k)
        kv = vpsf_all[[vk[(name, int(rows[i]))] for i in sel]].astype(np.float64)       # (n, kv, kv)
        N_r, N_e = fz.pad_size(n_r, kr.shape[-1]), fz.pad_size(n_e, kv.shape[-1])
        note(f"{name}: {len(sel)} scenes, {S} source(s), Rubin {n_r} px (FFT {N_r}), VIS {n_e} px (FFT {N_e})")

        # --- batched programs (compiled once per set)
        def vis_fit_one(t0, d, w, ph, lo, hi):
            t0 = fz.linear_fluxes(t0, d, w, ph, n_e, T)
            return fz.lm_fit(t0, d, w, ph, jnp.ones(t0.shape, bool), lo, hi, n_e, T, n_iter=n_iter_vis)

        def rub_fit_one(t0, d, w, ph, lo, hi):
            t0 = fz.linear_fluxes(t0, d, w, ph, n_r, T)
            return fz.lm_fit(t0, d, w, ph, jnp.ones(t0.shape, bool), lo, hi, n_r, T, n_iter=n_iter) + (t0,)

        vis_fit = jax.jit(jax.vmap(jax.vmap(vis_fit_one, in_axes=(0, None, None, None, 0, 0)),
                                   in_axes=(0, 0, 0, 0, 0, 0)))
        rub_fit = jax.jit(jax.vmap(jax.vmap(rub_fit_one, in_axes=(0, None, None, None, 0, 0)),
                                   in_axes=(0, 0, 0, 0, 0, 0)))
        fish_r = jax.jit(jax.vmap(lambda t, w, ph: fz.fisher(t, w, ph, n_r, T)))
        fish_e = jax.jit(jax.vmap(lambda t, w, ph: fz.fisher(t, w, ph, n_e, T)))
        rend_r = jax.jit(jax.vmap(lambda t, ph: fz.render(t, ph, n_r, T)))

        acc = {}
        start = 0
        if f_part.exists():
            # resumed: the scenes of the partial file (saved after every batch) are not fitted again
            zp = np.load(f_part)
            if np.array_equal(zp["idx"], sel[:len(zp["idx"])]):
                acc = {k: [zp[k]] for k in zp.files}
                start = len(zp["idx"])
                note(f"{name}: resumed after {start} scenes ({f_part})")

        def put(k, v):
            acc.setdefault(k, []).append(np.asarray(v))
        for a in range(start, len(sel), batch):
            ii = sel[a:a + batch]
            B = len(ii)
            # ---------------- VIS: data, weights, starts
            dv, wfit, wtar, t0v, lov, hiv = [], [], [], [], [], []
            phv = np.stack([fz.psf_hat(kv[a + j], N_e)[None] for j in range(B)])
            for j, i in enumerate(ii):
                raw, wt, wf, wp = _vis_masks(c, i, dset)
                pc = fz.psf_cov_of(kv[a + j])
                th = [fz.moments_init(raw, wt, c["pos_t_e"][i], 6.0, pc)]
                if dset == "d2":
                    th.append(fz.moments_init(raw, wp, c["pos_p_e"][i], 4.0, pc))
                th = np.concatenate([np.stack(th), np.ones((S, 1))], 1)              # flux placeholder
                starts = []
                for n0 in (1.0, 3.0):
                    s_ = th.copy()
                    s_[:, fz.I_N] = n0
                    starts.append(s_)
                lo, hi = fz.boxes(th, 3.0, np.log(0.3), np.log(60.0))
                dv.append(raw[None])
                wfit.append(wf[None])
                wtar.append(wt[None])
                t0v.append(np.stack(starts))
                lov.append(np.stack([lo] * 2))
                hiv.append(np.stack([hi] * 2))
            tv, cv, _ = vis_fit(jnp.asarray(np.stack(t0v)), jnp.asarray(np.stack(dv)), jnp.asarray(np.stack(wfit)),
                                jnp.asarray(phv), jnp.asarray(np.stack(lov)), jnp.asarray(np.stack(hiv)))
            tv, cv = np.asarray(tv), np.asarray(cv)
            bv = np.argmin(np.where(np.isfinite(cv), cv, np.inf), 1)
            th_vis = tv[np.arange(B), bv]                                               # (B, S, 7)
            put("theta_vis", th_vis)
            put("chi2_vis", cv[np.arange(B), bv])
            put("npix_vis", np.array([(w > 0).sum() for w in wfit]))
            # the reference's noise: the central alone, its neighbours masked (as the VIS shapes are measured)
            Fv = fish_e(jnp.asarray(th_vis[:, :1]), jnp.asarray(np.stack(wtar)), jnp.asarray(phv))
            put("F_vis", np.asarray(Fv))
            # ---------------- Rubin: data, weights, PSF spectra, starts from the VIS solution
            d = np.stack([np.moveaxis(np.nan_to_num(c["rubin_obs"][i].astype(np.float64)), -1, 0) for i in ii])
            w = np.stack([np.moveaxis(np.nan_to_num(c["rubin_w"][i].astype(np.float64)), -1, 0) for i in ii])
            w = np.where(np.isfinite(d) & (w > 0), w, 0.0)
            ph = np.stack([np.stack([fz.psf_hat(kr[a + j, b], N_r) for b in range(6)]) for j in range(B)])
            t0r, lor, hir = [], [], []
            for j, i in enumerate(ii):
                base = np.zeros((S, P6))
                pos_r = [c["pos_t_r"][i]] + ([c["pos_p_r"][i]] if dset == "d2" else [])
                pos_e = [c["pos_t_e"][i]] + ([c["pos_p_e"][i]] if dset == "d2" else [])
                for s in range(S):
                    off = (th_vis[j, s, :2] - np.asarray(pos_e[s])) * (VS / RS)
                    base[s, :2] = np.asarray(pos_r[s]) + np.clip(off, -2.0, 2.0)
                    base[s, 2] = th_vis[j, s, 2] + np.log(VS / RS)
                    base[s, 3:6] = th_vis[j, s, 3:6]
                    base[s, 6:] = 1.0
                lo, hi = fz.boxes(base, 2.5, np.log(0.1), np.log(30.0))
                st = [base.copy() for _ in range(4)]
                st[1][0, 4:6] *= -1.0                                                  # central rotated by 90 deg
                st[2][0, 3] = 4.0 if base[0, 3] < 2.0 else 1.0                         # central n changed
                st[2][0, 2] += 0.4 if base[0, 3] < 2.0 else -0.3
                if S == 2:
                    v = base[1, :2] - base[0, :2]
                    v = v / max(np.hypot(*v), 1e-6)
                    st[3][0, :2] += 0.7 * v                                            # both sources moved inwards
                    st[3][1, :2] -= 0.7 * v
                    st[3][1, 4:6] *= -1.0                                              # partner rotated
                else:
                    st[3][0, 4:6] *= 0.2                                               # rounder central
                st = [np.clip(s_, lo, hi) for s_ in st]
                t0r.append(np.stack(st))
                lor.append(np.stack([lo] * 4))
                hir.append(np.stack([hi] * 4))
            tr, cr, nacc, tinit = rub_fit(jnp.asarray(np.stack(t0r)), jnp.asarray(d), jnp.asarray(w), jnp.asarray(ph),
                                          jnp.asarray(np.stack(lor)), jnp.asarray(np.stack(hir)))
            tr, cr, nacc, tinit = (np.asarray(x) for x in (tr, cr, nacc, tinit))
            br = np.argmin(np.where(np.isfinite(cr), cr, np.inf), 1)
            th = tr[np.arange(B), br]                                                   # (B, S, 12)
            put("theta_starts", tr)
            put("chi2_starts", cr)
            put("nacc_starts", nacc)
            put("best_start", br)
            put("theta", th)
            put("chi2", cr[np.arange(B), br])
            put("npix", (w > 0).sum((1, 2, 3)))
            lo_b, hi_b = np.stack(lor)[:, 0], np.stack(hir)[:, 0]
            put("at_bounds", np.stack([fz.at_bounds(th[j], lo_b[j], hi_b[j]) for j in range(B)]))
            th_vp = tinit[:, 0]                                                         # VIS morphology, Rubin fluxes
            put("theta_vispt", th_vp)
            # ---------------- Fisher matrices
            ji = jnp.asarray(np.r_[np.arange(6), 6 + IB])
            th_j, w_j, ph_j = jnp.asarray(th), jnp.asarray(w), jnp.asarray(ph)
            put("F6", np.asarray(fish_r(th_j, w_j, ph_j)))
            put("Fi", np.asarray(fish_r(th_j[:, :, ji], w_j[:, IB:IB + 1], ph_j[:, IB:IB + 1])))
            put("F6_vispt", np.asarray(fish_r(jnp.asarray(th_vp), w_j, ph_j)))
            # isolated central: the variance without its neighbour's photon noise
            var = np.where(w > 0, 1.0 / np.maximum(w, 1e-300), 0.0)
            if S == 2:
                m_c = np.asarray(rend_r(th_j[:, :1], ph_j))
                m_p = np.asarray(rend_r(th_j[:, 1:], ph_j))
                slope = np.stack([fz.poisson_slope(var[j], m_c[j] + m_p[j], w[j] > 0) for j in range(B)])
                v_iso = np.maximum(var - slope[:, :, None, None] * np.clip(m_p, 0, None), 0.5 * var)
                w_iso = np.where(w > 0, 1.0 / np.maximum(v_iso, 1e-300), 0.0)
                pk = np.array([[np.max(np.clip(m_p[j, b], 0, None)) * slope[j, b] /
                                max(float(np.median(var[j, b][w[j, b] > 0])), 1e-300) for b in range(6)]
                               for j in range(B)])
                put("poisson_slope", slope)
                put("partner_poisson_peak_frac", pk)
            else:
                w_iso = w
            wi_j = jnp.asarray(w_iso)
            put("F6_iso", np.asarray(fish_r(th_j[:, :1], wi_j, ph_j)))
            put("Fi_iso", np.asarray(fish_r(th_j[:, :1][:, :, ji], wi_j[:, IB:IB + 1], ph_j[:, IB:IB + 1])))
            put("idx", ii)
            put("rows", rows[ii])
            note(f"{name}: {min(a + batch, len(sel))}/{len(sel)} scenes")
            acc = {k: [np.concatenate(v)] for k, v in acc.items()}
            np.savez(f_part, **{k: v[0] for k, v in acc.items()})
        r = {k: np.concatenate(v) for k, v in acc.items()}
        # ---------------- profile likelihood on a random subset
        n_p = min(int(n_profile), len(r["idx"]))
        if n_p > 0:
            rng = np.random.default_rng(seed + (1 if dset == "d2" else 2))
            pick = np.sort(rng.choice(len(r["idx"]), n_p, replace=False))
            steps = np.array([-2.0, -1.0, 1.0, 2.0])

            def prof_one(t, d, w, ph, free, lo, hi):
                return fz.lm_fit(t, d, w, ph, free, lo, hi, n_r, T, n_iter=n_iter_prof)[1]
            prof = jax.jit(jax.vmap(prof_one))
            dchi, delta, pred = [], [], []
            for a in range(0, n_p, max(1, batch // 2)):
                pp = pick[a:a + max(1, batch // 2)]
                jobs = []
                for q in pp:
                    i = r["idx"][q]
                    th = r["theta"][q]
                    I = fz.marginal_info(r["F6"][q], list(E_IDX))
                    sig, _ = fz.crb(I)
                    d = np.moveaxis(np.nan_to_num(c["rubin_obs"][i].astype(np.float64)), -1, 0)
                    w = np.moveaxis(np.nan_to_num(c["rubin_w"][i].astype(np.float64)), -1, 0)
                    w = np.where(np.isfinite(d) & (w > 0), w, 0.0)
                    j_ = int(np.flatnonzero(sel == i)[0])
                    ph = np.stack([fz.psf_hat(kr[j_, b], N_r) for b in range(6)])
                    lo, hi = fz.boxes(th, 2.5, np.log(0.1), np.log(30.0))
                    # the box of the refit is the fit's own (centred on the solution)
                    for comp, e_i in enumerate(E_IDX):
                        s_c = sig[comp] if np.isfinite(sig[comp]) else 0.3
                        for s in steps:
                            t = th.copy()
                            room = fz.E_MAX - 0.01 - np.hypot(t[0, 4], t[0, 5])
                            dl = float(np.clip(s * s_c, -max(room, 0.0), max(room, 0.0)))
                            t[0, e_i] += dl
                            free = np.ones(t.shape, bool)
                            free[0, e_i] = False
                            jobs.append((t, d, w, ph, free, lo, hi, dl,
                                         1.0 / max(np.linalg.inv(I)[comp, comp], 1e-300) if np.all(
                                             np.isfinite(sig)) else 0.0))
                arr = [jnp.asarray(np.stack([jb[k] for jb in jobs])) for k in range(7)]
                c2 = np.asarray(prof(*arr))
                for k, jb in enumerate(jobs):
                    q = pp[k // (2 * len(steps))]
                    dchi.append(c2[k] - r["chi2"][q])
                    delta.append(jb[7])
                    pred.append(jb[7] ** 2 * jb[8])
            sh_ = (n_p, 2, len(steps))
            r["profile_idx"] = pick
            r["profile_dchi2"] = np.asarray(dchi).reshape(sh_)
            r["profile_delta"] = np.asarray(delta).reshape(sh_)
            r["profile_pred"] = np.asarray(pred).reshape(sh_)
            r["profile_steps"] = steps
            note(f"{name}: profile likelihood on {n_p} scenes")
        f = f_done
        np.savez_compressed(f, **r)
        f_part.unlink(missing_ok=True)
        res[name] = dict(n=int(len(r["idx"])), file=str(f),
                         chi2_dof_median=float(np.median(r["chi2"] / np.maximum(r["npix"], 1))),
                         at_bounds_frac=float(np.mean(r["at_bounds"].any(1))))
        note(f"-> {f}: {res[name]}")
    return res


# ----------------------------------------------------------------------------- latent
# ----------------------------------------------------------------------------- vispt
def vispt(cfg, cache, psf_dir, out, batch=16, sets=SETS):
    with x64():
        return _vispt(cfg, cache, psf_dir, out, batch, sets)


def _vispt(cfg, cache, psf_dir, out, batch, sets):
    # No new Rubin fit (2026-12-04, Anna): at the VIS point of the sersic step (theta_vispt: the VIS morphology mapped
    # to Rubin pixels, the six band fluxes of every source refitted linearly on the Rubin data), against the Rubin MLE
    # (theta) for reference, per band:
    #   chi2 on every valid pixel and on the central's pixels (per-pixel S/N of the central's VIS-point model > 1), the
    #   null chi2 there (no model: sum w d^2, the signal the model has to explain);
    #   the isolated central's Fisher matrices AT THE VIS POINT (six bands, i alone), the variance without the
    #   partner's photon noise (slope of the variance plane on the VIS-point model light, as in sersic).
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import fisher as fz
    T = jnp.asarray(fz.sersic_table())
    rk, _, R, _ = psf_index(psf_dir, sets)
    kern_all = np.asarray(R["kernel"])
    res = {}
    for dset, sp in sets:
        name = f"{dset}_{sp}"
        fs = out / f"sersic_{name}.npz"
        c = load_cache(cache, dset, sp)
        if c is None or not fs.exists():
            continue
        s = np.load(fs)
        idx, rows = s["idx"].astype(int), s["rows"].astype(np.int64)
        S = s["theta"].shape[1]
        n_r = c["rubin_obs"].shape[1]
        kr = kern_all[[rk[(name, int(r_))] for r_ in rows]].astype(np.float64)
        N_r = fz.pad_size(n_r, kr.shape[-1])
        fish_r = jax.jit(jax.vmap(lambda t, w, ph: fz.fisher(t, w, ph, n_r, T)))
        rend_r = jax.jit(jax.vmap(lambda t, ph: fz.render(t, ph, n_r, T)))
        ji = jnp.asarray(np.r_[np.arange(6), 6 + IB])
        acc = {}

        def put(k, v):
            acc.setdefault(k, []).append(np.asarray(v))
        for a in range(0, len(idx), batch):
            ii = idx[a:a + batch]
            B = len(ii)
            d = np.stack([np.moveaxis(np.nan_to_num(c["rubin_obs"][i].astype(np.float64)), -1, 0) for i in ii])
            w = np.stack([np.moveaxis(np.nan_to_num(c["rubin_w"][i].astype(np.float64)), -1, 0) for i in ii])
            w = np.where(np.isfinite(d) & (w > 0), w, 0.0)
            ph = jnp.asarray(np.stack([np.stack([fz.psf_hat(kr[a + j, b], N_r) for b in range(6)]) for j in range(B)]))
            th_vp, th_ml = s["theta_vispt"][a:a + B], s["theta"][a:a + B]
            m_vp, m_ml = np.asarray(rend_r(jnp.asarray(th_vp), ph)), np.asarray(rend_r(jnp.asarray(th_ml), ph))
            m_c = np.asarray(rend_r(jnp.asarray(th_vp[:, :1]), ph))
            src = (m_c * np.sqrt(w) > 1.0) & (w > 0)
            ax = (-2, -1)
            put("chi2_band_vispt", (w * (d - m_vp) ** 2).sum(ax))
            put("chi2_band_mle", (w * (d - m_ml) ** 2).sum(ax))
            put("npix_band", (w > 0).sum(ax))
            put("chi2_src_vispt", (src * w * (d - m_vp) ** 2).sum(ax))
            put("chi2_src_mle", (src * w * (d - m_ml) ** 2).sum(ax))
            put("chi2_src_null", (src * w * d ** 2).sum(ax))
            put("npix_src", src.sum(ax))
            if S == 2:
                var = np.where(w > 0, 1.0 / np.maximum(w, 1e-300), 0.0)
                m_p = np.asarray(rend_r(jnp.asarray(th_vp[:, 1:]), ph))
                slope = np.stack([fz.poisson_slope(var[j], m_vp[j], w[j] > 0) for j in range(B)])
                v_iso = np.maximum(var - slope[:, :, None, None] * np.clip(m_p, 0, None), 0.5 * var)
                w_iso = np.where(w > 0, 1.0 / np.maximum(v_iso, 1e-300), 0.0)
                put("poisson_slope_vispt", slope)
            else:
                w_iso = w
            tc = jnp.asarray(th_vp[:, :1])
            wi = jnp.asarray(w_iso)
            put("F6_iso_vispt", np.asarray(fish_r(tc, wi, ph)))
            put("Fi_iso_vispt", np.asarray(fish_r(tc[:, :, ji], wi[:, IB:IB + 1], ph[:, IB:IB + 1])))
            put("idx", ii)
            put("rows", rows[a:a + B])
            note(f"vispt {name}: {min(a + batch, len(idx))}/{len(idx)}")
        r = {k: np.concatenate(v) for k, v in acc.items()}
        f = out / f"vispt_{name}.npz"
        np.savez_compressed(f, **r)
        res[name] = dict(n=int(len(r["idx"])), file=str(f), chi2_dof_vispt_median=float(np.median(
            r["chi2_band_vispt"].sum(1) / np.maximum(r["npix_band"].sum(1), 1))), chi2_src_dof_vispt_median_i=float(
            np.median(r["chi2_src_vispt"][:, IB] / np.maximum(r["npix_src"][:, IB], 1))))
        note(f"-> {f}: {res[name]}")
    return res


def latent(cfg, cache, psf_dir, out, batch=16, sets=SETS, partner="theta", tag=""):
    # partner: the sersic parameters of the D2 partner whose Jacobian is marginalised ("theta": the Rubin MLE;
    # "theta_vispt": the VIS point, 2026-12-04); tag: suffix of the output (latent<tag>_<set>.npz)
    import jax
    import jax.numpy as jnp

    import ab_common as ac
    from dp2_cutouts.deblend import data, evaluate, fisher as fz, shape_proxy as sp
    camp = evaluate.Campaign(cfg, students=False)
    k1e, k1d = camp.parts["k1"]
    k2d = camp.parts["k2"]
    sr, se = jnp.asarray(camp.sr), jnp.asarray(camp.se)
    T = jnp.asarray(fz.sersic_table(), jnp.float32)
    rk, vk, R, _ = psf_index(psf_dir, sets)
    kern_all = np.asarray(R["kernel"])
    res = {}
    for dset, sp_ in sets:
        name = f"{dset}_{sp_}"
        fs = out / f"sersic_{name}.npz"
        c = load_cache(cache, dset, sp_)
        if c is None or not fs.exists():
            continue
        s = np.load(fs)
        idx, rows = s["idx"].astype(int), s["rows"].astype(np.int64)
        n_r = c["rubin_obs"].shape[1]
        d = int(c["z_teacher_mu"].shape[1])
        cls, fields, key = (data.D2Batches, ("blend",), "x_psf") if dset == "d2" else (data.D1Batches, ("rubin",),
                                                                                        "r_psf")
        ds = cls(cfg, sp_, int(batch), False, indices=rows, fields=fields)
        conds, got = [], []
        for bi in range(len(ds)):
            x, _ = ds[bi]
            conds.append(None if x.get(key) is None else np.asarray(x[key], np.float32))
            got.append(np.asarray(ds.rows(bi), np.int64))
        if not np.array_equal(np.concatenate(got), rows):
            raise RuntimeError(f"{name}: the dataset rows differ from the selection")
        cond_all = None if conds[0] is None else np.concatenate(conds)
        kr = kern_all[[rk[(name, int(r_))] for r_ in rows]].astype(np.float64)
        N_r = fz.pad_size(n_r, kr.shape[-1])
        fish_p = jax.jit(jax.vmap(lambda t, ph: jax.jacfwd(fz.render_flat)(t.reshape(-1), t.shape, ph, n_r, T)))
        acc = {}

        def put(k, v):
            acc.setdefault(k, []).append(np.asarray(v))
        for a in range(0, len(idx), batch):
            ii = idx[a:a + batch]
            B = len(ii)
            Z = jnp.asarray(c["z_teacher_mu"][ii].astype(np.float32))
            C = None if cond_all is None else jnp.asarray(cond_all[a:a + B])
            wr = np.nan_to_num(c["rubin_w"][ii].astype(np.float32))
            wv = np.nan_to_num(c["vis_w_target"][ii].astype(np.float32))
            iv = np.nan_to_num(c["vis_ivar"][ii].astype(np.float32))
            fill = c["vis_fill"][ii].astype(bool) if "vis_fill" in c.files else np.zeros(iv.shape, bool)
            mask_v = jnp.asarray(((iv > 0) & ~fill).astype(np.float32))
            ki = np.stack([kr[a + j, IB] / kr[a + j, IB].sum() for j in range(B)]).astype(np.float32)
            pcov = sp.psf_cov_from_image(jnp.asarray(ki))

            def f_r(z):
                return k2d(z, cond=C) * sr

            def f_v(z):
                return k1d(z) * se

            def f_e(z):
                ev, _ = sp.raw_ellipticity(f_v(z)[..., 0], mask_v, 6.0)
                er = sp.ellipticity(f_r(z)[..., IB], pcov)
                return jnp.concatenate([ev, er], -1)
            Jr, Jv, Je = [], [], []
            for k in range(d):
                t = jnp.zeros_like(Z).at[:, k].set(1.0)
                Jr.append(np.asarray(jax.jvp(f_r, (Z,), (t,))[1]))
                Jv.append(np.asarray(jax.jvp(f_v, (Z,), (t,))[1]))
                Je.append(np.asarray(jax.jvp(f_e, (Z,), (t,))[1]))
            Jr = np.stack(Jr, -1)                                                      # (B, n, n, 6, d)
            if dset == "d2" and "meta_rc_offset_x_px" in c.files:
                rcx = c["meta_rc_offset_x_px"][ii].astype(float)
                rcy = c["meta_rc_offset_y_px"][ii].astype(float)
                Jr = ac.to_rc_frame(Jr, rcx, rcy, axes=(-4, -3))
            Jv = np.stack(Jv, -1)[..., 0, :]                                           # (B, n_e, n_e, d)
            Je = np.stack(Je, -1)                                                      # (B, 4, d)
            Jrw = (Jr * np.sqrt(wr)[..., None]).reshape(B, -1, d).astype(np.float64)
            Jvw = (Jv * np.sqrt(wv)[..., None]).reshape(B, -1, d).astype(np.float64)
            put("F_R", np.einsum("bpk,bpl->bkl", Jrw, Jrw))
            put("F_V", np.einsum("bpk,bpl->bkl", Jvw, Jvw))
            put("G_K1", Je[:, :2])
            put("G_K2", Je[:, 2:])
            e0 = np.asarray(f_e(Z))
            put("e_K1", e0[:, :2])
            put("e_K2", e0[:, 2:])
            if dset == "d2":
                th_p = s[partner][a:a + B, 1:2]                                            # the partner (6 bands)
                ph = np.stack([np.stack([fz.psf_hat(kr[a + j, b], N_r) for b in range(6)]) for j in range(B)])
                Jp = np.asarray(fish_p(jnp.asarray(th_p, jnp.float32), jnp.asarray(ph.astype(np.complex64))))
                Jp = np.moveaxis(Jp, 1, -2)                                             # (B, n, n, 6, P)
                Jpw = (Jp * np.sqrt(wr)[..., None]).reshape(B, -1, Jp.shape[-1]).astype(np.float64)
                put("F_Rp", np.einsum("bpk,bpl->bkl", Jrw, Jpw))
                put("F_pp", np.einsum("bpk,bpl->bkl", Jpw, Jpw))
            zb = c["z_B"][ii].astype(np.float64)
            put("zB_mean", zb.mean(1))
            put("zB_cov", np.einsum("bki,bkj->bij", zb - zb.mean(1, keepdims=True),
                                    zb - zb.mean(1, keepdims=True)) / max(zb.shape[1] - 1, 1))
            put("z_star", np.asarray(Z, np.float64))
            put("lv_star", c["z_teacher_lv"][ii].astype(np.float64))
            put("idx", ii)
            put("rows", c["rows"][ii])
            note(f"latent {name}: {min(a + batch, len(idx))}/{len(idx)}")
        r = {k: np.concatenate(v) for k, v in acc.items()}
        f = out / f"latent{tag}_{name}.npz"
        np.savez_compressed(f, **r)
        res[name] = dict(n=int(len(r["idx"])), file=str(f))
        note(f"-> {f}")
    return res


# ----------------------------------------------------------------------------- analyse: helpers
def sig_of(F, keep, rtol_schur=1e-12):
    from dp2_cutouts.deblend import fisher as fz
    I = fz.marginal_info(F, keep, rtol_schur)
    s, info = fz.crb(I)
    return s, I, info


def nfix(F, S, per):
    # F without the n rows / columns of every source (n fixed at the fit)
    drop = [s * per + 3 for s in range(S)]
    keep = np.setdiff1d(np.arange(F.shape[0]), drop)
    return F[np.ix_(keep, keep)]


def summarise(x):
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    if not len(x):
        return dict(n=0)
    q = np.nanquantile(np.where(fin, x, np.inf), [0.25, 0.5, 0.75]) if fin.any() else [np.inf] * 3
    return dict(n=int(len(x)), q25=float(q[0]), median=float(q[1]), q75=float(q[2]), inf_frac=float(np.mean(~fin)))


def rms_e(s):
    return np.sqrt(0.5 * (s[:, 0] ** 2 + s[:, 1] ** 2))


def van_trees(Fs, keep, prior_var):
    # Bayesian (Van Trees) bound on the mean squared error of (e1, e2) over a sample: [(S(mean F) + J_P)^-1]_ee, J_P
    # the prior information on e only (Gaussian, variance prior_var per component), flat priors on the nuisances
    from dp2_cutouts.deblend import fisher as fz
    if not len(Fs):
        return [np.nan, np.nan]
    Fm = np.mean(np.asarray(Fs), 0)
    I = fz.marginal_info(Fm, keep)
    return np.sqrt(np.diag(np.linalg.inv(I + np.diag(1.0 / np.asarray(prior_var))))).tolist()


def bayes_proxy(I_list, prior_var):
    # per galaxy sqrt([(I_e + J_P)^-1]_jj) (the linearised posterior width: indicative, not a bound)
    J = np.diag(1.0 / np.asarray(prior_var))
    return np.array([np.sqrt(np.diag(np.linalg.inv(I + J))) for I in I_list])


def coverage(draws, y, lvl):
    out = np.full(y.shape, np.nan)
    for j in (0, 1):
        dd, x = draws[..., j], y[:, j]
        ok = np.isfinite(x) & (np.isfinite(dd).sum(1) >= max(4, dd.shape[1] // 2))
        if ok.any():
            lo, hi = np.nanpercentile(dd[ok], [50 * (1 - lvl), 50 * (1 + lvl)], axis=1)
            out[ok, j] = (x[ok] >= lo) & (x[ok] <= hi)
    return out


def point(a):
    a = np.asarray(a, float)
    if a.ndim == 2:
        return a
    bad = ~(np.hypot(a[..., 0], a[..., 1]) < 1)
    return np.nanmean(np.where(bad[..., None], np.nan, a), axis=1)


def strata_d2(snr, res, con, sep):
    return [("all", np.ones(len(snr), bool)), ("S/N<20", snr < 20), ("S/N 20-50", (snr >= 20) & (snr < 50)),
            ("S/N>=50", snr >= 50), ("R2<0.5", res < 0.5), ("R2 0.5-0.7", (res >= 0.5) & (res < 0.7)),
            ("R2>=0.7", res >= 0.7), ("contrast<0.3", con < 0.3), ("contrast 0.3-0.6", (con >= 0.3) & (con < 0.6)),
            ("contrast>=0.6 (bright)", con >= 0.6), ("sep<1\" (tight)", sep < 1.0),
            ("sep 1-1.5\"", (sep >= 1.0) & (sep < 1.5)), ("sep>=1.5\"", sep >= 1.5),
            ("bright & S/N>=20", (con >= 0.6) & (snr >= 20)), ("tight & S/N>=20", (sep < 1.0) & (snr >= 20))]


def strata_d1(snr, res):
    return [("all", np.ones(len(snr), bool)), ("S/N<20", snr < 20), ("S/N 20-50", (snr >= 20) & (snr < 50)),
            ("S/N>=50", snr >= 50), ("R2<0.5", res < 0.5), ("R2 0.5-0.7", (res >= 0.5) & (res < 0.7)),
            ("R2>=0.7", res >= 0.7)]


# ----------------------------------------------------------------------------- analyse
def analyse(cfg, cache, psf_dir, out, shapes_tag="B16F", norecon=None, seed=0, sets=SETS, min_n=5):
    from dp2_cutouts.deblend import fisher as fz
    sh_all = shapes_file(psf_dir, shapes_tag) or {}
    rep = dict(note=("Cramér-Rao bounds are local (at the Rubin Sérsic fit), for unbiased estimators, under the "
                     "elliptical Sérsic model with achromatic shape and the Gaussian noise of the variance plane; "
                     "Van Trees adds a Gaussian prior on e (a bound on the mean squared error of any estimator under "
                     "that model and prior); the VIS reference is noisy (its Fisher noise is reported and removed)"),
               sets={})
    per = {}
    # ---------------- per scene bounds
    for dset, sp_ in sets:
        name = f"{dset}_{sp_}"
        fs = out / f"sersic_{name}.npz"
        if not fs.exists():
            continue
        s = dict(np.load(fs))
        S = s["theta"].shape[1]
        n = len(s["idx"])
        B = {}
        keep6, keepi = list(E_IDX), list(E_IDX)
        sc = {"unknown6": [], "known6": [], "iso6": [], "unknowni": [], "knowni": [], "isoi": [], "unknown6_nfix": [],
              "unknown6_vispt": [], "vis": []}
        Ie = {"unknown6": [], "unknowni": [], "iso6": []}
        cond = []
        for q in range(n):
            F6, Fi = s["F6"][q], s["Fi"][q]
            for k_, F_, kp in (("unknown6", F6, keep6), ("known6", F6[:P6, :P6], keep6), ("iso6", s["F6_iso"][q], keep6),
                               ("unknowni", Fi, keepi), ("knowni", Fi[:PI, :PI], keepi),
                               ("isoi", s["Fi_iso"][q], keepi), ("unknown6_vispt", s["F6_vispt"][q], keep6),
                               ("vis", s["F_vis"][q], keep6)):
                sg, I_, _ = sig_of(F_, kp)
                sc[k_].append(sg)
                if k_ in Ie:
                    Ie[k_].append(I_)
            sg, _, _ = sig_of(nfix(F6, S, P6), [3, 4])                 # e1, e2 move to 3, 4 once n is removed
            sc["unknown6_nfix"].append(sg)
            cond.append(fz.condition(F6)[0])
        for k_ in sc:
            B[k_] = np.asarray(sc[k_])
        per[name] = dict(s=s, B=B, Ie=Ie, cond=np.asarray(cond))
    if not per:
        raise RuntimeError(f"no sersic_*.npz in {out}")
    # ---------------- the prior on e (VIS population of the selected galaxies, its measurement noise removed)
    ys, nv = [], []
    for name, P in per.items():
        shs = sh_all.get(name, {})
        if "vis_obs_ngmix" in shs:
            rows_c = shs["rows"]
            pos = {int(r_): i for i, r_ in enumerate(rows_c)}
            ii = [pos.get(int(r_), -1) for r_ in P["s"]["rows"]]
            y = np.array([shs["vis_obs_ngmix"][i] if i >= 0 else [np.nan, np.nan] for i in ii], float)
            ys.append(y)
            nv.append(P["B"]["vis"])
    if ys:
        y = np.concatenate(ys)
        v = np.concatenate(nv)
        ok = np.all(np.isfinite(y), 1) & np.all(np.isfinite(v), 1)
        prior_var = np.maximum(np.nanvar(y[ok], 0) - np.mean(v[ok] ** 2, 0), 0.01)
    else:
        prior_var = np.array([0.09, 0.09])
    rep["prior_var_e"] = prior_var.tolist()
    # ---------------- the instrument floor (D1: Rubin obs vs VIS obs at S/N_i >= 50, R2 >= 0.5)
    floor = np.array([0.0, 0.0])
    if "d1_test" in per and "d1_test" in sh_all and "rubin_obs_ngmix" in sh_all["d1_test"]:
        P, shs = per["d1_test"], sh_all["d1_test"]
        pos = {int(r_): i for i, r_ in enumerate(shs["rows"])}
        ii = np.array([pos.get(int(r_), -1) for r_ in P["s"]["rows"]])
        okr = ii >= 0
        yv = np.full((len(ii), 2), np.nan)
        yr = np.full((len(ii), 2), np.nan)
        yv[okr] = point(shs["vis_obs_ngmix"][ii[okr]])
        yr[okr] = point(shs["rubin_obs_ngmix"][ii[okr]])
        snr1 = shs["snr_i"][ii] if "snr_i" in shs else np.full(len(ii), np.nan)
        res1 = shs["resolution_vis"][ii] if "resolution_vis" in shs else np.full(len(ii), np.nan)
        m = okr & (snr1 >= 50) & (res1 >= 0.5) & np.all(np.isfinite(yv), 1) & np.all(np.isfinite(yr), 1) & \
            np.all(np.isfinite(P["B"]["iso6"]), 1) & np.all(np.isfinite(P["B"]["vis"]), 1)
        if m.sum() >= 20:
            mse = np.mean((yr[m] - yv[m]) ** 2, 0)
            noise = np.mean(P["B"]["isoi"][m] ** 2 + P["B"]["vis"][m] ** 2, 0)
            floor = np.sqrt(np.maximum(mse - noise, 0.0))
            rep["instrument_floor"] = dict(n=int(m.sum()), rmse_rubin_vs_vis=np.sqrt(mse).tolist(),
                                           fisher_noise=np.sqrt(noise).tolist(), floor=floor.tolist())
    # ---------------- per set: bounds by stratum, B, NoRecon
    for name, P in per.items():
        s, Bd = P["s"], P["B"]
        dset = name.split("_")[0]
        c = load_cache(cache, *name.split("_"))
        idx = s["idx"].astype(int)
        snr = c["meta_snr_i"][idx].astype(float)
        shs = sh_all.get(name, {})
        pos = {int(r_): i for i, r_ in enumerate(shs.get("rows", []))}
        ii = np.array([pos.get(int(r_), -1) for r_ in s["rows"]])
        has = ii >= 0

        def g(k_):
            if k_ not in shs:
                return None
            a_ = np.array(np.asarray(shs[k_], float)[np.maximum(ii, 0)])
            a_[~has] = np.nan
            return a_
        res_v = g("resolution_vis")
        if res_v is None:
            res_v = c["meta_resolution_i"][idx].astype(float)
        if dset == "d2":
            con, sep = contrast_of(c)[idx], c["sep_arcsec"][idx].astype(float)
            strata = strata_d2(snr, res_v, con, sep)
        else:
            strata = strata_d1(snr, res_v)
        y = point(g("vis_obs_ngmix")) if "vis_obs_ngmix" in shs else np.full((len(idx), 2), np.nan)
        dB = g("rubin_B_ngmix")
        pB = point(dB) if dB is not None else None
        pT = point(g("rubin_teacher_ngmix")) if "rubin_teacher_ngmix" in shs else None
        sv = Bd["vis"]
        rng = np.random.default_rng(seed + 7)
        out_set = dict(n=int(len(idx)), fit=dict(
            chi2_dof=summarise(s["chi2"] / np.maximum(s["npix"], 1)),
            at_bounds_frac=float(np.mean(s["at_bounds"].any(1))),
            best_start_hist=np.bincount(s["best_start"], minlength=4).tolist(),
            condition_F6=summarise(P["cond"])), strata={})
        # multimodality: another start fits as well (dchi2 < 1) with a central e more than 2 sigma away
        th_s, c2s = s["theta_starts"], s["chi2_starts"]
        sig_u = Bd["unknown6"]
        de = np.hypot(th_s[:, :, 0, 4] - s["theta"][:, None, 0, 4], th_s[:, :, 0, 5] - s["theta"][:, None, 0, 5])
        near = (c2s - s["chi2"][:, None]) < 1.0
        amb = np.any(near & (de > 2 * np.nanmax(np.where(np.isfinite(sig_u), sig_u, np.nan), 1)[:, None]), 1)
        out_set["fit"]["ambiguous_frac"] = float(np.mean(amb))
        if "partner_poisson_peak_frac" in s:
            out_set["fit"]["partner_poisson_peak_frac_i"] = summarise(s["partner_poisson_peak_frac"][:, IB])
        if "profile_dchi2" in s:
            ratio = s["profile_dchi2"] / np.where(s["profile_pred"] > 0, s["profile_pred"], np.nan)
            out_set["profile_likelihood"] = {f"step {st:+.0f} sigma": summarise(ratio[:, :, k].reshape(-1))
                                             for k, st in enumerate(s["profile_steps"])}
            out_set["profile_likelihood"]["note"] = ("actual chi2 rise / Fisher prediction (1 = quadratic, local "
                                                     "Fisher exact; < 1 = flatter: Fisher too optimistic)")
        for lab, m in strata:
            if m.sum() < min_n:
                out_set["strata"][lab] = dict(n=int(m.sum()))
                continue
            r_ = dict(n=int(m.sum()))
            for k_ in ("iso6", "known6", "unknown6", "isoi", "knowni", "unknowni", "unknown6_nfix", "unknown6_vispt",
                       "vis"):
                if dset == "d1" and k_ in ("known6", "knowni", "iso6", "isoi"):
                    continue
                r_[f"sigma_{k_}"] = summarise(rms_e(Bd[k_][m]))
            if dset == "d2":
                for a_, b_, lab_ in (("known6", "iso6", "D_noise_6"), ("unknown6", "iso6", "D_blend_6"),
                                     ("unknown6", "known6", "D_ambiguity_6"), ("unknowni", "isoi", "D_blend_i"),
                                     ("unknowni", "unknown6", "i_over_6bands")):
                    r_[lab_] = summarise(rms_e(Bd[a_][m]) / rms_e(Bd[b_][m]))
            key_u = "unknown6"
            r_["van_trees_6"] = van_trees(s["F6"][m], list(E_IDX), prior_var)
            r_["van_trees_i"] = van_trees(s["Fi"][m], list(E_IDX), prior_var)
            bp = bayes_proxy(np.asarray(P["Ie"][key_u])[m], prior_var)
            r_["bayes_proxy_6"] = summarise(rms_e(bp))
            # B against the observed VIS, on the galaxies with every quantity
            if pB is not None:
                ok = m & np.all(np.isfinite(y), 1) & np.all(np.isfinite(pB), 1) & np.all(np.isfinite(sv), 1)
                if ok.sum() >= min_n:
                    mse = np.mean((pB[ok] - y[ok]) ** 2, 0)
                    nvis = np.mean(sv[ok] ** 2, 0)
                    corr = np.maximum(mse - nvis - floor ** 2, 0.0)
                    vt = np.asarray(van_trees(s["F6"][ok], list(E_IDX), prior_var))
                    sd = np.nanstd(np.where(np.hypot(dB[ok, :, 0], dB[ok, :, 1])[..., None] < 1, dB[ok], np.nan), 1)
                    noise = np.sqrt(sv[ok] ** 2 + floor[None] ** 2)
                    dn = dB[ok] + rng.normal(size=dB[ok].shape) * noise[:, None, :]
                    from scipy.stats import spearmanr
                    err = np.sqrt(np.mean((pB[ok] - y[ok]) ** 2, 1))
                    su = rms_e(Bd["unknown6"][ok])
                    fin = np.isfinite(su)
                    r_["B"] = dict(
                        n=int(ok.sum()), rmse=np.sqrt(mse).tolist(), vis_noise_rms=np.sqrt(nvis).tolist(),
                        floor=floor.tolist(), rmse_corrected=np.sqrt(corr).tolist(), van_trees=vt.tolist(),
                        efficiency_vt2_over_mse_corr=(vt ** 2 / np.where(corr > 0, corr, np.nan)).tolist(),
                        crb_unknown_median=float(np.nanmedian(np.where(fin, su, np.nan))),
                        draw_std_median=np.nanmedian(sd, 0).tolist(),
                        bayes_proxy_median=np.median(bayes_proxy(np.asarray(P["Ie"][key_u])[ok], prior_var),
                                                     0).tolist(),
                        coverage_raw={str(lv): np.nanmean(coverage(dB[ok], y[ok], lv), 0).tolist() for lv in
                                      (0.68, 0.90)},
                        coverage_with_ref_noise={str(lv): np.nanmean(coverage(dn, y[ok], lv), 0).tolist() for lv in
                                                 (0.68, 0.90)},
                        spearman_err_vs_crb=float(spearmanr(err[fin], su[fin])[0]) if fin.sum() > 5 else None)
                    if pT is not None:
                        okt = ok & np.all(np.isfinite(pT), 1)
                        if okt.sum() >= min_n:
                            mt = np.mean((pT[okt] - y[okt]) ** 2, 0)
                            r_["teacher"] = dict(n=int(okt.sum()), rmse=np.sqrt(mt).tolist(), rmse_corrected=np.sqrt(
                                np.maximum(mt - np.mean(sv[okt] ** 2, 0) - floor ** 2, 0.0)).tolist())
            out_set["strata"][lab] = r_
        # NoRecon, in its own convention (adaptive moments of the observed VIS, not PSF-corrected), next to B's
        # adaptive moments of its decoded draws (ab_predict's cal_vis_B), on the same galaxies
        if norecon and (Path(norecon) / f"norecon_{name}.npz").exists() and "meta_e1_vis" in c.files:
            zn = np.load(Path(norecon) / f"norecon_{name}.npz")
            posn = {int(r_): i for i, r_ in enumerate(zn["rows"])}
            jn = np.array([posn.get(int(r_), -1) for r_ in s["rows"]])
            en = np.asarray(zn["e"], float)
            pN = np.where((jn >= 0)[:, None], point(en[np.maximum(jn, 0)]), np.nan)
            ya = np.stack([c["meta_e1_vis"][idx], c["meta_e2_vis"][idx]], 1).astype(float)
            if "meta_hsm_vis_ok" in c.files:
                ya[~c["meta_hsm_vis_ok"][idx].astype(bool)] = np.nan
            ya[~(np.hypot(ya[:, 0], ya[:, 1]) < 1)] = np.nan
            pBa = None
            if "cal_vis_B_e1" in c.files:
                pBa = point(np.stack([c["cal_vis_B_e1"][idx], c["cal_vis_B_e2"][idx]], -1).astype(float))
            nr = {}
            for lab, m in strata:
                ok = m & np.all(np.isfinite(ya), 1) & np.all(np.isfinite(pN), 1)
                if pBa is not None:
                    ok &= np.all(np.isfinite(pBa), 1)
                if ok.sum() < min_n:
                    continue
                nr[lab] = dict(n=int(ok.sum()), rmse_norecon=np.sqrt(np.mean((pN[ok] - ya[ok]) ** 2, 0)).tolist(),
                               rmse_B_adaptive=None if pBa is None else
                               np.sqrt(np.mean((pBa[ok] - ya[ok]) ** 2, 0)).tolist())
            out_set["norecon_adaptive_convention"] = nr
        rep["sets"][name] = out_set
        P["strata"] = strata
    # ---------------- latent
    for name in list(per):
        fl = out / f"latent_{name}.npz"
        if not fl.exists():
            continue
        L = dict(np.load(fl))
        rep["sets"][name]["latent"] = latent_report(L, per[name]["strata"], name.startswith("d2"), min_n)
    f = out / "fisher_report.json"
    f.write_text(json.dumps(rep, indent=1, default=float))
    md = markdown(rep)
    (out / "fisher_report.md").write_text(md)
    try:
        figures(per, rep, out)
    except Exception as e:  # noqa: BLE001
        note(f"figures skipped: {type(e).__name__}: {e}")
    note(f"-> {f}")
    return rep


def latent_report(L, strata, blend, min_n=5):
    # per galaxy: posterior precisions P_V = F_V + I, P_R = F_R + I, P_S = S_R + I (S_R: F_R with the partner's
    # Sérsic parameters marginalised), the latent prior N(0, I) being the unit of information
    from dp2_cutouts.deblend import fisher as fz
    n, d = L["F_R"].shape[:2]
    Id = np.eye(d)
    S_R = np.empty_like(L["F_R"])
    for q in range(n):
        if blend:
            F = np.block([[L["F_R"][q], L["F_Rp"][q]], [L["F_Rp"][q].T, L["F_pp"][q]]])
            S_R[q] = fz.marginal_info(F, list(range(d)))
        else:
            S_R[q] = L["F_R"][q]
    ev = {k: np.array([np.sort(np.linalg.eigvalsh(0.5 * (M + M.T)))[::-1] for M in A])
          for k, A in (("F_V", L["F_V"]), ("F_R", L["F_R"]), ("S_R", S_R))}
    # ellipticity variances under each posterior (linearised), K1 (VIS raw moments) and K2 (Rubin i PSF-corrected)
    var = {}
    lowfrac = {}
    for gk in ("G_K1", "G_K2"):
        G = L[gk]
        for k, A in (("prior", np.zeros_like(L["F_R"])), ("V", L["F_V"]), ("R", L["F_R"]), ("S", S_R)):
            var[f"{gk}_{k}"] = np.array([[G[q, j] @ np.linalg.solve(A[q] + Id, G[q, j]) for j in (0, 1)]
                                         for q in range(n)])
        fr = []
        for q in range(n):
            mu, U = np.linalg.eigh(0.5 * (S_R[q] + S_R[q].T) + Id)
            cc = (G[q] @ U) ** 2 / mu[None]
            fr.append((cc[:, mu < 2.0].sum(1) / np.maximum(cc.sum(1), 1e-300)))
        lowfrac[gk] = np.array(fr)
    # B's latent errors against the posterior covariance, per eigen-direction of P_S
    bins = [(0, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 100.0), (100.0, np.inf)]
    err_r, drw_r, cnt = np.zeros(len(bins)), np.zeros(len(bins)), np.zeros(len(bins))
    num_e, den_e = np.zeros(len(bins)), np.zeros(len(bins))
    num_d, den_d = np.zeros(len(bins)), np.zeros(len(bins))
    e_low = []
    for q in range(n):
        mu, U = np.linalg.eigh(0.5 * (S_R[q] + S_R[q].T) + Id)
        lam = mu - 1.0
        dz = L["zB_mean"][q] - L["z_star"][q]
        p2 = (U.T @ dz) ** 2
        tv = np.einsum("ik,i,ik->k", U, np.exp(L["lv_star"][q]), U)
        exp_e = 1.0 / mu + tv
        dr = np.einsum("ik,ij,jk->k", U, L["zB_cov"][q], U)
        for b, (lo, hi) in enumerate(bins):
            m = (lam >= lo) & (lam < hi)
            num_e[b] += p2[m].sum()
            den_e[b] += exp_e[m].sum()
            num_d[b] += dr[m].sum()
            den_d[b] += (1.0 / mu[m]).sum()
            cnt[b] += m.sum()
        a_ = (L["G_K1"][q] @ U) * (U.T @ dz)[None]                                    # (2, d)
        lo_, hi_ = a_[:, mu < 2.0].sum(1), a_[:, mu >= 2.0].sum(1)
        e_low.append(lo_ ** 2 / np.maximum(lo_ ** 2 + hi_ ** 2, 1e-300))
    err_r, drw_r = num_e / np.maximum(den_e, 1e-300), num_d / np.maximum(den_d, 1e-300)
    e_low = np.asarray(e_low)
    rep = dict(n=int(n), d=int(d),
               eig_median={k: np.median(v, 0).tolist() for k, v in ev.items()},
               n_informative_median={k: float(np.median((v > 1.0).sum(1))) for k, v in ev.items()},
               bins_lambda=[f"{lo}-{hi}" for lo, hi in bins], directions_per_bin=(cnt / max(n, 1)).tolist(),
               B_error_over_expected=err_r.tolist(), B_draw_var_over_posterior=drw_r.tolist(),
               strata={})
    for lab, m in strata:
        if m.sum() < min_n:
            continue
        r_ = dict(n=int(m.sum()))
        for gk in ("G_K1", "G_K2"):
            sd = {k: rms_e(np.sqrt(var[f"{gk}_{k}"][m])) for k in ("prior", "V", "R", "S")}
            r_[gk] = dict(sigma_e={k: summarise(v) for k, v in sd.items()},
                          euclid_to_rubin=summarise(sd["R"] / sd["V"]),
                          blending=summarise(sd["S"] / sd["R"]),
                          low_info_share_of_var=summarise(lowfrac[gk][m].mean(1)))
        r_["B_e_error_share_low_info_K1"] = summarise(e_low[m].mean(1))
        rep["strata"][lab] = r_
    return rep


def markdown(rep):
    L = ["# Fisher information on the central's ellipticity", "", rep["note"], "",
         f"Prior variance of e (VIS population, noise removed): {np.round(rep['prior_var_e'], 4).tolist()}", ""]
    if "instrument_floor" in rep:
        L += [f"Instrument floor (D1, S/N_i >= 50, R2 >= 0.5): {rep['instrument_floor']}", ""]
    for name, R in rep["sets"].items():
        L += [f"## {name} (n = {R['n']})", "", f"fit: {json.dumps(R['fit'], default=float)}", ""]
        L += ["| stratum | n | sigma iso 6b | known 6b | unknown 6b | unknown i | D_blend 6b | inf frac (unk 6b) |"
              " Van Trees 6b | B RMSE | B RMSE corr. | B draw std |", "|" + "---|" * 12]
        for lab, r_ in R["strata"].items():
            if "sigma_unknown6" not in r_:
                continue
            g = lambda k: r_.get(k, {}).get("median", np.nan)  # noqa: E731
            b = r_.get("B", {})
            fmt = lambda v: "-" if v is None or not np.all(np.isfinite(v)) else (  # noqa: E731
                f"{v:.3f}" if np.ndim(v) == 0 else "/".join(f"{x:.3f}" for x in v))
            L.append(f"| {lab} | {r_['n']} | {fmt(g('sigma_iso6'))} | {fmt(g('sigma_known6'))} | "
                     f"{fmt(g('sigma_unknown6'))} | {fmt(g('sigma_unknowni'))} | {fmt(g('D_blend_6'))} | "
                     f"{r_['sigma_unknown6'].get('inf_frac', 0):.2f} | {fmt(r_.get('van_trees_6'))} | "
                     f"{fmt(b.get('rmse'))} | {fmt(b.get('rmse_corrected'))} | {fmt(b.get('draw_std_median'))} |")
        L.append("")
        if "latent" in R:
            lt = R["latent"]
            L += ["### latent (K1-K2, 32-D)", "", f"informative directions (lambda > 1), median: "
                  f"{lt['n_informative_median']}", f"B latent error / expected per lambda bin {lt['bins_lambda']}: "
                  f"{np.round(lt['B_error_over_expected'], 3).tolist()}", f"B draw var / posterior: "
                  f"{np.round(lt['B_draw_var_over_posterior'], 3).tolist()}", ""]
    return "\n".join(L)


def figures(per, rep, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "d2_val" not in rep["sets"]:
        return
    R = rep["sets"]["d2_val"]["strata"]
    labs = [k for k in R if "sigma_unknown6" in R[k] and "B" in R[k]]
    if not labs:
        return
    x = np.arange(len(labs))
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(labs)), 4))
    for off, (k, lab, col) in enumerate((("sigma_iso6", "CRB isolated (6 bands)", "#9aa3ad"),
                                         ("sigma_unknown6", "CRB neighbours unknown", "#257de0"))):
        ax.bar(x + (off - 1) * 0.2, [R[l_][k]["median"] for l_ in labs], 0.2, label=lab, color=col)
    ax.bar(x + 0.2, [np.sqrt(np.mean(np.square(R[l_]["van_trees_6"]))) for l_ in labs], 0.2,
           label="Van Trees (prior on e)", color="#5b4fc7")
    ax.plot(x + 0.4, [np.sqrt(np.mean(np.square(R[l_]["B"]["rmse_corrected"]))) for l_ in labs], "o",
            color="#f47230", label="B RMSE (VIS noise and floor removed)")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("e (rms of e1, e2)")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", lw=0.4, alpha=0.5)
    fig.tight_layout()
    fig.savefig(out / "fisher_bounds_vs_B.png", dpi=130)
    plt.close(fig)
    if "latent" in rep["sets"]["d2_val"]:
        ev = rep["sets"]["d2_val"]["latent"]["eig_median"]
        fig, ax = plt.subplots(figsize=(5, 3.6))
        for k, col in (("F_V", "#9aa3ad"), ("F_R", "#257de0"), ("S_R", "#f47230")):
            ax.semilogy(np.arange(1, len(ev[k]) + 1), np.maximum(ev[k], 1e-6), "-o", ms=3, color=col, label=k)
        ax.axhline(1.0, color="k", lw=0.6, ls="--")
        ax.set_xlabel("eigen-direction (sorted)")
        ax.set_ylabel("Fisher eigenvalue (prior = 1)")
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fisher_latent_spectrum.png", dpi=130)
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=("select", "sersic", "latent", "analyse", "all", "vispt"))
    ap.add_argument("--cache", required=True)
    ap.add_argument("--psf-dir")
    ap.add_argument("--shapes-tag", default="B16F")
    ap.add_argument("--norecon")
    ap.add_argument("--n-d2", type=int, default=500)
    ap.add_argument("--n-d1", type=int, default=500)
    ap.add_argument("--n-profile", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, a.set)
    out = out_dir(cfg, a.out)
    pdir = psf_dir_of(cfg, a.psf_dir)
    if a.step in ("select", "all"):
        select(cfg, a.cache, pdir, out, a.n_d2, a.n_d1, a.shapes_tag)
    if a.step in ("sersic", "all"):
        sersic(cfg, a.cache, pdir, out, a.batch, n_profile=a.n_profile)
    if a.step in ("latent", "all"):
        latent(cfg, a.cache, pdir, out, a.batch)
    if a.step == "vispt":
        # no new Rubin fit: the VIS point's chi2 and isolated Fisher, the latent with the partner at its VIS point
        vispt(cfg, a.cache, pdir, out, a.batch)
        latent(cfg, a.cache, pdir, out, a.batch, sets=tuple(s_ for s_ in SETS if s_[0] == "d2"),
               partner="theta_vispt", tag="_vispt")
    if a.step in ("analyse", "all"):
        analyse(cfg, a.cache, pdir, out, a.shapes_tag, a.norecon)


if __name__ == "__main__":
    main()
