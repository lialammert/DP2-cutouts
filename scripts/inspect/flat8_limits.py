# flat8_limits.py
# Anna Preto
# AstroDeep Project
# Residual limits of the flat8 Rubin VAE (2026-11-29), before any new change of architecture: three diagnostics, the
# original conv VAE (dbl2_rubin_vae) measured the same way. Nothing is trained, beta and the checkpoints unchanged.
#
# 1. Amortisation gap (step `latent`, GPU, then `analyse`, CPU). The protocol of latent_refine_test.py (both networks
#    frozen, mu and log sigma^2 of each galaxy optimised on the same ELBO, beta = 1: Adam lr 0.03, 2 draws per step,
#    at least 50 and at most 500 steps, stop when the 10-step mean loss gains < 1e-3; NLL, KL, ELBO before / after on
#    16 fixed draws) for BOTH models on the same galaxies: the 128 val galaxies at S/N_i >= 100 that have their full
#    PSF models (true_psf_regauss.py; groups 100-200 and >= 200 as the >= 200 group of the first test). Written: the
#    posteriors, the ELBO terms, the i band of D(mu) and of the 16 decoded draws, before and after. GPU work
#    (compilation included) capped at --max-gpu-s (300) for both models together; an optimisation cut by the cap is
#    reported as not converged.
#    analyse: REGAUSS with the full PSF models (as true_psf_regauss.py) of D(mu), of every decoded draw (mean of their
#    shapes) and of the mean decoded image; m, c (e1, e2), |e_rec - e_obs|, HSM size and centroid against the
#    observation; the gap (ELBO after - before) and the shape bias recovered, flat8 against original (paired bootstrap).
# 2. Probes (step `probes`, CPU). The galaxies, targets (the observed-image references of encoder_probes.py: REGAUSS
#    with the catalogue Gaussian PSF, HSM size, log flux, centroid; the full PSF models do not exist for these 2 500
#    galaxies), PCA (256, 32 + PSF) and probes (ridge, one-hidden-layer MLP) of encoder_probes.py. flat8 layers:
#    the three downsampling levels, the dilated convolution, mu and a sampled latent z = mu + sigma eps (fixed eps);
#    computed on the CPU from the normalised inputs written by the original extraction (act_input). The original's
#    other layers are read from its probes.json; its z is drawn from its mu and log sigma^2 with the same eps and
#    probed here. No gradient probes.
# 3. Origin of the residual biases (in `analyse`, CPU), on the galaxies with full PSF models and the reconstructions
#    of true_psf_regauss.py (inputs.npz): HSM adaptive moments (raw, PSF-convolved) of observation and reconstructions
#    -> T = Qxx + Qyy, Q1 = Qxx - Qyy, Q2 = 2 Qxy (from sigma = det(Q)^1/4 and the distortion: T = 2 sigma^2 /
#    sqrt(1 - |e|^2), Q1 = e1 T, Q2 = e2 T); biases before (raw moments) and after REGAUSS with the full PSF models;
#    size ratio T_rec / T_obs against the anisotropic slopes of Q1, Q2 (1 + m_raw ~ slope_Q / (1 + b_T)); intercept of
#    Q2 (px^2, and / T); the same in S/N_i and resolution-factor (R2 = 1 - T_PSF / T_obs) tertiles; the full 2 x 2
#    response matrix e_rec = (1 + M) e_obs + c, raw and REGAUSS, with paired bootstrap intervals (m11 - m22, flat8 -
#    original).
# 4. head_eval (2026-11-29, after the retraining of the flat8 inference network with a non-linear head,
#    dbl2_rubin_vae_flat8_mlphead): the new encoder on the galaxies of step 1, the same 16 fixed draws: NLL, KL,
#    ELBO; the fraction of the amortisation gap recovered against the latents optimised in step 1 (per galaxy
#    (ELBO_new - ELBO_flat8) / (ELBO_optimised - ELBO_flat8), and the ratio of the summed gains, bootstrap); m, c
#    (REGAUSS, full PSF models), centroid and size of D(mu) for flat8's encoder, the new one and the optimised
#    latents (paired bootstrap new - flat8); encoder parameters and inference time. The decoder must be flat8's
#    (checked).
# Figures and tables on W&B (group diagnostics); every number in json, every per-galaxy measurement in npz.
# Usage:
#   python scripts/inspect/flat8_limits.py config/ml_jeanzay.yaml latent             (GPU job)
#   JAX_PLATFORMS=cpu python scripts/inspect/flat8_limits.py config/ml_jeanzay.yaml probes  [--probes-dir DIR]
#   JAX_PLATFORMS=cpu python scripts/inspect/flat8_limits.py config/ml_jeanzay.yaml analyse
# (outputs in <deblend>/diagnostics/flat8_limits; DIR default $SCRATCH/encoder_probes, the original extraction.)

import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ORIGINAL_COLOR, NEW_COLOR = "#257de0", "#f47230"     # categorical slots 1 and 2 (dataviz default palette)
TAGS = ("original", "new")
LABEL = dict(original="original (conv)", new="flat8")
GROUPS = ((100.0, 200.0), (200.0, 1e9))
INK, GRID, SOFT = "#3d3d3d", "#e2e2e2", "#9c9c9c"


def note(msg):
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        rss = float("nan")
    print(f"[{time.time() - T0:6.1f} s, peak {rss:5.1f} GB] {msg}", flush=True)


def enc_w(enc, w):
    # The likelihood weights for an encoder that reads the inverse variances (ImageEncoder.ivar_scale), else nothing.
    return {} if getattr(enc, "ivar_scale", None) is None else dict(w=w)


def out_dir(cfg, out=None):
    from dp2_cutouts.deblend import data
    p = Path(out or (data.deblend_dir(cfg) / "diagnostics" / "flat8_limits"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def true_psf_dir(cfg, d=None):
    from dp2_cutouts.deblend import data
    return Path(d or (data.deblend_dir(cfg) / "diagnostics" / "true_psf"))


def style(a, title, xlabel=None, ylabel=None):
    a.set_title(title, fontsize=10.5, color=INK, loc="left")
    a.grid(True, color=GRID, lw=0.8)
    a.set_axisbelow(True)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    if xlabel:
        a.set_xlabel(xlabel, color=INK)
    if ylabel:
        a.set_ylabel(ylabel, color=INK)


def set_labels(ref, new):
    # Labels of the two compared runs (the defaults describe the original / flat8 pair of the first diagnostics).
    if (ref, new) != ("dbl2_rubin_vae", "dbl2_rubin_vae_flat8"):
        LABEL.update(original=str(ref), new=str(new))


def group_labels(snr):
    def one(s):
        for lo, hi in GROUPS:
            if lo <= s < hi:
                return f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"
        return f"<{GROUPS[0][0]:g}"
    return np.array([one(s) for s in snr])


# ============================================================================= 1. latent optimisation (GPU)
def latent(cfg, ref="dbl2_rubin_vae", new="dbl2_rubin_vae_flat8", psf_dir=None, out=None, steps=500, lr=0.03,
           draws=2, eval_draws=16, seed=0, max_gpu_s=300.0, min_steps=50, tol=1e-3):
    import jax
    import jax.numpy as jnp
    from keras import ops

    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.rubin_model import load_rubin_model
    from latent_refine_test import converged
    out = out_dir(cfg, out)
    set_labels(ref, new)
    inp = np.load(true_psf_dir(cfg, psf_dir) / "inputs.npz")
    rows = np.asarray(inp["rows"])
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"]))
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    x, _ = data.D1Batches(cfg, "val", len(rows), False, indices=rows, fields=("rubin",), meta_columns=cols)[0]
    note(f"{len(rows)} galaxies read (those of true_psf_regauss.py: full PSF models)")
    ib = list(cfg["rubin"]["bands"]).index("i")
    if not np.allclose(np.asarray(x["r_flux"])[..., ib], inp["img_obs"], rtol=1e-5, atol=1e-3):
        raise RuntimeError("the observations differ from true_psf/inputs.npz")
    cond = x.get("r_psf")
    c = None if cond is None else jnp.asarray(cond)
    flux, w = jnp.asarray(x["r_flux"]), jnp.asarray(x["r_w"])
    key = jax.random.PRNGKey(seed)
    saved = dict(rows=rows, snr_i=st.meta["snr_i"].to_numpy(float)[rows])
    gpu = 0.0
    for tag, run_ in zip(TAGS, (ref, new)):
        # rubin_model.RubinModel: the whole variational posterior (32-D, or 32 + 6 for the factorised VAE, whose
        # amplitude KL is to its conditional prior at the drawn z_m)
        rm = load_rubin_model(cfg, run_)
        t_start = time.time()
        mu0, lv0 = (jnp.asarray(ops.convert_to_numpy(a)) for a in rm.posterior(jnp.asarray(x["r_in"]), c, w))
        B, d = mu0.shape

        def decode(z, rm=rm):
            K = z.shape[1]
            cc = None if c is None else jnp.repeat(c[:, None], K, 1).reshape(B * K, -1)
            img = rm.decode(z.reshape(B * K, d), cc)
            return img.reshape(B, K, *img.shape[1:])

        def terms(mu, lv, eps, decode=decode, rm=rm):
            z = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps
            img = decode(z)
            nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
            kl_m, kl_a = rm.kl_terms(mu, lv, z, c)
            return nll, kl_m + kl_a, img[..., ib], kl_a

        def loss(p, eps, terms=terms):
            nll, kl, _, _ = terms(p[0], p[1], eps)
            return jnp.mean(nll + kl)

        grad = jax.jit(jax.value_and_grad(loss))
        ev = jax.jit(terms)
        dmu = jax.jit(lambda mu, decode=decode: decode(mu[:, None])[:, 0, ..., ib])
        eps_eval = jax.random.normal(jax.random.fold_in(key, 1), (B, eval_draws, d))   # as latent_refine_test

        def summary(mu, lv):
            nll, kl, smp, kla = (np.asarray(a) for a in ev(mu, lv, eps_eval))
            saved[f"{tag}_kla_{'after' if mu is not mu0 else 'before'}"] = kla
            return nll, kl, smp.astype(np.float32), np.asarray(dmu(mu)).astype(np.float32)

        before = summary(mu0, lv0)
        p = [mu0, lv0]
        m = [jnp.zeros_like(a) for a in p]
        v = [jnp.zeros_like(a) for a in p]
        b1, b2, e_ = 0.9, 0.999, 1e-8
        curve, done, cut = [], False, False
        share = (max_gpu_s - gpu) if tag == "new" else max_gpu_s / 2
        for t in range(1, steps + 1):
            e = jax.random.normal(jax.random.fold_in(key, 100 + t), (B, draws, d))
            val, g = grad(p, e)
            curve.append(float(val))
            for i in range(2):
                m[i] = b1 * m[i] + (1 - b1) * g[i]
                v[i] = b2 * v[i] + (1 - b2) * g[i] ** 2
                p[i] = p[i] - lr * (m[i] / (1 - b1 ** t)) / (jnp.sqrt(v[i] / (1 - b2 ** t)) + e_)
            if converged(curve, tol=tol, min_steps=min_steps):
                done = True
                break
            if time.time() - t_start > share - 15:
                cut = True
                break
        after = summary(p[0], p[1])
        t_model = time.time() - t_start
        gpu += t_model
        note(f"{tag} ({run_}): {len(curve)} steps, converged {done}{' (cut by the GPU budget)' if cut else ''}, "
             f"loss {curve[0]:.1f} -> {curve[-1]:.1f}, {t_model:.0f} s of GPU work")
        for st_, (nll, kl, smp, im) in (("before", before), ("after", after)):
            saved.update({f"{tag}_{st_}_nll": nll, f"{tag}_{st_}_kl": kl, f"{tag}_{st_}_samples": smp,
                          f"{tag}_{st_}_dmu": im})
        saved.update({f"{tag}_mu0": np.asarray(mu0), f"{tag}_lv0": np.asarray(lv0), f"{tag}_mu1": np.asarray(p[0]),
                      f"{tag}_lv1": np.asarray(p[1]), f"{tag}_curve": np.asarray(curve),
                      f"{tag}_converged": np.asarray(done), f"{tag}_cut": np.asarray(cut)})
    saved["meta"] = json.dumps(dict(ref=ref, new=new, steps=steps, lr=lr, draws=draws, eval_draws=eval_draws,
                                    seed=seed, gpu_s=round(gpu, 1), max_gpu_s=max_gpu_s))
    np.savez(out / "latent_opt.npz", **saved)
    note(f"latent optimisation of both models: {gpu:.0f} s of GPU work -> {out / 'latent_opt.npz'}")


# ============================================================================= shared measurements
def regauss(img, valid, psf_img):
    from true_psf_regauss import regauss as rg
    return rg(img, valid, psf_img)


def hsm_moments(img, valid):
    # Raw adaptive moments (PSF-convolved): distortion e1, e2, sigma = det(Q)^1/4, T, Q1, Q2, centroid (x, y offsets
    # from the stamp centre, pixels). NaN on failure.
    from dp2_cutouts.pairs import common
    n = img.shape[0]
    c = (n - 1) / 2.0
    m = common.moments(img, valid.astype(np.int32), (c, c))
    if not m["ok"]:
        return dict(e1=np.nan, e2=np.nan, sigma=np.nan, T=np.nan, Q1=np.nan, Q2=np.nan, x=np.nan, y=np.nan)
    e2_ = m["e1"] ** 2 + m["e2"] ** 2
    T = 2 * m["sigma"] ** 2 / np.sqrt(max(1 - e2_, 1e-12))
    return dict(e1=m["e1"], e2=m["e2"], sigma=m["sigma"], T=T, Q1=m["e1"] * T, Q2=m["e2"] * T, x=m["x"] - c,
                y=m["y"] - c)


def moments_table(imgs, valid):
    keys = ("e1", "e2", "sigma", "T", "Q1", "Q2", "x", "y")
    r = [hsm_moments(imgs[i], valid[i]) for i in range(len(imgs))]
    return {k: np.array([q[k] for q in r], float) for k in keys}


def finite_e(e):
    e = np.asarray(e, float)
    return np.where(np.isfinite(e) & (np.abs(e) < 1), e, np.nan)


def mc_boot(eo, er, idx):
    # m, c of er = (1 + m) eo + c; point and bootstrap (idx (B, n)).
    def st(x, y):
        xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
        s = ((x - xm) * (y - ym)).sum(-1) / ((x - xm) ** 2).sum(-1)
        return np.stack([s - 1, ym[..., 0] - s * xm[..., 0]], -1)
    return st(eo, er), st(eo[idx], er[idx])


def civ(point, boots):
    lo, hi = np.percentile(boots, [2.5, 97.5], 0)
    return dict(value=float(point), ci=[float(lo), float(hi)])


def ci_str(d, f="{:+.3f}"):
    if d is None:
        return "n/a"
    return f"{f.format(d['value'])} [{f.format(d['ci'][0])}, {f.format(d['ci'][1])}]"


# ============================================================================= 1. analyse the latent optimisation
def analyse_latent(cfg, out, inp, P, boot, rng):
    L = dict(np.load(out / "latent_opt.npz"))
    meta = json.loads(str(L["meta"]))
    set_labels(meta["ref"], meta["new"])
    if not np.array_equal(L["rows"], inp["rows"]):
        raise RuntimeError("latent_opt.npz and true_psf/inputs.npz are not on the same galaxies")
    valid = inp["valid"].astype(bool)
    N = len(valid)
    psfs = [P["kernel"][i] for i in range(N)]
    obs_e = np.array([regauss(inp["img_obs"][i], valid[i], psfs[i])[:2] for i in range(N)], float)
    obs_m = moments_table(inp["img_obs"], valid)
    labels = group_labels(L["snr_i"])
    meas = {}
    for t in TAGS:
        for s in ("before", "after"):
            dm = L[f"{t}_{s}_dmu"]
            smp = L[f"{t}_{s}_samples"]
            e_dmu = np.array([regauss(dm[i], valid[i], psfs[i])[:2] for i in range(N)], float)
            e_smp = np.array([[regauss(smp[i, k], valid[i], psfs[i])[:2] for k in range(smp.shape[1])]
                              for i in range(N)], float)                    # (N, K, 2)
            e_smp_mean = np.nanmean(finite_e(e_smp), 1)
            e_mean_img = np.array([regauss(smp[i].mean(0), valid[i], psfs[i])[:2] for i in range(N)], float)
            meas[(t, s)] = dict(dmu=finite_e(e_dmu), samples_mean=e_smp_mean, mean_image=finite_e(e_mean_img),
                                mom=moments_table(dm, valid), nll=L[f"{t}_{s}_nll"], kl=L[f"{t}_{s}_kl"])
        note(f"latent ({t}): shapes of D(mu), of the {L[f'{t}_before_samples'].shape[1]} draws and of the mean image "
             "measured, before and after")
    eo = finite_e(obs_e)
    res = dict(meta=meta, n=int(N), groups={}, gap={}, converged={t: bool(L[f"{t}_converged"]) for t in TAGS},
               steps={t: int(len(L[f"{t}_curve"])) for t in TAGS}, cut={t: bool(L[f"{t}_cut"]) for t in TAGS})
    ests = ("dmu", "samples_mean", "mean_image")
    for g in list(dict.fromkeys(labels)) + ["all"]:
        sel = np.ones(N, bool) if g == "all" else labels == g
        gi = np.flatnonzero(sel)
        idx = rng.integers(0, len(gi), (boot, len(gi)))
        r = dict(n=int(len(gi)))
        elbo = {}
        for t in TAGS:
            for s in ("before", "after"):
                q = meas[(t, s)]
                e_ = -(q["nll"] + q["kl"])[gi]
                elbo[(t, s)] = e_
                r[f"{t}/{s}"] = dict(nll=float(np.median(q["nll"][gi])), kl=float(np.median(q["kl"][gi])),
                                     elbo=float(np.median(e_)))
                for est in ests:
                    for j, comp in enumerate(("e1", "e2")):
                        ok = np.isfinite(eo[gi, j]) & np.isfinite(q[est][gi, j])
                        a, b = eo[gi, j], q[est][gi, j]
                        if ok.sum() < 10:
                            continue
                        # bootstrap on the valid galaxies of this pair
                        ii = np.flatnonzero(ok)
                        bi = rng.integers(0, len(ii), (boot, len(ii)))
                        pt, bt = mc_boot(a[ii], b[ii], bi)
                        r[f"{t}/{s}"][f"{est}/m_{comp}"] = civ(pt[0], bt[:, 0])
                        r[f"{t}/{s}"][f"{est}/c_{comp}"] = civ(pt[1], bt[:, 1])
                        r[f"{t}/{s}"][f"{est}/abs_de_{comp}"] = float(np.median(np.abs(b[ii] - a[ii])))
                        sxx = float(((a[ii] - a[ii].mean()) ** 2).sum())
                        r[f"{t}/{s}"][f"{est}/R2id_{comp}"] = float(1 - ((b[ii] - a[ii]) ** 2).sum() / sxx)
                        r[f"{t}/{s}"][f"{est}/rho2_{comp}"] = float(np.corrcoef(a[ii], b[ii])[0, 1] ** 2)
                mo = q["mom"]
                ok = np.isfinite(mo["sigma"][gi]) & np.isfinite(obs_m["sigma"][gi])
                r[f"{t}/{s}"]["size_ratio_median"] = float(np.median(mo["sigma"][gi][ok] / obs_m["sigma"][gi][ok]))
                dc = np.hypot(mo["x"][gi] - obs_m["x"][gi], mo["y"][gi] - obs_m["y"][gi])
                r[f"{t}/{s}"]["centroid_offset_median_px"] = float(np.nanmedian(dc))
            gap = elbo[(t, "after")] - elbo[(t, "before")]
            r[f"{t}/gap_median"] = civ(np.median(gap), np.median(gap[idx], 1))
            r[f"{t}/gap_rel_nll_median"] = float(np.median(gap / meas[(t, "before")]["nll"][gi]))
        dg = (elbo[("new", "after")] - elbo[("new", "before")]) - (elbo[("original", "after")]
                                                                   - elbo[("original", "before")])
        r["gap_new_minus_original"] = civ(np.median(dg), np.median(dg[idx], 1))
        res["groups"][g] = r
    res["_meas"] = meas
    res["_obs_e"] = eo
    res["_curves"] = {t: L[f"{t}_curve"] for t in TAGS}
    return res


# ============================================================================= 3. origin of the residual biases
def matrix_fit(eo, er, idx):
    # er (n, 2) = (I + M) eo + c: rows (m11, m12, c1), (m21, m22, c2); point and bootstrap (B, 6).
    def fit(X, Y):
        A = np.concatenate([X, np.ones(X.shape[:-1] + (1,))], -1)           # (..., n, 3)
        AtA = np.einsum("...ni,...nj->...ij", A, A) + 1e-12 * np.eye(3)
        AtY = np.einsum("...ni,...nk->...ik", A, Y)
        beta = np.linalg.solve(AtA, AtY)                                     # (..., 3, 2): rows e1, e2, 1
        return np.stack([beta[..., 0, 0] - 1, beta[..., 1, 0], beta[..., 2, 0],
                         beta[..., 0, 1], beta[..., 1, 1] - 1, beta[..., 2, 1]], -1)
    return fit(eo, er), fit(eo[idx], er[idx])


MATRIX = ("m11", "m12", "c1", "m21", "m22", "c2")


def analyse_moments(cfg, inp, Tm, P, boot, rng):
    valid = inp["valid"].astype(bool)
    N = len(valid)
    mom = {k: moments_table(inp[f"img_{k}"], valid) for k in ("obs", "original", "new")}
    from dp2_cutouts.pairs import common
    Tpsf = []
    for i in range(N):
        mp = common.moments(P["kernel"][i])
        Tpsf.append(2 * mp["sigma"] ** 2 / np.sqrt(max(1 - mp["e1"] ** 2 - mp["e2"] ** 2, 1e-12)) if mp["ok"]
                    else np.nan)
    Tpsf = np.asarray(Tpsf)
    R2 = 1 - Tpsf / mom["obs"]["T"]
    rg = {k: finite_e(Tm[f"true_{k}_e"]) for k in ("obs", "original", "new")}
    raw = {k: finite_e(np.stack([mom[k]["e1"], mom[k]["e2"]], 1)) for k in ("obs", "original", "new")}
    good = np.ones(N, bool)
    for d_ in (rg, raw):
        for k in d_:
            good &= np.all(np.isfinite(d_[k]), 1)
    for k in mom:
        good &= np.isfinite(mom[k]["T"])
    good &= np.isfinite(R2)
    gi = np.flatnonzero(good)
    n = len(gi)
    idx = rng.integers(0, n, (boot, n))
    res = dict(n=int(N), n_common=int(n), R2_median=float(np.median(R2[gi])),
               R2_range=[float(R2[gi].min()), float(R2[gi].max())], overall={}, bins={})

    def block(sel_idx, bidx):
        out = {}
        for t in TAGS:
            o = {}
            for kind, E in (("raw", raw), ("regauss_true_psf", rg)):
                pt, bt = matrix_fit(E["obs"][sel_idx], E[t][sel_idx], bidx)
                o[kind] = {nm: civ(pt[i], bt[:, i]) for i, nm in enumerate(MATRIX)}
                o[kind]["m11-m22"] = civ(pt[0] - pt[4], bt[:, 0] - bt[:, 4])
                for j, comp in enumerate(("e1", "e2")):           # diagonal-only m, c (the earlier definition)
                    p2, b2 = mc_boot(E["obs"][sel_idx, j], E[t][sel_idx, j], bidx)
                    o[kind][f"m_{comp}"] = civ(p2[0], b2[:, 0])
                    o[kind][f"c_{comp}"] = civ(p2[1], b2[:, 1])
            To, Tr = mom["obs"]["T"][sel_idx], mom[t]["T"][sel_idx]
            ratio = Tr / To
            o["size_bias_T"] = civ(np.median(ratio) - 1, np.median(ratio[bidx], 1) - 1)
            for q in ("Q1", "Q2"):
                pt, bt = mc_boot(mom["obs"][q][sel_idx], mom[t][q][sel_idx], bidx)
                o[f"slope_{q}"] = civ(pt[0] + 1, bt[:, 0] + 1)
                o[f"intercept_{q}_px2"] = civ(pt[1], bt[:, 1])
                medT = np.median(To)
                o[f"intercept_{q}_over_T"] = civ(pt[1] / medT, bt[:, 1] / np.median(To[bidx], 1))
            for j, q in enumerate(("Q1", "Q2")):
                o[f"predicted_m_raw_e{j + 1}"] = float(o[f"slope_{q}"]["value"] / (1 + o["size_bias_T"]["value"]) - 1)
            out[t] = o
        d = {}
        for kind in ("raw", "regauss_true_psf"):
            for nm in ("m11", "m22", "c1", "c2", "m11-m22"):
                a = out["new"][kind][nm]["value"] - out["original"][kind][nm]["value"]
                d[f"{kind}/{nm}"] = dict(value=float(a))
        out["new_minus_original"] = d
        return out

    res["overall"] = block(gi, idx)
    # paired bootstrap of the differences new - original (same resampled galaxies)
    for kind, E in (("raw", raw), ("regauss_true_psf", rg)):
        pts, bts = {}, {}
        for t in TAGS:
            pts[t], bts[t] = matrix_fit(E["obs"][gi], E[t][gi], idx)
        for i, nm in enumerate(MATRIX):
            res["overall"]["new_minus_original"][f"{kind}/{nm}"] = civ(pts["new"][i] - pts["original"][i],
                                                                       bts["new"][:, i] - bts["original"][:, i])
        dd = (pts["new"][0] - pts["new"][4]) - (pts["original"][0] - pts["original"][4])
        bd = (bts["new"][:, 0] - bts["new"][:, 4]) - (bts["original"][:, 0] - bts["original"][:, 4])
        res["overall"]["new_minus_original"][f"{kind}/m11-m22"] = civ(dd, bd)
    # tertiles of S/N_i and R2
    for name, v in (("snr_i", inp["snr_i"]), ("R2", R2)):
        edges = np.quantile(v[gi], [0, 1 / 3, 2 / 3, 1])
        res["bins"][name] = []
        for b in range(3):
            lo, hi = edges[b], edges[b + 1]
            s = gi[(v[gi] >= lo) & ((v[gi] <= hi) if b == 2 else (v[gi] < hi))]
            bi = rng.integers(0, len(s), (boot, len(s)))
            res["bins"][name].append(dict(lo=float(lo), hi=float(hi), n=int(len(s)), median=float(np.median(v[s])),
                                          **block(s, bi)))
    res["_mom"] = mom
    res["_R2"] = R2
    res["_gi"] = gi
    res["_raw"], res["_rg"] = raw, rg
    return res


# ============================================================================= 2. probes (CPU)
PROBE_TARGETS = ("e1_rg", "e2_rg", "sigma", "log_flux_i", "cx", "cy")
ORIG_LAYERS = ("input", "down1", "down2", "down3", "down4", "conv1x1", "embed", "mu", "z")
FLAT_LAYERS = ("input", "down1", "down2", "down3", "dilated", "mu", "z")


def flat8_activations(enc, act_input, psf, chunk=125):
    # The flat8 encoder layer by layer from the normalised input (normalise_input already applied at extraction).
    import jax.numpy as jnp

    from dp2_cutouts.deblend.layers import with_cond
    emb = enc.embed
    n = int(round((act_input.shape[1] / 6) ** 0.5))
    acts = {k: [] for k in ("down1", "down2", "down3", "dilated", "mu", "lv")}
    for s in range(0, len(act_input), chunk):
        h = jnp.asarray(act_input[s:s + chunk].reshape(-1, n, n, 6))
        for i, b in enumerate(emb.blocks):
            h = b(h)
            acts[f"down{i + 1}"].append(np.asarray(h, np.float32).reshape(len(h), -1))
        h = emb.dil_act(emb.dil(h))
        acts["dilated"].append(np.asarray(h, np.float32).reshape(len(h), -1))
        cond = None if psf.shape[1] == 0 else jnp.asarray(psf[s:s + chunk])
        mu, lv = enc.head(with_cond(emb.flat(h), cond))
        acts["mu"].append(np.asarray(mu, np.float32))
        acts["lv"].append(np.asarray(lv, np.float32))
    return {k: np.concatenate(v) for k, v in acts.items()}


def original_check(enc, act_input, act_down1, chunk=64):
    # The stored activations are reproduced from act_input by the original's first level: the path is right.
    import jax.numpy as jnp
    n = int(round((act_input.shape[1] / 6) ** 0.5))
    h = enc.embed.blocks[0](jnp.asarray(act_input[:chunk].reshape(-1, n, n, 6)))
    return float(np.max(np.abs(np.asarray(h).reshape(len(h), -1) - act_down1[:chunk])))


def probes(cfg, probes_dir=None, ref="dbl2_rubin_vae", new="dbl2_rubin_vae_flat8", out=None, ks=(256, 32), seed=0,
           mlp_kw=None):
    import encoder_probes as ep
    from latent_refine_test import load_rubin_vae
    out = out_dir(cfg, out)
    pdir = Path(probes_dir or os.path.join(os.environ.get("SCRATCH", "."), "encoder_probes"))
    ztr, zva = (dict(np.load(pdir / f"features_{sp}.npz")) for sp in ("train", "val"))
    orig = json.loads((pdir / "probes.json").read_text())
    note(f"original features read from {pdir}: {len(ztr['rows'])} train, {len(zva['rows'])} val")
    enc_o, _, _ = load_rubin_vae(cfg, ref)
    dev = original_check(enc_o, ztr["act_input"], ztr["act_down1"])
    if dev > 1e-3:
        raise RuntimeError(f"act_input does not reproduce the stored down1 of the original ({dev:.2e})")
    enc_n, _, _ = load_rubin_vae(cfg, new)
    rng = np.random.default_rng(seed + 7)
    d = ztr["act_mu"].shape[1]
    feats = {"original": {}, "new": {}}
    for sp, z in (("train", ztr), ("val", zva)):
        eps = rng.standard_normal((len(z["rows"]), d)).astype(np.float32)
        lv_o = z["act_mu_logvar"][:, d:]
        feats["original"][sp] = dict(z=z["act_mu"] + np.exp(0.5 * lv_o) * eps)
        a = flat8_activations(enc_n, z["act_input"], z["psf"])
        a["z"] = a["mu"] + np.exp(0.5 * a["lv"]) * eps
        a["input"] = z["act_input"]
        feats["new"][sp] = a
        feats["original"][sp]["sigma_post_median"] = float(np.median(np.exp(0.5 * lv_o)))
        feats["new"][sp]["sigma_post_median"] = float(np.median(np.exp(0.5 * a["lv"])))
    note(f"flat8 activations computed on the CPU (check of the original path: {dev:.1e}); z drawn with the same eps")
    sh_tr, _ = ep.targets(cfg, ztr)
    sh_va, _ = ep.targets(cfg, zva)
    res = dict(n_train=int(len(ztr["rows"])), n_val=int(len(zva["rows"])), ks=list(ks), targets=list(PROBE_TARGETS),
               original_layers=list(ORIG_LAYERS), flat8_layers=list(FLAT_LAYERS), r2={"original": {}, "new": {}},
               dims={"original": orig.get("dims", {}), "new": {}}, retained={"original": {}, "new": {}},
               posterior_sigma_median={t: feats[t]["val"]["sigma_post_median"] for t in TAGS})
    for la in ORIG_LAYERS[:-1]:
        for k in ks:
            s = orig["shape"][f"{la}|k{k}"]
            res["r2"]["original"][f"{la}|k{k}"] = dict(linear=s["linear"], mlp=s["mlp"])
            res["retained"]["original"][f"{la}|k{k}"] = orig["retained"][f"{la}|k{k}"]["variance"]

    def run_probe(tag, la, xtr, xva):
        res["dims"][tag][la] = int(xtr.shape[1])
        for k in ks:
            ftr, fva, kk, ret = ep.features(xtr.astype(np.float64), xva.astype(np.float64), k, ztr["psf"], zva["psf"])
            pl = ep.ridge(ftr, sh_tr, fva, seed=seed)
            pm = ep.mlp(ftr, sh_tr, fva, seed=seed, **(mlp_kw or {}))
            res["r2"][tag][f"{la}|k{k}"] = dict(linear=[ep.r2(sh_va[:, j], pl[:, j]) for j in range(sh_tr.shape[1])],
                                               mlp=[ep.r2(sh_va[:, j], pm[:, j]) for j in range(sh_tr.shape[1])])
            res["retained"][tag][f"{la}|k{k}"] = ret
        note(f"{LABEL[tag]} {la} ({xtr.shape[1]} dims) probed")

    run_probe("original", "z", feats["original"]["train"]["z"], feats["original"]["val"]["z"])
    for la in FLAT_LAYERS:
        if la == "input":           # the same input as the original: its R^2 are the original's
            for k in ks:
                res["r2"]["new"][f"input|k{k}"] = res["r2"]["original"][f"input|k{k}"]
            res["dims"]["new"]["input"] = res["dims"]["original"].get("input")
            continue
        run_probe("new", la, feats["new"]["train"][la], feats["new"]["val"][la])
    # mu -> z loss
    res["mu_to_z"] = {t: {k: {p: [float(a - b) for a, b in zip(res["r2"][t][f"z|k{k}"][p], res["r2"][t][f"mu|k{k}"][p])]
                              for p in ("linear", "mlp")} for k in ks} for t in TAGS}
    (out / "probes_flat8.json").write_text(json.dumps(res, indent=1))
    fig = plot_probes(res, out / "probes_flat8.png")
    print_probes(res)
    to_wandb("flat8 limits: probes", {"probes/figure": fig}, tables=probe_tables(res))
    note(f"probes written to {out}")
    return res


def plot_probes(res, path, k=256):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos_o = {la: i for i, la in enumerate(ORIG_LAYERS)}
    pos_n = dict(input=0, down1=1, down2=2, down3=3, dilated=5, mu=7, z=8)
    fig, axes = plt.subplots(2, 3, figsize=(19, 9.5))
    for a, (j, tg) in zip(axes.ravel(), enumerate(PROBE_TARGETS)):
        for t, pos, layers in (("original", pos_o, ORIG_LAYERS), ("new", pos_n, FLAT_LAYERS)):
            col = ORIGINAL_COLOR if t == "original" else NEW_COLOR
            for p, ls, mk in (("linear", "-", "o"), ("mlp", "--", "s")):
                xs = [pos[la] for la in layers if f"{la}|k{k}" in res["r2"][t]]
                ys = [res["r2"][t][f"{la}|k{k}"][p][j] for la in layers if f"{la}|k{k}" in res["r2"][t]]
                a.plot(xs, ys, ls=ls, marker=mk, color=col, lw=2, ms=6, mfc=col if p == "linear" else "white",
                       label=f"{LABEL[t]}, {'ridge' if p == 'linear' else 'MLP'}")
        a.set_xticks(range(len(ORIG_LAYERS)))
        a.set_xticklabels(["input", "down1\n59→30", "down2\n→15", "down3\n→8", "down4 (orig)\n→4",
                           "1×1 (orig) /\ndilated (flat8)", "embed 256\n(orig)", "μ", "z"], fontsize=7.5)
        a.set_ylim(-0.1, 1.02)
        a.axhline(0, color=SOFT, lw=0.8)
        style(a, f"{tg}: R² on val (PCA {k} + PSF)")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle(f"Layer probes, original vs flat8 — {res['n_train']} train / {res['n_val']} val galaxies at S/N_i ≥ 80"
                 f", same targets (REGAUSS with the catalogue Gaussian PSF); z = μ + σ ε (same ε for both models)",
                 fontsize=12.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def print_probes(res):
    for k in res["ks"]:
        print(f"\nProbes, R^2 on val, PCA {k} + PSF, ridge / MLP ({res['n_train']} train, {res['n_val']} val)")
        print(f"{'model':>9s} {'layer':>9s} " + " ".join(f"{t:>13s}" for t in PROBE_TARGETS))
        for t, layers in (("original", ORIG_LAYERS), ("new", FLAT_LAYERS)):
            for la in layers:
                r = res["r2"][t].get(f"{la}|k{k}")
                if r is None:
                    continue
                print(f"{LABEL[t][:9]:>9s} {la:>9s} " + " ".join(f"{a:+5.2f}/{b:+5.2f}".rjust(13)
                                                                  for a, b in zip(r["linear"], r["mlp"])))
        for t in TAGS:
            d = res["mu_to_z"][t][k]
            print(f"  {LABEL[t]}: R^2(z) - R^2(mu), ridge / MLP: " + ", ".join(
                f"{tg} {a:+.2f}/{b:+.2f}" for tg, a, b in zip(PROBE_TARGETS, d["linear"], d["mlp"])))
    print("median posterior sigma (val): " + ", ".join(f"{LABEL[t]} {v:.3f}"
                                                      for t, v in res["posterior_sigma_median"].items()))


def probe_tables(res):
    rows = []
    for t in TAGS:
        for key, v in res["r2"][t].items():
            la, k = key.split("|k")
            for p in ("linear", "mlp"):
                rows.append([LABEL[t], la, int(k), p] + [float(a) for a in v[p]])
    return {"probes/r2": (["model", "layer", "pca_k", "probe"] + list(PROBE_TARGETS), rows)}


# ============================================================================= analyse (CPU): 1 and 3
def load_true_psf(pd_, inp):
    P = dict(np.load(pd_ / "psf_models_i.npz"))
    if not np.array_equal(P["object_id"], inp["object_id"]):
        order = {int(o): i for i, o in enumerate(P["object_id"])}
        sel = np.array([order[int(o)] for o in inp["object_id"]])
        P = {k: (v[sel] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(sel) else v) for k, v in P.items()}
    if not P["ok"].all():
        raise RuntimeError("a PSF model is missing")
    return P


def analyse(cfg, psf_dir=None, out=None, boot=3000, seed=0):
    out = out_dir(cfg, out)
    pd_ = true_psf_dir(cfg, psf_dir)
    inp = dict(np.load(pd_ / "inputs.npz"))
    P = load_true_psf(pd_, inp)
    Tm = dict(np.load(pd_ / "true_psf_measurements.npz"))
    rng = np.random.default_rng(seed)
    lat = analyse_latent(cfg, out, inp, P, boot, rng) if (out / "latent_opt.npz").exists() else None
    # The moments section reads the reconstructions of the true-PSF export: only when they are those of the two
    # runs of the latent optimisation (or without it).
    exp_meta = json.loads(str(inp["meta"]))
    same = lat is None or (exp_meta.get("ref"), exp_meta.get("new")) == (lat["meta"]["ref"], lat["meta"]["new"])
    mom = analyse_moments(cfg, inp, Tm, P, boot, rng) if same else None
    if not same:
        print(f"(moments section skipped: the true-PSF export holds {exp_meta.get('ref')} / {exp_meta.get('new')})")
    note("measurements done")
    figs = {}
    if lat is not None:
        figs["latent/figure"] = plot_latent(lat, out / "latent_gap.png")
    if mom is not None:
        figs["moments/figure"] = plot_moments(mom, out / "moments_bias.png")
    res = dict(latent=strip(lat), moments=strip(mom))
    (out / "flat8_limits.json").write_text(json.dumps(res, indent=1))
    save = {}
    if lat is not None:
        for (t, s), q in lat["_meas"].items():
            for k in ("dmu", "samples_mean", "mean_image"):
                save[f"lat_{t}_{s}_{k}"] = q[k]
            for k, v in q["mom"].items():
                save[f"lat_{t}_{s}_mom_{k}"] = v
        save["lat_obs_e"] = lat["_obs_e"]
    if mom is not None:
        for k, v in mom["_mom"].items():
            for q, a in v.items():
                save[f"mom_{k}_{q}"] = a
        save["R2"], save["common"] = mom["_R2"], mom["_gi"]
    np.savez_compressed(out / "flat8_limits_measurements.npz", **save)
    print_analyse(lat, mom)
    to_wandb("flat8 limits: amortisation gap and moments", figs, tables=analyse_tables(lat, mom))
    note(f"written to {out}")
    return lat, mom


def strip(r):
    if r is None:
        return None

    def conv(v):
        if isinstance(v, dict):
            return {str(k): conv(u) for k, u in v.items() if not str(k).startswith("_")}
        if isinstance(v, (list, tuple)):
            return [conv(u) for u in v]
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else float(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.ndarray):
            return None
        return v
    return conv(r)


def print_analyse(lat, mom):
    if lat is not None:
        print(f"\n1. Amortisation gap: {lat['n']} galaxies at S/N_i >= 100 with full PSF models; steps "
              f"{lat['steps']}, converged {lat['converged']}, cut by the GPU budget {lat['cut']}; "
              f"GPU {lat['meta']['gpu_s']} s")
        for g, r in lat["groups"].items():
            print(f"\n  S/N_i {g} (n = {r['n']})")
            for t in TAGS:
                for s in ("before", "after"):
                    q = r[f"{t}/{s}"]
                    print(f"    {LABEL[t]:16s} {s:6s} NLL {q['nll']:9.1f} KL {q['kl']:6.1f} ELBO {q['elbo']:9.1f}  "
                          f"size {q['size_ratio_median']:.3f} centroid {q['centroid_offset_median_px']:.3f} px  "
                          f"D(mu) R2id / rho2: e1 {q.get('dmu/R2id_e1', float('nan')):.3f} / "
                          f"{q.get('dmu/rho2_e1', float('nan')):.3f}, e2 {q.get('dmu/R2id_e2', float('nan')):.3f} / "
                          f"{q.get('dmu/rho2_e2', float('nan')):.3f}")
                    for est in ("dmu", "samples_mean", "mean_image"):
                        print(f"      {est:13s} m1 {ci_str(q.get(f'{est}/m_e1'))}  m2 {ci_str(q.get(f'{est}/m_e2'))}"
                              f"  c1 {ci_str(q.get(f'{est}/c_e1'), '{:+.4f}')}  c2 {ci_str(q.get(f'{est}/c_e2'), '{:+.4f}')}"
                              f"  |de| {q.get(f'{est}/abs_de_e1', float('nan')):.3f}/"
                              f"{q.get(f'{est}/abs_de_e2', float('nan')):.3f}")
                print(f"    {LABEL[t]:16s} gap (ELBO after - before, median) {ci_str(r[f'{t}/gap_median'], '{:+.1f}')}"
                      f" nats; relative to NLL {r[f'{t}/gap_rel_nll_median']:+.4f}")
            print(f"    gap {LABEL['new']} - {LABEL['original']} (median of the paired differences) "
                  f"{ci_str(r['gap_new_minus_original'], '{:+.1f}')} nats")
    if mom is None:
        return
    print(f"\n3. Moments and response matrix: {mom['n_common']} galaxies valid in every measurement (of {mom['n']}), "
          f"R2 median {mom['R2_median']:.3f}, range {mom['R2_range'][0]:.2f}-{mom['R2_range'][1]:.2f}")
    for t in TAGS:
        o = mom["overall"][t]
        print(f"\n  {LABEL[t]}: size bias T_rec/T_obs - 1 {ci_str(o['size_bias_T'])}; slope Q1 "
              f"{ci_str(o['slope_Q1'])}, Q2 {ci_str(o['slope_Q2'])}; intercept Q2 {ci_str(o['intercept_Q2_px2'])} px^2 "
              f"({ci_str(o['intercept_Q2_over_T'], '{:+.4f}')} of T); Q1 {ci_str(o['intercept_Q1_over_T'], '{:+.4f}')}"
              f" of T")
        print(f"    predicted raw m from slope_Q / (1 + b_T) - 1: e1 {o['predicted_m_raw_e1']:+.3f}, e2 "
              f"{o['predicted_m_raw_e2']:+.3f}")
        for kind in ("raw", "regauss_true_psf"):
            k = o[kind]
            print(f"    {kind:17s} " + "  ".join(f"{nm} {ci_str(k[nm], '{:+.4f}' if nm.startswith('c') else '{:+.3f}')}"
                                                for nm in ("m11", "m22", "m12", "m21", "c1", "c2", "m11-m22")))
    d = mom["overall"]["new_minus_original"]
    print("\n  flat8 - original (paired): " + "  ".join(f"{k} {ci_str(v, '{:+.4f}')}" for k, v in d.items()
                                                       if "ci" in v))
    for name in ("snr_i", "R2"):
        print(f"\n  tertiles of {name}:")
        for b in mom["bins"][name]:
            for t in TAGS:
                o = b[t]
                print(f"    [{b['lo']:.3g}, {b['hi']:.3g}] n {b['n']:3d} {LABEL[t]:16s} b_T {ci_str(o['size_bias_T'])} "
                      f"Q1 {ci_str(o['slope_Q1'])} Q2 {ci_str(o['slope_Q2'])} | raw m1 {ci_str(o['raw']['m_e1'])} "
                      f"m2 {ci_str(o['raw']['m_e2'])} c2 {ci_str(o['raw']['c_e2'], '{:+.4f}')} | RG m1 "
                      f"{ci_str(o['regauss_true_psf']['m_e1'])} m2 {ci_str(o['regauss_true_psf']['m_e2'])} c2 "
                      f"{ci_str(o['regauss_true_psf']['c_e2'], '{:+.4f}')}")


def errbar(a, x, d, color, mk, filled=True, **kw):
    if d is None:
        return
    a.errorbar(x, d["value"], yerr=[[d["value"] - d["ci"][0]], [d["ci"][1] - d["value"]]], fmt=mk, color=color,
               ms=7, lw=1.8, capsize=3, mfc=color if filled else "white", **kw)


def plot_latent(lat, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(19, 10))
    groups = list(lat["groups"])
    col = dict(original=ORIGINAL_COLOR, new=NEW_COLOR)
    # gap
    a = ax[0, 0]
    for i, g in enumerate(groups):
        for j, t in enumerate(TAGS):
            errbar(a, i + (j - 0.5) * 0.25, lat["groups"][g][f"{t}/gap_median"], col[t], "D",
                   label=LABEL[t] if i == 0 else None)
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([f"S/N {g}" for g in groups])
    a.legend(fontsize=8, frameon=False)
    style(a, "Amortisation gap: ELBO after − before (median, 95 %)", None, "nats")
    # m before / after, three estimators, e1 and e2 (all galaxies)
    r = lat["groups"]["all"]
    for a, comp in ((ax[0, 1], "e1"), (ax[0, 2], "e2")):
        xt, xl = [], []
        x = 0
        for est, en in (("dmu", "D(μ)"), ("samples_mean", "mean of draws' e"), ("mean_image", "e of mean image")):
            for t in TAGS:
                errbar(a, x - 0.12, r[f"{t}/before"].get(f"{est}/m_{comp}"), col[t], "o", filled=False)
                errbar(a, x + 0.12, r[f"{t}/after"].get(f"{est}/m_{comp}"), col[t], "o", filled=True)
                xt.append(x)
                xl.append(f"{en}\n{LABEL[t]}")
                x += 1
            x += 0.5
        a.axhline(0, color=INK, lw=0.8)
        a.set_xticks(xt)
        a.set_xticklabels(xl, fontsize=7)
        style(a, f"m {comp} (REGAUSS, full PSF): open = encoder, filled = optimised latents", None, "m")
    # c2 and c1
    a = ax[1, 0]
    xt, xl, x = [], [], 0
    for comp in ("e1", "e2"):
        for t in TAGS:
            errbar(a, x - 0.12, r[f"{t}/before"].get(f"dmu/c_{comp}"), col[t], "s", filled=False)
            errbar(a, x + 0.12, r[f"{t}/after"].get(f"dmu/c_{comp}"), col[t], "s", filled=True)
            xt.append(x)
            xl.append(f"c {comp}\n{LABEL[t]}")
            x += 1
    a.axhline(0, color=INK, lw=0.8)
    a.set_xticks(xt)
    a.set_xticklabels(xl, fontsize=8)
    style(a, "c of D(μ): open = encoder, filled = optimised latents", None, "c")
    # sizes and centroids
    a = ax[1, 1]
    for j, t in enumerate(TAGS):
        b = [r[f"{t}/before"]["size_ratio_median"] - 1, r[f"{t}/after"]["size_ratio_median"] - 1]
        c_ = [r[f"{t}/before"]["centroid_offset_median_px"], r[f"{t}/after"]["centroid_offset_median_px"]]
        a.plot([0, 1], b, marker="o", color=col[t], lw=2, label=f"{LABEL[t]}: HSM σ_rec / σ_obs − 1")
        a.plot([0, 1], c_, marker="s", ls="--", color=col[t], lw=2, label=f"{LABEL[t]}: centroid offset (px)")
    a.set_xticks([0, 1])
    a.set_xticklabels(["encoder", "optimised"])
    a.axhline(0, color=INK, lw=0.8)
    a.legend(fontsize=8, frameon=False)
    style(a, "Size and centroid of D(μ) against the observation (median)")
    # curves
    a = ax[1, 2]
    for t in TAGS:
        cv = lat["_curves"][t]
        a.plot(np.arange(1, len(cv) + 1), cv - cv[-1], color=col[t], lw=1.5,
               label=f"{LABEL[t]} ({len(cv)} steps, converged {lat['converged'][t]})")
    a.set_yscale("symlog", linthresh=10)
    a.legend(fontsize=8, frameon=False)
    style(a, "Loss − final loss during the latent optimisation", "step", "nats (mean per galaxy)")
    fig.suptitle(f"Amortisation gap, original vs flat8 — {lat['n']} val galaxies at S/N_i ≥ 100, protocol of "
                 "latent_refine_test.py, REGAUSS with the full Rubin PSF models", fontsize=12.5, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_moments(mom, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(19, 10))
    col = dict(original=ORIGINAL_COLOR, new=NEW_COLOR)
    # 1: size bias and anisotropic slopes (overall)
    a = ax[0, 0]
    for j, t in enumerate(TAGS):
        o = mom["overall"][t]
        dx = (j - 0.5) * 0.25
        errbar(a, 0 + dx, o["size_bias_T"], col[t], "o", label=LABEL[t])
        errbar(a, 1 + dx, {k: (v - 1 if k == "value" else [w - 1 for w in v]) for k, v in o["slope_Q1"].items()},
               col[t], "s")
        errbar(a, 2 + dx, {k: (v - 1 if k == "value" else [w - 1 for w in v]) for k, v in o["slope_Q2"].items()},
               col[t], "^")
    a.axhline(0, color=INK, lw=0.8)
    a.set_xticks([0, 1, 2])
    a.set_xticklabels(["T_rec / T_obs − 1\n(size)", "slope Q1 − 1\n(anisotropy, +)", "slope Q2 − 1\n(anisotropy, ×)"])
    a.legend(fontsize=8, frameon=False)
    style(a, "Raw adaptive moments: size vs anisotropic moments (95 %)")
    # 2: matrix coefficients raw vs REGAUSS
    a = ax[0, 1]
    names = ("m11", "m22", "m12", "m21", "m11-m22")
    for j, t in enumerate(TAGS):
        for kind, filled, dx in (("raw", False, -0.3), ("regauss_true_psf", True, -0.1)):
            for i, nm in enumerate(names):
                errbar(a, i + dx + 0.4 * j, mom["overall"][t][kind][nm], col[t], "o", filled=filled)
    a.axhline(0, color=INK, lw=0.8)
    a.set_xticks(range(len(names)))
    a.set_xticklabels(names)
    style(a, "Response matrix (open = raw moments, filled = REGAUSS full PSF)")
    # 3: c1, c2 raw vs REGAUSS + Q2 intercept / T
    a = ax[0, 2]
    for j, t in enumerate(TAGS):
        o = mom["overall"][t]
        for i, (kind, nm) in enumerate((("raw", "c1"), ("regauss_true_psf", "c1"), ("raw", "c2"),
                                        ("regauss_true_psf", "c2"))):
            errbar(a, i + (j - 0.5) * 0.25, o[kind][nm], col[t], "s", filled=kind != "raw")
        errbar(a, 4 + (j - 0.5) * 0.25, o["intercept_Q2_over_T"], col[t], "D")
        errbar(a, 5 + (j - 0.5) * 0.25, o["intercept_Q1_over_T"], col[t], "D")
    a.axhline(0, color=INK, lw=0.8)
    a.set_xticks(range(6))
    a.set_xticklabels(["c1 raw", "c1 REGAUSS", "c2 raw", "c2 REGAUSS", "Q2 intercept\n/ T", "Q1 intercept\n/ T"],
                      fontsize=8)
    style(a, "Additive terms: c before / after the PSF correction, moment intercepts")
    # 4-6: in R2 and S/N tertiles: m1, m2 raw / REGAUSS, size bias
    for a, (name, what) in zip(ax[1], (("R2", "m"), ("R2", "size"), ("snr_i", "m"))):
        bins = mom["bins"][name]
        xs = np.arange(len(bins))
        for j, t in enumerate(TAGS):
            dx = (j - 0.5) * 0.3
            if what == "m":
                for comp, mk in (("e1", "o"), ("e2", "s")):
                    for kind, filled, dd in (("raw", False, -0.05), ("regauss_true_psf", True, 0.05)):
                        for b_i, b in enumerate(bins):
                            errbar(a, b_i + dx + dd + (0.1 if comp == "e2" else 0), b[t][kind][f"m_{comp}"], col[t],
                                   mk, filled=filled)
            else:
                for b_i, b in enumerate(bins):
                    errbar(a, b_i + dx, b[t]["size_bias_T"], col[t], "o")
                    errbar(a, b_i + dx + 0.1, {k: (v - 1 if k == "value" else [w - 1 for w in v])
                                               for k, v in b[t]["slope_Q2"].items()}, col[t], "^", filled=False)
        a.axhline(0, color=INK, lw=0.8)
        a.set_xticks(xs)
        a.set_xticklabels([f"{b['lo']:.3g}–{b['hi']:.3g}\n(n {b['n']})" for b in bins], fontsize=8)
        if what == "m":
            style(a, f"m e1 (○) / e2 (□) in {name} tertiles: open = raw, filled = REGAUSS", name, "m")
        else:
            style(a, f"T_rec/T_obs − 1 (●) and slope Q2 − 1 (△) in {name} tertiles", name)
    fig.suptitle(f"Origin of the residual biases — {mom['n_common']} galaxies at S/N_i ≥ 100 with full PSF models, "
                 "raw HSM moments vs REGAUSS (full PSF), original (blue) vs flat8 (orange), 95 % bootstrap",
                 fontsize=12.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def analyse_tables(lat, mom):
    t = {}
    if lat is not None:
        rows = []
        for g, r in lat["groups"].items():
            for tg in TAGS:
                for s in ("before", "after"):
                    q = r[f"{tg}/{s}"]
                    for k, v in q.items():
                        if isinstance(v, dict):
                            rows.append([g, LABEL[tg], s, k, v["value"], v["ci"][0], v["ci"][1]])
                        else:
                            rows.append([g, LABEL[tg], s, k, v, None, None])
                d = r[f"{tg}/gap_median"]
                rows.append([g, LABEL[tg], "gap", "elbo_after_minus_before", d["value"], d["ci"][0], d["ci"][1]])
        t["latent/table"] = (["snr_group", "model", "state", "quantity", "value", "ci95_lo", "ci95_hi"], rows)
    if mom is None:
        return t
    rows = []
    for tg in TAGS:
        o = mom["overall"][tg]
        for kind in ("raw", "regauss_true_psf"):
            for k, v in o[kind].items():
                rows.append(["all", LABEL[tg], kind, k, v["value"], v["ci"][0], v["ci"][1]])
        for k in ("size_bias_T", "slope_Q1", "slope_Q2", "intercept_Q1_over_T", "intercept_Q2_over_T"):
            rows.append(["all", LABEL[tg], "moments", k, o[k]["value"], o[k]["ci"][0], o[k]["ci"][1]])
    t["moments/table"] = (["sample", "model", "kind", "quantity", "value", "ci95_lo", "ci95_hi"], rows)
    return t


# ============================================================================= 5. approximate inverse variances
SKY_RADIUS_FRAC = 0.62   # sky pixels: valid pixels beyond this fraction of the half-stamp (18 px on 59 px stamps)


def sky_ivar(flux, w, r_min=None):
    # Per galaxy and band, a constant inverse variance from the background alone: 1 / (1.4826 MAD)^2 of the valid
    # pixels (w > 0) at r >= r_min px from the centre; on the valid pixels only (the masks kept: 0 elsewhere).
    B, n, _, C = flux.shape
    c = (n - 1) / 2.0
    r_min = SKY_RADIUS_FRAC * c if r_min is None else float(r_min)
    yy, xx = np.indices((n, n))
    sky = np.hypot(xx - c, yy - c) >= r_min
    out = np.zeros_like(w)
    sig = np.full((B, C), np.nan)
    for i in range(B):
        for b in range(C):
            v = flux[i, ..., b][sky & (w[i, ..., b] > 0)]
            if len(v) >= 20:
                s = 1.4826 * np.median(np.abs(v - np.median(v)))
                if s > 0:
                    sig[i, b] = s
                    out[i, ..., b] = np.where(w[i, ..., b] > 0, 1.0 / s ** 2, 0.0)
    return out.astype(np.float32), sig


def approx_ivar(cfg, out=None, psf_dir=None, boot=3000, seed=0, max_gpu_s=240.0):
    # Does the lack of inverse variances in the flat8 encoder explain part of its amortisation gap? (2026-11-29.) The
    # latent optimisation of step 1 for flat8 (decoder frozen) repeated with an approximate likelihood: the per-band
    # constant sky inverse variance (sky_ivar) instead of the true per-pixel one, everything else identical (start at
    # flat8's encoder posterior, the same draws at every step, beta = 1, the same stopping rule); then evaluated with
    # the TRUE inverse variances on the same 16 fixed draws, against the true-ivar optimum of step 1 (reused).
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data
    from latent_refine_test import converged, load_rubin_vae
    out = out_dir(cfg, out)
    L = dict(np.load(out / "latent_opt.npz"))
    meta = json.loads(str(L["meta"]))
    tag = "new"                                   # flat8 in the step-1 file of the original / flat8 pair
    run = meta[tag]
    pd_ = true_psf_dir(cfg, psf_dir)
    inp = dict(np.load(pd_ / "inputs.npz"))
    P = load_true_psf(pd_, inp)
    rows = np.asarray(L["rows"])
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"]))
    x, _ = data.D1Batches(cfg, "val", len(rows), False, indices=rows, fields=("rubin",), meta_columns=cols)[0]
    note(f"{len(rows)} galaxies read; decoder of {run} (frozen), start = its encoder posterior of step 1")
    _, dec, sr = load_rubin_vae(cfg, run)
    ib = list(cfg["rubin"]["bands"]).index("i")
    flux_np, w_np = np.asarray(x["r_flux"]), np.asarray(x["r_w"])
    wa_np, sig = sky_ivar(flux_np, w_np)
    ok_gal = np.all(np.isfinite(sig), 1)
    ratio = np.array([[np.median(w_np[i, ..., b][w_np[i, ..., b] > 0]) * sig[i, b] ** 2 if ok_gal[i] else np.nan
                       for b in range(w_np.shape[-1])] for i in range(len(rows))])
    c = None if x.get("r_psf") is None else jnp.asarray(x["r_psf"])
    flux, w_true, w_appx = jnp.asarray(flux_np), jnp.asarray(w_np), jnp.asarray(wa_np)
    scale = jnp.asarray(sr, jnp.float32)
    mu0, lv0 = jnp.asarray(L[f"{tag}_mu0"]), jnp.asarray(L[f"{tag}_lv0"])
    B, d = mu0.shape
    key = jax.random.PRNGKey(int(meta["seed"]))
    eps_eval = jax.random.normal(jax.random.fold_in(key, 1), (B, int(meta["eval_draws"]), d))

    def decode(z):
        K = z.shape[1]
        cc = None if c is None else jnp.repeat(c[:, None], K, 1).reshape(B * K, -1)
        img = dec(z.reshape(B * K, d), cond=cc) * scale
        return img.reshape(B, K, *img.shape[1:])

    def terms(mu, lv, eps, w):
        z = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps
        img = decode(z)
        nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return nll, kl, img[..., ib]

    def loss(p, eps):
        nll, kl, _ = terms(p[0], p[1], eps, w_appx)
        return jnp.mean(nll + kl)

    grad = jax.jit(jax.value_and_grad(loss))
    ev = jax.jit(lambda mu, lv: terms(mu, lv, eps_eval, w_true))
    dmu = jax.jit(lambda mu: decode(mu[:, None])[:, 0, ..., ib])
    t0 = time.time()
    p = [mu0, lv0]
    m = [jnp.zeros_like(a) for a in p]
    v = [jnp.zeros_like(a) for a in p]
    lr, b1, b2, e_ = float(meta["lr"]), 0.9, 0.999, 1e-8
    curve, done = [], False
    for t in range(1, int(meta["steps"]) + 1):
        e = jax.random.normal(jax.random.fold_in(key, 100 + t), (B, int(meta["draws"]), d))     # step 1's draws
        val, g = grad(p, e)
        curve.append(float(val))
        for i in range(2):
            m[i] = b1 * m[i] + (1 - b1) * g[i]
            v[i] = b2 * v[i] + (1 - b2) * g[i] ** 2
            p[i] = p[i] - lr * (m[i] / (1 - b1 ** t)) / (jnp.sqrt(v[i] / (1 - b2 ** t)) + e_)
        if converged(curve, tol=1e-3, min_steps=50):
            done = True
            break
        if time.time() - t0 > max_gpu_s - 20:
            break
    nll_a, kl_a, _ = (np.asarray(a) for a in ev(p[0], p[1]))
    dmu_a = np.asarray(dmu(p[0])).astype(np.float32)
    gpu_s = time.time() - t0
    note(f"approximate-ivar optimisation: {len(curve)} steps, converged {done}, {gpu_s:.0f} s of GPU work")
    valid = inp["valid"].astype(bool)
    psfs = [P["kernel"][i] for i in range(B)]
    eo = finite_e(np.array([regauss(inp["img_obs"][i], valid[i], psfs[i])[:2] for i in range(B)], float))
    states = dict(encoder=(L[f"{tag}_before_dmu"], L[f"{tag}_before_nll"], L[f"{tag}_before_kl"], L[f"{tag}_lv0"]),
                  true_ivar_opt=(L[f"{tag}_after_dmu"], L[f"{tag}_after_nll"], L[f"{tag}_after_kl"],
                                 L[f"{tag}_lv1"]),
                  approx_ivar_opt=(dmu_a, nll_a, kl_a, np.asarray(p[1])))
    meas = {}
    for st_, (im, nl, kl_, lv) in states.items():
        e_ = finite_e(np.array([regauss(im[i], valid[i], psfs[i])[:2] for i in range(B)], float))
        meas[st_] = dict(e=e_, elbo=-(np.asarray(nl) + np.asarray(kl_)), nll=np.asarray(nl), kl=np.asarray(kl_),
                         post_var=np.exp(np.asarray(lv)).mean(1))
    note("shapes of D(mu) measured (true PSF models)")
    labels = group_labels(L["snr_i"])
    rng = np.random.default_rng(seed)
    res = dict(run=run, n=int(B), steps=len(curve), converged=done, gpu_s=round(gpu_s, 1), sky_radius_px=round(SKY_RADIUS_FRAC * (flux_np.shape[1] - 1) / 2.0, 2),
               ivar_ratio_true_over_sky=dict(median=float(np.nanmedian(ratio)),
                                             p16=float(np.nanpercentile(ratio, 16)),
                                             p84=float(np.nanpercentile(ratio, 84)),
                                             per_band_median=[float(np.nanmedian(ratio[:, b]))
                                                              for b in range(ratio.shape[1])]),
               galaxies_without_sky_estimate=int((~ok_gal).sum()), groups={})

    def shape_stats(a, b_, ii, bi):
        # m, c, R2_id, rho2 of b_ against a on rows ii, point and bootstrap (bi indexes ii).
        def one(x, y):
            xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
            sxx = ((x - xm) ** 2).sum(-1)
            syy = ((y - ym) ** 2).sum(-1)
            sxy = ((x - xm) * (y - ym)).sum(-1)
            s = sxy / sxx
            return np.stack([s - 1, ym[..., 0] - s * xm[..., 0], 1 - ((y - x) ** 2).sum(-1) / sxx,
                             sxy ** 2 / (sxx * syy)], -1)
        return one(a[ii], b_[ii]), one(a[ii][bi], b_[ii][bi])

    names = ("m", "c", "R2id", "rho2")
    for g in list(dict.fromkeys(labels)) + ["all"]:
        gi = np.flatnonzero(np.ones(B, bool) if g == "all" else labels == g)
        idx = rng.integers(0, len(gi), (boot, len(gi)))
        r = dict(n=int(len(gi)))
        gap_t = meas["true_ivar_opt"]["elbo"][gi] - meas["encoder"]["elbo"][gi]
        gap_a = meas["approx_ivar_opt"]["elbo"][gi] - meas["encoder"]["elbo"][gi]
        r["gap_true_median"] = civ(np.median(gap_t), np.median(gap_t[idx], 1))
        r["gap_approx_median"] = civ(np.median(gap_a), np.median(gap_a[idx], 1))
        r["gap_fraction_lost_ratio_of_sums"] = civ(1 - gap_a.sum() / gap_t.sum(),
                                                   1 - gap_a[idx].sum(1) / gap_t[idx].sum(1))
        r["gap_fraction_lost_median_per_galaxy"] = float(np.nanmedian(1 - gap_a / np.where(gap_t > 0, gap_t, np.nan)))
        de = meas["approx_ivar_opt"]["elbo"][gi] - meas["true_ivar_opt"]["elbo"][gi]
        r["elbo_approx_minus_true_median"] = civ(np.median(de), np.median(de[idx], 1))
        for st_ in states:
            q = meas[st_]
            s_ = dict(elbo=float(np.median(q["elbo"][gi])), nll=float(np.median(q["nll"][gi])),
                      kl=float(np.median(q["kl"][gi])), post_var_median=float(np.median(q["post_var"][gi])))
            r[st_] = s_
        dv = np.log(meas["approx_ivar_opt"]["post_var"][gi]) - np.log(meas["true_ivar_opt"]["post_var"][gi])
        r["log_post_var_approx_minus_true_median"] = civ(np.median(dv), np.median(dv[idx], 1))
        for j, comp in enumerate(("e1", "e2")):
            ok = np.isfinite(eo[gi, j])
            for st_ in states:
                ok &= np.isfinite(meas[st_]["e"][gi, j])
            ii = gi[ok]
            bi = rng.integers(0, len(ii), (boot, len(ii)))
            pts = {}
            for st_ in states:
                pt, bt = shape_stats(eo[:, j], meas[st_]["e"][:, j], ii, bi)
                pts[st_] = (pt, bt)
                for k_, nm in enumerate(names):
                    r[st_][f"{nm}_{comp}"] = civ(pt[k_], bt[:, k_])
            for k_, nm in enumerate(names):
                r[f"approx_minus_true_{nm}_{comp}"] = civ(pts["approx_ivar_opt"][0][k_] - pts["true_ivar_opt"][0][k_],
                                                          pts["approx_ivar_opt"][1][:, k_]
                                                          - pts["true_ivar_opt"][1][:, k_])
        res["groups"][g] = r
    (out / "approx_ivar.json").write_text(json.dumps(strip(res), indent=1))
    np.savez_compressed(out / "approx_ivar.npz", rows=rows, w_sky_sigma=sig, mu=np.asarray(p[0]),
                        log_var=np.asarray(p[1]), nll=nll_a, kl=kl_a, dmu=dmu_a, curve=np.asarray(curve),
                        **{f"e_{k}": v_["e"] for k, v_ in meas.items()})
    print_approx_ivar(res)
    fig = plot_approx_ivar(res, meas, out / "approx_ivar.png")
    to_wandb(f"approximate ivar: {run}", {"approx_ivar/figure": fig})
    note(f"written to {out}")
    return res


def print_approx_ivar(res):
    q = res["ivar_ratio_true_over_sky"]
    print(f"\nApproximate inverse variance (sky MAD, constant per band) against the true one: {res['run']}, "
          f"{res['n']} galaxies at S/N_i >= 100; {res['steps']} steps, converged {res['converged']}, "
          f"{res['gpu_s']} s GPU; true / sky ivar median {q['median']:.3f} (16-84 %: {q['p16']:.3f}-{q['p84']:.3f}), "
          f"per band {', '.join(f'{v:.3f}' for v in q['per_band_median'])}")
    for g, r in res["groups"].items():
        print(f"\n  S/N_i {g} (n = {r['n']}): gap true ivar {ci_str(r['gap_true_median'], '{:+.1f}')} nats, approximate "
              f"ivar (evaluated with the true one) {ci_str(r['gap_approx_median'], '{:+.1f}')}; fraction of the gap "
              f"lost {ci_str(r['gap_fraction_lost_ratio_of_sums'])} (median per galaxy "
              f"{r['gap_fraction_lost_median_per_galaxy']:+.3f}); ELBO approx - true "
              f"{ci_str(r['elbo_approx_minus_true_median'], '{:+.1f}')}; log posterior variance approx - true "
              f"{ci_str(r['log_post_var_approx_minus_true_median'])}")
        for st_ in ("encoder", "true_ivar_opt", "approx_ivar_opt"):
            s = r[st_]
            print(f"    {st_:16s} ELBO {s['elbo']:9.1f} NLL {s['nll']:9.1f} KL {s['kl']:6.1f} var {s['post_var_median']:.4f}"
                  + "".join(f" | {comp}: m {ci_str(s.get(f'm_{comp}'))} c {ci_str(s.get(f'c_{comp}'), '{:+.4f}')} "
                            f"R2id {s[f'R2id_{comp}']['value']:.3f} rho2 {s[f'rho2_{comp}']['value']:.3f}"
                            for comp in ("e1", "e2") if f"m_{comp}" in s))
        print("    approx - true: " + "  ".join(f"{k.replace('approx_minus_true_', '')} {ci_str(v, '{:+.4f}')}"
                                                for k, v in r.items() if k.startswith("approx_minus_true_")))


def plot_approx_ivar(res, meas, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = dict(encoder=NEW_COLOR, true_ivar_opt=INK, approx_ivar_opt="#00b894")
    lab = dict(encoder="flat8 encoder", true_ivar_opt="optimised, true ivar", approx_ivar_opt="optimised, sky ivar")
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.8))
    a = ax[0]
    gt = meas["true_ivar_opt"]["elbo"] - meas["encoder"]["elbo"]
    ga = meas["approx_ivar_opt"]["elbo"] - meas["encoder"]["elbo"]
    lim = max(float(np.nanpercentile(gt, 99)), 1.0)
    a.scatter(gt, ga, s=22, color=col["approx_ivar_opt"], edgecolor="white", lw=0.6)
    a.plot([0, lim], [0, lim], color=INK, lw=0.8)
    r = res["groups"]["all"]
    style(a, f"ELBO gain over the encoder (true-ivar evaluation); lost "
             f"{r['gap_fraction_lost_ratio_of_sums']['value']:.2f}", "true-ivar optimum (nats)", "sky-ivar optimum (nats)")
    for a, nm in ((ax[1], "m"), (ax[2], "rho2")):
        xt, xl, x = [], [], 0
        for comp in ("e1", "e2"):
            for j, st_ in enumerate(("encoder", "true_ivar_opt", "approx_ivar_opt")):
                errbar(a, x + (j - 1) * 0.22, r[st_].get(f"{nm}_{comp}"), col[st_], "o",
                       label=lab[st_] if comp == "e1" else None)
            xt.append(x)
            xl.append(comp)
            x += 1
        a.set_xticks(xt)
        a.set_xticklabels(xl)
        if nm == "m":
            a.axhline(0, color=INK, lw=0.8)
        a.legend(fontsize=8, frameon=False)
        style(a, f"{nm} of D(μ), true PSF models (95 %)")
    fig.suptitle(f"Approximate inverse variance in the latent optimisation — {res['run']}, {res['n']} galaxies at "
                 "S/N_i ≥ 100", fontsize=12.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ============================================================================= 4. the retrained inference network
def head_eval(cfg, run=None, psf_dir=None, out=None, boot=3000, seed=0, speed_reps=20):
    import jax
    import jax.numpy as jnp
    from keras import ops

    from dp2_cutouts.deblend import data, train
    from latent_refine_test import load_rubin_vae
    out = out_dir(cfg, out)
    run = run or train.run_name(cfg, "rubin_vae")
    L = dict(np.load(out / "latent_opt.npz"))
    meta = json.loads(str(L["meta"]))
    flat = meta["new"]
    pd_ = true_psf_dir(cfg, psf_dir)
    inp = dict(np.load(pd_ / "inputs.npz"))
    P = load_true_psf(pd_, inp)
    rows = np.asarray(L["rows"])
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"]))
    x, _ = data.D1Batches(cfg, "val", len(rows), False, indices=rows, fields=("rubin",), meta_columns=cols)[0]
    note(f"{len(rows)} galaxies read (those of the latent optimisation)")
    enc, dec, sr = load_rubin_vae(cfg, run)
    enc_f, dec_f, _ = load_rubin_vae(cfg, flat)
    ddec = max(float(np.max(np.abs(a - b))) for a, b in zip(dec.get_weights(), dec_f.get_weights()))
    if ddec > 0:
        raise RuntimeError(f"the decoder of {run} differs from {flat}'s ({ddec:.2e}): not the frozen decoder")
    ib = list(cfg["rubin"]["bands"]).index("i")
    c = None if x.get("r_psf") is None else jnp.asarray(x["r_psf"])
    flux, w = jnp.asarray(x["r_flux"]), jnp.asarray(x["r_w"])
    scale = jnp.asarray(sr, jnp.float32)
    r_in = jnp.asarray(x["r_in"])
    mu, lv = (jnp.asarray(ops.convert_to_numpy(a)) for a in enc(r_in, cond=c, **enc_w(enc, w)))
    B, d = mu.shape
    eps = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(int(meta["seed"])), 1),
                            (B, int(meta["eval_draws"]), d))                       # the draws of step 1

    def decode(z):
        K = z.shape[1]
        cc = None if c is None else jnp.repeat(c[:, None], K, 1).reshape(B * K, -1)
        img = dec(z.reshape(B * K, d), cond=cc) * scale
        return img.reshape(B, K, *img.shape[1:])

    def terms(mu, lv):
        z = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps
        nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - decode(z)) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return nll, kl

    nll, kl = (np.asarray(a) for a in jax.jit(terms)(mu, lv))
    dmu = np.asarray(jax.jit(lambda m: decode(m[:, None])[:, 0, ..., ib])(mu)).astype(np.float32)
    # consistency: flat8's encoder here gives the "before" terms of step 1
    mu_f, lv_f = (jnp.asarray(ops.convert_to_numpy(a)) for a in enc_f(r_in, cond=c, **enc_w(enc_f, w)))
    nf, kf = (np.asarray(a) for a in jax.jit(terms)(mu_f, lv_f))
    dev = float(np.max(np.abs((nf + kf) - (L["new_before_nll"] + L["new_before_kl"]))))
    note(f"posteriors and ELBO terms of {run} (flat8's step-1 ELBO reproduced within {dev:.2e} nats)")
    # inference time of the two encoders (one compiled batch)
    speed = {}
    for tag, e_ in (("flat8", enc_f), ("new", enc)):
        f = jax.jit(lambda xi, cc, e_=e_: e_(xi, cond=cc, **enc_w(e_, w)))
        jax.block_until_ready(f(r_in, c))
        t = time.perf_counter()
        for _ in range(int(speed_reps)):
            o = f(r_in, c)
        jax.block_until_ready(o)
        speed[tag] = dict(gal_per_s=float(B * speed_reps / (time.perf_counter() - t)),
                          params=int(e_.count_params()), head_params=int(e_.head.count_params()),
                          device=str(jax.devices()[0].platform), batch=int(B))
    valid = inp["valid"].astype(bool)
    psfs = [P["kernel"][i] for i in range(B)]
    eo = finite_e(np.array([regauss(inp["img_obs"][i], valid[i], psfs[i])[:2] for i in range(B)], float))
    obs_m = moments_table(inp["img_obs"], valid)
    states = dict(flat8=(L["new_before_dmu"], L["new_before_nll"], L["new_before_kl"]), new=(dmu, nll, kl),
                  optimised=(L["new_after_dmu"], L["new_after_nll"], L["new_after_kl"]))
    meas = {}
    for st_, (im, nl, kl_) in states.items():
        e_ = finite_e(np.array([regauss(im[i], valid[i], psfs[i])[:2] for i in range(B)], float))
        meas[st_] = dict(e=e_, mom=moments_table(im, valid), elbo=-(np.asarray(nl) + np.asarray(kl_)),
                         nll=np.asarray(nl), kl=np.asarray(kl_))
    note("shapes of D(mu) measured (flat8 encoder, new encoder, optimised latents)")
    labels = group_labels(L["snr_i"])
    rng = np.random.default_rng(seed)
    res = dict(run=run, flat8=flat, n=int(B), speed=speed, decoder_max_abs_diff=ddec, step1_elbo_reproduced=dev,
               groups={})
    for g in list(dict.fromkeys(labels)) + ["all"]:
        gi = np.flatnonzero(np.ones(B, bool) if g == "all" else labels == g)
        idx = rng.integers(0, len(gi), (boot, len(gi)))
        r = dict(n=int(len(gi)))
        gain_new = meas["new"]["elbo"][gi] - meas["flat8"]["elbo"][gi]
        gain_opt = meas["optimised"]["elbo"][gi] - meas["flat8"]["elbo"][gi]
        r["gain_new_median"] = civ(np.median(gain_new), np.median(gain_new[idx], 1))
        r["gain_optimised_median"] = civ(np.median(gain_opt), np.median(gain_opt[idx], 1))
        r["gap_recovered_ratio_of_sums"] = civ(gain_new.sum() / gain_opt.sum(),
                                               gain_new[idx].sum(1) / gain_opt[idx].sum(1))
        ratio = gain_new / np.where(gain_opt > 0, gain_opt, np.nan)
        r["gap_recovered_median_per_galaxy"] = float(np.nanmedian(ratio))
        for st_ in states:
            q = meas[st_]
            s_ = dict(nll=float(np.median(q["nll"][gi])), kl=float(np.median(q["kl"][gi])),
                      elbo=float(np.median(q["elbo"][gi])))
            for j, comp in enumerate(("e1", "e2")):
                ok = np.isfinite(eo[gi, j]) & np.isfinite(q["e"][gi, j])
                ii = gi[ok]
                if len(ii) >= 10:
                    bi = rng.integers(0, len(ii), (boot, len(ii)))
                    pt, bt = mc_boot(eo[ii, j], q["e"][ii, j], bi)
                    s_[f"m_{comp}"], s_[f"c_{comp}"] = civ(pt[0], bt[:, 0]), civ(pt[1], bt[:, 1])
                    s_[f"abs_de_{comp}"] = float(np.median(np.abs(q["e"][ii, j] - eo[ii, j])))
            dc = np.hypot(q["mom"]["x"][gi] - obs_m["x"][gi], q["mom"]["y"][gi] - obs_m["y"][gi])
            s_["centroid_offset_median_px"] = float(np.nanmedian(dc))
            s_["size_ratio_median"] = float(np.nanmedian(q["mom"]["sigma"][gi] / obs_m["sigma"][gi]))
            r[st_] = s_
        # paired differences new - flat8 encoder
        for j, comp in enumerate(("e1", "e2")):
            ok = np.isfinite(eo[gi, j]) & np.isfinite(meas["new"]["e"][gi, j]) & np.isfinite(meas["flat8"]["e"][gi, j])
            ii = gi[ok]
            if len(ii) >= 10:
                bi = rng.integers(0, len(ii), (boot, len(ii)))
                pn, bn = mc_boot(eo[ii, j], meas["new"]["e"][ii, j], bi)
                pf, bf = mc_boot(eo[ii, j], meas["flat8"]["e"][ii, j], bi)
                r[f"new_minus_flat8_m_{comp}"] = civ(pn[0] - pf[0], bn[:, 0] - bf[:, 0])
                r[f"new_minus_flat8_c_{comp}"] = civ(pn[1] - pf[1], bn[:, 1] - bf[:, 1])
        res["groups"][g] = r
    (out / "head_eval.json").write_text(json.dumps(strip(res), indent=1))
    np.savez_compressed(out / "head_eval_measurements.npz", rows=rows, mu=np.asarray(mu), log_var=np.asarray(lv),
                        nll=nll, kl=kl, dmu=dmu, e_obs=eo, **{f"e_{k}": v["e"] for k, v in meas.items()})
    fig = plot_head_eval(res, meas, out / "head_eval.png")
    print_head_eval(res)
    rows_t = []
    for g, r in res["groups"].items():
        for st_ in states:
            for k, v in r[st_].items():
                rows_t.append([g, st_, k, v["value"], v["ci"][0], v["ci"][1]] if isinstance(v, dict)
                              else [g, st_, k, v, None, None])
        for k in ("gain_new_median", "gain_optimised_median", "gap_recovered_ratio_of_sums"):
            rows_t.append([g, "gap", k, r[k]["value"], r[k]["ci"][0], r[k]["ci"][1]])
    to_wandb(f"flat8 MLP head: {run}", {"head_eval/figure": fig},
             tables={"head_eval/table": (["snr_group", "state", "quantity", "value", "ci95_lo", "ci95_hi"], rows_t)})
    note(f"written to {out}")
    return res


def print_head_eval(res):
    sp = res["speed"]
    print(f"\nNew inference network {res['run']} against {res['flat8']} ({res['n']} galaxies at S/N_i >= 100, full "
          f"PSF models); decoder identical (max |dw| {res['decoder_max_abs_diff']:.1e})")
    for k, v in sp.items():
        print(f"  encoder {k}: {v['params']:,} parameters (head {v['head_params']:,}), {v['gal_per_s']:,.0f} "
              f"galaxies/s ({v['device']}, batch {v['batch']})")
    for g, r in res["groups"].items():
        print(f"\n  S/N_i {g} (n = {r['n']}): ELBO gain new {ci_str(r['gain_new_median'], '{:+.1f}')} nats, optimised "
              f"{ci_str(r['gain_optimised_median'], '{:+.1f}')}; gap recovered (ratio of sums) "
              f"{ci_str(r['gap_recovered_ratio_of_sums'])}, median per galaxy {r['gap_recovered_median_per_galaxy']:+.3f}")
        for st_ in ("flat8", "new", "optimised"):
            q = r[st_]
            print(f"    {st_:9s} NLL {q['nll']:9.1f} KL {q['kl']:6.1f} ELBO {q['elbo']:9.1f} m1 {ci_str(q.get('m_e1'))} "
                  f"m2 {ci_str(q.get('m_e2'))} c1 {ci_str(q.get('c_e1'), '{:+.4f}')} c2 {ci_str(q.get('c_e2'), '{:+.4f}')}"
                  f" centroid {q['centroid_offset_median_px']:.3f} px size {q['size_ratio_median']:.3f}")
        print("    new - flat8: " + "  ".join(f"{k.split('flat8_')[1]} {ci_str(r[k], '{:+.4f}')}" for k in r
                                              if k.startswith("new_minus_flat8")))


def plot_head_eval(res, meas, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = dict(flat8=NEW_COLOR, new="#00b894", optimised=SOFT)
    lab = dict(flat8="flat8 encoder", new="MLP head", optimised="optimised latents")
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.8))
    a = ax[0]
    gn = meas["new"]["elbo"] - meas["flat8"]["elbo"]
    go = meas["optimised"]["elbo"] - meas["flat8"]["elbo"]
    lim = max(float(np.nanpercentile(go, 99)), 1.0)
    a.scatter(go, gn, s=22, color=col["new"], edgecolor="white", lw=0.6)
    a.plot([0, lim], [0, lim], color=INK, lw=0.8, label="all of the gap")
    a.axhline(0, color=INK, lw=0.6)
    r = res["groups"]["all"]
    a.legend(fontsize=8, frameon=False, title=f"recovered: {r['gap_recovered_ratio_of_sums']['value']:.2f} "
             f"(ratio of sums), {r['gap_recovered_median_per_galaxy']:.2f} (median)", title_fontsize=8)
    style(a, "ELBO gain over the flat8 encoder, per galaxy", "optimised latents (nats)", "MLP head (nats)")
    a = ax[1]
    xt, xl, x = [], [], 0
    for nm in ("m_e1", "m_e2", "c_e1", "c_e2"):
        for j, st_ in enumerate(("flat8", "new", "optimised")):
            errbar(a, x + (j - 1) * 0.22, r[st_].get(nm), col[st_], "o", label=lab[st_] if x == 0 else None)
        xt.append(x)
        xl.append(nm.replace("_", " "))
        x += 1
    a.axhline(0, color=INK, lw=0.8)
    a.set_xticks(xt)
    a.set_xticklabels(xl)
    a.legend(fontsize=8, frameon=False)
    style(a, "m, c of D(μ), REGAUSS with the full PSF models (95 %)")
    a = ax[2]
    groups = list(res["groups"])
    for j, st_ in enumerate(("flat8", "new", "optimised")):
        a.bar(np.arange(len(groups)) + (j - 1) * 0.25, [res["groups"][g][st_]["centroid_offset_median_px"]
                                                         for g in groups], width=0.23, color=col[st_], label=lab[st_])
    a.set_xticks(range(len(groups)))
    a.set_xticklabels([f"S/N {g}" for g in groups])
    a.legend(fontsize=8, frameon=False)
    style(a, "Centroid offset of D(μ) from the observation (median)", None, "pixels")
    fig.suptitle(f"flat8 with a non-linear head ({res['run']}) — {res['n']} val galaxies at S/N_i ≥ 100",
                 fontsize=12.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def to_wandb(name, figs, tables=None):
    from dp2_cutouts.deblend import tracking
    if not tracking.enabled():
        return
    wandb = tracking._import_wandb()
    if wandb is None:
        return
    os.environ.setdefault("WANDB_MODE", "offline")
    try:
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"), entity=os.environ.get("WANDB_ENTITY")
                         or None, name=name, group="diagnostics", job_type="flat8_limits",
                         dir=os.environ.get("WANDB_DIR") or None)
        log = {k: wandb.Image(str(v)) for k, v in figs.items()}

        def cell(v):
            # one type per column for W&B: plain str, float (NaN for a missing value), int
            if isinstance(v, (str, np.str_)):
                return str(v)
            if v is None:
                return float("nan")
            if isinstance(v, (bool, np.bool_)):
                return str(bool(v))
            if isinstance(v, (int, np.integer)):
                return int(v)
            return float(v)

        for k, (cols, rows) in (tables or {}).items():
            log[k] = wandb.Table(columns=cols, data=[[cell(v) for v in r] for r in rows])
        run.log(log)
        run.finish()
        print(f"[wandb] {name} logged (mode {os.environ.get('WANDB_MODE')})", flush=True)
    except Exception as e:  # noqa: BLE001 - tracking is a convenience
        print(f"[wandb] {name} not logged ({e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=("latent", "probes", "analyse", "head_eval", "approx_ivar"))
    ap.add_argument("--run", help="head_eval: the retrained run (default deblend.runs.rubin_vae)")
    ap.add_argument("--ref", default="dbl2_rubin_vae")
    ap.add_argument("--new", default="dbl2_rubin_vae_flat8")
    ap.add_argument("--max-gpu-s", type=float, default=300.0)
    ap.add_argument("--psf-dir", help="folder of true_psf_regauss.py (default <deblend>/diagnostics/true_psf)")
    ap.add_argument("--probes-dir")
    ap.add_argument("--boot", type=int, default=3000)
    ap.add_argument("--out")
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config, [])
    if a.step == "latent":
        latent(cfg, a.ref, a.new, psf_dir=a.psf_dir, out=a.out, max_gpu_s=a.max_gpu_s)
    elif a.step == "probes":
        probes(cfg, a.probes_dir, a.ref, a.new, out=a.out)
    elif a.step == "approx_ivar":
        approx_ivar(cfg, out=a.out, psf_dir=a.psf_dir, boot=a.boot)
    elif a.step == "head_eval":
        head_eval(cfg, a.run, out=a.out, boot=a.boot)
    else:
        analyse(cfg, psf_dir=a.psf_dir, out=a.out, boot=a.boot)


if __name__ == "__main__":
    main()
