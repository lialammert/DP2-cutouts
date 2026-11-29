# encoder_access.py
# Anna Preto
# AstroDeep Project
# What still limits the flat8 + MLP Rubin VAE encoder (dbl2_rubin_vae_flat8_mlphead, frozen)? (2026-11-29, before
# K1 / C1.) Two tests, every layer of the encoder:
#   input (normalised pixels), b{1,2,3}_pre (after the stride-1 convolution of level k, before its stride 2),
#   b{1,2,3}_post (after the stride 2), dil_post (after the dilated convolution = the flatten, 8 192), head_pre /
#   head_post (Dense 128 before / after PReLU), mu, logvar, mu_logvar.
# Test A (accessibility of the morphology): probes predicting e1, e2 (REGAUSS, catalogue Gaussian PSF: the only
#   reference that exists for the 2 000 + 500 galaxies of encoder_probes.py), HSM size, log flux, centroid x, y.
#   Ridge in the dual (kernel) form on the full features (no PCA), the 18 PSF scalars as unpenalised covariates
#   (every layer gets them), the penalty chosen by 5-fold CV on the train galaxies only; a one-hidden-layer MLP
#   (encoder_probes.mlp) on the features (a fixed Gaussian random projection to 4 096 dimensions above that size, a
#   distance-preserving map, not a truncation) + PSF. R^2 (against the identity) and rho^2 on the 500 val galaxies
#   and on the 128 val galaxies at S/N_i >= 100 of the latent optimisation, where D(mu) and D(mu_opt) of the same
#   model are measured with the same estimator (Gaussian PSF) against the same references; bootstrap on the 128.
# Test B (accessibility of the optimal latent corrections): the latent optimisation of flat8_limits.py (decoder
#   frozen, beta = 1, true ivar, mu and log sigma^2, same stopping rule) on 512 TRAIN galaxies (256 at S/N_i
#   100-200, 256 at >= 200); per layer, ridge (and an MLP for three layers) predicting dmu = mu_opt - mu_enc and
#   dlogvar = logvar_opt - logvar_enc from the layer + the amortised posterior (mu_enc, logvar_enc) + PSF
#   (unpenalised covariates); baselines: no correction, the mean train correction, the covariates alone. Applied
#   to the 128 val galaxies already optimised with this model (flat8_limits_ivar/latent_opt.npz, checked: the same
#   run, the same encoder posteriors), decoded with the frozen decoder: paired fraction of the amortisation gap
#   recovered, ELBO / NLL / KL on 16 common draws (independent of the optimisation draws; the stored values of
#   the encoder and of the optimum are reproduced as a check), R^2 / rho^2 / m / c of e1, e2 (REGAUSS with the full
#   PSF models), centroid and size errors, per S/N_i group with paired bootstrap.
# Steps: extract (GPU: the 512 optimisations, the activations, their Gram matrices and projections; a few minutes
#   of GPU work) -> encoder_access_extract.npz; probe (CPU: every probe, the decoding of the corrected latents, the
#   shape measurements, figures, json, W&B).
# A failed probe is not a proof that the information is absent (capacity, regularisation, 2 000 or 512 examples);
# the optimised latents fit the observations, they are not an independent morphological truth.
# Usage: python scripts/inspect/encoder_access.py config/ml_jeanzay.yaml extract   (GPU job)
#        JAX_PLATFORMS=cpu python scripts/inspect/encoder_access.py config/ml_jeanzay.yaml probe

import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RUN = "dbl2_rubin_vae_flat8_mlphead"
LAYERS = ("input", "b1_pre", "b1_post", "b2_pre", "b2_post", "b3_pre", "b3_post", "dil_post", "head_pre",
          "head_post", "mu", "logvar", "mu_logvar")
SHAPES = dict(input="59x59x6", b1_pre="59x59x32", b1_post="30x30x32", b2_pre="30x30x64", b2_post="15x15x64",
              b3_pre="15x15x128", b3_post="8x8x128", dil_post="8x8x128 (flatten)", head_pre="128", head_post="128",
              mu="32", logvar="32", mu_logvar="64")
MLP_B_LAYERS = ("b2_post", "dil_post", "head_post")
PROJ_DIM = 4096
TARGETS = ("e1_rg", "e2_rg", "sigma", "log_flux_i", "cx", "cy")
GROUPS = ((100.0, 200.0), (200.0, 1e9))


def note(msg):
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        rss = float("nan")
    print(f"[{time.time() - T0:6.1f} s, peak {rss:5.1f} GB] {msg}", flush=True)


def diag_dir(cfg, sub):
    from dp2_cutouts.deblend import data
    return data.deblend_dir(cfg) / "diagnostics" / sub


# ============================================================================= layer-by-layer forward
def forward(enc, h, cond):
    # h: normalised input (B, n, n, 6) -> {layer: (B, D)} float32 (jax arrays), and (mu, logvar).
    import jax.numpy as jnp

    from dp2_cutouts.deblend.layers import with_cond
    emb, head = enc.embed, enc.head
    if not hasattr(head, "d1") or getattr(emb, "dense", None) is not None or emb.dil is None:
        raise RuntimeError("expected the flat8 + MLP-head Rubin encoder")
    a = {"input": h}
    x = h
    for i, b in enumerate(emb.blocks):
        p = b.a1(b.c1(x))
        a[f"b{i + 1}_pre"] = p
        x = b.a2(b.c2(p))
        a[f"b{i + 1}_post"] = x
    x = emb.dil_act(emb.dil(x))
    a["dil_post"] = x
    f = with_cond(emb.flat(x), cond)
    d1 = head.d1(f)
    a["head_pre"] = d1
    hp = head.act(d1)
    a["head_post"] = hp
    pr = head.d2(hp)
    d = head.d
    mu, lv = pr[:, :d], jnp.clip(pr[:, d:], -12.0, 8.0)
    a["mu"], a["logvar"], a["mu_logvar"] = mu, lv, jnp.concatenate([mu, lv], -1)
    return {k: jnp.reshape(v, (v.shape[0], -1)).astype(jnp.float32) for k, v in a.items()}, (mu, lv)


def gram_and_proj(enc, sets, key, proj_layers=None, chunk=64):
    # sets: {name: (h, cond)} normalised inputs. For every layer: the Gram matrices between sets (all pairs with
    # the first set, which is the probes' train set: {name: X_name X_train^T}) and, for MLP probes, the features
    # (projected to PROJ_DIM when larger). Features stay on the GPU one layer at a time.
    import jax
    import jax.numpy as jnp
    names = list(sets)
    feats = {nm: {} for nm in names}
    for nm, (h, cond) in sets.items():
        for s in range(0, len(h), chunk):
            a, _ = forward(enc, jnp.asarray(h[s:s + chunk]), None if cond is None else jnp.asarray(cond[s:s + chunk]))
            for k, v in a.items():
                feats[nm].setdefault(k, []).append(np.asarray(v, np.float32))
    gram, proj, dims = {}, {}, {}
    for li, layer in enumerate(LAYERS):
        X = {nm: jnp.asarray(np.concatenate(feats[nm][layer])) for nm in names}
        tr = X[names[0]]
        dims[layer] = int(tr.shape[1])
        gram[layer] = {nm: np.asarray(X[nm] @ tr.T, np.float64) for nm in names}
        if proj_layers is None or layer in proj_layers:
            D = tr.shape[1]
            if D > PROJ_DIM:
                R = jax.random.normal(jax.random.fold_in(key, li), (D, PROJ_DIM), jnp.float32) / np.sqrt(PROJ_DIM)
                proj[layer] = {nm: np.asarray(X[nm] @ R, np.float32) for nm in names}
            else:
                proj[layer] = {nm: np.asarray(X[nm], np.float32) for nm in names}
        for nm in names:
            feats[nm][layer] = None
        del X, tr
    return gram, proj, dims


# ============================================================================= latent optimisation (test B)
def optimise(dec, sr, x, mu0, lv0, key, steps=500, lr=0.03, draws=2, min_steps=50, tol=1e-3, max_s=240.0):
    # flat8_limits.latent's protocol, one model, one batch.
    import jax
    import jax.numpy as jnp

    from latent_refine_test import converged
    c = None if x.get("r_psf") is None else jnp.asarray(x["r_psf"])
    flux, w = jnp.asarray(x["r_flux"]), jnp.asarray(x["r_w"])
    scale = jnp.asarray(sr, jnp.float32)
    B, d = mu0.shape

    def loss(p, eps):
        z = p[0][:, None] + jnp.exp(0.5 * p[1])[:, None] * eps
        K = z.shape[1]
        cc = None if c is None else jnp.repeat(c[:, None], K, 1).reshape(B * K, -1)
        img = (dec(z.reshape(B * K, d), cond=cc) * scale).reshape(B, K, *flux.shape[1:])
        nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(p[1]) + p[0] ** 2 - 1.0 - p[1], axis=1)
        return jnp.mean(nll + kl)

    grad = jax.jit(jax.value_and_grad(loss))
    p = [jnp.asarray(mu0), jnp.asarray(lv0)]
    m = [jnp.zeros_like(a) for a in p]
    v = [jnp.zeros_like(a) for a in p]
    b1, b2, e_ = 0.9, 0.999, 1e-8
    curve, done, t0 = [], False, time.time()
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
        if time.time() - t0 > max_s:
            break
    return np.asarray(p[0]), np.asarray(p[1]), np.asarray(curve), done


# ============================================================================= extract (GPU)
def extract(cfg, probes_dir=None, n_per_group=256, seed=0, max_gpu_s=300.0, out=None, run=RUN,
            lat_sub="flat8_limits_ivar", groups=GROUPS):
    import jax
    import jax.numpy as jnp
    from keras import ops

    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.layers import normalise_input
    from latent_refine_test import load_rubin_vae, select_rows
    out = Path(out or diag_dir(cfg, "encoder_access"))
    out.mkdir(parents=True, exist_ok=True)
    enc, dec, sr = load_rubin_vae(cfg, run)
    note(f"{run} loaded (frozen)")
    pdir = Path(probes_dir or os.path.join(os.environ.get("SCRATCH", "."), "encoder_probes"))
    zA = {sp: dict(np.load(pdir / f"features_{sp}.npz")) for sp in ("train", "val")}
    lat_dir = diag_dir(cfg, lat_sub)
    L = dict(np.load(lat_dir / "latent_opt.npz"))
    lmeta = json.loads(str(L["meta"]))
    if lmeta["ref"] != run:
        raise RuntimeError(f"{lat_dir}/latent_opt.npz optimised {lmeta['ref']}, not {run}")
    rows128 = np.asarray(L["rows"])
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"]))
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    keep, _ = data.d1_keep(cfg, st.meta)
    meta = st.meta.copy()
    meta["split"] = np.where(meta["split"] == "train", "val", "_")      # select_rows draws from "val": use train
    rowsB, _ = select_rows(meta, keep, groups, int(n_per_group), seed + 11)
    xB, _ = data.D1Batches(cfg, "train", len(rowsB), False, indices=rowsB, fields=("rubin",), meta_columns=cols)[0]
    x128, _ = data.D1Batches(cfg, "val", len(rows128), False, indices=rows128, fields=("rubin",),
                             meta_columns=cols)[0]
    note(f"{len(rowsB)} train galaxies (test B) and the {len(rows128)} evaluation galaxies read")
    t_gpu = time.time()
    hB, h128 = (np.asarray(normalise_input(jnp.asarray(x["r_in"]))) for x in (xB, x128))
    cB, c128 = (None if x.get("r_psf") is None else np.asarray(x["r_psf"]) for x in (xB, x128))
    mu0B, lv0B = (np.asarray(ops.convert_to_numpy(a)) for a in enc(jnp.asarray(xB["r_in"]), cond=cB))
    mu128, lv128 = (np.asarray(ops.convert_to_numpy(a)) for a in enc(jnp.asarray(x128["r_in"]), cond=c128))
    dev128 = float(np.max(np.abs(mu128 - L["original_mu0"])))
    # the layer-by-layer forward against the encoder
    a, (mu_f, _) = forward(enc, jnp.asarray(h128[:32]), None if c128 is None else jnp.asarray(c128[:32]))
    devf = float(np.max(np.abs(np.asarray(mu_f) - mu128[:32])))
    if dev128 > 1e-3 or devf > 1e-3:
        raise RuntimeError(f"posteriors differ: stored {dev128:.2e}, layer-by-layer {devf:.2e}")
    note(f"encoder posteriors reproduced (stored 128: {dev128:.1e}; layer-by-layer forward: {devf:.1e})")
    key = jax.random.PRNGKey(int(lmeta["seed"]) + 1000)
    mu1B, lv1B, curve, done = optimise(dec, sr, xB, mu0B, lv0B, key, steps=int(lmeta["steps"]), lr=float(lmeta["lr"]),
                                       draws=int(lmeta["draws"]), max_s=max_gpu_s - 90)
    note(f"test B: {len(rowsB)} train posteriors optimised ({len(curve)} steps, converged {done})")
    kA = jax.random.PRNGKey(seed + 3)
    gA, pA, dims = gram_and_proj(enc, dict(train=(zA["train"]["act_input"].reshape(-1, *hB.shape[1:]),
                                                  zA["train"]["psf"]),
                                           val=(zA["val"]["act_input"].reshape(-1, *hB.shape[1:]), zA["val"]["psf"]),
                                           eval=(h128, c128)), kA)
    note("test A: Gram matrices and projections of every layer")
    gB, pB, _ = gram_and_proj(enc, dict(train=(hB, cB), eval=(h128, c128)), jax.random.PRNGKey(seed + 5),
                              proj_layers=MLP_B_LAYERS)
    gpu_s = time.time() - t_gpu
    note(f"test B: Gram matrices and projections; {gpu_s:.0f} s of GPU work in all")
    if gpu_s > max_gpu_s * 1.5:
        print(f"WARNING: GPU work {gpu_s:.0f} s above the planned {max_gpu_s:.0f} s")
    arrays = dict(rowsB=rowsB, snrB=st.meta["snr_i"].to_numpy(float)[rowsB], mu0B=mu0B, lv0B=lv0B, mu1B=mu1B,
                  lv1B=lv1B, curveB=curve, convergedB=np.asarray(done), psfB=cB if cB is not None else np.zeros(0),
                  rows128=rows128, psf128=c128 if c128 is not None else np.zeros(0), mu0_128=mu128, lv0_128=lv128,
                  flux128=np.asarray(x128["r_flux"], np.float32), w128=np.asarray(x128["r_w"], np.float32),
                  dims=json.dumps(dims), meta=json.dumps(dict(run=run, latent=str(lat_dir), probes=str(pdir),
                                                             gpu_s=round(gpu_s, 1), stored_mu_dev=dev128,
                                                             forward_dev=devf, n_B=int(len(rowsB)))))
    for layer in LAYERS:
        for nm, g in gA[layer].items():
            arrays[f"A_gram_{layer}_{nm}"] = g
        for nm, p in pA[layer].items():
            arrays[f"A_proj_{layer}_{nm}"] = p
        for nm, g in gB[layer].items():
            arrays[f"B_gram_{layer}_{nm}"] = g
        for nm, p in pB.get(layer, {}).items():
            arrays[f"B_proj_{layer}_{nm}"] = p
    np.savez(out / "encoder_access_extract.npz", **arrays)
    note(f"written {out / 'encoder_access_extract.npz'}")


# ============================================================================= dual ridge with unpenalised covariates
REL_LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)


def _resid(K, C):
    # M K M with M = I - C (C^T C)^+ C^T, and the projector pieces.
    G = np.linalg.pinv(C.T @ C)
    P = C @ G @ C.T
    M = np.eye(len(C)) - P
    return M, G


def ridge_fit_predict(K, C, Y, Ks, Cs, lam_rel):
    # Ridge with unpenalised covariates C (intercept included by the caller), dual form. Y (n, t); Ks (m, n) the
    # cross-Gram of the test rows with the train rows, Cs (m, q). lam_rel (t,) relative to trace(M K M) / n.
    M, G = _resid(K, C)
    Kr = M @ K @ M
    sc = max(np.trace(Kr) / len(K), 1e-30)
    w_, U = np.linalg.eigh((Kr + Kr.T) / 2)
    w_ = np.clip(w_, 0, None)
    beta0 = G @ C.T @ Y
    Yr = M @ Y
    Ksr = (Ks - Cs @ G @ C.T @ K) @ M
    UtY = U.T @ Yr
    out = np.empty((len(Ks), Y.shape[1]))
    for j in range(Y.shape[1]):
        alpha = U @ (UtY[:, j] / (w_ + lam_rel[j] * sc))
        out[:, j] = Cs @ beta0[:, j] + Ksr @ alpha
    return out


def ridge_cv(K, C, Y, folds=5, seed=0, lams=REL_LAMBDAS):
    # Per target, the relative penalty with the best mean CV R^2 on the train rows (rows with that target).
    n, t = Y.shape
    fold = np.random.default_rng(seed).permutation(n) % folds
    score = np.zeros((len(lams), t))
    for f in range(folds):
        tr, te = fold != f, fold == f
        for i, lam in enumerate(lams):
            p = ridge_fit_predict(K[np.ix_(tr, tr)], C[tr], Y[tr], K[np.ix_(te, tr)], C[te], np.full(t, lam))
            ss = ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
            score[i] += 1 - ((Y[te] - p) ** 2).sum(0) / np.where(ss > 0, ss, np.nan)
    return np.asarray(lams)[np.nanargmax(np.nan_to_num(score, nan=-np.inf), 0)]


def ridge_probe(K, C, Y, Ks_list, Cs_list, seed=0, min_rows=10):
    # Targets with missing values (NaN) fitted on their own rows; returns predictions for every test set.
    outs = [np.full((len(k), Y.shape[1]), np.nan) for k in Ks_list]
    groups = {}
    for j in range(Y.shape[1]):
        groups.setdefault(tuple(np.isfinite(Y[:, j])), []).append(j)
    for mask, cols in groups.items():
        r = np.asarray(mask)
        if r.sum() < min_rows:
            continue
        lam = ridge_cv(K[np.ix_(r, r)], C[r], Y[np.ix_(r, cols)], seed=seed)
        for o, Ks, Cs in zip(outs, Ks_list, Cs_list):
            o[:, cols] = ridge_fit_predict(K[np.ix_(r, r)], C[r], Y[np.ix_(r, cols)], Ks[:, r], Cs, lam)
    return outs


def with_intercept(*blocks):
    n = len(blocks[0])
    return np.concatenate([np.ones((n, 1))] + [np.asarray(b, float).reshape(n, -1) for b in blocks], 1)


def mlp_probe(xtr, ytr, xte_list, seed=0, **kw):
    import encoder_probes as ep
    mu, sd = xtr.mean(0), xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    xs = [(a - mu) / sd for a in [xtr] + list(xte_list)]
    p = ep.mlp(xs[0], ytr, np.concatenate(xs[1:]), seed=seed, **kw)
    out, s = [], 0
    for a in xte_list:
        out.append(p[s:s + len(a)])
        s += len(a)
    return out


# ============================================================================= metrics
def r2_rho(y, p):
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 5:
        return np.nan, np.nan
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((p - y) ** 2).sum() / ss), float(np.corrcoef(y, p)[0, 1] ** 2)


def boot_r2(y, p, idx):
    # Paired bootstrap (idx (B, n) over the rows where both are finite) of R^2 and rho^2.
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 5:
        return np.full(len(idx), np.nan), np.full(len(idx), np.nan)
    ii = idx[:, :len(y)] % len(y)
    yb, pb = y[ii], p[ii]
    ss = ((yb - yb.mean(1, keepdims=True)) ** 2).sum(1)
    r2 = 1 - ((pb - yb) ** 2).sum(1) / ss
    yc, pc = yb - yb.mean(1, keepdims=True), pb - pb.mean(1, keepdims=True)
    rho2 = (yc * pc).sum(1) ** 2 / ((yc ** 2).sum(1) * (pc ** 2).sum(1))
    return r2, rho2


def civ(point, boots):
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return dict(value=float(point), ci=[float(lo), float(hi)])


# ============================================================================= probe (CPU)
def probe(cfg, out=None, boot=2000, seed=0, mlp_kw=None):
    import encoder_probes as ep
    import flat8_limits as fl
    out = Path(out or diag_dir(cfg, "encoder_access"))
    Z = dict(np.load(out / "encoder_access_extract.npz"))
    meta = json.loads(str(Z["meta"]))
    dims = json.loads(str(Z["dims"]))
    zA = {sp: dict(np.load(Path(meta["probes"]) / f"features_{sp}.npz")) for sp in ("train", "val")}
    L = dict(np.load(Path(meta["latent"]) / "latent_opt.npz"))
    lmeta = json.loads(str(L["meta"]))
    pd_ = fl.true_psf_dir(cfg)
    inp = dict(np.load(pd_ / "inputs.npz"))
    if not np.array_equal(inp["rows"], Z["rows128"]):
        raise RuntimeError("the 128 galaxies of the extraction and of the true-PSF export differ")
    P = fl.load_true_psf(pd_, inp)
    rng = np.random.default_rng(seed)
    res = dict(run=meta["run"], dims=dims, layers=list(LAYERS), shapes=SHAPES, meta=meta, A={}, B={})

    # ---------------------------------------------------------------- test A
    yA = {sp: ep.targets(cfg, zA[sp])[0] for sp in ("train", "val")}
    valid = inp["valid"].astype(bool)
    from dp2_cutouts.pairs import common
    z128 = dict(flux=Z["flux128"], valid=Z["w128"] > 0, psf_sigma_i=inp["sig_px"] * common.RUBIN_SCALE,
                psf_e1_i=inp["psf_e1"], psf_e2_i=inp["psf_e2"], g_mu=np.zeros((len(valid), 1)),
                g_lv=np.zeros((len(valid), 1)))
    y128 = ep.targets(cfg, z128)[0]
    # D(mu), D(mu_opt) of the same model with the same estimator (Gaussian PSF) against the same references
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    gpsf = [gaussian_psf_image(s, a, b) for s, a, b in zip(inp["sig_px"], inp["psf_e1"], inp["psf_e2"])]
    ref_gauss = {}
    for st_, key in (("encoder", "original_before_dmu"), ("optimised", "original_after_dmu")):
        im = L[key]
        ref_gauss[st_] = fl.finite_e(np.array([fl.regauss(im[i], valid[i], gpsf[i])[:2] for i in range(len(im))]))
    CA = {sp: with_intercept(zA[sp]["psf"]) for sp in ("train", "val")}
    C128 = with_intercept(Z["psf128"]) if Z["psf128"].size else np.ones((len(valid), 1))
    idx128 = rng.integers(0, 1 << 30, (boot, len(valid)))
    preds = {}
    for layer in LAYERS:
        K = Z[f"A_gram_{layer}_train"]
        pr = ridge_probe(K, CA["train"], yA["train"], [Z[f"A_gram_{layer}_val"], Z[f"A_gram_{layer}_eval"]],
                         [CA["val"], C128], seed=seed)
        xtr = np.concatenate([Z[f"A_proj_{layer}_train"], zA["train"]["psf"]], 1)
        pm = mlp_probe(xtr, yA["train"], [np.concatenate([Z[f"A_proj_{layer}_val"], zA["val"]["psf"]], 1),
                                          np.concatenate([Z[f"A_proj_{layer}_eval"], Z["psf128"]], 1)],
                       seed=seed, **(mlp_kw or {}))
        preds[layer] = dict(ridge=pr, mlp=pm)
        row = {}
        for pname, (pv, p128) in (("ridge", pr), ("mlp", pm)):
            for j, tg in enumerate(TARGETS):
                r2v, rhov = r2_rho(yA["val"][:, j], pv[:, j])
                r2e, rhoe = r2_rho(y128[:, j], p128[:, j])
                d = dict(val_R2id=r2v, val_rho2=rhov, eval_R2id=r2e, eval_rho2=rhoe)
                if tg in ("e1_rg", "e2_rg"):
                    br, bh = boot_r2(y128[:, j], p128[:, j], idx128)
                    d["eval_R2id_ci"] = list(np.nanpercentile(br, [2.5, 97.5]))
                    d["eval_rho2_ci"] = list(np.nanpercentile(bh, [2.5, 97.5]))
                row[f"{pname}/{tg}"] = d
        res["A"][layer] = row
        note(f"test A: {layer} ({dims[layer]} dims) probed")
    res["A_refs"] = {}
    for st_, e in ref_gauss.items():
        for j, comp in enumerate(("e1", "e2")):
            r2v, rho = r2_rho(y128[:, j], e[:, j])
            br, bh = boot_r2(y128[:, j], e[:, j], idx128)
            res["A_refs"][f"{st_}/{comp}"] = dict(R2id=r2v, rho2=rho, R2id_ci=list(np.nanpercentile(br, [2.5, 97.5])),
                                                  rho2_ci=list(np.nanpercentile(bh, [2.5, 97.5])))
    res["A_reference_check"] = dict(
        estimator="REGAUSS with the catalogue Gaussian PSF (encoder_probes.targets) for the probe targets and the "
                  "128 references; the D(mu) shapes measured the same way",
        e_obs_128_vs_export_max_abs=float(np.nanmax(np.abs(y128[:, :2] - fl.finite_e(inp["gauss_obs_e"])))))

    # ---------------------------------------------------------------- test B
    dmuB, dlvB = Z["mu1B"] - Z["mu0B"], Z["lv1B"] - Z["lv0B"]
    YB = np.concatenate([dmuB, dlvB], 1)
    d = dmuB.shape[1]
    psfB = Z["psfB"] if Z["psfB"].size else np.zeros((len(YB), 0))
    CB = with_intercept(Z["mu0B"], Z["lv0B"], psfB)
    C128B = with_intercept(Z["mu0_128"], Z["lv0_128"], Z["psf128"] if Z["psf128"].size else np.zeros((len(valid), 0)))
    corr = {"none": np.zeros((len(valid), 2 * d)), "mean": np.tile(YB.mean(0), (len(valid), 1))}
    beta = np.linalg.lstsq(CB, YB, rcond=None)[0]
    corr["posterior+PSF"] = C128B @ beta
    for layer in LAYERS:
        corr[f"ridge:{layer}"] = ridge_probe(Z[f"B_gram_{layer}_train"], CB, YB, [Z[f"B_gram_{layer}_eval"]],
                                             [C128B], seed=seed)[0]
    for layer in MLP_B_LAYERS:
        xtr = np.concatenate([Z[f"B_proj_{layer}_train"], Z["mu0B"], Z["lv0B"], psfB], 1)
        xte = np.concatenate([Z[f"B_proj_{layer}_eval"], Z["mu0_128"], Z["lv0_128"],
                              Z["psf128"] if Z["psf128"].size else np.zeros((len(valid), 0))], 1)
        corr[f"mlp:{layer}"] = mlp_probe(xtr, YB, [xte], seed=seed, **(mlp_kw or {}))[0]
    true_d = np.concatenate([L["original_mu1"] - L["original_mu0"], L["original_lv1"] - L["original_lv0"]], 1)
    np.savez_compressed(out / "encoder_access_corrections.npz", true=true_d,
                        **{k.replace(":", "__").replace("+", "_"): v for k, v in corr.items()})
    note("test B: corrections predicted (written to encoder_access_corrections.npz)")
    res["B"] = evaluate_corrections(cfg, Z, L, lmeta, inp, P, corr, true_d, d, boot, rng)
    res["B_train"] = dict(n=int(len(YB)), converged=bool(Z["convergedB"]), steps=int(len(Z["curveB"])),
                          dmu_rms=float(np.sqrt((dmuB ** 2).mean())), dlv_rms=float(np.sqrt((dlvB ** 2).mean())))
    # direct accuracy of the predicted corrections against the optimised ones (R^2 over all dimensions)
    for k, v in corr.items():
        ss = ((true_d - true_d.mean(0)) ** 2).sum()
        res["B"]["methods"][k]["correction_R2"] = float(1 - ((v - true_d) ** 2).sum() / ss)
    (out / "encoder_access.json").write_text(json.dumps(clean(res), indent=1))
    figs = {"A/figure": plot_A(res, out / "encoder_access_A.png"), "B/figure": plot_B(res, out / "encoder_access_B.png")}
    print_tables(res)
    fl.to_wandb(f"encoder access: {meta['run']}", figs, tables=tables(res))
    note(f"written to {out}")
    return res


def evaluate_corrections(cfg, Z, L, lmeta, inp, P, corr, true_d, d, boot, rng):
    # Decode every corrected posterior of the 128 galaxies with the frozen decoder, the same 16 draws as the stored
    # evaluation of the latent optimisation (independent of its optimisation draws).
    import jax
    import jax.numpy as jnp

    import flat8_limits as fl
    from latent_refine_test import load_rubin_vae
    _, dec, sr = load_rubin_vae(cfg, lmeta["ref"])
    ib = list(cfg["rubin"]["bands"]).index("i")
    flux, w = jnp.asarray(Z["flux128"]), jnp.asarray(Z["w128"])
    c = jnp.asarray(Z["psf128"]) if Z["psf128"].size else None
    scale = jnp.asarray(sr, jnp.float32)
    mu0, lv0 = Z["mu0_128"], Z["lv0_128"]
    B = len(mu0)
    eps = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(int(lmeta["seed"])), 1),
                            (B, int(lmeta["eval_draws"]), d))

    def terms(mu, lv):
        K = eps.shape[1]
        z = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps
        cc = None if c is None else jnp.repeat(c[:, None], K, 1).reshape(B * K, -1)
        img = (dec(z.reshape(B * K, d), cond=cc) * scale).reshape(B, K, *flux.shape[1:])
        nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return nll, kl

    tj = jax.jit(terms)
    dj = jax.jit(lambda mu: dec(mu, cond=c)[..., ib] * scale[ib])
    valid = inp["valid"].astype(bool)
    psfs = [P["kernel"][i] for i in range(B)]
    eo = fl.finite_e(np.array([fl.regauss(inp["img_obs"][i], valid[i], psfs[i])[:2] for i in range(B)]))
    obs_m = fl.moments_table(inp["img_obs"], valid)
    methods = dict(corr, optimised=true_d)
    meas = {}
    for k, dv in methods.items():
        mu = jnp.asarray(mu0 + dv[:, :d], jnp.float32)
        lv = jnp.asarray(np.clip(lv0 + dv[:, d:], -12.0, 8.0), jnp.float32)
        nll, kl = (np.asarray(a) for a in tj(mu, lv))
        im = np.asarray(dj(mu)).astype(np.float32)
        e = fl.finite_e(np.array([fl.regauss(im[i], valid[i], psfs[i])[:2] for i in range(B)]))
        mom = fl.moments_table(im, valid)
        meas[k] = dict(elbo=-(nll + kl), nll=nll, kl=kl, e=e,
                       centroid=np.hypot(mom["x"] - obs_m["x"], mom["y"] - obs_m["y"]),
                       size=mom["sigma"] / obs_m["sigma"] - 1)
    chk = dict(none=float(np.max(np.abs(meas["none"]["elbo"] + L["original_before_nll"] + L["original_before_kl"]))),
               optimised=float(np.max(np.abs(meas["optimised"]["elbo"] + L["original_after_nll"]
                                             + L["original_after_kl"]))))
    note(f"corrected posteriors decoded ({len(methods)} methods); stored ELBO reproduced within {chk}")
    snr = L["snr_i"]
    labels = np.array([("100-200" if s < 200 else ">=200") for s in snr])
    out = dict(check_stored_elbo=chk, methods={}, groups=["100-200", ">=200", "all"])
    for k in methods:
        out["methods"][k] = {}
    for g in out["groups"]:
        gi = np.flatnonzero(np.ones(B, bool) if g == "all" else labels == g)
        idx = rng.integers(0, len(gi), (boot, len(gi)))
        gap_opt = meas["optimised"]["elbo"][gi] - meas["none"]["elbo"][gi]
        for k in methods:
            q = meas[k]
            gain = q["elbo"][gi] - meas["none"]["elbo"][gi]
            r = dict(n=int(len(gi)), elbo=float(np.median(q["elbo"][gi])), nll=float(np.median(q["nll"][gi])),
                     kl=float(np.median(q["kl"][gi])),
                     gap_recovered=civ(gain.sum() / gap_opt.sum(), gain[idx].sum(1) / gap_opt[idx].sum(1)),
                     elbo_gain_median=civ(np.median(gain), np.median(gain[idx], 1)),
                     centroid_median_px=float(np.nanmedian(q["centroid"][gi])),
                     size_bias_median=float(np.nanmedian(q["size"][gi])))
            for j, comp in enumerate(("e1", "e2")):
                ok = np.isfinite(eo[gi, j]) & np.isfinite(q["e"][gi, j]) & np.isfinite(meas["none"]["e"][gi, j])
                ii = gi[ok]
                if len(ii) < 5:
                    nanc = dict(value=float("nan"), ci=[float("nan"), float("nan")])
                    for nm in ("m", "c", "R2id", "rho2"):
                        r[f"{nm}_{comp}"] = nanc
                    continue
                bi = rng.integers(0, len(ii), (boot, len(ii)))
                x, y = eo[ii, j], q["e"][ii, j]
                pt, bt = fl.mc_boot(x, y, bi)
                r[f"m_{comp}"], r[f"c_{comp}"] = civ(pt[0], bt[:, 0]), civ(pt[1], bt[:, 1])
                r2, rho = r2_rho(x, y)
                br, bh = boot_r2(x, y, rng.integers(0, 1 << 30, (boot, len(x))))
                r[f"R2id_{comp}"], r[f"rho2_{comp}"] = dict(value=r2, ci=list(np.nanpercentile(br, [2.5, 97.5]))), \
                    dict(value=rho, ci=list(np.nanpercentile(bh, [2.5, 97.5])))
            out["methods"][k][g] = r
    return out


# ============================================================================= partial corrections (exploratory)
ALPHAS = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
SCAN_LAYERS = ("b2_post", "b3_pre", "b3_post", "dil_post", "head_post")


def ridge_corrections(Z, layers, seed=0):
    # The test-B ridge corrections of the 128 evaluation galaxies, recomputed from the extracted Gram matrices
    # (closed form, deterministic: the same values as probe), and the covariates-only baseline.
    dmuB, dlvB = Z["mu1B"] - Z["mu0B"], Z["lv1B"] - Z["lv0B"]
    YB = np.concatenate([dmuB, dlvB], 1)
    n128 = len(Z["mu0_128"])
    psfB = Z["psfB"] if Z["psfB"].size else np.zeros((len(YB), 0))
    psf128 = Z["psf128"] if Z["psf128"].size else np.zeros((n128, 0))
    CB = with_intercept(Z["mu0B"], Z["lv0B"], psfB)
    C128 = with_intercept(Z["mu0_128"], Z["lv0_128"], psf128)
    out = {"posterior+PSF": C128 @ np.linalg.lstsq(CB, YB, rcond=None)[0]}
    for layer in layers:
        out[f"ridge:{layer}"] = ridge_probe(Z[f"B_gram_{layer}_train"], CB, YB, [Z[f"B_gram_{layer}_eval"]], [C128],
                                            seed=seed)[0]
    return out


def alpha_scan(cfg, out=None, boot=1000, seed=0, chunk=2):
    # Exploratory: mu_0 + a dmu_pred, logvar_0 + a dlogvar_pred for a in ALPHAS, the correction of mu alone, of
    # logvar alone and of both, for the ridge corrections of SCAN_LAYERS, the covariates-only baseline and the true
    # optimal correction (a reference direction). The same 16 evaluation draws as the stored latent optimisation;
    # the ELBO gradient at the amortised posterior against each predicted direction. No alpha is selected.
    import jax
    import jax.numpy as jnp

    import flat8_limits as fl
    from latent_refine_test import load_rubin_vae
    out = Path(out or diag_dir(cfg, "encoder_access"))
    Z = dict(np.load(out / "encoder_access_extract.npz"))
    meta = json.loads(str(Z["meta"]))
    L = dict(np.load(Path(meta["latent"]) / "latent_opt.npz"))
    lmeta = json.loads(str(L["meta"]))
    pd_ = fl.true_psf_dir(cfg)
    inp = dict(np.load(pd_ / "inputs.npz"))
    P = fl.load_true_psf(pd_, inp)
    corr = ridge_corrections(Z, SCAN_LAYERS, seed)
    stored = out / "encoder_access_corrections.npz"
    if stored.exists():                    # the corrections of probe, when it wrote them: must be the same
        S = dict(np.load(stored))
        dev = max(float(np.max(np.abs(S[k.replace(":", "__").replace("+", "_")] - v))) for k, v in corr.items()
                  if k.replace(":", "__").replace("+", "_") in S)
        note(f"ridge corrections recomputed; against the stored ones: max |diff| {dev:.2e}")
    d = Z["mu0_128"].shape[1]
    corr["optimised"] = np.concatenate([L["original_mu1"] - L["original_mu0"], L["original_lv1"] - L["original_lv0"]], 1)
    note(f"ridge corrections of {len(corr) - 2} layers, the covariates-only baseline and the optimum")
    _, dec, sr = load_rubin_vae(cfg, lmeta["ref"])
    ib = list(cfg["rubin"]["bands"]).index("i")
    flux, w = jnp.asarray(Z["flux128"]), jnp.asarray(Z["w128"])
    c = jnp.asarray(Z["psf128"]) if Z["psf128"].size else None
    scale = jnp.asarray(sr, jnp.float32)
    mu0, lv0 = jnp.asarray(Z["mu0_128"]), jnp.asarray(Z["lv0_128"])
    B = mu0.shape[0]
    eps = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(int(lmeta["seed"])), 1),
                            (B, int(lmeta["eval_draws"]), d))
    K = eps.shape[1]
    cK = None if c is None else jnp.repeat(c[:, None], K, 1).reshape(B * K, -1)

    def terms(mu, lv):                     # one configuration -> per galaxy NLL, KL
        z = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps
        img = (dec(z.reshape(B * K, d), cond=cK) * scale).reshape(B, K, *flux.shape[1:])
        nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return nll, kl

    tv = jax.jit(jax.vmap(terms))
    dmu = jax.jit(jax.vmap(lambda mu: dec(mu, cond=c)[..., ib] * scale[ib]))
    gfun = jax.jit(jax.grad(lambda m, v: -jnp.sum(sum(terms(m, v))), argnums=(0, 1)))   # d ELBO / d (mu, logvar)
    t0 = time.time()
    g_mu, g_lv = (np.asarray(a) for a in gfun(mu0, lv0))
    configs = [("none", "both", 0.0)]
    for k in corr:
        for mode in ("mu", "logvar", "both"):
            for a in ALPHAS[1:]:
                configs.append((k, mode, a))

    def params(k, mode, a):
        if k == "none":
            return np.asarray(mu0), np.asarray(lv0)
        dv = corr[k]
        m = np.asarray(mu0) + (a * dv[:, :d] if mode in ("mu", "both") else 0.0)
        v = np.asarray(lv0) + (a * dv[:, d:] if mode in ("logvar", "both") else 0.0)
        return m.astype(np.float32), np.clip(v, -12.0, 8.0).astype(np.float32)

    nll = np.empty((len(configs), B))
    kl = np.empty((len(configs), B))
    for s in range(0, len(configs), chunk):
        ps = [params(*cf) for cf in configs[s:s + chunk]]
        a, b = tv(jnp.asarray(np.stack([p[0] for p in ps])), jnp.asarray(np.stack([p[1] for p in ps])))
        nll[s:s + len(ps)], kl[s:s + len(ps)] = np.asarray(a), np.asarray(b)
    # D(mu): only the configurations that move mu (logvar alone leaves it as the amortised one)
    shape_cfg = [i for i, (k, mode, a) in enumerate(configs) if mode != "logvar"]
    imgs = {}
    for s in range(0, len(shape_cfg), 4 * chunk):
        sel = shape_cfg[s:s + 4 * chunk]
        out_ = np.asarray(dmu(jnp.asarray(np.stack([params(*configs[i])[0] for i in sel]))))
        for i, im in zip(sel, out_):
            imgs[i] = im.astype(np.float32)
    gpu_s = time.time() - t0
    note(f"{len(configs)} configurations evaluated ({gpu_s:.0f} s of GPU work, gradient included)")
    valid = inp["valid"].astype(bool)
    psfs = [P["kernel"][i] for i in range(B)]
    eo = fl.finite_e(np.array([fl.regauss(inp["img_obs"][i], valid[i], psfs[i])[:2] for i in range(B)]))
    E = {}
    for i in shape_cfg:
        E[i] = fl.finite_e(np.array([fl.regauss(imgs[i][g], valid[g], psfs[g])[:2] for g in range(B)]))
    for i, (k, mode, a) in enumerate(configs):
        if mode == "logvar":
            E[i] = E[0]
    note("shapes measured (REGAUSS, full PSF models)")
    elbo = -(nll + kl)
    gap_opt = elbo[configs.index(("optimised", "both", 1.0))] - elbo[0]
    snr = L["snr_i"]
    groups = {"100-200": snr < 200, ">=200": snr >= 200, "all": np.ones(B, bool)}
    rng = np.random.default_rng(seed)
    res = dict(run=lmeta["ref"], n=int(B), alphas=list(ALPHAS), layers=list(corr), gpu_s=round(gpu_s, 1),
               note="exploratory: no alpha is selected; all on the same 128 galaxies", scan={}, gradient={})
    for gname, gm in groups.items():
        gi = np.flatnonzero(gm)
        idx = rng.integers(0, len(gi), (boot, len(gi)))
        res["scan"][gname] = {}
        for i, (k, mode, a) in enumerate(configs):
            gain = elbo[i, gi] - elbo[0, gi]
            r = dict(gap_recovered=civ(gain.sum() / gap_opt[gi].sum(), gain[idx].sum(1) / gap_opt[gi][idx].sum(1)),
                     elbo=float(np.median(elbo[i, gi])), nll=float(np.median(nll[i, gi])),
                     kl=float(np.median(kl[i, gi])))
            for j, comp in enumerate(("e1", "e2")):
                x, y = eo[gi, j], E[i][gi, j]
                ok = np.isfinite(x) & np.isfinite(y)
                r2, rho = r2_rho(x, y)
                r[f"R2id_{comp}"], r[f"rho2_{comp}"] = r2, rho
                if ok.sum() >= 5:
                    pt, _ = fl.mc_boot(x[ok], y[ok], rng.integers(0, ok.sum(), (2, ok.sum())))
                    r[f"m_{comp}"], r[f"c_{comp}"] = float(pt[0]), float(pt[1])
            res["scan"][gname][f"{k}|{mode}|{a:g}"] = r
        # gradient against each direction, at the amortised posterior
        gr = {}
        for k, dv in corr.items():
            row = {}
            for part, gg, dd in (("mu", g_mu[gi], dv[gi, :d]), ("logvar", g_lv[gi], dv[gi, d:]),
                                 ("both", np.concatenate([g_mu[gi], g_lv[gi]], 1), dv[gi])):
                dot = (gg * dd).sum(1)
                cos = dot / np.maximum(np.linalg.norm(gg, axis=1) * np.linalg.norm(dd, axis=1), 1e-30)
                row[part] = dict(frac_positive=float((dot > 0).mean()), cos_median=float(np.median(cos)),
                                 cos_mean=civ(np.mean(cos), np.mean(cos[idx], 1)),
                                 directional_derivative_median=float(np.median(dot)))
            gr[k] = row
        res["gradient"][gname] = gr
    (out / "alpha_scan.json").write_text(json.dumps(clean(res), indent=1))
    np.savez_compressed(out / "alpha_scan.npz", elbo=elbo, nll=nll, kl=kl, g_mu=g_mu, g_lv=g_lv,
                        configs=np.array([f"{k}|{m}|{a:g}" for k, m, a in configs]),
                        shapes=np.stack([E[i] for i in range(len(configs))]))
    print_alpha_scan(res)
    fig = plot_alpha_scan(res, out / "alpha_scan.png")
    fl.to_wandb(f"alpha scan: {res['run']}", {"alpha_scan/figure": fig})
    note(f"written to {out}")
    return res


def print_alpha_scan(res):
    print(f"\nPartial corrections (exploratory, no alpha selected): {res['run']}, {res['n']} galaxies; GPU "
          f"{res['gpu_s']} s")
    for g, sc in res["scan"].items():
        print(f"\n  S/N_i {g}: gap recovered (ratio of sums) by alpha; mode mu / logvar / both")
        print(f"  {'direction':>18s} {'mode':>7s} " + " ".join(f"{a:>7g}" for a in res["alphas"][1:]))
        for k in res["layers"]:
            for mode in ("mu", "logvar", "both"):
                vals = [sc[f"{k}|{mode}|{a:g}"]["gap_recovered"]["value"] for a in res["alphas"][1:]]
                print(f"  {k:>18s} {mode:>7s} " + " ".join(f"{v:+7.3f}" for v in vals))
        print(f"  rho2 e1 / e2 (both corrected):")
        for k in res["layers"]:
            vals = [f"{sc[f'{k}|both|{a:g}']['rho2_e1']:.2f}/{sc[f'{k}|both|{a:g}']['rho2_e2']:.2f}"
                    for a in res["alphas"][1:]]
            print(f"  {k:>18s}         " + " ".join(f"{v:>9s}" for v in vals))
        n = sc["none|both|0"]
        print(f"  {'(alpha = 0)':>18s} rho2 e1 / e2 {n['rho2_e1']:.3f} / {n['rho2_e2']:.3f}, m1 {n.get('m_e1', float('nan')):+.3f}"
              f" m2 {n.get('m_e2', float('nan')):+.3f}")
        print("  gradient of the ELBO at the amortised posterior against the direction: fraction positive / median "
              "cosine (mu, logvar, both)")
        for k, row in res["gradient"][g].items():
            print(f"  {k:>18s} " + "  ".join(f"{p}: {row[p]['frac_positive']:.2f} / {row[p]['cos_median']:+.3f}"
                                             for p in ("mu", "logvar", "both")))


def plot_alpha_scan(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import flat8_limits as fl
    al = [a for a in res["alphas"][1:]]
    sc = res["scan"]["all"]
    pal = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#3d3d3d", "#9c9c9c"]
    col = {k: pal[i % len(pal)] for i, k in enumerate(res["layers"])}
    fig, ax = plt.subplots(2, 3, figsize=(20, 10))
    for a, mode in zip(ax[0], ("both", "mu", "logvar")):
        for k in res["layers"]:
            y = [sc[f"{k}|{mode}|{x:g}"]["gap_recovered"]["value"] for x in al]
            a.plot(al, y, marker="o", color=col[k], lw=2, ms=5, ls="--" if k == "optimised" else "-", label=k)
        a.axhline(0, color=fl.INK, lw=0.8)
        a.set_xscale("log")
        a.set_ylim(-1.5, 1.05)
        a.legend(fontsize=7, frameon=False)
        fl.style(a, f"Gap recovered vs α — correction of {mode} (all 128)", "α", "fraction of the gap")
    for a, comp in zip(ax[1, :2], ("e1", "e2")):
        for k in res["layers"]:
            a.plot(al, [sc[f"{k}|both|{x:g}"][f"rho2_{comp}"] for x in al], marker="o", color=col[k], lw=2, ms=5,
                   ls="--" if k == "optimised" else "-", label=k)
        a.axhline(sc["none|both|0"][f"rho2_{comp}"], color=fl.INK, lw=1, ls=":", label="α = 0")
        a.set_xscale("log")
        a.legend(fontsize=7, frameon=False)
        fl.style(a, f"ρ² of {comp} (true PSF) vs α, both corrected", "α", "ρ²")
    a = ax[1, 2]
    ks = list(res["gradient"]["all"])
    x = np.arange(len(ks))
    for j, (part, mk) in enumerate((("mu", "o"), ("logvar", "s"), ("both", "D"))):
        for i, k in enumerate(ks):
            fl.errbar(a, i + (j - 1) * 0.22, res["gradient"]["all"][k][part]["cos_mean"], col[k], mk,
                      filled=part != "logvar")
    a.axhline(0, color=fl.INK, lw=0.8)
    a.set_xticks(x)
    a.set_xticklabels(ks, fontsize=7, rotation=40, ha="right")
    fl.style(a, "cos(∇ELBO, Δ) at the amortised posterior: ○ μ, □ logvar, ◇ both (mean, 95 %)")
    fig.suptitle(f"Partial latent corrections (exploratory) — {res['run']}, {res['n']} val galaxies at S/N_i ≥ 100",
                 fontsize=12.5, color=fl.INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ============================================================================= local geometry of the latent
STEP_SCALES = (0.25, 0.5, 1.0, 2.0)


def geometry(cfg, out=None, n_per_group=8, seed=2026):
    # Is the latent badly conditioned where the encoder lands? (2026-11-29.) 16 of the 128 evaluation galaxies, 8 per
    # S/N_i group, drawn at random (not on their results). G = J^T W J + I (Gauss-Newton of -ELBO in mu at z = mu: J
    # the Jacobian of the decoded image in physical units w.r.t. mu, forward mode, W the true ivar on the valid
    # pixels, I from the KL) at mu_enc and mu_opt: eigenvalues, condition number raw and after diagonal scaling,
    # the error mu_enc - mu_opt on the eigenvectors (plain and G-weighted shares), and the quadratic model of the gap
    # 0.5 e^T G e against the measured one. One step in mu at fixed logvar: along the ELBO gradient (step s x the
    # exact quadratic line search g^T g / g^T G g) against the Gauss-Newton step s x G^-1 g, s in STEP_SCALES, on the
    # stored evaluation draws. G is a local approximation of the curvature, not the Hessian of the ELBO.
    import jax
    import jax.numpy as jnp

    import flat8_limits as fl
    from latent_refine_test import load_rubin_vae
    out = Path(out or diag_dir(cfg, "encoder_access"))
    Z = dict(np.load(out / "encoder_access_extract.npz"))
    meta = json.loads(str(Z["meta"]))
    L = dict(np.load(Path(meta["latent"]) / "latent_opt.npz"))
    lmeta = json.loads(str(L["meta"]))
    snr = L["snr_i"]
    rng = np.random.default_rng(seed)
    pick = np.sort(np.concatenate([rng.choice(np.flatnonzero(m), min(n_per_group, int(m.sum())), replace=False)
                                   for m in (snr < 200, snr >= 200) if m.sum()]))
    _, dec, sr = load_rubin_vae(cfg, lmeta["ref"])
    d = Z["mu0_128"].shape[1]
    B = len(pick)
    flux, w = jnp.asarray(Z["flux128"][pick]), jnp.asarray(Z["w128"][pick])
    c = jnp.asarray(Z["psf128"][pick]) if Z["psf128"].size else None
    scale = jnp.asarray(sr, jnp.float32)
    mu0 = jnp.asarray(L["original_mu0"][pick])
    lv0 = jnp.asarray(L["original_lv0"][pick])
    mu1, lv1 = jnp.asarray(L["original_mu1"][pick]), jnp.asarray(L["original_lv1"][pick])
    eps_all = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(int(lmeta["seed"])), 1),
                                (len(snr), int(lmeta["eval_draws"]), d))
    eps = eps_all[pick]
    K = eps.shape[1]
    t0 = time.time()

    def image(m, ci):                               # one galaxy: mu (d,) -> decoded image (n, n, C), physical units
        return dec(m[None], cond=None if ci is None else ci[None])[0] * scale

    def gn(m, wi, ci):
        J = jax.jacfwd(lambda q: image(q, ci))(m).reshape(-1, d)
        return J.T @ (wi.reshape(-1)[:, None] * J) + jnp.eye(d)

    Gf = jax.jit(jax.vmap(gn, in_axes=(0, 0, None if c is None else 0)))

    def terms(mu, lv):
        z = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps
        cK = None if c is None else jnp.repeat(c[:, None], K, 1).reshape(B * K, -1)
        img = (dec(z.reshape(B * K, d), cond=cK) * scale).reshape(B, K, *flux.shape[1:])
        nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return nll, kl

    tj = jax.jit(terms)
    elbo = lambda m, v: -np.asarray(sum(tj(m, v)))                                  # noqa: E731
    gfun = jax.jit(jax.grad(lambda m: -jnp.sum(sum(terms(m, lv0)))))
    G0, G1 = np.asarray(Gf(mu0, w, c), np.float64), np.asarray(Gf(mu1, w, c), np.float64)
    g = np.asarray(gfun(mu0), np.float64)                                          # d ELBO / d mu at (mu0, lv0)
    e0, e1 = elbo(mu0, lv0), elbo(mu1, lv1)
    chk = float(np.max(np.abs(e0 + L["original_before_nll"][pick] + L["original_before_kl"][pick])))
    gap = e1 - e0
    err = np.asarray(mu0 - mu1, np.float64)
    res = dict(run=lmeta["ref"], rows=pick.tolist(), snr=snr[pick].tolist(), n=int(B), stored_elbo_check=chk,
               per_galaxy=[], step_scales=list(STEP_SCALES))
    steps_grad, steps_gn = [], []
    for i in range(B):
        r = dict(snr=float(snr[pick[i]]), gap=float(gap[i]))
        for tag, G in (("enc", G0[i]), ("opt", G1[i])):
            lam, V = np.linalg.eigh(G)
            lam, V = lam[::-1], V[:, ::-1]
            dg = np.sqrt(np.diag(G))
            lam_n = np.linalg.eigvalsh(G / np.outer(dg, dg))
            proj = V.T @ err[i]
            wsh = lam * proj ** 2
            r[tag] = dict(eig=lam.tolist(), cond=float(lam[0] / lam[-1]), cond_diag_scaled=float(lam_n[-1] / lam_n[0]),
                          err_share_plain=(proj ** 2 / max((proj ** 2).sum(), 1e-30)).tolist(),
                          err_share_G=(wsh / max(wsh.sum(), 1e-30)).tolist(),
                          quad_gap=float(0.5 * err[i] @ G @ err[i]))
        p = np.linalg.solve(G0[i], g[i])
        eta = float(g[i] @ g[i] / max(g[i] @ G0[i] @ g[i], 1e-30))
        r["cos_grad_vs_opt"] = float(g[i] @ -err[i] / (np.linalg.norm(g[i]) * np.linalg.norm(err[i]) + 1e-30))
        r["cos_gn_vs_opt"] = float(p @ -err[i] / (np.linalg.norm(p) * np.linalg.norm(err[i]) + 1e-30))
        steps_grad.append([eta * s * g[i] for s in STEP_SCALES])
        steps_gn.append([s * p for s in STEP_SCALES])
        res["per_galaxy"].append(r)
    for name, steps in (("gradient", steps_grad), ("gauss_newton", steps_gn)):
        vals = []
        for k in range(len(STEP_SCALES)):
            m = mu0 + jnp.asarray(np.stack([st[k] for st in steps]), jnp.float32)
            vals.append(elbo(m, lv0))
        for i in range(B):
            res["per_galaxy"][i][name] = [float((vals[k][i] - e0[i]) / gap[i]) for k in range(len(STEP_SCALES))]
    note(f"geometry of {B} galaxies ({time.time() - t0:.0f} s); stored ELBO reproduced within {chk:.2e}")
    # summaries per S/N group
    lab = np.where(snr[pick] < 200, "100-200", ">=200")
    res["summary"] = {}
    for gname in ("100-200", ">=200", "all"):
        ii = [i for i in range(B) if gname == "all" or lab[i] == gname]
        if not ii:
            continue
        pg = [res["per_galaxy"][i] for i in ii]
        s = dict(n=len(ii))
        for tag in ("enc", "opt"):
            s[f"cond_{tag}_median"] = float(np.median([p[tag]["cond"] for p in pg]))
            s[f"cond_diag_scaled_{tag}_median"] = float(np.median([p[tag]["cond_diag_scaled"] for p in pg]))
            sh = np.array([p[tag]["err_share_G"] for p in pg])
            s[f"G_err_share_top1_{tag}_median"] = float(np.median(sh[:, 0]))
            s[f"G_err_share_top3_{tag}_median"] = float(np.median(sh[:, :3].sum(1)))
            s[f"G_err_share_top5_{tag}_median"] = float(np.median(sh[:, :5].sum(1)))
            shp = np.array([p[tag]["err_share_plain"] for p in pg])
            s[f"plain_err_share_top5_{tag}_median"] = float(np.median(shp[:, :5].sum(1)))
            s[f"plain_err_share_bottom16_{tag}_median"] = float(np.median(shp[:, 16:].sum(1)))
            s[f"quad_gap_over_gap_{tag}_median"] = float(np.median([p[tag]["quad_gap"] / p["gap"] for p in pg]))
        s["cos_grad_vs_opt_median"] = float(np.median([p["cos_grad_vs_opt"] for p in pg]))
        s["cos_gn_vs_opt_median"] = float(np.median([p["cos_gn_vs_opt"] for p in pg]))
        for name in ("gradient", "gauss_newton"):
            arr = np.array([p[name] for p in pg])
            s[f"{name}_gap_recovered_median"] = np.median(arr, 0).tolist()
            s[f"{name}_gap_recovered_min"] = arr.min(0).tolist()
            s[f"{name}_gap_recovered_max"] = arr.max(0).tolist()
        res["summary"][gname] = s
    (out / "latent_geometry.json").write_text(json.dumps(clean(res), indent=1))
    # the matrices themselves, for later analyses without recomputing them
    np.savez_compressed(out / "latent_geometry.npz", rows=pick, snr=snr[pick], G_enc=G0, G_opt=G1, err=err,
                        grad=g, mu_enc=np.asarray(mu0), mu_opt=np.asarray(mu1))
    print_geometry(res)
    fig = plot_geometry(res, out / "latent_geometry.png")
    fl.to_wandb(f"latent geometry: {res['run']}", {"geometry/figure": fig})
    note(f"written to {out}")
    return res


def subspace(cfg, out=None, k=5):
    # Are the k stiffest directions of G shared between galaxies? (2026-11-29, from latent_geometry.npz only: no
    # model, no GPU.) Per matrix (G at mu_enc, at mu_opt): the top-k eigenvectors U_i; overlap(i, j) =
    # ||U_i^T U_j||_F^2 / k (1: the same subspace; k / d at random); the mean projector mean_i U_i U_i^T, its spectrum
    # and its top-k eigenvectors C (the common stiff subspace); leave-one-out (C built without galaxy i): share of
    # the data curvature tr(C^T (G_i - I) C) / tr(G_i - I) and of the G-weighted error e_C^T G_i e_C / e^T G_i e
    # (e_C = C C^T e) captured by C, against the galaxy's own top-k eigenvectors; per S/N group.
    import flat8_limits as fl
    out = Path(out or diag_dir(cfg, "encoder_access"))
    Zg = dict(np.load(out / "latent_geometry.npz"))
    snr, err = Zg["snr"], Zg["err"]
    n, d = err.shape
    lab = np.where(snr < 200, "100-200", ">=200")
    res = dict(k=int(k), d=int(d), n=int(n), random_overlap=float(k / d), snr=snr.tolist(), tags={})
    for tag in ("enc", "opt"):
        G = Zg[f"G_{tag}"]
        U = []
        for i in range(n):
            lam, V = np.linalg.eigh(G[i])
            U.append(V[:, ::-1][:, :k])
        U = np.stack(U)
        O = np.einsum("iak,jal->ijkl", U, U)
        O = (O ** 2).sum((2, 3)) / k
        P = np.einsum("iak,ibk->iab", U, U)
        Pm = P.mean(0)
        spec = np.sort(np.linalg.eigvalsh(Pm))[::-1]
        rows = []
        for i in range(n):
            Pl = (P.sum(0) - P[i]) / (n - 1)
            w_, V = np.linalg.eigh(Pl)
            C = V[:, ::-1][:, :k]
            Gd = G[i] - np.eye(d)
            tr = np.trace(Gd)
            curv_common = float(np.trace(C.T @ Gd @ C) / tr)
            curv_own = float(np.trace(U[i].T @ Gd @ U[i]) / tr)
            e = err[i]
            eGe = float(e @ G[i] @ e)
            ec, eo = C @ (C.T @ e), U[i] @ (U[i].T @ e)
            rows.append(dict(curv_common=curv_common, curv_own=curv_own,
                             err_common=float(ec @ G[i] @ ec / eGe), err_own=float(eo @ G[i] @ eo / eGe)))
        t = dict(overlap=O.tolist(), mean_projector_spectrum=spec.tolist(), per_galaxy=rows, groups={})
        off = ~np.eye(n, dtype=bool)
        for g in ("100-200", ">=200", "all"):
            m = np.ones(n, bool) if g == "all" else lab == g
            sub = O[np.ix_(m, m)][off[np.ix_(m, m)]]
            r = [rows[i] for i in np.flatnonzero(m)]
            t["groups"][g] = dict(n=int(m.sum()), overlap_median=float(np.median(sub)) if len(sub) else None,
                                  overlap_min=float(np.min(sub)) if len(sub) else None,
                                  **{f"{q}_median": float(np.median([x[q] for x in r]))
                                     for q in ("curv_common", "curv_own", "err_common", "err_own")})
        a, b = lab == "100-200", lab == ">=200"
        t["overlap_between_groups_median"] = float(np.median(O[np.ix_(a, b)])) if a.any() and b.any() else None
        res["tags"][tag] = t
    (out / "latent_subspace.json").write_text(json.dumps(clean(res), indent=1))
    print_subspace(res)
    fig = plot_subspace(res, out / "latent_subspace.png")
    fl.to_wandb("latent stiff subspace", {"subspace/figure": fig})
    note(f"written to {out}")
    return res


def stiff_split(cfg, out=None, k=5, tag="enc", boot=2000, seed=0):
    # What do the k common stiff directions carry? (2026-11-29.) U_k: the top-k eigenvectors of the mean projector of
    # the 16 matrices G (at mu_enc) of latent_geometry.npz. On the OTHER evaluation galaxies, the optimal correction
    # dmu = mu_opt - mu_enc split into its stiff part U U^T dmu and its complement; four configurations with logvar
    # kept at the encoder's: mu_enc, mu_enc + stiff, mu_enc + complement, mu_opt. ELBO on the stored evaluation
    # draws (gap: (mu_opt, logvar_enc) - (mu_enc, logvar_enc)), REGAUSS e1, e2 with the full PSF models, i-band
    # aperture flux, HSM size and centroid against the observation; per S/N group, paired bootstrap. Nothing
    # assumes the two parts add up.
    import jax
    import jax.numpy as jnp

    import flat8_limits as fl
    from dp2_cutouts.pairs import common
    from latent_refine_test import load_rubin_vae
    out = Path(out or diag_dir(cfg, "encoder_access"))
    Zg = dict(np.load(out / "latent_geometry.npz"))
    # only the few arrays used here (the extraction file holds ~1 GB of Gram matrices and projections; reading it
    # whole got the process killed on the login node)
    with np.load(out / "encoder_access_extract.npz") as zf:
        Z = {key: zf[key] for key in ("meta", "flux128", "w128", "psf128")}
    meta = json.loads(str(Z["meta"]))
    L = dict(np.load(Path(meta["latent"]) / "latent_opt.npz"))
    lmeta = json.loads(str(L["meta"]))
    pd_ = fl.true_psf_dir(cfg)
    inp = dict(np.load(pd_ / "inputs.npz"))
    P = fl.load_true_psf(pd_, inp)
    G = Zg[f"G_{tag}"]
    Us = []
    for Gi in G:
        _, V = np.linalg.eigh(Gi)
        Us.append(V[:, ::-1][:, :k])
    Pm = np.mean([u @ u.T for u in Us], 0)
    _, V = np.linalg.eigh(Pm)
    U = V[:, ::-1][:, :k]
    n128 = len(L["snr_i"])
    keep = np.setdiff1d(np.arange(n128), Zg["rows"])
    B = len(keep)
    d = U.shape[0]
    mu0, lv0, mu1 = (np.asarray(L[f"original_{q}"][keep], np.float64) for q in ("mu0", "lv0", "mu1"))
    dmu = mu1 - mu0
    stiff = dmu @ U @ U.T
    configs = dict(mu_enc=mu0, stiff=mu0 + stiff, complement=mu0 + (dmu - stiff), mu_opt=mu1)
    _, dec, sr = load_rubin_vae(cfg, lmeta["ref"])
    ib = list(cfg["rubin"]["bands"]).index("i")
    flux, w = jnp.asarray(Z["flux128"][keep]), jnp.asarray(Z["w128"][keep])
    c = jnp.asarray(Z["psf128"][keep]) if Z["psf128"].size else None
    scale = jnp.asarray(sr, jnp.float32)
    eps = jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(int(lmeta["seed"])), 1),
                            (n128, int(lmeta["eval_draws"]), d))[keep]
    K = eps.shape[1]
    lvj = jnp.asarray(lv0, jnp.float32)
    chunk = 8                                    # galaxies per decoding call (x 16 draws: bounded CPU memory)

    def terms_chunk(mu, lv, ep, fl_, w_, c_):
        b = mu.shape[0]
        z = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * ep
        cK = None if c_ is None else jnp.repeat(c_[:, None], K, 1).reshape(b * K, -1)
        img = (dec(z.reshape(b * K, d), cond=cK) * scale).reshape(b, K, *fl_.shape[1:])
        nll = 0.5 * jnp.sum(w_[:, None] * (fl_[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return nll, kl

    tjc = jax.jit(terms_chunk)
    djc = jax.jit(lambda mu, c_: dec(mu, cond=c_)[..., ib] * scale[ib])

    def tj(mu):
        out_ = [tjc(mu[s:s + chunk], lvj[s:s + chunk], eps[s:s + chunk], flux[s:s + chunk], w[s:s + chunk],
                    None if c is None else c[s:s + chunk]) for s in range(0, B, chunk)]
        return np.concatenate([np.asarray(a) for a, _ in out_]), np.concatenate([np.asarray(b) for _, b in out_])

    def dj(mu):
        return np.concatenate([np.asarray(djc(mu[s:s + chunk], None if c is None else c[s:s + chunk]))
                               for s in range(0, B, chunk)])
    t0 = time.time()
    meas = {}
    valid = inp["valid"][keep].astype(bool)
    psfs = [P["kernel"][i] for i in keep]
    obs = inp["img_obs"][keep]
    n_ = obs.shape[1]
    cc = (n_ - 1) / 2.0
    rr, cl = np.indices((n_, n_))
    ap = (rr - cc) ** 2 + (cl - cc) ** 2 <= 6.0 ** 2
    obs_m = fl.moments_table(obs, valid)
    obs_flux = (obs * ap).sum((1, 2))
    eo = fl.finite_e(np.array([fl.regauss(obs[i], valid[i], psfs[i])[:2] for i in range(B)]))
    for name, mu in configs.items():
        mj = jnp.asarray(mu, jnp.float32)
        nll, kl = (np.asarray(a) for a in tj(mj))
        im = np.asarray(dj(mj)).astype(np.float32)
        mom = fl.moments_table(im, valid)
        meas[name] = dict(elbo=-(nll + kl), e=fl.finite_e(np.array([fl.regauss(im[i], valid[i], psfs[i])[:2]
                                                                     for i in range(B)])),
                          flux=(im * ap).sum((1, 2)) / obs_flux - 1, size=mom["sigma"] / obs_m["sigma"] - 1,
                          centroid=np.hypot(mom["x"] - obs_m["x"], mom["y"] - obs_m["y"]))
    note(f"{len(configs)} configurations on {B} galaxies ({time.time() - t0:.0f} s); stiff subspace from "
         f"{len(G)} matrices at mu_{tag}")
    snr = L["snr_i"][keep]
    rng = np.random.default_rng(seed)
    res = dict(run=lmeta["ref"], n=int(B), k=int(k), subspace_from=f"mean projector of {len(G)} G at mu_{tag}",
               share_of_dmu_in_stiff=float(np.median((stiff ** 2).sum(1) / (dmu ** 2).sum(1))), groups={})
    for g, m in (("100-200", snr < 200), (">=200", snr >= 200), ("all", np.ones(B, bool))):
        gi = np.flatnonzero(m)
        idx = rng.integers(0, len(gi), (boot, len(gi)))
        gap = meas["mu_opt"]["elbo"][gi] - meas["mu_enc"]["elbo"][gi]
        r = dict(n=int(len(gi)), configs={})
        for name in configs:
            q = meas[name]
            gain = q["elbo"][gi] - meas["mu_enc"]["elbo"][gi]
            s = dict(gap_recovered=civ(gain.sum() / gap.sum(), gain[idx].sum(1) / gap[idx].sum(1)))
            for j, comp in enumerate(("e1", "e2")):
                ok = np.isfinite(eo[gi, j])
                for nm in configs:
                    ok &= np.isfinite(meas[nm]["e"][gi, j])
                ii = gi[ok]
                bi = rng.integers(0, len(ii), (boot, len(ii)))
                x, y, y0 = eo[ii, j], q["e"][ii, j], meas["mu_enc"]["e"][ii, j]
                r2, rho = r2_rho(x, y)
                br, bh = boot_r2(x, y, bi)
                br0, bh0 = boot_r2(x, y0, bi)                     # the same resamples: paired differences
                pt, bt = fl.mc_boot(x, y, bi)
                s[f"R2id_{comp}"] = dict(value=r2, ci=list(np.nanpercentile(br, [2.5, 97.5])))
                s[f"rho2_{comp}"] = dict(value=rho, ci=list(np.nanpercentile(bh, [2.5, 97.5])))
                s[f"rho2_{comp}_minus_enc"] = civ(rho - r2_rho(x, y0)[1], bh - bh0)
                s[f"m_{comp}"], s[f"c_{comp}"] = civ(pt[0], bt[:, 0]), civ(pt[1], bt[:, 1])
            for nm, v in (("flux", q["flux"]), ("size", q["size"]), ("centroid_px", q["centroid"])):
                vv = v[gi]
                s[f"{nm}_median"] = civ(np.nanmedian(vv), np.nanmedian(vv[idx], 1))
                if nm != "centroid_px":
                    s[f"{nm}_abs_median"] = civ(np.nanmedian(np.abs(vv)), np.nanmedian(np.abs(vv[idx]), 1))
            r["configs"][name] = s
        gs = meas["stiff"]["elbo"][gi] - meas["mu_enc"]["elbo"][gi]
        gc = meas["complement"]["elbo"][gi] - meas["mu_enc"]["elbo"][gi]
        r["sum_of_parts_over_full"] = civ((gs + gc).sum() / gap.sum(), (gs + gc)[idx].sum(1) / gap[idx].sum(1))
        res["groups"][g] = r
    (out / "stiff_split.json").write_text(json.dumps(clean(res), indent=1))
    print_stiff_split(res)
    fig = plot_stiff_split(res, out / "stiff_split.png")
    fl.to_wandb("stiff subspace split", {"stiff_split/figure": fig})
    note(f"written to {out}")
    return res


def amp_refit(cfg, out=None, k=5, tag="enc", boot=2000, seed=0, chunk=16):
    # Does an analytic amplitude refit remove the likelihood penalty of the partial corrections? (2026-11-29.) The 112
    # galaxies and four configurations of stiff_split (logvar irrelevant here: the mean reconstruction D(mu) only),
    # decoded again (448 images, written to amp_refit_images.npz). Per reconstruction and band, a* = D^T W x / D^T W
    # D (W the true ivar on the valid pixels); before / after a*: chi^2 per pixel and the likelihood
    # 0.5 sum W (x - a D)^2, the fraction of the raw gap NLL(mu_enc) - NLL(mu_opt) recovered, i-band aperture flux
    # error, REGAUSS e1, e2 (invariant to a > 0: checked), a* distributions; per S/N group, bootstrap. A
    # deterministic surrogate of the ELBO's likelihood term (no draws).
    import jax
    import jax.numpy as jnp

    import flat8_limits as fl
    from latent_refine_test import load_rubin_vae
    out = Path(out or diag_dir(cfg, "encoder_access"))
    Zg = dict(np.load(out / "latent_geometry.npz"))
    with np.load(out / "encoder_access_extract.npz") as zf:
        Z = {key: zf[key] for key in ("meta", "flux128", "w128", "psf128")}
    meta = json.loads(str(Z["meta"]))
    L = dict(np.load(Path(meta["latent"]) / "latent_opt.npz"))
    lmeta = json.loads(str(L["meta"]))
    pd_ = fl.true_psf_dir(cfg)
    inp = dict(np.load(pd_ / "inputs.npz"))
    P = fl.load_true_psf(pd_, inp)
    Us = [np.linalg.eigh(Gi)[1][:, ::-1][:, :k] for Gi in Zg[f"G_{tag}"]]
    U = np.linalg.eigh(np.mean([u @ u.T for u in Us], 0))[1][:, ::-1][:, :k]
    n128 = len(L["snr_i"])
    keep = np.setdiff1d(np.arange(n128), Zg["rows"])
    B = len(keep)
    mu0, mu1 = (np.asarray(L[f"original_{q}"][keep], np.float64) for q in ("mu0", "mu1"))
    dmu = mu1 - mu0
    stiff = dmu @ U @ U.T
    configs = dict(mu_enc=mu0, stiff=mu0 + stiff, complement=mu0 + (dmu - stiff), mu_opt=mu1)
    _, dec, sr = load_rubin_vae(cfg, lmeta["ref"])
    ib = list(cfg["rubin"]["bands"]).index("i")
    x, w = Z["flux128"][keep].astype(np.float64), Z["w128"][keep].astype(np.float64)
    c = Z["psf128"][keep] if Z["psf128"].size else None
    scale = jnp.asarray(sr, jnp.float32)
    djc = jax.jit(lambda mu, c_: dec(mu, cond=c_) * scale)
    valid = w > 0
    npix = np.maximum(valid.sum((1, 2, 3)), 1)
    n_ = x.shape[1]
    cc = (n_ - 1) / 2.0
    rr, cl = np.indices((n_, n_))
    ap = (rr - cc) ** 2 + (cl - cc) ** 2 <= 6.0 ** 2
    obs_flux = (x[..., ib] * ap).sum((1, 2))
    psfs = [P["kernel"][i] for i in keep]
    vi = inp["valid"][keep].astype(bool)
    eo = fl.finite_e(np.array([fl.regauss(inp["img_obs"][keep[i]], vi[i], psfs[i])[:2] for i in range(B)]))   # (keep: rows)
    t0 = time.time()
    meas, imgs = {}, {}
    for name, mu in configs.items():
        D = np.concatenate([np.asarray(djc(jnp.asarray(mu[s:s + chunk], jnp.float32),
                                           None if c is None else jnp.asarray(c[s:s + chunk])))
                            for s in range(0, B, chunk)]).astype(np.float64)
        imgs[name] = D.astype(np.float32)
        a = (w * D * x).sum((1, 2)) / np.maximum((w * D * D).sum((1, 2)), 1e-300)      # (B, bands)
        q = {}
        for st_, Dm in (("raw", D), ("refit", D * a[:, None, None, :])):
            r2 = (w * (x - Dm) ** 2)
            q[st_] = dict(nll=0.5 * r2.sum((1, 2, 3)), chi2=r2.sum((1, 2, 3)) / npix,
                          flux=(Dm[..., ib] * ap).sum((1, 2)) / obs_flux - 1,
                          e=fl.finite_e(np.array([fl.regauss(Dm[i, ..., ib].astype(np.float32), vi[i], psfs[i])[:2]
                                                  for i in range(B)])))
        q["a"] = a
        meas[name] = q
    note(f"{len(configs)} x {B} reconstructions decoded and refitted ({time.time() - t0:.0f} s)")
    np.savez_compressed(out / "amp_refit_images.npz", rows=keep, **imgs)
    e_dev = max(float(np.nanmax(np.abs(meas[k_]["raw"]["e"] - meas[k_]["refit"]["e"]))) for k_ in configs)
    snr = L["snr_i"][keep]
    rng = np.random.default_rng(seed)
    bands = list(cfg["rubin"]["bands"])
    res = dict(run=lmeta["ref"], n=int(B), shape_invariance_max_abs=e_dev, bands=bands, groups={})
    for g, m in (("100-200", snr < 200), (">=200", snr >= 200), ("all", np.ones(B, bool))):
        gi = np.flatnonzero(m)
        if len(gi) < 2:
            continue
        idx = rng.integers(0, len(gi), (boot, len(gi)))
        gap = meas["mu_enc"]["raw"]["nll"][gi] - meas["mu_opt"]["raw"]["nll"][gi]
        r = dict(n=int(len(gi)), configs={})
        for name in configs:
            s = {}
            for st_ in ("raw", "refit"):
                q = meas[name][st_]
                gain = meas["mu_enc"]["raw"]["nll"][gi] - q["nll"][gi]
                s[st_] = dict(likelihood_gap_recovered=civ(gain.sum() / gap.sum(), gain[idx].sum(1) / gap[idx].sum(1)),
                              chi2_median=float(np.median(q["chi2"][gi])),
                              flux_abs_median=civ(np.nanmedian(np.abs(q["flux"][gi])),
                                                  np.nanmedian(np.abs(q["flux"][gi][idx]), 1)))
                for j, comp in enumerate(("e1", "e2")):
                    xx, yy = eo[gi, j], q["e"][gi, j]
                    ok = np.isfinite(xx) & np.isfinite(yy)
                    rho = r2_rho(xx, yy)[1]
                    pt, _ = fl.mc_boot(xx[ok], yy[ok], rng.integers(0, ok.sum(), (2, ok.sum())))
                    s[st_][f"rho2_{comp}"], s[st_][f"m_{comp}"], s[st_][f"c_{comp}"] = rho, float(pt[0]), float(pt[1])
            a = meas[name]["a"][gi]
            s["a_median"] = np.median(a, 0).tolist()
            s["a_p16"] = np.percentile(a, 16, 0).tolist()
            s["a_p84"] = np.percentile(a, 84, 0).tolist()
            r["configs"][name] = s
        res["groups"][g] = r
    (out / "amp_refit.json").write_text(json.dumps(clean(res), indent=1))
    print_amp_refit(res)
    fl.to_wandb("amplitude refit", {}, tables={"amp_refit/table": (
        ["snr", "config", "state", "lik_gap_recovered", "chi2", "flux_abs", "rho2_e1", "rho2_e2", "m1", "m2", "c1", "c2"],
        [[g, nm, st_, s[st_]["likelihood_gap_recovered"]["value"], s[st_]["chi2_median"],
          s[st_]["flux_abs_median"]["value"], s[st_]["rho2_e1"], s[st_]["rho2_e2"], s[st_]["m_e1"], s[st_]["m_e2"],
          s[st_]["c_e1"], s[st_]["c_e2"]]
         for g, r in res["groups"].items() for nm, s in r["configs"].items() for st_ in ("raw", "refit")])})
    note(f"written to {out}")
    return res


def print_amp_refit(res):
    print(f"\nAmplitude refit a* = D^T W x / D^T W D per band (D(mu) only, no draws): {res['run']}, {res['n']} galaxies; "
          f"shapes invariant to the refit within {res['shape_invariance_max_abs']:.1e}")
    for g, r in res["groups"].items():
        print(f"\n  S/N_i {g} (n = {r['n']}); fraction of the raw likelihood gap NLL(mu_enc) - NLL(mu_opt) recovered")
        print(f"  {'config':>11s} {'state':>6s} {'lik. gap recovered':>24s} {'chi2':>7s} {'|flux|':>7s} "
              f"{'rho2 e1':>8s} {'rho2 e2':>8s} {'m1':>7s} {'m2':>7s} {'c2':>8s}   a* median per band (16-84 %)")
        for nm, s in r["configs"].items():
            for st_ in ("raw", "refit"):
                q = s[st_]
                lg = q["likelihood_gap_recovered"]
                extra = "" if st_ == "raw" else "   " + " ".join(
                    f"{b}:{m:.3f}({lo:.2f}-{hi:.2f})" for b, m, lo, hi in zip(res["bands"], s["a_median"],
                                                                            s["a_p16"], s["a_p84"]))
                print(f"  {nm:>11s} {st_:>6s} {lg['value']:+.3f} [{lg['ci'][0]:+.2f},{lg['ci'][1]:+.2f}] "
                      f"{q['chi2_median']:7.3f} {q['flux_abs_median']['value']:7.4f} {q['rho2_e1']:8.3f} "
                      f"{q['rho2_e2']:8.3f} {q['m_e1']:+7.3f} {q['m_e2']:+7.3f} {q['c_e2']:+8.4f}{extra}")


def print_stiff_split(res):
    print(f"\nOptimal correction split on the {res['k']} common stiff directions ({res['subspace_from']}): "
          f"{res['run']}, {res['n']} galaxies not used to build the subspace; logvar = the encoder's everywhere; "
          f"median share of |dmu|^2 in the stiff part {res['share_of_dmu_in_stiff']:.3f}")
    for g, r in res["groups"].items():
        print(f"\n  S/N_i {g} (n = {r['n']}); stiff + complement gains / full gain "
              f"{r['sum_of_parts_over_full']['value']:.3f} [{r['sum_of_parts_over_full']['ci'][0]:.3f}, "
              f"{r['sum_of_parts_over_full']['ci'][1]:.3f}]")
        print(f"  {'config':>11s} {'gap recovered':>22s} {'rho2 e1 (- enc)':>24s} {'rho2 e2 (- enc)':>24s} "
              f"{'m1':>7s} {'m2':>7s} {'c1':>8s} {'c2':>8s} {'|flux|':>7s} {'|size|':>7s} {'cen px':>7s}")
        for name, s in r["configs"].items():
            gr = s["gap_recovered"]

            def rho(comp):
                a, b_ = s[f"rho2_{comp}"]["value"], s[f"rho2_{comp}_minus_enc"]
                return f"{a:.3f} ({b_['value']:+.3f} [{b_['ci'][0]:+.3f},{b_['ci'][1]:+.3f}])"
            print(f"  {name:>11s} {gr['value']:+.3f} [{gr['ci'][0]:+.2f},{gr['ci'][1]:+.2f}] {rho('e1'):>24s} "
                  f"{rho('e2'):>24s} {s['m_e1']['value']:+.3f} {s['m_e2']['value']:+.3f} {s['c_e1']['value']:+.4f} "
                  f"{s['c_e2']['value']:+.4f} {s['flux_abs_median']['value']:7.4f} {s['size_abs_median']['value']:7.4f} "
                  f"{s['centroid_px_median']['value']:7.3f}")


def plot_stiff_split(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import flat8_limits as fl
    names = ("mu_enc", "stiff", "complement", "mu_opt")
    col = dict(mu_enc=fl.SOFT, stiff=fl.ORIGINAL_COLOR, complement=fl.NEW_COLOR, mu_opt="#00b894")
    panels = (("gap_recovered", "fraction of the gap (μ only)"), ("rho2_e1", "ρ² e1"), ("rho2_e2", "ρ² e2"),
              ("m_e2", "m2"), ("flux_abs_median", "median |flux error|"), ("centroid_px_median", "median centroid offset (px)"))
    fig, ax = plt.subplots(2, 3, figsize=(19, 9.5))
    groups = list(res["groups"])
    for a, (key, title) in zip(ax.ravel(), panels):
        for gi_, g in enumerate(groups):
            for j, nm in enumerate(names):
                fl.errbar(a, gi_ + (j - 1.5) * 0.18, res["groups"][g]["configs"][nm][key], col[nm], "o",
                          label=nm if gi_ == 0 else None)
        a.set_xticks(range(len(groups)))
        a.set_xticklabels([f"S/N {g}" for g in groups])
        if key in ("gap_recovered", "m_e2"):
            a.axhline(0, color=fl.INK, lw=0.8)
        a.legend(fontsize=7, frameon=False)
        fl.style(a, title)
    fig.suptitle(f"Optimal correction on the {res['k']} common stiff directions vs the other {32 - res['k']} — "
                 f"{res['n']} galaxies, logvar of the encoder, true PSF; 95 % paired bootstrap", fontsize=12.5,
                 color=fl.INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def print_subspace(res):
    print(f"\nStiff subspaces (top {res['k']} eigenvectors of G, d = {res['d']}, {res['n']} galaxies); random overlap "
          f"{res['random_overlap']:.3f}")
    for tag, t in res["tags"].items():
        print(f"\n  G at mu_{tag}: mean-projector spectrum (top 8) "
              + ", ".join(f"{v:.2f}" for v in t["mean_projector_spectrum"][:8])
              + f"; overlap between the two S/N groups (median) {t['overlap_between_groups_median']}")
        print(f"  {'S/N_i':>8s} {'n':>3s} {'overlap med / min':>18s} {'curvature common / own':>24s} "
              f"{'G-weighted error common / own':>30s}   (medians, leave-one-out)")
        for g, s in t["groups"].items():
            ov = "n/a" if s["overlap_median"] is None else f"{s['overlap_median']:.3f} / {s['overlap_min']:.3f}"
            print(f"  {g:>8s} {s['n']:3d} {ov:>18s} {s['curv_common_median']:>11.3f} / {s['curv_own_median']:.3f} "
                  f"{s['err_common_median']:>16.3f} / {s['err_own_median']:.3f}")


def plot_subspace(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import flat8_limits as fl
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.8))
    order = np.argsort(res["snr"])
    for a, tag in zip(ax[:2], ("enc", "opt")):
        O = np.asarray(res["tags"][tag]["overlap"])[np.ix_(order, order)]
        im = a.imshow(O, vmin=0, vmax=1, cmap="Blues")
        a.set_xticks(range(res["n"]))
        a.set_yticks(range(res["n"]))
        lab = [f"{res['snr'][i]:.0f}" for i in order]
        a.set_xticklabels(lab, fontsize=6, rotation=90)
        a.set_yticklabels(lab, fontsize=6)
        fig.colorbar(im, ax=a, fraction=0.046)
        fl.style(a, f"Overlap of the top-{res['k']} stiff subspaces, G at μ_{tag} (axes: S/N_i; random "
                    f"{res['random_overlap']:.2f})")
        a.grid(False)
    a = ax[2]
    for tag, color in (("enc", fl.ORIGINAL_COLOR), ("opt", fl.NEW_COLOR)):
        a.plot(np.arange(1, res["d"] + 1), res["tags"][tag]["mean_projector_spectrum"], marker="o", color=color,
               lw=2, ms=4, label=f"G at μ_{tag}")
    a.axhline(res["random_overlap"], color=fl.SOFT, ls=":", label="no common subspace (k / d)")
    a.axhline(1, color=fl.INK, lw=0.8)
    a.legend(fontsize=8, frameon=False)
    fl.style(a, "Spectrum of the mean projector (1 = a direction in every galaxy's stiff subspace)", "rank",
             "eigenvalue")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def print_geometry(res):
    print(f"\nLocal geometry of the latent (Gauss-Newton G = J^T W J + I; a local approximation of the curvature): "
          f"{res['run']}, {res['n']} galaxies (8 per S/N_i group, at random); stored ELBO check "
          f"{res['stored_elbo_check']:.2e}")
    for g, s in res["summary"].items():
        print(f"\n  S/N_i {g} (n = {s['n']}), medians")
        for tag, name in (("enc", "at mu_enc"), ("opt", "at mu_opt")):
            print(f"    {name}: condition number {s[f'cond_{tag}_median']:.3g} (after diagonal scaling "
                  f"{s[f'cond_diag_scaled_{tag}_median']:.3g}); share of the G-weighted error in the top 1 / 3 / 5 "
                  f"eigendirections {s[f'G_err_share_top1_{tag}_median']:.2f} / {s[f'G_err_share_top3_{tag}_median']:.2f}"
                  f" / {s[f'G_err_share_top5_{tag}_median']:.2f}; plain squared error in the top 5 "
                  f"{s[f'plain_err_share_top5_{tag}_median']:.2f}, in the 16 flattest "
                  f"{s[f'plain_err_share_bottom16_{tag}_median']:.2f}; quadratic model / measured gap "
                  f"{s[f'quad_gap_over_gap_{tag}_median']:.2f}")
        print(f"    cos(direction, mu_opt - mu_enc): gradient {s['cos_grad_vs_opt_median']:+.3f}, Gauss-Newton "
              f"{s['cos_gn_vs_opt_median']:+.3f}")
        for name in ("gradient", "gauss_newton"):
            print(f"    one {name} step, gap recovered (median [min, max]) for s = "
                  + ", ".join(f"{sc:g}: {m:+.3f} [{lo:+.2f}, {hi:+.2f}]" for sc, m, lo, hi in
                              zip(res["step_scales"], s[f"{name}_gap_recovered_median"],
                                  s[f"{name}_gap_recovered_min"], s[f"{name}_gap_recovered_max"])))


def plot_geometry(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import flat8_limits as fl
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    a = ax[0]
    for p in res["per_galaxy"]:
        color = fl.ORIGINAL_COLOR if p["snr"] < 200 else fl.NEW_COLOR
        a.semilogy(np.arange(1, len(p["enc"]["eig"]) + 1), p["enc"]["eig"], color=color, lw=1.2, alpha=0.7)
        a.semilogy(np.arange(1, len(p["opt"]["eig"]) + 1), p["opt"]["eig"], color=color, lw=1.0, ls=":", alpha=0.7)
    a.axhline(1, color=fl.INK, lw=0.8)
    fl.style(a, "Eigenvalues of G (solid: μ_enc, dotted: μ_opt; blue S/N 100–200, orange ≥ 200)", "rank", "eigenvalue")
    a = ax[1]
    for p in res["per_galaxy"]:
        color = fl.ORIGINAL_COLOR if p["snr"] < 200 else fl.NEW_COLOR
        a.plot(np.arange(1, len(p["enc"]["eig"]) + 1), np.cumsum(p["enc"]["err_share_G"]), color=color, lw=1.5, alpha=0.8)
        a.plot(np.arange(1, len(p["enc"]["eig"]) + 1), np.cumsum(p["enc"]["err_share_plain"]), color=color, lw=1.0, ls="--", alpha=0.6)
    fl.style(a, "Cumulative share of μ_enc − μ_opt on the eigendirections (solid: G-weighted, dashed: plain)",
             "eigendirections, stiffest first", "cumulative share")
    a = ax[2]
    s = res["summary"]["all"]
    xs = np.asarray(res["step_scales"])
    for name, color in (("gradient", fl.SOFT), ("gauss_newton", fl.ORIGINAL_COLOR)):
        a.plot(xs, s[f"{name}_gap_recovered_median"], marker="o", color=color, lw=2, label=f"{name} (median)")
        a.fill_between(xs, s[f"{name}_gap_recovered_min"], s[f"{name}_gap_recovered_max"], color=color, alpha=0.15)
    a.axhline(0, color=fl.INK, lw=0.8)
    a.axhline(1, color="#00b894", lw=1, ls=":")
    a.set_xscale("log")
    a.legend(fontsize=8, frameon=False)
    fl.style(a, "One step in μ at fixed logvar: gap recovered (band: min–max)", "step scale s", "fraction of the gap")
    fig.suptitle(f"Latent geometry of {res['run']} — {res['n']} galaxies; G = JᵀWJ + I (local approximation)",
                 fontsize=12.5, color=fl.INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(u) for k, u in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(u) for u in v]
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    return v


# ============================================================================= report
def print_tables(res):
    print(f"\nTest A: probes of {res['run']} (R^2 against the identity / rho^2), val = 500 val galaxies at S/N_i >= 80,"
          " eval = the 128 at S/N_i >= 100; references REGAUSS with the Gaussian PSF")
    print(f"{'layer':>10s} {'shape':>18s} {'dims':>7s} | {'e1 ridge val':>13s} {'e1 MLP val':>12s} {'e2 ridge val':>13s} "
          f"{'e2 MLP val':>12s} | {'e1 ridge 128':>13s} {'e2 ridge 128':>13s} | {'cx':>5s} {'cy':>5s} {'sigma':>6s}")
    for la in res["layers"]:
        a = res["A"][la]

        def f(k, s="val"):
            d = a[k]
            return f"{d[f'{s}_R2id']:+.2f}/{d[f'{s}_rho2']:.2f}"
        print(f"{la:>10s} {res['shapes'][la]:>18s} {res['dims'][la]:7d} | {f('ridge/e1_rg'):>13s} {f('mlp/e1_rg'):>12s} "
              f"{f('ridge/e2_rg'):>13s} {f('mlp/e2_rg'):>12s} | {f('ridge/e1_rg', 'eval'):>13s} "
              f"{f('ridge/e2_rg', 'eval'):>13s} | {a['ridge/cx']['val_rho2']:5.2f} {a['ridge/cy']['val_rho2']:5.2f} "
              f"{a['ridge/sigma']['val_rho2']:6.2f}")
    for k, v in res["A_refs"].items():
        print(f"  reference {k:14s} on the 128: R2id {v['R2id']:+.3f} [{v['R2id_ci'][0]:+.3f}, {v['R2id_ci'][1]:+.3f}],"
              f" rho2 {v['rho2']:.3f} [{v['rho2_ci'][0]:.3f}, {v['rho2_ci'][1]:.3f}]")
    print(f"  reference check: {res['A_reference_check']}")
    b = res["B"]
    print(f"\nTest B: predicted latent corrections applied to the 128 val galaxies (train: {res['B_train']}); stored "
          f"ELBO reproduced within {b['check_stored_elbo']}")
    for g in b["groups"]:
        print(f"\n  S/N_i {g}")
        print(f"  {'method':>18s} {'gap recovered':>24s} {'ELBO':>10s} {'R2id/rho2 e1':>14s} {'R2id/rho2 e2':>14s} "
              f"{'m1':>7s} {'m2':>7s} {'c1':>8s} {'c2':>8s} {'cen px':>7s} {'size':>7s} {'corr R2':>8s}")
        for k, mv in b["methods"].items():
            r = mv[g]
            gr = r["gap_recovered"]
            print(f"  {k:>18s} {gr['value']:+.3f} [{gr['ci'][0]:+.3f}, {gr['ci'][1]:+.3f}] {r['elbo']:10.1f} "
                  f"{r['R2id_e1']['value']:+.3f}/{r['rho2_e1']['value']:.3f} {r['R2id_e2']['value']:+.3f}/"
                  f"{r['rho2_e2']['value']:.3f} {r['m_e1']['value']:+.3f} {r['m_e2']['value']:+.3f} "
                  f"{r['c_e1']['value']:+.4f} {r['c_e2']['value']:+.4f} {r['centroid_median_px']:7.3f} "
                  f"{r['size_bias_median']:+.3f} {mv.get('correction_R2', float('nan')):+8.3f}")


def tables(res):
    rows = []
    for la in res["layers"]:
        for k, d in res["A"][la].items():
            rows.append([la, k, d["val_R2id"], d["val_rho2"], d["eval_R2id"], d["eval_rho2"]])
    rowsB = []
    for k, mv in res["B"]["methods"].items():
        for g in res["B"]["groups"]:
            r = mv[g]
            rowsB.append([k, g, r["gap_recovered"]["value"], r["elbo"], r["R2id_e1"]["value"], r["rho2_e1"]["value"],
                          r["R2id_e2"]["value"], r["rho2_e2"]["value"], r["m_e1"]["value"], r["m_e2"]["value"],
                          r["c_e1"]["value"], r["c_e2"]["value"]])
    return {"A/probes": (["layer", "probe/target", "val_R2id", "val_rho2", "eval128_R2id", "eval128_rho2"], rows),
            "B/corrections": (["method", "snr", "gap_recovered", "elbo", "R2id_e1", "rho2_e1", "R2id_e2", "rho2_e2",
                               "m1", "m2", "c1", "c2"], rowsB)}


def plot_A(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import flat8_limits as fl
    fig, ax = plt.subplots(2, 3, figsize=(20, 10))
    x = np.arange(len(res["layers"]))
    lab = [f"{la}\n{res['shapes'][la]}" for la in res["layers"]]
    for col, comp in enumerate(("e1", "e2")):
        for row, (ds, what) in enumerate((("val", "rho2"), ("eval", "rho2"))):
            a = ax[row, col]
            for pname, color, ls in (("ridge", fl.ORIGINAL_COLOR, "-"), ("mlp", fl.NEW_COLOR, "--")):
                for metric, mk, alpha in (("rho2", "o", 1.0), ("R2id", "s", 0.45)):
                    y = [res["A"][la][f"{pname}/{comp}_rg"][f"{ds}_{metric}"] for la in res["layers"]]
                    a.plot(x, y, ls=ls, marker=mk, color=color, alpha=alpha, lw=2, ms=6,
                           label=f"{pname} {('ρ²' if metric == 'rho2' else 'R²_id')}")
            if ds == "eval":
                for st_, color in (("encoder", fl.INK), ("optimised", "#00b894")):
                    v = res["A_refs"][f"{st_}/{comp}"]
                    a.axhline(v["rho2"], color=color, lw=1.5, ls=":", label=f"D(μ) {st_} ρ²")
                    a.axhspan(v["rho2_ci"][0], v["rho2_ci"][1], color=color, alpha=0.08)
            a.set_xticks(x)
            a.set_xticklabels(lab, fontsize=6.5, rotation=45, ha="right")
            a.set_ylim(-0.1, 1.02)
            a.legend(fontsize=7, frameon=False, ncol=2)
            fl.style(a, f"{comp}: probes {'on the 500 val galaxies (S/N ≥ 80)' if ds == 'val' else 'on the 128 (S/N ≥ 100) with D(μ) references'}")
    # before / after each stride 2 and the dilated convolution, rho2 of e1, e2 (ridge, val)
    a = ax[0, 2]
    pairs = (("input", "b1_pre"), ("b1_pre", "b1_post"), ("b2_pre", "b2_post"), ("b3_pre", "b3_post"),
             ("b3_post", "dil_post"), ("dil_post", "head_pre"), ("head_pre", "head_post"), ("head_post", "mu_logvar"))
    for k, comp in enumerate(("e1", "e2")):
        before = [res["A"][p][f"ridge/{comp}_rg"]["val_rho2"] for p, _ in pairs]
        after = [res["A"][q][f"ridge/{comp}_rg"]["val_rho2"] for _, q in pairs]
        xs = np.arange(len(pairs)) + (k - 0.5) * 0.36
        a.bar(xs - 0.08, before, width=0.16, color=fl.SOFT, label="before" if k == 0 else None)
        a.bar(xs + 0.08, after, width=0.16, color=fl.ORIGINAL_COLOR if comp == "e1" else fl.NEW_COLOR,
              label=f"after ({comp})")
    a.set_xticks(np.arange(len(pairs)))
    a.set_xticklabels([f"{p}→{q}" for p, q in pairs], fontsize=7, rotation=40, ha="right")
    a.legend(fontsize=7, frameon=False)
    fl.style(a, "ρ² of e1 (left) / e2 (right) before → after each operation (ridge, val)")
    a = ax[1, 2]
    for tg, color in (("cx", fl.INK), ("cy", fl.SOFT), ("sigma", fl.ORIGINAL_COLOR), ("log_flux_i", fl.NEW_COLOR)):
        a.plot(x, [res["A"][la][f"ridge/{tg}"]["val_rho2"] for la in res["layers"]], marker="o", color=color, lw=2,
               label=tg)
    a.set_xticks(x)
    a.set_xticklabels(res["layers"], fontsize=7, rotation=45, ha="right")
    a.set_ylim(-0.1, 1.02)
    a.legend(fontsize=8, frameon=False)
    fl.style(a, "Other targets, ridge ρ² on val")
    fig.suptitle(f"Test A — accessibility of the morphology in {res['run']} (frozen); ridge in the dual form on the "
                 "full features + PSF, MLP on ≤ 4 096 features + PSF", fontsize=12.5, color=fl.INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_B(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import flat8_limits as fl
    b = res["B"]
    meths = [m for m in b["methods"] if m not in ("optimised",)]
    fig, ax = plt.subplots(2, 3, figsize=(21, 10))
    x = np.arange(len(meths))
    colors = [fl.SOFT if not m.startswith(("ridge", "mlp")) else (fl.NEW_COLOR if m.startswith("mlp")
                                                                   else fl.ORIGINAL_COLOR) for m in meths]
    for a, (g, title) in zip((ax[0, 0], ax[1, 0]), (("all", "all 128"), ("100-200", "S/N 100–200"))):
        for i, m in enumerate(meths):
            fl.errbar(a, i, b["methods"][m][g]["gap_recovered"], colors[i], "o")
        if g == "100-200":
            for i, m in enumerate(meths):
                fl.errbar(a, i + 0.25, b["methods"][m][">=200"]["gap_recovered"], colors[i], "s", filled=False)
        a.axhline(0, color=fl.INK, lw=0.8)
        a.axhline(1, color="#00b894", lw=1.2, ls=":")
        a.set_xticks(x)
        a.set_xticklabels(meths, fontsize=7, rotation=50, ha="right")
        fl.style(a, f"Fraction of the gap recovered, {title}" + (" (○ S/N 100–200, □ ≥ 200)" if g == "100-200" else ""))
    for a, comp in ((ax[0, 1], "e1"), (ax[0, 2], "e2")):
        for i, m in enumerate(meths):
            fl.errbar(a, i, b["methods"][m]["all"][f"rho2_{comp}"], colors[i], "o")
            fl.errbar(a, i + 0.25, b["methods"][m]["all"][f"R2id_{comp}"], colors[i], "s", filled=False)
        v = b["methods"]["optimised"]["all"][f"rho2_{comp}"]
        a.axhline(v["value"], color="#00b894", lw=1.2, ls=":", label="optimised ρ²")
        a.set_xticks(x)
        a.set_xticklabels(meths, fontsize=7, rotation=50, ha="right")
        a.legend(fontsize=8, frameon=False)
        fl.style(a, f"{comp} of the decoded corrected posterior: ρ² (●), R²_id (○), true PSF")
    for a, nm in ((ax[1, 1], "m"), (ax[1, 2], "c")):
        for i, m in enumerate(meths):
            fl.errbar(a, i - 0.12, b["methods"][m]["all"][f"{nm}_e1"], colors[i], "o")
            fl.errbar(a, i + 0.12, b["methods"][m]["all"][f"{nm}_e2"], colors[i], "s", filled=False)
        a.axhline(b["methods"]["optimised"]["all"][f"{nm}_e2"]["value"], color="#00b894", lw=1.2, ls=":")
        a.axhline(0, color=fl.INK, lw=0.8)
        a.set_xticks(x)
        a.set_xticklabels(meths, fontsize=7, rotation=50, ha="right")
        fl.style(a, f"{nm}1 (●) and {nm}2 (○) after correction")
    fig.suptitle(f"Test B — latent corrections predicted from each layer of {res['run']}, applied to 128 val galaxies "
                 "(trained on 512 optimised train galaxies); 95 % paired bootstrap", fontsize=12.5, color=fl.INK,
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=("extract", "probe", "alpha_scan", "geometry", "subspace", "stiff_split",
                                         "amp_refit"))
    ap.add_argument("--probes-dir")
    ap.add_argument("--out")
    ap.add_argument("--max-gpu-s", type=float, default=300.0)
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config, [])
    if a.step == "extract":
        extract(cfg, a.probes_dir, max_gpu_s=a.max_gpu_s, out=a.out)
    elif a.step == "alpha_scan":
        alpha_scan(cfg, a.out)
    elif a.step == "geometry":
        geometry(cfg, a.out)
    elif a.step == "subspace":
        subspace(cfg, a.out)
    elif a.step == "stiff_split":
        stiff_split(cfg, a.out)
    elif a.step == "amp_refit":
        amp_refit(cfg, a.out)
    else:
        probe(cfg, a.out)


if __name__ == "__main__":
    main()
