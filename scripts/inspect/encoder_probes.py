# encoder_probes.py
# Anna Preto
# AstroDeep Project
# Where does the Rubin VAE encoder lose what its decoder could use? (2026-11-28, after the amortisation-gap
# diagnostics: per-galaxy optimised posteriors with frozen networks recovered most of the shape bias; training the
# encoder further, at lr 1e-4 or 1e-5, or with a latent residual block, recovered none of it.) A diagnostic only:
# no training of the VAE, no change of architecture, no per-galaxy optimisation.
#
# Two steps, so that the GPU is held for the forward and backward passes only:
#   extract (GPU, <= 5 min of GPU work, compilation included, counted from the end of the data reading): the original
#     beta = 1 Rubin VAE (dbl2_rubin_vae), both networks frozen, on n_train train and n_val val galaxies at
#     S/N_i >= min_snr (D1 selection, no augmentation). Activations after each of the four downsampling levels
#     (ConvBlock: conv 3x3, conv 3x3 stride 2), after the 1x1 convolution (with its PReLU), the 256-D embedding,
#     the posterior (mu; mu and log sigma^2), the normalised input as a reference; and, per galaxy, the gradients of
#     -ELBO (beta = 1, as in training) with respect to mu and log sigma^2 at the encoder's posterior, averaged over
#     `draws` fixed reparametrisation draws (no optimisation step). Written to <out>/features_{train,val}.npz.
#   probe (CPU): targets measured on the observed i band (REGAUSS e1, e2; HSM size sigma; log10 aperture flux;
#     Gaussian-weighted centroid x, y), and the gradients (their direction, unit vector, per component; log of their
#     norm). Every representation goes through the same pipeline: standardised on the train galaxies, PCA fitted on
#     the train galaxies to k components (k = 256 and k = 32, or fewer when the layer is smaller) after centring, one
#     scale per layer (unit mean variance of its kept components on train; no per-component whitening, which blows
#     up the faint components on val), the 18 standardised Rubin PSF scalars appended (the head and the decoder see
#     them too). Probes of
#     the same capacity for every layer: ridge regression (regularisation chosen by 5-fold CV on train) and a
#     one-hidden-layer MLP (128 ReLU units, Adam, weight decay, early stopping on 15 % of train). R^2 on the val
#     galaxies only (never seen by the PCA, the scaling or the probes). Plots of R^2 per layer.
#
# Reading the results (and not more):
# - Information can only decrease along the encoder (data processing); a probe's R^2 is a lower bound on what a layer
#   holds, for that probe, that k and these 2 000 galaxies. A lower R^2 at a later layer may be information made
#   harder to read (non-linear, spread over more components than k) rather than lost.
# - MLP >> ridge at a layer: present but non-linearly encoded. Both low where the input is high: possibly lost, or
#   beyond these probes. PCA truncation can itself drop the information (its retained variance is printed).
# - Gradient directions predictable from the embedding but not used by mu: the head / the optimisation could have
#   moved mu there (the amortised map), not a lack of information upstream.
# Usage:
#   python scripts/inspect/encoder_probes.py config/ml_jeanzay.yaml extract --out $SCRATCH/encoder_probes   (GPU)
#   python scripts/inspect/encoder_probes.py config/ml_jeanzay.yaml probe --out $SCRATCH/encoder_probes     (CPU)

import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LAYERS = ("input", "down1", "down2", "down3", "down4", "conv1x1", "embed", "mu", "mu_logvar")
SHAPE_TARGETS = ("e1_rg", "e2_rg", "sigma", "log_flux_i", "cx", "cy")


class OutOfTime(RuntimeError):
    pass


def note(msg):
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:        # (Windows)
        rss = float("nan")
    print(f"[{time.time() - T0:6.1f} s, peak {rss:5.1f} GB] {msg}", flush=True)


def pick_rows(meta, keep, split, min_snr, n, seed):
    snr = meta["snr_i"].to_numpy(float)
    rows = np.flatnonzero((meta["split"] == split).to_numpy() & np.asarray(keep, bool) & (snr >= min_snr))
    if not len(rows):
        raise RuntimeError(f"no {split} galaxy at S/N_i >= {min_snr}")
    return np.sort(np.random.default_rng(seed).choice(rows, min(int(n), len(rows)), replace=False))


# ----------------------------------------------------------------------------- extract (GPU)
def extract(cfg, out, run="dbl2_rubin_vae", n_train=2000, n_val=500, min_snr=80.0, draws=8, chunk=125, seed=0,
            max_gpu_s=300):
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.layers import normalise_input, with_cond
    from latent_refine_test import load_rubin_vae

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    enc, dec, sr = load_rubin_vae(cfg, run)
    emb = enc.embed
    if emb.drop is not None or getattr(enc, "res", None) is not None:
        raise RuntimeError("expected the original Rubin VAE encoder (no dropout, no residual block)")
    note(f"Rubin VAE {run} loaded (frozen)")
    psf_cols = [f"psf_{q}_i" for q in ("sigma", "e1", "e2")]
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"] + psf_cols))
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    keep, _ = data.d1_keep(cfg, st.meta)
    rows = dict(train=pick_rows(st.meta, keep, "train", min_snr, n_train, seed),
                val=pick_rows(st.meta, keep, "val", min_snr, n_val, seed + 1))
    xs = {sp: data.D1Batches(cfg, sp, len(r), False, indices=r, fields=("rubin",), meta_columns=cols)[0][0]
          for sp, r in rows.items()}
    note(f"{len(rows['train'])} train and {len(rows['val'])} val galaxies at S/N_i >= {min_snr:g} read")

    scale = jnp.asarray(sr, jnp.float32)

    def decode(z, cond):        # z (B, K, d) -> (B, K, n, n, C)
        B, K, d = z.shape
        cc = None if cond is None else jnp.repeat(cond[:, None], K, 1).reshape(B * K, -1)
        img = dec(z.reshape(B * K, d), cond=cc) * scale
        return img.reshape(B, K, *img.shape[1:])

    def neg_elbo(mu, lv, eps, flux, w, cond):   # sum over the batch of the per-galaxy -ELBO (beta = 1)
        z = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps
        nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - decode(z, cond)) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return jnp.sum(nll + kl), (nll, kl)

    grad = jax.jit(jax.grad(neg_elbo, argnums=(0, 1), has_aux=True))
    key = jax.random.PRNGKey(seed)
    t_gpu = time.time()
    note("GPU budget starts")
    for sp, x in xs.items():
        n = len(rows[sp])
        acts = {k: [] for k in LAYERS}
        g_mu, g_lv, nlls, kls, max_dev = [], [], [], [], 0.0
        for s in range(0, n, chunk):
            r_in = jnp.asarray(x["r_in"][s:s + chunk])
            cond = None if x.get("r_psf") is None else jnp.asarray(x["r_psf"][s:s + chunk])
            h = normalise_input(r_in)
            acts["input"].append(h)
            for i, b in enumerate(emb.blocks):
                h = b(h)
                acts[f"down{i + 1}"].append(h)
            h = emb.sq_act(emb.squeeze(h))
            acts["conv1x1"].append(h)
            h = emb.act(emb.dense(emb.flat(h)))
            acts["embed"].append(h)
            mu, lv = enc.head(with_cond(h, cond))
            mu_ref, _ = enc(r_in, cond=cond)              # the encoder as a whole: the same posterior
            max_dev = max(max_dev, float(jnp.max(jnp.abs(mu - mu_ref))))
            acts["mu"].append(mu)
            acts["mu_logvar"].append(jnp.concatenate([mu, lv], -1))
            eps = jax.random.normal(jax.random.fold_in(key, s), (len(mu), int(draws), mu.shape[1]))
            (gm, gl), (nll, kl) = grad(mu, lv, eps, jnp.asarray(x["r_flux"][s:s + chunk]),
                                       jnp.asarray(x["r_w"][s:s + chunk]), cond)
            g_mu.append(np.asarray(gm))
            g_lv.append(np.asarray(gl))
            nlls.append(np.asarray(nll))
            kls.append(np.asarray(kl))
            if time.time() - t_gpu > max_gpu_s:
                raise OutOfTime(f"GPU work {time.time() - t_gpu:.0f} s > {max_gpu_s} s ({sp}, galaxy {s})")
        if max_dev > 1e-3:
            raise RuntimeError(f"layer-by-layer forward differs from the encoder: max |d mu| = {max_dev:.3g}")
        meta = st.meta.iloc[rows[sp]]
        arrays = {f"act_{k}": np.concatenate([np.asarray(a, np.float32).reshape(len(a), -1) for a in v])
                  for k, v in acts.items()}
        arrays.update(g_mu=np.concatenate(g_mu), g_lv=np.concatenate(g_lv), nll=np.concatenate(nlls),
                      kl=np.concatenate(kls), rows=rows[sp], snr_i=meta["snr_i"].to_numpy(float),
                      flux=np.asarray(x["r_flux"], np.float32), valid=np.asarray(x["r_w"]) > 0,
                      psf=np.zeros((n, 0), np.float32) if x.get("r_psf") is None
                      else np.asarray(x["r_psf"], np.float32),
                      **{c: meta[c].to_numpy(float) for c in psf_cols})
        np.savez(out / f"features_{sp}.npz", **arrays)
        note(f"{sp}: activations and gradients of {n} galaxies written ({max_dev:.1e} max deviation from the "
             f"encoder); dims " + ", ".join(f"{k} {arrays['act_' + k].shape[1]}" for k in LAYERS))
    gpu_s = time.time() - t_gpu
    (out / "extract.json").write_text(json.dumps(dict(run=run, n_train=int(len(rows["train"])),
                                                      n_val=int(len(rows["val"])), min_snr=min_snr, draws=draws,
                                                      gpu_s=round(gpu_s, 1)), indent=2))
    note(f"extract done: {gpu_s:.0f} s of GPU work (with the writing)")


# ----------------------------------------------------------------------------- targets
def centroid(img, valid, sigma0=2.0, iters=5):
    # Gaussian-weighted centroid of each image (offset from the stamp centre, pixels), iterated from the centre.
    N, n = img.shape[:2]
    c0 = (n - 1) / 2.0
    yy, xx = np.indices((n, n), dtype=float)
    cx, cy = np.full(N, c0), np.full(N, c0)
    f = np.where(valid, img, 0.0)
    for _ in range(iters):
        w = np.exp(-((xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2) / (2 * sigma0 ** 2))
        fw = np.clip(f, 0, None) * w
        s = fw.sum((1, 2))
        ok = s > 0
        cx = np.where(ok, (fw * xx[None]).sum((1, 2)) / np.where(ok, s, 1), cx)
        cy = np.where(ok, (fw * yy[None]).sum((1, 2)) / np.where(ok, s, 1), cy)
    return cx - c0, cy - c0


def targets(cfg, z):
    import pandas as pd

    from dp2_cutouts.deblend import evaluate
    meta = pd.DataFrame({c: z[c] for c in ("psf_sigma_i", "psf_e1_i", "psf_e2_i")})
    m = evaluate.measure_rubin(z["flux"], z["valid"], meta, cfg, "o", 6.0)
    ib = list(cfg["rubin"]["bands"]).index("i")
    cx, cy = centroid(z["flux"][..., ib], z["valid"][..., ib])
    ok = m["o_ok"].to_numpy(bool)
    sig = np.where(ok, m["o_sigma"].to_numpy(float), np.nan)
    fi = m["o_flux_i"].to_numpy(float)
    t = dict(e1_rg=evaluate.valid_e(m["o_e1_rg"]), e2_rg=evaluate.valid_e(m["o_e2_rg"]), sigma=sig,
             log_flux_i=np.where(fi > 0, np.log10(np.clip(fi, 1e-30, None)), np.nan), cx=cx, cy=cy)
    shape = np.stack([np.asarray(t[k], float) for k in SHAPE_TARGETS], 1)
    gm, gl = z["g_mu"].astype(float), z["g_lv"].astype(float)
    nm, nl = np.linalg.norm(gm, axis=1), np.linalg.norm(gl, axis=1)
    grad = np.concatenate([gm / np.maximum(nm, 1e-30)[:, None], gl / np.maximum(nl, 1e-30)[:, None],
                           np.log10(np.maximum(nm, 1e-30))[:, None], np.log10(np.maximum(nl, 1e-30))[:, None]], 1)
    return shape, grad


# ----------------------------------------------------------------------------- probes (CPU)
def features(xtr, xva, k, ptr, pva):
    # Centre on train, PCA on train (k components), then one scale per layer (unit mean variance of the kept
    # components on train: every layer reaches the probes at the same overall scale, the relative variances of its
    # components kept; whitening each component would blow up the faint ones on val), append the PSF scalars.
    mu = xtr.mean(0)
    a, b = xtr - mu, xva - mu
    k = int(min(k, a.shape[1], a.shape[0] - 1))
    if k < a.shape[1]:
        _, s, vt = np.linalg.svd(a, full_matrices=False)
        retained = float((s[:k] ** 2).sum() / max((s ** 2).sum(), 1e-300))
        a, b = a @ vt[:k].T, b @ vt[:k].T
    else:
        retained = 1.0
    sc = float(np.sqrt(np.mean(a ** 2)))
    sc = sc if sc > 0 else 1.0
    return np.concatenate([a / sc, ptr], 1), np.concatenate([b / sc, pva], 1), k, retained


def r2(y, p):
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    ss = ((y[ok] - y[ok].mean()) ** 2).sum()
    return float(1 - ((y[ok] - p[ok]) ** 2).sum() / ss) if ss > 0 else float("nan")


def ridge(xtr, ytr, xva, alphas=(1e-2, 1e-1, 1, 10, 100, 1e3, 1e4), folds=5, seed=0):
    # Per target: alpha by k-fold CV R^2 on train (closed form through the SVD), refit on all train -> val predictions.
    # The targets measured on every galaxy share their SVDs; a target with failed measurements is fitted alone on
    # the galaxies where it exists.
    out = np.full((len(xva), ytr.shape[1]), np.nan)
    fold_all = np.random.default_rng(seed).permutation(len(xtr)) % folds
    full = np.all(np.isfinite(ytr), 0)
    for cols in [np.flatnonzero(full)] + [np.array([j]) for j in np.flatnonzero(~full)]:
        if not len(cols):
            continue
        ok = np.all(np.isfinite(ytr[:, cols]), 1)
        X, Y, fold = xtr[ok], ytr[ok][:, cols], fold_all[ok]
        if len(Y) < 10:
            continue
        scores = np.zeros((len(alphas), len(cols)))
        for f in range(folds):
            tr, te = fold != f, fold == f
            if te.sum() < 2:
                continue
            xm, ym = X[tr].mean(0), Y[tr].mean(0)
            u, s, vt = np.linalg.svd(X[tr] - xm, full_matrices=False)
            uy = u.T @ (Y[tr] - ym)
            for i, al in enumerate(alphas):
                P = (X[te] - xm) @ (vt.T @ ((s / (s ** 2 + al))[:, None] * uy)) + ym
                scores[i] += [r2(Y[te][:, c], P[:, c]) for c in range(len(cols))]
        best = np.argmax(np.nan_to_num(scores, nan=-np.inf), 0)
        xm, ym = X.mean(0), Y.mean(0)
        u, s, vt = np.linalg.svd(X - xm, full_matrices=False)
        uy = u.T @ (Y - ym)
        for c, j in enumerate(cols):
            w = vt.T @ (s / (s ** 2 + alphas[best[c]]) * uy[:, c])
            out[:, j] = (xva - xm) @ w + ym[c]
    return out


def mlp(xtr, ytr, xva, hidden=128, lr=1e-3, wd=1e-4, epochs=400, batch=128, patience=40, seed=0):
    # One hidden layer (ReLU), multi-output, masked MSE on standardised targets (NaN = no measurement), Adam with
    # decoupled weight decay, early stopping on 15 % of train (best epoch kept) -> val predictions.
    import jax
    import jax.numpy as jnp
    rng = np.random.default_rng(seed)
    ym, ys = np.nanmean(ytr, 0), np.nanstd(ytr, 0)
    ys = np.where(ys > 0, ys, 1.0)
    y = (ytr - ym) / ys
    msk = np.isfinite(y)
    y = np.where(msk, y, 0.0)
    perm = rng.permutation(len(xtr))
    nv = max(1, int(0.15 * len(xtr)))
    iv, it = perm[:nv], perm[nv:]
    d, o = xtr.shape[1], y.shape[1]
    k1, _ = jax.random.split(jax.random.PRNGKey(seed))
    p = dict(w1=jax.random.normal(k1, (d, hidden)) * np.sqrt(2.0 / d), b1=jnp.zeros(hidden),
             w2=jnp.zeros((hidden, o)), b2=jnp.zeros(o))

    def fwd(p, x):
        return jax.nn.relu(x @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]

    def loss(p, x, yb, mb):
        return jnp.sum(mb * (fwd(p, x) - yb) ** 2) / jnp.maximum(jnp.sum(mb), 1.0)

    @jax.jit
    def step(p, m, v, t, x, yb, mb):
        g = jax.grad(loss)(p, x, yb, mb)
        m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = jax.tree_util.tree_map(lambda q, a, b: q - lr * ((a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t))
                                                                                  + 1e-8) + wd * q), p, m, v)
        return p, m, v

    vloss = jax.jit(loss)
    m = jax.tree_util.tree_map(jnp.zeros_like, p)
    v = jax.tree_util.tree_map(jnp.zeros_like, p)
    X, Y, M = jnp.asarray(xtr, jnp.float32), jnp.asarray(y, jnp.float32), jnp.asarray(msk, jnp.float32)
    best, best_p, wait, t = np.inf, p, 0, 0
    for ep in range(epochs):
        order = rng.permutation(it)
        for s in range(0, len(order), batch):
            b = order[s:s + batch]
            t += 1
            p, m, v = step(p, m, v, t, X[b], Y[b], M[b])
        lv_ = float(vloss(p, X[iv], Y[iv], M[iv]))
        if lv_ < best - 1e-6:
            best, best_p, wait = lv_, p, 0
        else:
            wait += 1
            if wait >= patience:
                break
    return np.asarray(fwd(best_p, jnp.asarray(xva, jnp.float32))) * ys + ym


def probe(cfg, out, ks=(256, 32), mlp_kw=None, seed=0):
    out = Path(out)
    ztr, zva = (dict(np.load(out / f"features_{sp}.npz")) for sp in ("train", "val"))
    note(f"features read: {len(ztr['rows'])} train, {len(zva['rows'])} val galaxies")
    sh_tr, gr_tr = targets(cfg, ztr)
    sh_va, gr_va = targets(cfg, zva)
    d = ztr["g_mu"].shape[1]
    note("targets measured (REGAUSS / HSM / centroid on the observed i band, gradient directions and norms); "
         "measured fractions on val: " + ", ".join(f"{k} {np.isfinite(sh_va[:, j]).mean():.2f}"
                                                   for j, k in enumerate(SHAPE_TARGETS)))
    res = dict(n_train=int(len(ztr["rows"])), n_val=int(len(zva["rows"])), layers=list(LAYERS), ks=list(ks),
               dims={}, retained={}, shape={}, grad={})
    for layer in LAYERS:
        xtr, xva = ztr[f"act_{layer}"].astype(np.float64), zva[f"act_{layer}"].astype(np.float64)
        res["dims"][layer] = int(xtr.shape[1])
        for k in ks:
            ftr, fva, kk, ret = features(xtr, xva, k, ztr["psf"], zva["psf"])
            tag = f"{layer}|k{k}"
            res["retained"][tag] = dict(k=kk, variance=ret)
            for name, ytr, yva, store in (("shape", sh_tr, sh_va, res["shape"]), ("grad", gr_tr, gr_va, res["grad"])):
                pl = ridge(ftr, ytr, fva, seed=seed)
                pm = mlp(ftr, ytr, fva, seed=seed, **(mlp_kw or {}))
                store[tag] = dict(linear=[r2(yva[:, j], pl[:, j]) for j in range(ytr.shape[1])],
                                  mlp=[r2(yva[:, j], pm[:, j]) for j in range(ytr.shape[1])])
        note(f"{layer} ({xtr.shape[1]} dims) probed")
    res["summary"] = summarise(res, d)
    (out / "probes.json").write_text(json.dumps(res, indent=1))
    plot(res, out / "probes_r2.png")
    note(f"probes done: {out / 'probes.json'}, {out / 'probes_r2.png'}")
    return res


def summarise(res, d):
    # R^2 per layer, k, probe: the six shape targets; for the gradients the mean over the components of the
    # direction of d(-ELBO)/d mu and of d(-ELBO)/d log sigma^2, and the log norms.
    out = {}
    for tag, s in res["shape"].items():
        g = res["grad"][tag]
        row = {}
        for probe_ in ("linear", "mlp"):
            r = dict(zip(SHAPE_TARGETS, s[probe_]))
            gg = np.asarray(g[probe_], float)
            r.update(grad_mu_dir=float(np.nanmean(gg[:d])), grad_lv_dir=float(np.nanmean(gg[d:2 * d])),
                     grad_mu_lognorm=float(gg[2 * d]), grad_lv_lognorm=float(gg[2 * d + 1]))
            row[probe_] = r
        out[tag] = row
    return out


COLUMNS = SHAPE_TARGETS + ("grad_mu_dir", "grad_lv_dir", "grad_mu_lognorm", "grad_lv_lognorm")


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(20, 7.5), sharex=True)
    x = np.arange(len(LAYERS))
    styles = {("linear", 256): ("C0", "-"), ("mlp", 256): ("C1", "-"), ("linear", 32): ("C0", "--"),
              ("mlp", 32): ("C1", "--")}
    for ax, col in zip(axes.ravel(), COLUMNS):
        for (probe_, k), (c, ls) in styles.items():
            if k not in res["ks"]:
                continue
            y = [res["summary"][f"{la}|k{k}"][probe_][col] for la in LAYERS]
            ax.plot(x, y, color=c, ls=ls, marker="o", ms=3, label=f"{probe_}, PCA {k}")
        ax.set_title(col)
        ax.set_ylim(-0.1, 1.02)
        ax.axhline(0, color="0.7", lw=0.8)
        ax.grid(alpha=0.3)
        ax.set_xticks(x, LAYERS, rotation=60, fontsize=8)
    axes[0, 0].set_ylabel("R² (val)")
    axes[1, 0].set_ylabel("R² (val)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Rubin VAE encoder probes: {res['n_train']} train / {res['n_val']} val galaxies at S/N_i >= 80 "
                 "(PCA on train, + 18 PSF scalars; dashed: 32 components)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def print_table(res):
    for k in res["ks"]:
        print(f"\nR^2 on val, PCA {k} (+ PSF), linear / MLP; variance kept by the PCA in brackets")
        print(f"{'layer':>10s} {'dims':>6s} {'kept':>5s} " + " ".join(f"{c[:13]:>13s}" for c in COLUMNS))
        for la in LAYERS:
            tag = f"{la}|k{k}"
            s = res["summary"][tag]
            cells = " ".join(f"{s['linear'][c]:+5.2f}/{s['mlp'][c]:+5.2f}".rjust(13) for c in COLUMNS)
            print(f"{la:>10s} {res['dims'][la]:6d} {res['retained'][tag]['variance']:5.2f} {cells}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=("extract", "probe"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="dbl2_rubin_vae")
    ap.add_argument("--max-gpu-seconds", type=float, default=300)
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config, [])
    if a.step == "extract":
        try:
            extract(cfg, a.out, run=a.run, max_gpu_s=a.max_gpu_seconds)
        except OutOfTime as e:
            print(f"ABANDON: GPU budget reached ({e}); nothing to probe")
            sys.exit(3)
    else:
        print_table(probe(cfg, a.out))


if __name__ == "__main__":
    main()
