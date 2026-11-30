# posterior_refine.py
# Anna Preto
# AstroDeep Project
# Refinement of the teachers' posteriors (dbl3, 2026-11-29; Anna's spec "Étape intermédiaire — Raffinement des
# postérieures K1 / C1"): how much a FEW local optimisation steps of the variational parameters, decoders frozen,
# beta = 1, improve the amortised posteriors of K1 (VIS likelihood) and C1 (Rubin + VIS likelihoods jointly), at
# what cost per galaxy. A study only: no cache is written (the cache is decided afterwards).
#   1. Tuning on the TRAIN split (n_train galaxies): Adam from the amortised (mu, log var), one trajectory per galaxy,
#      `draws` reparametrisation draws per step (fresh each step, fixed seed), learning rates --lrs; two variants: mu
#      alone (log var kept at the encoder's) and mu + log var. ELBO gain over the amortised posterior after 1, 3, 5,
#      10 steps (on `eval_draws` fixed draws); per variant the learning rate of the best median gain at 5 steps.
#   2. Validation (n_val galaxies: the val galaxies of true_psf_regauss.py with full Rubin PSF models, plus random
#      val galaxies of the D1 selection): the amortised posterior and each variant after 1, 3, 5, 10 steps at its
#      tuned learning rate. ELBO, NLL, KL (median over galaxies, eval_draws fixed draws); the images decoded at mu:
#      Rubin (C1): i-band moments and REGAUSS with the catalogue Gaussian PSF (as check_vaes) by S/N_i, REGAUSS with
#      the full PSF models on the true-PSF galaxies, aperture flux per band, size, centroid; VIS (K1, C1): moments
#      and REGAUSS with the Gaussian VIS PSF of the config (an approximation of the VIS PSF: shapes relative to the
#      observation measured the same way), aperture flux, size, centroid. R^2_id, rho^2, m, c (e_rec = (1 + m) e_obs
#      + c) per S/N_i bin, and the change of m against the amortised posterior with a paired bootstrap (95 %).
#   3. Cost: GPU time per galaxy and per step (compiled, batch `chunk`), the encoder's for reference; cache estimate
#      per D4 transformation: rows of D1 (K1, C1) and D2 (K1), 2 d float32 per galaxy and transformation, GPU hours
#      for 1 / 3 / 5 / 10 steps (data loading not counted). The latent is not assumed invariant to the D4 group.
# Printed tables (read from the log), <deblend>/diagnostics/posterior_refine/<stage>.json and per-galaxy npz.
# Usage (GPU job): python scripts/inspect/posterior_refine.py config/ml_jeanzay.yaml [--stages k1 c1]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()
STEPS = (1, 3, 5, 10)
VARIANTS = ("mu", "mu_lv")


def note(msg):
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        rss = float("nan")
    print(f"[{time.time() - T0:7.1f} s, peak {rss:5.1f} GB] {msg}", flush=True)


# ----------------------------------------------------------------------------- the frozen teacher
class Teacher:
    # posterior(x) -> (mu, log var); decoders: {modality: (decoder, scale, takes the Rubin PSF)}; the likelihood of
    # each modality is the training one (1/2 sum w (x - mean)^2, physical units).
    def __init__(self, cfg, stage):
        from dp2_cutouts.deblend import data, train
        self.stage = stage
        self.d = int(cfg["deblend"]["latent_dim"])
        n_r, b_r, n_e = train.sizes(cfg)
        st = data.load_norm_stats(cfg)
        sr = np.asarray(st["rubin"]["scale"], np.float32)
        se = np.asarray(st["euclid"]["scale"], np.float32)
        self.rd = train.run_dir(cfg, stage)
        if not (self.rd / "DONE").exists():
            raise RuntimeError(f"{stage}: no finished run in {self.rd}")
        if stage == "k1":
            self.enc = train.load_k1_encoder(cfg, self.rd, self.d)
            self.decs = dict(vis=(train.load_decoder(self.rd / "decoder_best.weights.h5", n_e, 1, self.d), se, None))
        elif stage == "c1":
            # with frame_offset (2026-11-30): the encoder takes the batch's e_off, the VIS decoder is conditioned on it
            enc, dec_r, dec_e, self.off = train.load_c1(cfg, self.rd, self.d)
            self.enc = enc
            self.decs = dict(rubin=(dec_r, sr, "r_psf"), vis=(dec_e, se, "e_off" if self.off else None))
        else:
            raise ValueError(f"refinement of {stage!r}: k1 or c1")
        if stage == "k1":
            self.off = False

    def posterior(self, xs):
        if self.stage == "k1":
            return self.enc(xs["e_in"])
        if self.off and "e_off" not in xs:
            raise RuntimeError("C1 with frame_offset: the batch has no e_off")
        return self.enc(xs["r_in"], xs["e_in"], cond=xs.get("r_psf"), off=xs.get("e_off") if self.off else None)

    def decode(self, z, conds):
        # conds: {"r_psf": ..., "e_off": ...} aligned with z (cond_keys(xs, K) for K draws per galaxy)
        import jax.numpy as jnp
        return {k: dec(z, cond=conds.get(c) if c else None) * jnp.asarray(scale) for k, (dec, scale, c)
                in self.decs.items()}


COND_KEYS = ("r_psf", "e_off")


def cond_keys(xs, K=None):
    # The conditioning arrays of a batch, repeated K times per galaxy (aligned with z of shape (B * K, d)).
    import jax.numpy as jnp
    out = {}
    for c in COND_KEYS:
        if xs.get(c) is not None:
            v = xs[c]
            out[c] = v if K is None else jnp.repeat(v[:, None], K, 1).reshape(v.shape[0] * K, -1)
    return out


LIK = dict(rubin=("r_flux", "r_w"), vis=("e_flux", "e_w"))


def make_fns(teacher):
    import jax
    import jax.numpy as jnp

    def terms(mu, lv, eps, xs):
        # per galaxy: NLL averaged over the K draws (all modalities), KL to N(0, I)
        B, K, d = eps.shape
        z = (mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps).reshape(B * K, d)
        nll = 0.0
        for k, img in teacher.decode(z, cond_keys(xs, K)).items():
            f, w = xs[LIK[k][0]], xs[LIK[k][1]]
            img = img.reshape(B, K, *f.shape[1:])
            nll = nll + 0.5 * jnp.sum(w[:, None] * (f[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
        kl = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return nll, kl

    def loss(p, eps, xs):
        nll, kl = terms(p[0], p[1], eps, xs)
        return jnp.sum(nll + kl)                 # the galaxies are independent: sum = per-galaxy gradients

    grad = jax.grad(loss)

    def step(p, m, v, t, eps, xs, lr, lv_too):
        # one Adam step (bias-corrected) on (mu, log var); lv_too = 0 keeps log var at the encoder's
        g = grad(p, eps, xs)
        g = (g[0], g[1] * lv_too)
        b1, b2, e = 0.9, 0.999, 1e-8
        m = tuple(b1 * a + (1 - b1) * b for a, b in zip(m, g))
        v = tuple(b2 * a + (1 - b2) * b * b for a, b in zip(v, g))
        mh = tuple(a / (1 - b1 ** t) for a in m)
        vh = tuple(a / (1 - b2 ** t) for a in v)
        p = tuple(a - lr * b / (jnp.sqrt(c) + e) for a, b, c in zip(p, mh, vh))
        return (p[0], jnp.clip(p[1], -12.0, 8.0)), m, v

    def decode_mu(mu, xs):
        return teacher.decode(mu, cond_keys(xs))

    return jax.jit(terms), jax.jit(step), jax.jit(decode_mu)


def refine(fns, mu0, lv0, xs, key, lr, variant, draws, n_steps=max(STEPS)):
    # -> {step: (mu, log var)} at the steps of STEPS, one trajectory
    import jax
    import jax.numpy as jnp
    _, step, _ = fns
    p = (mu0, lv0)
    m = (jnp.zeros_like(mu0), jnp.zeros_like(lv0))
    v = (jnp.zeros_like(mu0), jnp.zeros_like(lv0))
    lv_too = jnp.float32(1.0 if variant == "mu_lv" else 0.0)
    out = {}
    for t in range(1, n_steps + 1):
        eps = jax.random.normal(jax.random.fold_in(key, t), (mu0.shape[0], int(draws), mu0.shape[1]))
        p, m, v = step(p, m, v, jnp.float32(t), eps, xs, jnp.float32(lr), lv_too)
        if t in STEPS:
            out[t] = p
    return out


# ----------------------------------------------------------------------------- data
def load_rows(cfg, rows, chunk):
    # D1 examples of the given rows (no augmentation), as numpy batches of `chunk`
    from dp2_cutouts.deblend import data
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i", "psf_sigma_i", "psf_e1_i", "psf_e2_i"]
                              + list(data.OFFSET_COLUMNS["d1"])))
    ds = data.D1Batches(cfg, "val", int(chunk), False, indices=np.asarray(rows), meta_columns=cols)
    out = []
    for i in range(len(ds)):
        x, _ = ds[i]
        out.append(({k: np.asarray(v) for k, v in x.items()}, ds.rows(i)))
    return out, ds.st.meta


def pick_rows(cfg, n_val, n_train, psf_dir, seed):
    from dp2_cutouts.deblend import data
    st = data.Store(cfg.dataset_dir("d1"), ["split", "object_id"], shared=False)
    keep, _ = data.d1_keep(cfg, st.meta)
    split = st.meta["split"].to_numpy()
    rng = np.random.default_rng(seed)
    true_rows = np.zeros(0, int)
    p = Path(psf_dir) / "inputs.npz" if psf_dir else None
    if p is not None and p.exists():
        true_rows = np.asarray(np.load(p)["rows"], int)
    val = np.flatnonzero((split == "val") & keep)
    rest = np.setdiff1d(val, true_rows)
    extra = rng.choice(rest, size=max(0, min(len(rest), int(n_val) - len(true_rows))), replace=False)
    val_rows = np.sort(np.concatenate([true_rows[: int(n_val)], extra]).astype(int))
    tr = np.flatnonzero((split == "train") & keep)
    train_rows = np.sort(rng.choice(tr, size=min(len(tr), int(n_train)), replace=False))
    return val_rows, train_rows, true_rows


def to_j(x):
    import jax.numpy as jnp
    return {k: jnp.asarray(v) for k, v in x.items()
            if k in ("r_in", "r_flux", "r_w", "r_psf", "e_in", "e_flux", "e_w", "e_off")}


# ----------------------------------------------------------------------------- 1. tuning on train
def tune(cfg, teacher, fns, batches, lrs, draws, eval_draws, seed):
    import jax
    import jax.numpy as jnp
    terms = fns[0]
    gains = {(v, lr, s): [] for v in VARIANTS for lr in lrs for s in STEPS}
    key = jax.random.PRNGKey(seed + 17)
    for bi, (x, _) in enumerate(batches):
        xs = to_j(x)
        mu0, lv0 = (jnp.asarray(a) for a in teacher.posterior(xs))
        ev = jax.random.normal(jax.random.fold_in(key, 10_000 + bi), (mu0.shape[0], int(eval_draws), mu0.shape[1]))
        n0, k0 = terms(mu0, lv0, ev, xs)
        e0 = -np.asarray(n0 + k0)
        for v in VARIANTS:
            for lr in lrs:
                for s, (mu, lv) in refine(fns, mu0, lv0, xs, jax.random.fold_in(key, bi), lr, v, draws).items():
                    n1, k1 = terms(mu, lv, ev, xs)
                    gains[(v, lr, s)].append(-np.asarray(n1 + k1) - e0)
    table = {f"{v}|{lr:g}|{s}": float(np.median(np.concatenate(g))) for (v, lr, s), g in gains.items()}
    best = {}
    for v in VARIANTS:
        best[v] = float(max(lrs, key=lambda lr: np.median(np.concatenate(gains[(v, lr, 5)]))))
    return table, best


# ----------------------------------------------------------------------------- 2. validation
def measure_state(cfg, imgs, x, mrows, true_idx, P, ap):
    # one state (decoded images of one batch) -> DataFrame of measurements
    import pandas as pd

    import flat8_limits as fl
    from dp2_cutouts.deblend import evaluate
    parts = []
    if "rubin" in imgs:
        im = np.asarray(imgs["rubin"], np.float32)
        valid = x["r_w"] > 0
        ib = list(cfg["rubin"]["bands"]).index("i")
        parts.append(evaluate.measure_rubin(im, valid, mrows, cfg, "r", ap))
        mo = fl.moments_table(im[..., ib], valid[..., ib])
        parts.append(pd.DataFrame(dict(r_cx=mo["x"], r_cy=mo["y"])))
        e_true = np.full((len(im), 2), np.nan)
        for j, k in true_idx.items():
            e_true[j] = fl.regauss(im[j, ..., ib], valid[j, ..., ib], P["kernel"][k])[:2]
        parts.append(pd.DataFrame(dict(r_e1_true=e_true[:, 0], r_e2_true=e_true[:, 1])))
    if "vis" in imgs:
        im = np.asarray(imgs["vis"], np.float32)
        ve = x["e_w"] > 0
        parts.append(evaluate.vis_measure(im, ve, cfg, "v", 2.0 * ap))
        mo = fl.moments_table(im[..., 0], ve[..., 0])
        parts.append(pd.DataFrame(dict(v_cx=mo["x"], v_cy=mo["y"])))
    return pd.concat(parts, axis=1)


def validate(cfg, teacher, fns, batches, meta, best_lr, draws, eval_draws, seed, true_rows, P, ap):
    import jax
    import jax.numpy as jnp
    import pandas as pd
    terms, _, decode_mu = fns
    key = jax.random.PRNGKey(seed + 29)
    true_pos = {int(r): i for i, r in enumerate(true_rows)}
    states = ["amortised"] + [f"{v}@{s}" for v in VARIANTS for s in STEPS]
    tabs = {s: [] for s in states + ["obs"]}
    elbo = {s: [] for s in states}
    snr, rows_all = [], []
    for bi, (x, rows) in enumerate(batches):
        xs = to_j(x)
        mrows = meta.iloc[rows].reset_index(drop=True)
        true_idx = {j: true_pos[int(r)] for j, r in enumerate(rows) if int(r) in true_pos}
        obs = {}
        if "rubin" in teacher.decs:
            obs["rubin"] = x["r_flux"]
        obs["vis"] = x["e_flux"]
        tabs["obs"].append(measure_state(cfg, obs, x, mrows, true_idx, P, ap))
        mu0, lv0 = (jnp.asarray(a) for a in teacher.posterior(xs))
        ev = jax.random.normal(jax.random.fold_in(key, 10_000 + bi), (mu0.shape[0], int(eval_draws), mu0.shape[1]))
        par = {"amortised": (mu0, lv0)}
        for v in VARIANTS:
            for s, p in refine(fns, mu0, lv0, xs, jax.random.fold_in(key, bi), best_lr[v], v, draws).items():
                par[f"{v}@{s}"] = p
        for name, (mu, lv) in par.items():
            n_, k_ = terms(mu, lv, ev, xs)
            elbo[name].append(np.stack([np.asarray(n_), np.asarray(k_)], 1))
            imgs = {k: np.asarray(a) for k, a in decode_mu(mu, xs).items()}
            tabs[name].append(measure_state(cfg, imgs, x, mrows, true_idx, P, ap))
        snr.append(mrows["snr_i"].to_numpy(float))
        rows_all.append(np.asarray(rows))
        note(f"{teacher.stage}: validation batch {bi + 1}/{len(batches)} ({len(par)} states measured)")
    dfs = {k: pd.concat(v, ignore_index=True) for k, v in tabs.items()}
    return dfs, {k: np.concatenate(v) for k, v in elbo.items()}, np.concatenate(snr), np.concatenate(rows_all)


def boot_dm(y_new, y_ref, x, n_boot, rng):
    # paired bootstrap of m(new) - m(ref), e = (1 + m) e_obs + c, on the galaxies valid for all three
    from dp2_cutouts.deblend.evaluate import valid_e
    from dp2_cutouts.ml.evaluate import linear_mc
    a, b, o = valid_e(y_new), valid_e(y_ref), valid_e(x)
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(o)
    if ok.sum() < 10:
        return None
    a, b, o = a[ok], b[ok], o[ok]
    pt = linear_mc(a, o)[0] - linear_mc(b, o)[0]
    bs = []
    for _ in range(int(n_boot)):
        i = rng.integers(0, len(o), len(o))
        bs.append(linear_mc(a[i], o[i])[0] - linear_mc(b[i], o[i])[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(value=float(pt), ci=[float(lo), float(hi)], n=int(ok.sum()))


def summarise(cfg, dfs, elbo, snr, n_boot, seed, min_snr=80.0):
    from dp2_cutouts.deblend.evaluate import by_snr, shape_metrics
    rng = np.random.default_rng(seed)
    obs = dfs["obs"].copy()
    obs["snr_i"] = snr
    bins = cfg["deblend"].get("eval", {}).get("snr_bins")
    e0 = -(elbo["amortised"][:, 0] + elbo["amortised"][:, 1])
    hi = snr >= min_snr
    res = {}
    bands = list(cfg["rubin"]["bands"])
    for name, df in dfs.items():
        if name == "obs":
            continue
        df = df.copy()
        df["snr_i"] = snr
        e = -(elbo[name][:, 0] + elbo[name][:, 1])
        r = dict(elbo_median=float(np.median(e)), nll_median=float(np.median(elbo[name][:, 0])),
                 kl_median=float(np.median(elbo[name][:, 1])), elbo_gain_median=float(np.median(e - e0)),
                 elbo_gain_mean=float(np.mean(e - e0)))
        for side, pre, ob in (("rubin", "r", "r"), ("vis", "v", "v")):
            if f"{pre}_e1_rg" not in df:
                continue
            s = {}
            for q in ("e1", "e2"):
                s[f"{q}_by_snr"] = by_snr(df.assign(**{"obs_x": obs[f"{ob}_{q}_rg"]}), f"{pre}_{q}_rg", "obs_x", bins)
                s[f"{q}_hi"] = shape_metrics(df[f"{pre}_{q}_rg"].to_numpy(float)[hi],
                                             obs[f"{ob}_{q}_rg"].to_numpy(float)[hi])
                if name != "amortised":
                    s[f"{q}_dm_hi"] = boot_dm(df[f"{pre}_{q}_rg"].to_numpy(float)[hi],
                                              dfs["amortised"][f"{pre}_{q}_rg"].to_numpy(float)[hi],
                                              obs[f"{ob}_{q}_rg"].to_numpy(float)[hi], n_boot, rng)
                if side == "rubin":
                    t = np.isfinite(obs[f"r_{q}_true"].to_numpy(float))
                    s[f"{q}_true"] = shape_metrics(df[f"r_{q}_true"].to_numpy(float)[t],
                                                   obs[f"r_{q}_true"].to_numpy(float)[t])
                    if name != "amortised":
                        s[f"{q}_dm_true"] = boot_dm(df[f"r_{q}_true"].to_numpy(float)[t],
                                                    dfs["amortised"][f"r_{q}_true"].to_numpy(float)[t],
                                                    obs[f"r_{q}_true"].to_numpy(float)[t], n_boot, rng)
            ok = df[f"{pre}_ok"].astype(bool) & obs[f"{ob}_ok"].astype(bool)
            s["size_bias_median"] = float(np.nanmedian((df[f"{pre}_sigma"] / obs[f"{ob}_sigma"] - 1)[ok]))
            s["centroid_median_px"] = float(np.nanmedian(np.hypot(df[f"{pre}_cx"] - obs[f"{ob}_cx"],
                                                                  df[f"{pre}_cy"] - obs[f"{ob}_cy"])))
            if side == "rubin":
                for b in bands:
                    f = (df[f"r_flux_{b}"] / obs[f"r_flux_{b}"] - 1).to_numpy(float)
                    s[f"flux_bias_{b}_median"] = float(np.nanmedian(f[np.isfinite(f)])) if np.isfinite(f).any() \
                        else None
            else:
                f = (df["v_flux"] / obs["v_flux"] - 1).to_numpy(float)
                s["flux_bias_median"] = float(np.nanmedian(f[np.isfinite(f)])) if np.isfinite(f).any() else None
            r[side] = s
        res[name] = r
    return res


# ----------------------------------------------------------------------------- 3. cost and cache
def cost(cfg, teacher, fns, x, draws, reps=3):
    import jax
    import jax.numpy as jnp
    xs = to_j(x)
    B = int(x["e_in"].shape[0])
    mu0, lv0 = (jnp.asarray(a) for a in teacher.posterior(xs))
    key = jax.random.PRNGKey(0)
    jax.block_until_ready(refine(fns, mu0, lv0, xs, key, 0.01, "mu_lv", draws, n_steps=2)[1][0])   # compiled
    t = time.perf_counter()
    for _ in range(int(reps)):
        out = refine(fns, mu0, lv0, xs, key, 0.01, "mu_lv", draws, n_steps=max(STEPS))
    jax.block_until_ready(out[max(STEPS)][0])
    per_step = (time.perf_counter() - t) / (reps * max(STEPS) * B)
    enc = jax.jit(lambda xs: teacher.posterior(xs))
    jax.block_until_ready(enc(xs)[0])
    t = time.perf_counter()
    for _ in range(int(reps) * 5):
        o = enc(xs)
    jax.block_until_ready(o[0])
    per_enc = (time.perf_counter() - t) / (reps * 5 * B)
    return dict(ms_per_galaxy_step=1e3 * per_step, ms_per_galaxy_encoder=1e3 * per_enc, batch=B, draws=int(draws),
                device=str(jax.devices()[0].platform))


def cache_estimate(cfg, stage, ms_step, d):
    from dp2_cutouts.deblend import data
    st1 = data.Store(cfg.dataset_dir("d1"), ["split", "object_id"], shared=False)
    keep, _ = data.d1_keep(cfg, st1.meta)
    n = {"d1": int(keep.sum())}
    if stage == "k1":
        try:
            st2 = data.Store(cfg.dataset_dir("d2"), ["split"], shared=False)
            n["d2"] = int(len(st2.meta))
        except Exception as e:  # noqa: BLE001 - an estimate
            n["d2"] = None
            note(f"D2 rows not read ({e})")
    tot = sum(v for v in n.values() if v)
    out = dict(rows=n, bytes_per_galaxy_transform=2 * d * 4, transforms={})
    for T in (1, 8):
        out["transforms"][T] = dict(size_GB=tot * T * 2 * d * 4 / 1e9,
                                    gpu_hours={s: tot * T * s * ms_step / 1e3 / 3600 for s in STEPS})
    out["note"] = ("D2 counted before its selection (an upper bound); data loading and the encoder pass not "
                   "counted; 8 = the D4 group (the latent is not assumed invariant)")
    return out


# ----------------------------------------------------------------------------- printing
def ci(d, f="{:+.3f}"):
    if not d:
        return "      -"
    return f.format(d["value"]) + " [" + f.format(d["ci"][0]) + ", " + f.format(d["ci"][1]) + "]"


def g(d, k, f="{:+.3f}"):
    v = (d or {}).get(k)
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def print_stage(res):
    st = res["stage"]
    print(f"\n========== {st}: refinement of the posteriors (decoders frozen, beta = 1) ==========")
    print(f"tuning on {res['n_train']} train galaxies (median ELBO gain over the amortised posterior, nats):")
    lrs = res["lrs"]
    print(f"  {'variant':7s} {'lr':>6s} " + " ".join(f"{'step ' + str(s):>9s}" for s in STEPS))
    for v in VARIANTS:
        for lr in lrs:
            print(f"  {v:7s} {lr:6g} " + " ".join(f"{res['tuning'][f'{v}|{lr:g}|{s}']:9.1f}" for s in STEPS))
    print(f"  chosen (best median gain at 5 steps): " + ", ".join(f"{v} lr {res['best_lr'][v]:g}" for v in VARIANTS))
    edge = [v for v in VARIANTS if res["best_lr"][v] in (min(lrs), max(lrs))]
    if edge:
        print(f"  WARNING: the chosen learning rate of {', '.join(edge)} is at the edge of the grid {lrs}")
    print("  (the ELBO is the teacher's whole ELBO: VIS for K1, Rubin + VIS for C1; the [rubin] and [vis] tables "
          "below show the same ELBO and KL)")
    sides = [s for s in ("rubin", "vis") if s in res["val"]["amortised"]]
    print(f"\nvalidation, {res['n_val']} galaxies ({res['n_true']} with full Rubin PSF models), S/N_i >= "
          f"{res['min_snr']:g} for m, rho2 (REGAUSS, Gaussian PSF; 'true' = full PSF models):")
    for side in sides:
        hdr = (f"  [{side}] {'state':11s} {'ELBO gain':>9s} {'KL':>6s} {'m1':>7s} {'m2':>7s} {'rho2 e1':>7s} "
               f"{'rho2 e2':>7s} {'dm1 vs amortised':>24s} {'dm2 vs amortised':>24s}")
        if side == "rubin":
            hdr += f" {'m1 true':>7s} {'m2 true':>7s} {'flux i':>7s}"
        else:
            hdr += f" {'flux':>7s}"
        print(hdr + f" {'size':>7s} {'centroid':>8s}")
        for name, r in res["val"].items():
            s = r[side]
            line = (f"  [{side}] {name:11s} {r['elbo_gain_median']:9.1f} {r['kl_median']:6.1f} "
                    f"{g(s['e1_hi'], 'm'):>7s} {g(s['e2_hi'], 'm'):>7s} {g(s['e1_hi'], 'rho2', '{:.3f}'):>7s} "
                    f"{g(s['e2_hi'], 'rho2', '{:.3f}'):>7s} {ci(s.get('e1_dm_hi')):>24s} {ci(s.get('e2_dm_hi')):>24s}")
            if side == "rubin":
                line += (f" {g(s['e1_true'], 'm'):>7s} {g(s['e2_true'], 'm'):>7s} "
                         f"{g(s, 'flux_bias_i_median'):>7s}")
            else:
                line += f" {g(s, 'flux_bias_median'):>7s}"
            print(line + f" {g(s, 'size_bias_median'):>7s} {g(s, 'centroid_median_px', '{:.3f}'):>8s}")
    c = res["cost"]
    print(f"\ncost ({c['device']}, batch {c['batch']}, {c['draws']} draws per step): "
          f"{c['ms_per_galaxy_step']:.3f} ms per galaxy and step; encoder {c['ms_per_galaxy_encoder']:.3f} ms per "
          f"galaxy")
    ce = res["cache"]
    print(f"cache estimate (rows {ce['rows']}, {ce['bytes_per_galaxy_transform']} B per galaxy and transformation):")
    for T, t in ce["transforms"].items():
        print(f"  {T} transformation(s): {t['size_GB']:.2f} GB; GPU hours " +
              ", ".join(f"{s} steps {h:.2f}" for s, h in t["gpu_hours"].items()))
    print(f"  ({ce['note']})")


# ----------------------------------------------------------------------------- main
def run(cfg, stages=("k1", "c1"), n_val=512, n_train=256, lrs=(0.01, 0.03, 0.1, 0.3), draws=2, eval_draws=16, chunk=32,
        psf_dir=None, out=None, n_boot=500, seed=0, min_snr=80.0):
    import flat8_limits as fl
    from dp2_cutouts.deblend import data
    out = Path(out or (data.deblend_dir(cfg) / "diagnostics" / "posterior_refine"))
    out.mkdir(parents=True, exist_ok=True)
    pd_ = fl.true_psf_dir(cfg, psf_dir)
    val_rows, train_rows, true_rows = pick_rows(cfg, n_val, n_train, pd_, seed)
    P = None
    if len(true_rows):
        inp = dict(np.load(pd_ / "inputs.npz"))
        P = fl.load_true_psf(pd_, inp)
    vb, meta = load_rows(cfg, val_rows, chunk)
    tb, _ = load_rows(cfg, train_rows, chunk)
    note(f"{len(val_rows)} val galaxies ({len(true_rows)} with full PSF models), {len(train_rows)} train galaxies read")
    ap = float(cfg["deblend"].get("eval", {}).get("flux_aperture_px", 6))
    results = {}
    for stage in stages:
        teacher = Teacher(cfg, stage)
        fns = make_fns(teacher)
        tab, best = tune(cfg, teacher, fns, tb, lrs, draws, eval_draws, seed)
        note(f"{stage}: tuned on train: " + ", ".join(f"{v} lr {best[v]:g}" for v in VARIANTS))
        dfs, elbo, snr, rows = validate(cfg, teacher, fns, vb, meta, best, draws, eval_draws, seed, true_rows, P, ap)
        val = summarise(cfg, dfs, elbo, snr, n_boot, seed, min_snr)
        cst = cost(cfg, teacher, fns, vb[0][0], draws)
        res = dict(stage=stage, run=str(teacher.rd), n_val=int(len(rows)), n_true=int(len(true_rows)),
                   n_train=int(len(train_rows)), lrs=[float(v) for v in lrs], draws=int(draws),
                   eval_draws=int(eval_draws), min_snr=float(min_snr), tuning=tab, best_lr=best, val=val, cost=cst,
                   cache=cache_estimate(cfg, stage, cst["ms_per_galaxy_step"], teacher.d))
        (out / f"{stage}.json").write_text(json.dumps(res, indent=1, default=float))
        np.savez_compressed(out / f"{stage}_measurements.npz", rows=rows, snr_i=snr,
                            **{f"elbo_{k}": v for k, v in elbo.items()},
                            **{f"{k}__{c}": dfs[k][c].to_numpy(float) for k in dfs for c in dfs[k].columns
                               if dfs[k][c].dtype != object})
        print_stage(res)
        results[stage] = res
        note(f"{stage}: written to {out}")
    return results


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stages", nargs="+", default=["k1", "c1"])
    ap.add_argument("--n-val", type=int, default=512)
    ap.add_argument("--n-train", type=int, default=256)
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3])
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--eval-draws", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--psf-dir")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.stages, a.n_val, a.n_train, tuple(a.lrs), a.draws, a.eval_draws, a.chunk,
        a.psf_dir, a.out, a.boot)


if __name__ == "__main__":
    main()
