# vis_raw_eval.py
# Anna Preto
# AstroDeep Project
# K1-side evaluation of a B variant (2026-12-03, Anna: B-ES): the raw VIS ellipticities of its latent draws, decoded by
# the frozen K1 VIS decoder and measured exactly as B-ES's training does (deblend/shape_proxy.raw_ellipticity: raw
# Gaussian-weighted moments, sigma_w VIS px, no PSF correction, the neighbours' pixels and the invalid ones out:
# mask = vis_ivar > 0 and not vis_fill), against the same moments of the observed VIS target, on the galaxies of an
# ab_predict cache (z_B: its draws, D2 val and D1 test when present).
# Saved per galaxy: e_draws (n, K, 2) noiseless decodings, e_draws_noisy (n, K, 2) with the target's VIS noise added
# (fixed seed: the same noise for every model, so the comparisons are paired), e_obs (n, 2), the raw traces, the
# masked weight fraction, rows. The comparisons (RMSE, R2, slope, coverage, calibration, paired bootstrap) are made
# from these files with the psf_eval shape files of the same caches.
# Writes <psf_bench>/eval/visraw_<tag>.npz. GPU for the decodings (a few minutes).
# Usage: python scripts/inspect/vis_raw_eval.py <ML config> --cache DIR_AB_PREDICT --tag NAME [--k 16] [--sigma-w 6]

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()
SETS = (("d2", "val"), ("d1", "test"))


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def run(cfg, cache, tag, k=16, sigma_w=6.0, chunk=64, out=None, seed=12345, sets=SETS):
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data, shape_proxy as sp, train
    from dp2_cutouts.deblend.campaign import run_dir
    n_r, b_r, n_e = train.sizes(cfg)
    d = int(cfg["deblend"]["latent_dim"])
    dec = train.load_decoder(run_dir(cfg, "k1") / "decoder_best.weights.h5", n_e, 1, d)
    se = np.asarray(data.load_norm_stats(cfg)["euclid"]["scale"], np.float32)
    od = Path(out) if out else Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval"
    od.mkdir(parents=True, exist_ok=True)
    res = {}
    for dset, sp_ in sets:
        p = ac.cache_path(cache, dset, sp_)
        if not p.exists():
            continue
        c = np.load(p)
        z = c["z_B"][:, :int(k)].astype(np.float32)
        n, K = z.shape[:2]
        raw = c["vis_raw"].astype(np.float32)
        iv = c["vis_ivar"].astype(np.float32)
        fill = c["vis_fill"].astype(bool) if "vis_fill" in c.files else np.zeros(raw.shape, bool)
        mask = ((iv > 0) & ~fill & np.isfinite(raw)).astype(np.float32)
        raw = np.nan_to_num(raw)
        e_obs, tr_obs = sp.raw_ellipticity(jnp.asarray(raw), jnp.asarray(mask), sigma_w)
        frac = np.asarray(sp.masked_weight_fraction(jnp.asarray(mask), sigma_w))
        e_d = np.full((n, K, 2), np.nan, np.float32)
        e_dn = np.full((n, K, 2), np.nan, np.float32)
        tr_d = np.full((n, K), np.nan, np.float32)
        rng = np.random.default_rng(seed)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            img = np.asarray(dec(z[a:b].reshape(-1, d))) * se
            img = img[..., 0].reshape(b - a, K, n_e, n_e)
            mk = np.repeat(mask[a:b], K, 0)
            e, tr = sp.raw_ellipticity(jnp.asarray(img.reshape(-1, n_e, n_e)), jnp.asarray(mk), sigma_w)
            e_d[a:b] = np.asarray(e).reshape(b - a, K, 2)
            tr_d[a:b] = np.asarray(tr).reshape(b - a, K)
            sig = np.where(iv[a:b] > 0, 1.0 / np.sqrt(np.maximum(iv[a:b], 1e-30)), 0.0)
            noisy = img + rng.normal(size=img.shape).astype(np.float32) * sig[:, None]
            en, _ = sp.raw_ellipticity(jnp.asarray(noisy.reshape(-1, n_e, n_e)), jnp.asarray(mk), sigma_w)
            e_dn[a:b] = np.asarray(en).reshape(b - a, K, 2)
        res[f"{dset}_{sp_}__rows"] = c["rows"]
        res[f"{dset}_{sp_}__e_obs"] = np.asarray(e_obs)
        res[f"{dset}_{sp_}__tr_obs"] = np.asarray(tr_obs)
        res[f"{dset}_{sp_}__masked_frac"] = frac
        res[f"{dset}_{sp_}__e_draws"] = e_d
        res[f"{dset}_{sp_}__e_draws_noisy"] = e_dn
        res[f"{dset}_{sp_}__tr_draws"] = tr_d
        note(f"{tag} {dset} {sp_}: {n} galaxies x {K} draws")
    f = od / f"visraw_{tag}.npz"
    np.savez_compressed(f, sigma_w=np.float32(sigma_w), **res)
    note(f"-> {f}")
    return f


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--sigma-w", type=float, default=6.0)
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    run(MLConfig.load(a.config, a.set), a.cache, a.tag, a.k, a.sigma_w, out=a.out)


if __name__ == "__main__":
    main()
