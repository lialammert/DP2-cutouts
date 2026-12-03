# shape_proxy_check.py
# Anna Preto
# AstroDeep Project
# Mini-check before the shape-aware fine-tunings of B (2026-12-03, Anna: B-Jacobienne, B-Hermite): does the
# differentiable ellipticity of the training (deblend/shape_proxy.py, JAX) move like ngmix when the latent moves?
# On a small fixed batch of D2 val galaxies of the evaluation cache that have their true Rubin i PSF
# (psf_bench/eval files), the K1 teacher mean z (cache z_teacher_mu) and n_dirs perturbations z + step x pop_std x u
# (u random unit directions, fixed seed) are decoded by the frozen K2 (Rubin i); each image is measured by both,
# with the SAME true PSF: the proxy with the PSF covariance of the kernel image, ngmix with the kernel itself
# (psf_benchmark.ngmix_shape). Compared: the changes delta_e = e(z + dz) - e(z), component by component.
# Pass: the sign agrees on >= --min-sign of the components that ngmix sees move (|delta_e| > --min-move) and the median
# amplitude ratio |delta_e_proxy| / |delta_e_ngmix| is in [--ratio-lo, --ratio-hi]. Exit code 0 if it passes, 1
# otherwise (the job then stops before training). Writes --out (json).
# Usage: python scripts/inspect/shape_proxy_check.py <ML config> --cache DIR_AB_PREDICT --out FILE.json
#        [--n 32] [--dirs 4] [--step 0.5] [--set KEY=VALUE ...]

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

T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def run(cfg, cache, out, n=32, n_dirs=4, step=0.5, seed=0, min_sign=0.8, ratio_lo=0.5, ratio_hi=2.0, min_move=0.02,
        psf_dir=None, split="val"):
    import jax.numpy as jnp

    import psf_eval as pe
    from dp2_cutouts.deblend import data, shape_proxy as sp, train
    from dp2_cutouts.deblend.campaign import run_dir
    c = np.load(ac.cache_path(cache, "d2", split))
    psfs = pe.psf_maps(Path(psf_dir) if psf_dir else Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval")
    tag = f"d2_{split}"
    rows_all = c["rows"].astype(np.int64)
    pick = [i for i, r in enumerate(rows_all) if (tag, int(r)) in psfs][:int(n)]
    rows = rows_all[pick]
    z = c["z_teacher_mu"][pick].astype(np.float32)
    pop = np.std(c["z_teacher_mu"].astype(np.float32), axis=0)
    note(f"{len(rows)} D2 val galaxies with their true Rubin i PSF")
    ds = data.D2Batches(cfg, split, len(rows), False, indices=rows, fields=("blend",))
    x, _ = ds[0]
    order = {int(r): k for k, r in enumerate(np.asarray(ds.rows(0)))}
    cond = None if x.get("x_psf") is None else np.asarray(x["x_psf"])[[order[int(r)] for r in rows]]
    n_r, b_r, _ = train.sizes(cfg)
    d = int(cfg["deblend"]["latent_dim"])
    dec = train.load_decoder(run_dir(cfg, "k2") / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    sr = np.asarray(data.load_norm_stats(cfg)["rubin"]["scale"], np.float32)
    ib = list(cfg["rubin"]["bands"]).index("i")
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(len(rows), n_dirs, d)).astype(np.float32)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    zs = np.concatenate([z[:, None], z[:, None] + step * pop[None, None] * u], 1)       # (n, 1 + dirs, d)
    zz = zs.reshape(-1, d)
    cc = None if cond is None else np.repeat(cond, 1 + n_dirs, 0)
    img = np.asarray(dec(zz, cond=cc)) * sr
    img = img[..., ib].reshape(len(rows), 1 + n_dirs, n_r, n_r)
    kern = np.stack([psfs[(tag, int(r))][0] for r in rows]).astype(np.float32)
    P = np.asarray(sp.psf_cov_from_image(jnp.asarray(kern)))
    e_px = np.asarray(sp.ellipticity(jnp.asarray(img.reshape(-1, n_r, n_r)), jnp.asarray(np.repeat(P, 1 + n_dirs, 0))))
    e_px = e_px.reshape(len(rows), 1 + n_dirs, 2)
    e_ng = np.full_like(e_px, np.nan)
    ctr = ((n_r - 1) / 2.0,) * 2
    # ngmix weight: the median Rubin i inverse variance of the galaxy's blend (as the evaluation's weights)
    rw = c["rubin_w"][pick][..., ib].astype(np.float64)
    wlev = np.array([np.median(w[w > 0]) if (w > 0).any() else 1.0 for w in rw])
    for i in range(len(rows)):
        for k in range(1 + n_dirs):
            im = img[i, k]
            wt = np.full(im.shape, wlev[i])
            e1, e2, _ = pb.ngmix_shape(im, wt, ctr, kern[i], 1000 * int(rows[i]) + k)
            e_ng[i, k] = (e1, e2)
    note("ngmix done")
    dpx, dng = e_px[:, 1:] - e_px[:, :1], e_ng[:, 1:] - e_ng[:, :1]
    ok = np.isfinite(dpx).all(-1) & np.isfinite(dng).all(-1)
    comp = ok[..., None] & (np.abs(dng) > float(min_move))
    sign = float(np.mean(np.sign(dpx[comp]) == np.sign(dng[comp]))) if comp.any() else np.nan
    vmove = ok & (np.linalg.norm(dng, axis=-1) > float(min_move))
    ratio = np.linalg.norm(dpx, axis=-1)[vmove] / np.linalg.norm(dng, axis=-1)[vmove]
    med = float(np.median(ratio)) if len(ratio) else np.nan
    a, b = dpx[ok].ravel(), dng[ok].ravel()
    corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else np.nan
    base_ok = np.isfinite(e_px[:, 0]).all(-1) & np.isfinite(e_ng[:, 0]).all(-1)
    level_corr = [float(np.corrcoef(e_px[base_ok, 0, j], e_ng[base_ok, 0, j])[0, 1]) for j in (0, 1)] \
        if base_ok.sum() > 2 else [np.nan, np.nan]
    passed = bool(np.isfinite(sign) and sign >= float(min_sign) and np.isfinite(med)
                  and float(ratio_lo) <= med <= float(ratio_hi))
    res = dict(passed=passed, n_galaxies=int(len(rows)), n_dirs=int(n_dirs), step_pop_std=float(step),
               n_pairs_valid=int(ok.sum()), n_components_moving=int(comp.sum()), sign_agreement=sign,
               amplitude_ratio_median=med, amplitude_ratio_q16_q84=[float(np.percentile(ratio, 16)),
                                                                    float(np.percentile(ratio, 84))] if len(ratio) else None,
               corr_delta=corr, corr_level_e1_e2=level_corr, ngmix_failures=int((~np.isfinite(e_ng).all(-1)).sum()),
               thresholds=dict(min_sign=min_sign, ratio=[ratio_lo, ratio_hi], min_move=min_move))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    note(("PASSED" if passed else "FAILED") + f": sign agreement {sign:.3f} (>= {min_sign}), median amplitude ratio "
         f"{med:.3f} (in [{ratio_lo}, {ratio_hi}]), corr of the changes {corr:.3f}, corr of the levels e1 / e2 "
         f"{level_corr[0]:.3f} / {level_corr[1]:.3f}; {res['n_components_moving']} moving components -> {out}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--dirs", type=int, default=4)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-sign", type=float, default=0.8)
    ap.add_argument("--ratio-lo", type=float, default=0.5)
    ap.add_argument("--ratio-hi", type=float, default=2.0)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    r = run(MLConfig.load(a.config, a.set), a.cache, a.out, a.n, a.dirs, a.step, a.seed, a.min_sign, a.ratio_lo,
            a.ratio_hi)
    sys.exit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
