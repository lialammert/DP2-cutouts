# shape_proxy_check.py
# Anna Preto
# AstroDeep Project
# Mini-check before the shape-aware fine-tunings of B (2026-12-03, Anna: B-Jacobienne, B-Hermite): are the JAX
# derivatives of the training's differentiable ellipticity (deblend/shape_proxy.py) those of ngmix, with the same true
# PSF, also for the compact galaxies, and are they numerically sane?
# On a fixed batch of D2 val galaxies of the evaluation cache that have their true Rubin i PSF (psf_bench/eval files):
# the K1 teacher mean z (cache z_teacher_mu), n_dirs random unit directions u (fixed seed) scaled by the population
# std of the latents, s the step along them; images decoded by the frozen K2 (Rubin i).
#   JAX      the exact directional derivative de/ds = J_e(z) (pop * u) (jax.jvp through K2 and the proxy, the PSF
#            covariance of the true kernel image), and the proxy's own central finite difference at step h (its
#            smoothness);
#   ngmix    central finite differences (e(z + h) - e(z - h)) / 2h at steps h and h / 2 (psf_benchmark.ngmix_shape,
#            the true kernel): their agreement is the numerical stability of the reference.
# Reported overall and by proxy resolution R = 1 - T_psf / T_obs of the base image (compact < 0.3, 0.3-0.6, >= 0.6):
# sign agreement (components that ngmix sees move: |d_ngmix| > min_move), median amplitude ratio |d_jax| / |d_ngmix|
# (vectors), Pearson correlation, the ngmix stability (median |d_h - d_h/2| / |d_h|), the JAX jvp vs JAX finite
# difference agreement, and the gradient sanity: |de/ds| percentiles, non-finite values, the cases where the
# PSF-corrected trace hits its floor (shape_proxy.MIN_TRACE).
# Pass (all galaxies): sign >= --min-sign, median ratio in [--ratio-lo, --ratio-hi], corr >= --min-corr, no non-finite
# derivative, p99(|de/ds|) <= --max-tail x the median; the per-resolution numbers are reported to decide whether the
# training should ignore the unresolved galaxies (deblend.<stage>.min_resolution). Exit 0 if it passes, 1 otherwise.
# Usage: python scripts/inspect/shape_proxy_check.py <ML config> --cache DIR_AB_PREDICT --out FILE.json
#        [--n 64] [--dirs 4] [--step 0.25] [--set KEY=VALUE ...]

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
RES_BINS = ((0.0, 0.3, "compact R < 0.3"), (0.3, 0.6, "0.3 <= R < 0.6"), (0.6, 9.0, "R >= 0.6"), (-9.0, 9.0, "all"))


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def compare(dj, dn, dn2, djfd, min_move):
    # dj, dn, dn2, djfd (m, 2): JAX jvp, ngmix FD at h and h/2, JAX FD at h
    ok = np.isfinite(dj).all(-1) & np.isfinite(dn).all(-1)
    comp = ok[:, None] & (np.abs(dn) > min_move)
    vm = ok & (np.linalg.norm(dn, axis=-1) > min_move)
    ratio = np.linalg.norm(dj, axis=-1)[vm] / np.linalg.norm(dn, axis=-1)[vm]
    st = ok & np.isfinite(dn2).all(-1) & (np.linalg.norm(dn, axis=-1) > min_move)
    stab = np.linalg.norm(dn - dn2, axis=-1)[st] / np.linalg.norm(dn, axis=-1)[st]
    sm = ok & np.isfinite(djfd).all(-1) & (np.linalg.norm(dj, axis=-1) > 1e-6)
    smooth = np.linalg.norm(dj - djfd, axis=-1)[sm] / np.linalg.norm(dj, axis=-1)[sm]
    a, b = dj[ok].ravel(), dn[ok].ravel()
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else None  # noqa: E731
    nj = np.linalg.norm(dj[np.isfinite(dj).all(-1)], axis=-1)
    return dict(n_pairs=int(ok.sum()), n_moving_components=int(comp.sum()),
                sign_agreement=float(np.mean(np.sign(dj[comp]) == np.sign(dn[comp]))) if comp.any() else None,
                ratio_median=q(ratio, 50), ratio_q16=q(ratio, 16), ratio_q84=q(ratio, 84),
                corr=float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else None,
                ngmix_stability_median=q(stab, 50), ngmix_stability_q84=q(stab, 84),
                jax_jvp_vs_fd_median=q(smooth, 50), jax_jvp_vs_fd_q84=q(smooth, 84),
                deriv_norm_median=q(nj, 50), deriv_norm_p99=q(nj, 99),
                deriv_norm_max=float(np.max(nj)) if len(nj) else None,
                jax_nonfinite=int((~np.isfinite(dj).all(-1)).sum()), ngmix_failures=int((~np.isfinite(dn).all(-1)).sum()))


def run(cfg, cache, out, n=64, n_dirs=4, step=0.25, seed=0, min_sign=0.8, ratio_lo=0.5, ratio_hi=2.0, min_corr=0.7,
        max_tail=20.0, min_move=0.005, psf_dir=None, split="val"):
    import jax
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
    note(f"{len(rows)} D2 {split} galaxies with their true Rubin i PSF")
    ds = data.D2Batches(cfg, split, len(rows), False, indices=rows, fields=("blend",))
    x, _ = ds[0]
    order = {int(r): k for k, r in enumerate(np.asarray(ds.rows(0)))}
    cond = None if x.get("x_psf") is None else np.asarray(x["x_psf"])[[order[int(r)] for r in rows]]
    n_r, b_r, _ = train.sizes(cfg)
    d = int(cfg["deblend"]["latent_dim"])
    dec = train.load_decoder(run_dir(cfg, "k2") / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    sr = jnp.asarray(np.asarray(data.load_norm_stats(cfg)["rubin"]["scale"], np.float32))
    ib = list(cfg["rubin"]["bands"]).index("i")
    kern = np.stack([psfs[(tag, int(r))][0] for r in rows]).astype(np.float32)
    P = sp.psf_cov_from_image(jnp.asarray(kern))
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(len(rows), n_dirs, d)).astype(np.float32)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    v = u * pop[None, None]                                  # direction per unit step s (population-std units)
    m = len(rows) * n_dirs
    zr, vr = np.repeat(z, n_dirs, 0), v.reshape(m, d)
    cr = None if cond is None else jnp.asarray(np.repeat(cond, n_dirs, 0))
    Pr = jnp.repeat(P, n_dirs, 0)

    def image(zz, cc):
        return (dec(zz, cond=cc) * sr)[..., ib]

    def e_fn(zz):
        return sp.ellipticity(image(zz, cr), Pr)
    _, dj = jax.jvp(e_fn, (jnp.asarray(zr),), (jnp.asarray(vr),))
    dj = np.asarray(dj)
    h = float(step)
    djfd = (np.asarray(e_fn(jnp.asarray(zr + h * vr))) - np.asarray(e_fn(jnp.asarray(zr - h * vr)))) / (2 * h)
    base = image(jnp.asarray(z), None if cond is None else jnp.asarray(cond))
    R = np.asarray(sp.resolution(base, P))
    floor = np.asarray(sp.floored(base, P))
    note("JAX derivatives done")
    # ngmix: central differences at h and h / 2, the weight of the evaluation (median Rubin i inverse variance)
    rw = c["rubin_w"][pick][..., ib].astype(np.float64)
    wlev = np.array([np.median(w[w > 0]) if (w > 0).any() else 1.0 for w in rw])
    ctr = ((n_r - 1) / 2.0,) * 2
    en = {}
    for sgn, hh in ((1, h), (-1, h), (1, h / 2), (-1, h / 2)):
        im = np.asarray(image(jnp.asarray(zr + sgn * hh * vr), cr))
        e = np.full((m, 2), np.nan)
        for j in range(m):
            gi = j // n_dirs
            e1, e2, _ = pb.ngmix_shape(im[j], np.full(im[j].shape, wlev[gi]), ctr, kern[gi],
                                       1000 * int(rows[gi]) + j % n_dirs)
            e[j] = (e1, e2)
        en[(sgn, hh)] = e
    note("ngmix done")
    dn = (en[(1, h)] - en[(-1, h)]) / (2 * h)
    dn2 = (en[(1, h / 2)] - en[(-1, h / 2)]) / h
    Rr, fr = np.repeat(R, n_dirs), np.repeat(floor, n_dirs)
    res = dict(n_galaxies=int(len(rows)), n_dirs=int(n_dirs), step_pop_std=h, min_move=float(min_move),
               resolution_quantiles=[float(np.percentile(R, p)) for p in (5, 25, 50, 75, 95)],
               trace_floor_hits=int(floor.sum()), bins={})
    for lo, hi, lab in RES_BINS:
        s = (Rr >= lo) & (Rr < hi)
        r_ = compare(dj[s], dn[s], dn2[s], djfd[s], float(min_move)) if s.any() else dict(n_pairs=0)
        r_["n_galaxies"] = int(((R >= lo) & (R < hi)).sum())
        r_["trace_floor_hits"] = int(((R >= lo) & (R < hi) & floor).sum())
        res["bins"][lab] = r_
    a = res["bins"]["all"]
    checks = dict(sign=a.get("sign_agreement") is not None and a["sign_agreement"] >= min_sign,
                  ratio=a.get("ratio_median") is not None and ratio_lo <= a["ratio_median"] <= ratio_hi,
                  corr=a.get("corr") is not None and a["corr"] >= min_corr,
                  finite=a.get("jax_nonfinite", 1) == 0,
                  tail=a.get("deriv_norm_p99") is not None and a["deriv_norm_p99"] <= max_tail * a["deriv_norm_median"])
    res["checks"] = checks
    res["passed"] = bool(all(checks.values()))
    res["thresholds"] = dict(min_sign=min_sign, ratio=[ratio_lo, ratio_hi], min_corr=min_corr, max_tail=max_tail)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1))
    for lab, r_ in res["bins"].items():
        f = lambda k: "n/a" if r_.get(k) is None else f"{r_[k]:.3f}"  # noqa: E731
        note(f"{lab:16s} gal {r_['n_galaxies']:3d} | sign {f('sign_agreement')} ratio {f('ratio_median')} "
             f"[{f('ratio_q16')}, {f('ratio_q84')}] corr {f('corr')} | ngmix h vs h/2 {f('ngmix_stability_median')} | "
             f"jvp vs JAX FD {f('jax_jvp_vs_fd_median')} | |de/ds| med {f('deriv_norm_median')} p99 "
             f"{f('deriv_norm_p99')} max {f('deriv_norm_max')} | floor {r_.get('trace_floor_hits')} "
             f"nonfinite {r_.get('jax_nonfinite')}")
    note(("PASSED" if res["passed"] else "FAILED") + f" {checks} -> {out}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--dirs", type=int, default=4)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-sign", type=float, default=0.8)
    ap.add_argument("--ratio-lo", type=float, default=0.5)
    ap.add_argument("--ratio-hi", type=float, default=2.0)
    ap.add_argument("--min-corr", type=float, default=0.7)
    ap.add_argument("--max-tail", type=float, default=20.0)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    r = run(MLConfig.load(a.config, a.set), a.cache, a.out, a.n, a.dirs, a.step, a.seed, a.min_sign, a.ratio_lo,
            a.ratio_hi, a.min_corr, a.max_tail)
    sys.exit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
