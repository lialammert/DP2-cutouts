# vis_psf_proxy_check.py
# Anna Preto
# AstroDeep Project
# Check before K1'-Shape-PSF (2026-12-03, Anna): is the training's PSF-corrected VIS ellipticity (shape_proxy.
# psf_corrected_masked: masked weighted moments, unweighted, minus the covariance of the MEAN real VIS PSF) close to
# ngmix with each galaxy's OWN true VIS PSF, in value and in its derivatives? On the evaluation cache's galaxies that
# have their true VIS PSF (psf_bench/eval/vis_psf_eval.npz), D2 val and D1 test:
#   values       on the observed VIS target (vis_raw, the training's target weights vis_w_target: neighbours out):
#                JAX with the mean PSF against ngmix with the own PSF (R^2, slope, correlation, bias), and against
#                JAX with the own PSF (the error of using the mean PSF), by resolution R = 1 - T_psf / T_obs;
#   derivatives  K1' (runs.k1d) decoding of the cached teacher mean z, n_dirs unit latent directions scaled by the
#                population std: the JAX jvp (mean PSF, the target's mask) against ngmix central differences (own PSF,
#                the same mask as weight) at h and h / 2 (their agreement = ngmix's stability), shape_proxy_check.
#                compare: sign agreement, |d_jax| / |d_ngmix|, correlation, tails, by resolution.
# Selection as in training: aperture S/N >= --min-snr, <= 50 % of the Gaussian weight masked, valid corrections.
# Pass, on the galaxies the training supervises (base resolution R >= --min-res): derivatives sign >= 0.8, median
# ratio in [0.5, 2], correlation >= 0.7 on the pairs where ngmix is numerically stable (|d_h - d_h/2| / |d_h| <=
# --max-ngmix-instability: job 1175654, 2026-12-03, a few ngmix fits jumping between solutions gave Pearson 0.34 on
# D1 with 94 % sign agreement; the plain Pearson and the Spearman correlations are reported too), finite, p99 <= 20 x
# median; values corr(JAX mean PSF, ngmix own PSF) >= --min-value-corr for R >= --min-res on both sets. Per-pair
# derivatives in <out>_pairs.npz. Exit 0 if it passes, 1 otherwise.
# Usage: python scripts/inspect/vis_psf_proxy_check.py <ML config> --cache DIR_AB_PREDICT --out FILE.json
#        [--n-values 400] [--n 64] [--dirs 4] [--step 0.25] [--min-res 0.3] [--set KEY=VALUE ...]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()
RES_BINS = ((0.0, 0.3, "R < 0.3"), (0.3, 0.6, "0.3 <= R < 0.6"), (0.6, 9.0, "R >= 0.6"), (-9.0, 9.0, "all"))


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def rel(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10:
        return dict(n=int(len(x)))
    from scipy.stats import theilslopes
    ss = np.sum((y - y.mean()) ** 2)
    return dict(n=int(len(x)), R2=float(1 - np.sum((y - x) ** 2) / ss) if ss > 0 else None,
                corr=float(np.corrcoef(x, y)[0, 1]), slope=float(theilslopes(y, x)[0]), bias=float(np.mean(x - y)),
                rmse=float(np.sqrt(np.mean((x - y) ** 2))))


def run(cfg, cache, out, n_values=400, n=64, n_dirs=4, step=0.25, min_res=0.3, min_snr=20.0, sigma_w=6.0, seed=0,
        min_sign=0.8, ratio_lo=0.5, ratio_hi=2.0, min_corr=0.7, max_tail=20.0, min_move=0.005, min_value_corr=0.7,
        max_ngmix_instability=0.2, psf_dir=None, workers=None, sets=(("d2", "val"), ("d1", "test")), dec_stage="k1d"):
    import jax
    import jax.numpy as jnp

    import k1d_robustness as kr
    import psf_eval as pe
    from shape_proxy_check import compare
    from dp2_cutouts.deblend import data, shape_proxy as sp, train
    from dp2_cutouts.deblend.campaign import run_dir
    d_eval = Path(psf_dir) if psf_dir else Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval"
    psfs = pe.psf_maps(d_eval)
    mpsf, Pm, n_psf = sp.vis_mean_psf(d_eval / "vis_psf_eval.npz", sigma_w)
    note(f"mean real VIS PSF of {n_psf} PSFs, covariance {np.round(Pm, 4).tolist()} px^2")
    workers = int(workers or os.environ.get("SLURM_CPUS_PER_TASK") or 4)
    _, _, n_e = train.sizes(cfg)
    dl = int(cfg["deblend"]["latent_dim"])
    rk = run_dir(cfg, dec_stage)
    dec = train.load_decoder(rk / "decoder_best.weights.h5", n_e, 1, dl)
    se = jnp.asarray(np.asarray(data.load_norm_stats(cfg)["euclid"]["scale"], np.float32))
    res = dict(mean_psf=dict(n=n_psf, cov=np.asarray(Pm).tolist()), sigma_w=float(sigma_w), min_res=float(min_res),
               min_snr=float(min_snr), decoder=str(rk), sets={})
    checks = {}
    pairs = {}
    rng = np.random.default_rng(seed)
    for dset, split in sets:
        p = ac.cache_path(cache, dset, split)
        if not p.exists():
            note(f"{p} missing: {dset} skipped")
            continue
        tag = f"{dset}_{split}"
        c = np.load(p)
        rows_all = c["rows"].astype(np.int64)
        idx = np.array([i for i, r in enumerate(rows_all) if (tag, int(r)) in psfs][:int(n_values)], int)
        rows = rows_all[idx]
        obs = np.nan_to_num(c["vis_raw"][idx]).astype(np.float32)
        w = np.asarray(c["vis_w_target"][idx], np.float32)
        mask = (w > 0).astype(np.float32)
        te = c["pos_t_e"][idx]
        kv = np.stack([psfs[(tag, int(r))][1] for r in rows]).astype(np.float32)
        Po = np.asarray(sp.psf_cov_from_image(jnp.asarray(kv), sigma_w))
        e_m, t_m, R_m, ok_m = (np.asarray(a) for a in sp.psf_corrected_masked(jnp.asarray(obs), jnp.asarray(mask),
                                                                                 jnp.asarray(Pm), sigma_w))
        e_o, _, _, ok_o = (np.asarray(a) for a in sp.psf_corrected_masked(jnp.asarray(obs), jnp.asarray(mask),
                                                                           jnp.asarray(Po), sigma_w))
        snr = np.asarray(sp.aperture_snr(jnp.asarray(obs), jnp.asarray(w), sigma_w))
        frac = np.asarray(sp.masked_weight_fraction(jnp.asarray(mask), sigma_w))
        jobs = [("obs", int(i), obs[i], np.where(w[i] > 0, w[i], 0.0), te[i], kv[i], int(rows[i]))
                for i in range(len(rows))]
        en = np.full((len(rows), 2), np.nan)
        for _, i, e1, e2 in kr._map(jobs, workers):
            en[i] = (e1, e2)
        base = (snr >= min_snr) & (frac <= 0.5) & ok_m & ok_o & (t_m > sp.MIN_TRACE_VIS) & \
            (np.hypot(*e_m.T) < 1) & np.isfinite(en).all(1)
        r = dict(n=int(len(rows)), selected=int(base.sum()),
                 resolution_quantiles=[float(np.percentile(R_m[base], q)) for q in (5, 25, 50, 75, 95)]
                 if base.any() else None, values={})
        for lo, hi, lab in RES_BINS:
            s = base & (R_m >= lo) & (R_m < hi)
            r["values"][lab] = {"n": int(s.sum()),
                                "JAX mean PSF vs ngmix own PSF": {q: rel(e_m[s, j], en[s, j])
                                                                  for j, q in enumerate(("e1", "e2"))},
                                "JAX mean PSF vs JAX own PSF": {q: rel(e_m[s, j], e_o[s, j])
                                                                for j, q in enumerate(("e1", "e2"))},
                                "JAX own PSF vs ngmix own PSF": {q: rel(e_o[s, j], en[s, j])
                                                                 for j, q in enumerate(("e1", "e2"))}}
        s = base & (R_m >= min_res)
        vc = [rel(e_m[s, j], en[s, j]).get("corr") for j in (0, 1)]
        checks[f"values_{dset}"] = all(v is not None and v >= min_value_corr for v in vc)
        note(f"{tag}: {base.sum()} selected; JAX mean PSF vs ngmix own PSF (R >= {min_res}) corr "
             f"{vc}; mean vs own PSF (JAX) e1 R2 "
             f"{r['values']['all']['JAX mean PSF vs JAX own PSF']['e1'].get('R2')}")
        # derivatives through the K1' decoder at the teacher mean, on the first n selected galaxies
        pick = np.flatnonzero(s)[:int(n)]
        if len(pick):
            z = c["z_teacher_mu"][idx][pick].astype(np.float32)
            pop = np.std(c["z_teacher_mu"].astype(np.float32), axis=0)
            u = rng.normal(size=(len(pick), n_dirs, dl)).astype(np.float32)
            u /= np.linalg.norm(u, axis=-1, keepdims=True)
            m_ = len(pick) * n_dirs
            zr, vr = np.repeat(z, n_dirs, 0), (u * pop[None, None]).reshape(m_, dl)
            mk = jnp.asarray(np.repeat(mask[pick], n_dirs, 0))

            def image(zz):
                return (dec(zz) * se)[..., 0]

            def e_fn(zz):
                return sp.psf_corrected_masked(image(zz), mk, jnp.asarray(Pm), sigma_w)[0]
            _, dj = jax.jvp(e_fn, (jnp.asarray(zr),), (jnp.asarray(vr),))
            dj = np.asarray(dj)
            h = float(step)
            djfd = (np.asarray(e_fn(jnp.asarray(zr + h * vr))) - np.asarray(e_fn(jnp.asarray(zr - h * vr)))) / (2 * h)
            bimg = image(jnp.asarray(z))
            Rb = np.asarray(sp.psf_corrected_masked(bimg, jnp.asarray(mask[pick]), jnp.asarray(Pm), sigma_w)[2])
            lev = np.array([np.median(w[i][w[i] > 0]) if (w[i] > 0).any() else 1.0 for i in pick])
            en2 = {}
            for sgn, hh in ((1, h), (-1, h), (1, h / 2), (-1, h / 2)):
                im = np.asarray(image(jnp.asarray(zr + sgn * hh * vr)))
                jobs = []
                for j in range(m_):
                    g = j // n_dirs
                    i = pick[g]
                    jobs.append(("d", j, im[j], lev[g] * mask[i], te[i], kv[i], 1000 * int(rows[i]) + j % n_dirs))
                e = np.full((m_, 2), np.nan)
                for _, j, e1, e2 in kr._map(jobs, workers):
                    e[j] = (e1, e2)
                en2[(sgn, hh)] = e
            dn = (en2[(1, h)] - en2[(-1, h)]) / (2 * h)
            dn2 = (en2[(1, h / 2)] - en2[(-1, h / 2)]) / h
            Rr = np.repeat(Rb, n_dirs)
            pairs.update({f"{tag}__dj": dj, f"{tag}__dn": dn, f"{tag}__dn2": dn2, f"{tag}__R": Rr})
            # ngmix's own numerical stability per pair: |d_h - d_h/2| / |d_h|
            inst = np.linalg.norm(dn - dn2, axis=-1) / np.maximum(np.linalg.norm(dn, axis=-1), 1e-12)
            stable = np.isfinite(inst) & (inst <= float(max_ngmix_instability))
            r["derivatives"] = {}
            for lo, hi, lab in list(RES_BINS) + [(float(min_res), 9.0, "supervised")]:
                ss = (Rr >= lo) & (Rr < hi)
                d_ = compare(dj[ss], dn[ss], dn2[ss], djfd[ss], float(min_move)) if ss.any() else dict(n_pairs=0)
                fin = np.isfinite(dj).all(-1) & np.isfinite(dn).all(-1)
                st_ = ss & stable & fin
                a_, b_ = dj[st_].ravel(), dn[st_].ravel()
                d_["n_ngmix_stable"] = int(st_.sum())
                d_["corr_ngmix_stable"] = (float(np.corrcoef(a_, b_)[0, 1])
                                           if len(a_) > 2 and np.std(a_) > 0 and np.std(b_) > 0 else None)
                ok_ = ss & fin
                if ok_.sum() > 2:
                    from scipy.stats import spearmanr
                    d_["spearman"] = float(spearmanr(dj[ok_].ravel(), dn[ok_].ravel())[0])
                r["derivatives"][lab] = d_
            a = dict(r["derivatives"]["supervised"])
            a["corr"] = a.get("corr_ngmix_stable")
            checks[f"deriv_{dset}"] = bool(
                a.get("sign_agreement") is not None and a["sign_agreement"] >= min_sign and
                a.get("ratio_median") is not None and ratio_lo <= a["ratio_median"] <= ratio_hi and
                a.get("corr") is not None and a["corr"] >= min_corr and a.get("jax_nonfinite", 1) == 0 and
                a.get("deriv_norm_p99") is not None and a["deriv_norm_p99"] <= max_tail * a["deriv_norm_median"])
            for lab, d_ in r["derivatives"].items():
                f = lambda k: "n/a" if d_.get(k) is None else f"{d_[k]:.3f}"  # noqa: E731
                note(f"{tag} derivatives {lab:15s} pairs {d_.get('n_pairs')} | sign {f('sign_agreement')} ratio "
                     f"{f('ratio_median')} corr {f('corr')} (ngmix-stable {f('corr_ngmix_stable')} on "
                     f"{d_.get('n_ngmix_stable')} pairs; Spearman {f('spearman')}) | ngmix h vs h/2 "
                     f"{f('ngmix_stability_median')} | jvp vs "
                     f"JAX FD {f('jax_jvp_vs_fd_median')} | |de/ds| med {f('deriv_norm_median')} p99 "
                     f"{f('deriv_norm_p99')}")
        else:
            checks[f"deriv_{dset}"] = False
        res["sets"][tag] = r
    res["checks"] = checks
    res["passed"] = bool(checks) and bool(all(checks.values()))
    res["thresholds"] = dict(min_sign=min_sign, ratio=[ratio_lo, ratio_hi], min_corr=min_corr, max_tail=max_tail,
                             min_value_corr=min_value_corr, max_ngmix_instability=float(max_ngmix_instability))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    if pairs:
        np.savez_compressed(str(Path(out).with_suffix("")) + "_pairs.npz", **pairs)
    note(("PASSED" if res["passed"] else "FAILED") + f" {checks} -> {out}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-values", type=int, default=400)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--dirs", type=int, default=4)
    ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--min-res", type=float, default=0.3)
    ap.add_argument("--min-snr", type=float, default=20.0)
    ap.add_argument("--min-value-corr", type=float, default=0.7)
    ap.add_argument("--max-ngmix-instability", type=float, default=0.2)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    r = run(MLConfig.load(a.config, a.set), a.cache, a.out, a.n_values, a.n, a.dirs, a.step, a.min_res, a.min_snr,
            min_value_corr=a.min_value_corr, max_ngmix_instability=a.max_ngmix_instability)
    sys.exit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
