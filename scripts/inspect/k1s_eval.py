# k1s_eval.py
# Anna Preto
# AstroDeep Project
# K1'-Shape evaluation (2026-12-03, Anna): does the morphological supervision of K1' put more shape information into
# the LATENT, or only make the decoder render shapes better? Several Euclid VAEs (K1', the K1'-FT control, K1'-Shape;
# each read with its own encoder and VIS decoder) on the same galaxies: the D1 test and D2 val rows of an ab_predict
# cache (the B' evaluation's), or random samples.
#   inputs     D1: the isolated VIS stamp; D2: the whole VIS blend (scene, K1''s / B''s input) and the masked central
#              (the companion's segment sky-filled), both against the masked central target;
#   targets    measured on the OBSERVED VIS target (D1 stamp, D2 masked central) with the raw masked weighted moments
#              of the training term (shape_proxy.masked_moments, sigma_w VIS px, the valid pixels w > 0: neighbours
#              out): e1, e2, log trace, centroid (dx, dy from the stamp centre), log weighted flux; aperture S/N;
#   decoder    the VAE's decoding of mu, the same moments with the same mask: R^2, RMSE, slope against the observed
#              ones; chi2 per valid pixel;
#   probes     ridge (k-fold CV) and one-hidden-layer MLP (encoder_probes.ridge / mlp) from mu (32-D) to the
#              targets, fitted on half of D1 (aperture S/N >= min_snr), tested on the other half and on D2 (scene and
#              masked inputs): R^2 per target. Better probes = information present in the latent, decoder aside;
#   robustness R^2 of mu(scene) against mu(masked) per dimension (k1d_robustness.latent_stats), and the decoded
#              shapes of both inputs against each other and against the observed central;
#   ngmix      the true PSFs of psf_bench/eval (when there): decodings of mu (D1, D2 scene, D2 masked) and the
#              observed targets;
#   Rubin access (2026-12-03, Anna: a latent richer in morphology is not necessarily easier to predict from Rubin):
#              features of the frozen Rubin VAE encoder (runs.rubin_vae: flat8 map flattened + PSF scalars) of the
#              Rubin image of the same galaxies (D1 isolated, D2 blend); within each set, on a train half: standardised
#              (near-constant features dropped), PCA to 256, ridge to each encoder's standardised mu (D1 isolated, D2
#              whole-blend input = B''s teacher) and to the raw (e1, e2, log trace) of its own VIS decoding; held-out
#              R^2 on the other half (mean and variance-weighted over the latent dimensions). A linear, frozen-feature
#              proxy of what B can learn, not B itself;
#   paired bootstrap (2000) of R^2 and RMSE differences against the first encoder listed, same galaxies.
# Writes <deblend>/diagnostics/k1s_eval/<tag>.json (and per-galaxy <tag>.npz).
# Usage: python scripts/inspect/k1s_eval.py <ML config> --encoders "K1'=dbl4_k1d,K1'-FT=dbl4_k1ft,K1'-Shape=dbl4_k1shape"
#        [--cache DIR_AB_PREDICT] [--n 3000] [--min-snr 20] [--tag NAME] [--no-ngmix]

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
TARGETS = ("e1", "e2", "log_trace", "dx", "dy", "log_flux")


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def _n(v):
    from keras import ops
    return np.asarray(ops.convert_to_numpy(v))


def load_views(cfg, rows1, rows2, chunk=64):
    # the encoder inputs and VIS targets / weights of every row: D1 isolated; D2 scene and masked central
    from dp2_cutouts.deblend import data
    v = {}
    if rows1 is not None and len(rows1):
        ds = data.D1Batches(cfg, SPLIT1[0], chunk, False, indices=rows1, fields=("euclid",))
        acc = {k: [] for k in ("in", "target", "w", "rows")}
        for i in range(len(ds)):
            x, _ = ds[i]
            acc["in"].append(np.asarray(x["e_in"], np.float32))
            acc["target"].append(np.asarray(x["e_flux"])[..., 0])
            acc["w"].append(np.asarray(x["e_w"])[..., 0])
            acc["rows"].append(np.asarray(ds.rows(i), np.int64))
        v["d1"] = {k: np.concatenate(a) for k, a in acc.items()}
    if rows2 is not None and len(rows2):
        a = data.D2Batches(cfg, "val", chunk, False, indices=rows2, fields=("euclid",), hr=True)
        b = data.D2Batches(cfg, "val", chunk, False, indices=rows2, fields=("euclid",))
        acc = {k: [] for k in ("in_scene", "in_masked", "target", "w", "scene_w", "rows")}
        for i in range(len(a)):
            xa, _ = a[i]
            xb, _ = b[i]
            assert np.array_equal(a.rows(i), b.rows(i))
            acc["in_scene"].append(np.asarray(xa["e_in"], np.float32))
            acc["in_masked"].append(np.asarray(xb["e_in"], np.float32))
            acc["target"].append(np.asarray(xb["e_flux"])[..., 0])
            acc["w"].append(np.asarray(xb["e_w"])[..., 0])
            acc["scene_w"].append(np.asarray(xa["e_scene_w"])[..., 0])
            acc["rows"].append(np.asarray(a.rows(i), np.int64))
        v["d2"] = {k: np.concatenate(a_) for k, a_ in acc.items()}
    return v


SPLIT1 = ["test"]


def moments(img, w, sigma_w, chunk=256):
    # raw masked weighted moments (the training term's): e1, e2, log trace, dx, dy, log |flux|; aperture S/N of img
    # given w (meaningful on the observation); masked share of the Gaussian weight
    import jax.numpy as jnp

    from dp2_cutouts.deblend import shape_proxy as sp
    out = {k: [] for k in TARGETS + ("snr", "masked")}
    n = img.shape[-1]
    for s in range(0, len(img), chunk):
        im, ww = jnp.asarray(img[s:s + chunk], jnp.float32), jnp.asarray(w[s:s + chunk], jnp.float32)
        m = (ww > 0).astype(jnp.float32)
        c, q, f = sp.masked_moments(im, m, sigma_w)
        q, c, f = np.asarray(q, np.float64), np.asarray(c, np.float64), np.asarray(f, np.float64)
        tr = q[:, 0, 0] + q[:, 1, 1]
        ok = (tr > 1e-3) & (f > 0)
        trs = np.where(ok, tr, np.nan)
        out["e1"].append((q[:, 0, 0] - q[:, 1, 1]) / trs)
        out["e2"].append(2 * q[:, 0, 1] / trs)
        out["log_trace"].append(np.log(trs))
        out["dx"].append(np.where(ok, c[:, 0] - (n - 1) / 2.0, np.nan))
        out["dy"].append(np.where(ok, c[:, 1] - (n - 1) / 2.0, np.nan))
        out["log_flux"].append(np.log(np.where(ok, f, np.nan)))
        out["snr"].append(np.asarray(sp.aperture_snr(im, ww, sigma_w), np.float64))
        out["masked"].append(np.asarray(sp.masked_weight_fraction(m, sigma_w), np.float64))
    return {k: np.concatenate(v) for k, v in out.items()}


def tmat(mo):
    return np.stack([mo[k] for k in TARGETS], 1)


def rel(x, y):
    # predictions x against references y: n, R^2 (against the identity), RMSE, Theil-Sen slope, intercept
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 15:
        return dict(n=int(len(x)))
    from scipy.stats import theilslopes
    ss = np.sum((y - y.mean()) ** 2)
    return dict(n=int(len(x)), R2=float(1 - np.sum((y - x) ** 2) / ss) if ss > 0 else None,
                rmse=float(np.sqrt(np.mean((y - x) ** 2))), slope=float(theilslopes(y, x)[0]),
                bias=float(np.mean(x - y)))


def paired(xa, xb, y, rng, nb=2000):
    # paired bootstrap of R^2(a) - R^2(b) and RMSE(a) - RMSE(b) on the same galaxies: value, 2.5 %, 97.5 %
    ok = np.isfinite(xa) & np.isfinite(xb) & np.isfinite(y)
    xa, xb, y = xa[ok], xb[ok], y[ok]
    if len(y) < 20:
        return None
    i = rng.integers(0, len(y), (nb, len(y)))
    yb = y[i]
    ss = np.sum((yb - yb.mean(1, keepdims=True)) ** 2, 1)
    d_r2 = (np.sum((yb - xb[i]) ** 2, 1) - np.sum((yb - xa[i]) ** 2, 1)) / ss
    d_rm = np.sqrt(np.mean((yb - xa[i]) ** 2, 1)) - np.sqrt(np.mean((yb - xb[i]) ** 2, 1))
    f_r2 = (np.sum((y - xb) ** 2) - np.sum((y - xa) ** 2)) / np.sum((y - y.mean()) ** 2)
    f_rm = np.sqrt(np.mean((y - xa) ** 2)) - np.sqrt(np.mean((y - xb) ** 2))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return dict(dR2=[float(f_r2)] + q(d_r2), dRMSE=[float(f_rm)] + q(d_rm))


def encode(enc, x, chunk=128):
    mus, lvs = [], []
    for s in range(0, len(x), chunk):
        mu, lv = enc(x[s:s + chunk], training=False)
        mus.append(_n(mu))
        lvs.append(_n(lv))
    return np.concatenate(mus), np.concatenate(lvs)


PSFS = {}


def _fit(images, weights, rows, key, workers, kr):
    # ngmix with the true VIS PSF of each row (psf_eval.psf_maps), k1d_robustness's process pool
    maps = PSFS["maps"]
    out = {name: np.full((len(rows), 2), np.nan) for name in images}
    jobs = []
    for i, r in enumerate(rows):
        k = (key, int(r))
        if k not in maps:
            continue
        _, kv = maps[k]
        n_e = next(iter(images.values())).shape[-1]
        ce = ((n_e - 1) / 2,) * 2
        ww = np.where(weights[i] > 0, weights[i], 0.0)
        for name, img in images.items():
            jobs.append((name, int(i), img[i], ww, ce, kv, int(r)))
    for name, i, e1, e2 in kr._map(jobs, workers):
        out[name][i] = (e1, e2)
    return out


def rubin_features(cfg, rows1, rows2, chunk=64):
    # frozen Rubin VAE encoder features (flatten + PSF) of the D1 isolated and D2 blend Rubin images of the rows
    # -> (H1, H2) or None without a Rubin VAE (access_fit reduces and probes them within each set)
    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.campaign import run_dir
    rr = run_dir(cfg, "rubin_vae")
    if not (rr / "encoder_best.weights.h5").exists():
        note(f"no Rubin VAE at {rr}: Rubin access skipped")
        return None
    enc = train.load_rubin_encoder(cfg, rr, int(cfg["deblend"]["latent_dim"]))
    out = []
    for ds, key in ((data.D1Batches(cfg, SPLIT1[0], chunk, False, indices=rows1, fields=("rubin",)), "r"),
                    (data.D2Batches(cfg, "val", chunk, False, indices=rows2, fields=("blend",)), "x")):
        hs, rs = [], []
        for i in range(len(ds)):
            x, _ = ds[i]
            h = enc.embed(np.asarray(x[f"{key}_in"], np.float32), cond=x.get(f"{key}_psf"), training=False)
            hs.append(_n(h).reshape(len(_n(h)), -1))
            rs.append(np.asarray(ds.rows(i), np.int64))
        out.append((np.concatenate(hs).astype(np.float64), np.concatenate(rs)))
    (H1, r1), (H2, r2) = out
    assert np.array_equal(r1, rows1) and np.array_equal(r2, rows2)
    return H1, H2


def access_fit(H, tr, te, Y, k=256):
    # Rubin access within one data set (2026-12-03, job 1177546: features standardised on D1 isolated galaxies and
    # applied to D2 blends exploded on the near-constant features, R^2 ~ -6e4): standardisation, dropping the
    # near-constant features (std < 1e-3 x the median std), PCA to k and ridge, all fitted on the train rows tr of the
    # same set only -> predictions on the te rows (len(te.sum()), Y.shape[1])
    import encoder_probes as ep
    mu, sd = H[tr].mean(0), H[tr].std(0)
    keep = np.isfinite(sd) & (sd > 1e-3 * np.median(sd[sd > 0]))
    Z = (H[:, keep] - mu[keep]) / sd[keep]
    _, sv, vt = np.linalg.svd(Z[tr], full_matrices=False)
    kk = min(int(k), vt.shape[0])
    F = Z @ vt[:kk].T
    F = F / F[tr].std(0).mean()
    return ep.ridge(F[tr], Y[tr], F[te]), dict(features=int(keep.sum()), pca=kk,
                                               retained=float(np.sum(sv[:kk] ** 2) / np.sum(sv ** 2)))


def run(cfg, encoders, cache=None, n=3000, min_snr=20.0, sigma_w=6.0, tag="k1s_eval", out=None, ngmix=True,
        probes=True, seed=0, rubin_access=True):
    from dp2_cutouts.deblend import data, infer, train
    import encoder_probes as ep
    import k1d_robustness as kr
    od = Path(out or Path(data.deblend_dir(cfg)) / "diagnostics" / "k1s_eval")
    od.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows1 = rows2 = None
    if cache and ac.cache_path(cache, "d1", "test").exists():
        rows1 = np.load(ac.cache_path(cache, "d1", "test"))["rows"].astype(np.int64)[:int(n)]
        SPLIT1[0] = "test"
    if cache and ac.cache_path(cache, "d2", "val").exists():
        rows2 = np.load(ac.cache_path(cache, "d2", "val"))["rows"].astype(np.int64)[:int(n)]
    if rows1 is None:
        SPLIT1[0] = "val"
        st = data.Store(cfg.dataset_dir("d1"), ("split",), shared=True)
        keep, _ = data.d1_keep(cfg, st.meta)
        cand = np.flatnonzero((st.meta["split"] == "val").to_numpy() & keep)
        rows1 = np.sort(rng.choice(cand, min(int(n), len(cand)), replace=False))
    if rows2 is None:
        cand = np.asarray(data.D2Batches(cfg, "val", 64, False, fields=("euclid",)).rows_all, np.int64)
        rows2 = np.sort(rng.choice(cand, min(int(n), len(cand)), replace=False))
    v = load_views(cfg, rows1, rows2)
    note(f"{len(v['d1']['rows'])} D1 {SPLIT1[0]} and {len(v['d2']['rows'])} D2 val galaxies read")
    obs = {h: moments(v[h]["target"], v[h]["w"], sigma_w) for h in ("d1", "d2")}
    sel = {h: (obs[h]["snr"] >= float(min_snr)) & (obs[h]["masked"] <= 0.5) & np.all(np.isfinite(tmat(obs[h])), 1)
           & (obs[h]["e1"] ** 2 + obs[h]["e2"] ** 2 < 1) for h in obs}
    note("selected (aperture S/N >= %g, <= 50 %% of the weight masked): D1 %d, D2 %d" % (min_snr, sel["d1"].sum(),
                                                                                         sel["d2"].sum()))
    # probe split: a fixed half of the selected D1 galaxies trains the probes, the other half tests them
    half = np.random.default_rng(seed + 1).permutation(len(sel["d1"])) < len(sel["d1"]) // 2
    tr1, te1 = sel["d1"] & half, sel["d1"] & ~half
    if ngmix:
        d = Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval"
        if (d / "psf_bands_eval.npz").exists() and (d / "vis_psf_eval.npz").exists():
            import psf_eval as pe
            PSFS["maps"] = pe.psf_maps(d)
        else:
            note("no true-PSF files: ngmix skipped")
            ngmix = False
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK") or 4)
    n_r, b_r, n_e = train.sizes(cfg)
    dl = int(cfg["deblend"]["latent_dim"])
    se = np.asarray(data.load_norm_stats(cfg)["euclid"]["scale"], np.float32)
    root = train.run_dir(cfg, "k1").parent
    res = dict(encoders={}, n_d1=int(len(v["d1"]["rows"])), n_d2=int(len(v["d2"]["rows"])),
               selected=dict(d1=int(sel["d1"].sum()), d2=int(sel["d2"].sum()), probe_train=int(tr1.sum()),
                             probe_test_d1=int(te1.sum())), min_snr=float(min_snr), sigma_w=float(sigma_w),
               targets=list(TARGETS))
    per = {"d1_rows": v["d1"]["rows"], "d2_rows": v["d2"]["rows"], "sel_d1": sel["d1"], "sel_d2": sel["d2"],
           "probe_train": tr1, "obs_d1": tmat(obs["d1"]), "obs_d2": tmat(obs["d2"]),
           "snr_d1": obs["d1"]["snr"], "snr_d2": obs["d2"]["snr"]}
    if ngmix:
        o1 = _fit({"obs": v["d1"]["target"]}, v["d1"]["w"], v["d1"]["rows"], f"d1_{SPLIT1[0]}", workers, kr)["obs"]
        o2 = _fit({"obs": v["d2"]["target"]}, v["d2"]["w"], v["d2"]["rows"], "d2_val", workers, kr)["obs"]
        per["ngmix_obs_d1"], per["ngmix_obs_d2"] = o1, o2
        note(f"ngmix of the observed targets: D1 {np.isfinite(o1[:, 0]).sum()}, D2 {np.isfinite(o2[:, 0]).sum()}")
    views = (("d1", "in"), ("d2_scene", "in_scene"), ("d2_masked", "in_masked"))
    for name, run_name in encoders.items():
        rk = root / run_name
        if not (rk / "encoder_best.weights.h5").exists():
            note(f"{name}: {rk} has no best checkpoint, skipped")
            continue
        enc = train.load_k1_encoder(cfg, rk, dl)
        dec = train.load_decoder(rk / "decoder_best.weights.h5", n_e, 1, dl)
        r = {}
        for vn, key in views:
            h = vn[:2]
            mu, lv = encode(enc, v[h][key])
            img = infer.decode_flat(dec, mu, se)[..., 0]
            w = v[h]["w"]
            npx = np.maximum((w > 0).sum((1, 2)), 1)
            chi2 = (w * (v[h]["target"] - img) ** 2).sum((1, 2)) / npx
            mo = tmat(moments(img, w, sigma_w))
            per[f"{name}|{vn}|mu"], per[f"{name}|{vn}|lv"], per[f"{name}|{vn}|dec"] = mu, lv, mo
            s = sel[h]
            kl = 0.5 * (np.exp(lv) + mu ** 2 - 1 - lv).sum(1)
            r[vn] = dict(chi2_median=float(np.median(chi2[s])), kl_median=float(np.median(kl[s])),
                         active_dims=int(np.sum(np.var(mu[s], 0) > 0.01)),
                         decoded={t: rel(mo[s, j], tmat(obs[h])[s, j]) for j, t in enumerate(TARGETS)})
            if ngmix:
                g = _fit({"dec": img}, w, v[h]["rows"], f"d1_{SPLIT1[0]}" if h == "d1" else "d2_val", workers,
                         kr)["dec"]
                per[f"{name}|{vn}|ngmix"] = g
                ref = per[f"ngmix_obs_{h}"]
                r[vn]["ngmix"] = {q: rel(g[s, j], ref[s, j]) for j, q in enumerate(("e1", "e2"))}
        # latent probes from mu: fitted on the D1 probe half, tested on the other half and on both D2 inputs
        if probes:
            mu1 = per[f"{name}|d1|mu"]
            m0, s0 = mu1[tr1].mean(0), mu1[tr1].std(0) + 1e-6
            Y = tmat(obs["d1"])
            tests = {"d1": (per[f"{name}|d1|mu"], te1, Y), "d2_scene": (per[f"{name}|d2_scene|mu"], sel["d2"],
                                                                        tmat(obs["d2"])),
                     "d2_masked": (per[f"{name}|d2_masked|mu"], sel["d2"], tmat(obs["d2"]))}
            r["probes"] = {}
            for kind, fn in (("ridge", ep.ridge), ("mlp", ep.mlp)):
                X_all = np.concatenate([(tests[k][0] - m0) / s0 for k in tests])
                P_all = fn((mu1[tr1] - m0) / s0, Y[tr1], X_all)
                pos = 0
                for k, (mu_, s_, y_) in tests.items():
                    P = P_all[pos:pos + len(mu_)]
                    pos += len(mu_)
                    per[f"{name}|probe_{kind}|{k}"] = P
                    r["probes"].setdefault(kind, {})[k] = {t: rel(P[s_, j], y_[s_, j]) for j, t in enumerate(TARGETS)}
        st = kr.latent_stats(per[f"{name}|d2_scene|mu"][sel["d2"]], per[f"{name}|d2_scene|lv"][sel["d2"]],
                             per[f"{name}|d2_masked|mu"][sel["d2"]], per[f"{name}|d2_masked|lv"][sel["d2"]])
        a, b = per[f"{name}|d2_scene|dec"], per[f"{name}|d2_masked|dec"]
        r["robustness"] = dict(latent={k: st[k] for k in ("r2_median_over_dims", "dist_in_posterior_sigma_median",
                                                          "dist_in_population_std_median", "kl_scene_median",
                                                          "kl_masked_median")},
                               decoded_scene_vs_masked={t: rel(a[sel["d2"], j], b[sel["d2"], j])
                                                        for j, t in enumerate(TARGETS[:3])})
        res["encoders"][name] = r
        note(f"{name}: decoded e1 R2 D1 {r['d1']['decoded']['e1'].get('R2')}, D2 scene "
             f"{r['d2_scene']['decoded']['e1'].get('R2')}; latent R2 scene vs masked "
             f"{st['r2_median_over_dims']:.3f}"
             + (f"; ridge probe e1 R2 D2 scene {r['probes']['ridge']['d2_scene']['e1'].get('R2')}" if probes else ""))
    # Rubin access: frozen Rubin features -> each encoder's latent and decoded shapes
    feats = rubin_features(cfg, v["d1"]["rows"], v["d2"]["rows"]) if rubin_access else None
    # train / test halves within each set: D1 the probe halves; D2 a fixed half of the selected blends (B learns on
    # blends: the D2 access is fitted on blends, not transferred from isolated galaxies)
    half2 = np.random.default_rng(seed + 2).permutation(len(sel["d2"])) < len(sel["d2"]) // 2
    acc_split = {"d1": (tr1, te1), "d2_scene": (sel["d2"] & half2, sel["d2"] & ~half2)}
    if feats is not None:
        H = {"d1": feats[0], "d2_scene": feats[1]}
        res["rubin_access"] = {}
        for name in res["encoders"]:
            ra = {}
            for vn in ("d1", "d2_scene"):
                tr_, te_ = acc_split[vn]
                mu = per[f"{name}|{vn}|mu"]
                m0, s0 = mu[tr_].mean(0), mu[tr_].std(0) + 1e-6
                Ys = (mu - m0) / s0
                P, info = access_fit(H[vn], tr_, te_, Ys)
                Y = Ys[te_]
                ss = np.sum((Y - Y.mean(0)) ** 2, 0)
                r2 = 1 - np.sum((Y - P) ** 2, 0) / np.maximum(ss, 1e-30)
                per[f"{name}|rubin_access|{vn}|latent"] = P
                Dd_all = per[f"{name}|{vn}|dec"][:, :3]
                Pd, _ = access_fit(H[vn], tr_, te_, Dd_all)
                Dd = Dd_all[te_]
                per[f"{name}|rubin_access|{vn}|decoded"] = Pd
                ra[vn] = dict(latent_R2_mean=float(np.mean(r2)),
                              latent_R2_var_weighted=float(1 - np.sum((Y - P) ** 2) / np.sum(ss)),
                              latent_R2_per_dim=[float(x) for x in r2], n_train=int(tr_.sum()), n_test=int(te_.sum()),
                              features=info,
                              decoded={t: rel(Pd[:, j], Dd[:, j]) for j, t in enumerate(TARGETS[:3])})
            res["rubin_access"][name] = ra
            note(f"{name}: Rubin access latent R2 (var-weighted) D1 {ra['d1']['latent_R2_var_weighted']:.3f}, D2 "
                 f"{ra['d2_scene']['latent_R2_var_weighted']:.3f}; decoded e1 from Rubin D2 "
                 f"{ra['d2_scene']['decoded']['e1'].get('R2')}")
    # paired bootstrap against the first encoder
    names = list(res["encoders"])
    if len(names) > 1:
        ref = names[0]
        res["paired_vs_" + ref] = {}
        for nm in names[1:]:
            pr = {}
            for vn, _ in views:
                h = vn[:2]
                s = sel[h] if vn != "d1" else sel["d1"]
                Y = tmat(obs[h])
                for j, t in enumerate(TARGETS[:3]):
                    pr[f"decoded|{vn}|{t}"] = paired(per[f"{nm}|{vn}|dec"][s, j], per[f"{ref}|{vn}|dec"][s, j],
                                                     Y[s, j], rng)
                if ngmix and f"{nm}|{vn}|ngmix" in per:
                    for j, q in enumerate(("e1", "e2")):
                        pr[f"ngmix|{vn}|{q}"] = paired(per[f"{nm}|{vn}|ngmix"][s, j], per[f"{ref}|{vn}|ngmix"][s, j],
                                                       per[f"ngmix_obs_{h}"][s, j], rng)
            if feats is not None:
                # Rubin access of each encoder's own decoded shapes (its decoding as the reference)
                for k in ("d1", "d2_scene"):
                    s = acc_split[k][1]
                    for j, t in enumerate(TARGETS[:3]):
                        ya = per[f"{nm}|{k}|dec"][s, j]
                        yb = per[f"{ref}|{k}|dec"][s, j]
                        pa = per[f"{nm}|rubin_access|{k}|decoded"][:, j]
                        pb_ = per[f"{ref}|rubin_access|{k}|decoded"][:, j]
                        ok_ = np.isfinite(ya) & np.isfinite(yb) & np.isfinite(pa) & np.isfinite(pb_)
                        r2a = 1 - np.sum((ya[ok_] - pa[ok_]) ** 2) / np.sum((ya[ok_] - ya[ok_].mean()) ** 2)
                        r2b = 1 - np.sum((yb[ok_] - pb_[ok_]) ** 2) / np.sum((yb[ok_] - yb[ok_].mean()) ** 2)
                        pr[f"rubin_access|{k}|decoded_{t}"] = dict(dR2=[float(r2a - r2b)])
            if probes:
                for kind in ("ridge", "mlp"):
                    for k in ("d1", "d2_scene", "d2_masked"):
                        h = k[:2]
                        s = te1 if k == "d1" else sel["d2"]
                        Y = tmat(obs[h])
                        for j, t in enumerate(TARGETS):
                            pr[f"probe_{kind}|{k}|{t}"] = paired(per[f"{nm}|probe_{kind}|{k}"][s, j],
                                                                 per[f"{ref}|probe_{kind}|{k}"][s, j], Y[s, j], rng)
            res["paired_vs_" + ref][nm] = pr
    np.savez_compressed(od / f"{tag}.npz", **{k.replace("|", "__"): v_ for k, v_ in per.items()})
    (od / f"{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    note(f"-> {od / (tag + '.json')}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--encoders", required=True, help="NAME=RUN,NAME=RUN,... (the first is the reference)")
    ap.add_argument("--cache")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--min-snr", type=float, default=20.0)
    ap.add_argument("--sigma-w", type=float, default=6.0)
    ap.add_argument("--tag", default="k1s_eval")
    ap.add_argument("--out")
    ap.add_argument("--no-ngmix", action="store_true")
    ap.add_argument("--no-probes", action="store_true")
    ap.add_argument("--no-rubin-access", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    enc = dict(p.split("=", 1) for p in a.encoders.split(","))
    run(MLConfig.load(a.config, a.set), enc, a.cache, a.n, a.min_snr, a.sigma_w, a.tag, a.out, not a.no_ngmix,
        not a.no_probes, rubin_access=not a.no_rubin_access)


if __name__ == "__main__":
    main()
