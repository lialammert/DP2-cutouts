# k1d_robustness.py
# Anna Preto
# AstroDeep Project
# Does K1' encode the central robustly to its neighbours, and does K2' (trained on D1 only) decode latents taken from
# blends? (2026-12-02, Anna, after K1' and K2'.) On the same D2 galaxies (the rows of the A / B evaluation cache, or a
# random val sample), each encoder reads two inputs of the same target:
#   scene    the whole VIS blend (central + companion, the foreign sources sky-filled: hrdata.d2_items), B''s teacher input;
#   masked   the masked central (the companion's segment sky-filled), K1''s / B''s former teacher input.
# Per encoder (K1' = runs.k1d, and the original K1 = runs.k1 as the control: not trained on blends):
#   latents   posterior means and variances of both inputs: per-dimension mean / std, KL to the prior, the distance
#             |mu_scene - mu_masked| in units of the posterior sigma and of the population std, R^2 of mu_scene against
#             mu_masked per dimension;
#   VIS       the encoder's own VIS decoding of both latents against the masked central target (chi2 per valid pixel of
#             the target, its weights), and the companion flux it puts back (decoded flux inside the companion's
#             segment over the target's flux there);
#   Rubin     K2' (K2 for K1) decodings of both latents (i band, the Euclid-centred frame): the pixel difference
#             between the two in units of the Rubin noise of the blend, and their total flux ratio;
#   shapes    ngmix with the true PSFs (psf_bench/eval files) of the VIS and Rubin decodings of both latents, against
#             each other and against the observed masked VIS central (when the PSF files are there).
# Writes <deblend>/diagnostics/k1d_robustness/robustness.json and a figure.
# Usage: python scripts/inspect/k1d_robustness.py <ML config> [--cache DIR_AB_PREDICT] [--n 1000] [--k1d RUN] [--k2d RUN]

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


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def _n(v):
    from keras import ops
    return np.asarray(ops.convert_to_numpy(v))


def encode_both(cfg, rows, enc, chunk=64):
    # posterior (mu, log var) of the scene and of the masked central, and the masked target / weights / fill, per row
    from dp2_cutouts.deblend import data
    a = data.D2Batches(cfg, "val", chunk, False, indices=rows, fields=("euclid",), hr=True)
    b = data.D2Batches(cfg, "val", chunk, False, indices=rows, fields=("euclid",))
    out = {k: [] for k in ("mu_s", "lv_s", "mu_m", "lv_m", "target", "w", "scene", "scene_w")}
    for i in range(len(a)):
        xa, _ = a[i]
        xb, _ = b[i]
        assert np.array_equal(a.rows(i), b.rows(i))
        for tag, x in (("s", xa), ("m", xb)):
            mu, lv = enc(x["e_in"], training=False)
            out[f"mu_{tag}"].append(_n(mu))
            out[f"lv_{tag}"].append(_n(lv))
        out["target"].append(np.asarray(xb["e_flux"])[..., 0])
        out["w"].append(np.asarray(xb["e_w"])[..., 0])
        out["scene"].append(np.asarray(xa["e_scene"])[..., 0])
        out["scene_w"].append(np.asarray(xa["e_scene_w"])[..., 0])
    return {k: np.concatenate(v) for k, v in out.items()}


def latent_stats(mu_s, lv_s, mu_m, lv_m):
    kl = lambda mu, lv: 0.5 * (np.exp(lv) + mu ** 2 - 1 - lv).sum(1)  # noqa: E731
    sig = np.sqrt(0.5 * (np.exp(lv_s) + np.exp(lv_m)))
    pop = np.std(mu_m, 0) + 1e-9
    d = mu_s - mu_m
    r2 = [float(1 - np.sum(d[:, j] ** 2) / max(np.sum((mu_m[:, j] - mu_m[:, j].mean()) ** 2), 1e-30))
          for j in range(mu_m.shape[1])]
    return dict(kl_scene_median=float(np.median(kl(mu_s, lv_s))), kl_masked_median=float(np.median(kl(mu_m, lv_m))),
                dist_in_posterior_sigma_median=float(np.median(np.sqrt(np.mean((d / sig) ** 2, 1)))),
                dist_in_population_std_median=float(np.median(np.sqrt(np.mean((d / pop) ** 2, 1)))),
                r2_mu_scene_vs_masked_per_dim=r2, r2_median_over_dims=float(np.median(r2)),
                mean_shift_over_population_std=[float(v) for v in (d.mean(0) / pop)],
                std_ratio_scene_over_masked=[float(v) for v in (np.std(mu_s, 0) / pop)])


def run(cfg, cache=None, n=1000, k1d="dbl4_k1d", k2d="dbl4_k2d", out=None, seed=0):
    from dp2_cutouts.deblend import data, train
    d = Path(out or data.deblend_dir(cfg) / "diagnostics" / "k1d_robustness")
    d.mkdir(parents=True, exist_ok=True)
    # rows: the D2 val galaxies of the evaluation cache (the same as every evaluation), else a random sample
    if cache and ac.cache_path(cache, "d2", "val").exists():
        rows = np.load(ac.cache_path(cache, "d2", "val"))["rows"].astype(np.int64)[:int(n)]
    else:
        rows = np.asarray(data.D2Batches(cfg, "val", 64, False, fields=("euclid",)).rows_all, np.int64)
        rows = np.sort(np.random.default_rng(seed).choice(rows, min(int(n), len(rows)), replace=False))
    note(f"{len(rows)} D2 val galaxies")
    n_r, b_r, n_e = train.sizes(cfg)
    dl = int(cfg["deblend"]["latent_dim"])
    st = data.load_norm_stats(cfg)
    sr, se = np.asarray(st["rubin"]["scale"], np.float32), np.asarray(st["euclid"]["scale"], np.float32)
    runs = dict(cfg["deblend"]["runs"])
    root = train.run_dir(cfg, "k1").parent
    pairs = {"K1'": (root / (k1d or runs.get("k1d", "")), root / k2d), "K1": (root / runs["k1"], root / runs["k2"])}
    res = dict(n=int(len(rows)), encoders={})
    for name, (rk1, rk2) in pairs.items():
        if not (rk1 / "DONE").exists():
            note(f"{name}: {rk1} not finished, skipped")
            continue
        enc = train.load_k1_encoder(cfg, rk1, dl)
        dec_e = train.load_decoder(rk1 / "decoder_best.weights.h5", n_e, 1, dl)
        e = encode_both(cfg, rows, enc)
        r = dict(latent=latent_stats(e["mu_s"], e["lv_s"], e["mu_m"], e["lv_m"]))
        # VIS decodings against the masked central target
        from dp2_cutouts.deblend import infer
        v_s = infer.decode_flat(dec_e, e["mu_s"], se)[..., 0]
        v_m = infer.decode_flat(dec_e, e["mu_m"], se)[..., 0]
        w = e["w"]
        npx = np.maximum((w > 0).sum((1, 2)), 1)
        chi = lambda v: (w * (e["target"] - v) ** 2).sum((1, 2)) / npx  # noqa: E731
        # companion flux put back: decoded flux where the target has weight 0 inside the scene's valid pixels
        comp = (w == 0) & (e["scene_w"] > 0)
        cf = lambda v: (v * comp).sum((1, 2)) / np.maximum(np.abs((e["target"] * (w > 0)).sum((1, 2))), 1e-12)  # noqa: E731
        r["vis"] = dict(chi2_scene_median=float(np.median(chi(v_s))), chi2_masked_median=float(np.median(chi(v_m))),
                        companion_flux_frac_scene_median=float(np.median(cf(v_s))),
                        companion_flux_frac_masked_median=float(np.median(cf(v_m))))
        # Rubin decodings by K2' (K2 for K1), Euclid-centred frame
        if (rk2 / "DONE").exists():
            from dp2_cutouts.deblend.data import psf_features, psf_raw, load_psf_stats
            dec_r = train.load_decoder(rk2 / "decoder_best.weights.h5", n_r, b_r, dl, cfg)
            meta = data.Store(cfg.dataset_dir("d2"), data.psf_columns(cfg), shared=True).meta
            cond = psf_features(psf_raw(meta, cfg)[rows], np.zeros(len(rows), int), np.zeros(len(rows), bool),
                                load_psf_stats(cfg)) if data.psf_enabled(cfg) else None
            r_s = infer.decode_flat(dec_r, e["mu_s"], sr, cond)[..., ac.IB]
            r_m = infer.decode_flat(dec_r, e["mu_m"], sr, cond)[..., ac.IB]
            f_s, f_m = r_s.sum((1, 2)), r_m.sum((1, 2))
            r["rubin"] = dict(flux_ratio_scene_over_masked_median=float(np.median(f_s / np.where(f_m != 0, f_m, np.nan))),
                              rms_diff_over_peak_median=float(np.median(np.sqrt(((r_s - r_m) ** 2).mean((1, 2))) /
                                                                        np.maximum(np.abs(r_m).max((1, 2)), 1e-12))))
            r["_images"] = (v_s, v_m, r_s, r_m)
        r["_e"] = e
        res["encoders"][name] = r
        note(f"{name}: latent R2 median {r['latent']['r2_median_over_dims']:.3f}, distance (posterior sigma) "
             f"{r['latent']['dist_in_posterior_sigma_median']:.2f}, VIS chi2 scene / masked "
             f"{r['vis']['chi2_scene_median']:.3f} / {r['vis']['chi2_masked_median']:.3f}, companion flux "
             f"{r['vis']['companion_flux_frac_scene_median']:.3f} / {r['vis']['companion_flux_frac_masked_median']:.3f}")
    shapes(cfg, res, rows)
    clean = {k: v for k, v in res.items() if k != "encoders"}
    clean["encoders"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res["encoders"].items()}
    (d / "robustness.json").write_text(json.dumps(clean, indent=1, default=float))
    note(f"-> {d / 'robustness.json'}")
    return clean


def _ngmix_job(job):
    # one ngmix fit (worker process): (key, i, image, weight, centre, PSF, seed) -> (key, i, e1, e2)
    import psf_benchmark as pb
    k, i, img, ww, xy, psf, seed = job
    e1, e2, _ = pb.ngmix_shape(img, ww, xy, psf, seed)
    return k, i, e1, e2


def _map(jobs, workers):
    # the fits over a process pool (spawn: no JAX state forked), serially for a few
    if workers <= 1 or len(jobs) < 16:
        return [_ngmix_job(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    try:
        with ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
            return list(ex.map(_ngmix_job, jobs, chunksize=16))
    except Exception as err:  # noqa: BLE001 - e.g. the module loaded by path (tests): not importable in a worker
        note(f"process pool failed ({type(err).__name__}: {err}): serial fits")
        return [_ngmix_job(j) for j in jobs]


def shapes(cfg, res, rows):
    # ngmix with the true PSFs of the evaluation files, when there: decodings of both inputs and the observed central
    import psf_benchmark as pb
    from dp2_cutouts.deblend import data
    d = Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval"
    if not ((d / "psf_bands_eval.npz").exists() and (d / "vis_psf_eval.npz").exists()):
        note("no true-PSF files: shapes skipped")
        return
    import psf_eval as pe
    psfs = pe.psf_maps(d)
    keys = [("d2_val", int(r)) for r in rows]
    ok = np.array([k in psfs for k in keys])
    for name, r in res["encoders"].items():
        if "_images" not in r:
            continue
        v_s, v_m, r_s, r_m = r["_images"]
        e = r["_e"]
        out = {k: np.full((len(rows), 2), np.nan) for k in ("vis_scene", "vis_masked", "rubin_scene", "rubin_masked",
                                                            "vis_obs")}
        n_e, n_r = v_s.shape[1], r_s.shape[1]
        ce, cr = ((n_e - 1) / 2,) * 2, ((n_r - 1) / 2,) * 2
        jobs = []
        for i in np.flatnonzero(ok):
            kr, kv = psfs[keys[i]]
            wv = np.where(e["w"][i] > 0, e["w"][i], 0.0)
            for k, img, psf, xy, ww in (("vis_scene", v_s[i], kv, ce, wv), ("vis_masked", v_m[i], kv, ce, wv),
                                        ("rubin_scene", r_s[i], kr, cr, np.ones_like(r_s[i])),
                                        ("rubin_masked", r_m[i], kr, cr, np.ones_like(r_m[i])),
                                        ("vis_obs", e["target"][i], kv, ce, wv)):
                jobs.append((k, int(i), img, ww, xy, psf, int(rows[i])))
        workers = int(os.environ.get("SLURM_CPUS_PER_TASK") or 4)
        note(f"{name}: {len(jobs)} ngmix fits on {workers} processes")
        for k, i, e1, e2 in _map(jobs, workers):
            out[k][i] = (e1, e2)
        rel = lambda a, b: {q: pb.relation(out[a][:, j], out[b][:, j]) for j, q in enumerate(("e1", "e2"))}  # noqa: E731
        r["shapes_ngmix"] = {"vis scene vs vis masked": rel("vis_masked", "vis_scene"),
                             "rubin scene vs rubin masked": rel("rubin_masked", "rubin_scene"),
                             "vis masked vs VIS obs": rel("vis_masked", "vis_obs"),
                             "vis scene vs VIS obs": rel("vis_scene", "vis_obs"),
                             "rubin scene vs VIS obs": rel("rubin_scene", "vis_obs")}
        note(f"{name} shapes: " + "; ".join(f"{k}: R2 {v['e1'].get('R2', float('nan')):+.2f}/"
                                             f"{v['e2'].get('R2', float('nan')):+.2f}" for k, v in r["shapes_ngmix"].items()))


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--k1d", default="dbl4_k1d")
    ap.add_argument("--k2d", default="dbl4_k2d")
    ap.add_argument("--out")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.cache, a.n, a.k1d, a.k2d, a.out)


if __name__ == "__main__":
    main()
