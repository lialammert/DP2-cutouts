# k2_recon_eval.py
# Anna Preto
# AstroDeep Project
# Reconstruction side of a K2 decoder (2026-12-03, Anna: K2' original / K2'-Shape / K2'-Moments), on the galaxies and
# latents of an ab_predict cache, the decoder being deblend.runs.k2 of the configuration:
#   D1  the teacher z_teacher_mu decoded against the true isolated Rubin galaxy (rubin_obs, rubin_w): chi2 per valid
#       pixel (all bands, and i), i-band flux ratio (sum over the valid pixels), size ratio (raw masked weighted
#       trace, shape_proxy.masked_moments, sigma_w Rubin px) and raw (e1, e2) difference;
#   D2  the cached latent draws z_B (B') decoded by the same decoder against the teacher's decoding: i-band flux and
#       size ratios of the draws' mean image (the true Rubin central of a blend is unknown).
# Writes <psf_bench>/eval/recon_<tag>.npz (per galaxy) and recon_<tag>.json (medians, quantiles).
# Usage: python scripts/inspect/k2_recon_eval.py <ML config> --cache DIR_AB_PREDICT --tag NAME [--set KEY=VALUE]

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


def summary(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return dict(n=int(len(v)), median=float(np.median(v)), q16=float(np.percentile(v, 16)),
                q84=float(np.percentile(v, 84)), mean=float(np.mean(v)))


def run(cfg, cache, tag, k=16, sigma_w=3.0, chunk=64, out=None, sets=(("d1", "test"), ("d2", "val"))):
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data, shape_proxy as sp, train
    from dp2_cutouts.deblend.campaign import run_dir
    n_r, b_r, n_e = train.sizes(cfg)
    d = int(cfg["deblend"]["latent_dim"])
    dec = train.load_decoder(run_dir(cfg, "k2") / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    sr = np.asarray(data.load_norm_stats(cfg)["rubin"]["scale"], np.float32)
    ib = ac.IB
    od = Path(out) if out else Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval"
    od.mkdir(parents=True, exist_ok=True)
    per, summ = {}, {"decoder": str(run_dir(cfg, "k2"))}
    for dset, sp_ in sets:
        p = ac.cache_path(cache, dset, sp_)
        if not p.exists():
            continue
        c = np.load(p)
        rows = c["rows"].astype(np.int64)
        n = len(rows)
        # the PSF conditioning of the decoder, from the loader (as psf_eval)
        cls, key = (data.D2Batches, "x") if dset == "d2" else (data.D1Batches, "r")
        fields = ("blend",) if dset == "d2" else ("rubin",)
        ds = cls(cfg, sp_, int(chunk), False, indices=rows, fields=fields)
        zt = c["z_teacher_mu"].astype(np.float32)
        out_ = {k_: np.full(n, np.nan, np.float32) for k_ in ("chi2_all", "chi2_i", "flux_ratio", "size_ratio",
                                                               "de1", "de2", "b_flux_ratio", "b_size_ratio")}
        pos = 0
        for bi in range(len(ds)):
            x, _ = ds[bi]
            br = np.asarray(ds.rows(bi), int)
            gi = np.arange(pos, pos + len(br))
            assert np.array_equal(rows[gi], br)
            cond = x.get(f"{key}_psf")
            img_t = np.asarray(dec(zt[gi], cond=cond)) * sr                      # (b, n, n, bands)
            if dset == "d1":
                obs = np.asarray(c["rubin_obs"][gi], np.float32)
                w = np.asarray(c["rubin_w"][gi], np.float32)
                npx = np.maximum((w > 0).sum((1, 2, 3)), 1)
                out_["chi2_all"][gi] = (w * (obs - img_t) ** 2).sum((1, 2, 3)) / npx
                wi = w[..., ib]
                out_["chi2_i"][gi] = (wi * (obs[..., ib] - img_t[..., ib]) ** 2).sum((1, 2)) / np.maximum((wi > 0).sum((1, 2)), 1)
                m = (wi > 0).astype(np.float32)
                out_["flux_ratio"][gi] = (img_t[..., ib] * m).sum((1, 2)) / np.where(
                    np.abs((obs[..., ib] * m).sum((1, 2))) > 0, (obs[..., ib] * m).sum((1, 2)), np.nan)
                ep, tp = sp.raw_ellipticity(jnp.asarray(img_t[..., ib]), jnp.asarray(m), sigma_w)
                eo, to = sp.raw_ellipticity(jnp.asarray(obs[..., ib]), jnp.asarray(m), sigma_w)
                out_["size_ratio"][gi] = np.asarray(tp) / np.where(np.asarray(to) > 0, np.asarray(to), np.nan)
                out_["de1"][gi], out_["de2"][gi] = (np.asarray(ep) - np.asarray(eo)).T
            if "z_B" in c.files:
                zb = c["z_B"][gi][:, :int(k)].astype(np.float32)
                K = zb.shape[1]
                imb = np.asarray(dec(zb.reshape(-1, d), cond=None if cond is None else np.repeat(np.asarray(cond), K, 0)))
                imb = (imb * sr)[..., ib].reshape(len(br), K, n_r, n_r).mean(1)
                ones = jnp.ones((len(br), n_r, n_r))
                _, tb = sp.raw_ellipticity(jnp.asarray(imb), ones, sigma_w)
                _, tt = sp.raw_ellipticity(jnp.asarray(img_t[..., ib]), ones, sigma_w)
                out_["b_flux_ratio"][gi] = imb.sum((1, 2)) / np.where(np.abs(img_t[..., ib].sum((1, 2))) > 0,
                                                                      img_t[..., ib].sum((1, 2)), np.nan)
                out_["b_size_ratio"][gi] = np.asarray(tb) / np.where(np.asarray(tt) > 0, np.asarray(tt), np.nan)
            pos += len(br)
        for k_, v in out_.items():
            per[f"{dset}_{sp_}__{k_}"] = v
        per[f"{dset}_{sp_}__rows"] = rows
        summ[f"{dset}_{sp_}"] = {k_: summary(v) for k_, v in out_.items() if np.isfinite(v).any()}
        note(f"{tag} {dset} {sp_}: " + ", ".join(f"{k_} {s_['median']:.4g}" for k_, s_ in summ[f'{dset}_{sp_}'].items()
                                                  if s_))
    np.savez_compressed(od / f"recon_{tag}.npz", **per)
    (od / f"recon_{tag}.json").write_text(json.dumps(summ, indent=1))
    note(f"-> {od / f'recon_{tag}.json'}")
    return summ


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--sigma-w", type=float, default=3.0)
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    run(MLConfig.load(a.config, a.set), a.cache, a.tag, a.k, a.sigma_w, out=a.out)


if __name__ == "__main__":
    main()
