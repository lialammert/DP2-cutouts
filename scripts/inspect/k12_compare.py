# k12_compare.py
# Anna Preto
# AstroDeep Project
# The teacher before and after the joint fine-tuning K12 (2026-11-30): K1's encoder + K1's VIS decoder + K2 (dbl3_k1,
# dbl3_k2, unchanged) against the K12 run (fine-tuned encoder, the same frozen VIS decoder, fine-tuned Rubin decoder),
# on exactly the same D1 val galaxies (isolated: the observations are the truth), amortised posterior means:
#   NLL Rubin and VIS (at the mean and averaged over --draws draws), KL; Rubin i and VIS REGAUSS shapes against the
#   observations by S/N_i (R^2_id, rho^2, m, c; Gaussian PSFs as everywhere); aperture fluxes per band, sizes,
#   centroids; residuals normalised by the noise (chi2 per band, std and core mean of (obs - model) * sqrt(ivar));
#   the VIS reconstructions (is K1's excellent VIS kept?). Paired bootstrap (95 %) of the changes after - before.
# Nothing trained; one GPU job of minutes (or CPU on a few hundred galaxies).
# Several K12 runs at once (--k12 dbl3_k12 dbl3_k12_rubinonly): each against the same 'before', the VIS always through
# K1's original (frozen) VIS decoder.
# Usage: python scripts/inspect/k12_compare.py <ML config> [--n 3000] [--k12 dbl3_k12 dbl3_k12_rubinonly]

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import posterior_refine as pr  # noqa: E402

EDGES = (0, 10, 20, 50, 80, 1e9)
BANDS = "ugrizy"


def boot(fn, a, b, n_boot, rng):
    n = len(a[0])
    pt = fn(*a) - fn(*b)
    bs = []
    for _ in range(int(n_boot)):
        i = rng.integers(0, n, n)
        bs.append(fn(*[v[i] for v in a]) - fn(*[v[i] for v in b]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(value=float(pt), ci=[float(lo), float(hi)])


def metric(y, x, key):
    from dp2_cutouts.deblend.evaluate import shape_metrics
    v = shape_metrics(y, x).get(key)
    return np.nan if v is None else float(v)


def run(cfg, k12=("dbl3_k12",), n=3000, chunk=64, draws=4, seed=0, out=None, n_boot=300):
    from keras import ops

    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    d = int(cfg["deblend"]["latent_dim"])
    k12 = [k12] if isinstance(k12, str) else list(k12)
    for r in k12:
        if not (data.deblend_dir(cfg) / "runs" / r / "encoder_best.weights.h5").exists():
            raise SystemExit(f"no K12 weights in runs/{r}")
    st = data.load_norm_stats(cfg)
    sr, se = np.asarray(st["rubin"]["scale"], np.float32), np.asarray(st["euclid"]["scale"], np.float32)
    rk1, rk2 = train.run_dir(cfg, "k1"), train.run_dir(cfg, "k2")
    n_r, b_r, n_e = train.sizes(cfg)
    models = {"before": (train.load_k1_encoder(cfg, rk1, d), train.load_decoder(rk1 / "decoder_best.weights.h5", n_e, 1, d),
                         train.load_decoder(rk2 / "decoder_best.weights.h5", n_r, b_r, d, cfg))}
    for r in k12:
        models[r] = train.load_k12(cfg, data.deblend_dir(cfg) / "runs" / r, d)
    NAMES = list(models)
    out = Path(out or data.deblend_dir(cfg) / "diagnostics" / "k12_compare")
    out.mkdir(parents=True, exist_ok=True)
    stv = data.Store(cfg.dataset_dir("d1"), ["split", "object_id"], shared=False)
    keep, _ = data.d1_keep(cfg, stv.meta)
    val = np.flatnonzero((stv.meta["split"].to_numpy() == "val") & keep)
    rows = np.sort(np.random.default_rng(seed).choice(val, size=min(int(n), len(val)), replace=False))
    batches, meta = pr.load_rows(cfg, rows, chunk)
    vs = float(cfg["euclid"]["pixel_scale"])
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / vs
    t = lambda a: ops.convert_to_tensor(np.asarray(a))  # noqa: E731
    npy = lambda a: np.asarray(ops.convert_to_numpy(a))  # noqa: E731
    rng_d = np.random.default_rng(seed + 1)
    acc = {k: {} for k in NAMES + ["obs"]}
    snr_all = []
    for bi, (x, brow) in enumerate(batches):
        m = meta.iloc[brow].reset_index(drop=True)
        B = len(brow)
        snr_all.append(m["snr_i"].to_numpy(float))
        cr, ce = (n_r - 1) / 2.0, (n_e - 1) / 2.0
        tr_ = np.stack([cr + m["rubin_subpixel_dx"].to_numpy(float) if "rubin_subpixel_dx" in m else np.full(B, cr),
                        cr + m["rubin_subpixel_dy"].to_numpy(float) if "rubin_subpixel_dy" in m else np.full(B, cr)], 1)
        te_ = np.stack([ce + m["euclid_subpixel_dx"].to_numpy(float) if "euclid_subpixel_dx" in m else np.full(B, ce),
                        ce + m["euclid_subpixel_dy"].to_numpy(float) if "euclid_subpixel_dy" in m else np.full(B, ce)], 1)
        sig = m["psf_sigma_i"].to_numpy(float) / ac.RS
        pe1, pe2 = m["psf_e1_i"].to_numpy(float), m["psf_e2_i"].to_numpy(float)
        c = t(x["r_psf"])
        eps = rng_d.standard_normal((int(draws), B, d)).astype(np.float32)
        imgs = {"obs": (x["r_flux"], x["e_flux"][..., 0])}
        for name, (enc, dec_e, dec_r) in models.items():
            mu, lv = (npy(v) for v in enc(t(x["e_in"])))
            ir = npy(dec_r(t(mu), cond=c)) * sr
            ie = npy(dec_e(t(mu)))[..., 0] * se[0]
            imgs[name] = (ir, ie)
            a = acc[name]
            nr = 0.5 * (x["r_w"] * (x["r_flux"] - ir) ** 2).sum((1, 2, 3))
            ne = 0.5 * (x["e_w"][..., 0] * (x["e_flux"][..., 0] - ie) ** 2).sum((1, 2))
            kl = 0.5 * (np.exp(lv) + mu ** 2 - 1 - lv).sum(1)
            dr, de = np.zeros(B), np.zeros(B)
            for k in range(int(draws)):             # NLL averaged over draws (the ELBO's expectation)
                z = mu + np.exp(0.5 * lv) * eps[k]
                dr += 0.5 * (x["r_w"] * (x["r_flux"] - npy(dec_r(t(z), cond=c)) * sr) ** 2).sum((1, 2, 3))
                de += 0.5 * (x["e_w"][..., 0] * (x["e_flux"][..., 0] - npy(dec_e(t(z)))[..., 0] * se[0]) ** 2).sum((1, 2))
            for k, v in dict(nll_r_mean=nr, nll_e_mean=ne, kl=kl, nll_r=dr / draws, nll_e=de / draws).items():
                a.setdefault(k, []).append(v)
            npx = np.maximum((x["r_w"] > 0).sum((1, 2)), 1)
            a.setdefault("chi2_band", []).append((x["r_w"] * (x["r_flux"] - ir) ** 2).sum((1, 2)) / npx)
            z = (x["r_flux"][..., ac.IB] - ir[..., ac.IB]) * np.sqrt(x["r_w"][..., ac.IB])
            yy, xx = np.indices(z.shape[1:])
            core = np.hypot(xx[None] - tr_[:, 0, None, None], yy[None] - tr_[:, 1, None, None]) <= 5
            valid = x["r_w"][..., ac.IB] > 0
            a.setdefault("resid_core_mean", []).append(np.array([z[i][core[i] & valid[i]].mean() for i in range(B)]))
            a.setdefault("resid_std", []).append(np.array([z[i][valid[i]].std() for i in range(B)]))
        jobs, keys = [], []
        for i in range(B):
            wr, we = x["r_w"][i, ..., ac.IB] > 0, x["e_w"][i, ..., 0] > 0
            for name in ["obs"] + NAMES:
                ir, ie = imgs[name]
                jobs.append((np.asarray(ir[i, ..., ac.IB], np.float64), wr if name == "obs" else np.ones_like(wr), tr_[i],
                             float(sig[i]), float(pe1[i]), float(pe2[i])))
                keys.append((name, "r"))
                jobs.append((np.asarray(ie[i], np.float64), we if name == "obs" else np.ones_like(we), te_[i], vpsf))
                keys.append((name, "e"))
        res = ac.shapes_at_many(jobs)
        for (name, side), s in zip(keys, res):
            a = acc[name]
            for q in ("e1_rg", "e2_rg", "sigma", "x", "y"):
                a.setdefault(f"{side}_{q}", []).append(s[q])
        ap = 6.0
        yy, xx = np.indices((n_r, n_r))
        for name in ["obs"] + NAMES:
            ir = imgs[name][0]
            f = np.stack([(ir[i] * (np.hypot(xx - tr_[i, 0], yy - tr_[i, 1]) <= ap)[..., None]).sum((0, 1))
                          for i in range(B)])
            acc[name].setdefault("flux", []).append(f)
        print(f"batch {bi + 1}/{len(batches)}", flush=True)
    snr = np.concatenate(snr_all)
    A = {k: {q: np.concatenate([np.atleast_1d(np.asarray(v, float)) for v in vv]) if q not in ("chi2_band", "flux")
             else np.concatenate(vv) for q, vv in acc[k].items()} for k in acc}
    for k in A:
        for side in ("r", "e"):
            for q in ("e1_rg", "e2_rg", "sigma", "x", "y"):
                A[k][f"{side}_{q}"] = np.asarray(acc[k][f"{side}_{q}"], float)
    rng = np.random.default_rng(seed)
    res = dict(n=int(len(snr)), k12=k12, models=NAMES, draws=int(draws))
    res["nll"] = {name: {q: float(np.median(A[name][q])) for q in ("nll_r", "nll_e", "nll_r_mean", "nll_e_mean", "kl")}
                  for name in NAMES}
    res["nll_change"] = {r: {q: boot(lambda v: float(np.median(v)), (A[r][q],), (A["before"][q],), n_boot, rng)
                             for q in ("nll_r", "nll_e", "kl")} for r in k12}
    res["chi2_band_median"] = {name: dict(zip(BANDS, np.median(A[name]["chi2_band"], 0).round(4).tolist()))
                               for name in NAMES}
    res["flux_bias_band_median"] = {name: dict(zip(BANDS, np.nanmedian(A[name]["flux"] / A["obs"]["flux"] - 1, 0)
                                                   .round(4).tolist())) for name in NAMES}
    res["resid_norm"] = {name: dict(core_mean=float(np.median(A[name]["resid_core_mean"])),
                                    std=float(np.median(A[name]["resid_std"]))) for name in NAMES}
    sh = {}
    for side, sc in (("r", ac.RS), ("e", vs)):
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            sel = (snr >= lo) & (snr < hi)
            lab = f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"
            o = {}
            for name in NAMES:
                o[name] = {q: {k: metric(A[name][f"{side}_{q}_rg"][sel], A["obs"][f"{side}_{q}_rg"][sel], k)
                               for k in ("R2", "rho2", "m", "c")} for q in ("e1", "e2")}
                o[name]["size"] = float(np.nanmedian(A[name][f"{side}_sigma"][sel] / A["obs"][f"{side}_sigma"][sel] - 1))
                o[name]["centroid_arcsec"] = float(np.nanmedian(np.hypot(A[name][f"{side}_x"][sel] - A["obs"][f"{side}_x"][sel],
                                                                         A[name][f"{side}_y"][sel] - A["obs"][f"{side}_y"][sel]))) * sc
            if sel.sum() >= 20:
                for r in k12:
                    for q in ("e1", "e2"):
                        for k in ("R2", "m", "c"):
                            o[f"d_{r}_{q}_{k}"] = boot(lambda y, x, k=k: metric(y, x, k),
                                                       (A[r][f"{side}_{q}_rg"][sel], A["obs"][f"{side}_{q}_rg"][sel]),
                                                       (A["before"][f"{side}_{q}_rg"][sel],
                                                        A["obs"][f"{side}_{q}_rg"][sel]), n_boot, rng)
            o["n"] = int(sel.sum())
            sh[f"{'rubin' if side == 'r' else 'vis'} {lab}"] = o
    res["shapes"] = sh
    (out / "k12_compare.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    print(f"-> {out}")
    return res


def print_res(res):
    f = lambda v, fm="{:+.3f}": "-" if v is None or not np.isfinite(v) else fm.format(v)  # noqa: E731
    names = res["models"]
    print(f"\n========== teacher: K1 -> K2 (before) vs {', '.join(res['k12'])}, {res['n']} D1 val galaxies ==========")
    for name, v in res["nll"].items():
        print(f"  {name:22s} NLL Rubin {v['nll_r']:.1f} (at the mean {v['nll_r_mean']:.1f})  NLL VIS {v['nll_e']:.1f} "
              f"(at the mean {v['nll_e_mean']:.1f})  KL {v['kl']:.2f}")
    for r, ch in res["nll_change"].items():
        print(f"  {r} - before (median, 95 %): " + "; ".join(
            f"{q} {v['value']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]" for q, v in ch.items()))
    for name in names:
        print(f"  {name:22s} chi2 per band {res['chi2_band_median'][name]}")
        print(f"  {'':22s} flux bias {res['flux_bias_band_median'][name]}  residual/sigma core mean "
              f"{res['resid_norm'][name]['core_mean']:+.2f} std {res['resid_norm'][name]['std']:.2f}")
    print("  shapes (REGAUSS) vs the observation: R2 / rho2 / m / c of e1 | e2, size, centroid; changes vs before")
    for key, o in res["shapes"].items():
        for name in names:
            s = o[name]
            print(f"    {key:14s} n {o['n']:5d} {name:22s} " + " ".join(f(s['e1'][k]) for k in ("R2", "rho2", "m", "c"))
                  + " | " + " ".join(f(s['e2'][k]) for k in ("R2", "rho2", "m", "c"))
                  + f"  size {f(s['size'])}  centroid {f(s['centroid_arcsec'], '{:.3f}')}\"")
        for r in res["k12"]:
            if f"d_{r}_e1_R2" in o:
                print(f"    {key:14s}   {r} - before: R2 {pr.ci(o[f'd_{r}_e1_R2'])} / {pr.ci(o[f'd_{r}_e2_R2'])}, "
                      f"m {pr.ci(o[f'd_{r}_e1_m'])} / {pr.ci(o[f'd_{r}_e2_m'])}, c {pr.ci(o[f'd_{r}_e1_c'], '{:+.4f}')} / "
                      f"{pr.ci(o[f'd_{r}_e2_c'], '{:+.4f}')}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--k12", nargs="+", default=["dbl3_k12"])
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.k12, a.n, a.chunk, a.draws, 0, a.out, a.boot)


if __name__ == "__main__":
    main()
