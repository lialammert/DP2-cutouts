# dvg_debug.py
# Anna Preto
# AstroDeep Project
# Why does the Gaussian DebVAder (deblend.runs.dvg) lose the ellipticities on the holdout (dvg_eval: e1 / e2
# R^2 <= 0 against every reference, rho^2 ~ 0 against its own pseudo-GT mean, flux / size / colours right)?
# Bug or learning failure: everything compared in the K2 frame (where the targets live, no frame change), with
# adaptive moments (galsim.hsm, no PSF deconvolution, noiseless images, i band) on D2 val and train galaxies:
#   val (no augmentation)   pseudo-GT mean of the N draws, the fixed validation draw, D(mu) of the DVG encoder
#                           read by (a) the evaluation's loader (psf_eval: fields blend, no pseudo-GT) and (b) the
#                           stage's validation loader (pseudo-GT, compact copies when on), their mu compared;
#                           D(mu) of the starting Rubin VAE encoder through the same frozen decoder; the training
#                           chi2 per pixel (pgt_w) of D(mu) against the fixed draw (to compare with history.csv);
#   train (as in training)  the training loader with its D4 augmentation: D(mu) of the augmented blend against
#                           the augmented drawn target and the augmented pseudo-GT mean, by D4 element (k, flip).
# Correlations (Pearson r), R^2 against the pseudo-GT mean, slope, by S/N_i bin. No pixel is written.
# Usage: python scripts/inspect/dvg_debug.py <ML config> --pseudo-gt TAG [--n-val 1500] [--n-train 1500]
#        [--out DIR] [--set KEY=VALUE]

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
SNR_EDGES = (0, 10, 20, 50, 80, 1e9)


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def moments(imgs):
    # (n, side, side) noiseless images -> (n, 4): e1, e2 (distortion), sigma (px), centroid offset (px) from the
    # stamp centre; NaN when the fit fails
    import galsim
    out = np.full((len(imgs), 4), np.nan)
    c = (imgs.shape[-1] - 1) / 2.0
    for j, a in enumerate(imgs):
        try:
            r = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(a, np.float64), scale=1.0),
                                           strict=False)
            if r.moments_status == 0:
                p = r.moments_centroid
                out[j] = (r.observed_shape.e1, r.observed_shape.e2, r.moments_sigma,
                          np.hypot(p.x - 1.0 - c, p.y - 1.0 - c))
        except Exception:  # noqa: BLE001 - a failed fit stays NaN
            pass
    return out


def compare(x, ref, snr):
    # x, ref (n, 4) moments -> Pearson r, R^2 (ref the truth), OLS slope of x on ref, for e1, e2, sigma; by S/N bin
    def stats(s):
        res = {}
        for q, name in ((0, "e1"), (1, "e2"), (2, "sigma")):
            a, b = x[s, q], ref[s, q]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 5:
                res[name] = dict(n=int(ok.sum()))
                continue
            a, b = a[ok], b[ok]
            r = float(np.corrcoef(a, b)[0, 1])
            r2 = float(1 - np.sum((a - b) ** 2) / np.sum((b - b.mean()) ** 2))
            slope = float(np.polyfit(b, a, 1)[0])
            res[name] = dict(n=int(ok.sum()), r=r, R2=r2, slope=slope, std_x=float(a.std()), std_ref=float(b.std()))
        return res
    out = dict(all=stats(np.ones(len(x), bool)))
    for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:]):
        out[f"snr {lo:g}-{hi:g}"] = stats((snr >= lo) & (snr < hi))
    return out


def run(cfg, tag, n_val=1500, n_train=1500, out=None, seed=0, bs=64):
    # max_ap: the eligibility cut of the stage (deblend.dvg.max_masked_ap_frac)
    from dp2_cutouts.deblend import data, evaluate
    from dp2_cutouts.deblend.pseudo_gt import PseudoGT
    import psf_eval
    out = Path(out or data.deblend_dir(cfg) / "diagnostics" / "dvg_debug")
    out.mkdir(parents=True, exist_ok=True)
    enc, dec, rd, dname = psf_eval.load_dvg(cfg)
    note(f"DVG {rd} (decoder {dname})")
    camp = evaluate.Campaign(cfg, students=False)
    rv_e = camp.parts["rvae"][0]
    sr = camp.sr
    rng = np.random.default_rng(seed)
    max_ap = (cfg["deblend"].get("dvg") or {}).get("max_masked_ap_frac", 0.15)
    res, raw = {}, {}

    def dmu(e, x):
        mu, _ = camp.post(e, np.asarray(x["x_in"], np.float32), cond=x.get("x_psf"), w=x.get("x_w"))
        return mu, camp.decode(dec, mu, sr, x.get("x_psf"))

    # ---------------------------------------------------------------- val: no augmentation
    pv = PseudoGT(cfg, tag, "val")
    el = pv.eligible(max_ap)
    rows = np.sort(rng.choice(el, min(int(n_val), len(el)), replace=False))
    ld_ev = data.D2Batches(cfg, "val", bs, False, seed, indices=rows, fields=("blend",))
    ld_tr = data.D2Batches(cfg, "val", bs, False, seed, indices=rows, fields=("blend",),
                           pseudo_gt=pv, pgt_images=True)
    note(f"val: {len(rows)} galaxies; compact copies: evaluation loader {sorted(ld_ev.sides)}, "
         f"stage loader {sorted(ld_tr.sides)}")
    acc = {k: [] for k in ("snr", "pg_mean", "pg_draw", "dvg_ev", "dvg_tr", "rv", "dmu_abs", "chi2", "chi2_mean")}
    for bi in range(len(ld_ev)):
        xe, _ = ld_ev[bi]
        xt, _ = ld_tr[bi]
        br = np.asarray(ld_ev.rows(bi), int)
        assert np.array_equal(br, np.asarray(ld_tr.rows(bi), int))
        mu_e, im_e = dmu(enc, xe)
        mu_t, im_t = dmu(enc, xt)
        _, im_rv = dmu(rv_e, xe)
        pgm = np.mean([pv.take(br, np.full(len(br), k))["img"] for k in range(pv.N)], 0) * sr
        y = xt["pgt_img"] * sr
        w = xt["pgt_w"]
        n = np.maximum((w > 0).sum((1, 2, 3)), 1)
        acc["chi2"].append((w * (y - im_t) ** 2).sum((1, 2, 3)) / n)
        acc["chi2_mean"].append((w * (pgm - im_t) ** 2).sum((1, 2, 3)) / n)
        acc["dmu_abs"].append(np.abs(mu_e - mu_t).max(1))
        acc["snr"].append(ld_ev.st.meta["snr_i"].to_numpy(float)[br])
        for k_, im in (("pg_mean", pgm), ("pg_draw", y), ("dvg_ev", im_e), ("dvg_tr", im_t), ("rv", im_rv)):
            acc[k_].append(moments(np.asarray(im)[..., ac.IB]))
        if bi % 5 == 0:
            note(f"val batch {bi + 1}/{len(ld_ev)}")
    v = {k: np.concatenate(a) for k, a in acc.items()}
    snr = v["snr"]
    res["val"] = dict(
        n=int(len(rows)),
        mu_eval_vs_stage_loader_max_abs=dict(median=float(np.median(v["dmu_abs"])), max=float(v["dmu_abs"].max())),
        chi2_per_pixel_vs_fixed_draw=dict(median=float(np.median(v["chi2"])), mean=float(np.mean(v["chi2"]))),
        chi2_per_pixel_vs_pg_mean=dict(median=float(np.median(v["chi2_mean"])), mean=float(np.mean(v["chi2_mean"]))),
        pg_draw_vs_pg_mean=compare(v["pg_draw"], v["pg_mean"], snr),
        dvg_eval_loader_vs_pg_mean=compare(v["dvg_ev"], v["pg_mean"], snr),
        dvg_stage_loader_vs_pg_mean=compare(v["dvg_tr"], v["pg_mean"], snr),
        dvg_stage_loader_vs_fixed_draw=compare(v["dvg_tr"], v["pg_draw"], snr),
        rubin_vae_start_vs_pg_mean=compare(v["rv"], v["pg_mean"], snr))
    raw["val"] = v

    # ---------------------------------------------------------------- train: the training loader, augmented
    pt = PseudoGT(cfg, tag, "train")
    el = pt.eligible(max_ap)
    rows_t = np.sort(rng.choice(el, min(int(n_train), len(el)), replace=False))
    ld = data.D2Batches(cfg, "train", bs, True, seed, indices=rows_t, fields=("blend",),
                        pseudo_gt=pt, pgt_images=True, augment=True)
    note(f"train: {len(rows_t)} galaxies, augmented; compact copies {sorted(ld.sides)}")
    acc = {k: [] for k in ("snr", "k", "flip", "dvg", "target", "pg_mean", "pg_mean_unaug")}
    for bi in range(len(ld)):
        x, _ = ld[bi]
        br = np.asarray(ld.rows(bi), int)
        ks, fl = ld.augment(ld.rng(bi), len(br))         # the batch's D4 elements, as drawn in __getitem__
        _, im = dmu(enc, x)
        pgm = np.mean([pt.take(br, np.full(len(br), k))["img"] for k in range(pt.N)], 0) * sr
        acc["pg_mean_unaug"].append(moments(pgm[..., ac.IB]))
        acc["pg_mean"].append(moments(data._apply_aug(pgm, ks, fl)[..., ac.IB]))
        acc["target"].append(moments((x["pgt_img"] * sr)[..., ac.IB]))
        acc["dvg"].append(moments(np.asarray(im)[..., ac.IB]))
        acc["k"].append(ks)
        acc["flip"].append(fl)
        acc["snr"].append(ld.st.meta["snr_i"].to_numpy(float)[br])
        if bi % 5 == 0:
            note(f"train batch {bi + 1}/{len(ld)}")
    t = {k: np.concatenate(a) for k, a in acc.items()}
    snr = t["snr"]
    by_el = {}
    for k in range(4):
        for f in (False, True):
            s = (t["k"] == k) & (t["flip"] == f)
            if s.sum() >= 10:
                by_el[f"k{k}_flip{int(f)}"] = compare(t["dvg"][s], t["pg_mean"][s], snr[s])["all"]
    res["train"] = dict(n=int(len(rows_t)),
                        dvg_vs_augmented_pg_mean=compare(t["dvg"], t["pg_mean"], snr),
                        dvg_vs_augmented_target=compare(t["dvg"], t["target"], snr),
                        dvg_vs_unaugmented_pg_mean=compare(t["dvg"], t["pg_mean_unaug"], snr),
                        by_d4_element=by_el)
    raw["train"] = t
    (out / "dvg_debug.json").write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(out / "dvg_debug_moments.npz", **{f"{a}__{k}": v_ for a, d_ in raw.items()
                                                          for k, v_ in d_.items()})
    print_summary(res)
    note(f"-> {out / 'dvg_debug.json'}")
    return res


def print_summary(res):
    def line(name, c):
        a = c["all"]
        print(f"  {name:42s} " + " | ".join(
            f"{q}: r {a[q].get('r', np.nan):+.2f} R2 {a[q].get('R2', np.nan):+.2f} slope {a[q].get('slope', np.nan):+.2f}"
            for q in ("e1", "e2", "sigma")))
    v = res["val"]
    print("== val (no augmentation, K2 frame, adaptive moments i)")
    print(f"  mu eval loader vs stage loader: max |dmu| median {v['mu_eval_vs_stage_loader_max_abs']['median']:.2e}, "
          f"max {v['mu_eval_vs_stage_loader_max_abs']['max']:.2e}")
    print(f"  chi2/pixel D(mu) vs fixed draw: median {v['chi2_per_pixel_vs_fixed_draw']['median']:.3f} mean "
          f"{v['chi2_per_pixel_vs_fixed_draw']['mean']:.3f}; vs pseudo-GT mean: median "
          f"{v['chi2_per_pixel_vs_pg_mean']['median']:.3f}")
    for k in ("pg_draw_vs_pg_mean", "dvg_eval_loader_vs_pg_mean", "dvg_stage_loader_vs_pg_mean",
              "dvg_stage_loader_vs_fixed_draw", "rubin_vae_start_vs_pg_mean"):
        line(k, v[k])
    print("  by S/N (DVG stage loader vs pseudo-GT mean, e1 r / e2 r):")
    for b, c in v["dvg_stage_loader_vs_pg_mean"].items():
        if b != "all":
            print(f"    {b:12s} n {c['e1'].get('n', 0):5d}  {c['e1'].get('r', np.nan):+.2f} / {c['e2'].get('r', np.nan):+.2f}")
    t = res["train"]
    print("== train (training loader, D4 augmentation)")
    for k in ("dvg_vs_augmented_pg_mean", "dvg_vs_augmented_target", "dvg_vs_unaugmented_pg_mean"):
        line(k, t[k])
    print("  by D4 element (DVG vs augmented pseudo-GT mean, e1 r / e2 r):")
    for el, c in t["by_d4_element"].items():
        print(f"    {el:10s} n {c['e1'].get('n', 0):4d}  {c['e1'].get('r', np.nan):+.2f} / {c['e2'].get('r', np.nan):+.2f}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--pseudo-gt", required=True)
    ap.add_argument("--n-val", type=int, default=1500)
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    run(MLConfig.load(a.config, a.set), a.pseudo_gt, a.n_val, a.n_train, a.out)


if __name__ == "__main__":
    main()
