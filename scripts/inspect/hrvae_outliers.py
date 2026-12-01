# hrvae_outliers.py
# Anna Preto
# AstroDeep Project
# HR-VAE (2026-12-01, Anna): the D2 scenes that dominate the scene NLL. The pilots of hr1a had a zero-model chi2 per
# pixel of 1 932 on average on D2 val (1.5 on D1), 186 659 for the worst scene. Here, with the scene and weights of the
# training (hrdata.d2_items: E = euclid_flux_unmasked, W = euclid_ivar on the valid pixels; D1: the filled stamp and its
# weights), no augmentation, VIS:
#   - zero-model chi2 per valid pixel of every scene (sum W E^2 / N): quantiles, D2 and D1;
#   - share of the total zero-model NLL (sum 0.5 W E^2) held by the 0.1 %, 1 %, 5 % most extreme scenes;
#   - units / sky / weights D1 vs D2: median sky sigma (1 / sqrt(ivar)), median background (pixels > 2" from the
#     centre, outside the neighbours' mask), ivar max / median per scene, peak pixel in sigma;
#   - the top outliers: row, ids, magnitudes, chi2, peak in sigma, where the peak lies (distance to the centre, inside
#     the neighbours' mask or not), the fraction of masked pixels, ivar max / median: a star / bright galaxy (peak in
#     the neighbours' mask), a saturation or artefact (huge ivar or peak with masked pixels around), or the central;
#   - figures of the top 12: scene, ivar, masks (validity, neighbours), the peak marked.
# Nothing is removed. Usage: python scripts/inspect/hrvae_outliers.py <ML config> [--split val] [--n-d1 5000]

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def scene_stats(E, iv, bad, fill):
    # per scene: zero-model chi2 per valid pixel, NLL, peak (sigma), its position, sky sigma, background, ivar ratio
    B, n, _ = E.shape
    valid = ~bad & (iv > 0) & np.isfinite(E)
    W = np.where(valid, iv, 0.0)
    E = np.where(np.isfinite(E), E, 0.0)
    nv = np.maximum(valid.sum((1, 2)), 1)
    e2 = W * E * E
    s = np.sqrt(W) * E
    yy, xx = np.indices((n, n))
    far = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) > 20
    out = dict(chi2=e2.sum((1, 2)) / nv, nll=0.5 * e2.sum((1, 2)), npix=nv)
    k = np.argmax(s.reshape(B, -1), 1)
    py, px = np.divmod(k, n)
    out["peak_sigma"] = s.reshape(B, -1)[np.arange(B), k]
    out["peak_dist_px"] = np.hypot(px - (n - 1) / 2, py - (n - 1) / 2)
    out["peak_in_fill"] = fill[np.arange(B), py, px].astype(float)
    out["masked_frac"] = 1 - valid.mean((1, 2))
    med_iv = np.array([np.median(W[i][valid[i]]) if valid[i].any() else np.nan for i in range(B)])
    out["sky_sigma"] = 1 / np.sqrt(med_iv)
    out["ivar_max_over_median"] = np.array([W[i].max() for i in range(B)]) / med_iv
    bg = valid & far[None] & ~fill
    out["background"] = np.array([np.median(E[i][bg[i]]) if bg[i].any() else np.nan for i in range(B)])
    return out


def run(cfg, split="val", n_d1=5000, out=None, chunk=512, n_fig=12):
    from pathlib import Path

    from dp2_cutouts.deblend import data
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    d = Path(out) if out else data.deblend_dir(cfg) / "diagnostics" / "hrvae_masks"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    cols = tuple(dict.fromkeys(data.train_columns(cfg, "d2") + ("partner_vis_mag", "group_id", "euclid_object_id")))
    ds = data.D2Batches(cfg, split, 1, False, meta_columns=cols, fields=())
    st = ds.st
    rows = np.asarray(ds.rows_all, int)
    unm = "euclid_flux_unmasked" if "euclid_flux_unmasked" in st.names() else "euclid_flux"
    acc = {}
    for s0 in range(0, len(rows), chunk):
        r = rows[s0:s0 + chunk]
        o = scene_stats(st.take(unm, r)[..., vis].astype(np.float64), st.take("euclid_ivar", r)[..., vis],
                        st.take("euclid_mask", r)[..., vis].astype(bool), st.take("euclid_fill", r).astype(bool))
        for k, v in o.items():
            acc.setdefault(k, []).append(v)
        note(f"D2 {split}: {min(s0 + chunk, len(rows))}/{len(rows)}")
    s2 = {k: np.concatenate(v) for k, v in acc.items()}
    # D1: the filled stamp and its weights, as the training (hrdata.d1_items)
    ds1 = data.D1Batches(cfg, split, 1, False, fields=("euclid",), meta_columns=data.train_columns(cfg, "d1"))
    r1 = np.sort(np.random.default_rng(0).choice(np.asarray(ds1.rows_all, int), min(n_d1, len(ds1.rows_all)),
                                                 replace=False))
    acc = {}
    for s0 in range(0, len(r1), chunk):
        r = r1[s0:s0 + chunk]
        fill1 = ds1.st.take("euclid_fill", r).astype(bool) if "euclid_fill" in ds1.st.names() else \
            np.zeros((len(r),) + ds1.st.take("euclid_flux", r[:1]).shape[1:3], bool)
        o = scene_stats(ds1.st.take("euclid_flux", r)[..., vis].astype(np.float64), ds1.st.take("euclid_ivar", r)[..., vis],
                        ds1.st.take("euclid_mask", r)[..., vis].astype(bool) | fill1, fill1)
        for k, v in o.items():
            acc.setdefault(k, []).append(v)
    s1 = {k: np.concatenate(v) for k, v in acc.items()}
    q = lambda v: {f"q{p}": float(np.nanpercentile(v, p)) for p in (50, 90, 99, 99.9, 100)}  # noqa: E731
    res = dict(split=split, n_d2=int(len(rows)), n_d1=int(len(r1)), chi2={"d2": q(s2["chi2"]), "d1": q(s1["chi2"])})
    order = np.argsort(-s2["nll"])
    tot = s2["nll"].sum()
    res["nll_share_of_extreme_d2"] = {f"top {f * 100:g} %": float(s2["nll"][order[:max(1, int(round(f * len(order))))]].sum() / tot)
                                      for f in (0.001, 0.01, 0.05)}
    res["units"] = {name: {k: float(np.nanmedian(s[k])) for k in ("sky_sigma", "background", "ivar_max_over_median",
                                                                  "masked_frac")} for name, s in (("d2", s2), ("d1", s1))}
    m = st.meta.iloc[rows[order[:30]]]
    res["top"] = [dict(row=int(rows[i]), group_id=str(m["group_id"].iloc[j]), euclid_object_id=int(m["euclid_object_id"].iloc[j]),
                       euclid_vis_mag=float(m["euclid_vis_mag"].iloc[j]),
                       partner_vis_mag=float(m["partner_vis_mag"].iloc[j]) if "partner_vis_mag" in m else None,
                       **{k: float(s2[k][i]) for k in ("chi2", "nll", "peak_sigma", "peak_dist_px", "peak_in_fill",
                                                        "masked_frac", "ivar_max_over_median", "sky_sigma", "background")})
                  for j, i in enumerate(order[:30])]
    (d / "outliers.json").write_text(json.dumps(res, indent=1))
    print_res(res)
    figures(st, unm, vis, rows[order[:n_fig]], d / "figures", split)
    note(f"written to {d}")
    return res


def print_res(r):
    print(f"\n========== zero-model chi2 per valid pixel (D2 {r['split']} {r['n_d2']}, D1 {r['n_d1']}) ==========")
    for k, v in r["chi2"].items():
        print(f"  {k}: " + "  ".join(f"{p} {x:.4g}" for p, x in v.items()))
    print("  share of the total D2 zero-model NLL: " + ", ".join(f"{k} {v:.3f}" for k, v in r["nll_share_of_extreme_d2"].items()))
    print("  units (medians): " + " | ".join(f"{k}: " + ", ".join(f"{a} {b:.4g}" for a, b in v.items()) for k, v in r["units"].items()))
    print("  top scenes: row, chi2, peak sigma, peak distance px, peak in neighbours' mask, masked frac, ivar max/median, mag c/p")
    for t in r["top"][:20]:
        print(f"    {t['row']:7d} {t['chi2']:10.4g} {t['peak_sigma']:9.4g} {t['peak_dist_px']:5.1f} {t['peak_in_fill']:.0f} "
              f"{t['masked_frac']:.3f} {t['ivar_max_over_median']:8.3g}  {t['euclid_vis_mag']:.2f} / {t['partner_vis_mag']}")


def figures(st, unm, vis, rows, figs, split):
    plt = ac.style(False)
    cols = ["scene E", "ivar", "invalid", "neighbours' mask"]
    fig, axs = plt.subplots(len(rows), 4, figsize=(7, 1.8 * len(rows)), squeeze=False)
    for a, r in enumerate(rows):
        E = st.take(unm, [r])[0, ..., vis]
        iv = st.take("euclid_ivar", [r])[0, ..., vis]
        bad = st.take("euclid_mask", [r])[0, ..., vis].astype(bool)
        fill = st.take("euclid_fill", [r])[0].astype(bool)
        sig = float(np.median(1 / np.sqrt(iv[iv > 0]))) if (iv > 0).any() else 1.0
        top = max(float(np.nanmax(E)), 5 * sig)
        py, px = np.unravel_index(np.nanargmax(np.sqrt(np.maximum(iv, 0)) * np.nan_to_num(E)), E.shape)
        for j, img in enumerate((ac.asinh_stretch(E, top, max(top / 100, sig)), np.log10(np.maximum(iv, 1e-30)), bad, fill)):
            ax = axs[a, j]
            ax.imshow(img, origin="lower", cmap="gray_r" if j == 0 else "viridis" if j == 1 else "Greys")
            ax.plot(px, py, "x", c="red", ms=5)
            ax.set_xticks([])
            ax.set_yticks([])
            if a == 0:
                ax.set_title(cols[j], fontsize=7)
        axs[a, 0].set_ylabel(f"row {r}", fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"hrvae_outliers_{split}.{ext}", dpi=130)
    plt.close(fig)


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-d1", type=int, default=5000)
    ap.add_argument("--out")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.split, a.n_d1, a.out)


if __name__ == "__main__":
    main()
