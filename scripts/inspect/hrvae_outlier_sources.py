# hrvae_outlier_sources.py
# Anna Preto
# AstroDeep Project
# HR-VAE (2026-12-01, Anna): which sources make the D2 scenes that dominate the scene NLL (top 5 % of the scenes =
# 99.8 % of the zero-model NLL on D2 val; the same in training: batch losses ~2e7 against ~4e3 for the central term).
# For the scenes ranked by zero-model NLL (sum 0.5 W E^2, the training's scene and weights, VIS):
#   - the brightest source of the scene: the connected component of the neighbours' mask (euclid_fill) holding the
#     peak (else the peak's neighbourhood), its share of the scene's NLL, and the gradient proxy sum W |E| (the
#     zero-model NLL gradient with respect to the model image is W E);
#   - its catalogue identity: the copaings Euclid catalogue of the patch, the object nearest to the peak's sky
#     position (offset from the target in VIS pixels of 0.1"), its magnitude, size, and every star / point-like /
#     spurious / quality / saturation column found; whether it is the D2 target, its companion, another member of the
#     group, or a source outside the blend;
#   - ivar anomalies (max / median on the source) and masked pixels on it;
#   - over all the D2 val scenes: share of the total NLL and of the gradient proxy held by sources outside the blend
#     classified as stars (when the catalogue has such a column), outside the blend otherwise, and by the blend.
# Figures of the top 20: scene, E_c target (M_c), E_r target (M_r), ivar, invalid mask, neighbours' mask; target (+),
# companion (x), peak (o). Nothing is removed. Usage: python scripts/inspect/hrvae_outlier_sources.py <ML config>
#        [--split val] [--n-top 20] [--n-class 700]

import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()
FLAG_RE = re.compile(r"point|star|spurious|flag|satur|class", re.I)


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def catalogue(cfg, patch_name, cache={}):
    import pandas as pd

    from dp2_cutouts.pipeline.patches import load_patches, patch_case
    from dp2_cutouts.stages.catalog_table import copaings_dir
    if patch_name not in cache:
        pcfg = cfg.pipeline()
        f = copaings_dir(patch_case(pcfg, load_patches(pcfg, [patch_name])[0])) / "catalogs" / "euclid.parquet"
        cache[patch_name] = pd.read_parquet(f) if f.exists() else None
    return cache[patch_name]


def scene(st, r, unm, vis):
    E = st.take(unm, [r])[0, ..., vis].astype(np.float64)
    iv = st.take("euclid_ivar", [r])[0, ..., vis].astype(np.float64)
    bad = st.take("euclid_mask", [r])[0, ..., vis].astype(bool)
    fill = st.take("euclid_fill", [r])[0].astype(bool)
    valid = ~bad & (iv > 0) & np.isfinite(E)
    W = np.where(valid, iv, 0.0)
    return np.where(np.isfinite(E), E, 0.0), W, bad, fill, valid


def analyse(cfg, m, r, E, W, bad, fill, partner_id, vs):
    from dp2_cutouts.pairs.common import sky_offset_arcsec
    n = E.shape[0]
    s = np.sqrt(W) * E
    py, px = np.unravel_index(int(np.argmax(s)), E.shape)
    src = ac.component_at(fill, (px, py), max_dist=2.0)
    if not src.any():
        yy, xx = np.indices(E.shape)
        src = np.hypot(xx - px, yy - py) <= 5
    nll, g = 0.5 * W * E * E, W * np.abs(E)
    tx = (n - 1) / 2 + float(m.get("euclid_subpixel_dx", -0.5))
    ty = (n - 1) / 2 + float(m.get("euclid_subpixel_dy", -0.5))
    out = dict(row=int(r), peak_sigma=float(s[py, px]), peak_xy=[int(px), int(py)],
               peak_dist_arcsec=float(np.hypot(px - tx, py - ty) * vs),
               src_npix=int(src.sum()), src_nll_share=float(nll[src].sum() / max(nll.sum(), 1e-30)),
               src_grad_share=float(g[src].sum() / max(g.sum(), 1e-30)), scene_nll=float(nll.sum()),
               src_masked_px=int((bad & src).sum()),
               src_ivar_max_over_median=float(W[src].max() / np.median(W[W > 0])) if (W > 0).any() else np.nan)
    cat = catalogue(cfg, str(m["group_id"]).split(":")[0])
    if cat is None:
        out["catalogue"] = "missing"
        return out
    w, nn = sky_offset_arcsec(float(m["euclid_ra"]), float(m["euclid_dec"]), cat["ra"].to_numpy(float),
                              cat["dec"].to_numpy(float))
    d = np.hypot(np.asarray(w) - (px - tx) * vs, np.asarray(nn) - (py - ty) * vs)
    j = int(np.argmin(d))
    obj = cat.iloc[j]
    grp = {int(x) for x in str(m.get("group_euclid_rows", "")).split(",") if x != ""}
    label = cat.index[j]
    oid = int(obj["object_id"]) if "object_id" in cat else None
    role = "target" if label == int(m.get("euclid_row", -1)) else \
        "companion" if (oid is not None and oid == partner_id) or (label in grp) else "outside the blend"
    out.update(cat_sep_arcsec=float(d[j]), cat_vis_mag=float(obj.get("vis_mag", np.nan)),
               cat_size=float(obj.get("size_true", np.nan)), role=role,
               flags={c: (obj[c].item() if hasattr(obj[c], "item") else obj[c]) for c in cat.columns
                      if FLAG_RE.search(c)})
    return out


def run(cfg, split="val", n_top=20, n_class=700, out=None, chunk=512):
    from pathlib import Path

    import pandas as pd

    from dp2_cutouts.deblend import data, geometry
    vs = float(cfg["euclid"]["pixel_scale"])
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    d = Path(out) if out else data.deblend_dir(cfg) / "diagnostics" / "hrvae_masks"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    cols = tuple(dict.fromkeys(data.train_columns(cfg, "d2") + geometry.D2_COLUMNS +
                               ("euclid_subpixel_dx", "euclid_subpixel_dy", "euclid_row", "group_euclid_rows",
                                "partner_euclid_object_id")))
    ds = data.D2Batches(cfg, split, 1, False, meta_columns=cols, fields=())
    st, meta = ds.st, ds.st.meta
    rows = np.asarray(ds.rows_all, int)
    unm = "euclid_flux_unmasked" if "euclid_flux_unmasked" in st.names() else "euclid_flux"
    nll = []
    for s0 in range(0, len(rows), chunk):
        r = rows[s0:s0 + chunk]
        E = st.take(unm, r)[..., vis].astype(np.float64)
        iv = st.take("euclid_ivar", r)[..., vis]
        bad = st.take("euclid_mask", r)[..., vis].astype(bool)
        W = np.where(~bad & (iv > 0) & np.isfinite(E), iv, 0.0)
        nll.append(0.5 * (W * np.nan_to_num(E) ** 2).sum((1, 2)))
        note(f"{split}: {min(s0 + chunk, len(rows))}/{len(rows)}")
    nll = np.concatenate(nll)
    order = np.argsort(-nll)
    pid = meta["partner_euclid_object_id"].to_numpy(np.int64) if "partner_euclid_object_id" in meta else None
    recs = []
    for k, i in enumerate(order[:max(n_top, n_class)]):
        r = rows[i]
        m = meta.iloc[r]
        E, W, bad, fill, valid = scene(st, r, unm, vis)
        try:
            recs.append(analyse(cfg, m, r, E, W, bad, fill, int(pid[r]) if pid is not None else None, vs))
        except Exception as e:  # noqa: BLE001 - reported, the others go on
            recs.append(dict(row=int(r), error=repr(e)))
        if k % 100 == 0:
            note(f"sources: {k + 1}/{max(n_top, n_class)}")
    tot = float(nll.sum())
    df = pd.DataFrame([x for x in recs if "error" not in x])
    res = dict(split=split, n=int(len(rows)), n_classified=int(len(df)), total_nll=tot,
               classified_nll_share=float(nll[order[:len(recs)]].sum() / tot))
    if len(df):
        df["src_nll"] = df["src_nll_share"] * df["scene_nll"]
        res["roles"] = {k: dict(n=int(len(v)), share_of_total_nll=float(v["src_nll"].sum() / tot))
                        for k, v in df.groupby("role")}
        fl = [c for c in (df["flags"].iloc[0] or {}).keys()] if "flags" in df else []
        res["flag_columns"] = fl
        res["src_nll_share_median"] = float(df["src_nll_share"].median())
        res["src_masked_any"] = float((df["src_masked_px"] > 0).mean())
        res["src_ivar_ratio_max"] = float(df["src_ivar_max_over_median"].max())
    res["top"] = recs[:n_top]
    (d / "outlier_sources.json").write_text(json.dumps(res, indent=1, default=str))
    print_res(res)
    figures(st, unm, vis, [x["row"] for x in recs[:n_top] if "row" in x], meta, d / "figures", split, vs)
    note(f"written to {d}")
    return res


def print_res(r):
    print(f"\n========== sources of the extreme D2 {r['split']} scenes ({r['n_classified']} scenes holding "
          f"{r['classified_nll_share']:.3f} of the total zero-model NLL) ==========")
    for k, v in (r.get("roles") or {}).items():
        print(f"  brightest source = {k:18s}: {v['n']:4d} scenes, its pixels hold {v['share_of_total_nll']:.3f} of the "
              "total D2 NLL")
    print(f"  median share of a scene's NLL in its brightest source: {r.get('src_nll_share_median', np.nan):.3f}; "
          f"sources with masked pixels: {r.get('src_masked_any', np.nan):.3f}; max ivar ratio on a source: "
          f"{r.get('src_ivar_ratio_max', np.nan):.3g}")
    print(f"  catalogue columns on star / quality / saturation: {r.get('flag_columns')}")
    print("  top: row | peak sigma | dist \" | role | cat sep \" | VIS mag | NLL share | grad share | masked px | ivar ratio | flags")
    for t in r["top"]:
        if "error" in t:
            print(f"    {t['row']}: {t['error']}")
            continue
        print(f"    {t['row']:7d} | {t['peak_sigma']:9.3g} | {t['peak_dist_arcsec']:4.1f} | {t.get('role', '-'):17s} | "
              f"{t.get('cat_sep_arcsec', np.nan):4.2f} | {t.get('cat_vis_mag', np.nan):5.2f} | {t['src_nll_share']:.3f} | "
              f"{t['src_grad_share']:.3f} | {t['src_masked_px']} | {t['src_ivar_max_over_median']:.3g} | {t.get('flags')}")


def figures(st, unm, vis, rows, meta, figs, split, vs):
    from dp2_cutouts.deblend import hrdata
    plt = ac.style(False)
    cols = ["scene E", "E_c (M_c)", "E_r (M_r)", "log ivar", "invalid", "neighbours' mask"]
    fig, axs = plt.subplots(len(rows), 6, figsize=(10, 1.75 * len(rows)), squeeze=False)
    for a, r in enumerate(rows):
        E, W, bad, fill, valid = scene(st, r, unm, vis)
        mc, mr = hrdata.masks(fill[None], valid[None])
        sig = float(np.median(1 / np.sqrt(W[W > 0]))) if (W > 0).any() else 1.0
        top = max(float(E.max()), 5 * sig)
        stretch = lambda img: ac.asinh_stretch(img, top, max(top / 1000, sig))  # noqa: E731
        py, px = np.unravel_index(int(np.argmax(np.sqrt(W) * E)), E.shape)
        n = E.shape[0]
        m = meta.iloc[r]
        tx, ty = (n - 1) / 2 + float(m.get("euclid_subpixel_dx", -0.5)), (n - 1) / 2 + float(m.get("euclid_subpixel_dy", -0.5))
        imgs = [(stretch(E), "gray_r"), (stretch(np.where(mc[0], E, 0)), "gray_r"), (stretch(np.where(mr[0], E, 0)), "gray_r"),
                (np.log10(np.maximum(W, 1e-30)), "viridis"), (bad, "Greys"), (fill, "Greys")]
        for j, (img, cm) in enumerate(imgs):
            ax = axs[a, j]
            ax.imshow(img, origin="lower", cmap=cm)
            ax.plot(tx, ty, "+", c="orange", ms=6)
            ax.plot(px, py, "o", mfc="none", c="red", ms=7)
            ax.set_xticks([])
            ax.set_yticks([])
            if a == 0:
                ax.set_title(cols[j], fontsize=7)
        axs[a, 0].set_ylabel(f"row {r}", fontsize=6)
    fig.text(0.01, 0.002, "+ target, o brightest pixel (S/N); asinh stretch to 1000 sigma", fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"hrvae_outlier_sources_{split}.{ext}", dpi=130)
    plt.close(fig)


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-top", type=int, default=20)
    ap.add_argument("--n-class", type=int, default=700)
    ap.add_argument("--out")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.split, a.n_top, a.n_class, a.out)


if __name__ == "__main__":
    main()
