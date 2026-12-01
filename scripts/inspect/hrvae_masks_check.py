# hrvae_masks_check.py
# Anna Preto
# AstroDeep Project
# HR-VAE, step 0 (2026-12-01, Anna): sanity checks of the central / residual Euclid targets built from the existing
# D2 arrays, before any training:
#   M_c = ~euclid_fill & ~euclid_mask          E_c = where(M_c, euclid_flux_unmasked, 0)
#   M_r =  euclid_fill & ~euclid_mask          E_r = where(M_r, euclid_flux_unmasked, 0)
# (euclid_fill: the neighbours' segmentation pixels that the D2 build replaced by sky; the pixels outside a mask are
# missing supervision, not zero-flux targets; the scene likelihood uses the whole unmasked E). VIS band only.
# Measured on the selected D2 val rows (the campaign's selections, 3 % threshold included):
#   - central light inside M_r: the share of the positive E_r flux lying nearer to the target than to the
#     companion (Voronoi split of the catalogue positions), and the share of the target-side flux (within 3 sigma_vis
#     of the target) that falls in M_r, by separation;
#   - the target centre inside M_r (should not happen), the companion centre inside M_r (should, mostly);
#   - D1: rows with fill pixels and their fraction (the D1 scene is the filled stamp: residual = 0 by construction);
#   - Rubin / VIS frames: target and companion positions in both stamps (catalogue, ab_common.positions_d2 convention).
# Figures (stay on Jean Zay): E, E_c, E_r, M_c, M_r, the target-side part of M_r, the Rubin i blend, positions marked;
# 8 closest separations, 8 around the median, 8 random.
# Usage: python scripts/inspect/hrvae_masks_check.py <ML config> [--split val] [--n-fig 24] [--out DIR]

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()
SEP_EDGES = (0, 1.0, 1.5, 2.0, 3.0, 1e9)


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def positions(meta, partner, n_r, n_e, vs, centering):
    from dp2_cutouts.deblend import geometry
    key = partner.set_index(["group_id", "euclid_object_id"])
    p = key.reindex(list(zip(meta["group_id"].astype(str), meta["euclid_object_id"].astype(np.int64))))
    part = p[["partner_ra", "partner_dec"]].rename(columns=dict(partner_ra="euclid_ra", partner_dec="euclid_dec"))
    m = meta.copy()
    if centering != "rubin":
        m["rc_offset_x_px"], m["rc_offset_y_px"] = 0.0, 0.0
    _ = geometry
    return ac.positions_d2(m, part.reset_index(drop=True), n_r, n_e, vs)


def run(cfg, split="val", n_fig=24, out=None, chunk=512, max_rows=None):
    from pathlib import Path

    from dp2_cutouts.deblend import data, geometry
    vs = float(cfg["euclid"]["pixel_scale"])
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    n_r, n_e = int(cfg["rubin"]["stamp_px"]), int(cfg["euclid"]["stamp_px"])
    d = Path(out) if out else data.deblend_dir(cfg) / "diagnostics" / "hrvae_masks"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    cols = tuple(dict.fromkeys(data.train_columns(cfg, "d2") + geometry.D2_COLUMNS +
                               ("euclid_subpixel_dx", "euclid_subpixel_dy", "sigma_vis_px", "snr_i")))
    ds = data.D2Batches(cfg, split, 1, False, meta_columns=cols, fields=("blend",))
    st, meta = ds.st, ds.st.meta
    rows = np.asarray(ds.rows_all, int)
    if max_rows:
        rows = rows[:int(max_rows)]
    names = st.names()
    unm = "euclid_flux_unmasked" if "euclid_flux_unmasked" in names else "euclid_flux"
    if unm != "euclid_flux_unmasked":
        note("WARNING: no euclid_flux_unmasked in this store (toy data): euclid_flux used instead")
    partner = geometry.load_partner_table(cfg)
    m = meta.iloc[rows].reset_index(drop=True)
    pos = positions(m, partner, n_r, n_e, vs, cfg["deblend"]["d2_centering"])
    sig = m["sigma_vis_px"].to_numpy(float) if "sigma_vis_px" in m else np.full(len(m), 3.0)
    yy, xx = np.indices((n_e, n_e))
    res = {k: np.full(len(rows), np.nan) for k in ("central_share_of_Er", "target_flux_in_Mr", "frac_Mr", "frac_Mc",
                                                   "target_in_Mr", "partner_in_Mr", "frac_invalid")}
    for s0 in range(0, len(rows), chunk):
        r = rows[s0:s0 + chunk]
        E = st.take(unm, r)[..., vis].astype(np.float64)
        fill = st.take("euclid_fill", r).astype(bool)
        bad = st.take("euclid_mask", r)[..., vis].astype(bool)
        for j in range(len(r)):
            i = s0 + j
            mc, mr = ~fill[j] & ~bad[j], fill[j] & ~bad[j]
            tx, ty = pos["t_e"][i]
            px, py = pos["p_e"][i]
            dt = np.hypot(xx - tx, yy - ty)
            dp = np.hypot(xx - px, yy - py) if np.isfinite(px) else np.full_like(dt, np.inf)
            near_t = dt < dp
            er = np.where(mr, E[j], 0.0)
            pos_er = np.clip(er, 0, None)
            res["central_share_of_Er"][i] = pos_er[near_t].sum() / pos_er.sum() if pos_er.sum() > 0 else np.nan
            core = (dt <= 3.0 * max(sig[i], 1.0)) & near_t & ~bad[j]
            ft = np.clip(E[j][core], 0, None).sum()
            res["target_flux_in_Mr"][i] = np.clip(E[j][core & mr], 0, None).sum() / ft if ft > 0 else np.nan
            res["frac_Mr"][i], res["frac_Mc"][i], res["frac_invalid"][i] = mr.mean(), mc.mean(), bad[j].mean()
            ix, iy = int(round(tx)), int(round(ty))
            res["target_in_Mr"][i] = float(mr[iy, ix]) if 0 <= ix < n_e and 0 <= iy < n_e else np.nan
            if np.isfinite(px):
                jx, jy = int(round(px)), int(round(py))
                res["partner_in_Mr"][i] = float(mr[jy, jx]) if 0 <= jx < n_e and 0 <= jy < n_e else np.nan
        note(f"D2 {split}: {min(s0 + chunk, len(rows))}/{len(rows)}")
    sep = pos["sep_arcsec"]
    summary = dict(n=int(len(rows)), split=split, source=unm, by_separation={})
    for lo, hi in zip(SEP_EDGES[:-1], SEP_EDGES[1:]):
        sel = (sep >= lo) & (sep < hi)
        if not sel.any():
            continue
        summary["by_separation"][f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = dict(
            n=int(sel.sum()), **{k: dict(median=float(np.nanmedian(v[sel])), q90=float(np.nanpercentile(v[sel], 90)),
                                         mean=float(np.nanmean(v[sel]))) for k, v in res.items()})
    summary["all"] = {k: dict(median=float(np.nanmedian(v)), q90=float(np.nanpercentile(v, 90)),
                              mean=float(np.nanmean(v))) for k, v in res.items()}
    summary["rubin_partner_inside_stamp"] = float(np.mean(np.all((pos["p_r"] >= 0) & (pos["p_r"] <= n_r - 1), 1)))
    # D1: the filled stamp is the scene (residual 0); how much was filled
    ds1 = data.D1Batches(cfg, split, 1, False, fields=("rubin",), meta_columns=data.train_columns(cfg, "d1"))
    r1 = np.asarray(ds1.rows_all, int)
    r1 = np.sort(np.random.default_rng(0).choice(r1, min(5000, len(r1)), replace=False))
    f1 = ds1.st.take("euclid_fill", r1).astype(bool) if "euclid_fill" in ds1.st.names() else np.zeros((len(r1), 1))
    ff = f1.reshape(len(r1), -1).mean(1)
    summary["d1"] = dict(n=int(len(r1)), rows_with_fill=float(np.mean(ff > 0)), fill_fraction_median=float(np.median(ff)),
                         fill_fraction_q90=float(np.percentile(ff, 90)))
    (d / "masks_check.json").write_text(json.dumps(summary, indent=1))
    print_summary(summary)
    figures(cfg, st, rows, pos, sep, unm, vis, d / "figures", n_fig, split)
    note(f"written to {d}")
    return summary


def print_summary(s):
    print(f"\n========== HR-VAE targets on D2 {s['split']} ({s['n']} rows, {s['source']}) ==========")
    keys = ("central_share_of_Er", "target_flux_in_Mr", "target_in_Mr", "partner_in_Mr", "frac_Mr", "frac_invalid")
    print("  separation    n      " + "  ".join(f"{k} (median / q90)" for k in keys))
    for b, v in list(s["by_separation"].items()) + [("all", dict(n=s["n"], **s["all"]))]:
        print(f"  {b:10s} {v['n']:6d}  " + "  ".join(f"{v[k]['median']:.3f} / {v[k]['q90']:.3f}" for k in keys))
    print("  target_in_Mr / partner_in_Mr: the means are the fractions of rows (" +
          f"all: {s['all']['target_in_Mr']['mean']:.4f} / {s['all']['partner_in_Mr']['mean']:.4f})")
    print(f"  companion inside the Rubin stamp: {s['rubin_partner_inside_stamp']:.4f}")
    print(f"  D1 ({s['d1']['n']} rows): with fill pixels {s['d1']['rows_with_fill']:.3f}, fill fraction median "
          f"{s['d1']['fill_fraction_median']:.4f}, q90 {s['d1']['fill_fraction_q90']:.4f}")


def figures(cfg, st, rows, pos, sep, unm, vis, figs, n_fig, split):
    plt = ac.style(False)
    order = np.argsort(sep)
    k = max(1, n_fig // 3)
    mid = len(order) // 2
    rng = np.random.default_rng(1)
    pick = list(order[:k]) + list(order[max(0, mid - k // 2):mid + (k - k // 2)]) + \
        list(rng.choice(len(order), min(k, len(order)), replace=False))
    pick = list(dict.fromkeys(int(p) for p in pick))[:n_fig]
    ib = list(cfg["rubin"]["bands"]).index("i")
    cols = ["E (unmasked)", "E_c", "E_r", "M_c", "M_r", "M_r near target", "Rubin i blend"]
    fig, axs = plt.subplots(len(pick), len(cols), figsize=(1.7 * len(cols), 1.75 * len(pick)), squeeze=False)
    n_e = int(cfg["euclid"]["stamp_px"])
    yy, xx = np.indices((n_e, n_e))
    for a, i in enumerate(pick):
        r = rows[i]
        E = st.take(unm, [r])[0, ..., vis]
        fill = st.take("euclid_fill", [r])[0].astype(bool)
        bad = st.take("euclid_mask", [r])[0, ..., vis].astype(bool)
        mc, mr = ~fill & ~bad, fill & ~bad
        tx, ty = pos["t_e"][i]
        px, py = pos["p_e"][i]
        near_t = np.hypot(xx - tx, yy - ty) < np.hypot(xx - px, yy - py)
        ivar = st.take("euclid_ivar", [r])[0, ..., vis]
        s = float(np.median(1 / np.sqrt(ivar[ivar > 0]))) if (ivar > 0).any() else 1.0
        top = max(float(np.nanmax(E)), 5 * s)
        sfx = "_rc" if cfg["deblend"]["d2_centering"] == "rubin" and "rubin_flux_rc" in st.names() else ""
        R = st.take(f"rubin_flux{sfx}", [r])[0, ..., ib]
        riv = st.take(f"rubin_ivar{sfx}", [r])[0, ..., ib]
        sr = float(np.median(1 / np.sqrt(riv[riv > 0]))) if (riv > 0).any() else 1.0
        panels = [("e", E), ("e", np.where(mc, E, 0)), ("e", np.where(mr, E, 0)), ("m", mc), ("m", mr),
                  ("m", mr & near_t), ("r", R)]
        for j, (kind, img) in enumerate(panels):
            ax = axs[a, j]
            if kind == "e":
                ax.imshow(ac.asinh_stretch(img, top, max(top / 10, s)), origin="lower", cmap="gray_r", vmin=0, vmax=1)
                ax.plot(tx, ty, "+", c="orange", ms=6, mew=0.8)
                ax.plot(px, py, "x", c="cyan", ms=6, mew=0.8)
            elif kind == "m":
                ax.imshow(img, origin="lower", cmap="Greys", vmin=0, vmax=1)
                ax.plot(tx, ty, "+", c="orange", ms=6, mew=0.8)
                ax.plot(px, py, "x", c="cyan", ms=6, mew=0.8)
            else:
                rt = max(float(np.nanmax(R)), 5 * sr)
                ax.imshow(ac.asinh_stretch(img, rt, max(rt / 10, sr)), origin="lower", cmap="gray_r", vmin=0, vmax=1)
                ax.plot(*pos["t_r"][i], "+", c="orange", ms=6, mew=0.8)
                ax.plot(*pos["p_r"][i], "x", c="cyan", ms=6, mew=0.8)
            ax.set_xticks([])
            ax.set_yticks([])
            if a == 0:
                ax.set_title(cols[j], fontsize=7)
        axs[a, 0].set_ylabel(f"sep {sep[i]:.2f}\"", fontsize=6)
    fig.text(0.01, 0.003, "+ target, x companion (catalogue); rows: 1/3 closest separations, 1/3 near the median, "
             "1/3 random; masks black = 1", fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figs / f"hrvae_targets_{split}.{ext}", dpi=150)
    plt.close(fig)


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n-fig", type=int, default=24)
    ap.add_argument("--out")
    ap.add_argument("--max-rows", type=int)
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.split, a.n_fig, a.out, max_rows=a.max_rows)


if __name__ == "__main__":
    main()
