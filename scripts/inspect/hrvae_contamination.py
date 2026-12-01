# hrvae_contamination.py
# Anna Preto
# AstroDeep Project
# HR-VAE, step 0b (2026-12-01, Anna): approximate contamination of the individual Euclid targets (VIS) built from the
# existing D2 masks (M_c = ~fill & ~mask, M_r = fill & ~mask, E = euclid_flux_unmasked), by elliptical radial
# profiles of the two galaxies. No new cut; the aim is to judge the individual supervision and anticipate a bias of
# the residual NLL.
#   central   adaptive moments of E on M_c at the target position -> centroid, axis ratio q, angle; elliptical radius
#             r^2 = q u^2 + v^2 / q (u along the major axis); profile = mean of E (signed: noise-unbiased, no positive
#             clipping) in 1-px elliptical annuli over the M_c pixels, made non-increasing and >= 0; model C(r) over the
#             whole stamp (the annuli of M_c sample every radius, so C is defined inside M_r too).
#   companion its own segment S_p = the connected component of fill holding the catalogue position (the other
#             neighbours left apart); the same profile from the S_p pixels of E - C (the central's model removed),
#             extended beyond the segment by an exponential fitted on its outer annuli; model P.
# Quantities per blend (model sums, never sums of positive pixels):
#   frac_central_in_Mr    = sum_{M_r} C / sum C          central flux falling in M_r
#   central_rel_residual  = sum_{M_r} C / sum_{M_r} E    central contamination relative to the residual signal in M_r
#   central_rel_segment   = sum_{S_p} C / sum_{S_p} E    the same in the main companion's segment only
#   companion_left_in_Mc  = sum_{M_c} P / sum P          companion flux remaining in M_c (inverse contamination)
#   companion_rel_central = sum_{M_c} P / sum C          the same relative to the central's flux
# Synthetic check (tests): the central share in M_r exact to 0.01; the companion's wings left in M_c overestimated
# (0.20 for 0.15 on an exponential disc whose segment ends at 3.3 scale lengths): an upper bound, not an estimate.
# by separation, contrast (VIS flux ratio companion / central), S/N_i, orientation |cos 2 (theta_c - phi)| (1:
# companion along the central's major axis). Approximate: uncatalogued sources, noise in the profiles.
# Usage: python scripts/inspect/hrvae_contamination.py <ML config> [--split val] [--max-rows N]

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import hrvae_masks_check as hm  # noqa: E402

T0 = time.time()
BINS = dict(separation=(0, 1.0, 1.5, 2.0, 1e9), contrast=(0, 0.3, 0.6, 1.0, 1e9), snr_i=(0, 10, 20, 50, 1e9),
            alignment=(0, 0.3, 0.7, 1.01))
KEYS = ("frac_central_in_Mr", "central_rel_residual", "central_rel_segment", "companion_left_in_Mc",
        "companion_rel_central")


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def ellipse(img, w, xy):
    from dp2_cutouts.pairs import common
    m = common.moments(img, w.astype(np.int32), (float(xy[0]), float(xy[1])))
    if not m["ok"] or not np.isfinite(m["e1"]):
        return float(xy[0]), float(xy[1]), 1.0, 0.0, False
    e = min(float(np.hypot(m["e1"], m["e2"])), 0.95)
    return float(m["x"]), float(m["y"]), float(np.sqrt((1 - e) / (1 + e))), 0.5 * float(np.arctan2(m["e2"], m["e1"])), True


def radius(shape, x0, y0, q, th):
    yy, xx = np.indices(shape)
    dx, dy = xx - x0, yy - y0
    u = dx * np.cos(th) + dy * np.sin(th)
    v = -dx * np.sin(th) + dy * np.cos(th)
    return np.sqrt(q * u * u + v * v / q)


def profile(img, sel, r, rmax=45, min_px=5, extrapolate=False):
    # mean of img over sel in 1-px annuli of r, non-increasing, >= 0; annuli with < min_px pixels: the previous value
    # (or, with extrapolate, an exponential fitted on the populated outer half)
    k = np.minimum(r.astype(int), rmax)
    s = np.bincount(k[sel], img[sel], minlength=rmax + 1)
    n = np.bincount(k[sel], minlength=rmax + 1)
    prof = np.where(n >= min_px, s / np.maximum(n, 1), np.nan)
    good = np.flatnonzero(np.isfinite(prof))
    if not len(good):
        return np.zeros(rmax + 1)
    if extrapolate:
        half = good[good >= good.max() / 2]
        pos = half[prof[half] > 0]
        if len(pos) >= 2:
            b, a = np.polyfit(pos, np.log(prof[pos]), 1)
            far = np.arange(rmax + 1) > good.max()
            prof[far] = np.exp(a + min(b, -1e-3) * np.arange(rmax + 1)[far])
    prof[:good[0]] = prof[good[0]]                   # inner annuli with too few pixels: the first populated value
    for i in range(1, rmax + 1):                     # holes: the previous value; then non-increasing
        if not np.isfinite(prof[i]):
            prof[i] = prof[i - 1]
    return np.clip(np.minimum.accumulate(prof), 0, None)


def analyse_one(E, fill, bad, t_e, p_e):
    mc, mr = ~fill & ~bad, fill & ~bad
    xc, yc, qc, thc, okc = ellipse(E, mc, t_e)
    rc = radius(E.shape, xc, yc, qc, thc)
    C = profile(E, mc, rc)[np.minimum(rc.astype(int), 45)]
    seg = ac.component_at(mr, p_e)
    out = dict(theta_c=thc, ok=okc and seg.any())
    if seg.any():
        Ep = E - C                                   # the central's model removed before fitting the companion
        xp, yp, qp, thp, _ = ellipse(Ep, seg, p_e)
        rp = radius(E.shape, xp, yp, qp, thp)
        P = profile(Ep, seg, rp, extrapolate=True)[np.minimum(rp.astype(int), 45)]
    else:
        P = np.zeros_like(E)
    sC, sP = C.sum(), P.sum()
    eR, eS = E[mr].sum(), E[seg].sum()
    out.update(frac_central_in_Mr=C[mr].sum() / sC if sC > 0 else np.nan,
               central_rel_residual=C[mr].sum() / eR if eR > 0 else np.nan,
               central_rel_segment=C[seg].sum() / eS if eS > 0 else np.nan,
               companion_left_in_Mc=P[mc].sum() / sP if sP > 0 else np.nan,
               companion_rel_central=P[mc].sum() / sC if sC > 0 else np.nan)
    out.update(bands(E, fill, bad, C, P, seg, p_e))
    return out


WIDTHS = (0, 1, 2, 4)


def bands(E, fill, bad, C, P, seg, p_e):
    # Exclusion bands at the neighbours' mask boundary (2026-12-01, Anna), the two sides apart (3x3 square steps):
    #   M_c(d) = ~dilate(fill, d) & ~bad     (d: outward, removes the neighbours' wings from the central target)
    #   M_r(e) =  erode(fill, e)  & ~bad     (e: inward, removes the central's wings from the residual target; the
    #                                         stamp edge does not erode: the mask continues beyond it)
    # central side (d): central flux without individual supervision (C outside M_c(d)) / C, residual -> central
    #   contamination (P in M_c(d)) / (C in M_c(d)), valid pixels kept in M_c(d);
    # residual side (e): central -> residual contamination (C in M_r(e)) / (E in M_r(e)) and in the main companion's
    #   segment, companion flux without individual supervision (P outside M_r(e)) / P, valid pixels kept in M_r(e),
    #   the companion's segment emptied, its centre outside M_r(e).
    from scipy import ndimage
    sq = np.ones((3, 3), bool)
    valid = ~bad
    sC, sP = C.sum(), P.sum()
    o = {}
    for w in WIDTHS:
        dil = ndimage.binary_dilation(fill, sq, iterations=w) if w else fill
        mc = ~dil & valid
        o[f"c{w}_central_unsupervised"] = C[~mc].sum() / sC if sC > 0 else np.nan
        o[f"c{w}_companion_rel_central"] = P[mc].sum() / C[mc].sum() if C[mc].sum() > 0 else np.nan
        o[f"c{w}_valid_kept"] = (mc.sum() / max((~fill & valid).sum(), 1))
        ero = ndimage.binary_erosion(fill, sq, iterations=w, border_value=1) if w else fill
        mr = ero & valid
        sg = seg & mr
        eR, eS = E[mr].sum(), E[sg].sum()
        o[f"r{w}_central_rel_residual"] = C[mr].sum() / eR if eR > 0 else np.nan
        o[f"r{w}_central_rel_segment"] = C[sg].sum() / eS if eS > 0 else np.nan
        o[f"r{w}_companion_unsupervised"] = P[~sg].sum() / sP if sP > 0 else np.nan
        o[f"r{w}_valid_kept"] = mr.sum() / max((fill & valid).sum(), 1)
        o[f"r{w}_segment_empty"] = float(seg.any() and not sg.any())
        if np.all(np.isfinite(p_e)):
            ix, iy = int(round(p_e[0])), int(round(p_e[1]))
            inside = 0 <= ix < E.shape[1] and 0 <= iy < E.shape[0]
            o[f"r{w}_centre_out"] = float(inside and not mr[iy, ix])
        else:
            o[f"r{w}_centre_out"] = np.nan
    return o


BAND_KEYS = tuple(f"c{w}_{k}" for w in WIDTHS for k in ("central_unsupervised", "companion_rel_central",
                                                         "valid_kept")) + \
    tuple(f"r{w}_{k}" for w in WIDTHS for k in ("central_rel_residual", "central_rel_segment",
                                                 "companion_unsupervised", "valid_kept", "segment_empty",
                                                 "centre_out"))


def run(cfg, split="val", out=None, chunk=512, max_rows=None):
    from pathlib import Path

    from dp2_cutouts.deblend import data, geometry
    vs = float(cfg["euclid"]["pixel_scale"])
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    n_r, n_e = int(cfg["rubin"]["stamp_px"]), int(cfg["euclid"]["stamp_px"])
    d = Path(out) if out else data.deblend_dir(cfg) / "diagnostics" / "hrvae_masks"
    d.mkdir(parents=True, exist_ok=True)
    cols = tuple(dict.fromkeys(data.train_columns(cfg, "d2") + geometry.D2_COLUMNS +
                               ("euclid_subpixel_dx", "euclid_subpixel_dy", "snr_i")))
    ds = data.D2Batches(cfg, split, 1, False, meta_columns=cols, fields=("blend",))
    st, meta = ds.st, ds.st.meta
    rows = np.asarray(ds.rows_all, int)
    if max_rows:
        rows = rows[:int(max_rows)]
    unm = "euclid_flux_unmasked" if "euclid_flux_unmasked" in st.names() else "euclid_flux"
    m = meta.iloc[rows].reset_index(drop=True)
    pt = geometry.load_partner_table(cfg)
    pos = hm.positions(m, pt, n_r, n_e, vs, cfg["deblend"]["d2_centering"])
    a_p = pt.set_index(["group_id", "euclid_object_id"]).reindex(
        list(zip(m["group_id"].astype(str), m["euclid_object_id"].astype(np.int64))))["partner_a_e"].to_numpy(float)
    ALL = KEYS + ("theta_c",) + BAND_KEYS
    res = {k: np.full(len(rows), np.nan) for k in ALL}
    for s0 in range(0, len(rows), chunk):
        r = rows[s0:s0 + chunk]
        E = st.take(unm, r)[..., vis].astype(np.float64)
        fill = st.take("euclid_fill", r).astype(bool)
        bad = st.take("euclid_mask", r)[..., vis].astype(bool)
        for j in range(len(r)):
            o = analyse_one(E[j], fill[j], bad[j], pos["t_e"][s0 + j], pos["p_e"][s0 + j])
            for k in ALL:
                res[k][s0 + j] = o[k]
        note(f"{split}: {min(s0 + chunk, len(rows))}/{len(rows)}")
    fr = 10 ** (-0.4 * (m["partner_vis_mag"].to_numpy(float) - m["euclid_vis_mag"].to_numpy(float))) \
        if "partner_vis_mag" in m else np.full(len(m), np.nan)
    var = dict(separation=pos["sep_arcsec"], contrast=fr,
               snr_i=m["snr_i"].to_numpy(float) if "snr_i" in m else np.full(len(m), np.nan),
               alignment=np.abs(np.cos(2 * (res["theta_c"] - pos["angle"]))), companion_size=a_p)
    q = lambda v: dict(median=float(np.nanmedian(v)), q90=float(np.nanpercentile(v, 90)), n=int(np.isfinite(v).sum()))  # noqa: E731
    summary = dict(n=int(len(rows)), split=split, all={k: q(res[k]) for k in KEYS}, by={})
    for name, edges in BINS.items():
        v = var[name]
        summary["by"][name] = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (v >= lo) & (v < hi)
            if sel.sum():
                summary["by"][name][f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = \
                    dict(n=int(sel.sum()), **{k: q(res[k][sel]) for k in KEYS})
    # exclusion bands: every quantity overall and by separation, contrast, S/N_i, companion size (a_e, VIS px)
    qm = lambda v: dict(median=float(np.nanmedian(v)), q90=float(np.nanpercentile(v, 90)),  # noqa: E731
                        mean=float(np.nanmean(v)))
    summary["bands"] = dict(all={k: qm(res[k]) for k in BAND_KEYS}, by={})
    for name in ("separation", "contrast", "snr_i", "companion_size"):
        v, edges = var[name], BAND_BINS[name]
        summary["bands"]["by"][name] = {}
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (v >= lo) & (v < hi)
            if sel.sum():
                summary["bands"]["by"][name][f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] =                     dict(n=int(sel.sum()), **{k: qm(res[k][sel]) for k in BAND_KEYS})
    (d / "contamination.json").write_text(json.dumps(summary, indent=1))
    print_summary(summary)
    print_bands(summary)
    note(f"written to {d / 'contamination.json'}")
    return summary


BAND_BINS = dict(separation=(0, 1.0, 1.5, 1e9), contrast=(0, 0.3, 0.6, 1e9), snr_i=(0, 10, 50, 1e9),
                 companion_size=(0, 2.0, 3.5, 1e9))


def print_bands(s):
    # rows: all, then each bin; median (fractions of rows: mean) of each side's quantities per width
    b = s["bands"]
    rows = [("all", b["all"])] + [(f"{nm} {k}", v) for nm, bb in b["by"].items() for k, v in bb.items()]
    print()
    print("========== exclusion band, central side: M_c = ~dilate(fill, d) (median; q90) ==========")
    print("  " + " " * 24 + "  ".join(f"d={w}: unsup. C | P/C in M_c | kept" for w in WIDTHS))
    for lab, v in rows:
        print(f"  {lab:24s}" + "  ".join(
            f"{v[f'c{w}_central_unsupervised']['median']:.3f} | {v[f'c{w}_companion_rel_central']['median']:.3f};"
            f"{v[f'c{w}_companion_rel_central']['q90']:.3f} | {v[f'c{w}_valid_kept']['median']:.3f}" for w in WIDTHS))
    print()
    print("========== exclusion band, residual side: M_r = erode(fill, e) (median; q90, fractions of blends) ==========")
    print("  " + " " * 24 + "  ".join(f"e={w}: C/E in M_r | C/E segment | unsup. P | kept | empty, centre out"
                                       for w in WIDTHS))
    for lab, v in rows:
        print(f"  {lab:24s}" + "  ".join(
            f"{v[f'r{w}_central_rel_residual']['median']:.3f};{v[f'r{w}_central_rel_residual']['q90']:.3f} | "
            f"{v[f'r{w}_central_rel_segment']['median']:.3f};{v[f'r{w}_central_rel_segment']['q90']:.3f} | "
            f"{v[f'r{w}_companion_unsupervised']['median']:.3f} | {v[f'r{w}_valid_kept']['median']:.3f} | "
            f"{v[f'r{w}_segment_empty']['mean']:.3f}, {v[f'r{w}_centre_out']['mean']:.3f}" for w in WIDTHS))


def print_summary(s):
    print(f"\n========== HR-VAE target contamination, D2 {s['split']} ({s['n']} blends): median / q90 ==========")
    print("  " + " " * 22 + "  ".join(f"{k:>22s}" for k in KEYS))
    rows = [("all", dict(n=s["n"], **s["all"]))] + [(f"{nm} {b}", v) for nm, bb in s["by"].items() for b, v in bb.items()]
    for lab, v in rows:
        print(f"  {lab:18s} {v['n']:5d} " + "  ".join(f"{v[k]['median']:>10.3f} /{v[k]['q90']:>9.3f}" for k in KEYS))


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out")
    ap.add_argument("--max-rows", type=int)
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.split, a.out, max_rows=a.max_rows)


if __name__ == "__main__":
    main()
