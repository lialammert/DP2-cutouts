# shape_gallery.py
# Anna Preto
# AstroDeep Project
# Deblends that work on very elongated galaxies, at high S/N (2026-12-02, Anna): from the ab_predict cache only (CPU, no
# model run). Elongation = the PSF-corrected VIS shape (REGAUSS, Gaussian VIS PSF, neighbours masked) as an axis
# ratio q = sqrt((1 - |e|) / (1 + |e|)) (e a distortion): a small, very elongated galaxy has a modest observed |e|
# (the PSF rounds it) but a small q. Targets: D2, S/N_i >= --min-snr, q_VIS <= --max-q, and the student's shape close
# to the VIS one (|e_student - e_VIS| <= --max-err per component, observed adaptive moments, the shape_compare
# convention), the most elongated first. One row per target:
#   Rubin blend (i)   the input X, target (+) and partner (o) at their catalogue positions, and the sources Rubin's
#                     detection finds in it (black x; ab_common.detect, PSF-matched filter, --det-thresh sigma);
#   A, B deblend      the mean of their K Rubin-only draws decoded by K2 (i band), and blend - deblend in units of the
#                     pixel noise (+-5 sigma: the target should vanish, the partner remain), with the same detection
#                     run on the residual: black x = matched (radius.json of unrecognized_blends, else 0.6") to a
#                     detection of the blend itself, green x = new (an unrecognized blend recovered);
#   VIS observed      neighbour masks outlined in red; A, B VIS: their VIS draw means (K1's decoder).
# Under every image, the target's ellipticity (e1, e2) as raw adaptive moments ("mom", PSF included) and corrected for
# the PSF of that image ("RG", REGAUSS: Rubin catalogue PSF on the Rubin images, VIS PSF on the VIS ones), and q from
# RG. Blend and VIS observed: measured here at the target position (blend: no deblending, the partner's light
# included; VIS: neighbours masked). Deblends and generated VIS: mean over the student's single draws (ab_predict's
# cal_<rubin|vis>_<run>_*), not the shape of the mean image shown.
# Writes a PDF (and a PNG). Usage: python scripts/inspect/shape_gallery.py <ML config> --cache DIR [--split val]
#        [--n 8] [--min-snr 80] [--max-q 0.5] [--max-err 0.08] [--select B] [--out FILE.pdf]

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

C_TXT, C_T, C_P, C_KNOWN, C_NEW = "#191919", "#00b894", "#f2a600", "#191919", "#008a17"


def stretch(img, top, soft):
    return np.clip(np.arcsinh(img / soft) / np.arcsinh(top / soft), -0.05, 1)


def axis_ratio(e1, e2):
    e = np.clip(np.hypot(e1, e2), 0, 0.999999)
    return np.sqrt((1 - e) / (1 + e))


def draws(c, side, run, q):
    k = f"cal_{side}_{run}_{q}"
    if k not in c:
        return None
    v = c[k].astype(float)
    return v


def draw_shapes(c, side, run):
    # mean over the single draws (|e| < 1) of the raw moments and REGAUSS: {"mom": (N, 2), "rg": (N, 2)}
    out = {}
    for tag, (a, b) in (("mom", ("e1", "e2")), ("rg", ("e1_rg", "e2_rg"))):
        e1, e2 = draws(c, side, run, a), draws(c, side, run, b)
        if e1 is None:
            continue
        bad = ~(np.hypot(e1, e2) < 1)
        out[tag] = np.stack([np.nanmean(np.where(bad, np.nan, e1), 1), np.nanmean(np.where(bad, np.nan, e2), 1)], 1)
    return out


def measure_blend(c, g):
    img = c["rubin_obs"][g][..., ac.IB].astype(float)
    w = c["rubin_w"][g][..., ac.IB] > 0
    s = ac.shape_at(img, w, c["pos_t_r"][g], *rubin_psf(c, g))
    return dict(mom=(s["e1"], s["e2"]), rg=(s["e1_rg"], s["e2_rg"]))


def rubin_psf(c, g):
    sig = float(c["meta_psf_sigma_i"][g]) / ac.RS if "meta_psf_sigma_i" in c else 3.5
    pe1 = float(c["meta_psf_e1_i"][g]) if "meta_psf_e1_i" in c else 0.0
    pe2 = float(c["meta_psf_e2_i"][g]) if "meta_psf_e2_i" in c else 0.0
    return sig, pe1, pe2


def detect(c, g, img, thresh):
    # LSST-like PSF-matched-filter detection (ab_common.detect, as unrecognized_blends.py): catalogue Gaussian PSF,
    # the stamp's inverse variance and mask, i band -> (k, 2) x, y
    w = c["rubin_w"][g][..., ac.IB].astype(float)
    d, _ = ac.detect(img, w, w > 0, ac.psf_image(*rubin_psf(c, g)), float(thresh))
    return np.array([[q["x"], q["y"]] for q in d], float).reshape(-1, 2)


def split_new(res_det, blend_det, radius_px):
    # residual detections matched one-to-one to a detection of the blend itself (already detected by Rubin) or not
    # (new: a source the blend hid, an unrecognized blend recovered by the subtraction)
    known = np.zeros(len(res_det), bool)
    for a, _, _ in ac.match(res_det, blend_det, radius_px):
        known[a] = True
    return res_det[known], res_det[~known]


def measure_vis(c, g):
    img = c["vis_raw"][g].astype(float)
    w = (c["vis_ivar"][g] > 0) & ~(c["vis_fill"][g].astype(bool) if "vis_fill" in c else False)
    s = ac.shape_at(img, w, c["pos_t_e"][g], float(c["vis_psf_px"]))
    return dict(mom=(s["e1"], s["e2"]), rg=(s["e1_rg"], s["e2_rg"]))


def pick(c, n, min_snr, max_q, max_err, select):
    y = np.stack([c["meta_e1_vis"].astype(float), c["meta_e2_vis"].astype(float)], 1)
    ok = c["meta_hsm_vis_ok"].astype(bool) if "meta_hsm_vis_ok" in c else np.ones(len(y), bool)
    ok &= c["meta_snr_i"].astype(float) >= min_snr
    e = draw_shapes(c, "vis", select)["mom"]
    ok &= np.all(np.abs(e - y) <= max_err, 1)
    cand = np.nonzero(ok)[0]
    vis = {int(g): measure_vis(c, g) for g in cand}
    q = np.array([axis_ratio(*vis[int(g)]["rg"]) if np.all(np.isfinite(vis[int(g)]["rg"])) else np.nan for g in cand])
    keep = (np.isfinite(q) & (q <= max_q)) | (max_q >= 1)     # max_q >= 1: no elongation cut (REGAUSS failures kept)
    order = np.argsort(np.where(np.isfinite(q[keep]), q[keep], 2.0))
    return cand[keep][order][:n], int(keep.sum()), int(len(cand)), vis


def fmt(tag, e):
    e1, e2 = (float(v) for v in e)
    if not (np.isfinite(e1) and np.isfinite(e2)):
        return f"{tag} -"
    return f"{tag} ({e1:+.2f}, {e2:+.2f})" + (f" q {axis_ratio(e1, e2):.2f}" if tag == "RG" else "")


def run(cache, split="val", n=8, min_snr=80.0, max_q=0.5, max_err=0.08, select="B", out=None, det_thresh=5.0):
    import matplotlib
    matplotlib.use("Agg")
    plt = ac.style()
    c = dict(np.load(ac.cache_path(cache, "d2", split)))
    idx, n_ok, n_cand, vis = pick(c, n, min_snr, max_q, max_err, select)
    print(f"D2 {split}: {n_cand} targets with S/N_i >= {min_snr:g} and |e_{select} - e_VIS| <= {max_err:g}; "
          f"{n_ok} of them with q_VIS(REGAUSS) <= {max_q:g}; shown {len(idx)}")
    if not len(idx):
        return None
    runs = [r for r in ("A", "B") if f"rubin_{r}_mean" in c]
    # matching radius of the detections: the one fixed on the val split by unrecognized_blends.py (radius.json in the
    # cache directory), else 0.6"
    import json
    rj = Path(cache) / "radius.json"
    radius_px = (json.loads(rj.read_text())["radius_arcsec"] if rj.exists() else 0.6) / ac.RS
    sh = {(side, r): draw_shapes(c, side, r) for side in ("rubin", "vis") for r in runs}
    cols = [("blend", "Rubin blend (i)")]
    for r in runs:
        cols += [(f"rd_{r}", f"{r} deblend (i, K2)"), (f"res_{r}", f"blend - {r} ($\\sigma$)")]
    cols += [("vis", "VIS observed")] + [(f"vg_{r}", f"{r} VIS (K1)") for r in runs if f"vis_{r}_mean" in c]
    fig, axs = plt.subplots(len(idx), len(cols), figsize=(2.0 * len(cols), 2.75 * len(idx)), squeeze=False)
    for i, g in enumerate(idx):
        obs = c["rubin_obs"][g][..., ac.IB].astype(float)
        sig = np.sqrt(np.maximum(c["rubin_w"][g][..., ac.IB].astype(float), 0))
        top = np.nanpercentile(obs, 99.7)
        soft = max(top / 50, 1e-12)
        vtop = np.nanpercentile(c["vis_raw"][g].astype(float), 99.7)
        vsoft = max(vtop / 50, 1e-12)
        bl = measure_blend(c, g)
        det_blend = detect(c, g, obs, det_thresh)
        for j, (key, title) in enumerate(cols):
            ax = axs[i, j]
            lab = None
            side = "r"
            if key == "blend":
                ax.imshow(stretch(obs, top, soft), origin="lower", cmap="gray_r", vmin=-0.05, vmax=1)
                lab = (bl["mom"], bl["rg"])
                if len(det_blend):
                    ax.plot(det_blend[:, 0], det_blend[:, 1], marker="x", ms=6, mew=1.0, color=C_KNOWN, ls="")
            elif key.startswith("rd_"):
                r = key[3:]
                ax.imshow(stretch(c[f"rubin_{r}_mean"][g][..., ac.IB].astype(float), top, soft), origin="lower",
                          cmap="gray_r", vmin=-0.05, vmax=1)
                s_ = sh[("rubin", r)]
                lab = (s_["mom"][g] if "mom" in s_ else (np.nan, np.nan), s_["rg"][g] if "rg" in s_ else (np.nan, np.nan))
            elif key.startswith("res_"):
                r = key[4:]
                res = obs - c[f"rubin_{r}_mean"][g][..., ac.IB].astype(float)
                ax.imshow(res * sig, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
                known, new = split_new(detect(c, g, res, det_thresh), det_blend, radius_px)
                for d_, col in ((known, C_KNOWN), (new, C_NEW)):
                    if len(d_):
                        ax.plot(d_[:, 0], d_[:, 1], marker="x", ms=7, mew=1.3, color=col, ls="")
                ax.set_xlabel(f"{det_thresh:g}$\\sigma$: {len(new)} new, {len(known)} already in the blend",
                              fontsize=5.5, color=C_TXT, labelpad=2)
            elif key == "vis":
                side = "e"
                ax.imshow(stretch(c["vis_raw"][g].astype(float), vtop, vsoft), origin="lower", cmap="gray_r",
                          vmin=-0.05, vmax=1)
                if "vis_fill" in c and c["vis_fill"][g].any():
                    ax.contour(c["vis_fill"][g].astype(float), levels=[0.5], colors="#ec4647", linewidths=0.5)
                v = vis[int(g)]
                lab = ((c["meta_e1_vis"][g], c["meta_e2_vis"][g]), v["rg"])
            else:
                side = "e"
                r = key[3:]
                ax.imshow(stretch(c[f"vis_{r}_mean"][g].astype(float), vtop, vsoft), origin="lower", cmap="gray_r",
                          vmin=-0.05, vmax=1)
                s_ = sh[("vis", r)]
                lab = (s_["mom"][g] if "mom" in s_ else (np.nan, np.nan), s_["rg"][g] if "rg" in s_ else (np.nan, np.nan))
            for pk, col, mk in ((f"pos_t_{side}", C_T, "+"), (f"pos_p_{side}", C_P, "o")):
                if pk in c and np.all(np.isfinite(c[pk][g])):
                    ax.plot(*c[pk][g], marker=mk, ms=5 if mk == "+" else 7, mew=0.8, color=col, mfc="none", ls="")
            ax.set_xticks([])
            ax.set_yticks([])
            if lab is not None:
                ax.set_xlabel(fmt("mom", lab[0]) + "\n" + fmt("RG", lab[1]), fontsize=5.5, color=C_TXT, labelpad=2)
            if i == 0:
                ax.set_title(title, fontsize=7, color=C_TXT)
        axs[i, 0].set_ylabel(f"S/N$_i$ {c['meta_snr_i'][g]:.0f}\nsep {c['sep_arcsec'][g]:.2f}\"", fontsize=6.5,
                             color=C_TXT, rotation=0, ha="right", va="center", labelpad=4)
    fig.suptitle(f"D2 {split}: S/N$_i \\geq$ {min_snr:g}, q$_{{VIS}}$ (REGAUSS) $\\leq$ {max_q:g}, "
                 f"|e$_{{{select}}}$ - e$_{{VIS}}$| $\\leq$ {max_err:g} (moments). Under each image: mom = adaptive "
                 f"moments (PSF included), RG = REGAUSS corrected for that image's PSF, q = axis ratio from RG; "
                 f"deblends and generated VIS: mean over the draws. Catalogue target +, partner o; VIS masks red. Rubin "
                 f"detection ({det_thresh:g}$\\sigma$, PSF-matched filter): black x on the blend and, in the residuals, "
                 f"black x = already detected in the blend, green x = new (unrecognized blend recovered).",
                 fontsize=7, color=C_TXT, x=0.01, ha="left", wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(out or Path(cache) / "shape_compare" / "figures" / f"shape_gallery_d2_{split}.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)
    print(f"-> {out} (+ .png)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="unused (kept for the common command line)")
    ap.add_argument("--cache", required=True, help="ab_predict cache directory (e.g. .../ab_eval_ABam)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--min-snr", type=float, default=80.0)
    ap.add_argument("--max-q", type=float, default=0.5, help="maximum VIS axis ratio (REGAUSS)")
    ap.add_argument("--max-err", type=float, default=0.08)
    ap.add_argument("--select", default="B", help="student whose shape must be close to the VIS one")
    ap.add_argument("--det-thresh", type=float, default=5.0, help="detection threshold (sigma)")
    ap.add_argument("--out")
    a = ap.parse_args()
    run(a.cache, a.split, a.n, a.min_snr, a.max_q, a.max_err, a.select, a.out, a.det_thresh)


if __name__ == "__main__":
    main()
