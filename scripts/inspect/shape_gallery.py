# shape_gallery.py
# Anna Preto
# AstroDeep Project
# Deblends that work on very elongated galaxies, at high S/N (2026-12-02, Anna): from the ab_predict cache only (CPU, no
# model run). Elongation = the PSF-corrected VIS shape (REGAUSS, Gaussian VIS PSF, neighbours masked) as an axis
# ratio q = sqrt((1 - |e|) / (1 + |e|)) (e a distortion): a small, very elongated galaxy has a modest observed |e|
# (the PSF rounds it) but a small q. Targets: D2, S/N_i >= --min-snr, q_VIS <= --max-q, and the student's shape close
# to the VIS one (|e_student - e_VIS| <= --max-err per component, observed adaptive moments, the shape_compare
# convention), the most elongated first. One row per target:
#   Rubin blend (i)   the input X, the target (+) at its catalogue position, and the sources Rubin's detection finds
#                     in it (black x; ab_common.detect, PSF-matched filter, --det-thresh sigma, catalogue Gaussian PSF);
#   A, B deblend      the mean of their K Rubin-only draws decoded by K2 (i band), and blend - deblend in units of the
#                     pixel noise (+-5 sigma: the target should vanish, the partner remain). On the residual: the
#                     blend's detections again (black x, the same positions), and the residual's own detections that
#                     match none of them (radius.json of unrecognized_blends, else 0.6"), checked against Euclid:
#                       green   a Euclid catalogue object there: the position, moved into the VIS stamp through the
#                               target's catalogue positions in both stamps (0.1" / 0.2"), falls in the segment of a
#                               Euclid neighbour (the MER segmentation masked in the VIS input, euclid_fill, grown by
#                               the matching radius) or within the radius of the partner's catalogue position: an
#                               unrecognized blend confirmed by Euclid. (2026-12-02: not a blind VIS detection, which
#                               fired on the substructure and noise of extended galaxies and confirmed anything);
#                       violet  not confirmed by Euclid despite a high estimated detectability: estimated VIS S/N =
#                               kappa x its Rubin residual S/N >= 2 x --det-thresh, kappa = VIS / Rubin significance of
#                               the TARGET (a per-stamp depth ratio). Caveat: it assumes the neighbour has the target's
#                               colour and size; a neighbour much redder than the target can be real and missed by VIS,
#                               so violet is not a proof of a false detection (Anna, 2026-12-02);
#                       orange  not confirmed by Euclid, low estimated detectability (cannot be confirmed by VIS);
#   VIS observed      the Euclid neighbours' segments outlined in red; A, B VIS: their VIS draw means (K1's decoder).
# Targets resolved in VIS only (--min-res: resolution factor R2 = 1 - sigma_PSF^2 / sigma_obs^2 of the adaptive
# moments; compact objects give REGAUSS artefacts, small q without elongation).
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

C_TXT, C_T, C_KNOWN = "#191919", "#00b894", "#191919"
C_CLASS = dict(euclid="#008a17", unconf_high="#6a4ce2", unconf_low="#f2a600")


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
    # the stamp's inverse variance and mask, i band -> ((k, 3) x, y, S/N; significance map)
    w = c["rubin_w"][g][..., ac.IB].astype(float)
    d, smap = ac.detect(img, w, w > 0, ac.psf_image(*rubin_psf(c, g)), float(thresh))
    return np.array([[q["x"], q["y"], q["snr"]] for q in d], float).reshape(-1, 3), smap


def detect_vis(c, g, thresh):
    # the same detector on the unmasked VIS stamp (Gaussian VIS PSF) -> ((k, 3) x, y, S/N in the VIS frame; map)
    iv = c["vis_ivar"][g].astype(float)
    d, smap = ac.detect(c["vis_raw"][g].astype(float), iv, iv > 0, ac.psf_image(float(c["vis_psf_px"]), 0.0, 0.0),
                        float(thresh))
    return np.array([[q["x"], q["y"], q["snr"]] for q in d], float).reshape(-1, 3), smap


def rubin_to_vis(c, g, xy):
    # Rubin stamp pixels -> VIS stamp pixels through the target's catalogue positions in both (same orientation:
    # x column west, y row north; 0.2" / 0.1")
    return c["pos_t_e"][g] + (np.asarray(xy, float).reshape(-1, 2) - c["pos_t_r"][g]) * (ac.RS / float(c["vs"]))


def euclid_lookup(c, g, radius_px):
    # (x, y) Rubin pixels -> True where Euclid's catalogue has an object: the neighbours' MER segments (euclid_fill)
    # grown by the matching radius, or within the radius of the partner's catalogue position
    from scipy import ndimage
    r_e = radius_px * ac.RS / float(c["vs"])
    seg = c["vis_fill"][g].astype(bool) if "vis_fill" in c else np.zeros(c["vis_raw"][g].shape, bool)
    if seg.any():
        seg = ndimage.binary_dilation(seg, iterations=max(int(round(r_e)), 1))
    pp = c["pos_p_e"][g] if "pos_p_e" in c else np.array([np.nan, np.nan])

    def f(xy_r):
        xe, ye = rubin_to_vis(c, g, xy_r)[0]
        i, j = int(round(ye)), int(round(xe))
        inside = 0 <= i < seg.shape[0] and 0 <= j < seg.shape[1] and bool(seg[i, j])
        near_p = bool(np.all(np.isfinite(pp)) and np.hypot(xe - pp[0], ye - pp[1]) <= r_e)
        return inside or near_p
    return f


def local_max(smap, xy, r=2):
    # the largest significance within r pixels of xy (a catalogue position is not exactly the peak)
    x, y = int(round(float(xy[0]))), int(round(float(xy[1])))
    n0, n1 = smap.shape
    if not (0 <= x < n1 and 0 <= y < n0):
        return np.nan
    return float(np.nanmax(smap[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]))


def classify(res_det, blend_det, in_euclid, kappa, radius_px, thresh):
    # residual detections that match no detection of the blend (new), each classified against Euclid's catalogue
    # (in_euclid: Rubin position -> bool): "euclid" (a Euclid object there), "unconf_high" (none, although the estimated
    # VIS S/N kappa x its Rubin S/N >= 2 thresh), "unconf_low" (none, low estimated detectability) -> (x, y, class)
    known = np.zeros(len(res_det), bool)
    for a, _, _ in ac.match(res_det[:, :2], blend_det[:, :2], radius_px):
        known[a] = True
    new = res_det[~known]
    conf = np.array([bool(in_euclid(d[:2])) for d in new], bool)
    out = []
    for k, (x, y, snr) in enumerate(new):
        if conf[k]:
            cls = "euclid"
        else:
            cls = "unconf_high" if np.isfinite(kappa) and kappa * snr >= 2 * thresh else "unconf_low"
        out.append((x, y, cls))
    return out


def measure_vis(c, g):
    img = c["vis_raw"][g].astype(float)
    w = (c["vis_ivar"][g] > 0) & ~(c["vis_fill"][g].astype(bool) if "vis_fill" in c else False)
    psf = float(c["vis_psf_px"])
    s = ac.shape_at(img, w, c["pos_t_e"][g], psf)
    # resolution factor of the adaptive moments, R2 = 1 - sigma_psf^2 / sigma_obs^2 (REGAUSS unreliable at small R2)
    res = 1.0 - psf ** 2 / s["sigma"] ** 2 if np.isfinite(s["sigma"]) and s["sigma"] > 0 else np.nan
    return dict(mom=(s["e1"], s["e2"]), rg=(s["e1_rg"], s["e2_rg"]), res=res)


def pick(c, n, min_snr, max_q, max_err, select, min_res=0.0):
    y = np.stack([c["meta_e1_vis"].astype(float), c["meta_e2_vis"].astype(float)], 1)
    ok = c["meta_hsm_vis_ok"].astype(bool) if "meta_hsm_vis_ok" in c else np.ones(len(y), bool)
    ok &= c["meta_snr_i"].astype(float) >= min_snr
    e = draw_shapes(c, "vis", select)["mom"]
    ok &= np.all(np.abs(e - y) <= max_err, 1)
    cand = np.nonzero(ok)[0]
    vis = {int(g): measure_vis(c, g) for g in cand}
    q = np.array([axis_ratio(*vis[int(g)]["rg"]) if np.all(np.isfinite(vis[int(g)]["rg"])) else np.nan for g in cand])
    res = np.array([vis[int(g)]["res"] for g in cand])
    keep = (np.isfinite(q) & (q <= max_q)) | (max_q >= 1)     # max_q >= 1: no elongation cut (REGAUSS failures kept)
    keep &= ~(res < min_res)                                   # resolved in VIS (compact objects: REGAUSS artefacts)
    order = np.argsort(np.where(np.isfinite(q[keep]), q[keep], 2.0))
    return cand[keep][order][:n], int(keep.sum()), int(len(cand)), vis


def mark(ax, xy, col, ms=6, mew=1.0):
    # x markers with a white outline (readable on the residual colour map)
    if not len(xy):
        return
    import matplotlib.patheffects as pe
    ax.plot(xy[:, 0], xy[:, 1], marker="x", ms=ms, mew=mew, color=col, ls="",
            path_effects=[pe.withStroke(linewidth=mew + 1.5, foreground="white")])


def fmt(tag, e):
    e1, e2 = (float(v) for v in e)
    if not (np.isfinite(e1) and np.isfinite(e2)):
        return f"{tag} -"
    return f"{tag} ({e1:+.2f}, {e2:+.2f})" + (f" q {axis_ratio(e1, e2):.2f}" if tag == "RG" else "")


def run(cache, split="val", n=8, min_snr=80.0, max_q=0.5, max_err=0.08, select="B", out=None, det_thresh=5.0,
        min_res=0.4):
    import matplotlib
    matplotlib.use("Agg")
    plt = ac.style()
    c = dict(np.load(ac.cache_path(cache, "d2", split)))
    idx, n_ok, n_cand, vis = pick(c, n, min_snr, max_q, max_err, select, min_res)
    print(f"D2 {split}: {n_cand} targets with S/N_i >= {min_snr:g} and |e_{select} - e_VIS| <= {max_err:g}; "
          f"{n_ok} of them with q_VIS(REGAUSS) <= {max_q:g} and VIS resolution R2 >= {min_res:g}; shown {len(idx)}")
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
        det_blend, smap_r = detect(c, g, obs, det_thresh)
        _, smap_v = detect_vis(c, g, det_thresh)
        in_euclid = euclid_lookup(c, g, radius_px)
        # per-stamp depth ratio: VIS / Rubin significance of the target itself
        kappa = local_max(smap_v, c["pos_t_e"][g]) / local_max(smap_r, c["pos_t_r"][g])
        for j, (key, title) in enumerate(cols):
            ax = axs[i, j]
            lab = None
            side = "r"
            if key == "blend":
                ax.imshow(stretch(obs, top, soft), origin="lower", cmap="gray_r", vmin=-0.05, vmax=1)
                lab = (bl["mom"], bl["rg"])
                mark(ax, det_blend[:, :2], C_KNOWN)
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
                mark(ax, det_blend[:, :2], C_KNOWN)
                cl = classify(detect(c, g, res, det_thresh)[0], det_blend, in_euclid, kappa, radius_px, det_thresh)
                for k_, col in C_CLASS.items():
                    mark(ax, np.array([(x, y) for x, y, q in cl if q == k_]).reshape(-1, 2), col, ms=7, mew=1.4)
                nc = {k_: sum(q == k_ for _, _, q in cl) for k_ in C_CLASS}
                ax.set_xlabel(f"new: {nc['euclid']} in Euclid, not in Euclid: {nc['unconf_high']} high / "
                              f"{nc['unconf_low']} low est. detectability"
                              f"\n$\\kappa$ (VIS / Rubin S/N) {kappa:.2f}", fontsize=5.5, color=C_TXT, labelpad=2)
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
            if np.all(np.isfinite(c[f"pos_t_{side}"][g])):
                ax.plot(*c[f"pos_t_{side}"][g], marker="+", ms=5, mew=0.8, color=C_T, ls="")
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
                 f"deblends and generated VIS: mean over the draws. Catalogue target +; VIS masks red. Detection "
                 f"({det_thresh:g}$\\sigma$, PSF-matched filter): black x = Rubin detections of the blend (also drawn on "
                 f"the residuals); new residual detections: green = a Euclid catalogue object there (neighbour segment or "
                 f"partner), violet = not confirmed by Euclid despite a high estimated detectability ($\\kappa$ "
                 f"S/N$_{{res}} \\geq$ {2 * det_thresh:g}, $\\kappa$ = VIS / Rubin S/N of the target: assumes the "
                 f"neighbour's colour), orange = not confirmed, low estimated detectability.",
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
    ap.add_argument("--min-res", type=float, default=0.4, help="minimum VIS resolution factor R2 of the target")
    ap.add_argument("--out")
    a = ap.parse_args()
    run(a.cache, a.split, a.n, a.min_snr, a.max_q, a.max_err, a.select, a.out, a.det_thresh, a.min_res)


if __name__ == "__main__":
    main()
