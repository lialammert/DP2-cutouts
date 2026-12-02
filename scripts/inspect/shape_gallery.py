# shape_gallery.py
# Anna Preto
# AstroDeep Project
# Deblends that work, at high S/N (2026-12-02, Anna): from the ab_predict cache only (CPU, no model run), D2 targets
# with S/N_i >= --min-snr, |e_VIS| >= --min-e (observed VIS adaptive moments) and the student's shape close to it
# (|e_student - e_VIS| <= --max-err per component, the student's estimate = mean of the adaptive-moment ellipticities of
# its single VIS draws, the shape_compare convention), the most elongated first. One row per target:
#   Rubin blend (i)  the input X, target (+) and partner (x) at their catalogue positions;
#   A, B deblend     the mean of their K Rubin-only draws decoded by K2 (i band), and blend - deblend in units of the
#                    pixel noise (+-5 sigma: the target should vanish, the partner remain);
#   VIS              the observed VIS stamp (neighbours not masked; the masked pixels outlined) and B's VIS draw mean
#                    (K1's decoder);
# Rubin panels share one asinh stretch per row, VIS panels another. Shapes written on the row.
# Usage: python scripts/inspect/shape_gallery.py <ML config> --cache DIR [--split val] [--n 8] [--min-snr 80]
#        [--min-e 0.4] [--max-err 0.05] [--select B] [--out FILE.png]

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

C_TXT, C_T, C_P = "#191919", "#00b894", "#f2a600"


def stretch(img, top, soft):
    return np.clip(np.arcsinh(img / soft) / np.arcsinh(top / soft), -0.05, 1)


def draw_shape(c, run):
    k = f"cal_vis_{run}_e1"
    if k not in c:
        return None
    e1, e2 = c[k].astype(float), c[f"cal_vis_{run}_e2"].astype(float)
    bad = ~(np.hypot(e1, e2) < 1)
    return np.stack([np.nanmean(np.where(bad, np.nan, e1), 1), np.nanmean(np.where(bad, np.nan, e2), 1)], 1)


def pick(c, n, min_snr, min_e, max_err, select):
    y = np.stack([c["meta_e1_vis"].astype(float), c["meta_e2_vis"].astype(float)], 1)
    ok = c["meta_hsm_vis_ok"].astype(bool) if "meta_hsm_vis_ok" in c else np.ones(len(y), bool)
    snr = c["meta_snr_i"].astype(float)
    e = draw_shape(c, select)
    ae = np.hypot(y[:, 0], y[:, 1])
    s = ok & (snr >= min_snr) & (ae >= min_e) & (ae < 1) & np.all(np.abs(e - y) <= max_err, 1)
    idx = np.nonzero(s)[0]
    return idx[np.argsort(-ae[idx])][:n], int(s.sum())


def run(cache, split="val", n=8, min_snr=80.0, min_e=0.4, max_err=0.05, select="B", out=None):
    import matplotlib
    matplotlib.use("Agg")
    plt = ac.style()
    c = dict(np.load(ac.cache_path(cache, "d2", split)))
    idx, n_ok = pick(c, n, min_snr, min_e, max_err, select)
    print(f"D2 {split}: {n_ok} targets with S/N_i >= {min_snr:g}, |e_VIS| >= {min_e:g}, |e_{select} - e_VIS| <= "
          f"{max_err:g}; shown {len(idx)}")
    if not len(idx):
        return None
    runs = [r for r in ("A", "B") if f"rubin_{r}_mean" in c]
    cols = ["Rubin blend (i)"] + sum([[f"{r} deblend (i)", f"blend - {r} ($\\sigma$)"] for r in runs], []) + \
        ["VIS observed"] + ([f"{select} VIS (K1)"] if f"vis_{select}_mean" in c else [])
    shp = {r: draw_shape(c, r) for r in runs}
    fig, axs = plt.subplots(len(idx), len(cols), figsize=(1.9 * len(cols), 2.05 * len(idx)), squeeze=False)
    for i, g in enumerate(idx):
        obs = c["rubin_obs"][g][..., ac.IB].astype(float)
        sig = np.sqrt(np.maximum(c["rubin_w"][g][..., ac.IB].astype(float), 0))
        top = np.nanpercentile(obs, 99.7)
        soft = max(top / 50, 1e-12)
        panels = [("r", obs)]
        for r in runs:
            m = c[f"rubin_{r}_mean"][g][..., ac.IB].astype(float)
            panels += [("r", m), ("res", (obs - m) * sig)]
        vis = c["vis_raw"][g].astype(float)
        vtop = np.nanpercentile(vis, 99.7)
        panels.append(("v", vis))
        if f"vis_{select}_mean" in c:
            panels.append(("v", c[f"vis_{select}_mean"][g].astype(float)))
        for j, (kind, im) in enumerate(panels):
            ax = axs[i, j]
            if kind == "res":
                ax.imshow(im, origin="lower", cmap="RdBu_r", vmin=-5, vmax=5)
            elif kind == "r":
                ax.imshow(stretch(im, top, soft), origin="lower", cmap="gray_r", vmin=-0.05, vmax=1)
            else:
                ax.imshow(stretch(im, vtop, max(vtop / 50, 1e-12)), origin="lower", cmap="gray_r", vmin=-0.05, vmax=1)
                if cols[j] == "VIS observed" and "vis_fill" in c and c["vis_fill"][g].any():
                    ax.contour(c["vis_fill"][g].astype(float), levels=[0.5], colors="#ec4647", linewidths=0.5)
            side = "e" if kind == "v" else "r"
            for key, col, mk in ((f"pos_t_{side}", C_T, "+"), (f"pos_p_{side}", C_P, "x")):
                if key in c and np.all(np.isfinite(c[key][g])):
                    ax.plot(*c[key][g], marker=mk, ms=5, mew=0.8, color=col, ls="")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(cols[j], fontsize=7, color=C_TXT)
        t = (f"S/N$_i$ {c['meta_snr_i'][g]:.0f}  sep {c['sep_arcsec'][g]:.2f}\"\n"
             f"e$_{{VIS}}$ ({c['meta_e1_vis'][g]:+.2f}, {c['meta_e2_vis'][g]:+.2f})\n"
             + "\n".join(f"e$_{r}$ ({shp[r][g, 0]:+.2f}, {shp[r][g, 1]:+.2f})" for r in runs if shp[r] is not None))
        axs[i, 0].set_ylabel(t, fontsize=6, color=C_TXT, rotation=0, ha="right", va="center", labelpad=4)
    fig.suptitle(f"D2 {split}: S/N$_i \\geq$ {min_snr:g}, |e$_{{VIS}}$| $\\geq$ {min_e:g}, |e$_{{{select}}}$ - "
                 f"e$_{{VIS}}$| $\\leq$ {max_err:g} per component (target +, partner x; VIS neighbour masks in red)",
                 fontsize=8, color=C_TXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(out or Path(cache) / "shape_compare" / "figures" / f"shape_gallery_d2_{split}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="unused (kept for the common command line)")
    ap.add_argument("--cache", required=True, help="ab_predict cache directory (e.g. .../ab_eval_ABam)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--min-snr", type=float, default=80.0)
    ap.add_argument("--min-e", type=float, default=0.4)
    ap.add_argument("--max-err", type=float, default=0.05)
    ap.add_argument("--select", default="B", help="student whose shape must be close to the VIS one")
    ap.add_argument("--out")
    a = ap.parse_args()
    run(a.cache, a.split, a.n, a.min_snr, a.min_e, a.max_err, a.select, a.out)


if __name__ == "__main__":
    main()
