# panels.py
# Anna Preto
# AstroDeep Project
# Image panels of the Gaussian DebVAder experiment (2026-12-06, Anna): one row per image, one column per Rubin band
# (u g r i z y) and an RGB composite (i, r, g). The Rubin images of one panel share one photometric scale per band
# (the blend's: arcsinh stretch with softening 0.05 x its 99.5 % |flux| quantile in the target's core), so that the
# blend, the pseudo ground truths, B's reconstructions and draws compare directly; the RGB composite uses the i-band
# scale of the blend for all three channels (colours comparable between rows). Residual rows (kind "resid") are
# shown in units of the sky sigma of each band, clipped at +-5 (diverging colour map); spread rows (kind "std") with
# the images' stretch. VIS rows (one channel) are drawn in the first column, the others blank.
# DP2 pixels: the PNGs stay on Jean Zay and go to W&B only with DP2_WANDB_IMAGES=1.

from pathlib import Path

import numpy as np

BANDS = ("u", "g", "r", "i", "z", "y")
RGB = (3, 2, 1)                 # i, r, g


def _stretch(a, s, soft=0.05):
    return np.arcsinh(a / (soft * s)) / np.arcsinh(1.0 / soft)


def band_scales(ref, centre=None, half=10):
    # (C,) per-band scale: 99.5 % |flux| of the reference (the blend) in a box around the target, floored
    a = np.asarray(ref, np.float64)
    if centre is not None:
        cx, cy = int(round(centre[0])), int(round(centre[1]))
        a = a[max(cy - half, 0):cy + half + 1, max(cx - half, 0):cx + half + 1]
    s = np.nanpercentile(np.abs(a.reshape(-1, a.shape[-1])), 99.5, axis=0)
    return np.where(np.isfinite(s) & (s > 0), s, 1.0)


def rgb(img, s_i, soft=0.05):
    # (n, n, C) -> (n, n, 3) in [0, 1], one scale for the three channels
    a = np.stack([img[..., b] for b in RGB], -1)
    return np.clip(_stretch(a, s_i, soft), 0, 1)


def grid_png(path, rows, title, scales, sky, vis_scale=None):
    # rows: [(name, array, kind)], kind "img" (n, n, C), "std" (n, n, C), "resid" (n, n, C), "vis" (n_e, n_e) or
    # "mask" (n_e, n_e). scales (C,): the panel's photometric scale per band; sky (C,): sky sigma per band.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = len(scales)
    nc = C + 1
    fig, ax = plt.subplots(len(rows), nc, figsize=(1.25 * nc, 1.3 * len(rows) + 0.4), squeeze=False)
    for r, (name, a, kind) in enumerate(rows):
        a = np.asarray(a, np.float32)
        for c in range(nc):
            axc = ax[r, c]
            axc.set_xticks([])
            axc.set_yticks([])
            if kind in ("vis", "mask"):
                if c == 0:
                    if kind == "vis":
                        sv = vis_scale or (np.nanpercentile(np.abs(a), 99.5) or 1.0)
                        axc.imshow(_stretch(a, sv), origin="lower", cmap="gray", vmin=-0.05, vmax=1)
                    else:
                        axc.imshow(a, origin="lower", cmap="gray", vmin=0, vmax=1)
                else:
                    axc.set_axis_off()
            elif c < C:
                if kind == "resid":
                    axc.imshow(np.clip(a[..., c] / max(float(sky[c]), 1e-30), -5, 5), origin="lower", cmap="RdBu_r",
                               vmin=-5, vmax=5)
                else:
                    axc.imshow(_stretch(a[..., c], scales[c]), origin="lower", cmap="gray", vmin=-0.05, vmax=1)
            else:
                if kind == "resid":
                    axc.set_axis_off()                    # no colour composite of a residual
                else:
                    axc.imshow(rgb(a, scales[3]), origin="lower")
            if r == 0:
                axc.set_title((BANDS[c] if c < C else "RGB irg"), fontsize=7)
        ax[r, 0].set_ylabel(name, fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle(title, fontsize=7)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return Path(path)
