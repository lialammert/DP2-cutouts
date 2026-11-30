# plot_k1_ellipticity.py
# Anna Preto
# AstroDeep Project
# Predicted vs true ellipticity of K1 (VIS reconstruction at the posterior mean against the observed VIS stamp) by
# S/N_i bin, from the per-galaxy table of the check_vaes evaluation (<deblend>/evaluations/check_vaes_val/
# objects.parquet): the same data as the summary (vis_paths.k1_vis), i.e. HSM adaptive moments of the decoded
# image (k1_vis_e1, k1_vis_e2) against those of the observation (vobs_e1, vobs_e2), both measurements successful,
# |e| < 1 (--shape regauss: the REGAUSS PSF-corrected shapes *_e1_rg instead). Hexbin density (log counts),
# identity dashed, limits [-1, 1]; per panel N, R^2 = 1 - SS_res / SS_tot (about the mean true value), RMSE, bias =
# mean(pred - true). Writes per component one figure per bin and a one-row grid, and a 2 x 4 grid of both.
# Usage (login node, CPU): python scripts/inspect/plot_k1_ellipticity.py [--objects .../objects.parquet] [--out dir]

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

BINS = ((20, 50), (50, 80), (80, 100), (100, np.inf))
USETEX = [False]


def title(lo, hi):
    dash = "--" if USETEX[0] else "–"
    return rf"SNR $\geq$ {lo:g}" if not np.isfinite(hi) else f"SNR {lo:g}{dash}{hi:g}"


def tag(lo, hi):
    return f"snr{lo:g}plus" if not np.isfinite(hi) else f"snr{lo:g}-{hi:g}"


def select(df, shape):
    suf = "_rg" if shape == "regauss" else ""
    okc = "ok_rg" if shape == "regauss" else "ok"
    ok = df[f"k1_vis_{okc}"].astype(bool) & df[f"vobs_{okc}"].astype(bool)
    out = {}
    for q in ("e1", "e2"):
        p = df[f"k1_vis_{q}{suf}"].to_numpy(float)
        t = df[f"vobs_{q}{suf}"].to_numpy(float)
        good = ok.to_numpy() & np.isfinite(p) & np.isfinite(t) & (np.abs(p) < 1) & (np.abs(t) < 1)
        out[q] = (p, t, good)
    return out


def stats(p, t):
    r = p - t
    ss = np.sum((t - t.mean()) ** 2)
    return dict(n=len(t), R2=1 - np.sum(r ** 2) / ss if ss > 0 else np.nan, rmse=np.sqrt(np.mean(r ** 2)),
                bias=np.mean(r))


def style(usetex):
    import matplotlib as mpl
    USETEX[0] = bool(usetex)
    mpl.rcParams.update({
        "text.usetex": bool(usetex), "font.family": "serif", "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm", "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True, "ytick.minor.visible": True,
        "axes.linewidth": 0.8, "savefig.dpi": 300, "savefig.bbox": "tight"})


def panel(ax, p, t, q, lo, hi, vmax, gridsize, ylabel=True):
    from matplotlib.colors import LogNorm
    hb = ax.hexbin(t, p, gridsize=gridsize, extent=(-1, 1, -1, 1), mincnt=1, cmap="viridis",
                   norm=LogNorm(vmin=1, vmax=vmax), linewidths=0.0)
    ax.plot([-1, 1], [-1, 1], ls="--", c="k", lw=1.0)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    from matplotlib.ticker import FuncFormatter
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([-1, -0.5, 0, 0.5, 1])
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}$"))
    i = q[-1]
    ax.set_xlabel(rf"true $e_{i}$")
    if ylabel:
        ax.set_ylabel(rf"predicted $e_{i}$")
    else:
        ax.set_yticklabels([])
    ax.set_title(title(lo, hi))
    s = stats(p, t)
    txt = "\n".join([rf"$N = {s['n']}$", rf"$R^2 = {s['R2']:.3f}$", rf"RMSE $= {s['rmse']:.3f}$",
                     rf"Bias $= {s['bias']:+.3f}$"])
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", lw=0.6, alpha=0.9))
    return hb, s


def main():
    ap = argparse.ArgumentParser()
    root = os.environ.get("DP2_ML_ROOT", "")
    ap.add_argument("--objects", default=f"{root}/deblend/evaluations/check_vaes_val/objects.parquet")
    ap.add_argument("--out")
    ap.add_argument("--shape", choices=("moments", "regauss"), default="moments")
    ap.add_argument("--gridsize", type=int, default=35)
    ap.add_argument("--usetex", action="store_true", help="real LaTeX (needs a TeX installation)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(a.usetex)
    df = pd.read_parquet(a.objects)
    out = Path(a.out or Path(a.objects).parent / "figures")
    out.mkdir(parents=True, exist_ok=True)
    snr = df["snr_i"].to_numpy(float)
    data = select(df, a.shape)
    sel = {b: (snr >= b[0]) & (snr < b[1]) for b in BINS}
    vmax = max(np.histogram2d(data[q][1][data[q][2] & sel[b]], data[q][0][data[q][2] & sel[b]], bins=a.gridsize,
                              range=[[-1, 1], [-1, 1]])[0].max() for q in ("e1", "e2") for b in BINS) * 1.3
    lab = "moments" if a.shape == "moments" else "REGAUSS"
    print(f"K1 VIS ({lab}), {a.objects}: {len(df)} galaxies")
    for q in ("e1", "e2"):
        p, t, good = data[q]
        # one figure per bin
        for b in BINS:
            m = good & sel[b]
            fig, ax = plt.subplots(figsize=(3.6, 3.6))
            hb, s = panel(ax, p[m], t[m], q, *b, vmax, a.gridsize)
            fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.03, label="counts")
            for ext in ("pdf", "png"):
                fig.savefig(out / f"k1_{q}_{a.shape}_{tag(*b)}.{ext}")
            plt.close(fig)
            name = f"{b[0]:g}+" if not np.isfinite(b[1]) else f"{b[0]:g}-{b[1]:g}"
            print(f"  {q} SNR {name:8s} N {s['n']:5d}  R2 {s['R2']:+.3f}  RMSE {s['rmse']:.3f}  "
                  f"bias {s['bias']:+.4f}")
        # one row, one panel per bin
        fig, axs = plt.subplots(1, len(BINS), figsize=(3.2 * len(BINS) + 0.8, 3.6), constrained_layout=True)
        for j, b in enumerate(BINS):
            m = good & sel[b]
            hb, _ = panel(axs[j], p[m], t[m], q, *b, vmax, a.gridsize, ylabel=j == 0)
        fig.colorbar(hb, ax=axs, fraction=0.012, pad=0.01, label="counts")
        for ext in ("pdf", "png"):
            fig.savefig(out / f"k1_{q}_{a.shape}_grid.{ext}")
        plt.close(fig)
    # both components, 2 x 4
    fig, axs = plt.subplots(2, len(BINS), figsize=(3.2 * len(BINS) + 0.8, 7.0), constrained_layout=True)
    for i, q in enumerate(("e1", "e2")):
        p, t, good = data[q]
        for j, b in enumerate(BINS):
            m = good & sel[b]
            hb, _ = panel(axs[i, j], p[m], t[m], q, *b, vmax, a.gridsize, ylabel=j == 0)
    fig.colorbar(hb, ax=axs, fraction=0.012, pad=0.01, label="counts")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"k1_e1e2_{a.shape}_grid.{ext}")
    plt.close(fig)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
