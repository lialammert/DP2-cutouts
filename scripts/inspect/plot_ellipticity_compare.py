# plot_ellipticity_compare.py
# Anna Preto
# AstroDeep Project
# Reconstructed vs observed ellipticity (REGAUSS) by S/N_i bin for the models of c1_offset_compare.py, from its
# per-galaxy file (<deblend>/diagnostics/c1_offset_compare/compare_measurements.npz; no model is run): VIS (C1, C1 with
# frame offset, K1) and Rubin i (C1, C1 with frame offset, flat8 + MLP Rubin VAE). One figure per side and component,
# one row per model, one column per S/N_i bin; the style of plot_k1_ellipticity.py (hexbin, log counts, identity
# dashed, [-1, 1], N / R^2 / RMSE / bias per panel). CPU only.
# Usage: python scripts/inspect/plot_ellipticity_compare.py [--npz ...] [--out dir]

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_k1_ellipticity as pk  # noqa: E402

BINS = ((10, 20), (20, 50), (50, 80), (80, 100), (100, np.inf))
LABEL = dict(k1="K1", rvae="Rubin VAE (flat8 + MLP)")


def models_of(z, pre):
    names = sorted({k.split("__")[0] for k in z.files if k.endswith(f"__{pre}_e1_rg")} - {"obs"})
    first = [n for n in names if n not in LABEL]
    return sorted(first, key=len) + [n for n in names if n in LABEL]


def main():
    ap = argparse.ArgumentParser()
    root = os.environ.get("DP2_ML_ROOT", "")
    ap.add_argument("--npz", default=f"{root}/deblend/diagnostics/c1_offset_compare/compare_measurements.npz")
    ap.add_argument("--out")
    ap.add_argument("--gridsize", type=int, default=30)
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pk.style(a.usetex)
    z = np.load(a.npz)
    out = Path(a.out or Path(a.npz).parent / "figures")
    out.mkdir(parents=True, exist_ok=True)
    snr = z["snr_i"]
    for side, pre in (("vis", "v"), ("rubin", "r")):
        names = models_of(z, pre)
        if not names:
            continue
        for q in ("e1", "e2"):
            t = z[f"obs__{pre}_{q}_rg"]
            data = {}
            for n in names:
                p = z[f"{n}__{pre}_{q}_rg"]
                ok = np.isfinite(p) & np.isfinite(t) & (np.abs(p) < 1) & (np.abs(t) < 1)
                if f"{n}__{pre}_ok_rg" in z.files:
                    ok &= z[f"{n}__{pre}_ok_rg"].astype(bool) & z[f"obs__{pre}_ok_rg"].astype(bool)
                data[n] = (p, ok)
            vmax = 1.3 * max(np.histogram2d(t[data[n][1] & (snr >= lo) & (snr < hi)],
                                            data[n][0][data[n][1] & (snr >= lo) & (snr < hi)], bins=a.gridsize,
                                            range=[[-1, 1], [-1, 1]])[0].max() for n in names for lo, hi in BINS)
            fig, axs = plt.subplots(len(names), len(BINS), figsize=(3.0 * len(BINS) + 0.8, 3.1 * len(names)),
                                    constrained_layout=True, squeeze=False)
            hb = None
            for i, n in enumerate(names):
                p, ok = data[n]
                for j, (lo, hi) in enumerate(BINS):
                    m = ok & (snr >= lo) & (snr < hi)
                    hb, _ = pk.panel(axs[i, j], p[m], t[m], q, lo, hi, max(vmax, 2), a.gridsize, ylabel=j == 0)
                    if j == 0:
                        axs[i, j].set_ylabel(f"{LABEL.get(n, n)}\npredicted $e_{q[-1]}$")
                    if i < len(names) - 1:
                        axs[i, j].set_xlabel("")
            fig.colorbar(hb, ax=axs, fraction=0.012, pad=0.01, label="counts")
            fig.suptitle(f"{'VIS' if side == 'vis' else 'Rubin $i$'}: reconstructed vs observed $e_{q[-1]}$ (REGAUSS)")
            for ext in ("pdf", "png"):
                fig.savefig(out / f"compare_{side}_{q}.{ext}")
            plt.close(fig)
            print(f"  {side} {q}: {', '.join(names)} -> {out / f'compare_{side}_{q}.png'}")


if __name__ == "__main__":
    main()
