"""Plotting/inspection functions for cut_workflow."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Ellipse
from astropy.visualization import simple_norm

SEG_CMAP = ListedColormap(["#111111", "#3476e8", "#bc58ea"])


def plot_cut_summary(df, summary, ref_band="i", output_dir=None, show=True):
    """Notebook's 2x2 retention, KS, magnitude and ellipticity diagnostics."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    x = np.arange(len(summary))
    axes[0, 0].bar(x, summary["frac_kept"] * 100, alpha=0.85)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(summary["step"], rotation=40, ha="right", fontsize=8)
    axes[0, 0].set_ylabel("% Retained")
    axes[0, 0].set_title("Cumulative Sample Retention")
    axes[0, 0].set_ylim(0, 105)

    ax = axes[0, 1]
    ax.plot(x, summary["seq_ks_mag_D"], "o-", label="Sequential Mag KS D")
    ax.plot(x, summary["seq_ks_ell_D"], "s-", label="Sequential |e| KS D")
    ax.plot(x, summary["single_ks_mag_D"], "o--", alpha=.5, label="Single-cut Mag KS D")
    ax.plot(x, summary["single_ks_ell_D"], "s--", alpha=.5, label="Single-cut |e| KS D")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["step"], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("KS D-statistic")
    ax.set_title("2-sample KS shift vs. baseline")
    ax.legend(fontsize=8, frameon=False)

    final_path = None
    if output_dir is not None:
        from pathlib import Path
        final_path = Path(output_dir) / "final_sample.parquet"
        final_df = pd.read_parquet(final_path) if final_path.exists() else df.iloc[0:0]
    else:
        # Last cumulative count is not enough to reconstruct rows; caller can pass
        # final_df through plot_all below. Use the summary baseline distributions here.
        final_df = None

    d_mag, p_mag = summary["seq_ks_mag_D"].iloc[-1], summary["seq_ks_mag_p"].iloc[-1]
    d_ell, p_ell = summary["seq_ks_ell_D"].iloc[-1], summary["seq_ks_ell_p"].iloc[-1]

    for ax, col, label, ks in [
        (axes[1, 0], f"{ref_band}_cModel_mag", f"{ref_band}_cModel_mag", f"| (KS D={d_mag:.3f}, p={p_mag:.2e})"),
        (axes[1, 1], f"{ref_band}_ellipticity", f"{ref_band} |e|", f"| (KS D={d_ell:.3f}, p={p_ell:.2e})"),
    ]:
        baseline = df[col].dropna()
        if len(baseline):
            lo, hi = np.nanpercentile(baseline, [0.5, 99.5])
            bins = np.linspace(lo, hi, 35) if hi > lo else 20
            ax.hist(baseline, bins=bins, density=True, histtype="step", lw=1.8,
                    label=f"Baseline (N={len(baseline):,})")
            if final_df is not None and len(final_df):
                vals = final_df[col].dropna()
                ax.hist(vals, bins=bins, density=True, alpha=.45,
                        label=f"After all cuts (N={len(vals):,})")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.set_title(f"{label}: baseline vs final {ks}")
        ax.legend(fontsize=8, frameon=False)
    _save_show(fig, output_dir, "cut_summary.png", show)


def plot_distributions(df, final_df, ref_band="i", output_dir=None, show=True):
    """Explicit baseline-vs-final histograms."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, col, label in [
        (axes[0], f"{ref_band}_cModel_mag", f"{ref_band} cModel magnitude"),
        (axes[1], f"{ref_band}_ellipticity", f"{ref_band} ellipticity"),
    ]:
        base, kept = df[col].dropna(), final_df[col].dropna()
        if len(base):
            lo, hi = np.nanpercentile(base, [0.5, 99.5])
            bins = np.linspace(lo, hi, 36) if hi > lo else 20
            ax.hist(base, bins=bins, density=True, histtype="step", lw=1.8,
                    label=f"All (N={len(base):,})")
            ax.hist(kept, bins=bins, density=True, alpha=.45,
                    label=f"Kept (N={len(kept):,})")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    _save_show(fig, output_dir, "baseline_vs_final.png", show)

def plot_comparison(final_df, comp_df, ref_band="i", output_dir=None,
                    filename="comparison.png", show=True):
    """Compare distributions with another region of the sky."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, col, label in [
        (axes[0], f"{ref_band}_cModel_mag", f"{ref_band} cModel magnitude"),
        (axes[1], f"{ref_band}_ellipticity", f"{ref_band} ellipticity"),
    ]:
        base, comp = final_df[col].dropna(), comp_df[col].dropna()
        if len(base):
            lo, hi = np.nanpercentile(base, [0.5, 99.5])
            bins = np.linspace(lo, hi, 36) if hi > lo else 20
            ax.hist(base, bins=bins, density=True, histtype="step", lw=1.8,
                    label=f"Target region (N={len(base):,})")
            ax.hist(comp, bins=bins, density=True, alpha=.45,
                    label=f"Comparison region (N={len(comp):,})")
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
    _save_show(fig, output_dir, filename, show)

def plot_stamp_grid(data, band="i", n_show=15, sort_by=None, seed=42,
                    output_dir=None, filename="stamp_grid.png", show=True):
    """Raw, segmentation, weight, noise and cleaned image panels where present."""
    if data.empty:
        print("No rows to plot.")
        return
    work = data.copy()
    if sort_by and sort_by in work:
        work = work.sort_values(sort_by, ascending=False)
    else:
        work = work.sample(min(n_show, len(work)), random_state=seed)
    work = work.head(n_show)
    fig, axes = plt.subplots(len(work), 5, figsize=(13, 2.7*len(work)),
                             squeeze=False, constrained_layout=True)
    for i, (_, row) in enumerate(work.iterrows()):
        shape = tuple(row.get(f"{band}_shape", row.get("shape")))
        cx, cy = row.get(f"{band}_center_xy", row.get("center_xy", (np.nan, np.nan)))
        def arr(col, dtype=np.float32):
            val = row.get(f"{band}_{col}", row.get(col))
            if val is None:
                return None
            return np.asarray(val, dtype=dtype).reshape(shape)
        img, seg = arr("image"), arr("segmap", np.int32)
        cleaned = arr("cleaned_image")
        weight, noise = arr("weight_map"), arr("noise_realization")
        if img is None or seg is None:
            for ax in axes[i]: ax.set_axis_off()
            continue
        vmin, vmax = np.nanpercentile(img, [1, 99.5])
        panels = [(img, "Raw", "gray"), (seg, "Segmap", SEG_CMAP),
                  (weight, "Weight map", "gray"), (noise, "Noise realization", "gray"),
                  (cleaned, "Cleaned", "gray")]
        for j, (arrdata, title, cmap) in enumerate(panels):
            ax = axes[i, j]
            if arrdata is not None:
                kw = dict(vmin=0, vmax=2, interpolation="nearest") if j == 1 else {}
                if j in (0, 4): kw.update(vmin=vmin, vmax=vmax)
                ax.imshow(arrdata, origin="lower", cmap=cmap, **kw)
                ax.plot(cx, cy, "+", color="cyan" if j != 1 else "white", ms=7)
            ax.set_title(title, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
        axes[i, 0].set_ylabel(str(row.get("objectId", "")), fontsize=8)
    _save_show(fig, output_dir, filename, show)


def plot_rejected_stamps(df, cuts_df, cut_name, band="i", n_show=5,
                         seed=42, k_ellipse=3.0, output_dir=None, show=True):
    """Inspect rejected rows for a selected cut (raw, segmap, cleaned, flags, variance)."""
    if cut_name not in cuts_df:
        raise KeyError(f"Unknown cut {cut_name!r}. Available: {list(cuts_df.columns)}")
    rejected = df.loc[~cuts_df[cut_name]]
    print(f"{cut_name}: {len(rejected):,} rejected candidates (showing up to {n_show})")
    if rejected.empty:
        return
    sample = rejected.sample(min(n_show, len(rejected)), random_state=seed)
    fig, axes = plt.subplots(len(sample), 5, figsize=(15, 3.2*len(sample)),
                             squeeze=False, constrained_layout=True)
    for i, (_, row) in enumerate(sample.iterrows()):
        shape = tuple(row[f"{band}_shape"] if f"{band}_shape" in row else row["shape"])
        def get(name, dtype=np.float32):
            key = f"{band}_{name}" if f"{band}_{name}" in row else name
            val = row.get(key)
            return None if val is None else np.asarray(val, dtype=dtype).reshape(shape)
        img, seg, cleaned, variance = get("image"), get("segmap", np.int32), get("cleaned_image"), get("variance")
        if img is None or seg is None:
            continue
        vmin, vmax = np.nanpercentile(img, [1, 99.5])
        cx, cy = row.get(f"{band}_center_xy", row.get("center_xy", (0, 0)))
        # norm = simple_norm(img, stretch="asinh", asinh_a=.1, percent=99)
        axes[i, 0].imshow(img, origin="lower", vmin=vmin, vmax=vmax, cmap="gray")
        axes[i, 0].contour(seg == 1, levels=[.5], colors="cyan", linewidths=1)
        a = row.get(f"{band}_a_px", np.nan); b = row.get(f"{band}_b_px", np.nan)
        theta = np.degrees(row.get(f"{band}_theta_rad", 0.0))
        if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0:
            axes[i, 0].add_patch(Ellipse((cx, cy), 2*k_ellipse*a, 2*k_ellipse*b,
                                        angle=theta, fill=False, edgecolor="lime", ls="--"))
        axes[i, 0].set_title(f"Raw + {k_ellipse:g}x ellipse")
        axes[i, 1].imshow(seg, origin="lower", cmap=SEG_CMAP, vmin=0, vmax=2)
        axes[i, 1].set_title("Segmap")
        if cleaned is not None:
            vmin, vmax = np.nanpercentile(cleaned, [1, 99.5])
            axes[i, 2].imshow(cleaned, origin="lower", vmin=vmin, vmax=vmax, cmap="gray")
        axes[i, 2].set_title("Cleaned")
        axes[i, 3].imshow(variance if variance is not None else np.zeros(shape),
                          origin="lower", cmap="gray")
        axes[i, 3].set_title("Variance")
        axes[i, 4].text(.05, .95, f"objectId={row.get('objectId')}\n"
                         f"mag={row.get(f'{band}_cModel_mag', np.nan):.2f}\n"
                         f"SNR={row.get(f'{band}_snr', np.nan):.1f}",
                         va="top", transform=axes[i, 4].transAxes)
        axes[i, 4].set_title("Candidate")
        for ax in axes[i]:
            ax.plot(cx, cy, "w+", ms=7); ax.set_axis_off()
    _save_show(fig, output_dir, f"rejected_{cut_name}.png", show)


def _save_show(fig, output_dir, filename, show):
    if output_dir is not None:
        from pathlib import Path
        path = Path(output_dir); path.mkdir(parents=True, exist_ok=True)
        fig.savefig(path / filename, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_all(df, cuts_df, summary, final_df, ref_band="i", output_dir=None,
            sort_by="i_snr", rejected_cut=None, n_show=12, show=True, compare=True, comp_df=None):
    """Run the standard summary, distribution, kept-stamp and rejected-stamp plots."""
    plot_cut_summary(df, summary, ref_band, output_dir, show)
    if compare and comp_df is not None:
        plot_comparison(df, comp_df)
    # plot_distributions(df, final_df, ref_band, output_dir, show)
    plot_stamp_grid(final_df, ref_band, n_show, sort_by=sort_by,
                    output_dir=output_dir, filename="kept_stamp_grid.png", show=show)
    if rejected_cut:
        plot_rejected_stamps(df, cuts_df, rejected_cut, ref_band, n_show=min(5, n_show),
                             output_dir=output_dir, show=show)
