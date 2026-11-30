# latent_compare.py
# Anna Preto
# AstroDeep Project
# The teacher's latent against B's, dimension by dimension (2026-12-01, Anna). The latents already saved by
# ab_predict (ab_eval_3000: B's 32 draws and K1's posterior mean / log-variance, D1 test and D2 test), in B's
# standardised latent space (B's latent_stats.json): zt = (z - mean) / std. CPU, no model.
#   delta_z = mu_K1 - mean_k z_B,k per galaxy
#   figures: violins of delta_z per dimension (D1 / D2); overlaid distributions of mu_K1 and mean(z_B) per dimension;
#            paired scatter K1 vs B per dimension with the regression slope and R^2; covariance of delta_z and its
#            eigenvalue spectrum (D1, D2, and by S/N_i); the dispersions per dimension: between galaxies (std of
#            mu_K1, of mean(z_B), of delta_z) against within a galaxy (B's draws, K1's posterior)
#   numbers: per dimension and by S/N_i, slope of mean(z_B) on mu_K1, R^2 (squared correlation) and R^2_id (against
#            the identity), the dispersions; the delta_z covariance spectrum (effective rank, top-5 share)
# Outputs <out>/latent_compare.json, figures/latent_*.png / .pdf. SciencePlots style (ab_common.style).
# Usage: python scripts/inspect/latent_compare.py <ML config> [--cache DIR] [--out DIR] [--usetex]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()
SNR_EDGES = (0, 10, 20, 50, 80, 1e9)
SETS = (("d1", "test", "D1 (isolated)"), ("d2", "test", "D2 (blends)"))


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def load(cache, stats):
    import audit_frugal as af
    mean, std = np.asarray(stats["mean"], float), np.asarray(stats["std"], float)
    out = {}
    for dset, sp, lab in SETS:
        c = af.load(cache, dset, sp, ("rows", "z_B", "z_teacher_mu", "z_teacher_lv", "meta_snr_i"))
        if c is None:
            continue
        zb = (c["z_B"].astype(np.float64) - mean) / std                  # (N, K, d)
        mu = (c["z_teacher_mu"].astype(np.float64) - mean) / std
        sd_t = np.exp(0.5 * c["z_teacher_lv"].astype(np.float64)) / std
        out[dset] = dict(label=lab, mu=mu, zb_mean=zb.mean(1), zb_std=zb.std(1), teacher_std=sd_t,
                         snr=c["meta_snr_i"].astype(float))
        out[dset]["dz"] = out[dset]["mu"] - out[dset]["zb_mean"]
    return out


def per_dim(mu, b):
    # slope of B on K1, R^2 (squared correlation), R^2 against the identity (B as a prediction of mu)
    d = mu.shape[1]
    out = dict(slope=[], intercept=[], r2=[], r2_id=[])
    for j in range(d):
        x, y = mu[:, j], b[:, j]
        sl, ic = np.polyfit(x, y, 1)
        out["slope"].append(float(sl))
        out["intercept"].append(float(ic))
        out["r2"].append(float(np.corrcoef(x, y)[0, 1] ** 2))
        out["r2_id"].append(float(1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)))
    return out


def spectrum(dz):
    C = np.cov(dz, rowvar=False)
    w = np.clip(np.linalg.eigvalsh(C)[::-1], 1e-12, None)
    p = w / w.sum()
    return C, dict(eigenvalues=w.tolist(), total_variance=float(w.sum()), effective_rank=float(np.exp(-(p * np.log(p)).sum())),
                   top5_share=float(w[:5].sum() / w.sum()))


def summarise(D):
    r = dict(n=int(len(D["mu"])), dims=per_dim(D["mu"], D["zb_mean"]),
             dispersion=dict(between_mu=D["mu"].std(0).tolist(), between_b_mean=D["zb_mean"].std(0).tolist(),
                             between_dz=D["dz"].std(0).tolist(), within_b_draws=D["zb_std"].mean(0).tolist(),
                             within_teacher=D["teacher_std"].mean(0).tolist(), mean_dz=D["dz"].mean(0).tolist()))
    _, r["dz_spectrum"] = spectrum(D["dz"])
    r["by_snr"] = {}
    for lo, hi in zip(SNR_EDGES[:-1], SNR_EDGES[1:]):
        s = (D["snr"] >= lo) & (D["snr"] < hi)
        if s.sum() < 40:
            continue
        pd_ = per_dim(D["mu"][s], D["zb_mean"][s])
        _, sp = spectrum(D["dz"][s])
        r["by_snr"][f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = dict(
            n=int(s.sum()), median_slope=float(np.median(pd_["slope"])), median_r2=float(np.median(pd_["r2"])),
            median_r2_id=float(np.median(pd_["r2_id"])), slope=pd_["slope"], r2=pd_["r2"],
            dz_total_variance=sp["total_variance"], dz_effective_rank=sp["effective_rank"], dz_eigenvalues=sp["eigenvalues"],
            within_b_draws_mean=float(D["zb_std"][s].mean()), between_b_mean_mean=float(D["zb_mean"][s].std(0).mean()),
            between_mu_mean=float(D["mu"][s].std(0).mean()))
    return r


# ----------------------------------------------------------------------------- figures
def figures(plt, data, res, figs):
    figs.mkdir(parents=True, exist_ok=True)
    keys = list(data)
    d = data[keys[0]]["mu"].shape[1]
    cols = {"d1": "C0", "d2": "C3"}

    def save(fig, name):
        fig.savefig(figs / f"{name}.png", dpi=200)
        fig.savefig(figs / f"{name}.pdf")
        plt.close(fig)

    # 1. violins of delta_z
    fig, ax = plt.subplots(figsize=(13, 3.8), constrained_layout=True)
    for k, key in enumerate(keys):
        pos = np.arange(d) + (k - 0.5 * (len(keys) - 1)) * 0.38
        v = ax.violinplot([data[key]["dz"][:, j] for j in range(d)], positions=pos, widths=0.36, showmedians=True,
                          showextrema=False)
        for b in v["bodies"]:
            b.set_facecolor(cols[key])
            b.set_alpha(0.5)
        v["cmedians"].set_color(cols[key])
        ax.plot([], [], color=cols[key], lw=6, alpha=0.5, label=data[key]["label"])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(d), [str(j) for j in range(d)], fontsize=7)
    ax.set_xlabel("latent dimension")
    ax.set_ylabel(r"$\delta z = \mu_{K1} - \overline{z}_B$ (standardised)")
    ax.legend(fontsize=8)
    save(fig, "latent_dz_violins")

    nr, nc = int(np.ceil(d / 8)), 8
    # 2. overlaid distributions, 3. paired scatter: one figure per set
    for key in keys:
        D = data[key]
        fig, axs = plt.subplots(nr, nc, figsize=(2.2 * nc, 1.9 * nr), constrained_layout=True)
        for j, ax in enumerate(axs.flat):
            if j >= d:
                ax.axis("off")
                continue
            lo, hi = np.percentile(np.r_[D["mu"][:, j], D["zb_mean"][:, j]], [0.5, 99.5])
            bins = np.linspace(lo, hi, 40)
            ax.hist(D["mu"][:, j], bins=bins, histtype="step", density=True, color="k", lw=1, label=r"$\mu_{K1}$")
            ax.hist(D["zb_mean"][:, j], bins=bins, histtype="step", density=True, color=cols[key], lw=1,
                    label=r"$\overline{z}_B$")
            ax.set_title(f"dim {j}", fontsize=7)
            ax.tick_params(labelsize=6)
        axs.flat[0].legend(fontsize=6)
        fig.suptitle(f"{D['label']}: teacher mean vs B's mean latent", fontsize=9)
        save(fig, f"latent_hist_{key}")

        fig, axs = plt.subplots(nr, nc, figsize=(2.2 * nc, 2.1 * nr), constrained_layout=True)
        dims = res[key]["dims"]
        for j, ax in enumerate(axs.flat):
            if j >= d:
                ax.axis("off")
                continue
            x, y = D["mu"][:, j], D["zb_mean"][:, j]
            lo, hi = np.percentile(np.r_[x, y], [0.5, 99.5])
            ax.hexbin(x, y, gridsize=25, extent=(lo, hi, lo, hi), mincnt=1, cmap="viridis", bins="log", linewidths=0)
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.7)
            xx = np.array([lo, hi])
            ax.plot(xx, dims["slope"][j] * xx + dims["intercept"][j], color="C3", lw=0.9)
            ax.text(0.03, 0.97, f"s {dims['slope'][j]:.2f}\n$R^2$ {dims['r2'][j]:.2f}", transform=ax.transAxes,
                    va="top", fontsize=6, bbox=dict(boxstyle="round", fc="w", alpha=0.7, lw=0))
            ax.set_title(f"dim {j}", fontsize=7)
            ax.tick_params(labelsize=6)
        fig.supxlabel(r"$\mu_{K1}$ (standardised)", fontsize=8)
        fig.supylabel(r"$\overline{z}_B$", fontsize=8)
        fig.suptitle(f"{D['label']}: B against the teacher, per dimension", fontsize=9)
        save(fig, f"latent_scatter_{key}")

    # 4. covariance of delta_z and spectra
    fig, axs = plt.subplots(1, len(keys) + 1, figsize=(4.2 * (len(keys) + 1), 3.8), constrained_layout=True)
    vmax = max(np.abs(np.cov(data[k]["dz"], rowvar=False)).max() for k in keys)
    for ax, key in zip(axs, keys):
        im = ax.imshow(np.cov(data[key]["dz"], rowvar=False), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(rf"{data[key]['label']}: Cov($\delta z$)", fontsize=8)
    fig.colorbar(im, ax=axs[:-1], fraction=0.03)
    ax = axs[-1]
    for key in keys:
        ax.semilogy(np.arange(1, d + 1), res[key]["dz_spectrum"]["eigenvalues"], "o-", ms=2.5, color=cols[key],
                    label=data[key]["label"])
    ax.set_xlabel("rank")
    ax.set_ylabel(r"eigenvalue of Cov($\delta z$)")
    ax.legend(fontsize=7)
    save(fig, "latent_dz_covariance")

    fig, axs = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 3.4), constrained_layout=True, squeeze=False)
    for ax, key in zip(axs[0], keys):
        for i, (b, x) in enumerate(res[key]["by_snr"].items()):
            ax.semilogy(np.arange(1, d + 1), x["dz_eigenvalues"], "-", lw=1, color=plt.cm.viridis(i / 4),
                        label=f"S/N {b} (n {x['n']})")
        ax.set_title(f"{data[key]['label']}: spectrum of Cov($\\delta z$) by S/N", fontsize=8)
        ax.set_xlabel("rank")
        ax.legend(fontsize=6)
    save(fig, "latent_dz_spectra_by_snr")

    # 5. dispersions per dimension
    fig, axs = plt.subplots(len(keys), 1, figsize=(12, 3.0 * len(keys)), constrained_layout=True, squeeze=False)
    for ax, key in zip(axs[:, 0], keys):
        dsp = res[key]["dispersion"]
        x = np.arange(d)
        for off, (k, lab, col) in zip((-0.3, -0.1, 0.1, 0.3), (
                ("between_mu", r"between galaxies: $\mu_{K1}$", "k"), ("between_b_mean", r"between galaxies: $\overline{z}_B$", cols[key]),
                ("within_b_draws", "within a galaxy: B's draws", "C2"), ("within_teacher", "within a galaxy: K1 posterior", "C7"))):
            ax.bar(x + off, dsp[k], width=0.2, color=col, alpha=0.8, label=lab)
        ax.set_xticks(x, [str(j) for j in x], fontsize=7)
        ax.set_ylabel("std (standardised)")
        ax.set_title(data[key]["label"], fontsize=8)
        ax.legend(fontsize=6, ncol=4)
    save(fig, "latent_dispersions")

    # 6. slope / R^2 by S/N
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for key in keys:
        bs = res[key]["by_snr"]
        lab = list(bs)
        axs[0].plot(range(len(lab)), [bs[b]["median_slope"] for b in lab], "o-", color=cols[key], label=data[key]["label"])
        axs[1].plot(range(len(lab)), [bs[b]["median_r2"] for b in lab], "o-", color=cols[key], label=data[key]["label"])
        axs[0].set_xticks(range(len(lab)), lab, fontsize=7)
        axs[1].set_xticks(range(len(lab)), lab, fontsize=7)
    axs[0].axhline(1, color="k", lw=0.6, ls="--")
    axs[0].set_ylabel("median slope of $\\overline{z}_B$ on $\\mu_{K1}$")
    axs[1].set_ylabel("median $R^2$ per dimension")
    for ax in axs:
        ax.set_xlabel("S/N$_i$")
        ax.legend(fontsize=7)
    save(fig, "latent_by_snr")


def run(cfg, cache=None, out=None, usetex=False):
    from dp2_cutouts.deblend import data, train
    base = data.deblend_dir(cfg) / "diagnostics"
    cache = Path(cache or base / "ab_eval_3000")
    outd = Path(out or base / "latent_compare")
    outd.mkdir(parents=True, exist_ok=True)
    stats = json.loads((train.run_dir(cfg, "B") / "latent_stats.json").read_text())
    D = load(cache, stats)
    if not D:
        raise SystemExit(f"no ab_predict cache in {cache}")
    note("latents loaded: " + ", ".join(f"{k} {len(v['mu'])}" for k, v in D.items()))
    res = {k: summarise(v) for k, v in D.items()}
    (outd / "latent_compare.json").write_text(json.dumps(res, indent=1))
    try:
        figures(ac.style(usetex), D, res, outd / "figures")
    except Exception as ex:                          # noqa: BLE001
        note(f"figures failed: {ex!r}")
    print_res(res)
    note(f"written to {outd}")
    return res


def print_res(res):
    for key, r in res.items():
        dims, dsp, sp = r["dims"], r["dispersion"], r["dz_spectrum"]
        print(f"\n========== {key}: n {r['n']} ==========")
        print(f"  slope of mean(z_B) on mu_K1: median {np.median(dims['slope']):.3f} (range {min(dims['slope']):.2f}-"
              f"{max(dims['slope']):.2f}); R^2 median {np.median(dims['r2']):.3f}; R^2_id median {np.median(dims['r2_id']):.3f}")
        print(f"  dispersion (mean over dims): between mu {np.mean(dsp['between_mu']):.3f}, between mean(z_B) "
              f"{np.mean(dsp['between_b_mean']):.3f}, between dz {np.mean(dsp['between_dz']):.3f}; within B draws "
              f"{np.mean(dsp['within_b_draws']):.3f}, within K1 posterior {np.mean(dsp['within_teacher']):.3f}; |mean dz| "
              f"{np.mean(np.abs(dsp['mean_dz'])):.3f}")
        print(f"  Cov(dz): total variance {sp['total_variance']:.2f}, effective rank {sp['effective_rank']:.1f}, top-5 "
              f"share {sp['top5_share']:.2f}")
        print("  per dimension: " + " ".join(f"{j}:{s:.2f}/{q:.2f}" for j, (s, q) in enumerate(zip(dims["slope"], dims["r2"]))))
        for b, x in r["by_snr"].items():
            print(f"  S/N {b:6s} n {x['n']:5d}: median slope {x['median_slope']:.3f}, R^2 {x['median_r2']:.3f}, R^2_id "
                  f"{x['median_r2_id']:.3f}; Cov(dz) total {x['dz_total_variance']:.2f} erank {x['dz_effective_rank']:.1f}; "
                  f"between mu {x['between_mu_mean']:.3f} between mean(z_B) {x['between_b_mean_mean']:.3f} within draws "
                  f"{x['within_b_draws_mean']:.3f}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.cache, a.out, a.usetex)


if __name__ == "__main__":
    main()
