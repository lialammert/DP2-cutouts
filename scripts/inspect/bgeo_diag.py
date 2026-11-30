# bgeo_diag.py
# Anna Preto
# AstroDeep Project
# B-Geo: global or conditional? (2026-12-01, Anna.) No training. K1 frozen, its VIS decoder D; in B's standardised
# latent space (z = mean + std x zt, B's latent_stats.json) the normalised image P(zt) = D(z) / max(||D(z)||_2, eps)
# (eps = 1e-6 x the median ||D|| of the sample) and, at the teacher mean of every galaxy, the pull-back metric
# G_i = J_P^T J_P (32 x 32), normalised by its trace (geometry only). J_P by 32 forward-mode JVPs on a batch
# (float32, JAX, jit). Sample: D1 train (isolated) and D2 val (targets with a located partner), at random among the
# selected rows; 16 galaxies timed first and the sample cut to the time budget. Only the 32 x 32 matrices and the
# metadata are saved (bgeo_matrices.npz): every analysis reruns from them (--from-matrices).
# Groupings (2-3 quantile bins each, no crossing): Rubin S/N_i; Rubin size / PSF (resolution_i = 1 - T_PSF / T_obj,
# catalogue moments); VIS |e| (REGAUSS of the masked target); D2 only: separation, VIS flux ratio, orientation of the
# VIS shape relative to the companion axis. For each: eigenvalue spectra and conditioning of the bin means; Frobenius
# distances between bin means against the split-half noise floor; overlap of the top-5 eigenvector subspaces;
# stability between two independent halves; out-of-sample approximation error of individual matrices by the global
# mean vs the bin mean (5-fold cross-fitting, paired bootstrap of the gain). Criteria common to D1 / D2: the D1 means
# applied to D2. D2-only criteria: exploratory (build / evaluation folds); the Euclid-derived ones (VIS |e|, flux
# ratio, orientation) are never meant to select a CFM metric in a training (not observable from Rubin).
# Outputs <out>/bgeo_diag.json, figures (heatmaps, spectra, gains), printed summary.
# Usage: python scripts/inspect/bgeo_diag.py <ML config> [--n-d1 512] [--n-d2 256] [--budget-min 15] [--out DIR]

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
K_TOP = 5
RUBIN_OBSERVABLE = dict(snr_i=True, size_psf=True, vis_abs_e=False, separation="partly (no partner position for an "
                        "unrecognized blend)", flux_ratio=False, orientation=False)


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
def sample(cfg, n_d1, n_d2, seed):
    import ab_predict as ap
    from dp2_cutouts.deblend import data
    rng = np.random.default_rng(seed)
    cols1 = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i", "resolution_i"]))
    ds1 = data.D1Batches(cfg, "train", 1, False, meta_columns=cols1)
    r1 = np.sort(rng.choice(np.asarray(ds1.rows_all), size=min(n_d1, len(ds1.rows_all)), replace=False))
    rows2, info, ds2 = ap.d2_candidates(cfg, "val")
    # every D2 target with a located partner (not only the unrecognized blends): d2_candidates restricted the groups
    # to one Rubin object; take the selected rows with a partner instead
    meta2 = ds2.st.meta
    allr = np.asarray(ds2.rows_all, int)
    m = meta2.iloc[allr]
    ok = np.ones(len(allr), bool)
    if "partner_euclid_object_id" in m:
        ok &= m["partner_euclid_object_id"].to_numpy(np.int64) != -1
    part = ap.partner_table(meta2, m)
    ok &= np.isfinite(part["euclid_ra"].to_numpy(float)) | (m["partner_kept"].to_numpy(bool) if "partner_kept" in m
                                                          else False)
    cand = allr[ok]
    r2 = np.sort(rng.choice(cand, size=min(n_d2, len(cand)), replace=False))
    return (r1, ds1), (r2, ds2)


def teacher_inputs(cfg, dset, rows, chunk=64):
    # K1 posterior means, the VIS target and its weights (no augmentation), the metadata
    import ab_predict as ap
    from dp2_cutouts.deblend import data
    cls = data.D2Batches if dset == "d2" else data.D1Batches
    cols = ap.columns(cfg, dset) + ["resolution_i"]
    ds = cls(cfg, "val" if dset == "d2" else "train", chunk, False, indices=rows, meta_columns=cols)
    e_in, e_flux, e_w = [], [], []
    for bi in range(len(ds)):
        x, _ = ds[bi]
        e_in.append(np.asarray(x["e_in"]))
        e_flux.append(np.asarray(x["e_flux"][..., 0]))
        e_w.append(np.asarray(x["e_w"][..., 0]) > 0)
    meta = ds.st.meta.iloc[rows].reset_index(drop=True)
    return np.concatenate(e_in), np.concatenate(e_flux), np.concatenate(e_w), meta, ds.st.meta


# ----------------------------------------------------------------------------- the metric
def make_metric_fn(dec, mean, std, eps):
    import jax
    import jax.numpy as jnp
    tv = [v.value for v in dec.trainable_variables]
    ntv = [v.value for v in dec.non_trainable_variables]
    mean, std = jnp.asarray(mean, jnp.float32), jnp.asarray(std, jnp.float32)
    d = int(mean.shape[0])
    basis = jnp.eye(d, dtype=jnp.float32)

    def P(zt):
        out, _ = dec.stateless_call(tv, ntv, mean + std * zt)
        img = out.reshape(out.shape[0], -1)
        n = jnp.sqrt(jnp.sum(img * img, axis=1, keepdims=True))
        return img / jnp.maximum(n, eps)

    def G(zt):
        cols = [jax.jvp(P, (zt,), (jnp.broadcast_to(basis[k], zt.shape),))[1] for k in range(d)]
        J = jnp.stack(cols, -1)                                       # (B, pixels, d)
        g = jnp.einsum("bpk,bpl->bkl", J, J)
        return g / jnp.trace(g, axis1=1, axis2=2)[:, None, None]
    return jax.jit(G)


def decoded_norms(dec, mu, batch=128):
    from keras import ops
    out = []
    for s in range(0, len(mu), batch):
        img = np.asarray(ops.convert_to_numpy(dec(np.asarray(mu[s:s + batch], np.float32))))
        out.append(np.sqrt((img.reshape(len(img), -1).astype(np.float64) ** 2).sum(1)))
    return np.concatenate(out)


def metrics_for(fn, zt, batch):
    out = []
    for s in range(0, len(zt), batch):
        out.append(np.asarray(fn(np.asarray(zt[s:s + batch], np.float32)), np.float64))
    return np.concatenate(out)


# ----------------------------------------------------------------------------- analyses
def eig_desc(G):
    w, V = np.linalg.eigh((G + G.T) / 2)
    return w[::-1], V[:, ::-1]


def spectrum(G):
    w, _ = eig_desc(G)
    wp = np.clip(w, 1e-12, None)
    p = wp / wp.sum()
    k = min(K_TOP, len(wp))
    return dict(eigenvalues=w.tolist(), effective_rank=float(np.exp(-(p * np.log(p)).sum())),
                cond_top5=float(wp[0] / wp[k - 1]), cond_all=float(wp[0] / wp[-1]),
                top5_fraction=float(wp[:k].sum() / wp.sum()))


def overlap(A, B, k=K_TOP):
    k = min(k, A.shape[0])
    _, Ua = eig_desc(A)
    _, Ub = eig_desc(B)
    return float(np.sum((Ua[:, :k].T @ Ub[:, :k]) ** 2) / k)


def fro(A, B):
    return float(np.linalg.norm(A - B))


def quantile_bins(v, nb):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 4:                                  # nothing to bin: every label -1
        return np.full(len(v), -1), []
    if ok.sum() < 2 * nb * 10:
        nb = 2
    q = np.nanquantile(v[ok], np.linspace(0, 1, nb + 1)[1:-1])
    lab = np.full(len(v), -1)
    lab[ok] = np.digitize(v[ok], q)
    edges = [float(np.nanmin(v[ok]))] + [float(x) for x in q] + [float(np.nanmax(v[ok]))]
    return lab, edges


def split_half(G, rng, reps=50):
    d, o = [], []
    n = len(G)
    for _ in range(reps):
        p = rng.permutation(n)
        a, b = G[p[: n // 2]].mean(0), G[p[n // 2:]].mean(0)
        d.append(fro(a, b))
        o.append(overlap(a, b))
    return dict(frobenius=float(np.mean(d)), frobenius_ci=[float(x) for x in np.percentile(d, [2.5, 97.5])],
                overlap=float(np.mean(o)), n_half=int(n // 2))


def crossfit_gain(G, lab, rng, folds=5, n_boot=500):
    # out-of-sample error of each matrix by the global mean vs its bin's mean (both from the other folds)
    n = len(G)
    ok = lab >= 0
    idx = np.flatnonzero(ok)
    f = rng.permutation(len(idx)) % folds
    eg, eb = np.full(n, np.nan), np.full(n, np.nan)
    for k in range(folds):
        te, tr = idx[f == k], idx[f != k]
        gm = G[tr].mean(0)
        for b in np.unique(lab[te]):
            trb = tr[lab[tr] == b]
            if len(trb) < 5:
                continue
            bm = G[trb].mean(0)
            for i in te[lab[te] == b]:
                eg[i], eb[i] = fro(G[i], gm), fro(G[i], bm)
    return gain_stats(eg, eb, rng, n_boot)


def gain_stats(eg, eb, rng, n_boot=500):
    # gain = 1 - E||G_i - G_bin||^2 / E||G_i - G_global||^2: the fraction of the matrices' variance around the global
    # mean that the grouping explains (out of sample); gain_fro: the same on the unsquared Frobenius error
    m = np.isfinite(eg) & np.isfinite(eb)
    eg, eb = eg[m], eb[m]
    if len(eg) < 10:
        return dict(n=int(len(eg)))
    q = lambda a, b: 1 - (b ** 2).mean() / (a ** 2).mean()  # noqa: E731
    f = lambda a, b: 1 - b.mean() / a.mean()  # noqa: E731
    bs, bf = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(eg), len(eg))
        bs.append(q(eg[i], eb[i]))
        bf.append(f(eg[i], eb[i]))
    return dict(n=int(len(eg)), err_global=float(eg.mean()), err_bin=float(eb.mean()), gain=float(q(eg, eb)),
                gain_ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])], gain_fro=float(f(eg, eb)),
                gain_fro_ci=[float(x) for x in np.percentile(bf, [2.5, 97.5])])


def grouping_report(G, v, nb, rng, name):
    if np.isfinite(np.asarray(v, float)).sum() < 20:
        return dict(skipped="fewer than 20 galaxies with this quantity", n=[], spectra={}, between={}, stability={},
                    approximation=dict(n=0), edges=[], _lab=np.full(len(G), -1))
    lab, edges = quantile_bins(v, nb)
    bins = sorted(b for b in np.unique(lab) if b >= 0)
    means = {b: G[lab == b].mean(0) for b in bins}
    r = dict(edges=edges, n=[int((lab == b).sum()) for b in bins],
             spectra={str(b): spectrum(means[b]) for b in bins}, between={}, stability={})
    for i, a in enumerate(bins):
        r["stability"][str(a)] = split_half(G[lab == a], rng)
        for b in bins[i + 1:]:
            # bootstrap of the distance between the bin means
            ga, gb = G[lab == a], G[lab == b]
            bs = [fro(ga[rng.integers(0, len(ga), len(ga))].mean(0), gb[rng.integers(0, len(gb), len(gb))].mean(0))
                  for _ in range(200)]
            r["between"][f"{a}-{b}"] = dict(frobenius=fro(means[a], means[b]),
                                            frobenius_ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])],
                                            overlap_top5=overlap(means[a], means[b]))
    r["approximation"] = crossfit_gain(G, lab, rng)
    r["_lab"] = lab
    return r


def transfer_report(G1, v1, G2, v2, nb, rng):
    # the D1 bin means (D1 quantile edges) applied to D2; reference: D2's own cross-fitted global mean
    if np.isfinite(np.asarray(v1, float)).sum() < 20 or len(G2) < 10:
        return dict(skipped="too few galaxies", d1_bins_vs_d1_global_on_d2=dict(n=0),
                    d1_global_vs_d2_own_global=dict(err_d1_global=np.nan, err_d2_global=np.nan,
                                                    d1_d2_global_frobenius=np.nan, d1_d2_global_overlap_top5=np.nan))
    lab1, edges = quantile_bins(v1, nb)
    q = edges[1:-1]
    lab2 = np.where(np.isfinite(v2), np.digitize(v2, q), -1)
    g1 = G1.mean(0)
    bm = {b: G1[lab1 == b].mean(0) for b in np.unique(lab1) if b >= 0}
    eg = np.array([fro(G2[i], g1) for i in range(len(G2))])
    eb = np.array([fro(G2[i], bm[lab2[i]]) if lab2[i] in bm else np.nan for i in range(len(G2))])
    own = np.full(len(G2), np.nan)
    f = rng.permutation(len(G2)) % 5
    for k in range(5):
        own[f == k] = [fro(G2[i], G2[f != k].mean(0)) for i in np.flatnonzero(f == k)]
    return dict(d1_bins_vs_d1_global_on_d2=gain_stats(eg, eb, rng),
                d1_global_vs_d2_own_global=dict(err_d1_global=float(np.nanmean(eg)), err_d2_global=float(np.nanmean(own)),
                                                d1_d2_global_frobenius=fro(g1, G2.mean(0)),
                                                d1_d2_global_overlap_top5=overlap(g1, G2.mean(0))))


# ----------------------------------------------------------------------------- figures
def figures(plt, res, Gs, figs):
    figs.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, (k, G) in zip(axs, Gs.items()):
        im = ax.imshow(G.mean(0), cmap="RdBu_r", vmin=-np.abs(G.mean(0)).max(), vmax=np.abs(G.mean(0)).max())
        ax.set_title(f"{k}: mean normalised $G$ (n {len(G)})")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.savefig(figs / "bgeo_global_heatmaps.png")
    fig.savefig(figs / "bgeo_global_heatmaps.pdf")
    plt.close(fig)
    for dset in ("d1", "d2"):
        gr = res.get(dset, {}).get("groupings", {})
        if not gr:
            continue
        fig, axs = plt.subplots(1, len(gr), figsize=(3.6 * len(gr), 3.4), constrained_layout=True, squeeze=False)
        for ax, (name, r) in zip(axs[0], gr.items()):
            for b, sp in r["spectra"].items():
                ax.semilogy(np.arange(1, len(sp["eigenvalues"]) + 1), np.clip(sp["eigenvalues"], 1e-8, None), "-", lw=1,
                            label=f"bin {b} (n {r['n'][int(b)]})")
            ax.set_title(name)
            ax.set_xlabel("rank")
            ax.legend(fontsize=6)
        axs[0][0].set_ylabel("eigenvalue of the bin mean")
        fig.savefig(figs / f"bgeo_spectra_{dset}.png")
        fig.savefig(figs / f"bgeo_spectra_{dset}.pdf")
        plt.close(fig)
    rows = [(f"{dset} {n}", r["approximation"]) for dset in ("d1", "d2") for n, r in res.get(dset, {}).get("groupings", {}).items()
            if "gain" in r["approximation"]]
    if rows:
        fig, ax = plt.subplots(figsize=(6, 0.35 * len(rows) + 1.2), constrained_layout=True)
        y = np.arange(len(rows))
        g = [r["gain"] for _, r in rows]
        lo = [r["gain_ci"][0] for _, r in rows]
        hi = [r["gain_ci"][1] for _, r in rows]
        ax.errorbar(g, y, xerr=[np.subtract(g, lo), np.subtract(hi, g)], fmt="o", ms=4, capsize=2)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(y, [k for k, _ in rows], fontsize=7)
        ax.set_xlabel("out-of-sample variance of the matrices explained by the bins (1 - MSE_bin / MSE_global)")
        fig.savefig(figs / "bgeo_gains.png")
        fig.savefig(figs / "bgeo_gains.pdf")
        plt.close(fig)
    nm = res.get("most_informative")
    if nm:
        dset, name = nm.split(" ", 1)
        r = res[dset]["groupings"][name]
        lab = r["_lab"]
        bins = sorted(b for b in np.unique(lab) if b >= 0)
        fig, axs = plt.subplots(1, len(bins), figsize=(4 * len(bins), 3.6), constrained_layout=True, squeeze=False)
        G = Gs[dset]
        for ax, b in zip(axs[0], bins):
            M = G[lab == b].mean(0)
            im = ax.imshow(M, cmap="RdBu_r", vmin=-np.abs(M).max(), vmax=np.abs(M).max())
            ax.set_title(f"{dset} {name}: bin {b} (n {(lab == b).sum()})", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.savefig(figs / "bgeo_bins_heatmaps.png")
        fig.savefig(figs / "bgeo_bins_heatmaps.pdf")
        plt.close(fig)


# ----------------------------------------------------------------------------- main
def compute(cfg, n_d1, n_d2, budget_min, batch, seed, outd):
    from dp2_cutouts.deblend import evaluate, train
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    camp = evaluate.Campaign(cfg, students=False)
    k1e, k1d = camp.parts["k1"]
    st = json.loads((train.run_dir(cfg, "B") / "latent_stats.json").read_text())
    mean, std = np.asarray(st["mean"], np.float64), np.asarray(st["std"], np.float64)
    (r1, _), (r2, _) = sample(cfg, n_d1, n_d2, seed)
    note(f"sample: D1 train {len(r1)}, D2 val {len(r2)}")
    data = {}
    for dset, rows in (("d1", r1), ("d2", r2)):
        e_in, e_flux, e_w, meta, meta_all = teacher_inputs(cfg, dset, rows)
        mu = np.concatenate([np.asarray(camp.post(k1e, e_in[s:s + 128])[0]) for s in range(0, len(e_in), 128)])
        data[dset] = dict(rows=rows, mu=mu, e_flux=e_flux, e_w=e_w, meta=meta, meta_all=meta_all)
    norms = np.concatenate([decoded_norms(k1d, data[k]["mu"]) for k in data])
    eps = float(1e-6 * np.median(norms))
    fn = make_metric_fn(k1d, mean, std, eps)
    # timing on 16 galaxies (the first call compiles: timed on the second)
    zt16 = ((data["d1"]["mu"][:16] - mean) / std)
    metrics_for(fn, zt16, batch)
    t = time.time()
    metrics_for(fn, zt16, batch)
    per = (time.time() - t) / 16
    n_max = int(budget_min * 60 * 0.7 / max(per, 1e-6))
    note(f"timing: {per * 1e3:.1f} ms per galaxy (batch {batch}); {n_max} galaxies fit {budget_min:g} min")
    if n_max < len(r1) + len(r2):
        f = n_max / (len(r1) + len(r2))
        for k in data:
            keep = np.sort(np.random.default_rng(seed + 1).choice(len(data[k]["rows"]), max(int(len(data[k]["rows"]) * f), 32),
                                                                  replace=False))
            data[k] = {kk: (vv.iloc[keep].reset_index(drop=True) if kk == "meta" else
                            (vv[keep] if kk != "meta_all" else vv)) for kk, vv in data[k].items()}
        note(f"sample cut to D1 {len(data['d1']['rows'])}, D2 {len(data['d2']['rows'])}")
    vs = float(cfg["euclid"]["pixel_scale"])
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / vs
    save = dict(eps=np.float64(eps), latent_mean=mean, latent_std=std, ms_per_galaxy=np.float64(per * 1e3))
    import ab_predict as ap
    for dset, D in data.items():
        G = metrics_for(fn, (D["mu"] - mean) / std, batch)
        note(f"{dset}: {len(G)} matrices")
        n_e = D["e_flux"].shape[1]
        te = (n_e - 1) / 2.0 - 0.5
        sh = ac.shapes_at_many([(D["e_flux"][i].astype(np.float64), D["e_w"][i], np.array([te, te]), vpsf)
                                for i in range(len(G))])
        e1 = np.array([s["e1_rg"] if s["e1_rg"] is not None else np.nan for s in sh], float)
        e2 = np.array([s["e2_rg"] if s["e2_rg"] is not None else np.nan for s in sh], float)
        m = D["meta"]
        g = lambda k: m[k].to_numpy(float) if k in m else np.full(len(m), np.nan)  # noqa: E731
        save.update({f"{dset}_G": G.astype(np.float32), f"{dset}_rows": D["rows"], f"{dset}_snr_i": g("snr_i"),
                     f"{dset}_resolution_i": g("resolution_i"), f"{dset}_vis_e1": e1, f"{dset}_vis_e2": e2})
        if dset == "d2":
            part = ap.partner_table(D["meta_all"], m)
            pos = ac.positions_d2(m, part, int(cfg["rubin"]["stamp_px"]), n_e, vs)
            dv = pos["p_e"] - pos["t_e"]
            save.update(d2_sep=pos["sep_arcsec"], d2_flux_ratio=10 ** (-0.4 * (g("partner_vis_mag") - g("euclid_vis_mag"))),
                        d2_axis=np.arctan2(dv[:, 1], dv[:, 0]))
    np.savez_compressed(outd / "bgeo_matrices.npz", **save)
    note(f"matrices saved in {outd / 'bgeo_matrices.npz'}")
    return outd / "bgeo_matrices.npz"


def analyse(path, nb=3, seed=0):
    rng = np.random.default_rng(seed)
    z = np.load(path)
    res = dict(eps=float(z["eps"]), ms_per_galaxy=float(z["ms_per_galaxy"]), rubin_observable=RUBIN_OBSERVABLE)
    Gs = {}
    crit = {}
    for dset in ("d1", "d2"):
        G = z[f"{dset}_G"].astype(np.float64)
        Gs[dset] = G
        e = np.hypot(z[f"{dset}_vis_e1"], z[f"{dset}_vis_e2"])
        c = dict(snr_i=np.log10(np.clip(z[f"{dset}_snr_i"], 1e-3, None)), size_psf=z[f"{dset}_resolution_i"],
                 vis_abs_e=np.where(e < 1, e, np.nan))
        if dset == "d2":
            phi = 0.5 * np.arctan2(z["d2_vis_e2"], z["d2_vis_e1"])
            dphi = np.degrees(np.abs((phi - z["d2_axis"] + np.pi / 2) % np.pi - np.pi / 2))
            c.update(separation=z["d2_sep"], flux_ratio=z["d2_flux_ratio"],
                     orientation=np.where(e >= 0.1, dphi, np.nan))
        crit[dset] = c
        r = dict(n=int(len(G)), global_spectrum=spectrum(G.mean(0)), global_stability=split_half(G, rng),
                 individual_vs_global=float(np.mean([fro(g, G.mean(0)) for g in G])), groupings={})
        for name, v in c.items():
            n_bins = 2 if name in ("orientation",) else nb
            r["groupings"][name] = grouping_report(G, v, n_bins, rng, name)
            note(f"{dset} {name}: gain {r['groupings'][name]['approximation'].get('gain', np.nan):+.3f}")
        res[dset] = r
    res["d1_to_d2"] = {name: transfer_report(Gs["d1"], crit["d1"][name], Gs["d2"], crit["d2"][name], nb, rng)
                       for name in ("snr_i", "size_psf", "vis_abs_e")}
    # the conclusion
    best, best_g = None, -np.inf
    for dset in ("d1", "d2"):
        for name, r in res[dset]["groupings"].items():
            a = r["approximation"]
            if "gain" in a and a["gain_ci"][0] > 0 and a["gain"] > best_g:
                best, best_g = f"{dset} {name}", a["gain"]
    res["most_informative"] = best
    sig = [(f"{d} {n}", r["approximation"]) for d in ("d1", "d2") for n, r in res[d]["groupings"].items()
           if "gain" in r["approximation"]]
    big = [k for k, a in sig if a["gain_ci"][0] > 0.05]
    res["conclusion"] = dict(
        global_representative=not big,
        conditional_justified=bool(big),
        criteria_with_gain_ci_above_5pct=big,
        most_informative=best, most_informative_gain=None if best is None else float(best_g),
        most_informative_rubin_observable=None if best is None else RUBIN_OBSERVABLE[best.split(" ", 1)[1]])
    return res, Gs


def run(cfg, n_d1=512, n_d2=256, budget_min=15.0, batch=16, out=None, from_matrices=None, usetex=False, seed=0):
    from dp2_cutouts.deblend import data
    outd = Path(out or data.deblend_dir(cfg) / "diagnostics" / "bgeo")
    outd.mkdir(parents=True, exist_ok=True)
    path = Path(from_matrices) if from_matrices else compute(cfg, n_d1, n_d2, budget_min, batch, seed, outd)
    res, Gs = analyse(path)
    try:
        figures(ac.style(usetex), res, Gs, outd / "figures")
    except Exception as ex:                          # noqa: BLE001
        note(f"figures failed: {ex!r}")
    clean = json.loads(json.dumps(res, default=lambda o: None if isinstance(o, np.ndarray) else float(o)))
    (outd / "bgeo_diag.json").write_text(json.dumps(clean, indent=1))
    print_res(res)
    note(f"written to {outd}")
    return res


def _ci(a):
    return "-" if "gain" not in a else (f"{a['gain']:+.3f} [{a['gain_ci'][0]:+.3f},{a['gain_ci'][1]:+.3f}] (variance "
                                        f"explained; Frobenius {a['gain_fro']:+.3f}, n {a['n']})")


def print_res(res):
    print(f"\n========== B-Geo diagnostic (eps {res['eps']:.3g}, {res['ms_per_galaxy']:.1f} ms per galaxy) ==========")
    for dset in ("d1", "d2"):
        r = res[dset]
        gs = r["global_spectrum"]
        print(f"  {dset}: n {r['n']}; global mean: effective rank {gs['effective_rank']:.2f}, top-5 fraction "
              f"{gs['top5_fraction']:.3f}, cond top5 {gs['cond_top5']:.1f}; split-half Frobenius "
              f"{r['global_stability']['frobenius']:.4f} overlap {r['global_stability']['overlap']:.3f}; mean "
              f"|G_i - G_global| {r['individual_vs_global']:.4f}")
        for name, g in r["groupings"].items():
            between = "; ".join(f"{k}: F {v['frobenius']:.4f} [{v['frobenius_ci'][0]:.4f},{v['frobenius_ci'][1]:.4f}] "
                                f"ov {v['overlap_top5']:.3f}" for k, v in g["between"].items())
            stab = "; ".join(f"{k}: F {v['frobenius']:.4f} ov {v['overlap']:.3f}" for k, v in g["stability"].items())
            spec = "; ".join(f"{k}: erank {v['effective_rank']:.2f} top5 {v['top5_fraction']:.3f}"
                             for k, v in g["spectra"].items())
            if "skipped" in g:
                print(f"    {name:11s} skipped: {g['skipped']}")
                continue
            print(f"    {name:11s} edges {np.round(g['edges'], 3).tolist()} n {g['n']}")
            print(f"      between bins {between}")
            print(f"      split-half   {stab}")
            print(f"      spectra      {spec}")
            print(f"      approximation gain (bin mean vs global mean, out of sample) {_ci(g['approximation'])}")
    print("  D1 -> D2 (criteria common to both):")
    for name, t in res["d1_to_d2"].items():
        o = t["d1_global_vs_d2_own_global"]
        print(f"    {name:11s} D1 bins vs D1 global on D2 {_ci(t['d1_bins_vs_d1_global_on_d2'])}; error D1 global "
              f"{o['err_d1_global']:.4f} vs D2 own global {o['err_d2_global']:.4f}; D1-D2 global F "
              f"{o['d1_d2_global_frobenius']:.4f} overlap {o['d1_d2_global_overlap_top5']:.3f}")
    print(f"  conclusion: {res['conclusion']}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n-d1", type=int, default=512)
    ap.add_argument("--n-d2", type=int, default=256)
    ap.add_argument("--budget-min", type=float, default=15.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out")
    ap.add_argument("--from-matrices")
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.n_d1, a.n_d2, a.budget_min, a.batch, a.out, a.from_matrices, a.usetex)


if __name__ == "__main__":
    main()
