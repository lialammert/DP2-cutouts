# hrvae_residual_compare.py
# Anna Preto
# AstroDeep Project
# HR-VAE Stage 1A (2026-12-01, Anna): paired comparison of the residual branch of two checkpoints (default: hr_1a,
# epoch 3, collapsed residual; hr_1a_res, the residual trained alone on D2 for 300 updates) on THE SAME D2 val blends
# (the first n of the val loader, no augmentation), CPU. Per galaxy, posterior means unless stated:
#   reconstruction  residual NLL on M_r vs the zero model; relative improvement 1 - NLL / NLL_0; share of galaxies
#                   improved; mean / median / quantiles; by S/N_i, separation and contrast;
#   localisation    distance from the E_r^ peak to the companion; companion flux recovered in its segment
#                   (sum E_r^ M_r / sum E_r M_r); parasitic residual flux near the central (within 1" of the target,
#                   outside M_r) relative to the observed flux there; checkerboard amplitude (RMS E_r^ / sigma outside
#                   M_r and the central's 1");
#   latent          KL per dimension and total, active dimensions; between-galaxy variance of mu_r against the mean
#                   within-galaxy variance exp(lv_r); E_r^ change (sigma) and residual NLL with z_r permuted between
#                   galaxies;
#   figures         4 blends: residual target, E_r^ of both checkpoints, 8 single draws of the second; one stretch
#                   per row.
# Usage: python scripts/inspect/hrvae_residual_compare.py <ML config> [--runs hr_1a hr_1a_res] [--n 256]

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import hrvae_residual_check as rc  # noqa: E402

SNR_EDGES, SEP_EDGES, FR_EDGES = (0, 10, 20, 50, 1e9), (0, 1.0, 1.5, 1e9), (0, 0.3, 0.6, 1e9)


def per_galaxy(model, x, comp, vs):
    o = model(x, training=False)
    g = lambda k: rc.np_(o[f"{k}_d2"])  # noqa: E731
    er, mu_r, lv_r = g("er")[..., 0], g("mu_r"), g("lv_r")
    E, W = x["d2_e_scene"][..., 0], x["d2_e_scene_w"][..., 0]
    Er, wr = x["d2_e_r"][..., 0], x["d2_e_r_w"][..., 0]
    Mr = wr > 0
    sig = np.sqrt(np.maximum(W, 0))
    n, npx = er.shape[0], er.shape[1]
    yy, xx = np.indices((npx, npx))
    c = (npx - 1) / 2
    near_c = np.hypot(xx - c, yy - c) <= 1.0 / vs
    nl, n0 = 0.5 * (wr * (Er - er) ** 2).sum((1, 2)), 0.5 * (wr * Er ** 2).sum((1, 2))
    pk = [np.unravel_index(int(np.argmax(er[i])), er[i].shape) for i in range(n)]
    dpk = np.array([np.hypot(pk[i][1] - comp[i, 0], pk[i][0] - comp[i, 1]) * vs for i in range(n)])
    # recovered companion flux: only where the companion is detected in M_r (its summed flux > 3 x the noise of the
    # sum); a zero / negative / noise-level denominator gave means of 1e24 (2026-12-01)
    den = (Er * Mr).sum((1, 2))
    noise = np.sqrt(np.where(Mr, 1.0 / np.maximum(wr, 1e-30), 0.0).sum((1, 2)))
    rec = np.where(den > 3 * noise, (er * Mr).sum((1, 2)) / np.where(den > 0, den, 1.0), np.nan)
    para_m = near_c[None] & ~Mr & (W > 0)
    para = (er * para_m).sum((1, 2)) / np.maximum(np.abs((E * para_m).sum((1, 2))), 1e-30)
    out_m = ~Mr & ~near_c[None] & (W > 0)
    cb = np.sqrt(((er * sig) ** 2 * out_m).sum((1, 2)) / np.maximum(out_m.sum((1, 2)), 1))
    perm = np.random.default_rng(0).permutation(n)
    er_p = rc.decode(model, mu_r[perm], "r")[..., 0]
    nl_p = 0.5 * (wr * (Er - er_p) ** 2).sum((1, 2))
    kl = 0.5 * (np.exp(lv_r) + mu_r ** 2 - 1 - lv_r)
    return dict(nl=nl, n0=n0, gain=np.where(n0 > 0, 1 - nl / np.where(n0 > 0, n0, 1.0), np.nan), dpk=dpk, rec=rec, para=para, cb=cb, nl_perm=nl_p,
                perm_change_sigma=float(np.mean(np.abs((er_p - er) * sig))), kl_dim=kl.mean(0),
                between=float(mu_r.var(0).mean()), within=float(np.exp(lv_r).mean()), er=er, Er=Er, Mr=Mr)


def summary(p, sel=None):
    sel = np.ones(len(p["nl"]), bool) if sel is None else sel
    q = lambda v: dict(mean=float(np.nanmean(v[sel])), median=float(np.nanmedian(v[sel])),  # noqa: E731
                       q10=float(np.nanpercentile(v[sel], 10)), q90=float(np.nanpercentile(v[sel], 90)),
                       n_finite=int(np.isfinite(v[sel]).sum()))
    return dict(n=int(sel.sum()), nll=q(p["nl"]), nll_zero=q(p["n0"]), gain=q(p["gain"]),
                improved=float(np.mean(p["nl"][sel] < p["n0"][sel] - 1.0)), peak_dist_arcsec=q(p["dpk"]),
                companion_flux_recovered=q(p["rec"]), parasitic_near_central=q(p["para"]), checkerboard_sigma=q(p["cb"]),
                nll_perm_over_nll=float(np.median(p["nl_perm"][sel] / np.maximum(p["nl"][sel], 1e-30))))


def run(cfg0, runs=("hr_1a", "hr_1a_res"), n=256):
    from dp2_cutouts.deblend import data
    from dp2_cutouts.mlconfig import MLConfig, apply_overrides
    res, P, X = {}, {}, None
    for r in runs:
        cfg = MLConfig(raw=apply_overrides(cfg0.raw, [f"deblend.runs.hr1a={r}"]), path=cfg0.path)
        model, x, comp, rd, s = rc.load(cfg, n, 8)
        vs = float(cfg["euclid"]["pixel_scale"])
        if X is None:
            X, C = x, comp
            ds = data.D2Batches(cfg, "val", int(n), False, fields=(), meta_columns=data.train_columns(cfg, "d2") +
                                ("snr_i", "partner_vis_mag"), hr=True)
            pick = np.sort(np.random.default_rng(0).choice(np.asarray(ds.rows_all, int), min(int(n), len(ds.rows_all)),
                                                           replace=False))          # the rows of rc.load
            m = ds.st.meta.iloc[pick]
            snr = m["snr_i"].to_numpy(float) if "snr_i" in m else np.full(n, np.nan)
            fr = 10 ** (-0.4 * (m["partner_vis_mag"].to_numpy(float) - m["euclid_vis_mag"].to_numpy(float)))
            c = (x["d2_e_scene"].shape[1] - 1) / 2
            sep = np.hypot(comp[:, 0] - c, comp[:, 1] - c) * vs
        p = per_galaxy(model, X, C, vs)
        P[r] = (p, model, s)
        res[r] = dict(all=summary(p), kl_total=float(p["kl_dim"].sum()),
                      kl_per_dim=[round(float(v), 4) for v in p["kl_dim"]], active=int((p["kl_dim"] > 0.01).sum()),
                      between_var=p["between"], within_var=p["within"], perm_change_sigma=p["perm_change_sigma"],
                      by={nm: {f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}": summary(p, (v >= lo) & (v < hi))
                               for lo, hi in zip(e[:-1], e[1:]) if ((v >= lo) & (v < hi)).sum() >= 5}
                          for nm, v, e in (("snr_i", snr, SNR_EDGES), ("separation", sep, SEP_EDGES),
                                           ("contrast", fr, FR_EDGES))})
    a, b = runs
    pa, pb = P[a][0], P[b][0]
    res["paired"] = dict(nll_ratio_median=float(np.median(pb["nl"] / np.maximum(pa["nl"], 1e-30))),
                         galaxies_better=float(np.mean(pb["nl"] < pa["nl"] - 1.0)),
                         gain_difference_median=float(np.nanmedian(pb["gain"] - pa["gain"])))
    d = data.deblend_dir(cfg0) / "diagnostics" / "hrvae_masks"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    (d / f"residual_compare_{a}_{b}.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res, runs)
    figure(P, runs, X, d / "figures" / f"hrvae_residual_compare_{a}_{b}.png")
    return res


def print_res(res, runs):
    f = lambda o: f"{o['mean']:.3g} / {o['median']:.3g} [{o['q10']:.3g}, {o['q90']:.3g}]"  # noqa: E731
    for r in runs:
        x = res[r]
        a = x["all"]
        print(f"\n=== {r} ({a['n']} D2 val blends; mean / median [q10, q90]) ===")
        print(f"  residual NLL {f(a['nll'])} | zero model {f(a['nll_zero'])} | gain 1 - NLL/NLL0 {f(a['gain'])} | "
              f"improved {a['improved']:.3f}")
        print(f"  peak-companion distance \" {f(a['peak_dist_arcsec'])} | companion flux recovered {f(a['companion_flux_recovered'])}")
        print(f"  parasitic flux near the central {f(a['parasitic_near_central'])} | checkerboard sigma {f(a['checkerboard_sigma'])}")
        print(f"  latent: KL {x['kl_total']:.3f}, active {x['active']}, between-galaxy var {x['between_var']:.4g}, "
              f"within var {x['within_var']:.4g}, permuted z_r: E_r^ change {x['perm_change_sigma']:.3g} sigma, "
              f"NLL x {a['nll_perm_over_nll']:.3f}")
        for nm, bb in x["by"].items():
            print(f"  by {nm}: " + "; ".join(f"{k} n {v['n']} gain {v['gain']['median']:.3f} improved {v['improved']:.2f}"
                                           for k, v in bb.items()))
    print(f"\n=== paired {runs[1]} vs {runs[0]}: " + json.dumps(res["paired"]))


def figure(P, runs, X, path, n_ex=4, k=8):
    import keras
    plt = ac.style(False)
    pb, model_b, s = P[runs[1]]
    pa = P[runs[0]][0]
    fig, axs = plt.subplots(n_ex, 3 + k, figsize=(1.45 * (3 + k), 1.6 * n_ex), squeeze=False)
    seed = keras.random.SeedGenerator(2)
    order = np.argsort(-pb["n0"])[len(pb["n0"]) // 4: len(pb["n0"]) // 4 + n_ex]       # bright-ish, not the extremes
    for r_, i in enumerate(order):
        W = X["d2_e_scene_w"][i, ..., 0]
        sg = float(np.median(1 / np.sqrt(W[W > 0]))) if (W > 0).any() else 1.0
        tgt = np.where(pb["Mr"][i], pb["Er"][i], np.nan)
        top = max(float(np.nanpercentile(tgt, 99.5)) if np.isfinite(tgt).any() else 0.0, 5 * sg)
        st = lambda a: ac.asinh_stretch(a, top, max(top / 30, sg))  # noqa: E731
        xi = {kk: np.repeat(v[i:i + 1], k, axis=0) for kk, v in X.items() if kk.startswith("d2_")}
        xi["d2_eps_c"] = np.zeros((k, s["d"]), np.float32)
        xi["d2_eps_r"] = rc.np_(keras.random.normal((k, int(s["model"].get("d_r", 32))), seed=seed))
        draws = rc.np_(model_b(xi, training=False)["er_d2"])[..., 0]
        imgs = [(tgt, "residual target"), (pa["er"][i], f"E_r^ {runs[0]}"), (pb["er"][i], f"E_r^ {runs[1]}")] + \
            [(draws[j], f"draw {j + 1}") for j in range(k)]
        for j, (img, t) in enumerate(imgs):
            ax = axs[r_, j]
            ax.imshow(st(img), origin="lower", cmap="gray_r")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_ == 0:
                ax.set_title(t, fontsize=6)
    fig.text(0.01, 0.002, "one asinh stretch per row (from the residual target); draws: z_c at its mean, z_r drawn",
             fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"-> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--runs", nargs=2, default=["hr_1a", "hr_1a_res"])
    ap.add_argument("--n", type=int, default=256)
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    run(MLConfig.load(a.config), tuple(a.runs), a.n)


if __name__ == "__main__":
    main()
