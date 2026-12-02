# hrvae_phase_eval.py
# Anna Preto
# AstroDeep Project
# HR-VAE two-phase training (2026-12-02, Anna): common evaluation of several hr1a checkpoints (before phase 1 = hr_1a,
# after phase 1, after phase 2, the central fine-tuned alone) on THE SAME n D2 val blends (random sample, fixed
# seed: the rows of hrvae_residual_check.load) and n_d1 D1 val galaxies; posterior means (z_c = mu_c, z_r = mu_r).
#   central shapes    adaptive moments of E_c^ (started at the target's catalogue position, VIS PSF) against the
#                     reference e1_vis / e2_vis (observed VIS, neighbours masked; valid measurements): R^2, RMSE,
#                     signed bias per component; alignment with the companion axis phi: e_par = e1 cos 2 phi +
#                     e2 sin 2 phi, mean of the estimate, of the reference and of their difference;
#   central photometry  sum of E_c^ over M_c against the observed central target there (ratio: median, scatter);
#                     adaptive-moment amplitude of E_c^ against the observed target's (weight M_c);
#   likelihoods       central (M_c), residual (M_r) and scene NLL per galaxy (mean, median); chi2 of the scene;
#   residual          gain over the zero model, companion flux recovered, peak distance, parasitic flux near the
#                     central (hrvae_residual_compare.per_galaxy);
#   latents           KL_c, KL_r; E_c^ change (sigma) with z_c permuted between galaxies, E_r^ change with z_r
#                     permuted;
#   overlaps          the light each target gives the other component: central model flux inside M_r over the
#                     residual target flux there; residual model flux inside M_c over the central target flux there;
#   D1 control        E_r^ on isolated galaxies: max |E_r^| / sigma, share of galaxies above 5 sigma, positive E_r^
#                     flux relative to the galaxy's flux;
#   figure            6 D2 blends (spread in separation) and 2 D1 galaxies: scene, then E_c^ and E_r^ of every run,
#                     one asinh stretch per row.
# Usage: python scripts/inspect/hrvae_phase_eval.py <ML config> --runs hr_1a hr_p1_b0 hr_p1_b1 [...] [--n 256]
#        [--n-d1 64] [--tag phase1]

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import hrvae_residual_check as rc  # noqa: E402
import hrvae_residual_compare as cmp  # noqa: E402


def meta_rows(cfg, n):
    # the metadata of the D2 val rows of rc.load (same split, same seed)
    from dp2_cutouts.deblend import data
    cols = tuple(dict.fromkeys(data.train_columns(cfg, "d2") + data.SHAPE_COLUMNS +
                               ("snr_i", "partner_vis_mag", "euclid_subpixel_dx", "euclid_subpixel_dy")))
    ds = data.D2Batches(cfg, "val", int(n), False, fields=(), meta_columns=cols, hr=True)
    pick = np.sort(np.random.default_rng(0).choice(np.asarray(ds.rows_all, int), min(int(n), len(ds.rows_all)),
                                                   replace=False))
    return ds.st.meta.iloc[pick].reset_index(drop=True)


def stats(p, r):
    ok = np.isfinite(p) & np.isfinite(r)
    if ok.sum() < 3:
        return dict(n=int(ok.sum()))
    d = p[ok] - r[ok]
    return dict(n=int(ok.sum()), r2=float(1 - np.sum(d ** 2) / max(np.sum((r[ok] - r[ok].mean()) ** 2), 1e-30)),
                rmse=float(np.sqrt(np.mean(d ** 2))), bias=float(d.mean()))


def central_shapes(ec, Mc_obs, Ec, t_e, psf_px):
    ones = np.ones(ec.shape[1:], bool)
    pred = ac.shapes_at_many([(ec[i], ones, t_e[i], psf_px) for i in range(len(ec))])
    obs = ac.shapes_at_many([(Ec[i], Mc_obs[i], t_e[i], psf_px) for i in range(len(ec))])
    g = lambda sh, q: np.array([s_[q] for s_ in sh], float)  # noqa: E731
    return {q: g(pred, q) for q in ("e1", "e2", "flux")}, {q: g(obs, q) for q in ("e1", "e2", "flux")}


def evaluate(model, x, comp, meta, cfg):
    vs = float(cfg["euclid"]["pixel_scale"])
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    psf_px = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / vs
    o = model(x, training=False)
    g = lambda k, h="d2": rc.np_(o[f"{k}_{h}"])  # noqa: E731
    ec, er = g("ec")[..., 0], g("er")[..., 0]
    E, W = x["d2_e_scene"][..., 0], x["d2_e_scene_w"][..., 0]
    Ec, wc = x["d2_e_c"][..., 0], x["d2_e_c_w"][..., 0]
    Er, wr = x["d2_e_r"][..., 0], x["d2_e_r_w"][..., 0]
    Mc, Mr = wc > 0, wr > 0
    n_e = E.shape[1]
    c = (n_e - 1) / 2
    t_e = np.stack([c + meta["euclid_subpixel_dx"].to_numpy(float) if "euclid_subpixel_dx" in meta else
                    np.full(len(meta), c - 0.5),
                    c + meta["euclid_subpixel_dy"].to_numpy(float) if "euclid_subpixel_dy" in meta else
                    np.full(len(meta), c - 0.5)], 1)
    res = {}
    # central shapes and photometry
    ref = data.shape_targets_of(meta).astype(float)
    pr, ob = central_shapes(ec, Mc, Ec, t_e, psf_px)
    res["central_shape"] = {f"e{k + 1}": stats(pr[f"e{k + 1}"], ref[:, k]) for k in range(2)}
    res["observed_target_shape_vs_reference"] = {f"e{k + 1}": stats(ob[f"e{k + 1}"], ref[:, k]) for k in range(2)}
    phi = np.arctan2(comp[:, 1] - t_e[:, 1], comp[:, 0] - t_e[:, 0])
    epar = lambda e1, e2: e1 * np.cos(2 * phi) + e2 * np.sin(2 * phi)  # noqa: E731
    ep, er_ = epar(pr["e1"], pr["e2"]), epar(ref[:, 0], ref[:, 1])
    ok = np.isfinite(ep) & np.isfinite(er_)
    res["alignment_companion_axis"] = dict(n=int(ok.sum()), e_par_estimate=float(np.mean(ep[ok])),
                                           e_par_reference=float(np.mean(er_[ok])),
                                           e_par_bias=float(np.mean(ep[ok] - er_[ok])),
                                           e_par_bias_se=float(np.std(ep[ok] - er_[ok]) / np.sqrt(max(ok.sum(), 1))))
    fo = (Ec * Mc).sum((1, 2))
    noise_c = np.sqrt(np.where(Mc, 1 / np.maximum(wc, 1e-30), 0).sum((1, 2)))
    det = fo > 5 * noise_c
    ratio = np.where(det, (ec * Mc).sum((1, 2)) / np.where(fo > 0, fo, 1), np.nan)
    amp = pr["flux"] / ob["flux"]
    q = lambda v: dict(median=float(np.nanmedian(v)), q16=float(np.nanpercentile(v, 16)),  # noqa: E731
                       q84=float(np.nanpercentile(v, 84)), n=int(np.isfinite(v).sum()))
    res["central_photometry"] = dict(flux_ratio_on_Mc=q(ratio), moments_amplitude_ratio=q(amp))
    # likelihoods
    nll = lambda t, m, w: 0.5 * (w * (t - m) ** 2).sum((1, 2))  # noqa: E731
    qq = lambda v: dict(mean=float(np.mean(v)), median=float(np.median(v)))  # noqa: E731
    res["nll"] = dict(central=qq(nll(Ec, ec, wc)), residual=qq(nll(Er, er, wr)), scene=qq(nll(E, ec + er, W)),
                      scene_chi2_per_pixel=qq(((W * (E - ec - er) ** 2).sum((1, 2))) / np.maximum((W > 0).sum((1, 2)),
                                                                                              1)))
    # residual branch
    p = cmp.per_galaxy(model, x, comp, vs)
    res["residual"] = cmp.summary(p)
    # latents
    mu_c, lv_c, mu_r, lv_r = g("mu_c"), g("lv_c"), g("mu_r"), g("lv_r")
    kl = lambda mu, lv: float((0.5 * (np.exp(lv) + mu ** 2 - 1 - lv)).sum(1).mean())  # noqa: E731
    perm = np.random.default_rng(1).permutation(len(mu_c))
    sig = np.sqrt(np.maximum(W, 0))
    ec_p = rc.decode(model, mu_c[perm], "c")[..., 0]
    res["latent"] = dict(kl_c=kl(mu_c, lv_c), kl_r=kl(mu_r, lv_r),
                         ec_change_sigma_perm_zc=float(np.mean(np.abs((ec_p - ec) * sig))),
                         er_change_sigma_perm_zr=0.0 if model.no_residual else p["perm_change_sigma"])
    # overlaps: the light a target gives the other component
    fr = (Er * Mr).sum((1, 2))
    noise_r = np.sqrt(np.where(Mr, 1 / np.maximum(wr, 1e-30), 0).sum((1, 2)))
    det_r = fr > 3 * noise_r
    res["overlaps"] = dict(
        central_model_in_Mr_over_residual_target=q(np.where(det_r, (ec * Mr).sum((1, 2)) / np.where(fr > 0, fr, 1),
                                                            np.nan)),
        residual_model_in_Mc_over_central_target=q(np.where(det, (er * Mc).sum((1, 2)) / np.where(fo > 0, fo, 1),
                                                            np.nan)))
    # D1 control: companions invented on isolated galaxies
    er1, E1, W1 = g("er", "d1")[..., 0], x["d1_e_scene"][..., 0], x["d1_e_scene_w"][..., 0]
    mx = np.max(np.abs(er1) * np.sqrt(np.maximum(W1, 0)), axis=(1, 2))
    res["d1_control"] = dict(n=int(len(er1)), max_er_sigma=qq(mx), share_above_5_sigma=float(np.mean(mx > 5)),
                             positive_er_flux_over_galaxy=qq(np.clip(er1, 0, None).sum((1, 2)) /
                                                             np.maximum((E1 * (W1 > 0)).sum((1, 2)), 1e-30)),
                             central_nll=qq(nll(E1, g("ec", "d1")[..., 0], W1)))
    return res, dict(ec=ec, er=er, ec1=g("ec", "d1")[..., 0], er1=er1)


def run(cfg0, runs, n=256, n_d1=64, tag="phases"):
    from dp2_cutouts.deblend import data
    from dp2_cutouts.mlconfig import MLConfig, apply_overrides
    res, imgs, X = {}, {}, None
    meta = meta_rows(cfg0, n)
    for r in runs:
        cfg = MLConfig(raw=apply_overrides(cfg0.raw, [f"deblend.runs.hr1a={r}"]), path=cfg0.path)
        model, x, comp, rd, s = rc.load(cfg, n, n_d1)
        model = rc.Chunked(model)
        if X is None:
            X, C = x, comp
        res[r], imgs[r] = evaluate(model, X, C, meta, cfg)
        res[r]["options"] = {k: s["model"].get(k) for k in ("init_from", "init_parts", "freeze_central",
                                                            "residual_input", "residual_scene_grad",
                                                            "central_residual_grad", "no_residual", "beta_r")}
        print_run(r, res[r])
    d = data.deblend_dir(cfg0) / "diagnostics" / "hrvae_masks"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    (d / f"phase_eval_{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    figure(imgs, runs, X, C, cfg0, d / "figures" / f"hrvae_phase_eval_{tag}.png")
    print(f"-> {d / f'phase_eval_{tag}.json'}")
    return res


def print_run(r, x):
    f = lambda o: f"{o.get('r2', float('nan')):.3f} / {o.get('rmse', float('nan')):.3f} / {o.get('bias', float('nan')):+.3f}"  # noqa: E731,E501
    a, ph, nl, rs, lt, ov, d1 = (x[k] for k in ("alignment_companion_axis", "central_photometry", "nll", "residual",
                                               "latent", "overlaps", "d1_control"))
    print(f"\n=== {r} ===")
    print(f"  central e1 R2 / RMSE / bias {f(x['central_shape']['e1'])} | e2 {f(x['central_shape']['e2'])} "
          f"(n {x['central_shape']['e1'].get('n')}; observed target vs reference e1 {f(x['observed_target_shape_vs_reference']['e1'])})")
    print(f"  companion axis: e_par estimate {a['e_par_estimate']:+.4f}, reference {a['e_par_reference']:+.4f}, "
          f"bias {a['e_par_bias']:+.4f} +- {a['e_par_bias_se']:.4f}")
    print(f"  central flux ratio on M_c {ph['flux_ratio_on_Mc']['median']:.3f} [{ph['flux_ratio_on_Mc']['q16']:.3f}, "
          f"{ph['flux_ratio_on_Mc']['q84']:.3f}] | moments amplitude ratio {ph['moments_amplitude_ratio']['median']:.3f}")
    print(f"  NLL mean / median: central {nl['central']['mean']:.4g} / {nl['central']['median']:.4g} | residual "
          f"{nl['residual']['mean']:.4g} / {nl['residual']['median']:.4g} | scene {nl['scene']['mean']:.4g} / "
          f"{nl['scene']['median']:.4g} | scene chi2/px median {nl['scene_chi2_per_pixel']['median']:.3f}")
    print(f"  residual: gain median {rs['gain']['median']:.4f}, improved {rs['improved']:.3f}, companion flux "
          f"recovered {rs['companion_flux_recovered']['median']:.3f}, parasitic near central "
          f"{rs['parasitic_near_central']['median']:.3f}, peak distance {rs['peak_dist_arcsec']['median']:.2f}\"")
    print(f"  latents: KL_c {lt['kl_c']:.2f}, KL_r {lt['kl_r']:.2f}, E_c^ change perm z_c "
          f"{lt['ec_change_sigma_perm_zc']:.3g} sigma, E_r^ change perm z_r {lt['er_change_sigma_perm_zr']:.3g} sigma")
    print(f"  overlaps: central model in M_r / residual target {ov['central_model_in_Mr_over_residual_target']['median']:.3f}"
          f" | residual model in M_c / central target {ov['residual_model_in_Mc_over_central_target']['median']:.3f}")
    print(f"  D1 control: max |E_r^| median {d1['max_er_sigma']['median']:.2f} sigma, share > 5 sigma "
          f"{d1['share_above_5_sigma']:.3f}, positive E_r^ flux / galaxy {d1['positive_er_flux_over_galaxy']['median']:.4f}")


def figure(imgs, runs, X, comp, cfg, path, n2=6, n1=2):
    plt = ac.style(False)
    n_e = X["d2_e_scene"].shape[1]
    c = (n_e - 1) / 2
    sep = np.hypot(comp[:, 0] - c, comp[:, 1] - c)
    o = np.argsort(np.where(np.isfinite(sep), sep, 1e9))
    o = o[np.isfinite(sep[o])]
    rows = [("d2", int(i)) for i in o[np.linspace(0, len(o) - 1, n2).round().astype(int)]] + \
        [("d1", i) for i in range(min(n1, len(X["d1_e_scene"])))]
    fig, axs = plt.subplots(len(rows), 1 + 2 * len(runs), figsize=(1.5 * (1 + 2 * len(runs)), 1.6 * len(rows)),
                            squeeze=False)
    vs = float(cfg["euclid"]["pixel_scale"])
    for r_, (h, i) in enumerate(rows):
        E, W = X[f"{h}_e_scene"][i, ..., 0], X[f"{h}_e_scene_w"][i, ..., 0]
        sg = float(np.median(1 / np.sqrt(W[W > 0]))) if (W > 0).any() else 1.0
        top = max(float(np.percentile(E, 99.9)), 5 * sg)
        st = lambda a: ac.asinh_stretch(a, top, max(top / 30, sg))  # noqa: E731
        panels = [(E, "scene")]
        for r in runs:
            ec, er = (imgs[r]["ec"], imgs[r]["er"]) if h == "d2" else (imgs[r]["ec1"], imgs[r]["er1"])
            panels += [(ec[i], f"E_c^ {r}"), (er[i], f"E_r^ {r}")]
        for j, (img, t) in enumerate(panels):
            ax = axs[r_, j]
            ax.imshow(st(img), origin="lower", cmap="gray_r")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_ == 0:
                ax.set_title(t, fontsize=5)
        axs[r_, 0].set_ylabel(f"D2 sep {sep[i] * vs:.2f}\"" if h == "d2" else "D1", fontsize=6)
    fig.text(0.01, 0.002, "posterior means; one asinh stretch per row (from the scene)", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"-> {path}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--n-d1", type=int, default=64)
    ap.add_argument("--tag", default="phases")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.runs, a.n, a.n_d1, a.tag)


if __name__ == "__main__":
    main()
