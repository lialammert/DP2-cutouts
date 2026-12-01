# latent_traversal.py
# Anna Preto
# AstroDeep Project
# What do K1's 32 latent dimensions encode physically? (2026-12-01, Anna.) No training. Dimensions numbered from 1 in
# the outputs (index + 1). Two separate kinds of evidence, never mixed:
#   perturbation  for n_gal D1 test galaxies at S/N_i >= snr_min (the ab_predict cache: teacher means, positions),
#                 each dimension moved alone by delta in {-2, -1, -0.5, +0.5, +1, +2} in B's standardised latent space
#                 (the others fixed at mu_K1), decoded by K1 (VIS) and by K2 (Rubin, the galaxy's own PSF features);
#                 central-difference sensitivities (|d property / d delta| at +-0.5, median over galaxies) of: e1, e2,
#                 |e|, orientation (VIS and Rubin i, REGAUSS), centroid x / y (VIS, Rubin, and the Rubin - VIS centroid
#                 offset in arcsec), size and concentration (R80 / R20), VIS flux, Rubin flux, colours (g-r, r-i,
#                 i-z), and the residual structure (relative L2 change after flux normalisation and sub-pixel
#                 recentring); the Rubin visibility of each dimension: relative Rubin image change / relative VIS
#                 image change; linearity (the +-2 response over 4 x the +-0.5 one)
#   statistical   across the cached D1 / D2 galaxies: Spearman of each mu_K1 dimension with catalogue quantities
#                 (Rubin - Euclid astrometric offset, Rubin resolution, S/N); B's latent errors per dimension
#                 (|mu_K1 - mean z_B|, standardised) against the physical errors of B's VIS mean image relative to the
#                 teacher's VIS decoding (|de|, centroid, size, flux) and against |e_B - e_Euclid| (D1)
# Outputs <out>/latent_traversal.json, figures (sensitivity heatmap, traversal plates of the focus dimensions and the
# controls), a printed summary. CPU / any device: ~2 x 6 x 32 x n_gal decodings.
# Usage: python scripts/inspect/latent_traversal.py <ML config> [--n-gal 32] [--focus 4 20] [--controls 9 12 29]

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
DELTAS = (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0)
BANDS = "ugrizy"


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def light_moments(img):
    # positive light: flux, centroid, R20, R80 (pixels) around the light-weighted centroid
    a = np.clip(np.asarray(img, np.float64), 0, None)
    f = a.sum()
    if f <= 0:
        return dict(flux=0.0, x=np.nan, y=np.nan, r20=np.nan, r80=np.nan)
    yy, xx = np.indices(a.shape)
    x, y = (a * xx).sum() / f, (a * yy).sum() / f
    r = np.hypot(xx - x, yy - y).ravel()
    o = np.argsort(r)
    c = np.cumsum(a.ravel()[o]) / f
    return dict(flux=float(f), x=float(x), y=float(y), r20=float(r[o][np.searchsorted(c, 0.2)]),
                r80=float(r[o][np.searchsorted(c, 0.8)]))


def shift_img(img, dx, dy):
    # sub-pixel shift by the Fourier phase (2-D)
    ky = np.fft.fftfreq(img.shape[0])[:, None]
    kx = np.fft.fftfreq(img.shape[1])[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (kx * dx + ky * dy))))


def mag(f):
    return -2.5 * np.log10(np.clip(f, 1e-30, None))


def props(vis, rub, ref_vis, ref_rub, sh_v, sh_r, rs, vs):
    # the measured properties of one decoded pair (VIS image, Rubin cube), with the references for the residuals
    mv, mr = light_moments(vis), light_moments(rub[..., ac.IB])
    fr = np.clip(rub, 0, None).sum((0, 1))
    out = dict(e1_vis=sh_v["e1_rg"], e2_vis=sh_v["e2_rg"], e1_rubin=sh_r["e1_rg"], e2_rubin=sh_r["e2_rg"],
               x_vis=mv["x"], y_vis=mv["y"], x_rubin=mr["x"], y_rubin=mr["y"], size_vis=sh_v["sigma"],
               size_rubin=sh_r["sigma"], conc_vis=mv["r80"] / max(mv["r20"], 1e-6),
               conc_rubin=mr["r80"] / max(mr["r20"], 1e-6), flux_vis=mv["flux"], flux_rubin=float(fr.sum()),
               g_r=mag(fr[1]) - mag(fr[2]), r_i=mag(fr[2]) - mag(fr[3]), i_z=mag(fr[3]) - mag(fr[4]))
    for k in ("vis", "rubin"):
        e1, e2 = out[f"e1_{k}"], out[f"e2_{k}"]
        out[f"abs_e_{k}"] = float(np.hypot(e1, e2))
        out[f"phi_{k}"] = float(np.degrees(0.5 * np.arctan2(e2, e1)))
    out["offset_x_arcsec"] = out["x_rubin"] * rs - out["x_vis"] * vs
    out["offset_y_arcsec"] = out["y_rubin"] * rs - out["y_vis"] * vs
    if ref_vis is not None:
        a = vis / max(np.clip(vis, 0, None).sum(), 1e-30)
        b = ref_vis[0] / max(np.clip(ref_vis[0], 0, None).sum(), 1e-30)
        b = shift_img(b, mv["x"] - ref_vis[1], mv["y"] - ref_vis[2])
        out["residual_vis"] = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
        a = rub[..., ac.IB] / max(np.clip(rub[..., ac.IB], 0, None).sum(), 1e-30)
        b = ref_rub[0][..., ac.IB] / max(np.clip(ref_rub[0][..., ac.IB], 0, None).sum(), 1e-30)
        b = shift_img(b, mr["x"] - ref_rub[1], mr["y"] - ref_rub[2])
        out["residual_rubin"] = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
        out["image_change_vis"] = float(np.linalg.norm(vis - ref_vis[0]) / max(np.linalg.norm(ref_vis[0]), 1e-30))
        out["image_change_rubin"] = float(np.linalg.norm(rub - ref_rub[3]) / max(np.linalg.norm(ref_rub[3]), 1e-30))
    return out


def perturbation(cfg, c, meta1, n_gal, snr_min, rng, plates_dims, n_plate=3):
    from dp2_cutouts.deblend import data, evaluate, train
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    camp = evaluate.Campaign(cfg, students=False)
    _, k1d = camp.parts["k1"]
    k2d = camp.parts["k2"]
    st = json.loads((train.run_dir(cfg, "B") / "latent_stats.json").read_text())
    mean, std = np.asarray(st["mean"]), np.asarray(st["std"])
    d = len(mean)
    snr = c["meta_snr_i"].astype(float)
    cand = np.flatnonzero(snr >= snr_min)
    pick = np.sort(rng.choice(cand, min(n_gal, len(cand)), replace=False))
    m = meta1.iloc[c["rows"][pick]].reset_index(drop=True)
    z0 = np.zeros(len(m), int)
    psf = (data.psf_features(data.psf_raw(m, cfg), z0, z0.astype(bool), data.load_psf_stats(cfg))
           if data.n_cond(cfg) else None)
    vs = float(cfg["euclid"]["pixel_scale"])
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / vs
    g_ = lambda k, v: m[k].to_numpy(float) if k in m else np.full(len(m), v)  # noqa: E731
    rsig, pe1, pe2 = g_("psf_sigma_i", 0.7) / ac.RS, g_("psf_e1_i", 0.0), g_("psf_e2_i", 0.0)
    P = {}                                       # (galaxy, dim, delta) -> properties
    plates = {}
    for g, i in enumerate(pick):
        zt0 = (c["z_teacher_mu"][i] - mean) / std
        Z = [zt0] + [zt0 + dl * np.eye(d)[j] for j in range(d) for dl in DELTAS]
        Z = (mean + std * np.asarray(Z)).astype(np.float32)
        cond = None if psf is None else np.repeat(psf[g:g + 1], len(Z), 0).astype(np.float32)
        V = np.asarray(camp.decode(k1d, Z, camp.se))[..., 0].astype(np.float64)
        Rb = np.asarray(camp.decode(k2d, Z, camp.sr, cond)).astype(np.float64)
        te, tr = c["pos_t_e"][i], c["pos_t_r"][i]
        one_v, one_r = np.ones(V.shape[1:], bool), np.ones(Rb.shape[1:3], bool)
        sh = ac.shapes_at_many([(V[k], one_v, te, vpsf) for k in range(len(Z))] +
                               [(Rb[k][..., ac.IB], one_r, tr, float(rsig[g]), float(pe1[g]), float(pe2[g]))
                                for k in range(len(Z))])
        shv, shr = sh[:len(Z)], sh[len(Z):]
        shv = [{q: (v[q] if v[q] is not None else np.nan) for q in ("e1_rg", "e2_rg", "sigma")} for v in shv]
        shr = [{q: (v[q] if v[q] is not None else np.nan) for q in ("e1_rg", "e2_rg", "sigma")} for v in shr]
        mv0, mr0 = light_moments(V[0]), light_moments(Rb[0][..., ac.IB])
        ref_v, ref_r = (V[0], mv0["x"], mv0["y"]), (Rb[0], mr0["x"], mr0["y"], Rb[0])
        P[(g, -1, 0.0)] = props(V[0], Rb[0], None, None, shv[0], shr[0], ac.RS, vs)
        k = 1
        for j in range(d):
            for dl in DELTAS:
                P[(g, j, dl)] = props(V[k], Rb[k], ref_v, ref_r, shv[k], shr[k], ac.RS, vs)
                k += 1
        if g < n_plate:
            for j in plates_dims:
                idx = [1 + j * len(DELTAS) + q for q in range(len(DELTAS))]
                plates[(g, j)] = dict(vis=np.stack([V[idx[0]], V[idx[1]], V[idx[2]], V[0], V[idx[3]], V[idx[4]], V[idx[5]]]),
                                      rubin=np.stack([Rb[q][..., ac.IB] for q in (idx[0], idx[1], idx[2], 0, idx[3], idx[4], idx[5])]))
        note(f"perturbation: galaxy {g + 1}/{len(pick)}")
    return P, plates, len(pick), d


PROPS = ("e1_vis", "e2_vis", "abs_e_vis", "phi_vis", "e1_rubin", "e2_rubin", "abs_e_rubin", "phi_rubin", "x_vis",
         "y_vis", "x_rubin", "y_rubin", "offset_x_arcsec", "offset_y_arcsec", "size_vis", "size_rubin", "conc_vis",
         "conc_rubin", "flux_vis", "flux_rubin", "g_r", "r_i", "i_z", "residual_vis", "residual_rubin")


def sensitivities(P, n_gal, d):
    # |d property / d delta| by central difference at +-0.5 (relative for fluxes and sizes; angles wrapped), median
    # over galaxies; linearity: |p(+2) - p(-2)| / (4 |p(+0.5) - p(-0.5)|)
    sens = np.full((d, len(PROPS)), np.nan)
    lin = np.full((d, len(PROPS)), np.nan)
    for j in range(d):
        for q, pn in enumerate(PROPS):
            v, w = [], []
            for g in range(n_gal):
                base = P[(g, -1, 0.0)].get(pn, np.nan)
                a, b = P[(g, j, 0.5)].get(pn, np.nan), P[(g, j, -0.5)].get(pn, np.nan)
                A, B = P[(g, j, 2.0)].get(pn, np.nan), P[(g, j, -2.0)].get(pn, np.nan)
                if pn.startswith("residual"):
                    dv, dw = 0.5 * (a + b), 0.5 * (A + B) / 4      # already a distance from the reference
                elif pn.startswith("phi"):
                    dv = abs(((a - b) + 90) % 180 - 90)
                    dw = abs(((A - B) + 90) % 180 - 90) / 4
                else:
                    sc = abs(base) if pn.startswith(("flux", "size", "conc")) and abs(base) > 0 else 1.0
                    dv, dw = abs(a - b) / sc, abs(A - B) / (4 * sc)
                v.append(dv)
                w.append(dw)
            sens[j, q] = np.nanmedian(v)
            lin[j, q] = np.nanmedian(np.asarray(w) / np.maximum(np.asarray(v), 1e-12))
    vis_change = np.array([np.nanmedian([P[(g, j, 0.5)]["image_change_vis"] for g in range(n_gal)]) for j in range(d)])
    rub_change = np.array([np.nanmedian([P[(g, j, 0.5)]["image_change_rubin"] for g in range(n_gal)]) for j in range(d)])
    return sens, lin, vis_change, rub_change


def run(cfg, cache=None, out=None, n_gal=32, snr_min=80.0, focus=(4, 20), controls=(9, 12, 29), usetex=False, seed=0,
        split="test"):
    import audit_frugal as af
    from scipy.stats import spearmanr

    from dp2_cutouts.deblend import data, train
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    cache = Path(cache or base / "ab_eval_3000")
    outd = Path(out or base / "latent_traversal")
    (outd / "figures").mkdir(parents=True, exist_ok=True)
    keys = ("rows", "z_B", "z_teacher_mu", "pos_t_e", "pos_t_r", "vis_teacher", "vis_B_mean", "vis_raw", "vis_w_target",
            "vis_psf_px", "cal_vis_B_e1_rg", "cal_vis_B_e2_rg", "meta_snr_i", "meta_resolution_i",
            "meta_astrometric_west_arcsec", "meta_astrometric_north_arcsec")
    c1 = af.load(cache, "d1", split, keys)
    if c1 is None:
        raise SystemExit(f"no D1 {split} cache in {cache}")
    st1 = data.Store(cfg.dataset_dir("d1"), list(dict.fromkeys(list(data.psf_columns(cfg)) + ["snr_i"])), shared=True)
    fidx = [f - 1 for f in focus]
    cidx = [f - 1 for f in controls]
    P, plates, ng, d = perturbation(cfg, c1, st1.meta, n_gal, snr_min, rng, fidx + cidx)
    sens, lin, vch, rch = sensitivities(P, ng, d)
    res = dict(n_galaxies=ng, snr_min=snr_min, deltas=DELTAS, properties=PROPS, dims_numbered_from=1,
               sensitivity={str(j + 1): dict(zip(PROPS, map(float, sens[j]))) for j in range(d)},
               linearity={str(j + 1): dict(zip(PROPS, map(float, lin[j]))) for j in range(d)},
               image_change_vis={str(j + 1): float(vch[j]) for j in range(d)},
               image_change_rubin={str(j + 1): float(rch[j]) for j in range(d)},
               rubin_visibility={str(j + 1): float(rch[j] / max(vch[j], 1e-12)) for j in range(d)})
    note("perturbation sensitivities done")
    # statistical associations across the cached galaxies
    st = json.loads((train.run_dir(cfg, "B") / "latent_stats.json").read_text())
    mean, std = np.asarray(st["mean"]), np.asarray(st["std"])
    stat = {}
    for dset in ("d1", "d2"):
        c = c1 if dset == "d1" else af.load(cache, "d2", split, keys)
        if c is None:
            continue
        mu = (c["z_teacher_mu"] - mean) / std
        dz = np.abs(mu - (c["z_B"].astype(np.float64).mean(1) - mean) / std)
        cat = dict(snr=np.log10(np.clip(c["meta_snr_i"].astype(float), 1e-3, None)),
                   resolution=c.get("meta_resolution_i", np.full(len(mu), np.nan)).astype(float))
        if "meta_astrometric_west_arcsec" in c:
            cat["astrometric_offset"] = np.hypot(c["meta_astrometric_west_arcsec"], c["meta_astrometric_north_arcsec"])
        # physical errors of B's VIS mean image relative to the teacher's VIS decoding (both model images)
        n = len(mu)
        mt = [light_moments(c["vis_teacher"][i]) for i in range(n)]
        mb = [light_moments(c["vis_B_mean"][i]) for i in range(n)]
        vpsf = float(c["vis_psf_px"])
        one = np.ones(c["vis_teacher"].shape[1:], bool)
        sh = ac.shapes_at_many([(c["vis_teacher"][i].astype(np.float64), one, c["pos_t_e"][i], vpsf) for i in range(n)] +
                               [(c["vis_raw"][i].astype(np.float64), c["vis_w_target"][i] > 0, c["pos_t_e"][i], vpsf)
                                for i in range(n)])
        et = np.array([[s["e1_rg"] or np.nan, s["e2_rg"] or np.nan] for s in sh[:n]], float)
        eu = np.array([[s["e1_rg"] or np.nan, s["e2_rg"] or np.nan] for s in sh[n:]], float)
        cal = [np.where(np.abs(c[f"cal_vis_B_{q}"]) < 1, c[f"cal_vis_B_{q}"], np.nan) for q in ("e1_rg", "e2_rg")]
        with np.errstate(all="ignore"):
            eb = np.stack([np.nanmean(cal[0], 1), np.nanmean(cal[1], 1)], 1)
        phys = dict(de_vs_teacher=np.hypot(*(eb - et).T), de_vs_euclid=np.hypot(*(eb - eu).T),
                    centroid=np.array([np.hypot(b["x"] - t["x"], b["y"] - t["y"]) for b, t in zip(mb, mt)]),
                    size=np.array([abs(b["r80"] / max(t["r80"], 1e-6) - 1) for b, t in zip(mb, mt)]),
                    flux=np.array([abs(b["flux"] / max(t["flux"], 1e-30) - 1) for b, t in zip(mb, mt)]))
        s = dict(n=int(n), latent_error_share={str(j + 1): float((dz[:, j] ** 2).sum() / (dz ** 2).sum()) for j in range(d)},
                 mu_vs_catalogue={}, latent_error_vs_physical_error={})
        for j in range(d):
            s["mu_vs_catalogue"][str(j + 1)] = {k: float(spearmanr(mu[:, j], v, nan_policy="omit")[0]) for k, v in cat.items()}
            s["latent_error_vs_physical_error"][str(j + 1)] = {
                k: float(spearmanr(dz[:, j], v, nan_policy="omit")[0]) for k, v in phys.items()}
        stat[dset] = s
        note(f"statistical associations: {dset}")
    res["statistical"] = stat
    (outd / "latent_traversal.json").write_text(json.dumps(res, indent=1, default=float))
    try:
        figures(ac.style(usetex), res, sens, plates, fidx, cidx, d, outd / "figures")
    except Exception as ex:                          # noqa: BLE001
        note(f"figures failed: {ex!r}")
    print_res(res, fidx, cidx)
    note(f"written to {outd}")
    return res


def figures(plt, res, sens, plates, fidx, cidx, d, figs):
    # heatmap: each property column scaled by its median over the dimensions
    S = sens / np.maximum(np.nanmedian(sens, 0, keepdims=True), 1e-12)
    fig, ax = plt.subplots(figsize=(12, 9), constrained_layout=True)
    im = ax.imshow(np.log10(np.clip(S, 1e-2, None)), cmap="viridis", aspect="auto", vmin=-1, vmax=1)
    ax.set_yticks(range(d), [f"{j + 1}{' *' if j in fidx else (' c' if j in cidx else '')}" for j in range(d)], fontsize=7)
    ax.set_xticks(range(len(PROPS)), PROPS, rotation=70, fontsize=7)
    ax.set_ylabel("latent dimension (from 1; * focus, c control)")
    fig.colorbar(im, ax=ax, label="log10 sensitivity / median over dimensions")
    fig.savefig(figs / "latent_sensitivity_heatmap.png", dpi=200)
    fig.savefig(figs / "latent_sensitivity_heatmap.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    x = np.arange(d)
    ax.bar(x - 0.2, [res["image_change_vis"][str(j + 1)] for j in x], 0.4, label="VIS (K1)")
    ax.bar(x + 0.2, [res["image_change_rubin"][str(j + 1)] for j in x], 0.4, label="Rubin (K2)")
    ax.set_xticks(x, [str(j + 1) for j in x], fontsize=7)
    ax.set_ylabel("relative image change at $\\pm 0.5$")
    ax.legend(fontsize=7)
    fig.savefig(figs / "latent_image_change.png", dpi=200)
    fig.savefig(figs / "latent_image_change.pdf")
    plt.close(fig)
    labels = [f"{dl:+g}" for dl in (-2, -1, -0.5)] + ["0"] + [f"{dl:+g}" for dl in (0.5, 1, 2)]
    for j in fidx + cidx:
        keys = sorted(g for g, jj in plates if jj == j)
        if not keys:
            continue
        fig, axs = plt.subplots(2 * len(keys), 7, figsize=(10, 3.0 * len(keys)), constrained_layout=True, squeeze=False)
        for r, g in enumerate(keys):
            for side, rr in (("vis", 2 * r), ("rubin", 2 * r + 1)):
                stack = plates[(g, j)][side]
                vmax = np.percentile(stack, 99.5)
                for q in range(7):
                    axs[rr, q].imshow(np.arcsinh(stack[q] / max(vmax / 20, 1e-30)), cmap="gray", origin="lower")
                    axs[rr, q].set_xticks([])
                    axs[rr, q].set_yticks([])
                    if rr == 0:
                        axs[rr, q].set_title(labels[q], fontsize=8)
                axs[rr, 0].set_ylabel(f"gal {g + 1} {side}", fontsize=7)
        fig.suptitle(f"latent dimension {j + 1}: traversal (standardised units)", fontsize=9)
        fig.savefig(figs / f"latent_traversal_dim{j + 1}.png", dpi=150)
        fig.savefig(figs / f"latent_traversal_dim{j + 1}.pdf")
        plt.close(fig)


def print_res(res, fidx, cidx):
    S = res["sensitivity"]
    show = ("e1_vis", "e2_vis", "abs_e_vis", "phi_vis", "abs_e_rubin", "x_vis", "y_vis", "offset_x_arcsec",
            "offset_y_arcsec", "size_vis", "conc_vis", "flux_vis", "flux_rubin", "g_r", "r_i", "residual_vis",
            "residual_rubin")
    print(f"\n========== perturbation sensitivities ({res['n_galaxies']} D1 galaxies at S/N_i >= {res['snr_min']:g}; "
          f"|d / d delta| at +-0.5, median; fluxes, sizes, concentrations relative; angles in deg) ==========")
    print("  dim  " + " ".join(f"{p[:10]:>10s}" for p in show) + "  |  VIS chg  Rubin chg  Rubin/VIS")
    med = {p: np.nanmedian([S[k][p] for k in S]) for p in show}
    for k in S:
        j = int(k) - 1
        tag = "*" if j in fidx else ("c" if j in cidx else " ")
        print(f"  {k:>3s}{tag} " + " ".join(f"{S[k][p]:10.4f}" for p in show) +
              f"  |  {res['image_change_vis'][k]:.4f}  {res['image_change_rubin'][k]:.4f}  {res['rubin_visibility'][k]:.2f}")
    print("  median " + " ".join(f"{med[p]:10.4f}" for p in show))
    for dset, s in res.get("statistical", {}).items():
        print(f"\n========== statistical ({dset}, n {s['n']}): share of B's squared latent error, Spearman of mu with the "
              f"catalogue and of |dz| with B's physical errors ==========")
        for j in sorted(set(fidx + cidx)):
            k = str(j + 1)
            print(f"  dim {k:>2s}{'*' if j in fidx else 'c'}: error share {s['latent_error_share'][k]:.3f}; mu vs "
                  + ", ".join(f"{a} {b:+.2f}" for a, b in s["mu_vs_catalogue"][k].items()) + "; |dz| vs "
                  + ", ".join(f"{a} {b:+.2f}" for a, b in s["latent_error_vs_physical_error"][k].items()))
        top = sorted(s["latent_error_share"].items(), key=lambda kv: -kv[1])[:6]
        print("  largest error shares: " + ", ".join(f"dim {k} {v:.3f}" for k, v in top))


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--n-gal", type=int, default=32)
    ap.add_argument("--snr-min", type=float, default=80.0)
    ap.add_argument("--focus", type=int, nargs="+", default=[4, 20])
    ap.add_argument("--controls", type=int, nargs="+", default=[9, 12, 29])
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.cache, a.out, a.n_gal, a.snr_min, tuple(a.focus), tuple(a.controls), a.usetex)


if __name__ == "__main__":
    main()
