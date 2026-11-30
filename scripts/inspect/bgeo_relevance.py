# bgeo_relevance.py
# Anna Preto
# AstroDeep Project
# Two light complements to bgeo_diag.py (2026-12-01, Anna), from its saved matrices (bgeo_matrices.npz: no Jacobian
# recomputed) and the existing caches. No training.
#   Test 1  physical sensitivity of the metric: for n_pert galaxies of the matrix sample (half D1, half D2), latent
#           perturbations of the same norm eps (B's standardised space) along the 5 leading eigenvectors of the
#           galaxy's own G_i and along 5 random unit directions, decoded by K1 (VIS); central differences of e1 / e2,
#           size (adaptive-moment sigma), centroid and flux (relative), REGAUSS at the target. Does the metric favour
#           the morphology (ellipticity) over size, centroid or flux?
#   Test 2  relevance for B's current errors: on the D2 test cache of ab_predict (B's 32 draws, the teacher mean; other
#           galaxies than the matrices'), dz = mean(z_B) - mu_K1 in B's standardised space; dz.dz (Euclidean),
#           dz^T G_global dz (B-Geo), dz^T G_k dz (B-Geo conditional, k = the galaxy's bin, bins and bin means from
#           the matrix sample); Spearman and partial Spearman (log S/N_i, separation) with the squared ellipticity
#           error |e_B - e_Euclid|^2 (B: mean of the VIS draw shapes) and the absolute error projected on the
#           companion axis |de_par|; paired bootstrap of the differences. Groupings observable from Rubin (S/N_i,
#           size / PSF) and Euclid oracles (VIS |e|, flux ratio, orientation; separation: partly) kept apart.
# Outputs <out>/bgeo_relevance.json and a printed summary.
# Usage: python scripts/inspect/bgeo_relevance.py <ML config> [--matrices PATH] [--cache DIR] [--n-pert 64] [--eps 0.3]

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
OBSERVABLE = dict(snr_i="Rubin", size_psf="Rubin", separation="partly (oracle position for unrecognized blends)",
                  vis_abs_e="Euclid oracle", flux_ratio="Euclid oracle", orientation="Euclid oracle")


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def eig_desc(G):
    w, V = np.linalg.eigh((G + G.T) / 2)
    return w[::-1], V[:, ::-1]


# ----------------------------------------------------------------------------- Test 1
def sensitivity(cfg, z, n_pert, eps, rng, batch=64):
    import bgeo_diag as bg
    from dp2_cutouts.deblend import evaluate
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    camp = evaluate.Campaign(cfg, students=False)
    k1e, k1d = camp.parts["k1"]
    mean, std = z["latent_mean"], z["latent_std"]
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / float(cfg["euclid"]["pixel_scale"])
    d = len(mean)
    k = min(5, d)
    recs = []
    for dset in ("d1", "d2"):
        n = min(n_pert // 2, len(z[f"{dset}_rows"]))
        pick = np.sort(rng.choice(len(z[f"{dset}_rows"]), n, replace=False))
        rows = z[f"{dset}_rows"][pick]
        e_in, _, _, _, _ = bg.teacher_inputs(cfg, dset, rows)
        mu = np.asarray(camp.post(k1e, e_in)[0], np.float64)
        G = z[f"{dset}_G"][pick].astype(np.float64)
        for i in range(n):
            _, V = eig_desc(G[i])
            R = rng.standard_normal((k, d))
            R /= np.linalg.norm(R, axis=1, keepdims=True)
            dirs = np.concatenate([V[:, :k].T, R])                    # 2k unit directions
            zt0 = (mu[i] - mean) / std
            Z = np.concatenate([zt0[None], zt0 + eps * dirs, zt0 - eps * dirs])
            recs.append(dict(dset=dset, Z=mean + std * Z))
    allz = np.concatenate([r["Z"] for r in recs]).astype(np.float32)
    imgs = np.concatenate([np.asarray(camp.decode(k1d, allz[s:s + batch], camp.se))[..., 0]
                           for s in range(0, len(allz), batch)])
    n_e = imgs.shape[1]
    te = np.array([(n_e - 1) / 2.0 - 0.5] * 2)
    one = np.ones((n_e, n_e), bool)
    sh = ac.shapes_at_many([(im.astype(np.float64), one, te, vpsf) for im in imgs])
    q = {kk: np.array([s[kk] if s[kk] is not None else np.nan for s in sh], float) for kk in ("e1_rg", "e2_rg", "sigma",
                                                                                         "x", "y")}
    flux = imgs.reshape(len(imgs), -1).astype(np.float64).sum(1)
    per = 1 + 4 * k
    out = {f"{t}_{m}": [] for t in ("eigen", "random") for m in ("de", "dsize", "dcentroid", "dflux")}
    out["eigen_by_rank_de"] = [[] for _ in range(k)]
    for j in range(len(recs)):
        b = j * per
        s0, f0 = q["sigma"][b], flux[b]
        for t, off in (("eigen", 0), ("random", k)):
            for r in range(k):
                p, m = b + 1 + off + r, b + 1 + 2 * k + off + r
                de = 0.5 * np.hypot(q["e1_rg"][p] - q["e1_rg"][m], q["e2_rg"][p] - q["e2_rg"][m])
                out[f"{t}_de"].append(de)
                out[f"{t}_dsize"].append(0.5 * abs(q["sigma"][p] - q["sigma"][m]) / s0 if s0 > 0 else np.nan)
                out[f"{t}_dcentroid"].append(0.5 * np.hypot(q["x"][p] - q["x"][m], q["y"][p] - q["y"][m]))
                out[f"{t}_dflux"].append(0.5 * abs(flux[p] - flux[m]) / f0 if f0 > 0 else np.nan)
                if t == "eigen":
                    out["eigen_by_rank_de"][r].append(de)
    res = dict(n_galaxies=len(recs), eps=eps, directions=k)
    for m in ("de", "dsize", "dcentroid", "dflux"):
        a, b = np.asarray(out[f"eigen_{m}"], float), np.asarray(out[f"random_{m}"], float)
        bs = []
        for _ in range(500):
            i = rng.integers(0, len(a), len(a))
            bs.append(np.nanmedian(a[i]) / max(np.nanmedian(b[i]), 1e-12))
        res[m] = dict(eigen_median=float(np.nanmedian(a)), random_median=float(np.nanmedian(b)),
                      ratio=float(np.nanmedian(a) / max(np.nanmedian(b), 1e-12)),
                      ratio_ci=[float(x) for x in np.nanpercentile(bs, [2.5, 97.5])])
    res["eigen_by_rank_de_median"] = [float(np.nanmedian(v)) for v in out["eigen_by_rank_de"]]
    # what each kind of direction mostly changes: share of the ellipticity change among the four (each normalised by
    # its median over all the perturbations)
    norm = {m: np.nanmedian(np.r_[out[f"eigen_{m}"], out[f"random_{m}"]]) for m in ("de", "dsize", "dcentroid", "dflux")}
    for t in ("eigen", "random"):
        M = np.stack([np.asarray(out[f"{t}_{m}"], float) / max(norm[m], 1e-12) for m in norm], 1)
        res[f"{t}_share_ellipticity"] = float(np.nanmedian(M[:, 0] / np.nansum(M, 1)))
    return res


# ----------------------------------------------------------------------------- Test 2
def relevance(cfg, z, cache, split, rng, n_boot=300):
    import alignment_origin as ao
    import audit_frugal as af
    import bgeo_diag as bg
    keys = ("rows", "z_B", "z_teacher_mu", "pos_t_r", "pos_p_r", "pos_t_e", "sep_arcsec", "vis_raw", "vis_w_target",
            "vis_psf_px", "cal_vis_B_e1_rg", "cal_vis_B_e2_rg", "meta_snr_i", "meta_resolution_i",
            "meta_euclid_vis_mag", "meta_partner_vis_mag")
    c = af.load(cache, "d2", split, keys)
    if c is None:
        return dict(missing=f"no D2 {split} cache in {cache}")
    # the Euclid reference: the audit's shapes when they are for these rows, else measured here
    p = Path(cache).parent / "audit_frugal" / f"shapes_d2_{split}.npz"
    if p.exists() and np.array_equal(np.load(p)["rows"], c["rows"]):
        zz = np.load(p)
        eu = np.stack([zz["euclid__e1_rg"], zz["euclid__e2_rg"]], 1)
    else:
        vpsf = float(c["vis_psf_px"])
        sh = ac.shapes_at_many([(c["vis_raw"][i].astype(np.float64), c["vis_w_target"][i] > 0, c["pos_t_e"][i], vpsf)
                                for i in range(len(c["rows"]))])
        eu = np.array([[s["e1_rg"] if s["e1_rg"] is not None else np.nan,
                        s["e2_rg"] if s["e2_rg"] is not None else np.nan] for s in sh], float)
    eu[~(np.hypot(eu[:, 0], eu[:, 1]) < 1)] = np.nan
    mean, std = z["latent_mean"], z["latent_std"]
    dz = (c["z_B"].astype(np.float64).mean(1) - c["z_teacher_mu"].astype(np.float64)) / std
    cal = [np.where(np.abs(c[f"cal_vis_B_{q}"]) < 1, c[f"cal_vis_B_{q}"], np.nan) for q in ("e1_rg", "e2_rg")]
    with np.errstate(all="ignore"):
        eb = np.stack([np.nanmean(cal[0], 1), np.nanmean(cal[1], 1)], 1)
    de = eb - eu
    dv = c["pos_p_r"] - c["pos_t_r"]
    th = np.arctan2(dv[:, 1], dv[:, 0])
    targets = dict(sq_e_error=(de ** 2).sum(1), abs_e_par_error=np.abs(de[:, 0] * np.cos(2 * th) + de[:, 1] * np.sin(2 * th)))
    # matrices: the pooled sample (D1 + D2) and its quantities, for the global and the Rubin-observable groupings;
    # D2's for the D2-only ones
    G1, G2 = z["d1_G"].astype(np.float64), z["d2_G"].astype(np.float64)
    Gall = np.concatenate([G1, G2])
    Gglob = Gall.mean(0)
    e_m = {d: np.hypot(z[f"{d}_vis_e1"], z[f"{d}_vis_e2"]) for d in ("d1", "d2")}
    build = dict(snr_i=(Gall, np.log10(np.clip(np.r_[z["d1_snr_i"], z["d2_snr_i"]], 1e-3, None))),
                 size_psf=(Gall, np.r_[z["d1_resolution_i"], z["d2_resolution_i"]]),
                 vis_abs_e=(Gall, np.r_[np.where(e_m["d1"] < 1, e_m["d1"], np.nan), np.where(e_m["d2"] < 1, e_m["d2"], np.nan)]),
                 separation=(G2, z["d2_sep"]), flux_ratio=(G2, z["d2_flux_ratio"]))
    phi = 0.5 * np.arctan2(z["d2_vis_e2"], z["d2_vis_e1"])
    build["orientation"] = (G2, np.where(e_m["d2"] >= 0.1, np.degrees(np.abs((phi - z["d2_axis"] + np.pi / 2) % np.pi
                                                                            - np.pi / 2)), np.nan))
    e_t = np.hypot(eu[:, 0], eu[:, 1])
    phi_t = 0.5 * np.arctan2(eu[:, 1], eu[:, 0])
    evalv = dict(snr_i=np.log10(np.clip(c["meta_snr_i"].astype(float), 1e-3, None)),
                 size_psf=c.get("meta_resolution_i", np.full(len(dz), np.nan)).astype(float),
                 vis_abs_e=e_t, separation=c["sep_arcsec"].astype(float),
                 flux_ratio=10 ** (-0.4 * (c["meta_partner_vis_mag"] - c["meta_euclid_vis_mag"])),
                 orientation=np.where(e_t >= 0.1, np.degrees(np.abs((phi_t - th + np.pi / 2) % np.pi - np.pi / 2)), np.nan))
    errs = dict(euclidean=(dz ** 2).sum(1), bgeo_global=np.einsum("ni,ij,nj->n", dz, Gglob, dz))
    for name, (G, v) in build.items():
        nb = 2 if name == "orientation" else 3
        lab, edges = bg.quantile_bins(v, nb)
        if (lab >= 0).sum() < 20 or not edges:
            continue
        means = {b: G[lab == b].mean(0) for b in np.unique(lab) if b >= 0}
        q = edges[1:-1]
        ve = evalv[name]
        le = np.where(np.isfinite(ve), np.digitize(ve, q), -1)
        e = np.full(len(dz), np.nan)
        for b, M in means.items():
            s = le == b
            e[s] = np.einsum("ni,ij,nj->n", dz[s], M, dz[s])
        errs[f"bgeo_cond_{name}"] = e
    Zc = np.stack([np.log10(np.clip(c["meta_snr_i"].astype(float), 1e-3, None)), c["sep_arcsec"].astype(float)], 1)
    out = dict(n=int(len(dz)), observability=OBSERVABLE, correlations={}, paired={})
    for tname, t in targets.items():
        out["correlations"][tname] = {
            k: dict(spearman=ao.boot_stat(ao.spearman, [v, t], rng, n_boot),
                    partial=ao.boot_stat(ao.partial_spearman, [v, t, Zc], rng, n_boot)) for k, v in errs.items()}

        def diff(a, b, t=t):
            return lambda x, y, tt, zc: ao.partial_spearman(x, tt, zc) - ao.partial_spearman(y, tt, zc)
        pr = {"bgeo_global - euclidean": ao.boot_stat(diff(0, 0), [errs["bgeo_global"], errs["euclidean"], t, Zc], rng,
                                                      n_boot)}
        for k in errs:
            if k.startswith("bgeo_cond_"):
                pr[f"{k} - bgeo_global"] = ao.boot_stat(diff(0, 0), [errs[k], errs["bgeo_global"], t, Zc], rng, n_boot)
        out["paired"][tname] = pr
    return out


def run(cfg, matrices=None, cache=None, out=None, n_pert=64, eps=0.3, split="test", seed=0, skip=()):
    from dp2_cutouts.deblend import data
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    matrices = Path(matrices or base / "bgeo" / "bgeo_matrices.npz")
    cache = Path(cache or base / "ab_eval_3000")
    outd = Path(out or base / "bgeo")
    outd.mkdir(parents=True, exist_ok=True)
    z = np.load(matrices)
    res = dict(matrices=str(matrices), cache=str(cache))
    if "1" not in skip:
        res["test1_sensitivity"] = sensitivity(cfg, z, n_pert, eps, rng)
        note("Test 1 done")
    if "2" not in skip:
        res["test2_relevance"] = relevance(cfg, z, cache, split, rng)
        note("Test 2 done")
    (outd / "bgeo_relevance.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    note(f"written to {outd / 'bgeo_relevance.json'}")
    return res


def _ci(o):
    if not o or not np.isfinite(o.get("value", np.nan)):
        return "-"
    return f"{o['value']:+.3f} [{o['ci'][0]:+.3f},{o['ci'][1]:+.3f}]"


def print_res(res):
    t = res.get("test1_sensitivity")
    if t:
        print(f"\n========== Test 1: changes of the decoded VIS galaxy for latent steps of norm {t['eps']} "
              f"({t['n_galaxies']} galaxies, {t['directions']} eigen + {t['directions']} random directions) ==========")
        for m, lab in (("de", "|de|"), ("dsize", "|dsigma| / sigma"), ("dcentroid", "|dcentroid| px"), ("dflux", "|dflux| / flux")):
            x = t[m]
            print(f"  {lab:18s} eigen {x['eigen_median']:.4f} random {x['random_median']:.4f} ratio {x['ratio']:.2f} "
                  f"[{x['ratio_ci'][0]:.2f},{x['ratio_ci'][1]:.2f}]")
        print(f"  |de| by eigen rank: {np.round(t['eigen_by_rank_de_median'], 4).tolist()}; share of the ellipticity "
              f"change: eigen {t['eigen_share_ellipticity']:.2f}, random {t['random_share_ellipticity']:.2f}")
    r = res.get("test2_relevance")
    if r and "correlations" in r:
        print(f"\n========== Test 2: latent error metrics vs B's ellipticity errors (n {r['n']}; Spearman, partial on "
              f"log S/N and separation) ==========")
        for tname, cc in r["correlations"].items():
            print(f"  {tname}:")
            for k, v in cc.items():
                tag = k.replace("bgeo_cond_", "")
                obs = r["observability"].get(tag, "")
                print(f"    {k:28s} rho {_ci(v['spearman'])} partial {_ci(v['partial'])}  {obs}")
            for k, v in r["paired"][tname].items():
                print(f"    paired partial-rho {k:40s} {_ci(v)}")
    elif r:
        print(f"\nTest 2: {r}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--matrices")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--n-pert", type=int, default=64)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--split", default="test")
    ap.add_argument("--skip", nargs="*", default=[])
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.matrices, a.cache, a.out, a.n_pert, a.eps, a.split, skip=tuple(a.skip))


if __name__ == "__main__":
    main()
