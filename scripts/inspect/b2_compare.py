# b2_compare.py
# Anna Preto
# AstroDeep Project
# B2 against B (2026-11-30, Anna), on the same galaxies: the ab_predict caches of B (ab_eval_3000: D2 val, D1 test)
# and of B2 (ab_predict --students B --set deblend.runs.B=dbl3_b2, same splits, sizes and seed: the same rows). The
# probabilistic deblender itself is judged (its CFM draws and their mean images), not the auxiliary head:
#   shapes        REGAUSS e1 / e2 against the Euclid VIS reference: the mean of the single-draw shapes (VIS and Rubin
#                 decodings) and the mean images; R2, rho2, RMSE, m, c, all and by S/N_i; paired B2 - B (95 %)
#   alignment     D2: cos 2 (phi - theta) and e_parallel with the central-companion axis (draws and mean images)
#   distributions energy score of the latent draws against K1 posterior draws (standardised as audit_frugal);
#                 coverage of the Euclid e by the 16 VIS draw shapes (68 / 95 %)
#   photometry    i-band aperture flux of the Rubin mean image against the reference (D1: the true isolated stamp;
#                 D2: K1 -> K2, an indirect reference); residuals: D1 chi2 per pixel against the truth, D2 leftover
#                 significance of the blend minus the model at the central
# Outputs <out>/b2_compare.json and a printed summary. CPU (REGAUSS on the cached images).
# --student A (2026-12-01): A2 against A, the caches' A keys (z_A, vis_A_mean, ...); the outputs keep the labels B
# (reference: the --b cache) and B2 (variant: the --b2 cache), named in the JSON (labels).
# Usage: python scripts/inspect/b2_compare.py <ML config> [--b DIR] [--b2 DIR] [--out DIR] [--student A|B]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import central_shapes as cs  # noqa: E402

T0 = time.time()
R = "B"
AP = 6.0


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def nanmean(a, axis=None):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


def boot_mean(v, rng, n_boot=500):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return dict(mean=np.nan, ci=[np.nan, np.nan], n=int(len(v)))
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return dict(mean=float(v.mean()), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], n=int(len(v)))


KEYS = ("rows", "pos_t_r", "pos_p_r", "pos_t_e", "rubin_obs", "rubin_w", "rubin_teacher", f"rubin_{R}_mean",
        "vis_raw", "vis_w_target", f"vis_{R}_mean", "vis_psf_px", f"z_{R}", "z_teacher_mu", "z_teacher_lv",
        "meta_snr_i", "meta_psf_sigma_i", "meta_psf_e1_i", "meta_psf_e2_i") + \
    tuple(f"cal_{s}_{R}_{q}" for s in ("vis", "rubin") for q in ("e1_rg", "e2_rg"))


def shapes(c, path):
    # Euclid reference and the two mean images, REGAUSS (saved by rows)
    names = ("euclid", "vis_mean", "rubin_mean")
    if path.exists():
        z = np.load(path)
        if np.array_equal(z["rows"], c["rows"]):
            return {k: (z[f"{k}__e1"], z[f"{k}__e2"]) for k in names}
    N = len(c["rows"])
    vpsf = float(c["vis_psf_px"])
    n_e = c["vis_raw"].shape[1]
    sig = c["meta_psf_sigma_i"] / ac.RS
    items = []
    for i in range(N):
        te, tr = c["pos_t_e"][i], c["pos_t_r"][i]
        items += [(c["vis_raw"][i].astype(np.float64), c["vis_w_target"][i] > 0, te, vpsf),
                  (c[f"vis_{R}_mean"][i].astype(np.float64), np.ones((n_e, n_e), bool), te, vpsf),
                  (c[f"rubin_{R}_mean"][i].astype(np.float64), np.ones(c["rubin_obs"].shape[1:], bool), tr,
                   float(sig[i]), float(c["meta_psf_e1_i"][i]), float(c["meta_psf_e2_i"][i]))]
    res = ac.shapes_at_many(items)
    out = {}
    for j, k in enumerate(names):
        e1 = np.array([r["e1_rg"] if r["e1_rg"] is not None else np.nan for r in res[j::3]], float)
        e2 = np.array([r["e2_rg"] if r["e2_rg"] is not None else np.nan for r in res[j::3]], float)
        bad = ~(np.hypot(e1, e2) < 1)
        out[k] = (np.where(bad, np.nan, e1), np.where(bad, np.nan, e2))
    np.savez_compressed(path, rows=c["rows"], **{f"{k}__{q}": v[j] for k, v in out.items() for j, q in
                                                 enumerate(("e1", "e2"))})
    return out


def draws(c, side):
    e1, e2 = c[f"cal_{side}_{R}_e1_rg"].astype(float), c[f"cal_{side}_{R}_e2_rg"].astype(float)
    bad = ~(np.hypot(e1, e2) < 1)
    return np.where(bad, np.nan, e1), np.where(bad, np.nan, e2)


def latent_es(c, rng, M=8):
    import audit_frugal as af
    mu, lv = c["z_teacher_mu"].astype(np.float64), c["z_teacher_lv"].astype(np.float64)
    scale = np.sqrt(mu.var(0) + np.exp(lv).mean(0))
    Y = (mu[:, None] + np.exp(0.5 * lv)[:, None] * rng.standard_normal((len(mu), M, mu.shape[1]))) / scale
    fit, spread = af.es_parts(c[f"z_{R}"].astype(np.float64) / scale, Y)
    return fit - spread, spread, scale


def coverage(d1, d2, ref):
    out = {}
    for j, q in enumerate(("e1", "e2")):
        dd, x = (d1, d2)[j], ref[j]
        ok = np.isfinite(x) & (np.isfinite(dd).sum(1) >= 8)
        lo68, hi68 = np.nanpercentile(dd, [16, 84], axis=1)
        lo95, hi95 = np.nanpercentile(dd, [2.5, 97.5], axis=1)
        out[q] = dict(cov68=((x >= lo68) & (x <= hi68)).astype(float), cov95=((x >= lo95) & (x <= hi95)).astype(float),
                      ok=ok)
    return out


def aperture(imgs, xy, r=AP):
    n = imgs.shape[-1]
    yy, xx = np.indices((n, n))
    m = np.hypot(xx[None] - xy[:, 0, None, None], yy[None] - xy[:, 1, None, None]) <= r
    return (np.asarray(imgs, float) * m).sum((1, 2)), m


def per_model(c, S, dset):
    # per-galaxy quantities of one model on one set
    th = None
    if dset == "d2":
        dv = c["pos_p_r"] - c["pos_t_r"]
        th = np.arctan2(dv[:, 1], dv[:, 0])
    est = {"draws VIS": draws(c, "vis"), "draws Rubin": draws(c, "rubin"),
           "mean image VIS": S["vis_mean"], "mean image Rubin": S["rubin_mean"]}
    est = {k: (v[0] if v[0].ndim == 1 else nanmean(v[0], 1), v[1] if v[1].ndim == 1 else nanmean(v[1], 1))
           for k, v in est.items()}
    t_r = c["pos_t_r"]
    fm, _ = aperture(c[f"rubin_{R}_mean"], t_r)
    if dset == "d1":
        fref, _ = aperture(np.where(c["rubin_w"] > 0, c["rubin_obs"], 0.0), t_r)
        w = c["rubin_w"]
        resid = np.where(w > 0, (c["rubin_obs"] - c[f"rubin_{R}_mean"]) ** 2 * w, 0.0).sum((1, 2)) / \
            np.maximum((w > 0).sum((1, 2)), 1)
    else:
        fref, _ = aperture(c["rubin_teacher"], t_r)
        res = np.where(c["rubin_w"] > 0, c["rubin_obs"] - c[f"rubin_{R}_mean"], 0.0)
        s, m3 = aperture(res, t_r, 3.0)
        var = np.where(c["rubin_w"] > 0, 1.0 / np.maximum(c["rubin_w"], 1e-30), 0.0)
        resid = s / np.sqrt(np.maximum((var * m3).sum((1, 2)), 1e-30))      # leftover significance at the central
    with np.errstate(all="ignore"):
        dflux = fm / fref - 1.0
    return dict(est=est, theta=th, dflux=dflux, resid=resid)


def compare(cb, cb2, Sb, Sb2, ref, dset, rng, n_boot):
    snr = cb["meta_snr_i"].astype(float)
    A, B = per_model(cb, Sb, dset), per_model(cb2, Sb2, dset)
    out = dict(n=int(len(snr)), shapes={}, paired={}, alignment={}, distributions={}, photometry={})
    for k in A["est"]:
        for lab, P in (("B", A), ("B2", B)):
            out["shapes"].setdefault(k, {})[lab] = dict(
                all={q: cs.metrics(P["est"][k][j], ref[j]) for j, q in enumerate(("e1", "e2"))},
                snr_i=cs.binned(lambda s, P=P: {q: cs.metrics(P["est"][k][j][s], ref[j][s]) for j, q in
                                                enumerate(("e1", "e2"))}, snr, cs.SNR_EDGES))
        hi = snr >= 50
        out["paired"][k] = {q: dict(all=cs.paired(B["est"][k][j], A["est"][k][j], ref[j], n_boot, rng),
                                    snr50=cs.paired(B["est"][k][j][hi], A["est"][k][j][hi], ref[j][hi], n_boot, rng))
                            for j, q in enumerate(("e1", "e2"))}
        if dset == "d2":
            th = A["theta"]
            c2t, s2t = np.cos(2 * th), np.sin(2 * th)
            sep = np.hypot(*(cb["pos_p_r"] - cb["pos_t_r"]).T) * ac.RS
            al = {}
            for lab, P in (("B", A), ("B2", B)):
                e1, e2 = P["est"][k]
                epar = e1 * c2t + e2 * s2t
                with np.errstate(all="ignore"):
                    cos2 = np.where(np.hypot(e1, e2) > 0, epar / np.hypot(e1, e2), np.nan)
                al[lab] = dict(cos2=cos2, epar=epar)
            out["alignment"][k] = {s: dict(B=boot_mean(al["B"]["cos2"][m], rng, n_boot),
                                           B2=boot_mean(al["B2"]["cos2"][m], rng, n_boot),
                                           d_cos2=boot_mean((al["B2"]["cos2"] - al["B"]["cos2"])[m], rng, n_boot),
                                           d_epar=boot_mean((al["B2"]["epar"] - al["B"]["epar"])[m], rng, n_boot))
                                   for s, m in (("all", np.ones(len(sep), bool)), ("sep<1\"", sep < 1.0))}
    esA, spA, _ = latent_es(cb, np.random.default_rng(1))
    esB, spB, _ = latent_es(cb2, np.random.default_rng(1))
    out["distributions"]["energy_score_latent"] = dict(B=boot_mean(esA, rng, n_boot), B2=boot_mean(esB, rng, n_boot),
                                                       d=boot_mean(esB - esA, rng, n_boot),
                                                       spread_B=float(np.mean(spA)), spread_B2=float(np.mean(spB)))
    for lab, c in (("B", cb), ("B2", cb2)):
        d1, d2 = draws(c, "vis")
        cv = coverage(d1, d2, ref)
        out["distributions"].setdefault("coverage_vis_draws", {})[lab] = {
            q: dict(cov68=float(np.mean(v["cov68"][v["ok"]])), cov95=float(np.mean(v["cov95"][v["ok"]])),
                    n=int(v["ok"].sum())) for q, v in cv.items()}
    for lab, P in (("B", A), ("B2", B)):
        f = P["dflux"]
        out["photometry"][lab] = dict(flux_bias_median=float(np.nanmedian(f)),
                                      flux_scatter_nmad=float(1.4826 * np.nanmedian(np.abs(f - np.nanmedian(f)))),
                                      residual=("chi2 per pixel vs truth" if dset == "d1" else
                                                "leftover significance at the central (blend - model)"),
                                      residual_median=float(np.nanmedian(P["resid"])),
                                      residual_mean=float(nanmean(P["resid"])))
    out["photometry"]["d_flux_bias"] = boot_mean(B["dflux"] - A["dflux"], rng, n_boot)
    out["photometry"]["d_residual"] = boot_mean(B["resid"] - A["resid"], rng, n_boot)
    return out


def run(cfg, b=None, b2=None, out=None, n_boot=300, seed=0, d2_split="val", d1_split="test", student="B"):
    global R, KEYS
    if student != R:
        KEYS = tuple(k.replace(f"_{R}", f"_{student}") for k in KEYS)
        R = student
    import audit_frugal as af
    from dp2_cutouts.deblend import data
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    b, b2 = Path(b or base / "ab_eval_3000"), Path(b2 or base / "ab_eval_b2")
    outd = Path(out or base / "b2_compare")
    outd.mkdir(parents=True, exist_ok=True)
    res = dict(b=str(b), b2=str(b2), student=R, labels=dict(B=f"reference ({b.name}, student {R})",
                                                           B2=f"variant ({b2.name}, student {R})"),
               note="the probabilistic deblender (its draws, mean images), not an auxiliary head")
    for dset, sp in (("d2", d2_split), ("d1", d1_split)):
        cb, cb2 = af.load(b, dset, sp, KEYS), af.load(b2, dset, sp, KEYS)
        if cb is None or cb2 is None:
            res[f"{dset}_{sp}"] = dict(missing="cache of B or B2")
            continue
        common, ia, ib = np.intersect1d(cb["rows"], cb2["rows"], return_indices=True)
        cb = {k: (v[ia] if np.ndim(v) and len(v) == len(cb["rows"]) else v) for k, v in cb.items() if k != "_files"}
        cb2 = {k: (v[ib] if np.ndim(v) and len(v) == len(cb2["rows"]) else v) for k, v in cb2.items() if k != "_files"}
        Sb = shapes(cb, outd / f"shapes_B_{dset}_{sp}.npz")
        Sb2 = shapes(cb2, outd / f"shapes_B2_{dset}_{sp}.npz")
        note(f"{dset} {sp}: {len(common)} common galaxies, shapes ready")
        res[f"{dset}_{sp}"] = compare(cb, cb2, Sb, Sb2, Sb["euclid"], dset, rng, n_boot)
        (outd / "b2_compare.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    note(f"written to {outd}")
    return res


def _ci(o, fm="{:+.3f}"):
    if not o:
        return "-"
    m = o.get("mean", o.get("value", np.nan))
    if m is None or not np.isfinite(m):
        return "-"
    return (fm + " [" + fm + "," + fm + "]").format(m, *o["ci"])


def print_res(res):
    for key, r in res.items():
        if not isinstance(r, dict) or "shapes" not in r:
            continue
        print(f"\n========== {key}: B2 vs B on {r['n']} galaxies ==========")
        for k, v in r["shapes"].items():
            for lab in ("B", "B2"):
                a, b = v[lab]["all"]["e1"], v[lab]["all"]["e2"]
                hi = v[lab]["snr_i"]
                print(f"  {k:16s} {lab:3s} R2 {a.get('R2', np.nan):+.3f}/{b.get('R2', np.nan):+.3f} rho2 "
                      f"{a.get('rho2', np.nan):.3f}/{b.get('rho2', np.nan):.3f} m {a.get('m', np.nan):+.3f}/"
                      f"{b.get('m', np.nan):+.3f} c {a.get('c', np.nan):+.4f}/{b.get('c', np.nan):+.4f} | m by S/N "
                      + " ".join(f"{k2}:{x['e1'].get('m', np.nan):+.2f}/{x['e2'].get('m', np.nan):+.2f}" for k2, x in hi.items()))
            p = r["paired"][k]
            print(f"  {'':16s} B2-B dR2 e1 {_ci(p['e1']['all']['R2'] if p['e1']['all'] else None)} "
                  f"e2 {_ci(p['e2']['all']['R2'] if p['e2']['all'] else None)} | S/N>=50 e1 "
                  f"{_ci(p['e1']['snr50']['R2'] if p['e1']['snr50'] else None)} e2 "
                  f"{_ci(p['e2']['snr50']['R2'] if p['e2']['snr50'] else None)}")
        for k, v in r.get("alignment", {}).items():
            print(f"  alignment {k:16s} " + " | ".join(f"{s}: B {_ci(x['B'])} B2 {_ci(x['B2'])} d {_ci(x['d_cos2'])}"
                                                      for s, x in v.items()))
        d = r["distributions"]
        es = d["energy_score_latent"]
        print(f"  latent energy score B {_ci(es['B'])} B2 {_ci(es['B2'])} d {_ci(es['d'])} (spread {es['spread_B']:.3f} -> "
              f"{es['spread_B2']:.3f})")
        print(f"  coverage of Euclid by the VIS draws: {d['coverage_vis_draws']}")
        ph = r["photometry"]
        print(f"  photometry: B {ph['B']} | B2 {ph['B2']} | d flux bias {_ci(ph['d_flux_bias'])} d residual {_ci(ph['d_residual'])}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--b")
    ap.add_argument("--b2")
    ap.add_argument("--out")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--d2-split", default="val")
    ap.add_argument("--d1-split", default="test")
    ap.add_argument("--student", default="B", choices=["A", "B"])
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.b, a.b2, a.out, a.n_boot, 0, a.d2_split, a.d1_split, a.student)


if __name__ == "__main__":
    main()
