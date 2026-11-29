# fact_amortised.py
# Anna Preto
# AstroDeep Project
# Amortised reconstructions of the factorised amplitude / morphology Rubin VAE against flat8 + MLP (2026-11-29), on
# the 128 val galaxies at S/N_i >= 100 with full PSF models (true_psf_regauss.py, inputs.npz): D(mu) of each model
# (the factorised one at (mu_m, mu_a)), nothing optimised, no amortisation gap.
#   i band, REGAUSS with the full PSF models: R^2_id and rho^2 of e1, e2 against the observation; m, c of
#   e_rec = (1 + m) e_obs + c (bootstrap 95 %); paired differences factorised - flat8 + MLP;
#   per band: aperture flux (radius 6 px) ratio - 1, median and median |.|; HSM size ratio, centroid offset (i band);
#   per S/N_i group (100-200, >= 200, all). Printed table and json; CPU is enough (2 x 128 galaxies).
# Usage: JAX_PLATFORMS=cpu python scripts/inspect/fact_amortised.py config/ml_jeanzay.yaml
#            [--ref dbl2_rubin_vae_flat8_mlphead] [--new dbl2_rubin_vae_factorized] [--out DIR]

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:6.1f} s] {msg}", flush=True)


def run(cfg, ref="dbl2_rubin_vae_flat8_mlphead", new="dbl2_rubin_vae_factorized", psf_dir=None, out=None,
        boot=3000, seed=0, chunk=32, radius=6.0):
    import jax.numpy as jnp
    from keras import ops

    import flat8_limits as fl
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.rubin_model import load_rubin_model
    out = fl.out_dir(cfg, out or (data.deblend_dir(cfg) / "diagnostics" / "fact_amortised"))
    pd_ = fl.true_psf_dir(cfg, psf_dir)
    inp = dict(np.load(pd_ / "inputs.npz"))
    P = fl.load_true_psf(pd_, inp)
    rows = np.asarray(inp["rows"])
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"]))
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    x, _ = data.D1Batches(cfg, "val", len(rows), False, indices=rows, fields=("rubin",), meta_columns=cols)[0]
    bands = list(cfg["rubin"]["bands"])
    ib = bands.index("i")
    obs = np.asarray(x["r_flux"], np.float64)
    if not np.allclose(obs[..., ib], inp["img_obs"], rtol=1e-5, atol=1e-3):
        raise RuntimeError("the observations differ from true_psf/inputs.npz")
    B, n = obs.shape[0], obs.shape[1]
    snr = st.meta["snr_i"].to_numpy(float)[rows]
    note(f"{B} galaxies read (those of true_psf_regauss.py: full PSF models)")
    valid = inp["valid"].astype(bool)
    psfs = [P["kernel"][i] for i in range(B)]
    cc = (n - 1) / 2.0
    rr, cl = np.indices((n, n))
    ap = ((rr - cc) ** 2 + (cl - cc) ** 2 <= radius ** 2).astype(np.float64)
    obs_flux = (obs * ap[None, :, :, None]).sum((1, 2))                     # (B, bands)
    obs_m = fl.moments_table(inp["img_obs"], valid)
    eo = fl.finite_e(np.array([fl.regauss(inp["img_obs"][i], valid[i], psfs[i])[:2] for i in range(B)], float))
    meas, info = {}, {}
    for tag, run_ in (("ref", ref), ("new", new)):
        rm = load_rubin_model(cfg, run_)
        imgs = []
        for s in range(0, B, chunk):
            xi = jnp.asarray(x["r_in"][s:s + chunk])
            c = None if x.get("r_psf") is None else jnp.asarray(x["r_psf"][s:s + chunk])
            mu, _ = rm.posterior(xi, c, jnp.asarray(x["r_w"][s:s + chunk]))
            imgs.append(np.asarray(ops.convert_to_numpy(rm.decode(mu, c)), np.float64))
        D = np.concatenate(imgs)
        mom = fl.moments_table(D[..., ib].astype(np.float32), valid)
        meas[tag] = dict(e=fl.finite_e(np.array([fl.regauss(D[i, ..., ib].astype(np.float32), valid[i], psfs[i])[:2]
                                                 for i in range(B)], float)),
                         flux=(D * ap[None, :, :, None]).sum((1, 2)) / np.where(obs_flux != 0, obs_flux, np.nan) - 1,
                         size=mom["sigma"] / obs_m["sigma"] - 1,
                         centroid=np.hypot(mom["x"] - obs_m["x"], mom["y"] - obs_m["y"]))
        info[tag] = dict(run=run_, factorized=bool(rm.factorized), posterior_dim=int(rm.d))
        note(f"{run_}: D(mu) of {B} galaxies decoded and measured")
    rng = np.random.default_rng(seed)

    def shape_stats(a, b, bi):
        sxx = ((a - a.mean()) ** 2).sum()
        r2 = 1 - ((b - a) ** 2).sum() / sxx
        rho2 = np.corrcoef(a, b)[0, 1] ** 2
        A, Bb = a[bi], b[bi]
        Am = A - A.mean(1, keepdims=True)
        Bm = Bb - Bb.mean(1, keepdims=True)
        r2_b = 1 - ((Bb - A) ** 2).sum(1) / (Am ** 2).sum(1)
        rho2_b = ((Am * Bm).sum(1) / np.sqrt((Am ** 2).sum(1) * (Bm ** 2).sum(1))) ** 2
        return r2, rho2, r2_b, rho2_b

    res = dict(ref=info["ref"], new=info["new"], n=int(B), aperture_radius_px=radius, groups={})
    for g, m in (("100-200", snr < 200), (">=200", snr >= 200), ("all", np.ones(B, bool))):
        gi = np.flatnonzero(m)
        r = dict(n=int(len(gi)))
        for j, comp in enumerate(("e1", "e2")):
            ok = np.isfinite(eo[gi, j]) & np.isfinite(meas["ref"]["e"][gi, j]) & np.isfinite(meas["new"]["e"][gi, j])
            ii = gi[ok]
            if len(ii) < 10:
                continue
            bi = rng.integers(0, len(ii), (boot, len(ii)))
            a = eo[ii, j]
            st_ = {}
            for tag in ("ref", "new"):
                b = meas[tag]["e"][ii, j]
                pt, bt = fl.mc_boot(a, b, bi)
                r2, rho2, r2_b, rho2_b = shape_stats(a, b, bi)
                st_[tag] = (pt, bt, r2, rho2, r2_b, rho2_b)
                r[f"{tag}/m_{comp}"] = fl.civ(pt[0], bt[:, 0])
                r[f"{tag}/c_{comp}"] = fl.civ(pt[1], bt[:, 1])
                r[f"{tag}/R2id_{comp}"] = fl.civ(r2, r2_b)
                r[f"{tag}/rho2_{comp}"] = fl.civ(rho2, rho2_b)
                r[f"{tag}/abs_de_{comp}"] = float(np.median(np.abs(b - a)))
            (pr, br, r2r, rhr, r2rb, rhrb), (pn, bn, r2n, rhn, r2nb, rhnb) = st_["ref"], st_["new"]
            r[f"diff/m_{comp}"] = fl.civ(pn[0] - pr[0], bn[:, 0] - br[:, 0])
            r[f"diff/c_{comp}"] = fl.civ(pn[1] - pr[1], bn[:, 1] - br[:, 1])
            r[f"diff/R2id_{comp}"] = fl.civ(r2n - r2r, r2nb - r2rb)
            r[f"diff/rho2_{comp}"] = fl.civ(rhn - rhr, rhnb - rhrb)
        for tag in ("ref", "new"):
            q = meas[tag]
            for k, b in enumerate(bands):
                f = q["flux"][gi, k]
                f = f[np.isfinite(f)]
                r[f"{tag}/flux_bias_{b}"] = float(np.median(f)) if len(f) else None
                r[f"{tag}/flux_abs_err_{b}"] = float(np.median(np.abs(f))) if len(f) else None
            r[f"{tag}/size_bias"] = float(np.nanmedian(q["size"][gi]))
            r[f"{tag}/size_abs_err"] = float(np.nanmedian(np.abs(q["size"][gi])))
            r[f"{tag}/centroid_px"] = float(np.nanmedian(q["centroid"][gi]))
        res["groups"][g] = r
    (out / "fact_amortised.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "fact_amortised_measurements.npz", rows=rows, snr_i=snr, e_obs=eo,
                        **{f"{t}_{k}": v for t, q in meas.items() for k, v in q.items()})
    print_res(res, bands)
    note(f"written to {out}")
    return res


def print_res(res, bands):
    def ci(d, f="{:+.3f}"):
        return "    -" if d is None else (f.format(d["value"]) + " [" + f.format(d["ci"][0]) + ", "
                                          + f.format(d["ci"][1]) + "]")
    def v(x, f):
        return "-" if x is None or not np.isfinite(x) else f.format(x)

    print(f"\nAmortised D(mu): {res['new']['run']} (new) against {res['ref']['run']} (ref), {res['n']} galaxies, "
          "REGAUSS with the full PSF models")
    for g, r in res["groups"].items():
        print(f"\n  S/N_i {g} (n = {r['n']})")
        print(f"    {'':14s} {'ref':>24s} {'new':>24s} {'new - ref':>26s}")
        for comp in ("e1", "e2"):
            for q, f in (("R2id", "{:.3f}"), ("rho2", "{:.3f}"), ("m", "{:+.3f}"), ("c", "{:+.4f}")):
                k = f"{q}_{comp}"
                if f"ref/{k}" not in r:
                    continue
                fd = f.replace("{:", "{:+") if "+" not in f else f
                print(f"    {k:14s} {ci(r[f'ref/{k}'], f):>24s} {ci(r[f'new/{k}'], f):>24s} "
                      f"{ci(r[f'diff/{k}'], fd):>26s}")
            k = f"abs_de_{comp}"
            if f"ref/{k}" not in r:
                print(f"    {comp}: fewer than 10 galaxies with finite shapes")
                continue
            print(f"    {'|de| ' + comp:14s} {v(r[f'ref/{k}'], '{:.4f}'):>24s} {v(r[f'new/{k}'], '{:.4f}'):>24s}")
        for b in bands:
            print(f"    {'flux ' + b:14s} {v(r[f'ref/flux_bias_{b}'], '{:+.4f}'):>12s} "
                  f"({v(r[f'ref/flux_abs_err_{b}'], '{:.4f}')}) {v(r[f'new/flux_bias_{b}'], '{:+.4f}'):>12s} "
                  f"({v(r[f'new/flux_abs_err_{b}'], '{:.4f}')})   median (median |.|)")
        print(f"    {'size i':14s} {v(r['ref/size_bias'], '{:+.4f}'):>12s} ({v(r['ref/size_abs_err'], '{:.4f}')}) "
              f"{v(r['new/size_bias'], '{:+.4f}'):>12s} ({v(r['new/size_abs_err'], '{:.4f}')})")
        print(f"    {'centroid (px)':14s} {v(r['ref/centroid_px'], '{:.3f}'):>24s} "
              f"{v(r['new/centroid_px'], '{:.3f}'):>24s}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--ref", default="dbl2_rubin_vae_flat8_mlphead")
    ap.add_argument("--new", default="dbl2_rubin_vae_factorized")
    ap.add_argument("--psf-dir")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=3000)
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.ref, a.new, a.psf_dir, a.out, a.boot)


if __name__ == "__main__":
    main()
