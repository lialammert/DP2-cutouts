# c1_offset_compare.py
# Anna Preto
# AstroDeep Project
# C1 without and with the Rubin / VIS frame offset (2026-11-30, deblend.c1.frame_offset, resumed from the dbl3 C1):
# the amortised reconstructions of both runs (and K1's VIS, the reference) on the same val galaxies of the D1
# selection, by S/N_i bin: VIS and Rubin R^2_id, rho^2, m, c (REGAUSS, as check_vaes and posterior_refine.py),
# centroid error in arcsec (the target of the change), size and flux bias, NLL of each modality at the posterior
# mean; paired bootstrap (95 %) of the changes of R^2, rho^2, m, c, centroid error and size; the flat8 + MLP Rubin VAE
# (deblend.runs.rubin_vae) as the Rubin reference; the correlation of the centroid errors with the frame offset and
# with the astrometric offset, per axis, for both runs (does the condition absorb them?). Per-galaxy measurements in
# compare_measurements.npz (plots: plot_ellipticity_compare.py). Nothing trained, one GPU job of minutes.
# Usage: python scripts/inspect/c1_offset_compare.py <ML config> --base dbl3_c1 --new dbl3_c1_off [--n 3000]

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import posterior_refine as pr  # noqa: E402

note = pr.note
EDGES = (0, 10, 20, 50, 80, 1e9)


def models(cfg, base, new):
    from dp2_cutouts.deblend import data, train
    d = int(cfg["deblend"]["latent_dim"])
    st = data.load_norm_stats(cfg)
    sr, se = np.asarray(st["rubin"]["scale"], np.float32), np.asarray(st["euclid"]["scale"], np.float32)
    out = {}
    for name in (base, new):
        rd = data.deblend_dir(cfg) / "runs" / name
        if not (rd / "DONE").exists() and not (rd / "encoder_best.weights.h5").exists():
            raise RuntimeError(f"no C1 run {rd}")
        out[name] = train.load_c1(cfg, rd, d)
    rk = train.run_dir(cfg, "k1")
    n_r, b_r, n_e = train.sizes(cfg)
    k1 = (train.load_k1_encoder(cfg, rk, d), train.load_decoder(rk / "decoder_best.weights.h5", n_e, 1, d))
    rv = train.run_dir(cfg, "rubin_vae")
    rvae = (train.load_rubin_encoder(cfg, rv, d), train.load_decoder(rv / "decoder_best.weights.h5", n_r, b_r, d, cfg))         if (rv / "DONE").exists() else None
    return out, k1, rvae, sr, se


def nll(img, f, w):
    return 0.5 * np.sum(w * (f - img) ** 2, axis=(1, 2, 3))


def r2(y, x):
    from dp2_cutouts.deblend.evaluate import valid_e
    y, x = valid_e(y), valid_e(x)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 10:
        return np.nan
    return float(1 - np.sum((y[ok] - x[ok]) ** 2) / np.sum((x[ok] - x[ok].mean()) ** 2))


def boot(fn, a, b, n_boot, rng):
    # paired bootstrap of fn(new) - fn(base) over galaxies; a, b: tuples of arrays for fn
    n = len(a[0])
    pt = fn(*a) - fn(*b)
    bs = []
    for _ in range(int(n_boot)):
        i = rng.integers(0, n, n)
        bs.append(fn(*[v[i] for v in a]) - fn(*[v[i] for v in b]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(value=float(pt), ci=[float(lo), float(hi)])


def metric(y, x, key):
    from dp2_cutouts.deblend.evaluate import shape_metrics
    v = shape_metrics(y, x).get(key)
    return np.nan if v is None else float(v)


def offset_corr(df, obs, extra, snr, base, new, vs, rs, min_snr=20.0):
    # Centroid error (model - observation, arcsec, per axis: x columns / west, y rows / north) against the frame offset
    # (VIS stamp centre - Rubin stamp centre, arcsec) and against the astrometric offset alone, slope and Pearson r,
    # on S/N_i >= min_snr; VIS and Rubin, both C1 runs and K1 (control).
    out = {}
    hi = snr >= min_snr
    fx, fy = extra["off_x"] * vs, extra["off_y"] * vs
    for name in (base, new, "k1"):
        for side, pre, sc in (("vis", "v", vs), ("rubin", "r", rs)):
            if f"{pre}_cx" not in df[name]:
                continue
            ex = ((df[name][f"{pre}_cx"] - obs[f"{pre}_cx"]) * sc).to_numpy(float)
            ey = ((df[name][f"{pre}_cy"] - obs[f"{pre}_cy"]) * sc).to_numpy(float)
            o = {}
            for ax, e, f, a in (("x", ex, fx, extra["astro_w"]), ("y", ey, fy, extra["astro_n"])):
                o[f"frame_{ax}"] = slope_r(e[hi], f[hi])
                o[f"astrometric_{ax}"] = slope_r(e[hi], a[hi])
            out[f"{name}|{side}"] = o
    return out


def slope_r(y, x):
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 10 or np.var(x[ok]) == 0:
        return None
    return dict(slope=float(np.cov(x[ok], y[ok])[0, 1] / np.var(x[ok], ddof=1)),
                r=float(np.corrcoef(x[ok], y[ok])[0, 1]), n=int(ok.sum()))


def run(cfg, base="dbl3_c1", new="dbl3_c1_off", n=3000, chunk=64, seed=0, out=None, n_boot=300):
    import pandas as pd
    from keras import ops

    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.evaluate import shape_metrics
    from dp2_cutouts.pairs.common import RUBIN_SCALE
    out = Path(out or data.deblend_dir(cfg) / "diagnostics" / "c1_offset_compare")
    out.mkdir(parents=True, exist_ok=True)
    c1s, (k1e, k1d), rvae, sr, se = models(cfg, base, new)
    st = data.Store(cfg.dataset_dir("d1"), ["split", "object_id"], shared=False)
    keep, _ = data.d1_keep(cfg, st.meta)
    val = np.flatnonzero((st.meta["split"].to_numpy() == "val") & keep)
    rows = np.sort(np.random.default_rng(seed).choice(val, size=min(int(n), len(val)), replace=False))
    batches, meta = pr.load_rows(cfg, rows, chunk)
    ap = float(cfg["deblend"].get("eval", {}).get("flux_aperture_px", 6))
    vs = float(cfg["euclid"]["pixel_scale"])
    refs = ("k1",) + (("rvae",) if rvae is not None else ())
    tabs = {k: [] for k in ("obs", base, new) + refs}
    nl = {k: [] for k in (base, new) + refs}
    snr, extra = [], {k: [] for k in ("rows", "off_x", "off_y", "astro_w", "astro_n", "snr_vis")}

    def t(a):
        return ops.convert_to_tensor(np.asarray(a))

    def npy(a):
        return np.asarray(ops.convert_to_numpy(a))
    for bi, (x, brow) in enumerate(batches):
        mrows = meta.iloc[brow].reset_index(drop=True)
        snr.append(mrows["snr_i"].to_numpy(float))
        tabs["obs"].append(pr.measure_state(cfg, {"rubin": x["r_flux"], "vis": x["e_flux"]}, x, mrows, {}, None, ap))
        c = t(x["r_psf"]) if "r_psf" in x else None
        for name, (enc, dec_r, dec_e, fo) in c1s.items():
            off = t(x["e_off"]) if fo else None
            mu = enc(t(x["r_in"]), t(x["e_in"]), cond=c, off=off)[0]
            ir = npy(dec_r(mu, cond=c)) * sr
            ie = npy(dec_e(mu, cond=off)) * se
            tabs[name].append(pr.measure_state(cfg, {"rubin": ir, "vis": ie}, x, mrows, {}, None, ap))
            nl[name].append(np.stack([nll(ir, x["r_flux"], x["r_w"]), nll(ie, x["e_flux"], x["e_w"])], 1))
        ik = npy(k1d(k1e(t(x["e_in"]))[0])) * se
        tabs["k1"].append(pr.measure_state(cfg, {"vis": ik}, x, mrows, {}, None, ap))
        nl["k1"].append(np.stack([np.full(len(ik), np.nan), nll(ik, x["e_flux"], x["e_w"])], 1))
        if rvae is not None:
            ir = npy(rvae[1](rvae[0](t(x["r_in"]), cond=c)[0], cond=c)) * sr
            tabs["rvae"].append(pr.measure_state(cfg, {"rubin": ir}, x, mrows, {}, None, ap))
            nl["rvae"].append(np.stack([nll(ir, x["r_flux"], x["r_w"]), np.full(len(ir), np.nan)], 1))
        nb = len(brow)
        extra["rows"].append(np.asarray(brow))
        eo = np.asarray(x["e_off"]) if "e_off" in x else np.full((nb, 2), np.nan)
        extra["off_x"].append(eo[:, 0])
        extra["off_y"].append(eo[:, 1])
        for k, col in (("astro_w", "astrometric_west_arcsec"), ("astro_n", "astrometric_north_arcsec"),
                       ("snr_vis", "snr_vis_aper")):
            extra[k].append(mrows[col].to_numpy(float) if col in mrows else np.full(nb, np.nan))
        if (bi + 1) % 10 == 0 or bi + 1 == len(batches):
            note(f"batch {bi + 1}/{len(batches)}")
    df = {k: pd.concat(v, ignore_index=True) for k, v in tabs.items()}
    nl = {k: np.concatenate(v) for k, v in nl.items()}
    snr = np.concatenate(snr)
    extra = {k: np.concatenate(v) for k, v in extra.items()}
    obs = df["obs"]
    np.savez_compressed(out / "compare_measurements.npz", snr_i=snr, **extra,
                        **{f"{k}__{c}": df[k][c].to_numpy(float) for k in df for c in df[k].columns
                           if df[k][c].dtype != object},
                        **{f"nll_{k}": v for k, v in nl.items()})
    rng = np.random.default_rng(seed)
    res = dict(base=base, new=new, refs=list(refs), n=int(len(snr)), bins={},
               offset_corr=offset_corr(df, obs, extra, snr, base, new, vs, RUBIN_SCALE))
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        sel = (snr >= lo) & (snr < hi)
        lab = f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"
        b = dict(n=int(sel.sum()))
        for name in (base, new) + refs:
            r = {}
            for side, pre, sc in (("vis", "v", vs), ("rubin", "r", RUBIN_SCALE)):
                if f"{pre}_e1_rg" not in df[name]:
                    continue
                for q in ("e1", "e2"):
                    r[f"{side}_{q}"] = shape_metrics(df[name][f"{pre}_{q}_rg"].to_numpy(float)[sel],
                                                     obs[f"{pre}_{q}_rg"].to_numpy(float)[sel])
                cen = np.hypot(df[name][f"{pre}_cx"] - obs[f"{pre}_cx"], df[name][f"{pre}_cy"] - obs[f"{pre}_cy"])
                r[f"{side}_centroid_arcsec"] = float(np.nanmedian(cen.to_numpy(float)[sel])) * sc
                ok = (df[name][f"{pre}_ok"].astype(bool) & obs[f"{pre}_ok"].astype(bool)).to_numpy() & sel
                r[f"{side}_size"] = float(np.nanmedian((df[name][f"{pre}_sigma"] / obs[f"{pre}_sigma"] - 1)[ok])) \
                    if ok.any() else None
                fc = "v_flux" if side == "vis" else "r_flux_i"
                r[f"{side}_flux"] = float(np.nanmedian((df[name][fc] / obs[fc] - 1).to_numpy(float)[sel]))
                r[f"{side}_nll_median"] = float(np.nanmedian(nl[name][sel, 0 if side == "rubin" else 1]))
            b[name] = r
        # paired changes new - base: VIS R^2 of e1 / e2 and centroid error (VIS, Rubin)
        idx = np.flatnonzero(sel)
        if len(idx) >= 20:
            for side, pre, sc in (("vis", "v", vs), ("rubin", "r", RUBIN_SCALE)):
                for q in ("e1", "e2"):
                    yn = df[new][f"{pre}_{q}_rg"].to_numpy(float)[idx]
                    yb = df[base][f"{pre}_{q}_rg"].to_numpy(float)[idx]
                    xo = obs[f"{pre}_{q}_rg"].to_numpy(float)[idx]
                    b[f"d_{side}_{q}_R2"] = boot(r2, (yn, xo), (yb, xo), n_boot, rng)
                    for key in ("rho2", "m", "c"):
                        b[f"d_{side}_{q}_{key}"] = boot(lambda y, x, key=key: metric(y, x, key), (yn, xo), (yb, xo),
                                                        n_boot, rng)
                sz = {k: (df[k][f"{pre}_sigma"] / obs[f"{pre}_sigma"] - 1).where(
                    df[k][f"{pre}_ok"].astype(bool) & obs[f"{pre}_ok"].astype(bool)).to_numpy(float)[idx]
                      for k in (base, new)}
                b[f"d_{side}_size"] = boot(lambda v: float(np.nanmedian(v)), (sz[new],), (sz[base],), n_boot, rng)
                cen = {k: (np.hypot(df[k][f"{pre}_cx"] - obs[f"{pre}_cx"], df[k][f"{pre}_cy"] - obs[f"{pre}_cy"])
                           .to_numpy(float)[idx] * sc) for k in (base, new)}
                b[f"d_{side}_centroid_arcsec"] = boot(lambda v: float(np.nanmedian(v)), (cen[new],), (cen[base],),
                                                      n_boot, rng)
        res["bins"][lab] = b
    (out / "compare.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    note(f"written to {out}")
    return res


def print_res(res):
    base, new = res["base"], res["new"]
    names = (base, new) + tuple(res.get("refs", ("k1",)))
    print(f"\n========== C1 {base} vs {new} (amortised, {res['n']} val galaxies; REGAUSS; references: K1 for VIS, "
          f"flat8 + MLP Rubin VAE (rvae) for Rubin) ==========")
    for side in ("vis", "rubin"):
        print(f"\n  [{side}] {'S/N_i':>7s} {'n':>5s} {'model':>14s} {'R2 e1':>6s} {'R2 e2':>6s} {'rho2':>9s} {'m1':>6s} "
              f"{'m2':>6s} {'c1':>7s} {'c2':>7s} {'cen_as':>6s} {'size':>6s} {'flux':>6s} {'NLL':>8s}")
        for lab, b in res["bins"].items():
            for name in names:
                r = b.get(name) or {}
                if f"{side}_e1" not in r:
                    continue
                e1, e2 = r[f"{side}_e1"], r[f"{side}_e2"]
                print(f"  [{side}] {lab:>7s} {b['n']:5d} {name:>14s} {pr.g(e1, 'R2'):>6s} {pr.g(e2, 'R2'):>6s} "
                      f"{pr.g(e1, 'rho2', '{:.2f}'):>4s}/{pr.g(e2, 'rho2', '{:.2f}'):>4s} {pr.g(e1, 'm'):>6s} "
                      f"{pr.g(e2, 'm'):>6s} {pr.g(e1, 'c', '{:+.4f}'):>7s} {pr.g(e2, 'c', '{:+.4f}'):>7s} "
                      f"{pr.g(r, f'{side}_centroid_arcsec', '{:.3f}'):>6s} "
                      f"{pr.g(r, f'{side}_size'):>6s} {pr.g(r, f'{side}_flux'):>6s} "
                      f"{pr.g(r, f'{side}_nll_median', '{:.0f}'):>8s}")
            if f"d_{side}_e1_R2" in b:
                for q in ("e1", "e2"):
                    print(f"  [{side}] {lab:>7s}   {new} - {base}, {q}: R2 {pr.ci(b[f'd_{side}_{q}_R2'])}, rho2 "
                          f"{pr.ci(b.get(f'd_{side}_{q}_rho2'))}, m {pr.ci(b.get(f'd_{side}_{q}_m'))}, c "
                          f"{pr.ci(b.get(f'd_{side}_{q}_c'), '{:+.4f}')}")
                print(f"  [{side}] {lab:>7s}   {new} - {base}: centroid "
                      f"{pr.ci(b[f'd_{side}_centroid_arcsec'], '{:+.4f}')}\", size {pr.ci(b.get(f'd_{side}_size'))}")
    oc = res.get("offset_corr") or {}
    if oc:
        print("\n  centroid error (model - observed, arcsec) against the frame offset (VIS - Rubin stamp centres) and the "
              "astrometric offset, S/N_i >= 20: slope (r, n)")
        for k, o in oc.items():
            print(f"    {k:22s} " + "; ".join(
                f"{t} {ax}: " + ("-" if not o.get(f"{t}_{ax}") else
                                 f"{o[f'{t}_{ax}']['slope']:+.2f} (r {o[f'{t}_{ax}']['r']:+.2f}, n {o[f'{t}_{ax}']['n']})")
                for t in ("frame", "astrometric") for ax in ("x", "y")))


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--base", default="dbl3_c1")
    ap.add_argument("--new", default="dbl3_c1_off")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.base, a.new, a.n, a.chunk, 0, a.out, a.boot)


if __name__ == "__main__":
    main()
