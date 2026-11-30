# c1_vis_probe.py
# Anna Preto
# AstroDeep Project
# One targeted diagnostic of C1 (dbl3, 2026-11-30; Anna's decision after posterior_refine.py): is C1's multimodal
# representation good enough to teach C2, or does it limit VIS? No training, no sweep, a few GPU minutes.
#   A. (existing data) The refinement study's per-galaxy measurements (diagnostics/posterior_refine/<stage>_
#      measurements.npz) by S/N bin: S/N_i (Rubin, cut6) and the VIS aperture S/N of D1 (snr_vis_aper), for the
#      amortised posterior and mu after 3 / 5 / 10 steps; Rubin and VIS shapes, m and rho2.
#   B. (existing data) Centroid conventions: Rubin centroids are in 0.2" pixels, VIS ones in 0.1" pixels, both as
#      offsets from the stamp centre ((n - 1) / 2, the same moments code). In arcsec: the errors of C1 (and K1) per
#      instrument; whether C1's VIS centroid error follows the Rubin / VIS frame difference of the observations (the
#      VIS image placed where Rubin has the galaxy), per axis and across axes (an axis swap or flip would show
#      there); the observed frame difference against the D1 alignment columns (sub-pixel centring, astrometric
#      offset).
#   C. (GPU) 64 val galaxies of the D1 selection, a third each at low / intermediate / high S/N_i: the amortised C1
#      posterior against two local optimisations to reasonable convergence, both decoders frozen, (mu, log var)
#      by Adam (cosine from --lr to a tenth over --steps, --draws fresh draws per step, one trajectory):
#        joint     NLL_Rubin + NLL_VIS + KL(q || N(0, I))   (C1's own ELBO)
#        vis_only  NLL_VIS + KL(q || N(0, I))
#      NLL of both modalities, KL, Rubin (i band, REGAUSS with the catalogue Gaussian PSF) and VIS (REGAUSS, Gaussian
#      VIS PSF) shapes: rho2, m, c, paired bootstrap of dm against the amortised posterior; size, flux, centroid in
#      arcsec. K1's amortised VIS reconstruction on the same galaxies as the reference. Does VIS improve at the
#      expense of Rubin?
# Printed (read from the log), <deblend>/diagnostics/c1_vis_probe/probe.json and per-galaxy npz.
# Usage (GPU job): python scripts/inspect/c1_vis_probe.py config/ml_jeanzay.yaml

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import posterior_refine as pr  # noqa: E402

note = pr.note
GROUPS = (("low", 5.0, 20.0), ("mid", 20.0, 80.0), ("high", 80.0, np.inf))
VIS_EDGES = [0, 20, 50, 100, 200, 500, 1e9]
CEN = 'cen"'
ALIGN = ("snr_vis_aper", "rubin_subpixel_dx", "rubin_subpixel_dy", "euclid_subpixel_dx", "euclid_subpixel_dy",
         "astrometric_west_arcsec", "astrometric_north_arcsec")
STATES = ("amortised", "joint", "vis_only")


def scales(cfg):
    from dp2_cutouts.pairs.common import RUBIN_SCALE
    return float(RUBIN_SCALE), float(cfg["euclid"]["pixel_scale"])


def d1_columns(cfg, cols):
    # D1 metadata columns one by one (absent ones left out)
    from dp2_cutouts.deblend import data
    out = {}
    for c in cols:
        try:
            out[c] = data.Store(cfg.dataset_dir("d1"), [c], shared=False).meta[c].to_numpy(float)
        except Exception:  # noqa: BLE001 - an older D1 without the column
            pass
    return out


def slope_corr(y, x):
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 10 or np.var(x[ok]) == 0:
        return None
    s = float(np.cov(x[ok], y[ok])[0, 1] / np.var(x[ok], ddof=1))
    return dict(slope=s, r=float(np.corrcoef(x[ok], y[ok])[0, 1]), n=int(ok.sum()))


def sc(d):
    return "-" if not d else f"{d['slope']:+.2f} (r {d['r']:+.2f}, n {d['n']})"


def fm(d, k, f="{:+.3f}"):
    v = (d or {}).get(k)
    return "-" if v is None or not np.isfinite(v) else f.format(v)


# ----------------------------------------------------------------------------- A. refinement results by S/N
def refine_by_snr(cfg, rdir, extra):
    from dp2_cutouts.deblend.evaluate import shape_metrics
    edges_i = [float(e) for e in (cfg["deblend"].get("eval", {}).get("snr_bins") or [0, 10, 20, 50, 80, 100, 1e9])]
    out = {}
    print("\n========== A. posterior refinement by S/N (S/N_i: Rubin cut6; S/N_VIS: D1 aperture) ==========")
    for stage in ("k1", "c1"):
        p = Path(rdir) / f"{stage}_measurements.npz"
        if not p.exists():
            print(f"  {stage}: no {p}")
            continue
        z = np.load(p)
        rows = z["rows"].astype(int)
        snr = dict(i=z["snr_i"].astype(float))
        if "snr_vis_aper" in extra:
            snr["vis"] = extra["snr_vis_aper"][rows]
            q = np.nanpercentile(snr["vis"], [10, 50, 90])
            print(f"  {stage}: S/N_VIS of the {len(rows)} galaxies: 10 / 50 / 90 % {q[0]:.0f} / {q[1]:.0f} / {q[2]:.0f}; "
                  f"Spearman with S/N_i {spearman(snr['i'], snr['vis']):+.2f}")
        states = [s for s in ("amortised", "mu@3", "mu@5", "mu@10") if f"{s}__v_e1_rg" in z]
        res = {}
        for side, pre in (("rubin", "r"), ("vis", "v")):
            if f"obs__{pre}_e1_rg" not in z:
                continue
            for kind, edges in (("i", edges_i), ("vis", VIS_EDGES)):
                if kind not in snr:
                    continue
                print(f"  [{stage} {side}] by S/N_{kind}: per state m1 m2 rho2_e1 rho2_e2")
                print(f"    {'bin':>9s} {'n':>4s} " + " ".join(f"{s:>27s}" for s in states))
                for lo, hi in zip(edges[:-1], edges[1:]):
                    sel = (snr[kind] >= lo) & (snr[kind] < hi)
                    lab = f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"
                    cells = []
                    for s in states:
                        m = {q: shape_metrics(z[f"{s}__{pre}_{q}_rg"][sel], z[f"obs__{pre}_{q}_rg"][sel])
                             for q in ("e1", "e2")}
                        res[f"{side}|{kind}|{lab}|{s}"] = m
                        cells.append(f"{fm(m['e1'], 'm'):>6s} {fm(m['e2'], 'm'):>6s} "
                                     f"{fm(m['e1'], 'rho2', '{:.2f}'):>5s} {fm(m['e2'], 'rho2', '{:.2f}'):>5s}")
                    print(f"    {lab:>9s} {int(sel.sum()):4d} " + " ".join(f"{c:>27s}" for c in cells))
        out[stage] = res
    return out


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a[ok]))
    rb = np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------- B. centroid conventions
def centroid_check(cfg, rdir, extra, min_snr=50.0):
    rs, vs = scales(cfg)
    print(f"\n========== B. centroid conventions (Rubin {rs:g}\"/px, VIS {vs:g}\"/px; offsets from the stamp centre "
          f"(n - 1) / 2, same moments code; regressions on S/N_i >= {min_snr:g}) ==========")
    p = Path(rdir) / "c1_measurements.npz"
    if not p.exists():
        print(f"  no {p}")
        return {}
    z = np.load(p)
    rows = z["rows"].astype(int)
    hi = z["snr_i"] >= min_snr
    ro = np.stack([z["obs__r_cx"], z["obs__r_cy"]], 1) * rs
    vo = np.stack([z["obs__v_cx"], z["obs__v_cy"]], 1) * vs
    out = {}
    pk = Path(rdir) / "k1_measurements.npz"
    zk = np.load(pk) if pk.exists() else None
    if zk is not None and not np.array_equal(zk["rows"].astype(int), rows):
        zk = None
    for st in ("amortised", "mu@5"):
        re_ = np.stack([z[f"{st}__r_cx"], z[f"{st}__r_cy"]], 1) * rs - ro
        ve = np.stack([z[f"{st}__v_cx"], z[f"{st}__v_cy"]], 1) * vs - vo
        o = dict(rubin_err_median_arcsec=float(np.nanmedian(np.hypot(*re_.T))),
                 vis_err_median_arcsec=float(np.nanmedian(np.hypot(*ve.T))),
                 rubin_err_median_px=float(np.nanmedian(np.hypot(*re_.T)) / rs),
                 vis_err_median_px=float(np.nanmedian(np.hypot(*ve.T)) / vs))
        print(f"  C1 {st:9s}: median |centroid error| Rubin {o['rubin_err_median_arcsec']:.3f}\" "
              f"({o['rubin_err_median_px']:.2f} px), VIS {o['vis_err_median_arcsec']:.3f}\" "
              f"({o['vis_err_median_px']:.2f} px); S/N_i >= {min_snr:g}: Rubin "
              f"{np.nanmedian(np.hypot(*re_[hi].T)):.3f}\", VIS {np.nanmedian(np.hypot(*ve[hi].T)):.3f}\"")
        d = ro - vo
        for a, ax in enumerate("xy"):
            o[f"vis_err_vs_frame_diff_{ax}"] = slope_corr(ve[hi, a], d[hi, a])
            o[f"vis_err_vs_frame_diff_cross_{ax}"] = slope_corr(ve[hi, a], d[hi, 1 - a])
            o[f"vis_err_vs_rubin_err_{ax}"] = slope_corr(ve[hi, a], re_[hi, a])
        print(f"    VIS error vs (Rubin - VIS) observed position, same axis x {sc(o['vis_err_vs_frame_diff_x'])}, "
              f"y {sc(o['vis_err_vs_frame_diff_y'])}; cross axes x<-y {sc(o['vis_err_vs_frame_diff_cross_x'])}, "
              f"y<-x {sc(o['vis_err_vs_frame_diff_cross_y'])}")
        print(f"    VIS error vs Rubin error, x {sc(o['vis_err_vs_rubin_err_x'])}, y {sc(o['vis_err_vs_rubin_err_y'])}")
        out[f"c1_{st}"] = o
    if zk is not None:
        ve = np.stack([zk["amortised__v_cx"], zk["amortised__v_cy"]], 1) * vs - \
            np.stack([zk["obs__v_cx"], zk["obs__v_cy"]], 1) * vs
        d = ro - vo
        o = dict(vis_err_median_arcsec=float(np.nanmedian(np.hypot(*ve.T))),
                 vis_err_vs_frame_diff_x=slope_corr(ve[hi, 0], d[hi, 0]),
                 vis_err_vs_frame_diff_y=slope_corr(ve[hi, 1], d[hi, 1]))
        print(f"  K1 amortised (control): VIS {o['vis_err_median_arcsec']:.3f}\"; VIS error vs frame difference x "
              f"{sc(o['vis_err_vs_frame_diff_x'])}, y {sc(o['vis_err_vs_frame_diff_y'])}")
        out["k1_amortised"] = o
    # the observations: Rubin and VIS centroids in the same sky frame?
    o = {}
    for a, ax in enumerate("xy"):
        o[f"obs_vis_vs_rubin_{ax}"] = slope_corr(vo[hi, a], ro[hi, a])
        o[f"obs_vis_vs_rubin_cross_{ax}"] = slope_corr(vo[hi, a], ro[hi, 1 - a])
    print(f"  observed positions, VIS vs Rubin (arcsec from each stamp centre): same axis x "
          f"{sc(o['obs_vis_vs_rubin_x'])}, y {sc(o['obs_vis_vs_rubin_y'])}; cross x<-y "
          f"{sc(o['obs_vis_vs_rubin_cross_x'])}, y<-x {sc(o['obs_vis_vs_rubin_cross_y'])}")
    q = np.nanpercentile(np.hypot(*(ro - vo).T), [50, 90])
    print(f"  |Rubin - VIS observed position|: median {q[0]:.3f}\", 90 % {q[1]:.3f}\"")
    o["frame_diff_median_arcsec"], o["frame_diff_q90_arcsec"] = float(q[0]), float(q[1])
    if all(c in extra for c in ALIGN[1:]):
        d = ro - vo
        for a, (ax, sky) in enumerate((("x", "west"), ("y", "north"))):
            X = np.stack([extra[f"rubin_subpixel_d{ax}"][rows] * rs, extra[f"euclid_subpixel_d{ax}"][rows] * vs,
                          extra[f"astrometric_{sky}_arcsec"][rows]], 1)
            ok = hi & np.isfinite(d[:, a]) & np.all(np.isfinite(X), 1)
            if ok.sum() >= 10:
                A = np.c_[X[ok], np.ones(ok.sum())]
                coef, *_ = np.linalg.lstsq(A, d[ok, a], rcond=None)
                r2 = 1 - np.var(d[ok, a] - A @ coef) / np.var(d[ok, a])
                o[f"frame_diff_fit_{ax}"] = dict(rubin_subpixel=float(coef[0]), euclid_subpixel=float(coef[1]),
                                                 astrometric=float(coef[2]), const=float(coef[3]), R2=float(r2),
                                                 n=int(ok.sum()))
                print(f"  (Rubin - VIS) observed {ax} = {coef[0]:+.2f} Rubin sub-pixel + {coef[1]:+.2f} Euclid "
                      f"sub-pixel + {coef[2]:+.2f} astrometric {sky} {coef[3]:+.3f}\" (R2 {r2:.2f}, n {ok.sum()}); "
                      f"|coefficients| ~ 1 = D1's alignment convention")
    out["observations"] = o
    return out


# ----------------------------------------------------------------------------- C. joint vs VIS-only optimisation
def make_fns(teacher):
    import jax
    import jax.numpy as jnp

    def terms(mu, lv, eps, xs):
        B, K, d = eps.shape
        z = (mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps).reshape(B * K, d)
        c = xs.get("r_psf")
        cc = None if c is None else jnp.repeat(c[:, None], K, 1).reshape(B * K, -1)
        out = {}
        for k, img in teacher.decode(z, cc).items():
            f, w = xs[pr.LIK[k][0]], xs[pr.LIK[k][1]]
            img = img.reshape(B, K, *f.shape[1:])
            out[k] = 0.5 * jnp.sum(w[:, None] * (f[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
        out["kl"] = 0.5 * jnp.sum(jnp.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        return out

    def objective(t, wr):
        return wr * t.get("rubin", 0.0) + t["vis"] + t["kl"]

    def loss(p, eps, xs, wr):
        return jnp.sum(objective(terms(p[0], p[1], eps, xs), wr))

    grad = jax.grad(loss)

    def step(p, m, v, t, eps, xs, lr, wr):
        g = grad(p, eps, xs, wr)
        b1, b2, e = 0.9, 0.999, 1e-8
        m = tuple(b1 * a + (1 - b1) * b for a, b in zip(m, g))
        v = tuple(b2 * a + (1 - b2) * b * b for a, b in zip(v, g))
        p = tuple(a - lr * (b / (1 - b1 ** t)) / (jnp.sqrt(c / (1 - b2 ** t)) + e) for a, b, c in zip(p, m, v))
        return (p[0], jnp.clip(p[1], -12.0, 8.0)), m, v

    return jax.jit(terms), jax.jit(step), jax.jit(lambda mu, xs: teacher.decode(mu, xs.get("r_psf"))), objective


def optimise(fns, mu0, lv0, xs, key, wr, steps, lr, draws, ev):
    # Adam on (mu, log var), cosine lr from lr to lr / 10; -> final (mu, log var), median objective gain curve
    import jax
    import jax.numpy as jnp
    terms, step, _, objective = fns
    p = (mu0, lv0)
    m = (jnp.zeros_like(mu0), jnp.zeros_like(lv0))
    v = (jnp.zeros_like(mu0), jnp.zeros_like(lv0))
    f0 = np.asarray(objective(terms(mu0, lv0, ev, xs), wr))
    checks = sorted({1, 5, 10, 25, 50, 100, 200, 300, 400, int(steps)} & set(range(1, int(steps) + 1)))
    curve = {}
    for t in range(1, int(steps) + 1):
        a = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (t - 1) / max(int(steps) - 1, 1))))
        eps = jax.random.normal(jax.random.fold_in(key, t), (mu0.shape[0], int(draws), mu0.shape[1]))
        p, m, v = step(p, m, v, jnp.float32(t), eps, xs, jnp.float32(a), jnp.float32(wr))
        if t in checks:
            curve[t] = float(np.median(f0 - np.asarray(objective(terms(p[0], p[1], ev, xs), wr))))
    return p, curve


def pick(cfg, n, seed):
    # n val galaxies of the D1 selection, a third per S/N_i group (completed at random if a group is short)
    from dp2_cutouts.deblend import data
    st = data.Store(cfg.dataset_dir("d1"), ["split", "object_id", "snr_i"], shared=False)
    keep, _ = data.d1_keep(cfg, st.meta)
    val = np.flatnonzero((st.meta["split"].to_numpy() == "val") & keep)
    snr = st.meta["snr_i"].to_numpy(float)
    rng = np.random.default_rng(seed)
    out = []
    for gi, (_, lo, hi) in enumerate(GROUPS):
        want = int(n) // len(GROUPS) + (1 if gi < int(n) % len(GROUPS) else 0)
        pool = val[(snr[val] >= lo) & (snr[val] < hi)]
        out.append(rng.choice(pool, size=min(want, len(pool)), replace=False))
    rows = np.concatenate(out).astype(int)
    if len(rows) < int(n):
        rest = np.setdiff1d(val, rows)
        rows = np.concatenate([rows, rng.choice(rest, size=min(len(rest), int(n) - len(rows)), replace=False)])
    return np.sort(rows)


def group_of(snr):
    g = np.full(len(snr), "", object)
    for name, lo, hi in GROUPS:
        g[(snr >= lo) & (snr < hi)] = name
    return g


def probe(cfg, n, steps, lr, draws, eval_draws, seed, extra, n_boot):
    import jax
    import jax.numpy as jnp
    import pandas as pd
    from dp2_cutouts.deblend.evaluate import shape_metrics
    rs, vs = scales(cfg)
    rows = pick(cfg, n, seed)
    batches, meta = pr.load_rows(cfg, rows, len(rows))
    x, brow = batches[0]
    mrows = meta.iloc[brow].reset_index(drop=True)
    snr = mrows["snr_i"].to_numpy(float)
    snr_v = extra["snr_vis_aper"][np.asarray(brow)] if "snr_vis_aper" in extra else np.full(len(snr), np.nan)
    grp = group_of(snr)
    ap = float(cfg["deblend"].get("eval", {}).get("flux_aperture_px", 6))
    xs = pr.to_j(x)
    c1 = pr.Teacher(cfg, "c1")
    fns = make_fns(c1)
    terms, _, decode_mu, _ = fns
    key = jax.random.PRNGKey(seed + 41)
    ev = jax.random.normal(jax.random.fold_in(key, 99_999), (len(snr), int(eval_draws), c1.d))
    mu0, lv0 = (jnp.asarray(a) for a in c1.posterior(xs))
    par = {"amortised": (mu0, lv0)}
    curves = {}
    for name, wr in (("joint", 1.0), ("vis_only", 0.0)):
        par[name], curves[name] = optimise(fns, mu0, lv0, xs, jax.random.fold_in(key, int(wr)), wr, steps, lr,
                                           draws, ev)
        note(f"c1 probe: {name} optimised ({steps} steps)")
    tabs = {"obs": pr.measure_state(cfg, {"rubin": x["r_flux"], "vis": x["e_flux"]}, x, mrows, {}, None, ap)}
    nll = {}
    for name, (mu, lv) in par.items():
        t = {k: np.asarray(v) for k, v in terms(mu, lv, ev, xs).items()}
        nll[name] = t
        tabs[name] = pr.measure_state(cfg, {k: np.asarray(a) for k, a in decode_mu(mu, xs).items()}, x, mrows, {},
                                      None, ap)
    # K1's amortised VIS reconstruction (reference)
    k1 = pr.Teacher(cfg, "k1")
    kf = pr.make_fns(k1)
    mk, lk = (jnp.asarray(a) for a in k1.posterior(xs))
    nk, kk = kf[0](mk, lk, ev, xs)
    nll["k1"] = dict(vis=np.asarray(nk), kl=np.asarray(kk))
    tabs["k1"] = pr.measure_state(cfg, {"vis": np.asarray(kf[2](mk, xs)["vis"])}, x, mrows, {}, None, ap)
    note("c1 probe: measured")

    obs = tabs["obs"]
    rng = np.random.default_rng(seed)
    res = dict(n=int(len(snr)), steps=int(steps), lr=float(lr), draws=int(draws), eval_draws=int(eval_draws),
               groups={g: int((grp == g).sum()) for g, _, _ in GROUPS},
               snr_vis_median={g: float(np.nanmedian(snr_v[grp == g])) if (grp == g).any() else None
                               for g, _, _ in GROUPS},
               convergence=curves, states={})
    for name in list(par) + ["k1"]:
        df, t = tabs[name], nll[name]
        r = {}
        for g in [gg for gg, _, _ in GROUPS] + ["all"]:
            sel = np.ones(len(snr), bool) if g == "all" else grp == g
            if not sel.any():
                continue
            s = dict(n=int(sel.sum()))
            for k in ("rubin", "vis", "kl"):
                if k in t:
                    s[f"{k}_median"] = float(np.median(t[k][sel]))
                    if name not in ("amortised", "k1"):
                        dlt = t[k][sel] - nll["amortised"][k][sel]
                        s[f"d_{k}_median"] = float(np.median(dlt))
                        s[f"d_{k}_frac_worse"] = float(np.mean(dlt > 0))
            for side, pre, sc_ in (("rubin", "r", rs), ("vis", "v", vs)):
                if f"{pre}_e1_rg" not in df:
                    continue
                for q in ("e1", "e2"):
                    s[f"{side}_{q}"] = shape_metrics(df[f"{pre}_{q}_rg"].to_numpy(float)[sel],
                                                     obs[f"{pre}_{q}_rg"].to_numpy(float)[sel])
                    if name != "amortised" and not (name == "k1" and side == "rubin"):
                        s[f"{side}_{q}_dm"] = pr.boot_dm(df[f"{pre}_{q}_rg"].to_numpy(float)[sel],
                                                         tabs["amortised"][f"{pre}_{q}_rg"].to_numpy(float)[sel],
                                                         obs[f"{pre}_{q}_rg"].to_numpy(float)[sel], n_boot, rng)
                ok = (df[f"{pre}_ok"].astype(bool) & obs[f"{pre}_ok"].astype(bool)).to_numpy() & sel
                s[f"{side}_size"] = float(np.nanmedian((df[f"{pre}_sigma"] / obs[f"{pre}_sigma"] - 1)[ok])) \
                    if ok.any() else None
                fc = f"{pre}_flux_i" if side == "rubin" else "v_flux"
                f = (df[fc] / obs[fc] - 1).to_numpy(float)[sel]
                s[f"{side}_flux"] = float(np.nanmedian(f)) if np.isfinite(f).any() else None
                s[f"{side}_centroid_arcsec"] = float(np.nanmedian(np.hypot(
                    (df[f"{pre}_cx"] - obs[f"{pre}_cx"]).to_numpy(float)[sel],
                    (df[f"{pre}_cy"] - obs[f"{pre}_cy"]).to_numpy(float)[sel]))) * sc_
            r[g] = s
        res["states"][name] = r
    arrays = dict(rows=np.asarray(brow), snr_i=snr, snr_vis=snr_v,
                  **{f"{k}__{c}": tabs[k][c].to_numpy(float) for k in tabs for c in tabs[k].columns
                     if tabs[k][c].dtype != object},
                  **{f"nll_{k}__{m}": v for k, t in nll.items() for m, v in t.items()})
    return res, arrays


def print_probe(res):
    print(f"\n========== C. C1: amortised vs joint vs VIS-only optimisation ({res['n']} val galaxies; Adam on "
          f"(mu, log var), {res['steps']} steps, lr {res['lr']:g} cosine to a tenth, {res['draws']} draws per step; "
          f"decoders frozen) ==========")
    print("  groups (S/N_i): " + ", ".join(f"{g} {n} (median S/N_VIS {res['snr_vis_median'][g] or float('nan'):.0f})"
                                         for g, n in res["groups"].items()))
    print("  convergence (median objective gain, nats, at step): ")
    for name, c in res["convergence"].items():
        print(f"    {name:9s} " + "  ".join(f"{t}: {v:.1f}" for t, v in c.items()))
    for g in [gg for gg, _, _ in GROUPS] + ["all"]:
        print(f"\n  -- S/N_i group {g} --")
        print(f"  {'state':10s} {'n':>3s} {'NLL_R':>9s} {'dNLL_R':>8s} {'%worse':>6s} {'NLL_VIS':>9s} {'dNLL_VIS':>8s} "
              f"{'KL':>6s}   Rubin: {'m1':>6s} {'m2':>6s} {'rho2':>9s} {'c1':>6s} {'c2':>6s} {'size':>6s} {'flux':>6s} "
              f"{CEN:>5s}   VIS: {'m1':>6s} {'m2':>6s} {'rho2':>9s} {'c1':>6s} {'c2':>6s} {'size':>6s} {'flux':>6s} "
              f"{CEN:>5s}")
        for name, r in res["states"].items():
            s = r.get(g)
            if not s:
                continue

            def side(sd):
                if f"{sd}_e1" not in s:
                    return " " * 58
                return (f"{fm(s[f'{sd}_e1'], 'm'):>6s} {fm(s[f'{sd}_e2'], 'm'):>6s} "
                        f"{fm(s[f'{sd}_e1'], 'rho2', '{:.2f}'):>4s}/{fm(s[f'{sd}_e2'], 'rho2', '{:.2f}'):>4s} "
                        f"{fm(s[f'{sd}_e1'], 'c'):>6s} {fm(s[f'{sd}_e2'], 'c'):>6s} {fm(s, f'{sd}_size'):>6s} "
                        f"{fm(s, f'{sd}_flux'):>6s} {fm(s, f'{sd}_centroid_arcsec', '{:.3f}'):>5s}")
            print(f"  {name:10s} {s['n']:3d} {fm(s, 'rubin_median', '{:.0f}'):>9s} {fm(s, 'd_rubin_median', '{:+.1f}'):>8s} "
                  f"{fm(s, 'd_rubin_frac_worse', '{:.0%}'):>6s} {fm(s, 'vis_median', '{:.0f}'):>9s} "
                  f"{fm(s, 'd_vis_median', '{:+.1f}'):>8s} {fm(s, 'kl_median', '{:.1f}'):>6s}   Rubin: {side('rubin')}"
                  f"   VIS: {side('vis')}")
        for name, r in res["states"].items():
            s = r.get(g) or {}
            dms = [f"{sd} {q} {pr.ci(s.get(f'{sd}_{q}_dm'))}" for sd in ("rubin", "vis") for q in ("e1", "e2")
                   if s.get(f"{sd}_{q}_dm")]
            if dms:
                print(f"    dm vs amortised, {name}: " + "; ".join(dms))


def run(cfg, n=64, steps=400, lr=0.03, draws=4, eval_draws=16, seed=0, refine_dir=None, out=None, n_boot=500,
        gpu=True):
    from dp2_cutouts.deblend import data
    base = data.deblend_dir(cfg) / "diagnostics"
    rdir = Path(refine_dir or base / "posterior_refine")
    out = Path(out or base / "c1_vis_probe")
    out.mkdir(parents=True, exist_ok=True)
    extra = d1_columns(cfg, ALIGN)
    note(f"D1 columns read: {sorted(extra)}")
    res = dict(by_snr=refine_by_snr(cfg, rdir, extra), centroids=centroid_check(cfg, rdir, extra))
    if gpu:
        res["probe"], arrays = probe(cfg, n, steps, lr, draws, eval_draws, seed, extra, n_boot)
        np.savez_compressed(out / "probe_measurements.npz", **arrays)
        print_probe(res["probe"])
    (out / "probe.json").write_text(json.dumps(res, indent=1, default=float))
    note(f"written to {out}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--eval-draws", type=int, default=16)
    ap.add_argument("--refine-dir")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--no-gpu", action="store_true", help="parts A and B only (existing data)")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.n, a.steps, a.lr, a.draws, a.eval_draws, 0, a.refine_dir, a.out, a.boot,
        not a.no_gpu)


if __name__ == "__main__":
    main()
