# orientation_bias.py
# Anna Preto
# AstroDeep Project
# Is the D2 selection bias linked to B's inference bias? (2026-12-01, Anna.) Existing results only, CPU, no model.
# Populations by the VIS orientation of the central relative to the central-companion axis, |dphi| = |phi_VIS -
# theta| folded to [0, 90] deg: parallel (< 30), oblique (30-60), perpendicular (>= 60); |e_VIS| >= 0.1 (orientation
# defined).
#   selection   retention by the read-time selection (d2_keep) per population, on the catalogue-level D2 targets of
#               alignment_origin's Test 1 (their per-patch pickles: catalogue shapes, before / after the selection),
#               and the D1 control of mask_bias.py (real D2 masks on isolated galaxies), when present
#   B errors    D2 test cache of ab_predict (3000 kept unrecognized blends) and the shapes already measured (audit
#               shapes: Euclid, blend, teacher K2; alignment_origin: teacher K1 VIS): per population, RMSE of e (B =
#               mean of the VIS draw shapes), angular error, signed bias and absolute error on e_parallel, gain over the
#               blend (Rubin, the same instrument: B's Rubin draws vs the raw blend), gap to the teacher (VIS: K1)
#   balance     every population reweighted to the pooled distribution of separation, contrast (VIS flux ratio),
#               VIS size, |e_VIS| and log S/N_i (multinomial logistic propensity, weights 1 / p(population | x),
#               trimmed at the 99th percentile); standardised mean differences before / after; effective sizes
#   regression to the mean: e_par,B = s e_par,Eu + a_k (weighted least squares, one slope s common to all: the
#               shrinkage every elongated galaxy undergoes; one offset a_k per population). Under shrinkage alone the
#               a_k are equal (the signed biases differ between populations only through e_par,Eu); a difficulty
#               specific to parallel configurations is a_parallel - a_perpendicular != 0 (bootstrap)
# Not a causal analysis. Outputs <out>/orientation_bias.json and a printed summary.
# Usage: python scripts/inspect/orientation_bias.py <ML config> [--cache DIR] [--out DIR]

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

T0 = time.time()
POPS = (("parallel", 0, 30), ("oblique", 30, 60), ("perpendicular", 60, 90.01))


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def fold(phi, theta):
    return np.degrees(np.abs((phi - theta + np.pi / 2) % np.pi - np.pi / 2))


def population(dphi, ok):
    lab = np.full(len(dphi), -1)
    for k, (_, lo, hi) in enumerate(POPS):
        lab[ok & (dphi >= lo) & (dphi < hi)] = k
    return lab


def wmean_ci(v, w, rng, n_boot=500):
    v, w = np.asarray(v, float), np.asarray(w, float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[m], w[m]
    if len(v) < 5:
        return dict(mean=np.nan, ci=[np.nan, np.nan], n=int(len(v)))
    pt = float(np.sum(w * v) / np.sum(w))
    bs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(v), len(v))
        bs.append(np.sum(w[i] * v[i]) / np.sum(w[i]))
    return dict(mean=pt, ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])], n=int(len(v)))


def wrmse_ci(v, w, rng, n_boot=500):
    r = wmean_ci(np.asarray(v, float) ** 2, w, rng, n_boot)
    return dict(rmse=float(np.sqrt(r["mean"])) if np.isfinite(r["mean"]) else np.nan,
                ci=[float(np.sqrt(max(x, 0))) for x in r["ci"]], n=r["n"])


def propensity_weights(X, lab, n_cls, iters=2000, lr=0.5, l2=1e-3):
    # multinomial logistic regression on standardised covariates (gradient descent), weights 1 / p(own class | x)
    ok = (lab >= 0) & np.all(np.isfinite(X), 1)
    Xs = np.zeros_like(X)
    mu, sd = X[ok].mean(0), X[ok].std(0) + 1e-9
    Xs[ok] = (X[ok] - mu) / sd
    A = np.c_[np.ones(ok.sum()), Xs[ok]]
    Y = np.eye(n_cls)[lab[ok]]
    W = np.zeros((A.shape[1], n_cls))
    for _ in range(iters):
        Z = A @ W
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        W -= lr * (A.T @ (P - Y) / len(A) + l2 * W)
    Z = A @ W
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(1, keepdims=True)
    w = np.full(len(lab), np.nan)
    w[ok] = 1.0 / np.clip(P[np.arange(len(P)), lab[ok]], 1e-6, None)
    cap = np.nanpercentile(w, 99)
    return np.minimum(w, cap), ok


def smd(X, lab, w, names):
    # standardised mean differences of each population against the pooled sample (weighted or not)
    out = {}
    ok = lab >= 0
    for j, nm in enumerate(names):
        x = X[:, j]
        m = ok & np.isfinite(x)
        sd = np.nanstd(x[m]) + 1e-12
        pooled = np.nanmean(x[m])
        out[nm] = {POPS[k][0]: float((np.sum(w[m & (lab == k)] * x[m & (lab == k)]) / max(np.sum(w[m & (lab == k)]), 1e-12)
                                      - pooled) / sd) for k in range(len(POPS))}
    return out


# ----------------------------------------------------------------------------- selection retention
def retention(cfg, t1_dir, rng):
    import pandas as pd

    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs.store import Store
    files = sorted(glob.glob(str(Path(t1_dir) / "test1_patches" / "*.pkl")))
    parts = [pd.read_pickle(f) for f in files]
    parts = [p for p in parts if isinstance(p, pd.DataFrame) and len(p)]
    if not parts:
        return dict(missing=f"no catalogue-level targets in {t1_dir}/test1_patches")
    T = pd.concat(parts, ignore_index=True)
    st = Store(cfg.dataset_dir("d2"), list(dict.fromkeys(list(data.train_columns(cfg, "d2")) + [
        "group_id", "euclid_object_id", "split", "n_rubin_in_group", "rc_offset_x_px", "rc_offset_y_px"])), shared=True)
    meta = st.meta
    keep, _ = data.d2_keep(cfg, meta)
    key = lambda df: df["group_id"].astype(str) + "|" + df["euclid_object_id"].astype("int64").astype(str)  # noqa: E731
    centred, kept = set(), set()
    for sp in ("train", "val", "test"):
        r = data.d2_rows(meta, sp, cfg["deblend"]["d2_centering"], None)
        centred |= set(key(meta.iloc[r]))
        kept |= set(key(meta.iloc[r[keep[r]]]))
    kT = key(T)
    is_c = kT.isin(centred).to_numpy()
    is_k = kT.isin(kept).to_numpy()
    phi = np.radians(T["theta_cat_deg"].to_numpy(float))
    ax = np.arctan2(T["dy"].to_numpy(float), T["dx"].to_numpy(float))
    q = T["q_cat"].to_numpy(float)
    e = (1 - q ** 2) / (1 + q ** 2)
    lab = population(fold(phi, ax), np.isfinite(e) & (e >= 0.1))
    sep = np.hypot(T["dx"], T["dy"]).to_numpy(float) * 0.2
    from ab_common import wilson
    out = dict(source="catalogue-level D2 targets of alignment_origin Test 1 (Rubin-centred stage -> read-time "
                      "selection), catalogue shapes", n_centred=int(is_c.sum()), by_population={})
    for k, (nm, _, _) in enumerate(POPS):
        r = {}
        for sname, s in (("all", np.ones(len(T), bool)), ("sep<1\"", sep < 1.0)):
            m = is_c & (lab == k) & s
            p, lo, hi = wilson(int((m & is_k).sum()), int(m.sum()))
            r[sname] = dict(n_before=int(m.sum()), n_kept=int((m & is_k).sum()), retention=float(p), ci=[float(lo), float(hi)])
        out["by_population"][nm] = r
    return out


# ----------------------------------------------------------------------------- B errors
def errors(cache, split, rng):
    import audit_frugal as af
    keys = ("rows", "pos_t_r", "pos_p_r", "sep_arcsec", "meta_snr_i", "meta_euclid_vis_mag", "meta_partner_vis_mag",
            "cal_vis_B_e1_rg", "cal_vis_B_e2_rg", "cal_rubin_B_e1_rg", "cal_rubin_B_e2_rg")
    c = af.load(cache, "d2", split, keys)
    if c is None:
        return None
    pa = Path(cache).parent / "audit_frugal" / f"shapes_d2_{split}.npz"
    pv = Path(cache).parent / "alignment_origin" / f"shapes_vis_d2_{split}.npz"
    if not pa.exists():
        return dict(missing=f"{pa} (audit_frugal shapes)")
    za = np.load(pa)
    if not np.array_equal(za["rows"], c["rows"]):
        return dict(missing="audit shapes for other rows")
    zv = np.load(pv) if pv.exists() else None
    if zv is not None and not np.array_equal(zv["rows"], c["rows"]):
        zv = None

    def pair(z, nm):
        e1, e2 = z[f"{nm}__e1_rg"].astype(float), z[f"{nm}__e2_rg"].astype(float)
        bad = ~(np.hypot(e1, e2) < 1)
        return np.where(bad, np.nan, e1), np.where(bad, np.nan, e2)

    def draws(side):
        a = [np.where(np.abs(c[f"cal_{side}_B_{q}"]) < 1, c[f"cal_{side}_B_{q}"], np.nan) for q in ("e1_rg", "e2_rg")]
        with np.errstate(all="ignore"):
            return np.nanmean(a[0], 1), np.nanmean(a[1], 1)
    E = dict(euclid=pair(za, "euclid"), blend=pair(za, "blend"), teacher_k2=pair(za, "teacher"),
             B_vis=draws("vis"), B_rubin=draws("rubin"))
    if zv is not None:
        E["teacher_k1"] = pair(zv, "teacherK1")
    dv = c["pos_p_r"] - c["pos_t_r"]
    th = np.arctan2(dv[:, 1], dv[:, 0])
    size = za["euclid__sigma"].astype(float) if "euclid__sigma" in za.files else np.full(len(th), np.nan)
    return c, E, th, size


def analyse(c, E, th, size, rng):
    eu1, eu2 = E["euclid"]
    e_eu = np.hypot(eu1, eu2)
    phi_eu = 0.5 * np.arctan2(eu2, eu1)
    lab = population(fold(phi_eu, th), np.isfinite(e_eu) & (e_eu >= 0.1))
    c2, s2 = np.cos(2 * th), np.sin(2 * th)
    par = lambda e: e[0] * c2 + e[1] * s2  # noqa: E731
    fr = 10 ** (-0.4 * (c["meta_partner_vis_mag"] - c["meta_euclid_vis_mag"]))
    X = np.stack([c["sep_arcsec"].astype(float), np.log10(np.clip(fr, 1e-3, None)), np.log(np.clip(size, 1e-3, None)),
                  e_eu, np.log10(np.clip(c["meta_snr_i"].astype(float), 1e-3, None))], 1)
    names = ["separation", "log contrast", "log VIS size", "|e_VIS|", "log S/N_i"]
    w, okw = propensity_weights(X, lab, len(POPS))
    ones = np.where(lab >= 0, 1.0, np.nan)
    balance = dict(smd_before=smd(X, lab, np.ones(len(lab)), names), smd_after=smd(X, lab, np.nan_to_num(w), names),
                   effective_n={POPS[k][0]: float(np.nansum(w[lab == k]) ** 2 / max(np.nansum(w[lab == k] ** 2), 1e-12))
                                for k in range(len(POPS))},
                   n={POPS[k][0]: int((lab == k).sum()) for k in range(len(POPS))})
    eb, er = E["B_vis"], E["B_rubin"]
    ep_eu, ep_b = par(E["euclid"]), par(eb)
    d_vec = np.hypot(eb[0] - eu1, eb[1] - eu2)
    phi_b = 0.5 * np.arctan2(eb[1], eb[0])
    ang = np.where((np.hypot(*eb) >= 0.1) & (e_eu >= 0.1), fold(phi_b, phi_eu), np.nan)
    gain = np.hypot(E["blend"][0] - eu1, E["blend"][1] - eu2) ** 2 - np.hypot(er[0] - eu1, er[1] - eu2) ** 2
    tk = E.get("teacher_k1", E["teacher_k2"])
    gap = np.hypot(eb[0] - tk[0], eb[1] - tk[1])
    okf = (lab >= 0) & np.isfinite(ep_b) & np.isfinite(ep_eu) & np.isfinite(w)

    def ancova(idx):
        A = np.c_[ep_eu[idx], np.eye(len(POPS))[lab[idx]]]
        sw = np.sqrt(w[idx])
        return np.linalg.lstsq(A * sw[:, None], ep_b[idx] * sw, rcond=None)[0]
    idx = np.flatnonzero(okf)
    coef = ancova(idx)
    bs = np.array([ancova(rng.choice(idx, len(idx))) for _ in range(300)])
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]  # noqa: E731
    fit = dict(slope=float(coef[0]), m=float(coef[0] - 1), slope_ci=ci(bs[:, 0]),
               offsets={POPS[k][0]: dict(value=float(coef[1 + k]), ci=ci(bs[:, 1 + k])) for k in range(len(POPS))},
               parallel_minus_perpendicular=dict(value=float(coef[1] - coef[3]), ci=ci(bs[:, 1] - bs[:, 3])),
               oblique_minus_perpendicular=dict(value=float(coef[2] - coef[3]), ci=ci(bs[:, 2] - bs[:, 3])))
    resid = ep_b - (coef[0] * ep_eu)
    out = dict(balance=balance, common_slope_fit=fit, by_population={})
    for k, (nm, _, _) in enumerate(POPS):
        m = lab == k
        r = {}
        for wl, ww in (("raw", ones), ("reweighted", w)):
            r[wl] = dict(rmse_e=wrmse_ci(d_vec[m], ww[m], rng), angular_error_deg=wmean_ci(ang[m], ww[m], rng),
                         e_par_euclid=wmean_ci(ep_eu[m], ww[m], rng), e_par_B=wmean_ci(ep_b[m], ww[m], rng),
                         signed_bias_e_par=wmean_ci((ep_b - ep_eu)[m], ww[m], rng),
                         abs_error_e_par=wmean_ci(np.abs(ep_b - ep_eu)[m], ww[m], rng),
                         gain_over_blend_mse_rubin=wmean_ci(gain[m], ww[m], rng),
                         gap_to_teacher=wrmse_ci(gap[m], ww[m], rng),
                         offset_after_shrinkage=wmean_ci(resid[m], ww[m], rng))
        out["by_population"][nm] = r
    return out


def run(cfg, cache=None, out=None, split="test", t1=None, seed=0):
    from dp2_cutouts.deblend import data
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    cache = Path(cache or base / "ab_eval_3000")
    outd = Path(out or base / "orientation_bias")
    outd.mkdir(parents=True, exist_ok=True)
    res = dict(note="association only, not a causal analysis",
               populations={nm: [lo, hi] for nm, lo, hi in POPS})
    try:
        res["selection_retention_d2_catalogue"] = retention(cfg, Path(t1 or base / "alignment_origin_t1"), rng)
    except Exception as ex:                      # noqa: BLE001
        res["selection_retention_d2_catalogue"] = dict(error=repr(ex))
    mb = base / "mask_bias" / "mask_bias.json"
    if mb.exists():
        res["selection_retention_d1_control"] = json.loads(mb.read_text()).get("selection_by_orientation")
    note("selection retention done")
    e = errors(cache, split, rng)
    if e is None or isinstance(e, dict):
        res["b_errors"] = e or dict(missing=f"no D2 {split} cache")
    else:
        res["b_errors"] = analyse(*e, rng)
    note("B errors done")
    (outd / "orientation_bias.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    note(f"written to {outd}")
    return res


def _ci(o, fm="{:+.3f}"):
    if not o or "mean" not in o or not np.isfinite(o["mean"]):
        return "-"
    return (fm + " [" + fm + "," + fm + "]").format(o["mean"], *o["ci"])


def print_res(res):
    s = res.get("selection_retention_d2_catalogue", {})
    print("\n========== selection: retention by the read-time selection (D2 catalogue) ==========")
    if "by_population" in s:
        for nm, r in s["by_population"].items():
            print(f"  {nm:13s} " + " | ".join(f"{k}: {v['n_kept']}/{v['n_before']} = {v['retention']:.3f} "
                                              f"[{v['ci'][0]:.3f},{v['ci'][1]:.3f}]" for k, v in r.items()))
    else:
        print(f"  {s}")
    d1 = res.get("selection_retention_d1_control")
    if d1:
        print("  D1 control (real D2 masks): " + " | ".join(
            f"{sn} " + ", ".join(f"{b}: {v['selected']['frac']:.2f}" for b, v in r.items()) for sn, r in d1.items()))
    b = res.get("b_errors", {})
    if "by_population" not in b:
        print(f"\nB errors: {b}")
        return
    bal = b["balance"]
    print(f"\n========== B errors by population (n {bal['n']}, effective n after reweighting "
          f"{ {k: round(v) for k, v in bal['effective_n'].items()} }) ==========")
    print("  standardised mean differences vs pooled, before -> after reweighting:")
    for nm in bal["smd_before"]:
        print(f"    {nm:14s} " + ", ".join(f"{p} {bal['smd_before'][nm][p]:+.2f} -> {bal['smd_after'][nm][p]:+.2f}"
                                          for p in bal["smd_before"][nm]))
    f = b["common_slope_fit"]
    print(f"  common-slope fit e_par,B = s e_par,Eu + a_k (reweighted): s {f['slope']:.3f} [{f['slope_ci'][0]:.3f},"
          f"{f['slope_ci'][1]:.3f}] (m {f['m']:+.3f}); offsets " + ", ".join(
              f"{k} {v['value']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]" for k, v in f["offsets"].items()))
    for k in ("parallel_minus_perpendicular", "oblique_minus_perpendicular"):
        v = f[k]
        print(f"  {k}: {v['value']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]")
    for nm, r in b["by_population"].items():
        for wl in ("raw", "reweighted"):
            x = r[wl]
            print(f"  {nm:13s} {wl:10s} RMSE e {x['rmse_e']['rmse']:.3f} | angle {_ci(x['angular_error_deg'], '{:.1f}')} deg | "
                  f"e_par Eu {_ci(x['e_par_euclid'])} B {_ci(x['e_par_B'])} | bias {_ci(x['signed_bias_e_par'])} "
                  f"|abs| {_ci(x['abs_error_e_par'])} | gain vs blend (MSE) {_ci(x['gain_over_blend_mse_rubin'])} | "
                  f"to teacher {x['gap_to_teacher']['rmse']:.3f} | offset after shrinkage {_ci(x['offset_after_shrinkage'])}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--split", default="test")
    ap.add_argument("--t1")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.cache, a.out, a.split, a.t1)


if __name__ == "__main__":
    main()
