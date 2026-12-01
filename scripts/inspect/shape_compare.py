# shape_compare.py
# Anna Preto
# AstroDeep Project
# Common evaluation of B, B-Oracle and NoRecon-CFM (2026-12-01, Anna) on the same validation galaxies, in the space of
# the central's VIS ellipticity:
#   reference   the observed VIS adaptive-moment distortion of the central (e1_vis, e2_vis of the D1 / D2 metadata,
#               valid measurements only: hsm_vis_ok, finite, |e| < 1), NoRecon's training target;
#   B, Oracle   k_cal single draws per galaxy (latents decoded by K1's VIS decoder), the same adaptive moments measured
#               on each draw by ab_predict (cal_vis_B_e1 / _e2; a run of ab_predict with deblend.runs.B = the oracle
#               run for B-Oracle, with the true geometry);
#   NoRecon     draws of (e1, e2) from its 2-D flow (--predict: written here, on the rows of the reference cache).
# The point estimate is the MEAN OF THE DRAWS' ELLIPTICITIES (never the ellipticity of a mean image); every model uses
# the same number of draws per galaxy (--k, the first ones), draws with |e| >= 1 left out (non-physical: counted).
# Metrics: R^2, rho^2, RMSE, m, c of e1 / e2; by S/N_i, separation, contrast (VIS flux ratio companion / central) and
# size / PSF (resolution_i); shrinkage (std of the estimates / std of the reference, median |e| ratio); contamination
# by the companion: e_parallel = e1 cos 2 phi + e2 sin 2 phi on the central -> companion axis phi, its bias against
# the reference, and cos 2 (theta - phi); coverage of the reference by the central 50 / 68 / 90 / 95 % intervals of
# the draws (per component); energy score of the 2-D draws against the reference; paired bootstrap differences
# against B. Note: B's and the Oracle's draws are noiseless decoded images, NoRecon's draws model the observed (noisy)
# ellipticity: their coverages are not on the same footing (B's intervals lack the measurement noise).
# Usage: python scripts/inspect/shape_compare.py <ML config> --b DIR_B --o DIR_ORACLE --n DIR_NORECON [--predict]
#        (--predict: NoRecon's draws first, deblend.runs.norecon, GPU)

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import central_shapes as cs  # noqa: E402

T0 = time.time()
SETS = (("d2", "val"), ("d1", "test"))
COV = (0.50, 0.68, 0.90, 0.95)
RES_EDGES = (0, 0.3, 0.5, 0.7, 1e9)


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


# ----------------------------------------------------------------------------- NoRecon draws
def predict_norecon(cfg, ref_dir, out, k=64, nfe=40, method="heun", chunk=64, sets=SETS):
    from keras import ops

    from dp2_cutouts.deblend import data, train
    rd = train.run_dir(cfg, "norecon")
    if not (rd / "DONE").exists():
        raise RuntimeError(f"NoRecon-CFM not finished: {rd}")
    s = json.loads((rd / "run.json").read_text())["settings"]
    st = train.load_student(cfg, "norecon", rd, 2, s)
    import keras
    seed = keras.random.SeedGenerator(int(cfg["deblend"]["seed"]))
    out.mkdir(parents=True, exist_ok=True)
    for dset, sp in sets:
        p = ac.cache_path(ref_dir, dset, sp)
        if not p.exists():
            continue
        rows = np.load(p)["rows"]
        cls, fields, key = (data.D2Batches, ("blend",), "x") if dset == "d2" else (data.D1Batches, ("rubin",), "r")
        ds = cls(cfg, sp, int(chunk), False, indices=rows, fields=fields)
        draws = []
        for bi in range(len(ds)):
            x, _ = ds[bi]
            z = st.sample(x[f"{key}_in"], x.get(f"{key}_psf"), int(k), int(nfe), method, seed)
            draws.append(np.asarray(ops.convert_to_numpy(z), np.float32))
        e = np.concatenate(draws)
        np.savez_compressed(out / f"norecon_{dset}_{sp}.npz", rows=rows, e=e, k=k, nfe=nfe, method=method)
        note(f"NoRecon {dset} {sp}: {len(rows)} galaxies x {k} draws, non-physical {np.mean(np.hypot(*e.T) >= 1):.4f}")


# ----------------------------------------------------------------------------- inputs
def reference(cfg, dset, rows):
    from dp2_cutouts.deblend import data
    st = data.Store(cfg.dataset_dir(dset), data.SHAPE_COLUMNS + ("resolution_i", "snr_i"), shared=True)
    e = data.shape_targets_of(st.meta)[rows]
    m = st.meta.iloc[rows]
    g = lambda k: m[k].to_numpy(float) if k in m else np.full(len(m), np.nan)  # noqa: E731
    return e[:, 0].astype(float), e[:, 1].astype(float), g("resolution_i"), g("snr_i")


def cache_draws(c, run="B", k=16):
    e1, e2 = c[f"cal_vis_{run}_e1"].astype(float)[:, :k], c[f"cal_vis_{run}_e2"].astype(float)[:, :k]
    bad = ~(np.hypot(e1, e2) < 1)
    return np.stack([np.where(bad, np.nan, e1), np.where(bad, np.nan, e2)], -1), float(np.mean(bad))


def norecon_draws(z, k=16):
    e = np.asarray(z, float)[:, :k]
    bad = ~(np.hypot(e[..., 0], e[..., 1]) < 1)
    return np.where(bad[..., None], np.nan, e), float(np.mean(bad))


# ----------------------------------------------------------------------------- metrics
def coverage(D, y):
    out = {}
    for j, q in enumerate(("e1", "e2")):
        dd, x = D[..., j], y[:, j]
        ok = np.isfinite(x) & (np.isfinite(dd).sum(1) >= min(8, dd.shape[1]))
        res = dict(n=int(ok.sum()))
        if not ok.any():
            out[q] = res
            continue
        for c in COV:
            lo, hi = np.nanpercentile(dd[ok], [50 * (1 - c), 50 * (1 + c)], axis=1)
            res[f"cov{int(round(100 * c))}"] = float(np.mean((x[ok] >= lo) & (x[ok] <= hi)))
        out[q] = res
    return out


def energy_scores(D, y):
    # per galaxy: mean |d_i - y| - 1/(2 K'(K'-1)) sum_{i != j} |d_i - d_j| over its K' valid draws (>= 2)
    es = np.full(len(y), np.nan)
    for g in range(len(y)):
        d = D[g][np.all(np.isfinite(D[g]), 1)]
        if len(d) < 2 or not np.all(np.isfinite(y[g])):
            continue
        fit = np.mean(np.hypot(*(d - y[g]).T))
        pd = np.hypot(d[:, None, 0] - d[None, :, 0], d[:, None, 1] - d[None, :, 1])
        es[g] = fit - pd.sum() / (2 * len(d) * (len(d) - 1))
    return es


def boot_mean(v, rng, n_boot):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 10:
        return None
    b = [np.mean(v[rng.integers(0, len(v), len(v))]) for _ in range(int(n_boot))]
    return dict(value=float(np.mean(v)), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], n=int(len(v)))


def alignment(est, phi):
    c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
    epar = est[:, 0] * c2 + est[:, 1] * s2
    with np.errstate(all="ignore"):
        cos2 = epar / np.hypot(est[:, 0], est[:, 1])
    return epar, cos2


def analyse(name_draws, y, info, dset, rng, n_boot):
    # name_draws: {model: (draws (N, K, 2), non-physical fraction)}; y (N, 2) reference; info: snr, res, sep, fr, phi
    ok = np.all(np.isfinite(y), 1)
    res = dict(n=int(len(y)), n_reference_valid=int(ok.sum()), models={}, paired={})
    est = {m: np.nanmean(D, axis=1) for m, (D, _) in name_draws.items()}
    bins = [("snr_i", info["snr"], cs.SNR_EDGES), ("resolution_i", info["res"], RES_EDGES)]
    if dset == "d2":
        bins += [("separation", info["sep"], cs.SEP_EDGES), ("contrast", info["fr"], cs.FR_EDGES)]
    es = {}
    for m, (D, bad) in name_draws.items():
        e = est[m]
        r = dict(nonphysical_draw_frac=bad,
                 all={q: cs.metrics(e[:, j], y[:, j]) for j, q in enumerate(("e1", "e2"))})
        for bname, v, edges in bins:
            r[bname] = cs.binned(lambda s, e=e: {q: cs.metrics(e[s, j], y[s, j]) for j, q in enumerate(("e1", "e2"))},
                                 v, edges)
        both = ok & np.all(np.isfinite(e), 1)
        r["shrinkage"] = dict(
            std_ratio=[float(np.std(e[both, j]) / np.std(y[both, j])) for j in (0, 1)],
            median_abs_e_ratio=float(np.median(np.hypot(*e[both].T)) / np.median(np.hypot(*y[both].T))))
        r["coverage"] = coverage(D, y)
        es[m] = energy_scores(D, y)
        r["energy_score"] = boot_mean(es[m], rng, n_boot)
        if dset == "d2":
            ep, c2 = alignment(e, info["phi"])
            ept, c2t = alignment(y, info["phi"])
            r["contamination"] = {s_: dict(e_par=boot_mean(ep[sel], rng, n_boot),
                                           e_par_reference=boot_mean(ept[sel], rng, n_boot),
                                           e_par_bias=boot_mean((ep - ept)[sel], rng, n_boot),
                                           cos2=boot_mean(c2[sel], rng, n_boot),
                                           cos2_reference=boot_mean(c2t[sel], rng, n_boot))
                                  for s_, sel in (("all", np.ones(len(y), bool)), ("sep<1\"", info["sep"] < 1.0))}
        res["models"][m] = r
    for m in est:
        if m == "B":
            continue
        pr = {q: cs.paired(est[m][:, j], est["B"][:, j], y[:, j], n_boot, rng) for j, q in enumerate(("e1", "e2"))}
        pr["energy_score"] = boot_mean(es[m] - es["B"], rng, n_boot)
        if dset == "d2":
            ep_m, _ = alignment(est[m], info["phi"])
            ep_b, _ = alignment(est["B"], info["phi"])
            ept, _ = alignment(y, info["phi"])
            pr["abs_e_par_error"] = boot_mean(np.abs(ep_m - ept) - np.abs(ep_b - ept), rng, n_boot)
        res["paired"][f"{m}-B"] = pr
    return res


def run(cfg, b, o=None, n=None, out=None, k=16, n_boot=300, seed=0, sets=SETS, extra=()):
    # extra: (name, cache directory, student key) of more models on the same rows (2026-12-01: A, DebVAder-Real)
    from pathlib import Path
    rng = np.random.default_rng(seed)
    out = Path(out or b) / "shape_compare"
    out.mkdir(parents=True, exist_ok=True)
    allres = {}
    for dset, sp in sets:
        pb = ac.cache_path(b, dset, sp)
        if not pb.exists():
            continue
        cb = dict(np.load(pb))
        rows = cb["rows"]
        models = {"B": cache_draws(cb, "B", k)}
        if o is not None and ac.cache_path(o, dset, sp).exists():
            co = dict(np.load(ac.cache_path(o, dset, sp)))
            if not np.array_equal(co["rows"], rows):
                raise RuntimeError(f"{dset} {sp}: the oracle cache holds other galaxies than B's")
            models["Oracle"] = cache_draws(co, "B", k)
        if n is not None and (Path(n) / f"norecon_{dset}_{sp}.npz").exists():
            cn = np.load(Path(n) / f"norecon_{dset}_{sp}.npz")
            if not np.array_equal(cn["rows"], rows):
                raise RuntimeError(f"{dset} {sp}: the NoRecon draws are on other galaxies than B's")
            models["NoRecon"] = norecon_draws(cn["e"], k)
        for name, dx, key in extra:
            if ac.cache_path(dx, dset, sp).exists():
                cx = dict(np.load(ac.cache_path(dx, dset, sp)))
                if not np.array_equal(cx["rows"], rows):
                    raise RuntimeError(f"{dset} {sp}: {name}'s cache holds other galaxies than B's")
                models[name] = cache_draws(cx, key, k)
        e1, e2, resol, snr = reference(cfg, dset, rows)
        y = np.stack([e1, e2], 1)
        info = dict(snr=snr, res=resol)
        if dset == "d2":
            info.update(sep=cb["sep_arcsec"].astype(float), phi=cb["angle"].astype(float),
                        fr=10 ** (-0.4 * (cb["meta_partner_vis_mag"].astype(float) -
                                          cb["meta_euclid_vis_mag"].astype(float))))
        allres[f"{dset}_{sp}"] = analyse(models, y, info, dset, rng, n_boot)
        note(f"{dset} {sp}: {len(rows)} galaxies, models {list(models)}")
    (out / "shape_compare.json").write_text(json.dumps(allres, indent=1, default=float))
    print_res(allres)
    note(f"written to {out}")
    return allres


def _ci(o, fm="{:+.3f}"):
    if not o:
        return "-"
    return fm.format(o["value"]) + " [" + fm.format(o["ci"][0]) + ", " + fm.format(o["ci"][1]) + "]"


def print_res(allres):
    f = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:+.3f}"  # noqa: E731
    for key, r in allres.items():
        print(f"\n========== {key}: {r['n']} galaxies ({r['n_reference_valid']} valid VIS references); point estimate "
              f"= mean of the draws' ellipticities ==========")
        for m, x in r["models"].items():
            a = x["all"]
            print(f"  {m:8s} " + " | ".join(f"{q}: R2 {f(a[q].get('R2'))} rho2 {f(a[q].get('rho2'))} RMSE "
                                             f"{f(a[q].get('rmse'))} m {f(a[q].get('m'))} c {f(a[q].get('c'))}"
                                             for q in ("e1", "e2"))
                  + f" | non-physical draws {x['nonphysical_draw_frac']:.4f}")
            print(f"           m by S/N: " + "  ".join(f"{b_} {f(v['e1'].get('m'))}/{f(v['e2'].get('m'))}"
                                                     for b_, v in x["snr_i"].items()))
            sh = x["shrinkage"]
            print(f"           shrinkage: std ratio {sh['std_ratio'][0]:.3f}/{sh['std_ratio'][1]:.3f}, median |e| ratio "
                  f"{sh['median_abs_e_ratio']:.3f} | ES {_ci(x['energy_score'])}")
            cv = x["coverage"]
            print("           coverage e1/e2: " + "  ".join(f"{c_} {cv['e1'][c_]:.3f}/{cv['e2'][c_]:.3f}"
                                                         for c_ in ("cov50", "cov68", "cov90", "cov95")))
            if "contamination" in x:
                for s_, v in x["contamination"].items():
                    print(f"           {s_:6s} e_par {_ci(v['e_par'])} (reference {_ci(v['e_par_reference'])}), bias "
                          f"{_ci(v['e_par_bias'])}, cos2 {_ci(v['cos2'])} (reference {_ci(v['cos2_reference'])})")
        for pk, pv in r["paired"].items():
            print(f"  {pk}: " + " | ".join(
                f"{q} dR2 {_ci(pv[q]['R2'] if pv[q] else None)} dRMSE {_ci(pv[q]['rmse'] if pv[q] else None)}"
                for q in ("e1", "e2")) + f" | dES {_ci(pv['energy_score'])}"
                + (f" | d|e_par err| {_ci(pv.get('abs_e_par_error'))}" if "abs_e_par_error" in pv else ""))


def main():
    from pathlib import Path

    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--b", required=True, help="ab_predict cache of B (adaptive moments of the draws)")
    ap.add_argument("--o", help="ab_predict cache of B-Oracle (deblend.runs.B = the oracle run), same rows")
    ap.add_argument("--n", help="folder of NoRecon's draws (norecon_<set>.npz)")
    ap.add_argument("--predict", action="store_true", help="draw NoRecon's samples first (GPU)")
    ap.add_argument("--k", type=int, default=16, help="draws per galaxy for every model (the first ones)")
    ap.add_argument("--k-predict", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--extra", nargs="*", default=[], help="NAME=DIR:KEY, e.g. A=.../ab_eval_ABam:A")
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, a.set)
    if a.predict:
        predict_norecon(cfg, Path(a.b), Path(a.n), k=a.k_predict)
    extra = [(e.split("=", 1)[0],) + tuple(e.split("=", 1)[1].rsplit(":", 1)) for e in a.extra]
    run(cfg, a.b, a.o, a.n, a.out, a.k, a.n_boot, extra=extra)


if __name__ == "__main__":
    main()
