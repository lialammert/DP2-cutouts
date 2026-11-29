# true_psf_regauss.py
# Anna Preto
# AstroDeep Project
# Does the Gaussian PSF of our REGAUSS measurements (shapes.gaussian_psf_image, built from the catalogue PSF moments)
# contribute to the shape biases of the Rubin VAEs? (2026-11-29, after d4_equivariance.py and psf_leakage.py.)
# CPU only, nothing trained, the datasets are only read. Three steps:
#   1. export (Jean Zay): the galaxies of the D4 / PSF-leakage diagnostics (latent_refine_test.select_rows: 128 val
#      at S/N_i >= 100, seed 0); the i-band observation, its validity and the reconstructions at mu of both VAEs
#      (CPU forward: these images were not kept by the earlier diagnostics), written to inputs.npz with the REGAUSS
#      shapes measured with the Gaussian PSF (checked against psf_leakage.npz when it exists); targets.csv (object_id,
#      tract, patch, x_tract, y_tract, stamp origin: no pixels) for the platform.
#   2. on the Rubin Science Platform: scripts/rsp/fetch_psf_models.py targets.csv psf_models_i.npz (the deep_coadd.psf
#      component only), the file brought back next to inputs.npz.
#   3. compare (Jean Zay):
#      checks of the PSF models: normalisation, size of the kernel, centring of the kernel, position of the stellar
#        image against x_tract / y_tract (the stamp is cut at floor(x + 0.5) in the same tract frame), HSM size and
#        e1 / e2 of the model against the catalogue PSF moments (slopes ~ +1: same orientation and sampling; a
#        negative e2 slope = a flipped axis, a negative e1 slope with a positive e2 one = a transposed array), radial
#        profile and flux beyond 3 sigma against the Gaussian;
#      REGAUSS (galsim.hsm.EstimateShear, the settings of shapes.shapes) of the observation and of both
#        reconstructions with the true PSF model, against the Gaussian; on the galaxies valid in every measurement:
#        m, c, R^2 of e_rec against e_obs per component, PSF representation and model (e_rec and e_obs measured with
#        the same PSF), paired bootstrap intervals of true - Gaussian and of flat8 - original, the relation between
#        e_obs measured with the two PSFs; HSM failure rates (and messages) on all galaxies;
#      figure, json, W&B (group diagnostics).
# Usage: JAX_PLATFORMS=cpu python scripts/inspect/true_psf_regauss.py config/ml_jeanzay.yaml export [--out DIR]
#        python scripts/inspect/true_psf_regauss.py config/ml_jeanzay.yaml compare [--psf FILE] [--out DIR]
# (DIR default <deblend>/diagnostics/true_psf; FILE default DIR/psf_models_i.npz.)

import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ORIGINAL_COLOR, NEW_COLOR = "#257de0", "#f47230"     # categorical slots 1 and 2 (dataviz default palette)
IMAGES = ("obs", "original", "new")
PSFS = ("gauss", "true")
TARGET_COLUMNS = ("object_id", "tract", "patch", "x_tract", "y_tract")


def note(msg):
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        rss = float("nan")
    print(f"[{time.time() - T0:6.1f} s, peak {rss:5.1f} GB] {msg}", flush=True)


def out_dir(cfg, out):
    from dp2_cutouts.deblend import data
    p = Path(out or (data.deblend_dir(cfg) / "diagnostics" / "true_psf"))
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- REGAUSS with a given PSF image
def regauss(img, valid, psf_img):
    # The REGAUSS call of shapes.shapes with an explicit PSF image: e1, e2, ok, error message.
    import galsim
    try:
        gi = galsim.Image(np.ascontiguousarray(img, np.float64), scale=1.0)
        bad = galsim.Image((~np.asarray(valid, bool)).astype(np.int32), scale=1.0)
        pi = galsim.Image(np.ascontiguousarray(psf_img, np.float64), scale=1.0)
        r = galsim.hsm.EstimateShear(gi, pi, badpix=bad, shear_est="REGAUSS", strict=False)
        if r.error_message:
            return np.nan, np.nan, False, str(r.error_message)[:120]
        return float(r.corrected_e1), float(r.corrected_e2), True, ""
    except Exception as e:  # noqa: BLE001 - a failed measurement is recorded as such
        return np.nan, np.nan, False, f"{type(e).__name__}: {e}"[:120]


def gaussian_psfs(sig_px, pe1, pe2):
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    return [gaussian_psf_image(s, a, b) for s, a, b in zip(sig_px, pe1, pe2)]


def measure_all(imgs, valid, psfs):
    # imgs {name: (N, n, n)}, valid (N, n, n), psfs list of N images -> {name: dict(e (N, 2), ok, err)}.
    out = {}
    for name, a in imgs.items():
        r = [regauss(a[i], valid[i], psfs[i]) for i in range(len(a))]
        out[name] = dict(e=np.array([[q[0], q[1]] for q in r], float), ok=np.array([q[2] for q in r], bool),
                         err=np.array([q[3] for q in r]))
    return out


# ----------------------------------------------------------------------------- 1. export
def export(cfg, ref="dbl2_rubin_vae", new="dbl2_rubin_vae_flat8", n=128, min_snr=100.0, seed=0, out=None):
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs import common
    from latent_refine_test import load_rubin_vae, select_rows
    out = out_dir(cfg, out)
    import pyarrow.parquet as pq
    names = set(pq.read_schema(cfg.dataset_dir("d1") / "meta.parquet").names)
    missing = [c for c in TARGET_COLUMNS if c not in names]
    if missing:
        raise RuntimeError(f"D1 metadata has no {missing}: the PSF models cannot be located")
    extra = list(TARGET_COLUMNS) + [c for c in ("ra", "dec") if c in names]
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"] + data.psf_columns(cfg) + extra))
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    keep, _ = data.d1_keep(cfg, st.meta)
    rows, _ = select_rows(st.meta, keep, ((float(min_snr), 1e9),), int(n), seed)
    x, _ = data.D1Batches(cfg, "val", len(rows), False, indices=rows, fields=("rubin",), meta_columns=cols)[0]
    mrows = st.meta.iloc[rows].reset_index(drop=True)
    note(f"{len(rows)} val galaxies at S/N_i >= {min_snr:g} read (the galaxies of d4_equivariance / psf_leakage)")
    ib = list(cfg["rubin"]["bands"]).index("i")
    valid = np.asarray(x["r_w"])[..., ib] > 0
    imgs = dict(obs=np.asarray(x["r_flux"])[..., ib].astype(np.float32))
    for tag, run_ in (("original", ref), ("new", new)):
        enc, dec, sr = load_rubin_vae(cfg, run_)
        scale = jnp.asarray(sr, jnp.float32)
        c = None if x.get("r_psf") is None else jnp.asarray(x["r_psf"])
        # (an encoder with inverse-variance input channels also takes the likelihood weights)
        kw = {} if getattr(enc, "ivar_scale", None) is None else dict(w=jnp.asarray(x["r_w"]))
        rec = np.asarray(jax.jit(lambda xi, c, enc=enc, dec=dec, kw=kw: dec(enc(xi, cond=c, **kw)[0], cond=c) * scale)(
            jnp.asarray(x["r_in"]), c))
        imgs[tag] = rec[..., ib].astype(np.float32)
        note(f"{tag} ({run_}): reconstructions at mu ({jax.devices()[0].platform})")
    sig_px = mrows["psf_sigma_i"].to_numpy(float) / common.RUBIN_SCALE
    pe1, pe2 = (np.nan_to_num(mrows[f"psf_{q}_i"].to_numpy(float)) for q in ("e1", "e2"))
    g = measure_all(imgs, valid, gaussian_psfs(sig_px, pe1, pe2))
    prev = out.parent / "psf_leakage" / "psf_leakage.npz"
    if prev.exists():
        p = np.load(prev)
        if np.array_equal(p["rows"], np.asarray(rows)):
            d = max(float(np.nanmax(np.abs(p["e_obs"] - g["obs"]["e"]))),
                    *(float(np.nanmax(np.abs(p[f"e_rec_{t}"] - g[t]["e"]))) for t in ("original", "new")))
            note(f"Gaussian-PSF shapes against psf_leakage.npz (same galaxies): max |difference| {d:.2e}")
    half = int(cfg["rubin"]["stamp_px"]) // 2
    t = mrows[[c for c in extra]].copy()
    t["stamp_x0"] = np.floor(t["x_tract"].to_numpy(float) + 0.5).astype(int) - half
    t["stamp_y0"] = np.floor(t["y_tract"].to_numpy(float) + 0.5).astype(int) - half
    t["stamp_px"] = int(cfg["rubin"]["stamp_px"])
    t.to_csv(out / "targets.csv", index=False)
    np.savez_compressed(out / "inputs.npz", rows=np.asarray(rows), object_id=mrows["object_id"].to_numpy(np.int64),
                        x_tract=mrows["x_tract"].to_numpy(float), y_tract=mrows["y_tract"].to_numpy(float),
                        snr_i=mrows["snr_i"].to_numpy(float), sig_px=sig_px, psf_e1=pe1, psf_e2=pe2, valid=valid,
                        meta=json.dumps(dict(ref=ref, new=new, n=int(n), min_snr=float(min_snr))),
                        **{f"img_{k}": v for k, v in imgs.items()},
                        **{f"gauss_{k}_{f}": v[f] for k, v in g.items() for f in ("e", "ok", "err")})
    note(f"written {out / 'inputs.npz'} and {out / 'targets.csv'} ({len(t)} targets, "
         f"{t[['tract', 'patch']].drop_duplicates().shape[0]} patches)")


# ----------------------------------------------------------------------------- 3. compare
def psf_checks(inp, P, ok):
    # Kernel normalisation / size / centring, stellar-image position, HSM size and shape against the catalogue,
    # radial profile against the Gaussian.
    from dp2_cutouts.pairs import common
    K, S = P["kernel"], P["stellar"]
    N = len(K)
    res = dict(n=int(N), n_ok=int(ok.sum()), meta=json.loads(str(P["meta"])))
    ksh, ssh = P["kernel_shape"], P["stellar_shape"]
    res["kernel_shape"] = sorted({tuple(int(v) for v in s) for s in ksh[ok]})
    res["kernel_sum"] = [float(np.min(K[ok].sum((1, 2)))), float(np.max(K[ok].sum((1, 2))))]
    res["kernel_min_over_max"] = float(np.min(K[ok].min((1, 2)) / K[ok].max((1, 2))))
    mk = [common.moments(K[i]) if ok[i] else {} for i in range(N)]
    c = (K.shape[1] - 1) / 2.0
    dxk = np.array([m.get("x", np.nan) - c for m in mk])
    dyk = np.array([m.get("y", np.nan) - c for m in mk])
    res["kernel_centroid_offset_px"] = dict(median_abs_x=float(np.nanmedian(np.abs(dxk))),
                                            median_abs_y=float(np.nanmedian(np.abs(dyk))))
    # Stellar image: centroid in the tract frame against the object position (padding undone).
    x0, y0 = P["stellar_x0"], P["stellar_y0"]
    if np.isfinite(x0[ok]).any():
        dx, dy = [], []
        ns = S.shape[1]
        for i in np.flatnonzero(ok & np.isfinite(x0)):
            h, w = ssh[i]
            m = common.moments(S[i])
            dx.append(m["x"] - (ns - w) // 2 + x0[i] - inp["x_tract"][i])
            dy.append(m["y"] - (ns - h) // 2 + y0[i] - inp["y_tract"][i])
        res["stellar_position_offset_px"] = dict(median_x=float(np.nanmedian(dx)), median_y=float(np.nanmedian(dy)),
                                                 max_abs=float(np.nanmax(np.abs(np.r_[dx, dy]))))
    else:
        res["stellar_position_offset_px"] = None
    # HSM of the model against the catalogue moments.
    sig = np.array([m.get("sigma", np.nan) for m in mk])
    e1 = np.array([m.get("e1", np.nan) for m in mk])
    e2 = np.array([m.get("e2", np.nan) for m in mk])
    res["sigma_true_over_catalogue_median"] = float(np.nanmedian(sig / inp["sig_px"]))
    for q, et, ec in (("e1", e1, inp["psf_e1"]), ("e2", e2, inp["psf_e2"])):
        f = np.isfinite(et) & np.isfinite(ec)
        slope, c_ = np.polyfit(ec[f], et[f], 1) if f.sum() >= 3 else (np.nan, np.nan)
        res[f"{q}_true_vs_catalogue"] = dict(slope=float(slope), intercept=float(c_),
                                             corr=float(np.corrcoef(ec[f], et[f])[0, 1]),
                                             median_abs_diff=float(np.median(np.abs(et[f] - ec[f]))))
    # Radial profiles, both normalised to unit sum, in units of the catalogue sigma.
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    rb = np.linspace(0, 6, 25)
    prof_t, prof_g, ft, fg = [], [], [], []
    for i in np.flatnonzero(ok):
        g = gaussian_psf_image(inp["sig_px"][i], inp["psf_e1"][i], inp["psf_e2"][i], n=K.shape[1])
        for img, prof, frac in ((K[i], prof_t, ft), (g, prof_g, fg)):
            a = img / img.sum()
            yy, xx = np.indices(a.shape)
            r = np.hypot(xx - c, yy - c) / max(inp["sig_px"][i], 0.3)
            prof.append([a[(r >= lo) & (r < hi)].mean() if ((r >= lo) & (r < hi)).any() else np.nan
                         for lo, hi in zip(rb[:-1], rb[1:])])
            frac.append(float(a[r > 3].sum()))
    res["profile_r_over_sigma"] = (0.5 * (rb[1:] + rb[:-1])).tolist()
    res["profile_true"] = np.nanmedian(prof_t, 0).tolist()
    res["profile_gauss"] = np.nanmedian(prof_g, 0).tolist()
    res["flux_beyond_3sigma_median"] = dict(true=float(np.median(ft)), gauss=float(np.median(fg)))
    res["_hsm"] = dict(sigma=sig, e1=e1, e2=e2)
    return res


def fit_boot(eo, er, idx):
    # m, c, R^2 of er = (1 + m) eo + c on the full sample and on bootstrap resamples idx (B, n).
    def stats(x, y):
        xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
        sxx = ((x - xm) ** 2).sum(-1)
        slope = ((x - xm) * (y - ym)).sum(-1) / sxx
        c = ym[..., 0] - slope * xm[..., 0]
        r2 = 1 - ((y - x) ** 2).sum(-1) / sxx
        return np.stack([slope - 1, c, r2], -1)
    return stats(eo, er), stats(eo[idx], er[idx])


def compare(cfg, psf_file=None, out=None, boot=5000, seed=0):
    out = out_dir(cfg, out)
    inp = dict(np.load(out / "inputs.npz"))
    P = dict(np.load(Path(psf_file) if psf_file else out / "psf_models_i.npz"))
    if not np.array_equal(P["object_id"], inp["object_id"]):
        order = {int(o): i for i, o in enumerate(P["object_id"])}
        sel = np.array([order[int(o)] for o in inp["object_id"]])
        P = {k: (v[sel] if isinstance(v, np.ndarray) and v.ndim and len(v) == len(sel) else v) for k, v in P.items()}
    ok_psf = P["ok"].astype(bool)
    meta = json.loads(str(inp["meta"]))
    res = dict(original=meta["ref"], new=meta["new"], n=int(len(inp["object_id"])), min_snr=meta["min_snr"],
               boot=int(boot))
    res["psf_checks"] = psf_checks(inp, P, ok_psf)
    note(f"PSF models checked ({res['psf_checks']['n_ok']}/{res['n']} available)")
    valid = inp["valid"].astype(bool)
    imgs = {k: inp[f"img_{k}"] for k in IMAGES}
    psfs = [P["kernel"][i] if ok_psf[i] else np.zeros((1, 1)) for i in range(res["n"])]
    meas = dict(gauss={k: dict(e=inp[f"gauss_{k}_e"], ok=inp[f"gauss_{k}_ok"].astype(bool),
                               err=inp[f"gauss_{k}_err"]) for k in IMAGES},
                true=measure_all(imgs, valid, psfs))
    for k in IMAGES:
        meas["true"][k]["ok"] &= ok_psf
    note("REGAUSS with the true PSF models measured")
    # Failure rates on all galaxies (with a PSF model), and the messages.
    res["failures"] = {}
    for p in PSFS:
        for k in IMAGES:
            m = meas[p][k]
            bad = ok_psf & ~(m["ok"] & np.all(np.abs(np.nan_to_num(m["e"], nan=9)) < 1, 1))
            msgs = {}
            for s in m["err"][bad]:
                s = str(s) or "|e| >= 1"
                msgs[s] = msgs.get(s, 0) + 1
            res["failures"][f"{p}/{k}"] = dict(rate=float(bad.sum() / max(ok_psf.sum(), 1)), n=int(bad.sum()),
                                               messages=msgs)
    # Common valid set.
    good = ok_psf.copy()
    for p in PSFS:
        for k in IMAGES:
            e = meas[p][k]["e"]
            good &= meas[p][k]["ok"] & np.all(np.isfinite(e), 1) & np.all(np.abs(e) < 1, 1)
    idx = np.flatnonzero(good)
    res["n_common"] = int(len(idx))
    rng = np.random.default_rng(seed)
    bidx = rng.integers(0, len(idx), (int(boot), len(idx)))
    res["fits"] = {}
    point, boots = {}, {}
    for j, q in enumerate(("e1", "e2")):
        for p in PSFS:
            eo = meas[p]["obs"]["e"][idx, j]
            for t in ("original", "new"):
                pt, bt = fit_boot(eo, meas[p][t]["e"][idx, j], bidx)
                point[(q, p, t)], boots[(q, p, t)] = pt, bt
                lo, hi = np.percentile(bt, [2.5, 97.5], 0)
                res["fits"][f"{q}/{p}/{t}"] = {name: dict(value=float(pt[i]), ci=[float(lo[i]), float(hi[i])])
                                               for i, name in enumerate(("m", "c", "R2"))}
        # e_obs with the two PSFs.
        a, b = meas["gauss"]["obs"]["e"][idx, j], meas["true"]["obs"]["e"][idx, j]
        pt, bt = fit_boot(a, b, bidx)
        lo, hi = np.percentile(bt, [2.5, 97.5], 0)
        res["fits"][f"{q}/obs_true_vs_gauss"] = {name: dict(value=float(pt[i]), ci=[float(lo[i]), float(hi[i])])
                                                 for i, name in enumerate(("m", "c", "R2"))}
    res["diffs"] = {}
    for q in ("e1", "e2"):
        for t in ("original", "new"):
            d = boots[(q, "true", t)] - boots[(q, "gauss", t)]
            lo, hi = np.percentile(d, [2.5, 97.5], 0)
            v = point[(q, "true", t)] - point[(q, "gauss", t)]
            res["diffs"][f"{q}/{t}/true-gauss"] = {name: dict(value=float(v[i]), ci=[float(lo[i]), float(hi[i])])
                                                   for i, name in enumerate(("m", "c", "R2"))}
        for p in PSFS:
            d = boots[(q, p, "new")] - boots[(q, p, "original")]
            lo, hi = np.percentile(d, [2.5, 97.5], 0)
            v = point[(q, p, "new")] - point[(q, p, "original")]
            res["diffs"][f"{q}/{p}/new-original"] = {name: dict(value=float(v[i]), ci=[float(lo[i]), float(hi[i])])
                                                     for i, name in enumerate(("m", "c", "R2"))}
    fig = plot(res, inp, meas, idx, out / "true_psf_regauss.png")
    hsm = res["psf_checks"].pop("_hsm")
    (out / "true_psf_regauss.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "true_psf_measurements.npz", common=idx, psf_hsm_sigma=hsm["sigma"],
                        psf_hsm_e1=hsm["e1"], psf_hsm_e2=hsm["e2"],
                        **{f"{p}_{k}_{f}": meas[p][k][f] for p in PSFS for k in IMAGES for f in ("e", "ok", "err")})
    to_wandb(res, fig)
    note(f"written to {out}")
    res["psf_checks"]["_hsm"] = hsm
    return res


# ----------------------------------------------------------------------------- figure, tables, W&B
def plot(res, inp, meas, idx, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grid, soft = "#3d3d3d", "#e2e2e2", "#9c9c9c"
    col = dict(original=ORIGINAL_COLOR, new=NEW_COLOR)
    lab = dict(original="original (conv)", new="flat8")
    fig, ax = plt.subplots(2, 4, figsize=(21, 10))

    def style(a, title, xlabel=None, ylabel=None):
        a.set_title(title, fontsize=11, color=ink, loc="left")
        a.grid(True, color=grid, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        if xlabel:
            a.set_xlabel(xlabel, color=ink)
        if ylabel:
            a.set_ylabel(ylabel, color=ink)

    # Row 1: m, c, R^2 per component, PSF representation (open: Gaussian, filled: true) and model.
    for a, name in zip(ax[0, :3], ("m", "c", "R2")):
        ticks, labels, yv = [], [], 0
        for q in ("e1", "e2"):
            for t in ("original", "new"):
                for p, mk in (("gauss", "o"), ("true", "o")):
                    d = res["fits"][f"{q}/{p}/{t}"][name]
                    a.errorbar(d["value"], yv, xerr=[[d["value"] - d["ci"][0]], [d["ci"][1] - d["value"]]], fmt=mk,
                               color=col[t], ms=8, lw=2, capsize=3, mfc="white" if p == "gauss" else col[t])
                    ticks.append(yv)
                    labels.append(f"{q} {lab[t]} — {'Gaussian PSF' if p == 'gauss' else 'true PSF'}")
                    yv += 1
                yv += 0.3
            yv += 0.6
        if name in ("m", "c"):
            a.axvline(0, color=ink, lw=0.8)
        a.set_yticks(ticks)
        a.set_yticklabels(labels, fontsize=8)
        a.invert_yaxis()
        style(a, f"{name} (95 % bootstrap; open = Gaussian, filled = true PSF)")
    # Row 1, col 4: paired differences true - Gaussian.
    a = ax[0, 3]
    ticks, labels, yv = [], [], 0
    for name in ("m", "c"):
        for q in ("e1", "e2"):
            for t in ("original", "new"):
                d = res["diffs"][f"{q}/{t}/true-gauss"][name]
                a.errorbar(d["value"], yv, xerr=[[d["value"] - d["ci"][0]], [d["ci"][1] - d["value"]]], fmt="D",
                           color=col[t], ms=7, lw=2, capsize=3)
                ticks.append(yv)
                labels.append(f"Δ{name} {q} {lab[t]}")
                yv += 1
        yv += 0.6
    a.axvline(0, color=ink, lw=0.8)
    a.set_yticks(ticks)
    a.set_yticklabels(labels, fontsize=8)
    a.invert_yaxis()
    style(a, "true − Gaussian PSF, paired (95 %)")
    # Row 2: PSF checks (HSM of the model against the catalogue), profiles, e_obs with both PSFs.
    h = res["psf_checks"]["_hsm"]
    for a, (q, et, ec) in zip(ax[1, :2], (("e1", h["e1"], inp["psf_e1"]), ("e2", h["e2"], inp["psf_e2"]))):
        f = np.isfinite(et)
        lim = max(0.02, float(np.nanmax(np.abs(np.r_[et[f], ec[f]]))) * 1.1)
        a.plot([-lim, lim], [-lim, lim], color=ink, lw=0.8)
        a.scatter(ec[f], et[f], s=22, color=ink, edgecolor="white", lw=0.6)
        cc = res["psf_checks"][f"{q}_true_vs_catalogue"]
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_aspect("equal")
        style(a, f"PSF {q}: model (HSM) vs catalogue — slope {cc['slope']:+.2f}, corr {cc['corr']:+.2f}",
              f"catalogue psf_{q}_i", f"HSM {q} of the PSF model")
    a = ax[1, 2]
    pc = res["psf_checks"]
    r = np.asarray(pc["profile_r_over_sigma"])
    a.semilogy(r, pc["profile_true"], color=ink, lw=2, label=f"true PSF model (flux > 3σ: "
               f"{pc['flux_beyond_3sigma_median']['true']:.3f})")
    a.semilogy(r, pc["profile_gauss"], color=soft, lw=2, ls="--", label=f"Gaussian from the catalogue (flux > 3σ: "
               f"{pc['flux_beyond_3sigma_median']['gauss']:.3f})")
    a.legend(fontsize=8, frameon=False)
    style(a, f"PSF radial profile (median; σ_model / σ_catalogue = {pc['sigma_true_over_catalogue_median']:.3f})",
          "r / σ_catalogue", "normalised pixel value")
    a = ax[1, 3]
    for j, (q, mk) in enumerate((("e1", "o"), ("e2", "s"))):
        g, t = meas["gauss"]["obs"]["e"][idx, j], meas["true"]["obs"]["e"][idx, j]
        d = res["fits"][f"{q}/obs_true_vs_gauss"]
        a.scatter(g, t, s=22, marker=mk, color=ink if j == 0 else soft, edgecolor="white", lw=0.6,
                  label=f"{q}: slope − 1 = {d['m']['value']:+.3f}, offset {d['c']['value']:+.4f}")
    a.plot([-0.8, 0.8], [-0.8, 0.8], color=ink, lw=0.8)
    a.set_xlim(-0.8, 0.8)
    a.set_ylim(-0.8, 0.8)
    a.set_aspect("equal")
    a.legend(fontsize=8, frameon=False, loc="upper left")
    style(a, "observation: REGAUSS true PSF vs Gaussian PSF", "e, Gaussian PSF", "e, true PSF")
    fig.suptitle(f"REGAUSS with the true Rubin PSF models vs the catalogue Gaussian — {res['n_common']} galaxies valid "
                 f"in every measurement (of {res['n']} at S/N_i ≥ {res['min_snr']:g}), i band, reconstructions at μ",
                 fontsize=13, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def ci(d, f="{:+.4f}"):
    return f"{f.format(d['value'])} [{f.format(d['ci'][0])}, {f.format(d['ci'][1])}]"


def print_tables(res):
    pc = res["psf_checks"]
    print(f"\nTrue PSF vs Gaussian in REGAUSS: original = {res['original']}, new = {res['new']}; {res['n']} galaxies, "
          f"{pc['n_ok']} with a PSF model, {res['n_common']} valid in every measurement; 95 % paired bootstrap")
    print(f"PSF models: {pc['meta']}")
    print(f"  kernel shapes {pc['kernel_shape']}, sum in [{pc['kernel_sum'][0]:.4f}, {pc['kernel_sum'][1]:.4f}], "
          f"min/max {pc['kernel_min_over_max']:+.4f}, centroid offset |dx| {pc['kernel_centroid_offset_px']['median_abs_x']:.3f} "
          f"|dy| {pc['kernel_centroid_offset_px']['median_abs_y']:.3f} px")
    sp = pc["stellar_position_offset_px"]
    print("  stellar image centroid - (x_tract, y_tract): " + ("n/a (no origin)" if sp is None else
          f"median dx {sp['median_x']:+.3f}, dy {sp['median_y']:+.3f}, max |d| {sp['max_abs']:.3f} px"))
    print(f"  HSM sigma model / catalogue {pc['sigma_true_over_catalogue_median']:.3f}; " + "; ".join(
        f"{q} model vs catalogue slope {pc[f'{q}_true_vs_catalogue']['slope']:+.3f} corr "
        f"{pc[f'{q}_true_vs_catalogue']['corr']:+.3f} median |diff| {pc[f'{q}_true_vs_catalogue']['median_abs_diff']:.4f}"
        for q in ("e1", "e2")))
    print(f"  flux beyond 3 sigma: true {pc['flux_beyond_3sigma_median']['true']:.4f}, Gaussian "
          f"{pc['flux_beyond_3sigma_median']['gauss']:.4f}")
    print("\nHSM failures (galaxies with a PSF model):")
    for k, v in res["failures"].items():
        print(f"  {k:14s} {v['rate']:.3f} ({v['n']})  {v['messages']}")
    for q in ("e1", "e2"):
        print(f"\n{q}{'':20s}{'Gaussian PSF':>36s}{'true PSF':>36s}{'true - Gaussian':>36s}")
        for t in ("original", "new"):
            for name in ("m", "c", "R2"):
                a, b = res["fits"][f"{q}/gauss/{t}"][name], res["fits"][f"{q}/true/{t}"][name]
                d = res["diffs"][f"{q}/{t}/true-gauss"][name]
                print(f"  {t:9s} {name:3s}{'':9s}{ci(a):>36s}{ci(b):>36s}{ci(d):>36s}")
        for p in PSFS:
            d = res["diffs"][f"{q}/{p}/new-original"]
            print(f"  flat8 - original, {p:5s} PSF: m {ci(d['m'])}, c {ci(d['c'])}")
        o = res["fits"][f"{q}/obs_true_vs_gauss"]
        print(f"  observation, e_true = (1 + m) e_gauss + c: m {ci(o['m'])}, c {ci(o['c'])}")


def to_wandb(res, fig_path):
    from dp2_cutouts.deblend import tracking
    if not tracking.enabled():
        return
    wandb = tracking._import_wandb()
    if wandb is None:
        return
    os.environ.setdefault("WANDB_MODE", "offline")
    try:
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"), entity=os.environ.get("WANDB_ENTITY")
                         or None, name=f"true psf regauss {res['original']} vs {res['new']}", group="diagnostics",
                         job_type="true_psf_regauss", config=dict(original=res["original"], new=res["new"],
                                                                  n=res["n"], n_common=res["n_common"],
                                                                  boot=res["boot"]),
                         dir=os.environ.get("WANDB_DIR") or None)
        rows = [[k.split("/")[0], k.split("/")[1], k.split("/")[2], name, d["value"], d["ci"][0], d["ci"][1]]
                for k, v in res["fits"].items() if k.count("/") == 2 for name, d in v.items()]
        drows = [[k, name, d["value"], d["ci"][0], d["ci"][1]] for k, v in res["diffs"].items() for name, d in v.items()]
        frows = [[k, v["rate"], v["n"], json.dumps(v["messages"])] for k, v in res["failures"].items()]
        run.log({"true_psf/fits": wandb.Table(columns=["component", "psf", "model", "coefficient", "value", "ci95_lo",
                                                       "ci95_hi"], data=rows),
                 "true_psf/paired_differences": wandb.Table(columns=["comparison", "coefficient", "value", "ci95_lo",
                                                                     "ci95_hi"], data=drows),
                 "true_psf/failures": wandb.Table(columns=["psf/image", "rate", "n", "messages"], data=frows),
                 "true_psf/figure": wandb.Image(str(fig_path))})
        run.finish()
        print(f"[wandb] true-PSF comparison logged (mode {os.environ.get('WANDB_MODE')})", flush=True)
    except Exception as e:  # noqa: BLE001 - tracking is a convenience
        print(f"[wandb] true-PSF comparison not logged ({e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=("export", "compare"))
    ap.add_argument("--ref", default="dbl2_rubin_vae")
    ap.add_argument("--new", default="dbl2_rubin_vae_flat8")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--min-snr", type=float, default=100.0)
    ap.add_argument("--psf")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--out")
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config, [])
    if a.step == "export":
        export(cfg, a.ref, a.new, a.n, a.min_snr, out=a.out)
    else:
        print_tables(compare(cfg, a.psf, a.out, a.boot))


if __name__ == "__main__":
    main()
