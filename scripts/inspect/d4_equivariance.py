# d4_equivariance.py
# Anna Preto
# AstroDeep Project
# D4 equivariance of two finished Rubin VAEs (2026-11-29: the original conv encoder dbl2_rubin_vae and the flat8
# encoder dbl2_rubin_vae_flat8), to understand why their e1 and e2 biases differ. Nothing is trained; the
# checkpoints and the datasets are only read.
#   The same `n` val galaxies at S/N_i >= `min_snr` as the other diagnostics (latent_refine_test.select_rows, seed 0),
#   read once by the validation loader (fixed noise draws).
#   The eight elements g of D4, in the convention of the training augmentation (ml/data.py aug_images: np.rot90 k
#   times in the (rows, columns) plane, then a flip of the columns): g applied to the network input and to the 18 PSF
#   scalars (data.psf_features, the training code itself), reconstruction at the posterior mean mu, g^-1 applied to
#   the output (realigned to the frame of the observation).
# Checks before the networks:
#   PSF  (a) psf_features un-standardised = aug_ellipticity of the catalogue values for every g; (b) a Gaussian PSF
#        drawn with the catalogue sigma, e1, e2 of each galaxy (shapes.gaussian_psf_image, the REGAUSS model), turned
#        by g, re-measured by HSM: its e1, e2 must follow aug_ellipticity (and not the identity: the test can fail);
#        (c) the frame of the catalogue moments: catalogue distortion of the galaxy (i_ixx, i_iyy, i_ixy, else the
#        ellipse_a, ellipse_b, ellipse_theta built from them; tract pixels)
#        against the HSM adaptive moments of the stamp (x = column, y = row): slopes ~ +1 for e1 and e2 if the stamp
#        and the catalogue (hence the PSF e1, e2) share the same frame; a negative e2 slope would mean a flipped axis.
#   REGAUSS on the observations: each observed i-band stamp turned by g with its PSF turned by g, measured, the shape
#        mapped back by g^-1: the gap to the untransformed measurement (and the same with the PSF NOT turned, the size
#        of the effect a wrong PSF frame would have).
# Reconstructions, per model and per g (i band for the shapes, every band for the images):
#   image space: chi^2 per pixel of the realigned reconstruction against the observation (w = ivar) and the
#        equivariance gap sum w (R_g - R_id)^2 / n_pix (noise units: 1 = one sigma per pixel), relative L2 gap in i;
#   shape space: REGAUSS e1, e2 of each realigned reconstruction (observation PSF); per galaxy spread over the eight
#        g, median |e_g - e_id|; m, c, R^2 of e_g against e_obs per g, of the D4 average of the eight realigned
#        images and of the mean of the eight shapes.
# Output: printed tables, d4_equivariance.json and d4_equivariance.png in --out, and with DP2_WANDB=1 a W&B run
# (group diagnostics) with the tables, the figure and (DP2_WANDB_IMAGES=1) the realigned reconstructions of a few
# galaxies. GPU: 2 models x 8 x n encoder + decoder passes (seconds); the run stops if the GPU part exceeds
# --max-gpu-s (300).
# Usage: python scripts/inspect/d4_equivariance.py config/ml_jeanzay.yaml [--ref dbl2_rubin_vae]
#            [--new dbl2_rubin_vae_flat8] [--n 128] [--min-snr 100] [--out DIR]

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


def note(msg):
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        rss = float("nan")
    print(f"[{time.time() - T0:6.1f} s, peak {rss:5.1f} GB] {msg}", flush=True)


# ----------------------------------------------------------------------------- the group
def d4():
    # (k quarter turns, flip of the columns), identity first.
    return [(k, f) for f in (False, True) for k in range(4)]


def g_name(k, f):
    return f"r{90 * k}" + ("+flip" if f else "")


def fwd(a, k, f):
    # a (N, H, W, C): the training augmentation.
    from dp2_cutouts.ml.data import aug_images
    return aug_images(a, k, f)


def inv(a, k, f):
    # Inverse of fwd: undo the flip, then the quarter turns.
    a = np.flip(a, axis=-2) if f else a
    return np.rot90(a, -k, axes=(-3, -2))


def fwd2(a, k, f):
    # a (N, H, W) one band / mask.
    from dp2_cutouts.ml.data import aug_mask2d
    return aug_mask2d(a, k, f)


def e_g(e1, e2, k, f):
    # A distortion under g (its own inverse: sign changes only).
    from dp2_cutouts.ml.data import aug_ellipticity
    return aug_ellipticity(np.asarray(e1, float), np.asarray(e2, float), k, f)


# ----------------------------------------------------------------------------- checks before the networks
def check_psf(raw, stats, sig_px, pe1, pe2, n_draw=32):
    # (a) the conditioning code, (b) a drawn Gaussian PSF re-measured by HSM after g. raw (N, bands, 3).
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    from dp2_cutouts.pairs import common
    N, nb = raw.shape[:2]
    std, mean = np.asarray(stats["std"], float), np.asarray(stats["mean"], float)
    out = {}
    base = []
    sel = [i for i in range(N) if np.isfinite(sig_px[i]) and np.isfinite(pe1[i]) and np.isfinite(pe2[i])][:n_draw]
    for i in sel:
        img = gaussian_psf_image(sig_px[i], pe1[i], pe2[i])
        m = common.moments(img)
        base.append((img, m["e1"], m["e2"]))
    for k, f in d4():
        v = data.psf_features(raw, np.full(N, k), np.full(N, f), stats).reshape(N, nb, 3) * std.reshape(nb, 3) \
            + mean.reshape(nb, 3)
        a1, a2 = e_g(raw[..., 1], raw[..., 2], k, f)
        fin = np.isfinite(raw[..., 1]) & np.isfinite(raw[..., 2])
        code = float(max(np.abs(v[..., 1] - a1)[fin].max(initial=0), np.abs(v[..., 2] - a2)[fin].max(initial=0)))
        rule, ident = [], []
        for img, b1, b2 in base:
            m = common.moments(np.ascontiguousarray(fwd2(img[None], k, f)[0]))
            p1, p2 = e_g(b1, b2, k, f)
            rule.append(max(abs(m["e1"] - p1), abs(m["e2"] - p2)))
            ident.append(max(abs(m["e1"] - b1), abs(m["e2"] - b2)))
        out[g_name(k, f)] = dict(code_max_abs=code, drawn_max_abs_rule=float(np.nanmax(rule)) if rule else None,
                                 drawn_max_abs_if_not_transformed=float(np.nanmax(ident)) if ident else None)
    return out


def check_frame(mrows, obs):
    # Catalogue distortion of the galaxy (tract pixels) against the HSM adaptive moments of the observed stamp.
    from dp2_cutouts.ml.evaluate import linear_mc
    if all(c in mrows for c in ("i_ixx", "i_iyy", "i_ixy")):
        ixx, iyy, ixy = (mrows[c].to_numpy(float) for c in ("i_ixx", "i_iyy", "i_ixy"))
        tr = ixx + iyy
        cat, src = {"e1": (ixx - iyy) / tr, "e2": 2.0 * ixy / tr}, "i_ixx, i_iyy, i_ixy"
    elif all(c in mrows for c in ("ellipse_a", "ellipse_b", "ellipse_theta")):
        # common/ellipse.py moments_to_ellipse: (a^2 - b^2) / (a^2 + b^2) = the moment distortion, theta =
        # 0.5 atan2(2 Ixy, Ixx - Iyy): the same e1, e2.
        a, b = mrows["ellipse_a"].to_numpy(float), mrows["ellipse_b"].to_numpy(float)
        th = np.radians(mrows["ellipse_theta"].to_numpy(float))
        e = (a ** 2 - b ** 2) / (a ** 2 + b ** 2)
        cat, src = {"e1": e * np.cos(2 * th), "e2": e * np.sin(2 * th)}, "ellipse_a, ellipse_b, ellipse_theta"
    else:
        return dict(available=False, note="no catalogue moments (i_ixx... or ellipse_*) in the D1 metadata")
    out = dict(available=True, source=src)
    for q in ("e1", "e2"):
        y = obs[f"o_{q}"].to_numpy(float)
        x = cat[q]
        ok = np.isfinite(x) & np.isfinite(y)
        m, c = linear_mc(y[ok], x[ok])
        out[q] = dict(n=int(ok.sum()), slope=float(1 + m) if np.isfinite(m) else None, intercept=c,
                      corr=float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 else None)
    return out


def regauss_equivariance(img, valid, sig_px, pe1, pe2):
    # img, valid (N, n, n) i band: REGAUSS after g (PSF turned by g, or not), shape mapped back by g^-1.
    from dp2_cutouts.deblend.shapes import shapes_many

    def rg(a, v, q1, q2):
        s = shapes_many(a, v, sig_px, q1, q2)
        return np.array([[r["e1_rg"], r["e2_rg"]] for r in s], float)

    ref = rg(img, valid, pe1, pe2)
    out, per_g = {}, {}
    for k, f in d4():
        a, v = np.ascontiguousarray(fwd2(img, k, f)), np.ascontiguousarray(fwd2(valid, k, f))
        q1, q2 = e_g(pe1, pe2, k, f)
        res = {}
        for tag, (p1, p2) in (("psf_turned", (q1, q2)), ("psf_not_turned", (pe1, pe2))):
            e = rg(a, v, p1, p2)
            b1, b2 = e_g(e[:, 0], e[:, 1], k, f)
            d = np.abs(np.stack([b1, b2], 1) - ref)
            res[tag] = dict(median_abs_e1=float(np.nanmedian(d[:, 0])), median_abs_e2=float(np.nanmedian(d[:, 1])),
                            max_abs_e1=float(np.nanmax(d[:, 0])), max_abs_e2=float(np.nanmax(d[:, 1])))
        per_g[g_name(k, f)] = res
    out["per_g"] = per_g
    out["e_obs"] = ref
    return out


# ----------------------------------------------------------------------------- reconstructions
def reconstruct(enc, dec, sr, x, raw, stats, max_gpu_s):
    # Realigned reconstructions at mu, (8, N, n, n, C), and the GPU seconds.
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data
    scale = jnp.asarray(sr, jnp.float32)

    def f_(xin, cond):
        mu, _ = enc(xin, cond=cond)
        return dec(mu, cond=cond) * scale, mu

    fj = jax.jit(f_)
    N = len(x["r_in"])
    out, mus, t_gpu = [], [], 0.0
    for k, f in d4():
        xin = jnp.asarray(np.ascontiguousarray(fwd(np.asarray(x["r_in"]), k, f)))
        cond = jnp.asarray(data.psf_features(raw, np.full(N, k), np.full(N, f), stats)) if x.get("r_psf") is not None \
            else None
        t = time.perf_counter()
        rec, mu = fj(xin, cond)
        rec = np.asarray(jax.block_until_ready(rec))
        t_gpu += time.perf_counter() - t
        if t_gpu > max_gpu_s:
            raise RuntimeError(f"GPU budget of {max_gpu_s} s exceeded")
        out.append(np.ascontiguousarray(inv(rec, k, f)))
        mus.append(np.asarray(mu))
    return np.stack(out), np.stack(mus), t_gpu


def shape_mc(e, e_obs):
    from dp2_cutouts.deblend import evaluate
    r = {}
    for j, q in enumerate(("e1", "e2")):
        sm = evaluate.shape_metrics(e[:, j], e_obs[:, j])
        r[f"m_{q}"], r[f"c_{q}"], r[f"R2_{q}"], r[f"n_{q}"] = sm.get("m"), sm.get("c"), sm.get("R2"), sm["n"]
    return r


def analyse(R, x, mrows, cfg, e_obs, sig_px, pe1, pe2):
    from dp2_cutouts.deblend.shapes import shapes_many
    ib = list(cfg["rubin"]["bands"]).index("i")
    flux, w = np.asarray(x["r_flux"]), np.asarray(x["r_w"])
    valid = w > 0
    npix = np.maximum(valid.sum((1, 2, 3)), 1)
    R_id = R[0]
    R_avg = R.mean(0)
    res = dict(per_g={}, avg_image={}, mean_shape={})

    def rg(img):
        s = shapes_many(np.ascontiguousarray(img[..., ib]), valid[..., ib], sig_px, pe1, pe2)
        return np.array([[q["e1_rg"], q["e2_rg"]] for q in s], float)

    E = np.stack([rg(R[i]) for i in range(len(R))])                       # (8, N, 2)
    from dp2_cutouts.deblend import evaluate
    Ev = evaluate.valid_e(E)
    for i, (k, f) in enumerate(d4()):
        chi2 = (w * (flux - R[i]) ** 2).sum((1, 2, 3)) / npix
        gap = (w * (R[i] - R_id) ** 2).sum((1, 2, 3)) / npix
        li = np.sqrt(((R[i] - R_id)[..., ib] ** 2).sum((1, 2))) / np.maximum(np.sqrt((R_id[..., ib] ** 2).sum((1, 2))),
                                                                                1e-30)
        d = np.abs(Ev[i] - Ev[0])
        r = dict(chi2_median=float(np.median(chi2)), gap_noise_units_median=float(np.median(gap)),
                 gap_noise_units_p90=float(np.percentile(gap, 90)), rel_l2_i_median=float(np.median(li)),
                 de1_vs_id_median=float(np.nanmedian(d[:, 0])), de2_vs_id_median=float(np.nanmedian(d[:, 1])))
        r.update(shape_mc(E[i], e_obs))
        res["per_g"][g_name(k, f)] = r
    spread = np.nanstd(Ev, axis=0)                                          # (N, 2) over the eight g
    res["spread_e1"], res["spread_e2"] = spread[:, 0], spread[:, 1]
    res["spread_e1_median"], res["spread_e2_median"] = (float(np.nanmedian(spread[:, 0])),
                                                        float(np.nanmedian(spread[:, 1])))
    chi2a = (w * (flux - R_avg) ** 2).sum((1, 2, 3)) / npix
    spr = (w * (R - R_avg[None]) ** 2).sum((2, 3, 4)).mean(0) / npix
    E_avg = rg(R_avg)
    res["avg_image"] = dict(chi2_median=float(np.median(chi2a)), spread_noise_units_median=float(np.median(spr)),
                            **shape_mc(E_avg, e_obs))
    res["mean_shape"] = shape_mc(np.nanmean(Ev, axis=0), e_obs)
    res["E"], res["E_avg"] = E, E_avg
    return res


# ----------------------------------------------------------------------------- run
def run(cfg, ref="dbl2_rubin_vae", new=None, n=128, min_snr=100.0, seed=0, max_gpu_s=300.0, out=None):
    from dp2_cutouts.deblend import data, evaluate, train
    from dp2_cutouts.pairs import common
    from latent_refine_test import load_rubin_vae, select_rows
    new = new or train.run_name(cfg, "rubin_vae")
    models = {}
    for tag, run_ in (("original", ref), ("new", new)):
        rd = data.deblend_dir(cfg) / "runs" / run_
        models[tag] = load_rubin_vae(cfg, run_) + (run_, train.encoder_of(rd))
    note(f"Rubin VAEs loaded: original {ref} ({models['original'][4]}), new {new} ({models['new'][4]})")

    import pyarrow.parquet as pq
    names = set(pq.read_schema(cfg.dataset_dir("d1") / "meta.parquet").names)
    extra = [c for c in ("i_ixx", "i_iyy", "i_ixy", "ellipse_a", "ellipse_b", "ellipse_theta") if c in names]
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"] + data.psf_columns(cfg) + extra))
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    keep, _ = data.d1_keep(cfg, st.meta)
    rows, _ = select_rows(st.meta, keep, ((float(min_snr), 1e9),), int(n), seed)
    if len(rows) == 0:
        raise RuntimeError(f"no validation galaxy at S/N_i >= {min_snr}")
    x, _ = data.D1Batches(cfg, "val", len(rows), False, indices=rows, fields=("rubin",), meta_columns=cols)[0]
    mrows = st.meta.iloc[rows].reset_index(drop=True)
    raw = data.psf_raw(mrows, cfg)
    stats = data.load_psf_stats(cfg)
    note(f"{len(rows)} val galaxies at S/N_i >= {min_snr:g} read")

    ib = list(cfg["rubin"]["bands"]).index("i")
    sig_px = mrows["psf_sigma_i"].to_numpy(float) / common.RUBIN_SCALE
    pe1, pe2 = mrows["psf_e1_i"].to_numpy(float), mrows["psf_e2_i"].to_numpy(float)
    pe1, pe2 = np.where(np.isfinite(pe1), pe1, 0.0), np.where(np.isfinite(pe2), pe2, 0.0)
    flux, w = np.asarray(x["r_flux"]), np.asarray(x["r_w"])
    valid = w > 0
    res = dict(original=ref, new=new, n=int(len(rows)), min_snr=float(min_snr), group=[g_name(*g) for g in d4()])
    res["psf_check"] = check_psf(raw, stats, sig_px, pe1, pe2)
    obs = evaluate.measure_rubin(flux, valid, mrows, cfg, "o", 6.0)
    res["frame_check"] = check_frame(mrows, obs)
    rq = regauss_equivariance(np.ascontiguousarray(flux[..., ib]), np.ascontiguousarray(valid[..., ib]), sig_px, pe1,
                              pe2)
    e_obs = rq.pop("e_obs")
    res["regauss_obs"] = rq["per_g"]
    note("checks done: PSF transformation, catalogue frame, REGAUSS equivariance on the observations")

    recs, gpu = {}, 0.0
    for tag, (enc, dec, sr, run_, arch) in models.items():
        R, _, t = reconstruct(enc, dec, sr, x, raw, stats, max_gpu_s - gpu)
        gpu += t
        recs[tag] = R
        note(f"{tag} ({run_}, {arch}): 8 x {len(rows)} reconstructions ({t:.1f} s on the GPU, compilation included)")
    res["gpu_seconds"] = round(gpu, 1)
    res["models"] = {}
    for tag in models:
        res["models"][tag] = analyse(recs[tag], x, mrows, cfg, e_obs, sig_px, pe1, pe2)
    note("shapes of the reconstructions measured")
    res["elapsed_s"] = round(time.time() - T0, 1)
    out = Path(out or (data.deblend_dir(cfg) / "diagnostics" / "d4_equivariance"))
    out.mkdir(parents=True, exist_ok=True)
    fig = plot(res, e_obs, out / "d4_equivariance.png")
    (out / "d4_equivariance.json").write_text(json.dumps(jsonable(res), indent=2))
    to_wandb(res, fig, x, recs, ib)
    note(f"written to {out}")
    return res


def jsonable(res):
    def conv(v):
        if isinstance(v, dict):
            return {k: conv(u) for k, u in v.items() if not (isinstance(u, np.ndarray) and u.ndim > 1)}
        if isinstance(v, np.ndarray):
            return [None if not np.isfinite(t) else float(t) for t in v]
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else float(v)
        return v
    return conv(res)


# ----------------------------------------------------------------------------- figure and tables
def plot(res, e_obs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = res["group"]
    xg = np.arange(len(G))
    col = dict(original=ORIGINAL_COLOR, new=NEW_COLOR)
    lab = dict(original=f"original ({res['original']})", new=f"flat8 ({res['new']})")
    fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))
    ink, grid = "#3d3d3d", "#e2e2e2"

    def style(a, title, ylabel=None):
        a.set_title(title, fontsize=11, color=ink, loc="left")
        a.grid(True, color=grid, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        if ylabel:
            a.set_ylabel(ylabel, color=ink)

    def num(v):
        return np.nan if v is None else float(v)

    def hline(a, v, **kw):
        if np.isfinite(num(v)):
            a.axhline(num(v), **kw)

    def per_g(a, key, tags=("original", "new"), dx=0.18):
        for j, tag in enumerate(tags):
            v = [res["models"][tag]["per_g"][g][key] for g in G]
            a.bar(xg + (j - 0.5) * 2 * dx, v, width=2 * dx - 0.03, color=col[tag], label=lab[tag])
        a.set_xticks(xg)
        a.set_xticklabels(G, rotation=40, ha="right", fontsize=8)

    # 1. REGAUSS on the observations
    a = ax[0, 0]
    for tag, mk, ls in (("psf_turned", "o", "-"), ("psf_not_turned", "s", "--")):
        for q, c in (("e1", ink), ("e2", "#9c9c9c")):
            v = [max(res["regauss_obs"][g][tag][f"median_abs_{q}"], 1e-9) for g in G]
            a.plot(xg, v, marker=mk, ls=ls, color=c, lw=2, ms=8,
                   label=f"{q}, PSF {'turned with the image' if tag == 'psf_turned' else 'NOT turned'}")
    a.set_yscale("log")
    a.set_xticks(xg)
    a.set_xticklabels(G, rotation=40, ha="right", fontsize=8)
    a.legend(fontsize=8, frameon=False)
    style(a, "REGAUSS on the observations: median |e(g·obs) mapped back − e(obs)|")
    # 2. image-space equivariance gap
    a = ax[0, 1]
    per_g(a, "gap_noise_units_median")
    a.legend(fontsize=8, frameon=False)
    style(a, "Image gap Σ w (R_g − R_id)² / n_pix (median)", "noise units (1 = σ² per pixel)")
    # 3. chi2 per g
    a = ax[0, 2]
    per_g(a, "chi2_median")
    lo = min(min(res["models"][t]["per_g"][g]["chi2_median"] for g in G) for t in col)
    hi = max(max(res["models"][t]["per_g"][g]["chi2_median"] for g in G) for t in col)
    a.set_ylim(lo - 0.3 * (hi - lo + 1e-3), hi + 0.3 * (hi - lo + 1e-3))
    for tag in col:
        hline(a, res["models"][tag]["avg_image"]["chi2_median"], color=col[tag], ls=":", lw=2)
    style(a, "χ²/pixel vs observation per g (dotted: D4-averaged image)")
    # 4. spread of shapes over the group
    a = ax[0, 3]
    bins = np.linspace(0, max(np.nanpercentile(np.r_[res["models"][t]["spread_e1"], res["models"][t]["spread_e2"]],
                                               99) for t in col) + 1e-6, 30)
    for tag in col:
        for q, ls in (("e1", "-"), ("e2", "--")):
            v = res["models"][tag][f"spread_{q}"]
            a.hist(v[np.isfinite(v)], bins=bins, histtype="step", lw=2, ls=ls, color=col[tag],
                   label=f"{'original' if tag == 'original' else 'flat8'} {q} (median "
                         f"{res['models'][tag][f'spread_{q}_median']:.3f})")
    a.legend(fontsize=8, frameon=False)
    style(a, "Per-galaxy std of e over the 8 g (realigned)", "galaxies")
    # 5-6. m and c per g, e1 / e2, D4 average as lines
    for a, key, title in ((ax[1, 0], "m", "m per g (lines: D4-averaged image)"),
                          (ax[1, 1], "c", "c per g (lines: D4-averaged image)")):
        for tag in col:
            for q, mk, ls in (("e1", "o", "-"), ("e2", "s", "--")):
                v = [num(res["models"][tag]["per_g"][g][f"{key}_{q}"]) for g in G]
                a.plot(xg, v, marker=mk, ls=ls, color=col[tag], lw=2, ms=8,
                       label=f"{'original' if tag == 'original' else 'flat8'} {q}")
                hline(a, res["models"][tag]["avg_image"][f"{key}_{q}"], color=col[tag], ls=ls, lw=1, alpha=0.7)
        a.axhline(0, color=ink, lw=0.8)
        a.set_xticks(xg)
        a.set_xticklabels(G, rotation=40, ha="right", fontsize=8)
        a.legend(fontsize=8, frameon=False, ncol=2)
        style(a, title)
    # 7-8. D4-averaged shapes against the observations
    for j, q in enumerate(("e1", "e2")):
        a = ax[1, 2 + j]
        lim = 0.8
        a.plot([-lim, lim], [-lim, lim], color=ink, lw=0.8)
        for tag, mk in (("original", "o"), ("new", "s")):
            Ea = res["models"][tag]["E_avg"][:, j]
            mm = res["models"][tag]["avg_image"]
            a.scatter(e_obs[:, j], Ea, s=22, marker=mk, color=col[tag], edgecolor="white", lw=0.6, alpha=0.85,
                      label=f"{'original' if tag == 'original' else 'flat8'}: m {fmt(mm[f'm_{q}'])}, "
                            f"c {fmt(mm[f'c_{q}'])}")
        a.set_xlim(-lim, lim)
        a.set_ylim(-lim, lim)
        a.set_aspect("equal")
        a.set_xlabel(f"{q} REGAUSS, observation", color=ink)
        a.legend(fontsize=8, frameon=False, loc="upper left")
        style(a, f"{q}: D4-averaged reconstruction vs observation", f"{q} REGAUSS, reconstruction")
    fig.suptitle(f"D4 equivariance of the Rubin VAEs — {res['n']} val galaxies at S/N_i ≥ {res['min_snr']:g}, "
                 f"reconstruction at μ, i band", fontsize=13, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def fmt(v, f="{:+.3f}"):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def print_tables(res):
    print(f"\nD4 equivariance: original = {res['original']}, new = {res['new']}; {res['n']} val galaxies at "
          f"S/N_i >= {res['min_snr']:g}; GPU {res['gpu_seconds']} s")
    print("\nPSF e1 / e2 under g: max |code - aug_ellipticity|, drawn Gaussian PSF re-measured (rule / identity)")
    for g, r in res["psf_check"].items():
        print(f"  {g:9s} code {r['code_max_abs']:.1e}   drawn: rule {fmt(r['drawn_max_abs_rule'], '{:.1e}')}   "
              f"if not transformed {fmt(r['drawn_max_abs_if_not_transformed'], '{:.1e}')}")
    fc = res["frame_check"]
    if fc.get("available"):
        print(f"catalogue frame (galaxy distortion from {fc['source']} vs HSM on the stamp): " + ", ".join(
            f"{q} slope {fmt(fc[q]['slope'])} corr {fmt(fc[q]['corr'])} (n {fc[q]['n']})" for q in ("e1", "e2")))
    else:
        print(f"catalogue frame: {fc.get('note')}")
    print("\nREGAUSS on the observations, median |e(g obs) mapped back - e(obs)|  (PSF turned | PSF not turned)")
    for g, r in res["regauss_obs"].items():
        a, b = r["psf_turned"], r["psf_not_turned"]
        print(f"  {g:9s} e1 {a['median_abs_e1']:.1e} e2 {a['median_abs_e2']:.1e}   |   e1 {b['median_abs_e1']:.1e} "
              f"e2 {b['median_abs_e2']:.1e}")
    for tag in ("original", "new"):
        m = res["models"][tag]
        print(f"\n{tag} ({res[tag]})          chi2   gap(noise) rel L2 i  |de1|   |de2|    m e1    m e2    c e1    "
              f"c e2")
        for g, r in m["per_g"].items():
            print(f"  {g:9s}          {r['chi2_median']:.3f}  {r['gap_noise_units_median']:.4f}    "
                  f"{r['rel_l2_i_median']:.4f}  {r['de1_vs_id_median']:.4f}  {r['de2_vs_id_median']:.4f}  "
                  f"{fmt(r['m_e1'])}  {fmt(r['m_e2'])}  {fmt(r['c_e1'], '{:+.4f}')}  {fmt(r['c_e2'], '{:+.4f}')}")
        a, s = m["avg_image"], m["mean_shape"]
        print(f"  D4 avg image       {a['chi2_median']:.3f}  spread {a['spread_noise_units_median']:.4f}               "
              f"        {fmt(a['m_e1'])}  {fmt(a['m_e2'])}  {fmt(a['c_e1'], '{:+.4f}')}  {fmt(a['c_e2'], '{:+.4f}')}")
        print(f"  mean of 8 shapes                                                  {fmt(s['m_e1'])}  "
              f"{fmt(s['m_e2'])}  {fmt(s['c_e1'], '{:+.4f}')}  {fmt(s['c_e2'], '{:+.4f}')}")
        print(f"  per-galaxy std of e over g (median): e1 {m['spread_e1_median']:.4f}, e2 {m['spread_e2_median']:.4f}")


def to_wandb(res, fig_path, x, recs, ib, n_images=4):
    from dp2_cutouts.deblend import tracking
    if not tracking.enabled():
        return
    wandb = tracking._import_wandb()
    if wandb is None:
        return
    os.environ.setdefault("WANDB_MODE", "offline")
    try:
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"), entity=os.environ.get("WANDB_ENTITY")
                         or None, name=f"d4 equivariance {res['original']} vs {res['new']}", group="diagnostics",
                         job_type="d4_equivariance", config=dict(original=res["original"], new=res["new"],
                                                                 n=res["n"], min_snr=res["min_snr"]),
                         dir=os.environ.get("WANDB_DIR") or None)
        keys = ["chi2_median", "gap_noise_units_median", "rel_l2_i_median", "de1_vs_id_median", "de2_vs_id_median",
                "m_e1", "m_e2", "c_e1", "c_e2", "R2_e1", "R2_e2"]
        rows = [[tag, g] + [r.get(k) for k in keys] for tag in ("original", "new")
                for g, r in res["models"][tag]["per_g"].items()]
        rows += [[tag, "D4 avg image", res["models"][tag]["avg_image"]["chi2_median"], None, None, None, None]
                 + [res["models"][tag]["avg_image"].get(k) for k in keys[5:]] for tag in ("original", "new")]
        log = {"d4/per_g": wandb.Table(columns=["model", "g"] + keys, data=rows),
               "d4/figure": wandb.Image(str(fig_path))}
        if tracking.images_enabled():
            obs = np.asarray(x["r_flux"])[..., ib]
            for i in range(min(int(n_images), len(obs))):
                s = float(np.percentile(np.abs(obs[i]), 99)) or 1.0
                stc = lambda a: np.clip(np.arcsinh(a / (0.1 * s)) / np.arcsinh(10.0), 0, 1)  # noqa: E731
                lines = []
                for tag in ("original", "new"):
                    R = recs[tag][:, i, ..., ib]
                    lines.append(np.concatenate([stc(obs[i])] + [stc(r) for r in R], axis=1))
                    lines.append(np.concatenate([np.full_like(obs[i], 0.5)]
                                                + [0.5 + 0.5 * np.clip((r - R[0]) / (0.05 * s), -1, 1) for r in R],
                                                axis=1))
                log.setdefault("d4/realigned", []).append(wandb.Image(
                    (255 * np.concatenate(lines, axis=0)).astype(np.uint8),
                    caption="rows: original, its gap to g = id (x20), flat8, its gap; columns: observation, then the "
                            "8 g realigned (" + ", ".join(res["group"]) + ")"))
        run.log(log)
        run.finish()
        print(f"[wandb] D4 diagnostic logged (mode {os.environ.get('WANDB_MODE')})", flush=True)
    except Exception as e:  # noqa: BLE001 - tracking is a convenience
        print(f"[wandb] D4 diagnostic not logged ({e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--ref", default="dbl2_rubin_vae")
    ap.add_argument("--new", default="dbl2_rubin_vae_flat8")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--min-snr", type=float, default=100.0)
    ap.add_argument("--max-gpu-s", type=float, default=300.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config, [])
    res = run(cfg, a.ref, a.new, a.n, a.min_snr, max_gpu_s=a.max_gpu_s, out=a.out)
    print_tables(res)


if __name__ == "__main__":
    main()
