# psf_leakage.py
# Anna Preto
# AstroDeep Project
# PSF leakage of the two Rubin VAEs (2026-11-29, after d4_equivariance.py: c e2 ~ -0.03 for both models, surviving
# the D4 average). CPU only, nothing trained.
#   The same galaxies as d4_equivariance.py (latent_refine_test.select_rows: 128 val galaxies at S/N_i >= 100, seed
#   0); reconstruction at the posterior mean mu, identity orientation (the g = r0 of the D4 diagnostic); REGAUSS e1, e2
#   in i of the observation and of each reconstruction (evaluate.measure_rubin, the catalogue Gaussian PSF), the
#   catalogue PSF distortion psf_e1_i, psf_e2_i. Those measurements are written per galaxy (psf_leakage.npz), so
#   that nothing has to be recomputed next time (the D4 json only kept summaries).
#   Joint least-squares fit per component i = 1, 2 and per model:
#       e_rec_i - e_obs_i = c_i + m_i e_obs_i + alpha_i e_PSF_i
#   (the same m, c as compare_rubin_vaes.py: e_rec = (1 + m) e_obs + c, with the PSF term added), and the fit
#   without the PSF term. 95 % intervals: HC3 standard errors (normal) and the percentile bootstrap over galaxies
#   (paired: the same resampled galaxies for both models, hence also the intervals of the differences new - original).
#   Reported: m, c, alpha, c without the PSF term, the share of c carried by alpha <e_PSF>, the mean and spread of
#   e_PSF in the sample, corr(e_obs, e_PSF), the partial R^2 of the PSF term.
#   A correlation with the PSF is not a proof that the network leaks the PSF: e_PSF also tracks the observing
#   conditions, the residual PSF error of REGAUSS on the observation (which enters e_obs on both sides) and the
#   Gaussian PSF model used by REGAUSS. The causal test would be to change the PSF scalars given to the network at a
#   fixed image (not done here).
# Output: printed table, psf_leakage.json, psf_leakage.npz, psf_leakage.png in --out (default
# <deblend>/diagnostics/psf_leakage), and with DP2_WANDB=1 a W&B run (group diagnostics): coefficient table, figure.
# Usage: JAX_PLATFORMS=cpu python scripts/inspect/psf_leakage.py config/ml_jeanzay.yaml [--ref dbl2_rubin_vae]
#            [--new dbl2_rubin_vae_flat8] [--n 128] [--min-snr 100] [--boot 5000] [--out DIR]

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
TAGS = ("original", "new")
COEFS = ("c", "m", "alpha")


def note(msg):
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        rss = float("nan")
    print(f"[{time.time() - T0:6.1f} s, peak {rss:5.1f} GB] {msg}", flush=True)


# ----------------------------------------------------------------------------- measurements
def measure(cfg, ref, new, n, min_snr, seed=0, chunk=64):
    # Per galaxy: e_obs, e_rec of both models (REGAUSS, i band), e_PSF, S/N_i, dataset rows.
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data, evaluate
    from latent_refine_test import load_rubin_vae, select_rows
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i"] + data.psf_columns(cfg)))
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    keep, _ = data.d1_keep(cfg, st.meta)
    rows, _ = select_rows(st.meta, keep, ((float(min_snr), 1e9),), int(n), seed)
    if len(rows) == 0:
        raise RuntimeError(f"no validation galaxy at S/N_i >= {min_snr}")
    x, _ = data.D1Batches(cfg, "val", len(rows), False, indices=rows, fields=("rubin",), meta_columns=cols)[0]
    mrows = st.meta.iloc[rows].reset_index(drop=True)
    note(f"{len(rows)} val galaxies at S/N_i >= {min_snr:g} read (the galaxies of d4_equivariance.py)")
    valid = np.asarray(x["r_w"]) > 0
    obs = evaluate.measure_rubin(np.asarray(x["r_flux"]), valid, mrows, cfg, "o", 6.0)
    out = dict(rows=np.asarray(rows), snr_i=mrows["snr_i"].to_numpy(float),
               e_obs=obs[["o_e1_rg", "o_e2_rg"]].to_numpy(float),
               e_psf=mrows[["psf_e1_i", "psf_e2_i"]].to_numpy(float))
    for tag, run_ in zip(TAGS, (ref, new)):
        enc, dec, sr = load_rubin_vae(cfg, run_)
        scale = jnp.asarray(sr, jnp.float32)
        f = jax.jit(lambda xi, c, enc=enc, dec=dec, scale=scale: dec(enc(xi, cond=c)[0], cond=c) * scale)
        rec = []
        for s in range(0, len(rows), chunk):
            c = None if x.get("r_psf") is None else jnp.asarray(x["r_psf"][s:s + chunk])
            rec.append(np.asarray(f(jnp.asarray(x["r_in"][s:s + chunk]), c)))
        rec = np.concatenate(rec)
        m = evaluate.measure_rubin(rec, valid, mrows, cfg, "s", 6.0)
        out[f"e_rec_{tag}"] = m[["s_e1_rg", "s_e2_rg"]].to_numpy(float)
        note(f"{tag} ({run_}): reconstructions at mu measured ({jax.devices()[0].platform})")
    return out


# ----------------------------------------------------------------------------- fits
def ols(X, y):
    # Least squares with HC3 standard errors. X (n, p) with the constant column.
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    meat = X.T @ (X * (r / (1 - h)) [:, None] ** 2)
    cov = xtx_inv @ meat @ xtx_inv
    return beta, np.sqrt(np.diag(cov)), r


def design(e_obs, e_psf, with_psf=True):
    cols = [np.ones_like(e_obs), e_obs] + ([e_psf] if with_psf else [])
    return np.stack(cols, 1)


def fit_all(meas, boot=5000, seed=0):
    # Per component and model: c, m, alpha (HC3 and bootstrap 95 %), c and m without the PSF term, diagnostics;
    # paired bootstrap of the differences new - original.
    from dp2_cutouts.deblend.evaluate import valid_e
    rng = np.random.default_rng(seed)
    res = dict(components={})
    for j, q in enumerate(("e1", "e2")):
        eo, ep = valid_e(meas["e_obs"][:, j]), meas["e_psf"][:, j]
        er = {t: valid_e(meas[f"e_rec_{t}"][:, j]) for t in TAGS}
        ok = np.isfinite(eo) & np.isfinite(ep) & np.all([np.isfinite(er[t]) for t in TAGS], axis=0)
        eo, ep = eo[ok], ep[ok]
        n = int(ok.sum())
        comp = dict(n=n, e_psf_mean=float(ep.mean()), e_psf_std=float(ep.std()),
                    e_psf_mean_se=float(ep.std(ddof=1) / np.sqrt(n)), corr_eobs_epsf=float(np.corrcoef(eo, ep)[0, 1]),
                    models={})
        idx = rng.integers(0, n, (int(boot), n))
        boots = {}
        for t in TAGS:
            y = er[t][ok] - eo
            b, se, r = ols(design(eo, ep), y)
            b0, se0, r0 = ols(design(eo, ep, False), y)
            bb = np.empty((int(boot), 5))
            for k, ii in enumerate(idx):
                bb[k, :3] = np.linalg.lstsq(design(eo[ii], ep[ii]), y[ii], rcond=None)[0]
                bb[k, 3:] = np.linalg.lstsq(design(eo[ii], ep[ii], False), y[ii], rcond=None)[0]
            boots[t] = bb
            lo, hi = np.percentile(bb, [2.5, 97.5], axis=0)
            mdl = {}
            for i, name in enumerate(COEFS):
                mdl[name] = dict(value=float(b[i]), se_hc3=float(se[i]), ci_hc3=[float(b[i] - 1.96 * se[i]),
                                                                                  float(b[i] + 1.96 * se[i])],
                                 ci_boot=[float(lo[i]), float(hi[i])])
            for i, name in enumerate(("c_no_psf", "m_no_psf")):
                mdl[name] = dict(value=float(b0[i]), se_hc3=float(se0[i]),
                                 ci_hc3=[float(b0[i] - 1.96 * se0[i]), float(b0[i] + 1.96 * se0[i])],
                                 ci_boot=[float(lo[3 + i]), float(hi[3 + i])])
            mdl["alpha_t"] = float(b[2] / se[2]) if se[2] > 0 else None
            mdl["alpha_times_mean_psf"] = float(b[2] * ep.mean())
            ss0, ss1 = float((r0 ** 2).sum()), float((r ** 2).sum())
            mdl["partial_R2_psf"] = float(1 - ss1 / ss0) if ss0 > 0 else None
            mdl["y"] = y
            comp["models"][t] = mdl
        d = boots["new"] - boots["original"]
        lo, hi = np.percentile(d, [2.5, 97.5], axis=0)
        comp["diff_new_minus_original"] = {
            name: dict(value=float(comp["models"]["new"][name]["value"] - comp["models"]["original"][name]["value"]),
                       ci_boot=[float(lo[i]), float(hi[i])])
            for i, name in enumerate(COEFS + ("c_no_psf", "m_no_psf"))}
        comp["e_obs"], comp["e_psf"] = eo, ep
        res["components"][q] = comp
    return res


def jsonable(v):
    if isinstance(v, dict):
        return {k: jsonable(u) for k, u in v.items() if not isinstance(u, np.ndarray)}
    if isinstance(v, (list, tuple)):
        return [jsonable(u) for u in v]
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    return v


# ----------------------------------------------------------------------------- report
def ci(d, key="ci_boot", f="{:+.4f}"):
    return f"{f.format(d['value'])} [{f.format(d[key][0])}, {f.format(d[key][1])}]"


def print_table(res):
    print(f"\nPSF leakage: original = {res['original']}, new = {res['new']}; {res['n']} val galaxies at S/N_i >= "
          f"{res['min_snr']:g}; e_rec_i - e_obs_i = c_i + m_i e_obs_i + alpha_i e_PSF_i (REGAUSS, i band, at mu)")
    print("95 % intervals: percentile bootstrap over galaxies (HC3 in the json)")
    for q, comp in res["components"].items():
        print(f"\n{q}: n = {comp['n']}, <e_PSF> = {comp['e_psf_mean']:+.4f} +- {comp['e_psf_mean_se']:.4f} "
              f"(std {comp['e_psf_std']:.4f}), corr(e_obs, e_PSF) = {comp['corr_eobs_epsf']:+.3f}")
        print(f"  {'':22s}{'original':>34s}{'flat8':>34s}{'flat8 - original':>34s}")
        for name, label in (("c_no_psf", "c without PSF term"), ("m_no_psf", "m without PSF term"), ("c", "c"),
                            ("m", "m"), ("alpha", "alpha")):
            a, b = comp["models"]["original"][name], comp["models"]["new"][name]
            dd = comp["diff_new_minus_original"][name]
            print(f"  {label:22s}{ci(a):>34s}{ci(b):>34s}{ci(dd):>34s}")
        for key, label, f in (("alpha_t", "alpha / se (HC3)", "{:+.2f}"),
                              ("alpha_times_mean_psf", "alpha <e_PSF>", "{:+.4f}"),
                              ("partial_R2_psf", "partial R2 of PSF", "{:.3f}")):
            a, b = comp["models"]["original"][key], comp["models"]["new"][key]
            print(f"  {label:22s}{(f.format(a) if a is not None else 'n/a'):>34s}"
                  f"{(f.format(b) if b is not None else 'n/a'):>34s}")


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grid = "#3d3d3d", "#e2e2e2"
    col = dict(original=ORIGINAL_COLOR, new=NEW_COLOR)
    lab = dict(original="original (conv)", new="flat8")
    fig, ax = plt.subplots(2, 3, figsize=(17, 10))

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

    # Row 1, columns 1-2: partial residuals against e_PSF with the fitted alpha.
    for j, q in enumerate(("e1", "e2")):
        a = ax[0, j]
        comp = res["components"][q]
        eo, ep = comp["e_obs"], comp["e_psf"]
        xs = np.linspace(ep.min(), ep.max(), 50)
        for t, mk in (("original", "o"), ("new", "s")):
            md = comp["models"][t]
            pr = md["y"] - md["c"]["value"] - md["m"]["value"] * eo
            a.scatter(ep, pr, s=20, marker=mk, color=col[t], edgecolor="white", lw=0.6, alpha=0.8)
            a.plot(xs, md["alpha"]["value"] * xs, color=col[t], lw=2,
                   label=f"{lab[t]}: α = {ci(md['alpha'], f='{:+.2f}')}")
        a.axhline(0, color=ink, lw=0.8)
        a.axvline(0, color=ink, lw=0.8)
        a.legend(fontsize=8, frameon=False, loc="upper left")
        style(a, f"{q}: partial residual vs PSF", f"{q} of the PSF (catalogue, i band)",
              f"e_rec − e_obs − c − m e_obs  ({q})")
    # Row 1, column 3: distribution of the PSF ellipticity in the sample.
    a = ax[0, 2]
    for j, (q, ls) in enumerate((("e1", "-"), ("e2", "--"))):
        comp = res["components"][q]
        a.hist(comp["e_psf"], bins=20, histtype="step", lw=2, ls=ls, color=ink if j == 0 else "#9c9c9c",
               label=f"PSF {q}: mean {comp['e_psf_mean']:+.4f} ± {comp['e_psf_mean_se']:.4f}")
        a.axvline(comp["e_psf_mean"], color=ink if j == 0 else "#9c9c9c", ls=ls, lw=1)
    a.axvline(0, color=ink, lw=0.8)
    a.legend(fontsize=8, frameon=False)
    style(a, "PSF ellipticity of the selected galaxies", "PSF distortion (i band)", "galaxies")
    # Row 2: coefficients with 95 % bootstrap intervals; c with and without the PSF term.
    rows_ = [("c", ("c_no_psf", "c"), ("without PSF term", "with PSF term")), ("m", ("m_no_psf", "m"),
             ("without PSF term", "with PSF term")), ("α", ("alpha",), ("",))]
    for a, (title, keys, klab) in zip(ax[1], rows_):
        ticks, labels = [], []
        yv = 0
        for q in ("e1", "e2"):
            for key, kl in zip(keys, klab):
                for t, mk in (("original", "o"), ("new", "s")):
                    d = res["components"][q]["models"][t][key]
                    a.errorbar(d["value"], yv, xerr=[[d["value"] - d["ci_boot"][0]], [d["ci_boot"][1] - d["value"]]],
                               fmt=mk, color=col[t], ms=8, lw=2, capsize=3,
                               mfc=col[t] if key not in ("c_no_psf", "m_no_psf") else "white")
                    ticks.append(yv)
                    labels.append(f"{q} {lab[t]} {kl}".strip())
                    yv += 1
            yv += 0.6
        a.axvline(0, color=ink, lw=0.8)
        a.set_yticks(ticks)
        a.set_yticklabels(labels, fontsize=8)
        a.invert_yaxis()
        style(a, f"{title} (95 % bootstrap; open = fit without the PSF term)" if len(keys) > 1
              else f"{title} (95 % bootstrap)")
    fig.suptitle(f"PSF leakage of the Rubin VAEs: e_rec − e_obs = c + m e_obs + α e_PSF — {res['n']} val galaxies at "
                 f"S/N_i ≥ {res['min_snr']:g}, REGAUSS i band, reconstruction at μ", fontsize=13, color=ink, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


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
                         or None, name=f"psf leakage {res['original']} vs {res['new']}", group="diagnostics",
                         job_type="psf_leakage", config=dict(original=res["original"], new=res["new"], n=res["n"],
                                                             min_snr=res["min_snr"], boot=res["boot"]),
                         dir=os.environ.get("WANDB_DIR") or None)
        rows = []
        for q, comp in res["components"].items():
            for t in TAGS:
                for name in COEFS + ("c_no_psf", "m_no_psf"):
                    d = comp["models"][t][name]
                    rows.append([q, t, name, d["value"], d["ci_boot"][0], d["ci_boot"][1], d["se_hc3"]])
        run.log({"psf_leakage/coefficients": wandb.Table(columns=["component", "model", "coefficient", "value",
                                                                  "ci95_lo", "ci95_hi", "se_hc3"], data=rows),
                 "psf_leakage/figure": wandb.Image(str(fig_path))})
        run.summary.update({f"{q}/{t}/{name}": comp["models"][t][name]["value"] for q, comp in res["components"].items()
                            for t in TAGS for name in COEFS + ("c_no_psf",)})
        run.finish()
        print(f"[wandb] PSF leakage logged (mode {os.environ.get('WANDB_MODE')})", flush=True)
    except Exception as e:  # noqa: BLE001 - tracking is a convenience
        print(f"[wandb] PSF leakage not logged ({e})", flush=True)


def run(cfg, ref="dbl2_rubin_vae", new="dbl2_rubin_vae_flat8", n=128, min_snr=100.0, boot=5000, out=None):
    from dp2_cutouts.deblend import data
    out = Path(out or (data.deblend_dir(cfg) / "diagnostics" / "psf_leakage"))
    out.mkdir(parents=True, exist_ok=True)
    npz = out / "psf_leakage.npz"
    if npz.exists() and json.loads(str(np.load(npz)["meta"])) == dict(ref=ref, new=new, n=int(n),
                                                                      min_snr=float(min_snr)):
        meas = {k: v for k, v in np.load(npz).items() if k != "meta"}
        note(f"per-galaxy measurements reused from {npz}")
    else:
        meas = measure(cfg, ref, new, n, min_snr)
        np.savez(npz, meta=json.dumps(dict(ref=ref, new=new, n=int(n), min_snr=float(min_snr))), **meas)
    res = dict(original=ref, new=new, n=int(len(meas["rows"])), min_snr=float(min_snr), boot=int(boot))
    res.update(fit_all(meas, boot))
    note("fits done")
    fig = plot(res, out / "psf_leakage.png")
    (out / "psf_leakage.json").write_text(json.dumps(jsonable(res), indent=2))
    to_wandb(res, fig)
    note(f"written to {out}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--ref", default="dbl2_rubin_vae")
    ap.add_argument("--new", default="dbl2_rubin_vae_flat8")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--min-snr", type=float, default=100.0)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--out")
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config, [])
    res = run(cfg, a.ref, a.new, a.n, a.min_snr, a.boot, a.out)
    print_table(res)


if __name__ == "__main__":
    main()
