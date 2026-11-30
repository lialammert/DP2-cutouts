# posthoc_mlp.py
# Anna Preto
# AstroDeep Project
# Non-linear post-hoc read-out of the frozen students A / B (2026-11-30, Anna). A, B, K1, K2 frozen; two small MLPs
# per student predict the teacher mean mu (K1 posterior of the VIS target) in the standardised latent space (MSE):
#   MLP 1  the student's convolutional embedding (128D, after the Dense 128) + PSF -> 256 -> 128 -> 32
#   MLP 2  the empirical mean and log-variance of the student's 32 latent draws + PSF -> 256 -> 128 -> 32
# SiLU, Adam, early stopping on 15 % of the training galaxies; no sweep. Saved inputs only:
#   set G  (MLP 1) the Gram matrices of Test 3 (student_probes/probe_grams.npz: 2000 D2 train / 500 D2 val
#          galaxies): the Dense-128 features are recovered from their Gram matrix up to an invertible linear map
#          (eigendecomposition), which the first Dense layer absorbs; baseline = the kernel ridge probe of Test 3.
#   set C  (MLP 2) the ab_predict caches (ab_eval_3000): trained on the D2 val cache (3000, never used to train A / B)
#          and evaluated on the D2 test cache (3000), both unrecognized blends; baseline = a ridge on the same inputs.
# Evaluation on the held-out galaxies: latent R^2 (mean per dimension and variance-weighted), then the predicted
# latents decoded by K1 (VIS) and K2 (Rubin): R^2_id, rho^2, m, c of e1 / e2 against the Euclid VIS reference, by S/N,
# separation and flux ratio, and the residual alignment with the central-companion axis (cos 2(phi - theta),
# e_parallel). The original students: the decoded mean latent and, on set C, the mean of the single-draw shapes. GPU:
# the decodings only (a few seconds); the MLPs train in seconds.
# A failed MLP does not prove the information absent. Outputs <out>/posthoc_mlp.json, a figure, a printed summary.
# Usage: python scripts/inspect/posthoc_mlp.py <ML config> [--grams PATH] [--cache DIR] [--out DIR]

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
RUNS = ("A", "B")


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def nanmean(a, axis=None):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


# ----------------------------------------------------------------------------- models
def mlp_fit(X, Y, tr, seed=0, epochs=600, patience=40):
    # MLP 256 -> 128 -> 32 (SiLU) on standardised inputs / targets (train statistics), MSE, Adam 1e-3, early stopping
    # on 15 % of the training rows; returns predictions for every row in the target's original units
    import keras
    keras.utils.set_random_seed(seed)
    xm, xs = X[tr].mean(0), X[tr].std(0) + 1e-6
    ym, ys = Y[tr].mean(0), Y[tr].std(0) + 1e-6
    Xs, Ys = ((X - xm) / xs).astype(np.float32), ((Y - ym) / ys).astype(np.float32)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(tr)
    nv = max(int(0.15 * len(perm)), 1)
    iv, it = perm[:nv], perm[nv:]
    model = keras.Sequential([keras.Input((X.shape[1],)), keras.layers.Dense(256, activation="silu"),
                              keras.layers.Dense(128, activation="silu"), keras.layers.Dense(Y.shape[1])])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    h = model.fit(Xs[it], Ys[it], validation_data=(Xs[iv], Ys[iv]), epochs=epochs, batch_size=128, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)])
    pred = np.asarray(model.predict(Xs, batch_size=1024, verbose=0)) * ys + ym
    return pred, dict(epochs=len(h.history["loss"]), best_val_mse=float(np.min(h.history["val_loss"])))


def features_from_gram(K, tr, rank=None, tol=1e-6):
    # rows x r features whose Gram matrix is K (top eigenpairs): the original features up to an orthogonal map.
    # rank: the number of features behind K (the Gram matrices are float32: without it, round-off adds hundreds of
    # spurious directions)
    w, U = np.linalg.eigh(np.asarray(K, np.float64))
    order = np.argsort(w)[::-1]
    w, U = w[order], U[:, order]
    keep = w > tol * w[0]
    if rank:
        keep &= np.arange(len(w)) < int(rank)
    return U[:, keep] * np.sqrt(w[keep])


def latent_r2(Y, P):
    ok = np.all(np.isfinite(P), 1)
    Y, P = Y[ok], P[ok]
    sse, sst = ((Y - P) ** 2).sum(0), ((Y - Y.mean(0)) ** 2).sum(0)
    with np.errstate(all="ignore"):
        per = 1 - sse / sst
    return dict(mean_per_dim=float(nanmean(per)), variance_weighted=float(1 - sse.sum() / sst.sum()),
                median_per_dim=float(np.nanmedian(per)), n=int(ok.sum()))


def latent_r2_boot(Y, Pa, Pb, rng, n_boot=300):
    # paired difference of the variance-weighted latent R^2, a - b
    f = lambda i: latent_r2(Y[i], Pa[i])["variance_weighted"] - latent_r2(Y[i], Pb[i])["variance_weighted"]  # noqa: E731
    pt = f(np.arange(len(Y)))
    bs = [f(rng.integers(0, len(Y), len(Y))) for _ in range(n_boot)]
    return dict(value=float(pt), ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])])


# ----------------------------------------------------------------------------- data
def meta_for(cfg, rows):
    # D2 metadata of the rows: PSF scalars (18, K2's condition, standardised as the loaders do), the i-band PSF for
    # REGAUSS, sub-pixel positions, partner geometry
    import ab_predict as ap
    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs.store import Store
    cols = list(dict.fromkeys(ap.columns(cfg, "d2") + list(data.psf_columns(cfg))))
    st = Store(cfg.dataset_dir("d2"), cols, shared=True)
    meta = st.meta
    m = meta.iloc[rows].reset_index(drop=True)
    raw = data.psf_raw(m, cfg)
    z = np.zeros(len(m), int)
    psf18 = data.psf_features(raw, z, z.astype(bool), data.load_psf_stats(cfg))
    part = ap.partner_table(meta, m)
    n_r, n_e = int(cfg["rubin"]["stamp_px"]), int(cfg["euclid"]["stamp_px"])
    pos = ac.positions_d2(m, part, n_r, n_e, float(cfg["euclid"]["pixel_scale"]))
    g = lambda k, d=np.nan: m[k].to_numpy(float) if k in m else np.full(len(m), d)  # noqa: E731
    c = (n_r - 1) / 2.0
    has_p = np.isfinite(part["euclid_ra"].to_numpy(float)) | (m["partner_kept"].to_numpy(bool) if "partner_kept" in m
                                                             else np.zeros(len(m), bool))
    if "partner_euclid_object_id" in m:
        has_p &= m["partner_euclid_object_id"].to_numpy(np.int64) != -1
    dv = pos["p_e"] - pos["t_e"]
    return dict(psf18=psf18, sig=g("psf_sigma_i", 0.7) / ac.RS, pe1=g("psf_e1_i", 0.0), pe2=g("psf_e2_i", 0.0),
                k2_xy=np.stack([c + g("rubin_subpixel_dx", 0.0), c + g("rubin_subpixel_dy", 0.0)], 1),
                t_e=pos["t_e"], theta=np.where(has_p, np.arctan2(dv[:, 1], dv[:, 0]), np.nan),
                sep=np.where(has_p, pos["sep_arcsec"], np.nan),
                flux_ratio=10 ** (-0.4 * (g("partner_vis_mag") - g("euclid_vis_mag"))), snr=g("snr_i"))


def set_g(path):
    import student_diagnostics as sd
    Ks, dims, d, tr, va = sd.load_grams(path)
    X = {r: features_from_gram(Ks[r]["dense_post"], tr, dims.get(f"{r}__dense_post"))
         for r in RUNS if r in Ks and "dense_post" in Ks[r]}
    return dict(X=X, d=d, tr=tr, va=va, Ks=Ks)


def set_c(cache, train_split, eval_split):
    import audit_frugal as af
    keys = ("rows", "z_A", "z_B", "z_teacher_mu", "sep_arcsec", "pos_t_e", "pos_p_e", "pos_t_r", "pos_p_r") + \
        tuple(f"meta_{k}" for k in ("snr_i", "euclid_vis_mag", "partner_vis_mag", "rubin_subpixel_dx",
                                    "rubin_subpixel_dy", "rc_offset_x_px", "rc_offset_y_px")) + \
        tuple(f"cal_{s}_{r}_{q}" for s in ("rubin", "vis") for r in RUNS for q in ("e1_rg", "e2_rg"))
    a = af.load(cache, "d2", train_split, keys)
    b = af.load(cache, "d2", eval_split, keys) if eval_split != train_split else None
    if a is None:
        return None
    if b is None:                                    # one cache only (tests): split it in two
        n = len(a["rows"])
        tr, va = np.arange(n // 2), np.arange(n // 2, n)
        return dict(c=a, tr=tr, va=va)
    c = {k: np.concatenate([a[k], b[k]]) for k in a if k in b and k != "_files" and np.ndim(a[k]) > 0}
    tr, va = np.arange(len(a["rows"])), np.arange(len(a["rows"]), len(a["rows"]) + len(b["rows"]))
    return dict(c=c, tr=tr, va=va)


# ----------------------------------------------------------------------------- decoding and shapes
def decode_shapes(cfg, camp, Z, mt, vpsf, batch=256):
    # K1 VIS and K2 Rubin decodings of the latents Z (N, 32) -> REGAUSS shapes (VIS at the target, Rubin at K2's
    # stamp position), as the other diagnostics measure them
    k1e, k1d = camp.parts["k1"]
    k2d = camp.parts["k2"]
    ve, rb = [], []
    for s in range(0, len(Z), batch):
        z = np.asarray(Z[s:s + batch], np.float32)
        ve.append(np.asarray(camp.decode(k1d, z, camp.se))[..., 0])
        rb.append(np.asarray(camp.decode(k2d, z, camp.sr, mt["psf18"][s:s + batch]))[..., ac.IB])
    ve, rb = np.concatenate(ve), np.concatenate(rb)
    onev, oner = np.ones(ve.shape[1:], bool), np.ones(rb.shape[1:], bool)
    items = [(ve[i].astype(np.float64), onev, mt["t_e"][i], vpsf) for i in range(len(Z))]
    items += [(rb[i].astype(np.float64), oner, mt["k2_xy"][i], float(mt["sig"][i]), float(mt["pe1"][i]),
               float(mt["pe2"][i])) for i in range(len(Z))]
    res = ac.shapes_at_many(items)
    out = {}
    for side, part in (("vis", res[:len(Z)]), ("rubin", res[len(Z):])):
        e1 = np.array([r["e1_rg"] if r["e1_rg"] is not None else np.nan for r in part], float)
        e2 = np.array([r["e2_rg"] if r["e2_rg"] is not None else np.nan for r in part], float)
        bad = ~(np.hypot(e1, e2) < 1)
        out[side] = (np.where(bad, np.nan, e1), np.where(bad, np.nan, e2))
    return out


def euclid_ref(cfg, rows, vpsf):
    # the Euclid VIS reference of the evaluated targets: REGAUSS of the masked VIS target (the loaders' E_c)
    from dp2_cutouts.deblend import data
    ds = data.D2Batches(cfg, "val", 256, False, indices=np.asarray(rows))
    e1, e2 = [], []
    for bi in range(len(ds)):
        x, _ = ds[bi]
        n_e = x["e_flux"].shape[1]
        te = (n_e - 1) / 2.0 - 0.5
        items = [(np.asarray(x["e_flux"][i, ..., 0], np.float64), np.asarray(x["e_w"][i, ..., 0]) > 0,
                  np.array([te, te]), vpsf) for i in range(len(x["e_flux"]))]
        r = ac.shapes_at_many(items)
        e1 += [v["e1_rg"] if v["e1_rg"] is not None else np.nan for v in r]
        e2 += [v["e2_rg"] if v["e2_rg"] is not None else np.nan for v in r]
    e1, e2 = np.array(e1, float), np.array(e2, float)
    bad = ~(np.hypot(e1, e2) < 1)
    return np.where(bad, np.nan, e1), np.where(bad, np.nan, e2)


def shape_report(S, ref, mt, rng, n_boot, base_methods):
    # metrics against the Euclid reference: all, by S/N, separation, flux ratio; residual alignment; paired R^2
    out = {}
    bins = dict(snr_i=(mt["snr"], cs.SNR_EDGES), separation=(mt["sep"], cs.SEP_EDGES),
                flux_ratio=(mt["flux_ratio"], cs.FR_EDGES))
    th = mt["theta"]
    for m, sides in S.items():
        o = {}
        for side, (e1, e2) in sides.items():
            r = dict(all={q: cs.metrics(v, ref[j]) for j, (q, v) in enumerate((("e1", e1), ("e2", e2)))})
            for bname, (v, edges) in bins.items():
                r[bname] = cs.binned(lambda s, e1=e1, e2=e2: {q: cs.metrics(x[s], ref[j][s]) for j, (q, x)
                                                              in enumerate((("e1", e1), ("e2", e2)))}, v, edges)
            if np.isfinite(th).any():
                c2t, s2t = np.cos(2 * th), np.sin(2 * th)
                ee = np.hypot(e1, e2)
                epar = e1 * c2t + e2 * s2t
                with np.errstate(all="ignore"):
                    cos2 = np.where(ee > 0, epar / ee, np.nan)
                sep = mt["sep"]
                r["alignment"] = {k: dict(cos2=float(nanmean(cos2[s])), e_par=float(nanmean(epar[s])),
                                          n=int(np.isfinite(cos2[s]).sum()))
                                  for k, s in (("all", np.isfinite(th)), ("sep<1\"", sep < 1.0))}
            o[side] = r
        out[m] = o
    paired = {}
    for m in S:
        if "MLP" not in m:
            continue
        for b in base_methods:
            if b not in S or b.split(" ")[0] != m.split(" ")[0]:     # same student only
                continue
            for side in S[m]:
                for j, q in enumerate(("e1", "e2")):
                    x, y = S[m][side][j], S[b][side][j]
                    hi = mt["snr"] >= 50
                    paired[f"{m} - {b} | {side} {q}"] = dict(
                        all=cs.paired(x, y, ref[j], n_boot, rng), snr50=cs.paired(x[hi], y[hi], ref[j][hi], n_boot, rng))
    return dict(metrics=out, paired=paired)


# ----------------------------------------------------------------------------- main
def run(cfg, grams=None, cache=None, out=None, c_train="val", c_eval="test", n_boot=200, seed=0, usetex=False):
    import student_diagnostics as sd
    from dp2_cutouts.deblend import data, evaluate
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    grams = Path(grams or base / "student_probes" / "probe_grams.npz")
    cache = Path(cache or base / "ab_eval_3000")
    outd = Path(out or base / "posthoc_mlp")
    outd.mkdir(parents=True, exist_ok=True)
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / float(cfg["euclid"]["pixel_scale"])
    res = dict(note="A failed MLP does not prove the information absent.")
    camp = evaluate.Campaign(cfg, students=False)
    note("K1 / K2 loaded")
    # ---------------- set G: MLP 1 on the embedding
    if grams.exists():
        G = set_g(grams)
        d, tr, va = G["d"], G["tr"], G["va"]
        mu, P = d["mu"].astype(np.float64), d["psf"].astype(np.float64)
        lat, Z = {}, {"teacher mu": mu[va]}
        info = {}
        for r in RUNS:
            if r not in G["X"]:
                continue
            Xin = np.c_[G["X"][r], P]
            pred, info[f"MLP1 {r}"] = mlp_fit(Xin, mu, tr, seed)
            ridge, _ = sd.kr_probe(G["Ks"][r]["dense_post"], P, mu, tr, va)
            Z[f"{r} student (mean latent)"] = d[f"zmean{r}"][va].astype(np.float64)
            Z[f"{r} ridge (embedding)"] = ridge
            Z[f"{r} MLP1 (embedding)"] = pred[va]
            note(f"set G: MLP1 {r} trained ({info[f'MLP1 {r}']})")
        lat = {k: latent_r2(mu[va], v) for k, v in Z.items() if k != "teacher mu"}
        lat_paired = {f"{r} MLP1 - {b}": latent_r2_boot(mu[va], Z[f"{r} MLP1 (embedding)"], Z[f"{r} {b}"], rng)
                      for r in RUNS if f"{r} MLP1 (embedding)" in Z for b in ("student (mean latent)", "ridge (embedding)")}
        mt = meta_for(cfg, d["rows"][va])
        S = {k: decode_shapes(cfg, camp, v, mt, vpsf) for k, v in Z.items()}
        ref = (d["e1"][va], d["e2"][va])
        note("set G: decoded and measured")
        res["set_G"] = dict(n_train=int(len(tr)), n_eval=int(len(va)), training=info, latent_R2=lat,
                            latent_R2_paired=lat_paired,
                            shapes=shape_report(S, ref, mt, rng, n_boot,
                                                [k for k in Z if "student" in k or "ridge" in k]),
                            population="D2 val (the selection of D2, all blend kinds), as Test 3")
    else:
        res["set_G"] = dict(missing=f"{grams} not found (run student_diagnostics.py Test 3)")
    # ---------------- set C: MLP 2 on the student draws
    C = set_c(cache, c_train, c_eval)
    if C is None:
        res["set_C"] = dict(missing=f"no D2 {c_train} cache in {cache}")
    else:
        c, tr, va = C["c"], C["tr"], C["va"]
        mu = c["z_teacher_mu"].astype(np.float64)
        mt_all = meta_for(cfg, c["rows"])
        P = mt_all["psf18"].astype(np.float64)
        Z, info = {"teacher mu": mu[va]}, {}
        for r in RUNS:
            zr = c[f"z_{r}"].astype(np.float64)
            m_, lv_ = zr.mean(1), np.log(zr.var(1) + 1e-8)
            Xin = np.c_[m_, lv_, P]
            pred, info[f"MLP2 {r}"] = mlp_fit(Xin, mu, tr, seed)
            K, _ = sd.gram(Xin.astype(np.float32), tr)
            ridge, _ = sd.kr_probe(K, np.zeros((len(Xin), 0)), mu, tr, va)
            Z[f"{r} student (mean latent)"] = m_[va]
            Z[f"{r} ridge (draw moments)"] = ridge
            Z[f"{r} MLP2 (draw moments)"] = pred[va]
            note(f"set C: MLP2 {r} trained ({info[f'MLP2 {r}']})")
        lat = {k: latent_r2(mu[va], v) for k, v in Z.items() if k != "teacher mu"}
        lat_paired = {f"{r} MLP2 - {b}": latent_r2_boot(mu[va], Z[f"{r} MLP2 (draw moments)"], Z[f"{r} {b}"], rng)
                      for r in RUNS for b in ("student (mean latent)", "ridge (draw moments)")}
        mt = {k: (v[va] if np.ndim(v) else v) for k, v in mt_all.items()}
        S = {k: decode_shapes(cfg, camp, v, mt, vpsf) for k, v in Z.items()}
        for r in RUNS:                               # the mean of the single-draw shapes (cached)
            S[f"{r} student (mean of draw shapes)"] = {
                side: tuple(nanmean(np.where(np.abs(c[f"cal_{side}_{r}_{q}"][va]) < 1, c[f"cal_{side}_{r}_{q}"][va],
                                             np.nan), 1) for q in ("e1_rg", "e2_rg")) for side in ("vis", "rubin")}
        ref = euclid_ref(cfg, c["rows"][va], vpsf)
        note("set C: decoded and measured")
        res["set_C"] = dict(n_train=int(len(tr)), n_eval=int(len(va)), training=info, latent_R2=lat,
                            latent_R2_paired=lat_paired,
                            shapes=shape_report(S, ref, mt, rng, n_boot,
                                                [k for k in S if "student" in k or "ridge" in k]),
                            population=f"unrecognized blends; trained on D2 {c_train}, evaluated on D2 {c_eval}")
    (outd / "posthoc_mlp.json").write_text(json.dumps(res, indent=1, default=float))
    try:
        figure(ac.style(usetex), res, outd / "figures")
    except Exception as ex:                          # noqa: BLE001
        note(f"figure failed: {ex!r}")
    print_res(res)
    note(f"written to {outd}")
    return res


def figure(plt, res, figs):
    figs.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, sname in zip(axs, ("set_G", "set_C")):
        s = res.get(sname, {})
        if "shapes" not in s:
            continue
        M = s["shapes"]["metrics"]
        ms = list(M)
        for j, (side, mk) in enumerate((("vis", "o"), ("rubin", "s"))):
            y = [np.nanmean([M[m][side]["snr_i"][">=50"][q].get("R2", np.nan) for q in ("e1", "e2")])
                 if side in M[m] else np.nan for m in ms]
            ax.plot(y, np.arange(len(ms)) + 0.15 * (j - 0.5), mk, label=f"{side} decoding, S/N_i >= 50")
        lat = s.get("latent_R2", {})
        ax.plot([lat.get(m, {}).get("variance_weighted", np.nan) for m in ms], range(len(ms)), "k|", ms=12,
                label="latent R2 (variance-weighted)")
        ax.set_yticks(range(len(ms)), ms, fontsize=7)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("R2")
        ax.set_title(sname)
        ax.legend(fontsize=7)
    fig.savefig(figs / "posthoc_mlp.png")
    fig.savefig(figs / "posthoc_mlp.pdf")
    plt.close(fig)


def _p(o):
    if not o or "R2" not in o:
        return "-"
    v = o["R2"]
    return f"{v['value']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]"


def print_res(res):
    for sname in ("set_G", "set_C"):
        s = res.get(sname, {})
        print(f"\n========== {sname}: {s.get('population', s.get('missing'))} ==========")
        if "latent_R2" not in s:
            continue
        print(f"  n train {s['n_train']}, eval {s['n_eval']}; training {s['training']}")
        for m, v in s["latent_R2"].items():
            print(f"  latent R2 {m:32s} variance-weighted {v['variance_weighted']:+.3f} mean per dim "
                  f"{v['mean_per_dim']:+.3f} median {v['median_per_dim']:+.3f}")
        for k, v in s["latent_R2_paired"].items():
            print(f"  latent R2 paired {k:48s} {v['value']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]")
        M = s["shapes"]["metrics"]
        for m, sides in M.items():
            for side, r in sides.items():
                a, b = r["all"]["e1"], r["all"]["e2"]
                hi = r["snr_i"].get(">=80", {}), r["snr_i"].get("50-80", {})
                al = r.get("alignment", {})
                print(f"  {m:34s} {side:5s} R2 {a.get('R2', np.nan):+.3f}/{b.get('R2', np.nan):+.3f} rho2 "
                      f"{a.get('rho2', np.nan):.3f}/{b.get('rho2', np.nan):.3f} m {a.get('m', np.nan):+.3f}/{b.get('m', np.nan):+.3f} "
                      f"c {a.get('c', np.nan):+.4f}/{b.get('c', np.nan):+.4f} | S/N 50-80 R2 {hi[1].get('e1', {}).get('R2', np.nan):+.3f}/"
                      f"{hi[1].get('e2', {}).get('R2', np.nan):+.3f} >=80 {hi[0].get('e1', {}).get('R2', np.nan):+.3f}/"
                      f"{hi[0].get('e2', {}).get('R2', np.nan):+.3f} | align " + "; ".join(
                          f"{k} cos2 {v['cos2']:+.3f} e_par {v['e_par']:+.3f}" for k, v in al.items()))
        print("  paired R2 (method - baseline) [95 %]: all | S/N_i >= 50")
        for k, v in s["shapes"]["paired"].items():
            if "MLP" in k:
                print(f"    {k:70s} {_p(v['all'])} | {_p(v['snr50'])}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--grams")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--c-train", default="val")
    ap.add_argument("--c-eval", default="test")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.grams, a.cache, a.out, a.c_train, a.c_eval, a.n_boot, usetex=a.usetex)


if __name__ == "__main__":
    main()
