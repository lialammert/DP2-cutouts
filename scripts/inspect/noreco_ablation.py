# noreco_ablation.py
# Anna Preto
# AstroDeep Project
# "No reconstruction" ablation of student B (2026-11-30, Anna): is the ellipticity information in B's representations
# but badly used by the image decoders? K1, K2, B frozen; three small MLPs (256 -> 128, SiLU, MSE; the same PSF
# scalars as input to all three) predict the Euclid VIS ellipticity (e1, e2) of the central directly:
#   MLP 1  teacher   K1 latent (trained on K1 posterior draws, 8 per galaxy) -> e; applied to the teacher mean and
#                    draws, and transferred as is to B's draws (mean of the per-draw predictions) and mean latent
#   MLP 2  student   mean and log-variance of B's 32 draws -> e
#   MLP 3  embedding B's convolutional embedding (128D, recovered from the Test 3 Gram matrices) -> e
# against the existing VIS image decoder (K1's decoder on the teacher; on B the mean image, the mean of the single-draw
# shapes, the decoded mean latent), all on the same held-out galaxies:
#   D2 C  unrecognized blends of ab_predict: trained on the D2 val cache (3000, never used to train B), evaluated on
#         the D2 test cache (3000); MLP 1 and 2, decoders
#   D2 G  the Test 3 sample (2000 D2 train / 500 D2 val): MLP 3, MLP 1 / 2 on what it saved (teacher mean, B mean
#         latent: no draws there), the decoded mean latent
#   D1    the D1 test cache (3000 isolated galaxies), split at random in two halves (no D1 train cache; both halves
#         unseen by B): MLP 1 and 2, decoders
# Metrics by S/N_i: R^2_id, rho^2, m, c, RMSE of e1 / e2 (Euclid as reference); D2: the alignment with the
# central-companion axis (cos 2(phi - theta), e_parallel); paired R^2 differences; predicted vs observed hexbins. CPU
# only, no model is run; missing Euclid / decoder shapes are measured once (REGAUSS) and saved.
# Usage: python scripts/inspect/noreco_ablation.py <ML config> [--cache DIR] [--grams PATH] [--out DIR]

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
SNR = cs.SNR_EDGES
RUN = "B"


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def nanmean(a, axis=None):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=axis)


# ----------------------------------------------------------------------------- MLP
class MLP:
    # 256 -> 128 -> out (SiLU), standardised inputs / targets (train statistics), MSE, Adam 1e-3, early stopping on
    # 15 % of the training rows; .predict applies the same standardisation to any input
    def __init__(self, X, Y, seed=0, epochs=600, patience=40, groups=None):
        import keras
        keras.utils.set_random_seed(seed)
        # groups: the galaxy of each row (several draws per galaxy): the early-stopping rows are whole galaxies, so
        # that memorising a galaxy's draws does not look like generalisation
        ok = np.all(np.isfinite(X), 1) & np.all(np.isfinite(Y), 1)
        X, Y = X[ok], Y[ok]
        groups = np.arange(len(X)) if groups is None else np.asarray(groups)[ok]
        self.ym = np.zeros(Y.shape[1])
        if len(X) < 20:                              # nothing to learn from: NaN predictions, said so
            self.model, self.info = None, dict(n_train=int(len(X)), skipped="fewer than 20 valid training rows")
            return
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-6
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-6
        Xs, Ys = ((X - self.xm) / self.xs).astype(np.float32), ((Y - self.ym) / self.ys).astype(np.float32)
        ug = np.random.default_rng(seed).permutation(np.unique(groups))
        held = np.isin(groups, ug[:max(int(0.15 * len(ug)), 1)])
        iv, it = np.flatnonzero(held), np.flatnonzero(~held)
        self.model = keras.Sequential([keras.Input((X.shape[1],)), keras.layers.Dense(256, activation="silu"),
                                       keras.layers.Dense(128, activation="silu"), keras.layers.Dense(Y.shape[1])])
        self.model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
        h = self.model.fit(Xs[it], Ys[it], validation_data=(Xs[iv], Ys[iv]), epochs=epochs, batch_size=256, verbose=0,
                           callbacks=[keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)])
        self.info = dict(n_train=int(len(X)), epochs=len(h.history["loss"]),
                         best_val_mse_std=float(np.min(h.history["val_loss"])))

    def predict(self, X):
        out = np.full((len(X), len(self.ym)), np.nan)
        ok = np.all(np.isfinite(X), 1)
        if ok.any() and self.model is not None:
            p = self.model.predict(((X[ok] - self.xm) / self.xs).astype(np.float32), batch_size=4096, verbose=0)
            out[ok] = np.asarray(p) * self.ys + self.ym
        return out


def euclid_target(e1, e2):
    ok = np.hypot(e1, e2) < 1
    return np.stack([np.where(ok, e1, np.nan), np.where(ok, e2, np.nan)], 1)


def mlp1_family(mu_tr, lv_tr, P_tr, Y_tr, mu_ev, lv_ev, P_ev, zB_ev, rng, M=8, seed=0):
    # MLP 1 on K1 draws (M per galaxy) -> e; applied to the teacher mean / draws and transferred to B
    d = mu_tr.shape[1]
    Xd = (mu_tr[:, None] + np.exp(0.5 * lv_tr)[:, None] * rng.standard_normal((len(mu_tr), M, d))).reshape(-1, d)
    m1 = MLP(np.c_[Xd, np.repeat(P_tr, M, 0)], np.repeat(Y_tr, M, 0), seed, groups=np.repeat(np.arange(len(mu_tr)), M))
    out = {"MLP1 teacher (mean latent)": m1.predict(np.c_[mu_ev, P_ev])}
    if lv_ev is not None:
        Ed = (mu_ev[:, None] + np.exp(0.5 * lv_ev)[:, None] * rng.standard_normal((len(mu_ev), M, d)))
        out["MLP1 teacher (mean over draws)"] = nanmean(
            m1.predict(np.c_[Ed.reshape(-1, d), np.repeat(P_ev, M, 0)]).reshape(len(mu_ev), M, 2), 1)
    if zB_ev is not None:
        K = zB_ev.shape[1]
        out["MLP1 transferred to B (mean over draws)"] = nanmean(
            m1.predict(np.c_[zB_ev.reshape(-1, d), np.repeat(P_ev, K, 0)]).reshape(len(zB_ev), K, 2), 1)
        out["MLP1 transferred to B (mean latent)"] = m1.predict(np.c_[zB_ev.mean(1), P_ev])
    return out, m1.info


def moments(z):
    return np.c_[z.mean(1), np.log(z.var(1) + 1e-8)]


# ----------------------------------------------------------------------------- data
def d1_meta(cfg, rows):
    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs.store import Store
    st = Store(cfg.dataset_dir("d1"), list(dict.fromkeys(["snr_i"] + list(data.psf_columns(cfg)))), shared=True)
    m = st.meta.iloc[rows].reset_index(drop=True)
    z = np.zeros(len(m), int)
    return data.psf_features(data.psf_raw(m, cfg), z, z.astype(bool), data.load_psf_stats(cfg)), m["snr_i"].to_numpy(float)


def measure_vis(items_by_name, path, rows):
    # REGAUSS of VIS images, saved / reused by rows
    if path.exists():
        z = np.load(path)
        if np.array_equal(z["rows"], rows) and all(f"{k}__e1_rg" in z.files for k in items_by_name):
            return {k: (z[f"{k}__e1_rg"], z[f"{k}__e2_rg"]) for k in items_by_name}
    out = {}
    for k, items in items_by_name.items():
        r = ac.shapes_at_many(items)
        e1 = np.array([v["e1_rg"] if v["e1_rg"] is not None else np.nan for v in r], float)
        e2 = np.array([v["e2_rg"] if v["e2_rg"] is not None else np.nan for v in r], float)
        bad = ~(np.hypot(e1, e2) < 1)
        out[k] = (np.where(bad, np.nan, e1), np.where(bad, np.nan, e2))
    np.savez_compressed(path, rows=rows, **{f"{k}__{q}": v[j] for k, v in out.items() for j, q in enumerate(("e1_rg", "e2_rg"))})
    return out


IMG = ("vis_raw", "vis_w_target", "vis_teacher", f"vis_{RUN}_mean")
NAMES = dict(euclid="vis_raw", teacher_vis="vis_teacher", B_vis_mean_image=f"vis_{RUN}_mean")


def vis_shapes(cache, dset, split, rows, names, path):
    # REGAUSS shapes of the cached VIS images `names` (euclid: the observed target with its weights), from the saved
    # file when it holds them for these rows; the images are read only otherwise (2026-11-30: holding every VIS
    # image of three caches in memory, 3.7 GB, got the run killed on the login node)
    import audit_frugal as af
    if path.exists():
        z = np.load(path)
        if np.array_equal(z["rows"], rows) and all(f"{k}__e1_rg" in z.files for k in names):
            return {k: (z[f"{k}__e1_rg"], z[f"{k}__e2_rg"]) for k in names}
    c = af.load(cache, dset, split, ("rows", "pos_t_e", "vis_psf_px") + tuple(
        dict.fromkeys(["vis_w_target"] + [NAMES[k] for k in names])))
    vpsf = float(c["vis_psf_px"])
    n_e = c[NAMES[names[0]]].shape[1]
    one = np.ones((n_e, n_e), bool)
    items = {}
    for k in names:
        img = c[NAMES[k]]
        items[k] = [(img[i].astype(np.float64), (c["vis_w_target"][i] > 0) if k == "euclid" else one, c["pos_t_e"][i],
                     vpsf) for i in range(len(rows))]
    out = measure_vis(items, path, rows)
    del c, items
    return out


def report(P, Y, snr, theta, sep, rng, n_boot, pairs):
    out = dict(methods={}, paired={})
    for m, p in P.items():
        r = dict(all={q: cs.metrics(p[:, j], Y[:, j]) for j, q in enumerate(("e1", "e2"))})
        r["snr_i"] = cs.binned(lambda s, p=p: {q: cs.metrics(p[s, j], Y[s, j]) for j, q in enumerate(("e1", "e2"))},
                               snr, SNR)
        if theta is not None:
            c2t, s2t = np.cos(2 * theta), np.sin(2 * theta)
            ee = np.hypot(p[:, 0], p[:, 1])
            epar = p[:, 0] * c2t + p[:, 1] * s2t
            with np.errstate(all="ignore"):
                c2 = np.where(ee > 0, epar / ee, np.nan)
            r["alignment"] = {k: dict(cos2=float(nanmean(c2[s])), e_par=float(nanmean(epar[s])),
                                      n=int(np.isfinite(c2[s]).sum()))
                              for k, s in (("all", np.isfinite(theta)), ("sep<1\"", sep < 1.0))}
        out["methods"][m] = r
    hi = snr >= 50
    for a, b in pairs:
        if a in P and b in P:
            out["paired"][f"{a} - {b}"] = {q: dict(all=cs.paired(P[a][:, j], P[b][:, j], Y[:, j], n_boot, rng),
                                                   snr50=cs.paired(P[a][hi, j], P[b][hi, j], Y[hi, j], n_boot, rng))
                                           for j, q in enumerate(("e1", "e2"))}
    return out


def hexbins(plt, P, Y, snr, figs, tag, methods):
    import plot_k1_ellipticity as pk
    bins = ((10, 20), (20, 50), (50, 80), (80, np.inf))
    ms = [m for m in methods if m in P]
    for j, q in enumerate(("e1", "e2")):
        fig, axs = plt.subplots(len(ms), len(bins), figsize=(3.0 * len(bins) + 0.8, 3.1 * len(ms)),
                                constrained_layout=True, squeeze=False)
        hb = None
        for i, m in enumerate(ms):
            y, x = P[m][:, j], Y[:, j]
            ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) < 1) & (np.abs(y) < 1)
            for k, (lo, hi) in enumerate(bins):
                s = ok & (snr >= lo) & (snr < hi)
                if s.sum() < 5:
                    continue
                hb, _ = pk.panel(axs[i, k], y[s], x[s], q, lo, hi, 10, 25, ylabel=k == 0)
                axs[i, k].set_xlabel(f"Euclid VIS $e_{q[-1]}$")
                if k == 0:
                    axs[i, k].set_ylabel(f"{m}", fontsize=7)
        if hb is not None:
            fig.colorbar(hb, ax=axs, fraction=0.012, pad=0.01, label="counts")
        for ext in ("pdf", "png"):
            fig.savefig(figs / f"noreco_{tag}_{q}.{ext}")
        plt.close(fig)


# ----------------------------------------------------------------------------- the three sets
def run_c(cfg, cache, outd, rng, n_boot, figs, plt, c_train="val", c_eval="test"):
    import audit_frugal as af
    import posthoc_mlp as pm
    keys = ("rows", f"z_{RUN}", "z_teacher_mu", "z_teacher_lv", "meta_snr_i", f"cal_vis_{RUN}_e1_rg",
            f"cal_vis_{RUN}_e2_rg")
    tr, ev = af.load(cache, "d2", c_train, keys), af.load(cache, "d2", c_eval, keys)
    if tr is None or ev is None:
        return dict(missing="D2 val / test caches of ab_predict")
    shp = {}
    for name, c, sp, names in (("val", tr, c_train, ("euclid",)),
                               ("test", ev, c_eval, ("euclid", "teacher_vis", "B_vis_mean_image"))):
        shp[name] = vis_shapes(cache, "d2", sp, c["rows"], names, outd / f"noreco_shapes_d2_{name}.npz")
        note(f"D2 {name}: VIS shapes ready")
    mt, mv = pm.meta_for(cfg, ev["rows"]), pm.meta_for(cfg, tr["rows"])
    Ytr, Yev = euclid_target(*shp["val"]["euclid"]), euclid_target(*shp["test"]["euclid"])
    P, info = {}, {}
    f1, info["MLP1"] = mlp1_family(tr["z_teacher_mu"], tr["z_teacher_lv"], mv["psf18"], Ytr, ev["z_teacher_mu"],
                                   ev["z_teacher_lv"], mt["psf18"], ev[f"z_{RUN}"].astype(np.float64), rng)
    P.update(f1)
    m2 = MLP(np.c_[moments(tr[f"z_{RUN}"].astype(np.float64)), mv["psf18"]], Ytr)
    info["MLP2"] = m2.info
    P["MLP2 B draw moments"] = m2.predict(np.c_[moments(ev[f"z_{RUN}"].astype(np.float64)), mt["psf18"]])
    P["VIS decoder: teacher"] = np.stack(shp["test"]["teacher_vis"], 1)
    P["VIS decoder: B mean image"] = np.stack(shp["test"]["B_vis_mean_image"], 1)
    cal = [np.where(np.abs(ev[f"cal_vis_{RUN}_{q}"]) < 1, ev[f"cal_vis_{RUN}_{q}"], np.nan) for q in ("e1_rg", "e2_rg")]
    P["VIS decoder: B mean of draw shapes"] = np.stack([nanmean(cal[0], 1), nanmean(cal[1], 1)], 1)
    pairs = [("MLP2 B draw moments", "VIS decoder: B mean of draw shapes"),
             ("MLP2 B draw moments", "VIS decoder: B mean image"),
             ("MLP1 transferred to B (mean over draws)", "VIS decoder: B mean of draw shapes"),
             ("MLP2 B draw moments", "MLP1 transferred to B (mean over draws)"),
             ("MLP1 teacher (mean latent)", "VIS decoder: teacher")]
    snr = ev["meta_snr_i"].astype(float)
    res = dict(n_train=int(len(tr["rows"])), n_eval=int(len(ev["rows"])), training=info,
               population="D2 unrecognized blends; train D2 val cache, evaluation D2 test cache",
               **report(P, Yev, snr, mt["theta"], mt["sep"], rng, n_boot, pairs))
    if plt is not None:
        hexbins(plt, P, Yev, snr, figs, "d2", ["VIS decoder: teacher", "MLP1 teacher (mean latent)",
                                               "VIS decoder: B mean of draw shapes", "MLP2 B draw moments",
                                               "MLP1 transferred to B (mean over draws)"])
    return res


def run_g(cfg, grams, rng, n_boot, figs, plt):
    import posthoc_mlp as pm
    import student_diagnostics as sd
    if not Path(grams).exists():
        return dict(missing=f"{grams} not found")
    Ks, dims, d, tr, va = sd.load_grams(grams)
    if RUN not in Ks or "dense_post" not in Ks[RUN]:
        return dict(missing=f"no {RUN} dense_post Gram")
    X = pm.features_from_gram(Ks[RUN]["dense_post"], tr, dims.get(f"{RUN}__dense_post"))
    Pp = d["psf"].astype(np.float64)
    Y = euclid_target(d["e1"].astype(float), d["e2"].astype(float))
    P, info = {}, {}
    m3 = MLP(np.c_[X[tr], Pp[tr]], Y[tr])
    info["MLP3"] = m3.info
    P["MLP3 B embedding"] = m3.predict(np.c_[X[va], Pp[va]])
    m2 = MLP(np.c_[d[f"zmean{RUN}"][tr], Pp[tr]], Y[tr])
    info["MLP2 (mean latent only)"] = m2.info
    P["MLP2 B mean latent (no variance saved)"] = m2.predict(np.c_[d[f"zmean{RUN}"][va], Pp[va]])
    m1 = MLP(np.c_[d["mu"][tr], Pp[tr]], Y[tr])
    info["MLP1 (teacher mean: no draws saved)"] = m1.info
    P["MLP1 teacher (mean latent)"] = m1.predict(np.c_[d["mu"][va], Pp[va]])
    P["MLP1 transferred to B (mean latent)"] = m1.predict(np.c_[d[f"zmean{RUN}"][va], Pp[va]])
    P["VIS decoder: B decoded mean latent"] = np.stack([d[f"s{RUN}_e1_rg"][va], d[f"s{RUN}_e2_rg"][va]], 1)
    mt = pm.meta_for(cfg, d["rows"][va])
    pairs = [("MLP3 B embedding", "MLP2 B mean latent (no variance saved)"),
             ("MLP3 B embedding", "VIS decoder: B decoded mean latent"),
             ("MLP2 B mean latent (no variance saved)", "VIS decoder: B decoded mean latent"),
             ("MLP1 transferred to B (mean latent)", "VIS decoder: B decoded mean latent")]
    snr = d["snr"][va].astype(float)
    res = dict(n_train=int(len(tr)), n_eval=int(len(va)), training=info,
               population="Test 3 sample: D2 train (fit) / D2 val (evaluation), all blend kinds",
               **report(P, Y[va], snr, mt["theta"], mt["sep"], rng, n_boot, pairs))
    if plt is not None:
        hexbins(plt, P, Y[va], snr, figs, "d2_embedding", ["MLP3 B embedding", "MLP2 B mean latent (no variance saved)",
                                                           "VIS decoder: B decoded mean latent"])
    return res


def run_d1(cfg, cache, outd, rng, n_boot, figs, plt, split="test"):
    import audit_frugal as af
    keys = ("rows", f"z_{RUN}", "z_teacher_mu", "z_teacher_lv", "meta_snr_i", f"cal_vis_{RUN}_e1_rg",
            f"cal_vis_{RUN}_e2_rg")
    c = af.load(cache, "d1", split, keys)
    if c is None:
        return dict(missing="D1 test cache of ab_predict")
    N = len(c["rows"])
    shp = vis_shapes(cache, "d1", split, c["rows"], ("euclid", "teacher_vis", "B_vis_mean_image"),
                     outd / f"noreco_shapes_d1_{split}.npz")
    note("D1: VIS shapes ready")
    P18, snr_m = d1_meta(cfg, c["rows"])
    Y = euclid_target(*shp["euclid"])
    perm = np.random.default_rng(1).permutation(N)
    tr, ev = np.sort(perm[: N // 2]), np.sort(perm[N // 2:])
    zB = c[f"z_{RUN}"].astype(np.float64)
    P, info = {}, {}
    f1, info["MLP1"] = mlp1_family(c["z_teacher_mu"][tr], c["z_teacher_lv"][tr], P18[tr], Y[tr], c["z_teacher_mu"][ev],
                                   c["z_teacher_lv"][ev], P18[ev], zB[ev], rng)
    P.update(f1)
    m2 = MLP(np.c_[moments(zB[tr]), P18[tr]], Y[tr])
    info["MLP2"] = m2.info
    P["MLP2 B draw moments"] = m2.predict(np.c_[moments(zB[ev]), P18[ev]])
    P["VIS decoder: teacher"] = np.stack(shp["teacher_vis"], 1)[ev]
    P["VIS decoder: B mean image"] = np.stack(shp["B_vis_mean_image"], 1)[ev]
    cal = [np.where(np.abs(c[f"cal_vis_{RUN}_{q}"]) < 1, c[f"cal_vis_{RUN}_{q}"], np.nan) for q in ("e1_rg", "e2_rg")]
    P["VIS decoder: B mean of draw shapes"] = np.stack([nanmean(cal[0], 1), nanmean(cal[1], 1)], 1)[ev]
    pairs = [("MLP2 B draw moments", "VIS decoder: B mean of draw shapes"),
             ("MLP1 transferred to B (mean over draws)", "VIS decoder: B mean of draw shapes"),
             ("MLP2 B draw moments", "MLP1 transferred to B (mean over draws)"),
             ("MLP1 teacher (mean latent)", "VIS decoder: teacher")]
    snr = c["meta_snr_i"].astype(float)[ev]
    res = dict(n_train=int(len(tr)), n_eval=int(len(ev)), training=info,
               population="D1 test cache split in two random halves (no D1 train cache; both unseen by B)",
               **report(P, Y[ev], snr, None, None, rng, n_boot, pairs))
    if plt is not None:
        hexbins(plt, P, Y[ev], snr, figs, "d1", ["VIS decoder: teacher", "MLP1 teacher (mean latent)",
                                                 "VIS decoder: B mean of draw shapes", "MLP2 B draw moments",
                                                 "MLP1 transferred to B (mean over draws)"])
    return res


def run(cfg, cache=None, grams=None, out=None, n_boot=200, usetex=False, seed=0, c_train="val", c_eval="test",
        d1_split="test"):
    from dp2_cutouts.deblend import data
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    cache = Path(cache or base / "ab_eval_3000")
    grams = Path(grams or base / "student_probes" / "probe_grams.npz")
    outd = Path(out or base / "noreco_ablation")
    figs = outd / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    try:
        plt = ac.style(usetex)
    except Exception:                                # noqa: BLE001
        plt = None
    res = dict(student=RUN, target="Euclid VIS REGAUSS e1, e2 of the central",
               note="A failed MLP does not prove the information absent.")
    for name, fn in (("d2_unrecognized", lambda: run_c(cfg, cache, outd, rng, n_boot, figs, plt, c_train, c_eval)),
                     ("d2_embedding", lambda: run_g(cfg, grams, rng, n_boot, figs, plt)),
                     ("d1", lambda: run_d1(cfg, cache, outd, rng, n_boot, figs, plt, d1_split))):
        try:
            res[name] = fn()
        except Exception as ex:                      # noqa: BLE001 (the other sets go on)
            import traceback
            traceback.print_exc()
            res[name] = dict(error=repr(ex))
        note(f"{name} done")
        (outd / "noreco_ablation.json").write_text(json.dumps(res, indent=1, default=float))   # after every set
    print_res(res)
    note(f"written to {outd}")
    return res


def _p(v):
    if not v or "R2" not in v:
        return "-"
    return f"{v['R2']['value']:+.3f} [{v['R2']['ci'][0]:+.3f},{v['R2']['ci'][1]:+.3f}]"


def print_res(res):
    for name in ("d2_unrecognized", "d2_embedding", "d1"):
        s = res.get(name, {})
        print(f"\n========== {name}: {s.get('population', s.get('missing', s.get('error')))} ==========")
        if "methods" not in s:
            continue
        print(f"  n train {s['n_train']}, eval {s['n_eval']}; training {s['training']}")
        for m, r in s["methods"].items():
            a, b = r["all"]["e1"], r["all"]["e2"]
            h1, h2 = r["snr_i"].get("50-80", {}), r["snr_i"].get(">=80", {})
            line = (f"  {m:44s} R2 {a.get('R2', np.nan):+.3f}/{b.get('R2', np.nan):+.3f} rho2 {a.get('rho2', np.nan):.3f}/"
                    f"{b.get('rho2', np.nan):.3f} m {a.get('m', np.nan):+.3f}/{b.get('m', np.nan):+.3f} c {a.get('c', np.nan):+.4f}/"
                    f"{b.get('c', np.nan):+.4f} RMSE {a.get('rmse', np.nan):.3f}/{b.get('rmse', np.nan):.3f}")
            line += " | R2 S/N 20-50 " + "/".join(f"{r['snr_i'].get('20-50', {}).get(q, {}).get('R2', np.nan):+.2f}" for q in ("e1", "e2"))
            line += " 50-80 " + "/".join(f"{h1.get(q, {}).get('R2', np.nan):+.2f}" for q in ("e1", "e2"))
            line += " >=80 " + "/".join(f"{h2.get(q, {}).get('R2', np.nan):+.2f}" for q in ("e1", "e2"))
            if "alignment" in r:
                line += " | align " + "; ".join(f"{k} cos2 {v['cos2']:+.3f} e_par {v['e_par']:+.3f}" for k, v in r["alignment"].items())
            print(line)
        print("  paired R2 [95 %]: e1 all | e1 S/N>=50 | e2 all | e2 S/N>=50")
        for k, v in s["paired"].items():
            print(f"    {k:86s} {_p(v['e1']['all'])} | {_p(v['e1']['snr50'])} | {_p(v['e2']['all'])} | {_p(v['e2']['snr50'])}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--cache")
    ap.add_argument("--grams")
    ap.add_argument("--out")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--usetex", action="store_true")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.cache, a.grams, a.out, a.n_boot, a.usetex)


if __name__ == "__main__":
    main()
