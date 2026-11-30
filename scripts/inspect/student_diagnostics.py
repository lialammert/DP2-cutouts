# student_diagnostics.py
# Anna Preto
# AstroDeep Project
# Why do the students A and B lose shape information on D2? (2026-11-30, Anna's targeted diagnostic.) Every network
# frozen (K1 / K2 v1, the current A and B); one GPU pass, everything else on the CPU of the same job.
#   Test 1  averaging: on the D2 galaxies of the proof of concept (ab_eval cache), the VIS shapes (REGAUSS, Gaussian
#           VIS PSF) of the image of the mean, of every single draw of A and B (their cached 32 latents) and of 32
#           draws of the teacher posterior, decoded by K1's VIS decoder; mean of the draw shapes vs shape of the mean
#           image; |e| and orientation distributions; R^2_id, rho^2, m, c, RMSE against Euclid; coverage of the
#           Euclid shape by the draws (68 / 95 %). Are the draws already too round, or is it the averaging?
#   Test 2  under- / over-fitting: A and B on D1 train / D1 val / D2 train / D2 val (n each; the train galaxies drawn
#           with the val distribution of S/N_i, and of blending entropy on D2): energy score of K draws against one
#           teacher draw (the same K and draw for both students; latents standardised with the students' shared K1
#           statistics), error of the mean latent against the teacher mean, VIS shapes of the decoded mean latent
#           against Euclid; the last epochs of their training histories.
#   Test 3  information along the student backbones (flat8): on D2 train (probe fit) / val (evaluation), linear
#           ridge probes without PCA (dual form: one Gram matrix per layer, standardised features, 5-fold CV on
#           train, the 18 PSF scalars as unpenalised covariates for every probe) from the normalised input, before and
#           after each stride-2 convolution, the dilated convolution, Dense 128 before and after its PReLU, to the
#           Euclid central's e1, e2, size, centroid, and the teacher mean latent; compared with the full students on
#           the same galaxies (paired bootstrap).
#   Test 4  physical difficulty: on the large D2 cache (ab_eval_3000, when present), the gain in shape error of A and
#           B over the blended Rubin stamp (both against Euclid, same frame and PSF corrections) on grids of
#           separation / PSF FWHM x flux ratio and blending entropy x S/N_i, with the counts.
# A table of the hypotheses (confirmed / rejected / undetermined, with the numbers) and the architectural
# recommendation they lead to. GPU time budget: --gpu-minutes (the first batch is timed and the sample sizes reduced
# to fit). Never uses the blended Rubin image as the truth of the central.
# Usage: python scripts/inspect/student_diagnostics.py <ML config> [--gpu-minutes 18] [--n-probe-train 2000]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()
LAYERS = ("input", "b0_pre", "b0_post", "b1_pre", "b1_post", "b2_pre", "b2_post", "dilated", "dense_pre",
          "dense_post")
LAYER_SHAPES = dict(input="59x59x6", b0_pre="59x59x32", b0_post="30x30x32", b1_pre="30x30x64", b1_post="15x15x64",
                    b2_pre="15x15x128", b2_post="8x8x128", dilated="8x8x128", dense_pre="128", dense_post="128")


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


# ----------------------------------------------------------------------------- helpers
def metrics(y, x):
    from dp2_cutouts.deblend.evaluate import linear_mc
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = np.isfinite(y) & np.isfinite(x) & (np.abs(y) < 1) & (np.abs(x) < 1)
    out = dict(n=int(ok.sum()))
    if ok.sum() < 10:
        return out
    y, x = y[ok], x[ok]
    ss = np.sum((x - x.mean()) ** 2)
    out.update(R2=float(1 - np.sum((y - x) ** 2) / ss), rho2=float(np.corrcoef(x, y)[0, 1] ** 2),
               rmse=float(np.sqrt(np.mean((y - x) ** 2))))
    out["m"], out["c"] = (float(v) for v in linear_mc(y, x))
    return out


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    ss = np.sum((y[ok] - y[ok].mean()) ** 2)
    return float(1 - np.sum((y[ok] - p[ok]) ** 2) / ss) if ok.sum() > 5 and ss > 0 else np.nan


def r2_ci(y, p, rng, n_boot=200):
    # 68 % bootstrap interval of R^2 over the galaxies (the S/N >= 50 val samples are small)
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.flatnonzero(np.isfinite(y) & np.isfinite(p))
    if len(ok) <= 5 or n_boot <= 0:
        return [np.nan, np.nan]
    b = [r2(y[i], p[i]) for i in (rng.choice(ok, len(ok)) for _ in range(n_boot))]
    return [float(v) for v in np.nanpercentile(b, [16, 84])]


def matched_rows(rng, cand, var, ref_var, n):
    # n rows of cand whose distribution of var (a list of arrays) follows that of the reference rows (joint quartile
    # bins of the reference)
    edges = [np.unique(np.nanquantile(rv, [0, .25, .5, .75, 1])) for rv in ref_var]
    key = lambda vs: np.ravel_multi_index([np.clip(np.searchsorted(e[1:-1], v, side="right"), 0, len(e) - 2)  # noqa: E731
                                           for e, v in zip(edges, vs)], [len(e) - 1 for e in edges])
    kc, kr = key(var), key(ref_var)
    want = np.bincount(kr, minlength=int(max(kc.max(initial=0), kr.max(initial=0)) + 1)) / len(kr)
    out = []
    for b, w in enumerate(want):
        pool = cand[kc == b]
        k = int(round(w * n))
        if k and len(pool):
            out.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    return np.sort(np.concatenate(out)) if out else cand[:0]


# ----------------------------------------------------------------------------- models and activations
class Models:
    def __init__(self, cfg):
        from dp2_cutouts.deblend import evaluate, train
        self.camp = evaluate.Campaign(cfg)
        miss = [s for s in ("k1", "k2", "A", "B") if s in self.camp.missing]
        if miss:
            raise SystemExit(f"stages not finished: {miss}")
        self.k1e, self.k1d = self.camp.parts["k1"]
        self.A, self.B = self.camp.samplers["A"], self.camp.samplers["B"]
        self.backbones = dict(A=self.A.student.embed, B=self.B.student.context)
        self.stats = self.A.stats or {}
        d = int(cfg["deblend"]["latent_dim"])
        sA = json.loads((train.run_dir(cfg, "A") / "latent_stats.json").read_text()) \
            if (train.run_dir(cfg, "A") / "latent_stats.json").exists() else None
        self.lat_mean = np.asarray((sA or {}).get("mean", np.zeros(d)), np.float32)
        self.lat_std = np.asarray((sA or {}).get("std", np.ones(d)), np.float32)

    def acts(self, emb, x_in):
        # activations of a flat8 backbone (layers.FlatEmbedder) at the probed layers, flattened, numpy
        from keras import ops

        from dp2_cutouts.deblend.layers import normalise_input
        out = {}
        x = normalise_input(ops.convert_to_tensor(np.asarray(x_in)))
        out["input"] = x
        for i, b in enumerate(emb.blocks):
            pre = b.a1(b.c1(x))
            out[f"b{i}_pre"] = pre
            x = b.a2(b.c2(pre))
            out[f"b{i}_post"] = x
        x = emb.dil_act(emb.dil(x))
        out["dilated"] = x
        pre = emb.dense(emb.flat(x))
        out["dense_pre"] = pre
        out["dense_post"] = emb.act(pre)
        return {k: np.asarray(ops.convert_to_numpy(v), np.float32).reshape(len(x_in), -1) for k, v in out.items()}


def vis_decode(models, z):
    return models.camp.decode(models.k1d, np.asarray(z, np.float32), models.camp.se)[..., 0]


def vis_shapes(imgs, xy, vpsf, weights=None):
    items = [(np.asarray(imgs[i], np.float64), np.ones(imgs.shape[1:], bool) if weights is None else weights[i],
              xy[i], vpsf) for i in range(len(imgs))]
    s = ac.shapes_at_many(items)
    return {q: np.array([v[q] for v in s], float) for q in ("e1_rg", "e2_rg", "sigma", "x", "y")}


# ----------------------------------------------------------------------------- Test 1
def test1(cfg, models, cache_dir, k, vpsf, rng, split="test"):
    c = ac.load_cache(cache_dir, "d2", split)
    if c is None:
        note("Test 1 skipped: no proof-of-concept D2 cache")
        return None
    N = len(c["rows"])
    te = c["pos_t_e"]
    eu = vis_shapes(c["vis_raw"], te, vpsf, [c["vis_w_target"][i] > 0 for i in range(N)])
    res = dict(n=N, k=int(k))
    draws = {}
    for run in ("A", "B"):
        z = c[f"z_{run}"][:, :k]
        draws[run] = z
    mu, lv = c["z_teacher_mu"], c["z_teacher_lv"]
    eps = rng.standard_normal((N, k, mu.shape[1])).astype(np.float32)
    draws["teacher"] = mu[:, None] + np.exp(0.5 * lv)[:, None] * eps
    sh = {}
    t = time.time()
    for name, z in draws.items():
        imgs = vis_decode(models, z.reshape(N * k, -1))
        s = vis_shapes(imgs, np.repeat(te, k, 0), vpsf)
        sh[name] = {q: v.reshape(N, k) for q, v in s.items()}
        note(f"Test 1: {name} draws decoded and measured ({time.time() - t:.0f} s)")
    mean_img = dict(A=c["vis_A_mean"], B=c["vis_B_mean"], teacher=vis_decode(models, mu))
    out = {}
    for name in ("A", "B", "teacher"):
        mi = vis_shapes(mean_img[name], te, vpsf)
        e1d, e2d = (np.where(np.abs(sh[name][q]) < 1, sh[name][q], np.nan) for q in ("e1_rg", "e2_rg"))
        md = dict(e1_rg=np.nanmean(e1d, 1), e2_rg=np.nanmean(e2d, 1))
        absd = np.hypot(e1d, e2d)
        ang = 0.5 * np.arctan2(e2d, e1d)
        circ = np.abs(np.nanmean(np.exp(2j * ang), 1))          # 1: aligned draws, 0: random orientations
        cov = {}
        for q in ("e1", "e2"):
            lo68, hi68 = np.nanpercentile([e1d, e2d][q == "e2"], [16, 84], axis=1)
            lo95, hi95 = np.nanpercentile([e1d, e2d][q == "e2"], [2.5, 97.5], axis=1)
            x = eu[f"{q}_rg"]
            ok = np.isfinite(x) & np.isfinite(lo68)
            cov[q] = dict(cov68=float(np.mean((x[ok] >= lo68[ok]) & (x[ok] <= hi68[ok]))),
                          cov95=float(np.mean((x[ok] >= lo95[ok]) & (x[ok] <= hi95[ok]))), n=int(ok.sum()))
        out[name] = dict(mean_image={q: metrics(mi[f"{q}_rg"], eu[f"{q}_rg"]) for q in ("e1", "e2")},
                         mean_of_draws={q: metrics(md[f"{q}_rg"], eu[f"{q}_rg"]) for q in ("e1", "e2")},
                         abs_e_mean_image_median=float(np.nanmedian(np.hypot(mi["e1_rg"], mi["e2_rg"]))),
                         abs_e_mean_of_draws_median=float(np.nanmedian(np.hypot(md["e1_rg"], md["e2_rg"]))),
                         abs_e_single_draws_median=float(np.nanmedian(absd)),
                         orientation_coherence_median=float(np.nanmedian(circ)), coverage=cov)
    out["euclid_abs_e_median"] = float(np.nanmedian(np.hypot(eu["e1_rg"], eu["e2_rg"])))
    res["results"] = out
    res["_hist"] = dict(abs_e={n: np.hypot(sh[n]["e1_rg"], sh[n]["e2_rg"]).ravel() for n in sh},
                        euclid=np.hypot(eu["e1_rg"], eu["e2_rg"]))
    return res


# ----------------------------------------------------------------------------- Tests 2 and 3 (one pass)
def subsets(cfg, n2, n_probe_train, n_val, seed):
    import ab_predict as ap
    from dp2_cutouts.deblend import data
    rng = np.random.default_rng(seed)
    out = {}
    st1 = data.Store(cfg.dataset_dir("d1"), ["split", "object_id", "snr_i"], shared=False)
    keep1, _ = data.d1_keep(cfg, st1.meta)
    sp1, snr1 = st1.meta["split"].to_numpy(), st1.meta["snr_i"].to_numpy(float)
    v1 = rng.choice(np.flatnonzero((sp1 == "val") & keep1), size=n2, replace=False)
    out["d1_val"] = np.sort(v1)
    out["d1_train"] = matched_rows(rng, np.flatnonzero((sp1 == "train") & keep1), [snr1[np.flatnonzero((sp1 == "train") & keep1)]],
                                   [snr1[v1]], n2)
    rows2 = {}
    for sp in ("train", "val"):
        ds = data.D2Batches(cfg, sp, 1, False, meta_columns=ap.columns(cfg, "d2"))
        rows2[sp] = np.asarray(ds.rows_all, int)
        meta2 = ds.st.meta
    snr2 = meta2["snr_i"].to_numpy(float)
    sb2 = meta2["sb_rubin"].to_numpy(float) if "sb_rubin" in meta2 else np.zeros(len(meta2))
    v2 = np.sort(rng.choice(rows2["val"], size=min(n_val, len(rows2["val"])), replace=False))
    out["d2_val"] = v2
    tr = matched_rows(rng, rows2["train"], [snr2[rows2["train"]], sb2[rows2["train"]]], [snr2[v2], sb2[v2]],
                      n_probe_train)
    out["d2_train"] = tr
    return out


def pass_subset(cfg, models, dset, rows, k, chunk, want_acts, vpsf, rng):
    # A / B draws, the teacher, decoded VIS of the mean latents, and (want_acts) the backbone activations
    import ab_predict as ap
    from dp2_cutouts.deblend import data
    cls = data.D2Batches if dset == "d2" else data.D1Batches
    ds = cls(cfg, "val", int(chunk), False, indices=rows, meta_columns=ap.columns(cfg, dset))
    p_in, p_psf = ("x_in", "x_psf") if dset == "d2" else ("r_in", "r_psf")
    acc = {k_: [] for k_ in ("rows", "mu", "lv", "zA", "zB", "psf", "e_flux", "e_w", "snr")}
    acts = {r: {L: [] for L in LAYERS} for r in ("A", "B")} if want_acts else None
    t_first = None
    for bi in range(len(ds)):
        t = time.time()
        x, _ = ds[bi]
        br = np.asarray(ds.rows(bi), int)
        mu, lv = models.camp.post(models.k1e, x["e_in"])
        cond = x.get(p_psf)
        acc["zA"].append(np.asarray(models.A.latents(x[p_in], k, cond=cond)))
        acc["zB"].append(np.asarray(models.B.latents(x[p_in], k, cond=cond)))
        acc["mu"].append(mu)
        acc["lv"].append(lv)
        acc["rows"].append(br)
        acc["psf"].append(np.asarray(cond) if cond is not None else np.zeros((len(br), 0)))
        acc["e_flux"].append(np.asarray(x["e_flux"][..., 0], np.float32))
        acc["e_w"].append(np.asarray(x["e_w"][..., 0] > 0))
        acc["snr"].append(ds.st.meta.iloc[br]["snr_i"].to_numpy(float))
        if want_acts:
            for r in ("A", "B"):
                a = models.acts(models.backbones[r], x[p_in])
                for L in LAYERS:
                    acts[r][L].append(a[L])
        if bi == min(1, len(ds) - 1):          # the second batch: the first one includes the XLA compilation
            t_first = time.time() - t
    c = {k_: np.concatenate(v) for k_, v in acc.items()}
    if want_acts:
        acts = {r: {L: np.concatenate(v) for L, v in d.items()} for r, d in acts.items()}
    return c, acts, t_first, len(ds)


def students_vs_teacher(models, c, k, vpsf, rng):
    # energy score (common K draws, one teacher draw), mean-latent error, VIS shapes of the decoded mean latents
    sd, mn = models.lat_std, models.lat_mean
    std = lambda z: (z - mn) / sd  # noqa: E731
    mu, lv = c["mu"], c["lv"]
    y = std(mu + np.exp(0.5 * lv) * rng.standard_normal(mu.shape).astype(np.float32))
    n_e = c["e_flux"].shape[1]
    te = np.tile([(n_e - 1) / 2.0 - 0.5, (n_e - 1) / 2.0 - 0.5], (len(mu), 1))
    eu = vis_shapes(c["e_flux"], te, vpsf, list(c["e_w"]))
    res, dec = {}, {}
    for r in ("A", "B"):
        z = std(c[f"z{r}"])
        es = np.mean(np.linalg.norm(z - y[:, None], axis=-1), 1) - 0.5 * np.mean(
            np.linalg.norm(z[:, :, None] - z[:, None, :], axis=-1), (1, 2))
        zm = c[f"z{r}"].mean(1)
        err = np.sqrt(np.mean((std(zm) - std(mu)) ** 2, 1))
        r2_lat = float(np.nanmean([r2(mu[:, j], zm[:, j]) for j in range(mu.shape[1])]))
        s = vis_shapes(vis_decode(models, zm), te, vpsf)
        dec[r] = s
        res[r] = dict(energy_score=float(np.mean(es)), mean_latent_rmse_std=float(np.mean(err)), latent_R2=r2_lat,
                      vis={q: metrics(s[f"{q}_rg"], eu[f"{q}_rg"]) for q in ("e1", "e2")})
    st = vis_shapes(vis_decode(models, mu), te, vpsf)
    res["teacher"] = dict(vis={q: metrics(st[f"{q}_rg"], eu[f"{q}_rg"]) for q in ("e1", "e2")})
    return res, eu, dec, st


def histories(cfg):
    from dp2_cutouts.deblend import train
    import pandas as pd
    out = {}
    for r in ("A", "B"):
        p = train.run_dir(cfg, r) / "history.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p)
        cols = [c_ for c_ in h.columns if any(t in c_ for t in ("es_", "cfm_", "err_", "spread_", "total_loss"))]
        out[r] = {c_: [float(v) for v in h[c_].tail(5)] for c_ in cols}
    return out


# ----------------------------------------------------------------------------- probes (dual ridge)
def gram(X, tr):
    # standardised features (train mean / std; constant features dropped) -> Gram matrix / p
    # 2026-11-30: the std is floored at 10 % of the median std (features almost constant on the train galaxies
    # blew up on val: probe R^2 -8 to -80 on the dilated layer of a 94-galaxy run)
    X = X.astype(np.float32)
    m = X[tr].mean(0)
    s = X[tr].std(0)
    keep = s > 1e-6
    s = np.maximum(s, 0.1 * np.median(s[keep])) if keep.any() else s
    Xs = (X[:, keep] - m[keep]) / s[keep]
    return (Xs @ Xs.T) / max(int(keep.sum()), 1), int(keep.sum())


def kr_probe(K, P, Y, tr, va, lams=(1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3), folds=5, seed=0):
    # kernel ridge for every column of Y at once on the Gram matrix of the layer plus that of the PSF scalars P
    # (same penalty: 2026-11-30, the separate PSF regression over-fitted small train sets and dominated every
    # layer), intercept = train mean; lambda (relative to the mean diagonal) chosen per column by 5-fold CV on tr,
    # through one eigendecomposition per fold. K None: the PSF alone. -> val predictions (len(va), n_targets)
    Y = np.asarray(Y, float).reshape(len(P), -1)
    if P.shape[1]:
        Kp, _ = gram(np.asarray(P, np.float32), tr)
        K = Kp if K is None else K + Kp
    elif K is None:
        K = np.zeros((len(P), len(P)))

    def fit_all(itr, ipr):
        base = Y[itr].mean(0, keepdims=True)
        R = Y[itr] - base
        Kt = K[np.ix_(itr, itr)]
        w, U = np.linalg.eigh(Kt)
        scale = np.trace(Kt) / len(itr)
        UtR = U.T @ R
        Kp = K[np.ix_(ipr, itr)] @ U
        scale = max(scale, 1e-12)
        return [base + Kp @ (UtR / (w + lam * scale)[:, None]) for lam in lams]
    rng = np.random.default_rng(seed)
    fold = np.array_split(rng.permutation(tr), folds)
    err = np.zeros((len(lams), Y.shape[1]))
    for f in range(folds):
        ival = fold[f]
        itr = np.concatenate([fold[g] for g in range(folds) if g != f])
        for li, pred in enumerate(fit_all(itr, ival)):
            err[li] += np.sum((Y[ival] - pred) ** 2, 0)
    best = np.argmin(err, 0)
    preds = fit_all(tr, va)
    return np.stack([preds[best[j]][:, j] for j in range(Y.shape[1])], 1), [lams[b] for b in best]


MS_LAYERS = ("b2_pre", "dilated")            # 15 x 15 x 128 before the last stride, 8 x 8 x 128 after the dilation


def _m3(y, p):
    # R^2, rho^2, RMSE of the predictions p of y (finite pairs)
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    if ok.sum() < 6:
        return np.full(3, np.nan)
    y, p = y[ok], p[ok]
    ss = np.sum((y - y.mean()) ** 2)
    rho2 = np.corrcoef(y, p)[0, 1] ** 2 if np.std(p) > 0 else np.nan
    return np.array([1 - np.sum((y - p) ** 2) / ss if ss > 0 else np.nan, rho2, np.sqrt(np.mean((y - p) ** 2))])


def _m3_lat(Y, Pm):
    # the same, averaged over the latent dimensions
    return np.nanmean(np.stack([_m3(Y[:, j], Pm[:, j]) for j in range(Y.shape[1])]), 0)


def _paired(fn, y, pa, pb, rng, n_boot):
    # fn(y, pa) - fn(y, pb) on the same galaxies, 95 % bootstrap over the galaxies
    n = len(y)
    pt = fn(y, pa) - fn(y, pb)
    bs = []
    for _ in range(int(n_boot)):
        i = rng.integers(0, n, n)
        bs.append(fn(y[i], pa[i]) - fn(y[i], pb[i]))
    lo, hi = np.nanpercentile(np.asarray(bs), [2.5, 97.5], axis=0) if n_boot else (pt * np.nan, pt * np.nan)
    return {k: dict(value=float(pt[j]), ci=[float(lo[j]), float(hi[j])]) for j, k in enumerate(("R2", "rho2", "rmse"))}


def multiscale(Kr, d, tr, va, hi, rng, n_boot):
    # one dual probe on the two scales (kernels normalised to a unit mean train diagonal, averaged: the same
    # image / PSF weight as a single-scale probe, one PSF kernel), against each scale alone; same galaxies, same CV
    # folds and lambda grid. e1, e2 (Euclid VIS REGAUSS) and the teacher mean latent; all val and S/N_i >= 50.
    def nk(K):
        return K / max(float(np.mean(np.diag(K)[tr])), 1e-12)
    kern = {L: nk(Kr[L]) for L in MS_LAYERS}
    kern["multi"] = 0.5 * (kern[MS_LAYERS[0]] + kern[MS_LAYERS[1]])
    P = d["psf"]
    out = {}
    for t in ("e1", "e2", "teacher_mu"):
        if t == "teacher_mu":
            Y, trk, vak, fn = d["mu"], tr, va, _m3_lat
            preds = {kk: kr_probe(K, P, Y, trk, vak)[0] for kk, K in kern.items()}
            yv = Y[vak]
        else:
            y = d[t]
            ok = np.isfinite(y)
            trk, vak, fn = tr[ok[tr]], va[ok[va]], _m3
            preds = {kk: kr_probe(K, P, np.nan_to_num(y), trk, vak)[0][:, 0] for kk, K in kern.items()}
            yv = y[vak]
        o = {}
        for sname, s in (("all", np.ones(len(vak), bool)), ("snr50", hi[vak])):
            x = dict(n=int(s.sum()), n_train=int(len(trk)))
            for kk, p in preds.items():
                x[kk] = dict(zip(("R2", "rho2", "rmse"), (float(v) for v in fn(yv[s], p[s]))))
            for L in MS_LAYERS:
                x[f"multi_minus_{L}"] = _paired(fn, yv[s], preds["multi"][s], preds[L][s], rng, n_boot)
            o[sname] = x
        out[t] = o
    return out


def probe_inputs(c, eu, dec):
    # everything the probes need besides the Gram matrices (saved with them: probes rerun without the GPU)
    n_e = c["e_flux"].shape[1]
    d = dict(e1=eu["e1_rg"], e2=eu["e2_rg"], size=eu["sigma"], cx=eu["x"] - (n_e - 1) / 2.0,
             cy=eu["y"] - (n_e - 1) / 2.0, psf=c["psf"], mu=c["mu"], snr=c["snr"], rows=c["rows"])
    for r in dec:
        for q in ("e1_rg", "e2_rg", "sigma", "x", "y"):
            d[f"s{r}_{q}"] = dec[r][q]
        d[f"zmean{r}"] = c[f"z{r}"].mean(1)
    d["n_e"] = np.int64(n_e)
    return d


def probes(acts, c, eu, tr, va, dec, n_boot, rng, save=None):
    # Gram matrices of every layer (dual formulation), saved with the targets when `save`, then the probes
    Ks, dims = {}, {}
    for r, A in acts.items():
        Ks[r] = {}
        for L in LAYERS:
            Ks[r][L], dims[f"{r}__{L}"] = gram(A[L], tr)
            A[L] = None                          # the activations are freed as they go
    d = probe_inputs(c, eu, dec)
    if save is not None:
        np.savez(save, tr=tr, va=va, **{f"K__{r}__{L}": K.astype(np.float32) for r in Ks for L, K in Ks[r].items()},
                 **{f"dims__{kk}": np.int64(v) for kk, v in dims.items()}, **d)
        note(f"Gram matrices saved in {save}")
    return probes_k(Ks, dims, d, tr, va, n_boot, rng)


def load_grams(path):
    z = np.load(path)
    Ks, dims, d = {}, {}, {}
    for kk in z.files:
        if kk.startswith("K__"):
            _, r, L = kk.split("__")
            Ks.setdefault(r, {})[L] = z[kk]
        elif kk.startswith("dims__"):
            dims[kk[6:]] = int(z[kk])
        elif kk not in ("tr", "va"):
            d[kk] = z[kk]
    return Ks, dims, d, z["tr"], z["va"]


def probes_k(Ks, dims, d, tr, va, n_boot, rng):
    # targets: Euclid central e1, e2 (REGAUSS), size, centroid x, y; the teacher mean latent (32 dims)
    n_e = int(d["n_e"])
    T = {t: d[t] for t in ("e1", "e2", "size", "cx", "cy")}
    P = d["psf"]
    mu = d["mu"]
    hi = d["snr"] >= 50.0                       # shapes measurable in Rubin (the D1 Rubin / VIS ceiling R^2 ~ 0.5-0.8)
    res = {}
    for r in Ks:
        rr = {}
        for L in LAYERS:
            K, p = Ks[r][L], dims[f"{r}__{L}"]
            o = dict(dims=p)
            for t, y in T.items():
                ok = np.isfinite(y)
                trk, vak = tr[ok[tr]], va[ok[va]]
                pred, _ = kr_probe(K, P, np.nan_to_num(y), trk, vak)
                o[t] = r2(y[vak], pred[:, 0])
                if t in ("e1", "e2"):
                    o[f"{t}_hi"] = r2(y[vak][hi[vak]], pred[hi[vak], 0])
                    o[f"{t}_hi_ci68"] = r2_ci(y[vak][hi[vak]], pred[hi[vak], 0], rng, n_boot)
                    o[f"n_{t}"] = dict(train=int(len(trk)), val=int(len(vak)), val_snr50=int(hi[vak].sum()))
            pred, _ = kr_probe(K, P, mu, tr, va)
            o["teacher_mu"] = float(np.nanmean([r2(mu[va, j], pred[:, j]) for j in range(mu.shape[1])]))
            rr[L] = o
            note(f"Test 3: {r} {L} ({p} features): " + ", ".join(f"{t} {o[t]:.2f}" for t in list(T) + ["teacher_mu"]))
        # PSF only, and the full student on the same val galaxies
        o = {}
        for t, y in T.items():
            ok = np.isfinite(y)
            trk, vak = tr[ok[tr]], va[ok[va]]
            pred, _ = kr_probe(None, P, np.nan_to_num(y), trk, vak)
            o[t] = r2(y[vak], pred[:, 0])
            if t in ("e1", "e2"):
                o[f"{t}_hi"] = r2(y[vak][hi[vak]], pred[hi[vak], 0])
        rr["psf_only"] = o
        s = {q: d[f"s{r}_{q}"] for q in ("e1_rg", "e2_rg", "sigma", "x", "y")}
        vh = va[hi[va]]
        rr["student"] = dict(e1=r2(T["e1"][va], s["e1_rg"][va]), e2=r2(T["e2"][va], s["e2_rg"][va]),
                             e1_hi=r2(T["e1"][vh], s["e1_rg"][vh]), e2_hi=r2(T["e2"][vh], s["e2_rg"][vh]),
                             e1_hi_ci68=r2_ci(T["e1"][vh], s["e1_rg"][vh], rng, n_boot),
                             e2_hi_ci68=r2_ci(T["e2"][vh], s["e2_rg"][vh], rng, n_boot),
                             n_e1=dict(val=int((np.isfinite(T["e1"][va]) & np.isfinite(s["e1_rg"][va])).sum()),
                                       val_snr50=int((np.isfinite(T["e1"][vh]) & np.isfinite(s["e1_rg"][vh])).sum())),
                             size=r2(T["size"][va], s["sigma"][va]), cx=r2(T["cx"][va], s["x"][va] - (n_e - 1) / 2.0),
                             cy=r2(T["cy"][va], s["y"][va] - (n_e - 1) / 2.0),
                             teacher_mu=float(np.nanmean([r2(mu[va, j], d[f"zmean{r}"][va, j])
                                                          for j in range(mu.shape[1])])))
        if all(L in Ks[r] for L in MS_LAYERS):
            rr["multiscale"] = multiscale(Ks[r], d, tr, va, hi, rng, n_boot)
            note(f"Test 3: {r} multiscale probe done")
        res[r] = rr
    return res


# ----------------------------------------------------------------------------- Test 4
def test4(cfg, big_dir, split="test"):
    import central_shapes as cs
    c = ac.load_cache(big_dir, "d2", split)
    if c is None:
        note("Test 4 skipped: no large D2 cache (ab_eval_3000)")
        return None
    S = cs.shapes(c)
    eu = S["euclid"]
    fwhm = 2.355 * c["meta_psf_sigma_i"].astype(float)
    sep = c["sep_arcsec"] / fwhm
    fr = 10 ** (-0.4 * (c["meta_partner_vis_mag"] - c["meta_euclid_vis_mag"]))
    sb = c.get("meta_sb_rubin", np.full(len(fr), np.nan)).astype(float)
    snr = c["meta_snr_i"].astype(float)
    err = {m: np.hypot(S[m]["e1_rg"] - eu["e1_rg"], S[m]["e2_rg"] - eu["e2_rg"]) for m in ("blend", "teacher", "A", "B")}
    grids = dict(sep_fwhm_x_flux_ratio=(sep, (0, 1.0, 1.5, 2.0, 1e9), fr, (0, 0.3, 0.6, 1.0, 1e9)),
                 blending_x_snr=(sb, (0, 0.1, 0.3, 0.6, 1e9), snr, (0, 20, 50, 80, 1e9)))
    out = dict(n=int(len(fr)), grids={})
    for gname, (u, ue, v, ve) in grids.items():
        g = dict(u_edges=list(ue), v_edges=list(ve), n=[], gain={m: [] for m in ("teacher", "A", "B")})
        for i in range(len(ue) - 1):
            rown, rowg = [], {m: [] for m in ("teacher", "A", "B")}
            for j in range(len(ve) - 1):
                s = (u >= ue[i]) & (u < ue[i + 1]) & (v >= ve[j]) & (v < ve[j + 1])
                base = err["blend"][s]
                rown.append(int(np.isfinite(base).sum()))
                for m in ("teacher", "A", "B"):
                    ok = np.isfinite(base) & np.isfinite(err[m][s])
                    rowg[m].append(float(np.sqrt(np.mean(base[ok] ** 2)) - np.sqrt(np.mean(err[m][s][ok] ** 2)))
                                   if ok.sum() >= 10 else None)
            g["n"].append(rown)
            for m in rowg:
                g["gain"][m].append(rowg[m])
        out["grids"][gname] = g
    return out


# ----------------------------------------------------------------------------- verdicts and figures
def verdicts(t1, t2, t3, t4):
    rows = []
    if t1:
        r = t1["results"]
        for m in ("A", "B"):
            mi, md = r[m]["mean_image"]["e1"].get("R2", np.nan), r[m]["mean_of_draws"]["e1"].get("R2", np.nan)
            rows.append((f"H1 averaging rounds the shapes ({m})", "confirmed" if md - mi > 0.05 else
                         ("rejected" if md - mi < 0.02 else "undetermined"),
                         f"R2 e1 mean image {mi:.2f} vs mean of draws {md:.2f}"))
            ad, at = r[m]["abs_e_single_draws_median"], r["teacher"]["abs_e_single_draws_median"]
            rows.append((f"H2 the single draws are already too round ({m})", "confirmed" if ad < 0.85 * at else
                         ("rejected" if ad > 0.95 * at else "undetermined"),
                         f"median |e| draws {ad:.2f} vs teacher draws {at:.2f} (Euclid {r['euclid_abs_e_median']:.2f})"))
    if t2:
        for m in ("A", "B"):
            tr, va = t2["d2_train"][m]["vis"]["e1"].get("R2", np.nan), t2["d2_val"][m]["vis"]["e1"].get("R2", np.nan)
            iso = t2["d1_val"][m]["vis"]["e1"].get("R2", np.nan)
            v = "over-fitting" if tr - va > 0.1 else ("under-fitting or intrinsic difficulty (train ~ val)"
                                                      if abs(tr - va) <= 0.1 else "undetermined")
            rows.append((f"H3 fit regime ({m})", v, f"VIS R2 e1 D2 train {tr:.2f} / val {va:.2f}; D1 val {iso:.2f}"))
    if t3:
        for m in ("A", "B"):
            p = t3[m]
            e = lambda L: np.nanmean([p[L]["e1"], p[L]["e2"]])  # noqa: E731
            eh = lambda L: np.nanmean([p[L].get("e1_hi", np.nan), p[L].get("e2_hi", np.nan)])  # noqa: E731
            d48 = e("b2_pre") - e("b2_post")
            rows.append((f"H4 the last downsampling 15 -> 8 loses shape information ({m})",
                         "confirmed" if d48 > 0.1 else ("rejected" if d48 < 0.03 else "undetermined"),
                         f"probe R2 e 15x15 {e('b2_pre'):.2f} -> 8x8 {e('b2_post'):.2f} "
                         f"(S/N>=50: {eh('b2_pre'):.2f} -> {eh('b2_post'):.2f})"))
            dpr = e("dilated") - e("dense_post")
            rows.append((f"H5 the projection 8192 -> 128 is a bottleneck ({m})",
                         "confirmed" if dpr > 0.1 else ("rejected" if dpr < 0.03 else "undetermined"),
                         f"probe R2 e dilated {e('dilated'):.2f} -> Dense 128 {e('dense_post'):.2f} "
                         f"(S/N>=50: {eh('dilated'):.2f} -> {eh('dense_post'):.2f})"))
            st = np.nanmean([p["student"]["e1"], p["student"]["e2"]])
            dh = e("dense_post") - st
            rows.append((f"H6 the head under-uses the features ({m})",
                         "confirmed" if dh > 0.1 else ("rejected" if dh < 0.03 else "undetermined"),
                         f"probe R2 e Dense 128 {e('dense_post'):.2f} vs student {st:.2f}; teacher mu probe "
                         f"{p['dense_post']['teacher_mu']:.2f} vs student {p['student']['teacher_mu']:.2f}"))
    if t4:
        g = t4["grids"]["sep_fwhm_x_flux_ratio"]
        easy = [(g["gain"][m][-1][0], g["n"][-1][0]) for m in ("A", "B")]
        rows.append(("H7 the students also fail on easy blends (sep > 2 FWHM, flux ratio < 0.3)",
                     "confirmed" if all(v is not None and v <= 0 for v, _ in easy) else
                     ("rejected" if all(v is not None and v > 0.02 for v, _ in easy) else "undetermined"),
                     "gain in RMS |e - e_Euclid| over the blend, A / B: " + ", ".join(
                         "-" if v is None else f"{v:+.3f}" for v, _ in easy) + f" (n {easy[0][1]})"))
    return rows


def recommendation(rows):
    d = {r[0]: r[1] for r in rows}
    rec = []
    if any(k.startswith("H4") and v == "confirmed" for k, v in d.items()):
        rec.append("keep the 15 x 15 resolution: drop the third stride-2 level of the Rubin backbone (dilated "
                   "convolution at 15 x 15, flatten 28 800), as for VIS")
    if any(k.startswith("H5") and v == "confirmed" for k, v in d.items()):
        rec.append("widen the embedding (Dense 512 instead of 128) or let the head read the flattened map directly")
    if any(k.startswith("H6") and v == "confirmed" for k, v in d.items()):
        rec.append("the features hold more than the heads use: a deeper head (MLP 2 x 256 before the dropout masks "
                   "for A; a larger context projection for B), same backbone")
    if any(k.startswith("H1") and v == "confirmed" for k, v in d.items()):
        rec.append("measure shapes on the single draws (mean of draw shapes), not on the mean image")
    if not rec:
        rec.append("no architectural fix indicated by these diagnostics: the loss on blends looks intrinsic to the "
                   "Rubin information at this resolution; prefer more / harder training data over a new architecture")
    return rec


def figures(plt, t1, t3, t4, figs):
    figs.mkdir(parents=True, exist_ok=True)
    if t1:
        fig, ax = plt.subplots(1, 1, figsize=(5, 3.6), constrained_layout=True)
        for n_, v in t1["_hist"]["abs_e"].items():
            ax.hist(v[np.isfinite(v) & (v < 1)], bins=40, range=(0, 1), histtype="step", density=True,
                    label=f"{n_} single draws")
        e = t1["_hist"]["euclid"]
        ax.hist(e[np.isfinite(e) & (e < 1)], bins=40, range=(0, 1), histtype="step", density=True, color="k",
                label="Euclid")
        ax.set_xlabel("$|e|$ (VIS, REGAUSS)")
        ax.legend(fontsize=8)
        fig.savefig(figs / "diag_t1_abs_e.png")
        fig.savefig(figs / "diag_t1_abs_e.pdf")
        plt.close(fig)
    if t3:
        targets = ("e1", "e2", "size", "cx", "teacher_mu")
        fig, axs = plt.subplots(1, len(targets), figsize=(3.3 * len(targets), 3.4), constrained_layout=True)
        for j, t in enumerate(targets):
            for m, col in (("A", "C0"), ("B", "C3")):
                y = [t3[m][L][t] for L in LAYERS]
                axs[j].plot(range(len(LAYERS)), y, "o-", color=col, ms=3, label=f"{m} probes")
                axs[j].axhline(t3[m]["student"][t], color=col, ls="--", lw=0.8, label=f"{m} student")
            axs[j].set_xticks(range(len(LAYERS)), [LAYER_SHAPES[L] for L in LAYERS], rotation=70, fontsize=7)
            axs[j].set_title(t)
        axs[0].set_ylabel("val $R^2$")
        axs[0].legend(fontsize=7)
        fig.savefig(figs / "diag_t3_probes.png")
        fig.savefig(figs / "diag_t3_probes.pdf")
        plt.close(fig)
    if t4:
        for gname, g in t4["grids"].items():
            fig, axs = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
            for j, m in enumerate(("teacher", "A", "B")):
                G = np.array([[np.nan if v is None else v for v in row] for row in g["gain"][m]], float)
                im = axs[j].imshow(G, origin="lower", cmap="RdBu", vmin=-0.15, vmax=0.15, aspect="auto")
                for i in range(G.shape[0]):
                    for k in range(G.shape[1]):
                        axs[j].text(k, i, f"{'' if np.isnan(G[i, k]) else f'{G[i, k]:+.2f}'}\nn={g['n'][i][k]}",
                                    ha="center", va="center", fontsize=7)
                axs[j].set_xticks(range(len(g["v_edges"]) - 1), [f"{a:g}-{b:g}" if b < 1e9 else f">{a:g}"
                                                                 for a, b in zip(g["v_edges"][:-1], g["v_edges"][1:])])
                axs[j].set_yticks(range(len(g["u_edges"]) - 1), [f"{a:g}-{b:g}" if b < 1e9 else f">{a:g}"
                                                                 for a, b in zip(g["u_edges"][:-1], g["u_edges"][1:])])
                axs[j].set_title(f"{m}: gain over the blend")
            fig.colorbar(im, ax=axs, label="RMS $|e - e_{\\rm Euclid}|$: blend $-$ method")
            fig.savefig(figs / f"diag_t4_{gname}.png")
            fig.savefig(figs / f"diag_t4_{gname}.pdf")
            plt.close(fig)


# ----------------------------------------------------------------------------- main
def run(cfg, gpu_minutes=18.0, n_probe_train=2000, n_val=500, n2=500, k=32, chunk=50, seed=0, out=None,
        big=None, n_boot=200, usetex=False, poc=None, cache_split="test", skip=()):
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    rng = np.random.default_rng(seed)
    base = data.deblend_dir(cfg) / "diagnostics"
    outd = Path(out or base / "student_diagnostics")
    outd.mkdir(parents=True, exist_ok=True)
    vs = float(cfg["euclid"]["pixel_scale"])
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / vs
    models = Models(cfg)
    note("models loaded")
    res = {}
    t1 = None if "1" in skip else test1(cfg, models, ac.cache_dir(cfg, poc or base / "ab_eval"), k, vpsf, rng,
                                        cache_split)
    if t1:
        res["test1"] = {kk: v for kk, v in t1.items() if kk != "_hist"}
    # time the first batch of the probe pass and fit the sample sizes to the GPU budget
    sub = subsets(cfg, n2, n_probe_train, n_val, seed)
    note("subsets: " + ", ".join(f"{kk} {len(v)}" for kk, v in sub.items()))
    probe_rows = np.concatenate([sub["d2_train"], sub["d2_val"]])
    # the budget counts the probe pass only (2026-11-30: counting from the job start, the CPU shape measurements
    # of Test 1 cut the probe sample to 100 train galaxies)
    t_pass = time.time()
    c, acts, t_first, nb = pass_subset(cfg, models, "d2", probe_rows[:2 * chunk], k, chunk, True, vpsf, rng)
    per_gal = t_first / max(chunk, 1)
    left = gpu_minutes * 60 - (time.time() - t_pass) - 60
    n_fit = int(max(200, min(len(probe_rows), left / max(per_gal * 1.3, 1e-3) * 0.6)))
    if n_fit < len(probe_rows):
        keep_tr = sub["d2_train"][: max(n_fit - len(sub["d2_val"]), 100)]
        probe_rows = np.concatenate([keep_tr, sub["d2_val"]])
        note(f"GPU budget: {per_gal * 1e3:.0f} ms per galaxy; probe sample reduced to {len(probe_rows)}")
    if len(probe_rows) - len(sub["d2_val"]) < 1000:
        res["warning"] = f"only {len(probe_rows) - len(sub['d2_val'])} probe train galaxies: probes unreliable"
        note("WARNING: " + res["warning"])
    c, acts, _, _ = pass_subset(cfg, models, "d2", np.sort(probe_rows), k, chunk, True, vpsf, rng)
    note(f"D2 probe pass: {len(c['rows'])} galaxies")
    t2res, eu, dec, _ = students_vs_teacher(models, c, k, vpsf, rng)
    is_val = np.isin(c["rows"], sub["d2_val"])
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    t2 = None
    if "2" not in skip:
        t2 = {}
        for name, sel in (("d2_train", tr[: len(va)]), ("d2_val", va)):
            cc = {kk: v[sel] for kk, v in c.items()}
            t2[name], _, _, _ = students_vs_teacher(models, cc, k, vpsf, rng)
        for name in ("d1_train", "d1_val"):
            cc, _, _, _ = pass_subset(cfg, models, "d1", sub[name], k, chunk, False, vpsf, rng)
            t2[name], _, _, _ = students_vs_teacher(models, cc, k, vpsf, rng)
            note(f"Test 2: {name} ({len(cc['rows'])})")
        t2["histories"] = histories(cfg)
        res["test2"] = t2
    hi = c["snr"] >= 50.0
    ok_e = np.isfinite(eu["e1_rg"])
    res["test3_counts"] = dict(train=int(len(tr)), val=int(len(va)), train_snr50=int(hi[tr].sum()),
                               val_snr50=int(hi[va].sum()), val_snr50_with_euclid_shape=int((hi & ok_e)[va].sum()),
                               val_with_euclid_shape=int(ok_e[va].sum()))
    note(f"Test 3 sample: {res['test3_counts']}")
    note(f"GPU part done ({(time.time() - T0) / 60:.1f} min); probes on CPU")
    t3 = probes(acts, c, eu, tr, va, dec, n_boot, rng, save=outd / "probe_grams.npz")
    res["test3"] = t3
    t4 = None if "4" in skip else test4(cfg, ac.cache_dir(cfg, big or base / "ab_eval_3000"), cache_split)
    res["test4"] = t4
    rows = verdicts(t1, t2, t3, t4)
    res["hypotheses"] = [dict(hypothesis=a, verdict=b, numbers=c_) for a, b, c_ in rows]
    res["recommendation"] = recommendation(rows)
    (outd / "student_diagnostics.json").write_text(json.dumps(res, indent=1, default=float))
    figures(ac.style(usetex), t1, t3, t4, outd / "figures")
    print_res(res)
    note(f"written to {outd}")
    return res


def counts(d, tr, va):
    hi = d["snr"] >= 50.0
    ok_e = np.isfinite(d["e1"])
    return dict(train=int(len(tr)), val=int(len(va)), train_snr50=int(hi[tr].sum()), val_snr50=int(hi[va].sum()),
                val_snr50_with_euclid_shape=int((hi & ok_e)[va].sum()), val_with_euclid_shape=int(ok_e[va].sum()))


def run_from_grams(path, out=None, n_boot=200, seed=0):
    # Test 3 again from the saved Gram matrices and targets (no model, no GPU)
    rng = np.random.default_rng(seed)
    path = Path(path)
    Ks, dims, d, tr, va = load_grams(path)
    note(f"Gram matrices read from {path}")
    res = dict(from_grams=str(path), test3_counts=counts(d, tr, va))
    res["test3"] = probes_k(Ks, dims, d, tr, va, n_boot, rng)
    rows = verdicts(None, None, res["test3"], None)
    res["hypotheses"] = [dict(hypothesis=a, verdict=b, numbers=c_) for a, b, c_ in rows]
    res["recommendation"] = recommendation(rows)
    o = Path(out or path.parent / "student_diagnostics_from_grams.json")
    o.write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    note(f"written to {o}")
    return res


def print_res(res):
    f = lambda v, fm="{:+.3f}": "-" if v is None or not np.isfinite(v) else fm.format(v)  # noqa: E731
    if "test1" in res:
        r = res["test1"]["results"]
        print(f"\n========== Test 1: averaging ({res['test1']['n']} D2 galaxies, {res['test1']['k']} draws; VIS vs "
              f"Euclid) ==========")
        print(f"  Euclid median |e| {r['euclid_abs_e_median']:.3f}")
        for m in ("teacher", "A", "B"):
            x = r[m]
            print(f"  {m:8s} median |e|: mean image {x['abs_e_mean_image_median']:.3f}, mean of draws "
                  f"{x['abs_e_mean_of_draws_median']:.3f}, single draws {x['abs_e_single_draws_median']:.3f}; "
                  f"orientation coherence {x['orientation_coherence_median']:.2f}")
            for kind in ("mean_image", "mean_of_draws"):
                a, b = x[kind]["e1"], x[kind]["e2"]
                print(f"    {kind:14s} R2 {f(a.get('R2'))}/{f(b.get('R2'))} rho2 {f(a.get('rho2'))}/{f(b.get('rho2'))} "
                      f"m {f(a.get('m'))}/{f(b.get('m'))} c {f(a.get('c'), '{:+.4f}')}/{f(b.get('c'), '{:+.4f}')} "
                      f"RMSE {f(a.get('rmse'))}/{f(b.get('rmse'))}")
            cv = x["coverage"]
            print(f"    coverage of Euclid by the draws: e1 68 % {cv['e1']['cov68']:.2f} 95 % {cv['e1']['cov95']:.2f}; "
                  f"e2 68 % {cv['e2']['cov68']:.2f} 95 % {cv['e2']['cov95']:.2f}")
    t2 = res.get("test2")
    if t2:
        print_t2(t2, f)
    print_t3(res, f)
    if res.get("test4"):
        print_t4(res["test4"])
    print("\n========== hypotheses ==========")
    for h in res["hypotheses"]:
        print(f"  {h['verdict']:>50s}  {h['hypothesis']}: {h['numbers']}")
    print("\n========== recommendation ==========")
    for r in res["recommendation"]:
        print(f"  - {r}")


def print_t2(t2, f):
    print("\n========== Test 2: train vs val (energy score, mean-latent error, latent R2, VIS R2 / m of e1 | e2) ==========")
    for name in ("d1_train", "d1_val", "d2_train", "d2_val"):
        for m in ("A", "B", "teacher"):
            x = t2[name][m]
            v = x["vis"]
            print(f"  {name:8s} {m:8s} " + (f"ES {x['energy_score']:.3f} latent RMSE {x['mean_latent_rmse_std']:.3f} "
                                            f"latent R2 {x['latent_R2']:.3f} " if m != "teacher" else " " * 54)
                  + f"VIS R2 {f(v['e1'].get('R2'))}/{f(v['e2'].get('R2'))} m {f(v['e1'].get('m'))}/{f(v['e2'].get('m'))}")
    for r, h in t2.get("histories", {}).items():
        print(f"  history {r} (last 5 epochs): " + "; ".join(f"{k} {np.round(v, 3).tolist()}" for k, v in h.items()))


def print_t3(res, f):
    print("\n========== Test 3: probes (val R2) per layer ==========")
    print(f"  sample: {res.get('test3_counts')}")
    ci = lambda v: "" if not v or not np.all(np.isfinite(v)) else f"[{v[0]:+.2f},{v[1]:+.2f}]"  # noqa: E731
    for m, p in res["test3"].items():
        n = p[LAYERS[0]].get("n_e1", {})
        print(f"  {m}: layer (shape, features): e1 e2 size cx cy teacher_mu | e1 e2 at S/N_i >= 50 (68 % CI); "
              f"n e1 train {n.get('train')} val {n.get('val')} val S/N>=50 {n.get('val_snr50')}")
        for L in LAYERS + ("psf_only", "student"):
            o = p[L]
            print(f"    {L:10s} {LAYER_SHAPES.get(L, ''):>10s} {('(' + str(o.get('dims', '')) + ')'):>9s} " + " ".join(
                f(o.get(t), "{:+.2f}") for t in ("e1", "e2", "size", "cx", "cy", "teacher_mu")) + " | " + " ".join(
                f(o.get(t), "{:+.2f}") + ci(o.get(f"{t}_ci68")) for t in ("e1_hi", "e2_hi"))
                + (f"  n {o['n_e1']}" if "n_e1" in o and L == "student" else ""))
        if "multiscale" in p:
            print_multiscale(m, p["multiscale"])


def print_multiscale(m, ms):
    print(f"  {m}: multiscale probe ({' + '.join(MS_LAYERS)}, normalised kernels, one PSF kernel) vs each scale alone; "
          f"R2 / rho2 / RMSE, paired multi - single [95 % CI]")
    for t, o in ms.items():
        for sname, x in o.items():
            print(f"    {t:10s} {sname:6s} n {x['n']} (train {x['n_train']}): " + "; ".join(
                f"{kk} {x[kk]['R2']:+.3f} / {x[kk]['rho2']:.3f} / {x[kk]['rmse']:.3f}"
                for kk in MS_LAYERS + ("multi",)))
            for L in MS_LAYERS:
                dd = x[f"multi_minus_{L}"]
                print(f"    {'':17s} multi - {L:8s}: " + "; ".join(
                    f"d{q} {dd[q]['value']:+.3f} [{dd[q]['ci'][0]:+.3f},{dd[q]['ci'][1]:+.3f}]"
                    for q in ("R2", "rho2", "rmse")))


def print_t4(t4):
    print("\n========== Test 4: gain in RMS |e - e_Euclid| over the blend (positive: better than the blend) ==========")
    for gname, g in t4["grids"].items():
        print(f"  {gname}: rows {g['u_edges']} x columns {g['v_edges']}")
        for m in ("teacher", "A", "B"):
            print(f"    {m}: " + " | ".join(" ".join("   -  " if v is None else f"{v:+.3f}" for v in row)
                                            for row in g["gain"][m]))
        print("    n: " + " | ".join(" ".join(f"{v:5d}" for v in row) for row in g["n"]))

def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--gpu-minutes", type=float, default=18.0)
    ap.add_argument("--n-probe-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-sub", type=int, default=500)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--out")
    ap.add_argument("--big")
    ap.add_argument("--usetex", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[], help="tests to skip: 1, 2 and / or 4 (Test 3, the probes, always runs)")
    ap.add_argument("--from-grams", help="rerun Test 3 from a saved probe_grams.npz (CPU, no model)")
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    if a.from_grams:
        run_from_grams(a.from_grams, a.out, a.n_boot)
        return
    run(MLConfig.load(a.config), a.gpu_minutes, a.n_probe_train, a.n_val, a.n_sub, a.k, a.chunk, 0, a.out, a.big,
        usetex=a.usetex, skip=tuple(a.skip))


if __name__ == "__main__":
    main()
