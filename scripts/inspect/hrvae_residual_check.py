# hrvae_residual_check.py
# Anna Preto
# AstroDeep Project
# HR-VAE Stage 1A (2026-12-01, Anna, after the epoch-1 gallery): is the residual branch alive? From the best checkpoint
# of a run (it may still be training), on n D2 val blends and n D1 val galaxies, CPU:
#   - amplitude of the residual reconstruction in noise sigma (E_r^ sqrt(W): RMS and max), on M_r and elsewhere;
#   - residual latent: KL per dimension, active dimensions (variance of mu_r across galaxies > 0.01); same for z_c;
#   - residual NLL against the zero model on M_r: sum 0.5 W (E_r - E_r^)^2 vs sum 0.5 W E_r^2;
#   - localisation: share of the positive E_r^ flux inside the companion's segment (M_r), distance from the E_r^
#     centroid to the companion;
#   - sensitivity: E_r^ with the residual latents permuted between galaxies (z_c kept), mean |change| in sigma; the same
#     for the central decoder (z_c permuted);
#   - 16 joint draws (z_c, z_r) of 3 blends: figure with a common display scale for targets and reconstructions;
#   - K1 at the same point: its validation NLL per epoch (history.csv of the K1 run) with its updates per epoch, next
#     to this run's central NLL on D1.
# Usage: python scripts/inspect/hrvae_residual_check.py <ML config> [--n 64] [--run hr_1a]

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402


def load(cfg, n_d2, n_d1):
    from dp2_cutouts.deblend import data, geometry, train
    from dp2_cutouts.deblend.models import HRVAE1AModel, hr1a_options
    rd = train.run_dir(cfg, "hr1a")
    s = json.loads((rd / "run.json").read_text())["settings"]
    m = s["model"]
    n_e = int(cfg["euclid"]["stamp_px"])
    model = HRVAE1AModel(n_e, data.load_norm_stats(cfg)["euclid"]["scale"], s["d"], int(m.get("d_r", 32)),
                         proj=int(m.get("embed_proj", 128)), tau=float(m.get("tau", 1.0)),
                         positive=bool(m.get("positive_output", False)), **hr1a_options(m))
    cols = tuple(dict.fromkeys(data.train_columns(cfg, "d2") + geometry.D2_COLUMNS +
                               ("euclid_subpixel_dx", "euclid_subpixel_dy")))
    # a random sample of the D2 val rows (fixed seed; the first rows of the loader are not a random sample)
    d2a = data.D2Batches(cfg, "val", int(n_d2), False, fields=(), meta_columns=cols, hr=True)
    pick = np.sort(np.random.default_rng(0).choice(np.asarray(d2a.rows_all, int),
                                                   min(int(n_d2), len(d2a.rows_all)), replace=False))
    d2 = data.D2Batches(cfg, "val", len(pick), False, fields=(), meta_columns=cols, hr=True, indices=pick)
    x2, _ = d2[0]
    comp = d2.comp_xy[np.asarray(d2.rows(0), int)]
    d1 = data.D1Batches(cfg, "val", int(n_d1), False, fields=("euclid",), meta_columns=data.train_columns(cfg, "d1"),
                        hr=True)
    x1, _ = d1[0]
    x = {f"d2_{k}": v for k, v in x2.items()}
    x.update({f"d1_{k}": v for k, v in x1.items()})
    for h in ("d2", "d1"):
        n = len(x[f"{h}_e_in"])
        x[f"{h}_eps_c"] = np.zeros((n, s["d"]), np.float32)
        x[f"{h}_eps_r"] = np.zeros((n, int(m.get("d_r", 32))), np.float32)
    model({k: v[:2] for k, v in x.items()})          # build on 2 examples (a 320-example eager call failed in cuDNN)
    for name in ("enc_c", "enc_r", "dec_c", "dec_r"):
        getattr(model, name).load_weights(str(rd / f"{name}_best.weights.h5"))
    return model, x, comp, rd, s


class Chunked:
    # the model evaluated by chunks of `size` examples per half (and its decoders): eager calls on hundreds of
    # examples stopped in cuDNN (CUDNN_STATUS_EXECUTION_FAILED, job 1098520, 2026-12-02); numpy outputs
    def __init__(self, model, size=32):
        self._m, self._s = model, int(size)

    def __getattr__(self, k):
        v = getattr(self._m, k)
        return _ChunkFn(v, self._s) if k in ("dec_c", "dec_r") else v

    def __call__(self, x, training=False):
        pref = [p for p in ("d2_", "d1_") if p + "e_in" in x] or [""]
        out = {}
        for p in pref:
            sub = {k: v for k, v in x.items() if k.startswith(p)} if p else dict(x)
            n = len(sub[p + "e_in"])
            parts = [self._m({k: v[s:s + self._s] for k, v in sub.items()}, training=training)
                     for s in range(0, n, self._s)]
            for k in parts[0]:
                out[k] = np.concatenate([np_(o[k]) for o in parts])
        return out


class _ChunkFn:
    def __init__(self, f, size):
        self.f, self.s = f, size

    def __call__(self, z):
        parts = [self.f(z[s:s + self.s]) for s in range(0, len(z), self.s)]
        return tuple(np.concatenate([np_(p[j]) for p in parts]) for j in range(len(parts[0])))


def np_(v):
    from keras import ops
    return np.asarray(ops.convert_to_numpy(v))


def decode(model, z, which):
    dec = model.dec_c if which == "c" else model.dec_r
    return np_(dec(z)[0] * model.scale)


def run(cfg, n=64, out=None):
    from dp2_cutouts.deblend import data
    model, x, comp, rd, s = load(cfg, n, max(8, n // 4))
    o = model(x, training=False)
    res = {"run": rd.name, "best": json.loads((rd / "best.json").read_text()) if (rd / "best.json").exists() else {}}
    rng = np.random.default_rng(0)
    for h in ("d2", "d1"):
        mu_r, lv_r, mu_c, lv_c = (np_(o[f"{k}_{h}"]) for k in ("mu_r", "lv_r", "mu_c", "lv_c"))
        kl_r = 0.5 * (np.exp(lv_r) + mu_r ** 2 - 1 - lv_r).mean(0)
        kl_c = 0.5 * (np.exp(lv_c) + mu_c ** 2 - 1 - lv_c).mean(0)
        er, ec = np_(o[f"er_{h}"])[..., 0], np_(o[f"ec_{h}"])[..., 0]
        W = x[f"{h}_e_scene_w"][..., 0]
        Mr = x[f"{h}_e_r_w"][..., 0] > 0
        sig = np.sqrt(np.maximum(W, 0))
        r = dict(kl_r_per_dim=[round(float(v), 4) for v in kl_r], active_r=int((mu_r.var(0) > 0.01).sum()),
                 kl_c_total=float(kl_c.sum()), active_c=int((mu_c.var(0) > 0.01).sum()),
                 er_sigma_rms_all=float(np.sqrt(np.mean((er * sig)[W > 0] ** 2))),
                 er_sigma_max=float(np.max(np.abs(er * sig))),
                 er_sigma_rms_on_Mr=float(np.sqrt(np.mean((er * sig)[Mr] ** 2))) if Mr.any() else None)
        Er = x[f"{h}_e_r"][..., 0]
        wr = x[f"{h}_e_r_w"][..., 0]
        nl, n0 = 0.5 * (wr * (Er - er) ** 2).sum((1, 2)), 0.5 * (wr * Er ** 2).sum((1, 2))
        r["residual_nll"] = float(nl.mean())
        r["residual_nll_zero_model"] = float(n0.mean())
        # per galaxy: is the mean representative, or held by a few bright scenes?
        q = lambda v: {f"q{p}": float(np.percentile(v, p)) for p in (50, 90, 99, 100)}  # noqa: E731
        r["residual_nll_quantiles"], r["residual_nll_zero_quantiles"] = q(nl), q(n0)
        top = np.argsort(-n0)[:max(1, len(n0) // 100)]
        r["zero_model_share_top_1pc"] = float(n0[top].sum() / max(n0.sum(), 1e-30))
        r["galaxies_residual_better_than_zero"] = float(np.mean(nl < n0 - 1.0))
        pos = np.clip(er, 0, None)
        r["er_positive_share_in_Mr"] = float((pos * Mr).sum() / max(pos.sum(), 1e-30))
        if h == "d2":
            yy, xx = np.indices(er.shape[1:])
            cen = [((pos[i] * xx).sum() / max(pos[i].sum(), 1e-30), (pos[i] * yy).sum() / max(pos[i].sum(), 1e-30))
                   for i in range(len(er))]
            dd = [np.hypot(cx - comp[i, 0], cy - comp[i, 1]) for i, (cx, cy) in enumerate(cen) if np.isfinite(comp[i, 0])]
            r["er_centroid_to_companion_px_median"] = float(np.median(dd)) if dd else None
        # sensitivity to the latents: permuted between galaxies
        perm = rng.permutation(len(mu_r))
        z_r, z_c = mu_r, mu_c
        r["er_change_sigma_perm_zr"] = float(np.mean(np.abs((decode(model, z_r[perm], "r")[..., 0] - er) * sig)))
        r["ec_change_sigma_perm_zc"] = float(np.mean(np.abs((decode(model, z_c[perm], "c")[..., 0] - ec) * sig)))
        res[h] = r
    # K1 at the same point
    from dp2_cutouts.deblend import train
    k1 = train.run_dir(cfg, "k1")
    if (k1 / "history.csv").exists():
        import pandas as pd
        hist = pd.read_csv(k1 / "history.csv")
        s1 = json.loads((k1 / "run.json").read_text())["settings"].get("schedule", {})
        res["k1"] = dict(updates_per_epoch=s1.get("updates_per_epoch"), batch=json.loads((k1 / "run.json").read_text())
                         ["settings"]["train"].get("batch_size"),
                         val_nll=[round(float(v), 1) for v in hist.get("val_nll", [])][:10])
    d = data.deblend_dir(cfg) / "diagnostics" / "hrvae_masks"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    (d / f"residual_check_{rd.name}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    draws_figure(model, x, s, d / "figures" / f"hrvae_draws_{rd.name}.png")
    return res


def draws_figure(model, x, s, path, n_ex=3, k=16):
    # k joint draws (z_c, z_r) of n_ex D2 blends; targets and reconstructions on ONE display scale per example
    import keras
    plt = ac.style(False)
    d_r = int(s["model"].get("d_r", 32))
    xs = {kk: v[:n_ex] for kk, v in x.items() if kk.startswith("d2_")}
    fig, axs = plt.subplots(n_ex, 6, figsize=(9.5, 1.7 * n_ex), squeeze=False)
    seed = keras.random.SeedGenerator(1)
    for i in range(n_ex):
        xi = {kk: np.repeat(v[i:i + 1], k, axis=0) for kk, v in xs.items()}
        xi["d2_eps_c"] = np_(keras.random.normal((k, s["d"]), seed=seed))
        xi["d2_eps_r"] = np_(keras.random.normal((k, d_r), seed=seed))
        o = model(xi, training=False)
        ec, er = np_(o["ec_d2"])[..., 0], np_(o["er_d2"])[..., 0]
        W = x["d2_e_scene_w"][i, ..., 0]
        sg = float(np.median(1 / np.sqrt(W[W > 0]))) if (W > 0).any() else 1.0
        E = x["d2_e_scene"][i, ..., 0]
        top = max(float(np.percentile(E, 99.9)), 5 * sg)
        st = lambda a: ac.asinh_stretch(a, top, max(top / 30, sg))  # noqa: E731
        Er = np.where(x["d2_e_r_w"][i, ..., 0] > 0, x["d2_e_r"][i, ..., 0], np.nan)
        panels = [(st(x["d2_e_in"][i, ..., 0]), "encoder input"), (st(ec.mean(0)), "mean of 16 E_c^"),
                  (ec.std(0) / sg, "std E_c^ / sigma"), (st(Er), "residual target"), (st(er.mean(0)), "mean of 16 E_r^"),
                  (er.std(0) / sg, "std E_r^ / sigma")]
        for j, (img, t) in enumerate(panels):
            ax = axs[i, j]
            ax.imshow(img, origin="lower", cmap="viridis" if "std" in t else "gray_r",
                      vmin=0 if "std" in t else None, vmax=3 if "std" in t else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(t, fontsize=7)
    fig.text(0.01, 0.002, "same asinh stretch for every image of a row (targets and reconstructions); std maps on 0-3 sigma",
             fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"-> {path}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--run")
    a = ap.parse_args()
    run(MLConfig.load(a.config, [f"deblend.runs.hr1a={a.run}"] if a.run else []), a.n)


if __name__ == "__main__":
    main()
