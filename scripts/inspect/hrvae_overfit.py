# hrvae_overfit.py
# Anna Preto
# AstroDeep Project
# HR-VAE Stage 1A (2026-12-01, Anna): can the residual branch learn the companions at all? Three small overfitting
# tests on the SAME fixed n D2 val blends with detected companions (summed flux in M_r > 20 x its noise), spread in
# separation; central branch frozen at the epoch-3 checkpoint and used at its posterior mean; residual encoder and
# decoder re-initialised from scratch (same seed for the three); linear outputs; Adam lr, global clipping; no D4, no
# residual KL; loss = scene NLL + residual NLL (as hr1a without the KL):
#   A  the current stochastic residual (z_r = mu_r + sigma eps, sigma from the bounded log-variance);
#   B  deterministic (z_r = mu_r);
#   C  B with the residual branch's inputs, targets, masks and weights translated by whole pixels so that the
#      companion's catalogue position sits at the stamp centre (an oracle on the position; pixels coming from outside
#      have weight 0; the scene NLL is computed in that frame, the central reconstruction translated with it).
# Every `every` updates: residual and scene NLL, per-galaxy gain over the zero model, recovered companion flux, peak
# distance to the companion, parasitic residual near the central, E_r^ change with z_r permuted, gradient norms of the
# encoder and the decoder; final gallery on common stretches. D_r(mu_r) against the mean of 64 decoded draws
# D_r(z_r): first on the trained runs (--check-runs, default hr_1a_res and hr_1a_res_nokl when finished), then on A.
# Usage: python scripts/inspect/hrvae_overfit.py <ML config> [--n 32] [--steps 300] [--every 25] [--lr 3e-4]

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import hrvae_residual_check as rc  # noqa: E402


def check_mean_vs_draws(cfg0, run, n=32, k=64):
    import keras

    from dp2_cutouts.mlconfig import MLConfig, apply_overrides
    cfg = MLConfig(raw=apply_overrides(cfg0.raw, [f"deblend.runs.hr1a={run}"]), path=cfg0.path)
    model, x, comp, rd, s = rc.load(cfg, n, 8)
    o = model(x, training=False)
    mu, lv = rc.np_(o["mu_r_d2"]), rc.np_(o["lv_r_d2"])
    sig = np.sqrt(np.maximum(x["d2_e_scene_w"][..., 0], 0))
    e_mu = rc.decode(model, mu, "r")[..., 0]
    seed = keras.random.SeedGenerator(0)
    acc = np.zeros_like(e_mu)
    for _ in range(k):
        z = mu + np.exp(0.5 * lv) * rc.np_(keras.random.normal(mu.shape, seed=seed))
        acc += rc.decode(model, z, "r")[..., 0]
    e_draws = acc / k
    r = dict(run=run, rms_D_mu_sigma=float(np.sqrt(np.mean((e_mu * sig) ** 2))),
             rms_mean_of_draws_sigma=float(np.sqrt(np.mean((e_draws * sig) ** 2))),
             rms_difference_sigma=float(np.sqrt(np.mean(((e_mu - e_draws) * sig) ** 2))),
             mean_sigma_r=float(np.exp(0.5 * lv).mean()), mean_abs_mu_r=float(np.abs(mu).mean()))
    print("D_r(mu_r) vs mean of 64 draws: " + json.dumps(r), flush=True)
    return r


def select(cfg, n, min_snr=20.0):
    from dp2_cutouts.deblend import data, geometry
    cols = tuple(dict.fromkeys(data.train_columns(cfg, "d2") + geometry.D2_COLUMNS +
                               ("euclid_subpixel_dx", "euclid_subpixel_dy")))
    ds = data.D2Batches(cfg, "val", 512, False, fields=(), meta_columns=cols, hr=True)
    rows = np.sort(np.random.default_rng(0).choice(np.asarray(ds.rows_all, int), min(512, len(ds.rows_all)),
                                                   replace=False))
    d5 = data.D2Batches(cfg, "val", len(rows), False, fields=(), meta_columns=cols, hr=True, indices=rows)
    x, _ = d5[0]
    wr, Er = x["e_r_w"][..., 0], x["e_r"][..., 0]
    den = (Er * (wr > 0)).sum((1, 2))
    noise = np.sqrt(np.where(wr > 0, 1 / np.maximum(wr, 1e-30), 0).sum((1, 2)))
    comp = np.array(d5.comp_xy[np.asarray(d5.rows(0), int)], float)
    c = (Er.shape[1] - 1) / 2
    # no catalogue companion (only blends of the toy tests): the centroid of M_r instead
    yy, xx = np.indices(Er.shape[1:])
    for i in np.flatnonzero(~np.isfinite(comp[:, 0]) & (wr > 0).any((1, 2))):
        comp[i, :2] = xx[wr[i] > 0].mean(), yy[wr[i] > 0].mean()
    sep = np.hypot(comp[:, 0] - c, comp[:, 1] - c)
    det = np.ones(len(den), bool) if min_snr is None else den > min_snr * noise
    ok = np.flatnonzero(det & np.isfinite(sep))
    if not len(ok):
        raise SystemExit(f"no D2 val blend with a companion detected at {min_snr} x its noise")
    ok = ok[np.argsort(sep[ok])]
    pick = ok[np.linspace(0, len(ok) - 1, min(n, len(ok))).round().astype(int)]
    return {k: v[pick] for k, v in x.items()}, comp[pick], len(ok)


def shift(a, dx, dy):
    from dp2_cutouts.deblend.pseudo import shift_int
    return np.stack([shift_int(a[i], dx[i], dy[i]) for i in range(len(a))])


def run(cfg, n=32, steps=300, every=25, lr=3e-4, check_runs=("hr_1a_res", "hr_1a_res_nokl"), src="hr_1a",
        min_snr=20.0):
    import jax
    import keras
    from keras import ops

    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.likelihood import gaussian_nll
    from dp2_cutouts.deblend.models import LV_MAX, LV_MIN, ImageEncoder, PositiveDecoder, ResidualEncoder
    from dp2_cutouts.mlconfig import MLConfig, apply_overrides
    res = {}
    res["mean_vs_draws"] = [check_mean_vs_draws(cfg, r) for r in check_runs
                            if (data.deblend_dir(cfg) / "runs" / r / "DONE").exists()]
    x, comp, n_ok = select(cfg, n, min_snr)
    cfg_s = MLConfig(raw=apply_overrides(cfg.raw, [f"deblend.runs.hr1a={src}"]), path=cfg.path)
    rd = train.run_dir(cfg_s, "hr1a")
    s = json.loads((rd / "run.json").read_text())["settings"]
    m = s["model"]
    n_e = x["e_in"].shape[1]
    scale = np.asarray(data.load_norm_stats(cfg)["euclid"]["scale"], np.float32)
    enc_c = ImageEncoder(s["d"], arch="flat8", side="euclid", proj=int(m.get("embed_proj", 128)), name="enc_c")
    tau, pos = float(m.get("tau", 1.0)), bool(m.get("positive_output", False))
    dec_c = PositiveDecoder(n_e, 1, tau, pos, name="dec_c")
    enc_c(x["e_in"][:1])
    dec_c(np.zeros((1, s["d"]), np.float32))
    enc_c.load_weights(str(rd / "enc_c_best.weights.h5"))
    dec_c.load_weights(str(rd / "dec_c_best.weights.h5"))
    mu_c = rc.np_(enc_c(x["e_in"])[0])
    ec = rc.np_(dec_c(mu_c)[0]) * scale
    E, W = x["e_scene"], x["e_scene_w"]
    aux = np.arcsinh(2.5 * (E - ec) / scale).astype(np.float32)
    c = (n_e - 1) / 2
    res.update(n_galaxies=int(len(E)), n_detected_pool=int(n_ok))
    out = {}
    for mode in ("A", "B", "C"):
        e_in, aux_m, E_m, W_m, ec_m, Er, wr = x["e_in"], aux, E, W, ec, x["e_r"], x["e_r_w"]
        dxs = dys = np.zeros(len(E), int)
        cpos = comp[:, :2]
        if mode == "C":
            dxs, dys = np.round(c - comp[:, 0]).astype(int), np.round(c - comp[:, 1]).astype(int)
            e_in, aux_m, E_m, W_m, ec_m, Er, wr = (shift(a, dxs, dys) for a in (e_in, aux, E, W, ec, Er, wr))
            cpos = comp[:, :2] + np.stack([dxs, dys], 1)
        keras.utils.set_random_seed(0)
        enc = ResidualEncoder(int(m.get("d_r", 32)), int(m.get("embed_proj", 128)), name="enc_r")
        dec = PositiveDecoder(n_e, 1, tau, pos, name="dec_r")
        enc(e_in[:1], mu_c[:1], aux=aux_m[:1])
        dec(np.zeros((1, int(m.get("d_r", 32))), np.float32))
        tv = enc.trainable_variables + dec.trainable_variables
        opt = keras.optimizers.Adam(lr, global_clipnorm=6e4)
        opt.build(tv)
        seed = keras.random.SeedGenerator(1)
        T = {k: ops.convert_to_tensor(v) for k, v in dict(e_in=e_in, aux=aux_m, E=E_m, W=W_m, ec=ec_m, Er=Er, wr=wr,
                                                           zc=mu_c).items()}

        def fwd(det, eps=None):
            mu, lv = enc(T["e_in"], T["zc"], aux=T["aux"])
            lv = ops.clip(lv, LV_MIN, LV_MAX)
            z = mu if det else mu + ops.exp(0.5 * lv) * eps
            return dec(z)[0] * scale, mu

        def loss_fn(p, eps, which="total"):
            with keras.StatelessScope(state_mapping=list(zip(tv, p))):
                er, _ = fwd(mode != "A", eps)
                sc = ops.mean(gaussian_nll(T["E"], T["ec"] + er, T["W"]))
                rs = ops.mean(gaussian_nll(T["Er"], er, T["wr"]))
                return {"total": sc + rs, "scene": sc, "residual": rs}[which]
        grad = jax.jit(jax.value_and_grad(lambda p, e: loss_fn(p, e)))
        ne = len(enc.trainable_variables)
        hist = []
        for step in range(1, steps + 1):
            eps = keras.random.normal((len(E), int(m.get("d_r", 32))), seed=seed)
            val, g = grad([v.value for v in tv], eps)
            if step == 1 or step % every == 0 or step == steps:
                gn_e = float(np.sqrt(sum(float(jax.numpy.sum(gg ** 2)) for gg in g[:ne])))
                gn_d = float(np.sqrt(sum(float(jax.numpy.sum(gg ** 2)) for gg in g[ne:])))
                r = metrics(fwd, dec, scale, Er, wr, W_m, E_m, dxs, dys, cpos, c, n_e)
                r.update(step=step, loss=float(val), grad_enc=gn_e, grad_dec=gn_d)
                hist.append(r)
                print(f"[{mode}] step {step}: loss {r['loss']:.4g} | residual NLL {r['residual_nll']:.4g} (zero "
                      f"{r['zero_nll']:.4g}) | gain median {r['gain_median']:.3f} improved {r['improved']:.2f} | "
                      f"flux recovered median {r['rec_median']:.3f} | peak distance median {r['peak_dist_px']:.1f} px | "
                      f"parasitic {r['parasitic']:.3f} | perm z_r change {r['perm_sigma']:.3g} sigma | grad enc "
                      f"{gn_e:.3g} dec {gn_d:.3g}", flush=True)
            opt.apply(g, tv)
        if mode == "A":
            # the trained stochastic residual: D_r(mu_r) against the mean of 64 decoded draws
            mu, lv = (rc.np_(v) for v in enc(T["e_in"], T["zc"], aux=T["aux"]))
            lv = np.clip(lv, LV_MIN, LV_MAX)
            e_mu = rc.np_(dec(mu)[0] * scale)[..., 0]
            sk = keras.random.SeedGenerator(2)
            acc = np.zeros_like(e_mu)
            for _ in range(64):
                acc += rc.np_(dec(mu + np.exp(0.5 * lv) * rc.np_(keras.random.normal(mu.shape, seed=sk)))[0]
                              * scale)[..., 0]
            sg = np.sqrt(np.maximum(W_m[..., 0], 0))
            res["A_mean_vs_draws"] = dict(rms_D_mu_sigma=float(np.sqrt(np.mean((e_mu * sg) ** 2))),
                                          rms_mean_of_draws_sigma=float(np.sqrt(np.mean((acc / 64 * sg) ** 2))),
                                          rms_difference_sigma=float(np.sqrt(np.mean(((e_mu - acc / 64) * sg) ** 2))),
                                          mean_sigma_r=float(np.exp(0.5 * lv).mean()))
            print("A, D_r(mu_r) vs mean of 64 draws: " + json.dumps(res["A_mean_vs_draws"]), flush=True)
        out[mode] = (fwd, dec, Er, wr, dxs, dys)
        res[mode] = hist
    d = data.deblend_dir(cfg) / "diagnostics" / "hrvae_masks"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    (d / "overfit_abc.json").write_text(json.dumps(res, indent=1, default=float))
    gallery(out, x, d / "figures" / "hrvae_overfit_abc.png")
    print(f"-> {d / 'overfit_abc.json'}")
    return res


def metrics(fwd, dec, scale, Er, wr, W, E, dxs, dys, cpos, c, n_e):
    # posterior means (z_r = mu_r) in the frame of the test (C: the companion at the centre); cpos: the companion's
    # catalogue position in that frame; the central at the stamp centre translated by (dx, dy)
    er, mu = (rc.np_(v) for v in fwd(True))
    er = er[..., 0]
    Er0, wr0, Wm = Er[..., 0], wr[..., 0], W[..., 0]
    Mr = wr0 > 0
    nl, n0 = 0.5 * (wr0 * (Er0 - er) ** 2).sum((1, 2)), 0.5 * (wr0 * Er0 ** 2).sum((1, 2))
    den = (Er0 * Mr).sum((1, 2))
    noise = np.sqrt(np.where(Mr, 1 / np.maximum(wr0, 1e-30), 0).sum((1, 2)))
    rec = np.where(den > 3 * noise, (er * Mr).sum((1, 2)) / np.where(den > 0, den, 1.0), np.nan)
    # peak of E_r^ (anywhere in the stamp) against the companion's catalogue position
    pk = np.stack([np.unravel_index(int(np.argmax(er[i])), er[i].shape) for i in range(len(er))])
    from_comp = np.hypot(pk[:, 1] - cpos[:, 0], pk[:, 0] - cpos[:, 1])
    yy, xx = np.indices((n_e, n_e))
    cen = [(c + dxs[i], c + dys[i]) for i in range(len(er))]
    near = np.stack([np.hypot(xx - cx_, yy - cy_) <= 10 for cx_, cy_ in cen])
    pm = near & ~Mr & (Wm > 0)
    para = (er * pm).sum((1, 2)) / np.maximum(np.abs((E[..., 0] * pm).sum((1, 2))), 1e-30)
    perm = np.random.default_rng(0).permutation(len(mu))
    er_p = rc.np_(dec(mu[perm])[0] * scale)[..., 0]
    sig = np.sqrt(np.maximum(Wm, 0))
    gain = np.where(n0 > 0, 1 - nl / np.where(n0 > 0, n0, 1.0), np.nan)
    return dict(residual_nll=float(nl.mean()), zero_nll=float(n0.mean()),
                gain_median=float(np.nanmedian(gain)) if np.isfinite(gain).any() else float("nan"),
                gain_per_galaxy=[round(float(v), 4) for v in gain],
                improved=float(np.mean(nl < n0 - 1.0)), rec_median=float(np.nanmedian(rec)) if np.isfinite(rec).any()
                else float("nan"), peak_dist_px=float(np.median(from_comp)), parasitic=float(np.median(para)),
                perm_sigma=float(np.mean(np.abs((er_p - er) * sig))))


def gallery(out, x, path, n_ex=6):
    plt = ac.style(False)
    fig, axs = plt.subplots(n_ex, 4, figsize=(6.4, 1.6 * n_ex), squeeze=False)
    idx = np.linspace(0, len(x["e_r"]) - 1, n_ex).round().astype(int)
    for r_, i in enumerate(idx):
        W = x["e_scene_w"][i, ..., 0]
        sg = float(np.median(1 / np.sqrt(W[W > 0]))) if (W > 0).any() else 1.0
        tgt = np.where(x["e_r_w"][i, ..., 0] > 0, x["e_r"][i, ..., 0], np.nan)
        top = max(float(np.nanpercentile(tgt, 99.5)) if np.isfinite(tgt).any() else 0.0, 5 * sg)
        st = lambda a: ac.asinh_stretch(a, top, max(top / 30, sg))  # noqa: E731
        panels = [(tgt, "residual target")]
        for mode in ("A", "B", "C"):
            fwd, dec, Er, wr, dxs, dys = out[mode]
            er = rc.np_(fwd(True)[0])[i, ..., 0]
            if mode == "C":           # back to the original frame
                from dp2_cutouts.deblend.pseudo import shift_int
                er = shift_int(er[..., None], -dxs[i], -dys[i])[..., 0]
            panels.append((er, f"E_r^ {mode}"))
        for j, (img, t) in enumerate(panels):
            ax = axs[r_, j]
            ax.imshow(st(img), origin="lower", cmap="gray_r")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_ == 0:
                ax.set_title(t, fontsize=7)
    fig.text(0.01, 0.002, "one stretch per row (from the residual target); posterior means; C translated back", fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"-> {path}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--check-runs", default="hr_1a_res,hr_1a_res_nokl")
    ap.add_argument("--src", default="hr_1a")
    ap.add_argument("--min-snr", type=float, default=20.0)
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.n, a.steps, a.every, a.lr, tuple(r for r in a.check_runs.split(",") if r), a.src,
        a.min_snr)


if __name__ == "__main__":
    main()
