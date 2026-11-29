# compare_rubin_vaes.py
# Anna Preto
# AstroDeep Project
# Two finished Rubin VAEs on the same validation galaxies (2026-11-29: the flat8 encoder, dbl2_rubin_vae_flat8,
# against the original conv encoder, dbl2_rubin_vae): `n_per_bin` val galaxies per S/N_i bin (deblend.eval.snr_bins,
# D1 selection, fixed seed), the same `draws` reparametrisation draws for both (the latent has the same size).
#   ELBO, NLL, KL per galaxy (beta = 1, as in training), medians and means by S/N_i bin;
#   the image decoded at mu against the observed one, i band: REGAUSS e1, e2 (m, c, R^2 of e_model = (1 + m) e_obs
#   + c), HSM size (median sigma_model / sigma_obs - 1), aperture flux (median flux_model / flux_obs - 1), chi^2 per
#   pixel; by S/N_i bin;
#   encoders: parameters and multiply-accumulates per galaxy (convolutions and dense layers), and inference speed on
#   the GPU (galaxies per second, encoder alone and encoder + decoder at mu, batch 256, after compilation).
# Nothing is trained. Printed table, --out json, and with DP2_WANDB=1 a W&B run (group diagnostics) with the table
# and, with DP2_WANDB_IMAGES=1, observed | original | new | residuals for a few bright galaxies.
# Also `cost` (no data, no GPU): parameters and multiply-accumulates of the conv and flat8 encoders.
# Usage: python scripts/inspect/compare_rubin_vaes.py config/ml_jeanzay.yaml [--ref dbl2_rubin_vae]
#            [--new dbl2_rubin_vae_flat8] [--out x.json]
#        python scripts/inspect/compare_rubin_vaes.py config/ml_jeanzay.yaml --cost

import time

T0 = time.time()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def note(msg):
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    except ImportError:
        rss = float("nan")
    print(f"[{time.time() - T0:6.1f} s, peak {rss:5.1f} GB] {msg}", flush=True)


# ----------------------------------------------------------------------------- cost of an encoder
def encoder_cost(enc, n, c, nc):
    # (parameters, multiply-accumulates per galaxy) of an ImageEncoder, by its parts: each Conv2D counts
    # out_h * out_w * k_h * k_w * c_in * c_out, each Dense in * out (activations, biases and the input normalisation
    # left out).
    from keras import ops

    from dp2_cutouts.deblend.layers import normalise_input, with_cond
    x = normalise_input(ops.zeros((1, n, n, c)))
    cond = ops.zeros((1, nc)) if nc else None
    macs = {}

    def conv(layer, h, key):
        y = layer(h)
        kh, kw, ci, co = layer.kernel.shape
        macs[key] = macs.get(key, 0) + int(y.shape[1] * y.shape[2] * kh * kw * ci * co)
        return y

    emb = enc.embed
    for i, b in enumerate(emb.blocks):
        x = b.a1(conv(b.c1, x, f"level{i + 1}"))
        x = b.a2(conv(b.c2, x, f"level{i + 1}"))
    if hasattr(emb, "dil"):                                          # flat8
        x = emb.dil_act(conv(emb.dil, x, "dilated conv"))
        h = with_cond(emb.flat(x), cond)
    else:                                                            # conv
        x = emb.sq_act(conv(emb.squeeze, x, "1x1 conv"))
        f = emb.flat(x)
        macs["dense embedding"] = int(f.shape[1] * emb.dense.units)
        h = with_cond(emb.act(emb.dense(f)), cond)
    if hasattr(enc.head, "d1"):                                      # non-linear head (MLPDiagGaussianHead)
        macs["head"] = int(h.shape[1] * enc.head.d1.units + enc.head.d1.units * enc.head.d2.units)
    else:
        macs["head"] = int(h.shape[1] * enc.head.dense.units)
    params = {"total": int(enc.count_params()), "embed": int(emb.count_params()),
              "head": int(enc.head.count_params())}
    return dict(params=params, macs=macs, macs_total=int(sum(macs.values())), head_input=int(h.shape[1]))


def cost_both(cfg):
    from keras import ops

    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.models import ImageEncoder
    n_r, b_r, _ = train.sizes(cfg)
    nc = data.n_cond(cfg)
    d = int(cfg["deblend"]["latent_dim"])
    out = {}
    for arch in ("conv", "flat8"):
        enc = ImageEncoder(d, arch=arch, name="encoder")
        enc(ops.zeros((1, n_r, n_r, b_r)), cond=ops.zeros((1, nc)) if nc else None)
        out[arch] = encoder_cost(enc, n_r, b_r, nc)
    return out


def print_cost(cost):
    for arch, c in cost.items():
        print(f"encoder {arch}: {c['params']['total']:,} parameters (embedder {c['params']['embed']:,}, head "
              f"{c['params']['head']:,}; head input {c['head_input']}); {c['macs_total'] / 1e6:.1f} M "
              f"multiply-accumulates per galaxy: " + ", ".join(f"{k} {v / 1e6:.2f} M" for k, v in c["macs"].items()))


# ----------------------------------------------------------------------------- comparison
def run(cfg, ref="dbl2_rubin_vae", new=None, n_per_bin=300, draws=16, seed=0, chunk=128, speed_batch=256,
        speed_reps=20, n_images=6):
    import jax
    import jax.numpy as jnp

    from dp2_cutouts.deblend import data, evaluate, train
    from dp2_cutouts.deblend.rubin_model import load_rubin_model
    new = new or train.run_name(cfg, "rubin_vae")
    edges = [float(e) for e in ((cfg["deblend"].get("eval") or {}).get("snr_bins") or evaluate.SNR_BINS)]
    models = {}
    for tag, run_ in (("original", ref), ("new", new)):
        rd = data.deblend_dir(cfg) / "runs" / run_
        rm = load_rubin_model(cfg, run_)
        arch = train.encoder_of(rd) + (" factorised" if rm.factorized else "")
        models[tag] = (rm, run_, arch)
    note(f"Rubin VAEs loaded: original {ref} ({models['original'][2]}), new {new} ({models['new'][2]})")
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + ["snr_i", "psf_sigma_i", "psf_e1_i", "psf_e2_i"]))
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    keep, _ = data.d1_keep(cfg, st.meta)
    snr = st.meta["snr_i"].to_numpy(float)
    val = (st.meta["split"] == "val").to_numpy() & np.asarray(keep, bool)
    rng = np.random.default_rng(seed)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        r = np.flatnonzero(val & (snr >= lo) & (snr < hi))
        if len(r):
            rows.append(np.sort(rng.choice(r, min(int(n_per_bin), len(r)), replace=False)))
    rows = np.concatenate(rows)
    x, _ = data.D1Batches(cfg, "val", len(rows), False, indices=rows, fields=("rubin",), meta_columns=cols)[0]
    mrows = st.meta.iloc[rows].reset_index(drop=True)
    note(f"{len(rows)} val galaxies read ({n_per_bin} per S/N_i bin at most)")

    res = dict(original=ref, new=new, n=int(len(rows)), draws=int(draws), cost={}, speed={}, bins={}, overall={},
               params={})
    decoded, terms = {}, {}
    n_r, b_r, _ = train.sizes(cfg)
    nc = data.n_cond(cfg)
    for tag, (rm, run_, arch) in models.items():
        # rubin_model.RubinModel: the same code for a standard and a factorised VAE (its 6 log-amplitudes in the
        # posterior, their KL to the conditional prior); the draws depend on the posterior's size (32 or 38)
        enc_ = rm.fact.encoder if rm.factorized else rm.enc
        res["cost"][tag] = encoder_cost(enc_, n_r, b_r, nc)
        res["params"][tag] = rm.n_params()
        eps_all = np.asarray(jax.random.normal(jax.random.PRNGKey(seed), (len(rows), int(draws), rm.d)))

        def post(x_in, cond, w, rm=rm):
            return rm.posterior(x_in, cond, w)

        def dec_mu(mu, cond, rm=rm):
            return rm.decode(mu, cond)

        def elbo_terms(mu, lv, eps, flux, w, cond, rm=rm):
            B, K, _ = eps.shape
            zz = mu[:, None] + jnp.exp(0.5 * lv)[:, None] * eps
            cc = None if cond is None else jnp.repeat(cond[:, None], K, 1).reshape(B * K, -1)
            img = rm.decode(zz.reshape(B * K, -1), cc).reshape(B, K, *flux.shape[1:])
            nll = 0.5 * jnp.sum(w[:, None] * (flux[:, None] - img) ** 2, axis=(2, 3, 4)).mean(1)
            kl_m, kl_a = rm.kl_terms(mu, lv, zz, cond)
            return nll, kl_m + kl_a, kl_a

        post_j, dec_j, terms_j = jax.jit(post), jax.jit(dec_mu), jax.jit(elbo_terms)
        nll, kl, kla, imgs = [], [], [], []
        for s in range(0, len(rows), chunk):
            xi = jnp.asarray(x["r_in"][s:s + chunk])
            c = None if x.get("r_psf") is None else jnp.asarray(x["r_psf"][s:s + chunk])
            mu, lv = post_j(xi, c, jnp.asarray(x["r_w"][s:s + chunk]))
            a, b, ka = terms_j(mu, lv, jnp.asarray(eps_all[s:s + chunk]), jnp.asarray(x["r_flux"][s:s + chunk]),
                               jnp.asarray(x["r_w"][s:s + chunk]), c)
            nll.append(np.asarray(a))
            kl.append(np.asarray(b))
            kla.append(np.asarray(ka))
            imgs.append(np.asarray(dec_j(mu, c)))
        terms[tag] = (np.concatenate(nll), np.concatenate(kl), np.concatenate(kla))
        decoded[tag] = np.concatenate(imgs)
        # Inference speed: one compiled batch, timed over speed_reps repetitions.
        B = min(int(speed_batch), len(rows))
        xi = jnp.asarray(np.resize(x["r_in"], (B,) + x["r_in"].shape[1:]))
        c = None if x.get("r_psf") is None else jnp.asarray(np.resize(x["r_psf"], (B,) + x["r_psf"].shape[1:]))
        wi = jnp.asarray(np.resize(x["r_w"], (B,) + x["r_w"].shape[1:]))
        jax.block_until_ready(post_j(xi, c, wi))
        t = time.perf_counter()
        for _ in range(int(speed_reps)):
            mu, lv = post_j(xi, c, wi)
        jax.block_until_ready(mu)
        t_enc = (time.perf_counter() - t) / speed_reps
        jax.block_until_ready(dec_j(mu, c))
        t = time.perf_counter()
        for _ in range(int(speed_reps)):
            out = dec_j(post_j(xi, c, wi)[0], c)
        jax.block_until_ready(out)
        t_both = (time.perf_counter() - t) / speed_reps
        res["speed"][tag] = dict(batch=B, device=str(jax.devices()[0].platform),
                                 encoder_gal_per_s=float(B / t_enc), encoder_decoder_gal_per_s=float(B / t_both))
        note(f"{tag} ({run_}, {arch}): ELBO terms and decoded images of {len(rows)} galaxies; "
             f"{B / t_enc:,.0f} galaxies/s through the encoder")

    # Shapes, sizes, fluxes (CPU).
    valid = np.asarray(x["r_w"]) > 0
    obs = evaluate.measure_rubin(np.asarray(x["r_flux"]), valid, mrows, cfg, "o", 6.0)
    meas = {tag: evaluate.measure_rubin(decoded[tag], valid, mrows, cfg, "s", 6.0) for tag in models}
    note("shapes measured (REGAUSS / HSM, i band)")
    snr_r = mrows["snr_i"].to_numpy(float)
    chi2 = {tag: (np.asarray(x["r_w"]) * (np.asarray(x["r_flux"]) - decoded[tag]) ** 2).sum((1, 2, 3))
            / np.maximum(valid.sum((1, 2, 3)), 1) for tag in models}

    def summary(sel):
        out = dict(n=int(sel.sum()))
        for tag in models:
            nll, kl, kla = terms[tag]
            m = meas[tag]
            r = dict(elbo_median=float(np.median(-(nll + kl)[sel])), elbo_mean=float(np.mean(-(nll + kl)[sel])),
                     nll_median=float(np.median(nll[sel])), kl_median=float(np.median(kl[sel])),
                     kl_amp_median=float(np.median(kla[sel])), chi2_median=float(np.median(chi2[tag][sel])))
            for b in cfg["rubin"]["bands"]:                 # per-band aperture flux (2026-11-29)
                fo_b, fm_b = obs[f"o_flux_{b}"].to_numpy(float), m[f"s_flux_{b}"].to_numpy(float)
                ok_b = sel & (fo_b > 0)
                r[f"flux_bias_{b}_median"] = float(np.median(fm_b[ok_b] / fo_b[ok_b] - 1)) if ok_b.any() else None
            for q in ("e1", "e2"):
                sm = evaluate.shape_metrics(m[f"s_{q}_rg"].to_numpy(float)[sel], obs[f"o_{q}_rg"].to_numpy(float)[sel])
                r[f"m_{q}"], r[f"c_{q}"], r[f"R2_{q}"], r[f"n_{q}"] = sm.get("m"), sm.get("c"), sm.get("R2"), sm["n"]
                r[f"rho2_{q}"] = sm.get("rho2")
            ok = sel & m["s_ok"].to_numpy(bool) & obs["o_ok"].to_numpy(bool)
            r["size_bias_median"] = float(np.median(m["s_sigma"].to_numpy(float)[ok] /
                                                    obs["o_sigma"].to_numpy(float)[ok] - 1)) if ok.any() else None
            fo, fm = obs["o_flux_i"].to_numpy(float), m["s_flux_i"].to_numpy(float)
            okf = sel & (fo > 0)
            r["flux_bias_median"] = float(np.median(fm[okf] / fo[okf] - 1)) if okf.any() else None
            out[tag] = r
        return out

    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (snr_r >= lo) & (snr_r < hi)
        if sel.sum():
            res["bins"][f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = summary(sel)
    res["overall"] = summary(np.ones(len(rows), bool))
    res["elapsed_s"] = round(time.time() - T0, 1)
    to_wandb(res, x, decoded, snr_r, n_images)
    return res


ROWS = (("ELBO (median)", "elbo_median", "{:.1f}"), ("NLL (median)", "nll_median", "{:.1f}"),
        ("KL (median)", "kl_median", "{:.1f}"), ("  of which KL amplitudes", "kl_amp_median", "{:.1f}"), ("chi2/pixel (median)", "chi2_median", "{:.3f}"),
        ("m e1", "m_e1", "{:+.3f}"), ("m e2", "m_e2", "{:+.3f}"), ("c e1", "c_e1", "{:+.4f}"),
        ("c e2", "c_e2", "{:+.4f}"), ("R2 e1", "R2_e1", "{:.3f}"), ("R2 e2", "R2_e2", "{:.3f}"),
        ("rho2 e1", "rho2_e1", "{:.3f}"), ("rho2 e2", "rho2_e2", "{:.3f}"),
        ("size bias (median)", "size_bias_median", "{:+.3f}"), ("flux bias (median)", "flux_bias_median", "{:+.3f}"),
        ) + tuple((f"flux bias {b} (median)", f"flux_bias_{b}_median", "{:+.3f}") for b in "ugrizy")


def fmt(f, v):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def print_table(res):
    print(f"\noriginal = {res['original']}, new = {res['new']}; {res['n']} val galaxies, {res['draws']} fixed draws")
    print_cost(res["cost"])
    for tag, p in res.get("params", {}).items():
        print(f"parameters {tag}: " + ", ".join(f"{k} {v:,}" for k, v in p.items()) + f" (total {sum(p.values()):,})")
    for tag, s in res["speed"].items():
        print(f"speed {tag} ({s['device']}, batch {s['batch']}): encoder {s['encoder_gal_per_s']:,.0f} gal/s, "
              f"encoder + decoder {s['encoder_decoder_gal_per_s']:,.0f} gal/s")
    groups = list(res["bins"].items()) + [("all", res["overall"])]
    for name, g in groups:
        print(f"\nS/N_i {name} (n = {g['n']})        original        new")
        for label, key, f in ROWS:
            print(f"  {label:22s} {fmt(f, g['original'].get(key)):>12s} {fmt(f, g['new'].get(key)):>12s}")


def to_wandb(res, x, decoded, snr, n_images):
    from dp2_cutouts.deblend import tracking
    if not tracking.enabled():
        return
    wandb = tracking._import_wandb()
    if wandb is None:
        return
    os.environ.setdefault("WANDB_MODE", "offline")
    try:
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"), entity=os.environ.get("WANDB_ENTITY")
                         or None, name=f"compare {res['original']} vs {res['new']}", group="diagnostics",
                         job_type="compare", config=dict(original=res["original"], new=res["new"], n=res["n"]),
                         dir=os.environ.get("WANDB_DIR") or None)
        cols = ["S/N_i", "quantity", "original", "new"]
        rows = [[name, label, g["original"].get(key), g["new"].get(key)]
                for name, g in list(res["bins"].items()) + [("all", res["overall"])] for label, key, _ in ROWS]
        log = {"comparison": wandb.Table(columns=cols, data=rows)}
        for tag in ("original", "new"):
            log[f"cost/{tag}_params"] = res["cost"][tag]["params"]["total"]
            log[f"cost/{tag}_mmacs"] = res["cost"][tag]["macs_total"] / 1e6
            log[f"speed/{tag}_encoder_gal_per_s"] = res["speed"][tag]["encoder_gal_per_s"]
        if tracking.images_enabled():
            # The brightest galaxies: observed | original | new, then the two residuals, Rubin i band.
            ib = 3
            obs = np.asarray(x["r_flux"])[..., ib]
            for i in np.argsort(-snr)[:int(n_images)]:
                s = float(np.percentile(np.abs(obs[i]), 99)) or 1.0
                stc = lambda a: np.arcsinh(a / (0.1 * s)) / np.arcsinh(10.0)  # noqa: E731
                a, b, c = (stc(obs[i]), stc(decoded["original"][i][..., ib]), stc(decoded["new"][i][..., ib]))
                ra, rb = (0.5 + 0.5 * np.clip(stc(obs[i] - decoded[t][i][..., ib]), -1, 1) for t in ("original", "new"))
                img = np.concatenate([np.clip(a, 0, 1), np.clip(b, 0, 1), np.clip(c, 0, 1), ra, rb], axis=1)
                log.setdefault("images/compare", []).append(wandb.Image(
                    (255 * img).astype(np.uint8),
                    caption=f"S/N_i {snr[i]:.0f}: observed | original | new | residual original | residual new"))
        run.log(log)
        run.summary.update({f"{k}/{tag}/{q}": v for k, g in [("all", res["overall"])] for tag in ("original", "new")
                            for q, v in g[tag].items() if isinstance(v, (int, float)) and v is not None})
        run.finish()
        print(f"[wandb] comparison logged (mode {os.environ.get('WANDB_MODE')})", flush=True)
    except Exception as e:  # noqa: BLE001 - tracking is a convenience
        print(f"[wandb] comparison not logged ({e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--ref", default="dbl2_rubin_vae")
    ap.add_argument("--new")
    ap.add_argument("--n-per-bin", type=int, default=300)
    ap.add_argument("--cost", action="store_true", help="parameters and multiply-accumulates only (no data, no GPU)")
    ap.add_argument("--out")
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config, [])
    if a.cost:
        print_cost(cost_both(cfg))
        return
    res = run(cfg, a.ref, a.new, a.n_per_bin)
    print_table(res)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
