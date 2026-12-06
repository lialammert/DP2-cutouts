# dvg.py
# Anna Preto
# AstroDeep Project
# Monitoring of the Gaussian DebVAder stage (2026-12-06, train.py stage "dvg", models.RunDVGModel): at every epoch, on
# the first validation batches (fixed galaxies, fixed draws), the posterior of B's encoder: sigma quantiles, active
# dimensions (variance over galaxies of mu > 0.01), KL to N(0, I), variance of mu per dimension and, for Option K
# (latent in K1's space), sigma_B against K1's own sigma; a variance-collapse alarm (median sigma < 0.05 or fewer
# than min(10, d) active dimensions). Written to <run>/dvg_monitor.jsonl, added to the epoch logs (history.csv, W&B)
# and, with W&B, as histograms. With DP2_WANDB_IMAGES only, at the start of training and every panel_every epochs:
# image panels (panels.py: six bands + RGB, one photometric scale per band, the blend's) of n_fixed fixed train and
# val galaxies (the same all along the training) plus n_random drawn anew each time (train / val only, never test
# or holdout): blend, Euclid original and masked, three pseudo-GT draws, the selected target (val: the fixed draw;
# train: a random one, as in training), D(mu_B), three B draws, mean and pixel std of 8 B draws, blend - D(mu_B) and
# D(mu_B) - target (sky sigmas), all in the blend's frame.

import json

import keras
import numpy as np

BAND_I = 3


def _np(a):
    return np.asarray(keras.ops.convert_to_numpy(a))


class DVGMonitor(keras.callbacks.Callback):
    def __init__(self, cfg, va, rd, readers, option, d, wb=None, n_batches=8, panel_every=5, seed=0,
                 max_frac_ap=None, n_fixed=4, n_random=2):
        super().__init__()
        self.cfg, self.va, self.rd, self.readers, self.option, self.d = cfg, va, rd, readers, option, int(d)
        self.wb, self.n_batches, self.panel_every, self.seed = wb, int(n_batches), int(panel_every), int(seed)
        self.n_random = int(n_random)
        rng = np.random.default_rng([self.seed, 11])
        self.pool = {sp: r.eligible(max_frac_ap) for sp, r in readers.items()}
        self.fixed = {sp: np.sort(rng.choice(p, min(int(n_fixed), len(p)), replace=False))
                      for sp, p in self.pool.items()}

    @staticmethod
    def _pre(x):
        return "d2_" if "d2_x_in" in x else ""

    def stats(self):
        m = self.model
        mus, lvs, posts = [], [], []
        for i in range(min(self.n_batches, len(self.va))):
            x, _ = self.va[i]
            p = self._pre(x)
            mu, lv = m.encode(x[p + "x_in"], x.get(p + "x_psf"), x.get(p + "x_w"))
            mus.append(_np(mu))
            lvs.append(_np(lv))
            posts.append(np.asarray(x[p + "pgt_post"]))
        mu, lv, post = np.concatenate(mus), np.concatenate(lvs), np.concatenate(posts)
        sig = np.exp(0.5 * lv)
        var_mu = mu.var(0)
        kl = 0.5 * np.sum(np.exp(lv) + mu ** 2 - 1.0 - lv, axis=1)
        st = dict(sigma_median=float(np.median(sig)), sigma_q05=float(np.quantile(sig, 0.05)),
                  sigma_q95=float(np.quantile(sig, 0.95)), active_dims=int((var_mu > 0.01).sum()),
                  kl_std_mean=float(kl.mean()), n=int(len(mu)))
        if self.option == "K":
            sig_t = np.exp(0.5 * post[:, 1])
            st["sigma_over_k1_median"] = float(np.median(sig / sig_t))
            st["var_excess_median"] = float(np.median(sig ** 2 - sig_t ** 2))
            st["mu_minus_k1_rms"] = float(np.sqrt(np.mean((mu - post[:, 0]) ** 2)))
        st["collapse_alarm"] = bool(st["sigma_median"] < 0.05 or st["active_dims"] < min(10, self.d))
        return st, mu, sig, var_mu

    def on_train_begin(self, logs=None):
        # the panels before the first update: what B starts from (the Rubin VAE encoder on blends)
        wb = self.wb
        from .tracking import images_enabled
        if wb is None or getattr(wb, "run", None) is None or not images_enabled() or self.panel_every <= 0:
            return
        try:
            wb._log(self.panels(-1))
        except Exception as e:  # noqa: BLE001
            print(f"[dvg] W&B start panels skipped ({e})", flush=True)

    def on_epoch_end(self, epoch, logs=None):
        try:
            st, mu, sig, var_mu = self.stats()
        except Exception as e:  # noqa: BLE001 - monitoring must never stop a training
            print(f"[dvg] monitor skipped ({e})", flush=True)
            return
        rec = dict(epoch=int(epoch) + 1, **st, mu_var_per_dim=[float(v) for v in var_mu])
        with open(self.rd / "dvg_monitor.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if st["collapse_alarm"]:
            print(f"[dvg] VARIANCE-COLLAPSE ALARM at epoch {epoch + 1}: median sigma {st['sigma_median']:.3g}, "
                  f"{st['active_dims']} active dimensions", flush=True)
        if logs is not None:
            logs.update({f"dvg_{k}": float(v) for k, v in st.items() if k != "n"})
        wb = self.wb
        if wb is None or getattr(wb, "run", None) is None:
            return
        try:
            w = wb.wandb
            d = {"dvg/mu": w.Histogram(mu.ravel()), "dvg/sigma": w.Histogram(sig.ravel()),
                 "dvg/mu_var_per_dim": w.Histogram(var_mu)}
            from .tracking import images_enabled
            if images_enabled() and self.panel_every > 0 and (epoch % self.panel_every == 0):
                d.update(self.panels(epoch))
            wb._log(d)
        except Exception as e:  # noqa: BLE001
            print(f"[dvg] W&B histograms / panels skipped ({e})", flush=True)

    def panels(self, epoch):
        from . import data
        from .panels import band_scales, grid_png
        from .pseudo import shift_int
        from .pseudo_gt import val_draw
        out = {}
        rng = np.random.default_rng([self.seed, 12, int(epoch) + 1])
        m = self.model
        sc = _np(m.scale)
        cfg = self.cfg
        vis_b = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
        stage = "start" if epoch < 0 else f"epoch {epoch + 1}"
        for sp, r in self.readers.items():
            pool = self.pool[sp]
            rnd = np.sort(rng.choice(pool, min(self.n_random, len(pool)), replace=False)) if self.n_random else []
            rows = np.concatenate([self.fixed[sp], rnd]).astype(np.int64)
            ds = data.D2Batches(cfg, sp, len(rows), False, indices=rows, fields=("blend", "euclid"),
                                pseudo_gt=r, pgt_images=True, augment=False)
            order = np.asarray(ds.rows(0), np.int64)
            x, _ = ds[0]
            c = x.get("x_psf")
            mu, lv = (_np(a) for a in m.encode(x["x_in"], c, x.get("x_w")))

            def dec(z):
                return _np(m.dec(keras.ops.convert_to_tensor(np.asarray(z, np.float32)), cond=c)) * sc
            img_mu = dec(mu)
            draws = np.stack([dec(mu + np.exp(0.5 * lv) * rng.standard_normal(mu.shape)) for _ in range(8)], 1)
            k_sel = val_draw(ds.seed, order, r.N) if sp != "train" else rng.integers(r.N, size=len(order))
            tgt = np.stack([r.take(order, np.full(len(order), k))["img"] for k in range(min(3, r.N))], 1) * sc
            sel = r.take(order, k_sel)["img"] * sc
            meta = ds.st.meta
            rc = np.stack([meta["rc_offset_x_px"].to_numpy(float)[order],
                           meta["rc_offset_y_px"].to_numpy(float)[order]], 1) if ds.centering == "rubin" else \
                np.zeros((len(order), 2))
            key = "euclid_flux_unmasked" if "euclid_flux_unmasked" in ds.st.names() else "euclid_flux"
            v_orig = np.asarray(ds.st.take(key, order))[..., vis_b]
            fixed = set(int(v) for v in self.fixed[sp])
            for j, row in enumerate(order):
                to_b = (lambda a, j=j: shift_int(a, -rc[j, 0], -rc[j, 1]))       # K2 frame -> the blend's (integer)
                blend = np.asarray(x["x_flux"][j], np.float32)
                w = np.asarray(x["x_w"][j], np.float32)
                with np.errstate(all="ignore"):
                    sky = 1.0 / np.sqrt(np.nanmedian(np.where(w > 0, w, np.nan).reshape(-1, w.shape[-1]), axis=0))
                sky = np.where(np.isfinite(sky) & (sky > 0), sky, 1.0)
                n = blend.shape[0]
                cen = ((n - 1) / 2.0 - rc[j, 0], (n - 1) / 2.0 - rc[j, 1])
                scl = band_scales(blend, cen)
                ew = np.asarray(x["e_w"][j, ..., 0]) > 0
                mu_b, sel_b = to_b(img_mu[j]), to_b(sel[j])
                dr = np.stack([to_b(a) for a in draws[j]])
                rows_ = [("blend", blend, "img"), ("Euclid VIS", v_orig[j], "vis"),
                         ("VIS masked", np.where(ew, x["e_flux"][j, ..., 0], 0.0), "vis")]
                rows_ += [(f"pseudo-GT {k}", to_b(tgt[j, k]), "img") for k in range(tgt.shape[1])]
                rows_ += [(f"target k={int(k_sel[j])}", sel_b, "img"), ("B D(mu)", mu_b, "img")]
                rows_ += [(f"B draw {k}", dr[k], "img") for k in range(3)]
                rows_ += [("B mean 8", dr.mean(0), "img"), ("B std 8", dr.std(0), "std"),
                          ("blend - D(mu)", blend - mu_b, "resid"), ("D(mu) - target", mu_b - sel_b, "resid")]
                kind = "fixed" if int(row) in fixed else "random"
                ttl = f"{sp} {kind} D2 row {row}, {stage} (Rubin blend frame; resid in sky sigma)"
                p = grid_png(self.rd / "panels" / f"{sp}_{kind}_{row}.png", rows_, ttl, scl, sky,
                             vis_scale=float(np.nanpercentile(np.abs(v_orig[j]), 99.5) or 1.0))
                out.setdefault(f"dvg_panels/{sp}_{kind}", []).append(self.wb.wandb.Image(str(p), caption=ttl))
        return out
