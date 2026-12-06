# dvg.py
# Anna Preto
# AstroDeep Project
# Monitoring of the Gaussian DebVAder stage (2026-12-06, train.py stage "dvg", models.RunDVGModel): at every epoch, on
# the first validation batches (fixed galaxies, fixed draws), the posterior of B's encoder: sigma quantiles, active
# dimensions (variance over galaxies of mu > 0.01), KL to N(0, I), variance of mu per dimension and, for Option K
# (latent in K1's space), sigma_B against K1's own sigma; a variance-collapse alarm (median sigma < 0.05 or fewer
# than min(10, d) active dimensions). Written to <run>/dvg_monitor.jsonl, added to the epoch logs (history.csv, W&B)
# and, with W&B, as histograms. Every panel_every epochs, with DP2_WANDB_IMAGES only: image panels of 4 fixed train
# and 4 fixed val galaxies plus 2 + 2 drawn anew each time (train / val only, never test or holdout).

import json

import keras
import numpy as np

BAND_I = 3


def _np(a):
    return np.asarray(keras.ops.convert_to_numpy(a))


class DVGMonitor(keras.callbacks.Callback):
    def __init__(self, cfg, va, rd, readers, option, d, wb=None, n_batches=8, panel_every=5, seed=0):
        super().__init__()
        self.cfg, self.va, self.rd, self.readers, self.option, self.d = cfg, va, rd, readers, option, int(d)
        self.wb, self.n_batches, self.panel_every, self.seed = wb, int(n_batches), int(panel_every), int(seed)
        rng = np.random.default_rng([self.seed, 11])
        self.fixed = {sp: np.sort(rng.choice(r.rows, min(4, len(r.rows)), replace=False))
                      for sp, r in readers.items()}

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
        from .pseudo import shift_int
        from .pseudo_gt import panel_png, val_draw
        out = {}
        rng = np.random.default_rng([self.seed, 12, int(epoch)])
        for sp, r in self.readers.items():
            rows = np.concatenate([self.fixed[sp], np.sort(rng.choice(r.rows, min(2, len(r.rows)), replace=False))])
            ds = data.D2Batches(self.cfg, sp, len(rows), False, indices=rows, fields=("blend", "euclid"),
                                pseudo_gt=r, pgt_images=True)
            x, _ = ds[0]
            m = self.model
            c = x.get("x_psf")
            mu, lv = (_np(a) for a in m.encode(x["x_in"], c, x.get("x_w")))
            sc = _np(m.scale)

            def dec(z):
                return _np(m.dec(keras.ops.convert_to_tensor(z.astype(np.float32)), cond=c)) * sc
            img_mu = dec(mu)
            draws = np.stack([dec(mu + np.exp(0.5 * lv) * rng.standard_normal(mu.shape)) for _ in range(8)], 1)
            k_sel = val_draw(ds.seed, rows, r.N)
            tgt = [r.take(rows, np.full(len(rows), k)) for k in range(min(3, r.N))]
            tgt_img = [t["img"] * _np(m.scale) if "img" in t else dec(t["z"]) for t in tgt]
            sel = r.take(rows, k_sel)
            sel_img = sel["img"] * _np(m.scale) if "img" in sel else dec(sel["z"])
            meta = ds.st.meta
            rc = np.stack([meta["rc_offset_x_px"].to_numpy(float)[rows],
                           meta["rc_offset_y_px"].to_numpy(float)[rows]], 1)
            for j, row in enumerate(rows):
                mu_rc = shift_int(img_mu[j], -rc[j, 0], -rc[j, 1]) if ds.centering == "rubin" else img_mu[j]
                ew = np.asarray(x["e_w"][j, ..., 0]) > 0
                items = [("blend i", x["x_flux"][j, ..., BAND_I]), ("VIS", x["e_flux"][j, ..., 0]),
                         ("masked VIS", np.where(ew, x["e_flux"][j, ..., 0], 0.0))]
                items += [(f"pseudo-GT {k}", t[j, ..., BAND_I]) for k, t in enumerate(tgt_img)]
                items += [(f"target k={k_sel[j]}", sel_img[j, ..., BAND_I]), ("D(mu_B)", img_mu[j, ..., BAND_I]),
                          ("mean 8 B draws", draws[j].mean(0)[..., BAND_I])]
                items += [(f"B draw {k}", draws[j, k, ..., BAND_I]) for k in range(3)]
                items += [("B pixel std", draws[j].std(0)[..., BAND_I]),
                          ("blend - D(mu_B)", x["x_flux"][j, ..., BAND_I] - mu_rc[..., BAND_I]),
                          ("D(mu_B) - target", img_mu[j, ..., BAND_I] - sel_img[j, ..., BAND_I])]
                kind = "fixed" if j < len(self.fixed[sp]) else "random"
                ttl = f"{sp} {kind} row {row} epoch {epoch + 1} (Rubin i)"
                p = panel_png(self.rd / "panels" / f"{sp}_{kind}_{j}.png", items, ttl)
                out.setdefault(f"dvg_panels/{sp}_{kind}", []).append(self.wb.wandb.Image(str(p), caption=ttl))
        return out
