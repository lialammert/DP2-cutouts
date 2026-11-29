# rubin_model.py
# Anna Preto
# AstroDeep Project
# One interface for every finished Rubin VAE run, for the diagnostics that optimise or decode its posterior
# (2026-11-29: the factorised amplitude / morphology VAE has a 38-D posterior and a conditional prior).
#   posterior(x_in, cond, w)  -> (mu, log_var) of the whole variational posterior (d values each);
#   decode(z, cond)           -> the mean image in physical units (B, n, n, bands) for latents z (B, d);
#   kl_terms(mu, log_var, z)  -> per galaxy (KL of the morphology / standard latent to N(0, I), KL of the amplitudes
#                                to their conditional prior averaged over the draws z (B, K, d); 0 for a standard VAE).
# Standard runs: the encoder and decoder of train.load_rubin_encoder / load_decoder (ivar inputs handled). Factorised
# runs (deblend.rubin_vae.factorized): models.FactorizedRubinVAE rebuilt with the A_ref of its run.json, its four
# sub-models loaded from their best weights.

import json
from pathlib import Path

import numpy as np
from keras import ops

from . import data, train
from .likelihood import kl_diag_diag, kl_diag_std


class RubinModel:
    def __init__(self, run, d, scale, enc=None, dec=None, fact=None):
        self.run, self.d = str(run), int(d)
        self.scale = np.asarray(scale, np.float32)
        self.enc, self.dec, self.fact = enc, dec, fact
        self.factorized = fact is not None
        self.d_m = fact.d if fact is not None else self.d

    def posterior(self, x_in, cond=None, w=None):
        if self.factorized:
            mu, lv, mu_a, lv_a, _ = self.fact.encode(x_in, cond)
            return ops.concatenate([mu, mu_a], -1), ops.concatenate([lv, lv_a], -1)
        kw = {} if getattr(self.enc, "ivar_scale", None) is None else dict(w=w)
        return self.enc(x_in, cond=cond, **kw)

    def decode(self, z, cond=None):
        if self.factorized:
            return self.fact.render(z[:, :self.d_m], z[:, self.d_m:], cond)[0]
        return self.dec(z, cond=cond) * ops.convert_to_tensor(self.scale)

    def kl_terms(self, mu, lv, z, cond=None):
        kl_m = kl_diag_std(mu[:, :self.d_m], lv[:, :self.d_m])
        if not self.factorized:
            return kl_m, ops.zeros_like(kl_m)
        B, K = z.shape[0], z.shape[1]
        zm = ops.reshape(z[:, :, :self.d_m], (B * K, self.d_m))
        cc = None if cond is None else ops.reshape(ops.repeat(cond[:, None], K, axis=1), (B * K, -1))
        mp, lp = self.fact.amp_prior(zm, cond=cc)
        mq = ops.reshape(ops.repeat(mu[:, None, self.d_m:], K, axis=1), (B * K, -1))
        lq = ops.reshape(ops.repeat(lv[:, None, self.d_m:], K, axis=1), (B * K, -1))
        kl_a = ops.mean(ops.reshape(kl_diag_diag(mq, lq, mp, lp), (B, K)), axis=1)
        return kl_m, kl_a

    def n_params(self):
        if self.factorized:
            return {k: int(getattr(self.fact, k).count_params()) for k in ("encoder", "amp_head", "amp_prior",
                                                                            "decoder")}
        return dict(encoder=int(self.enc.count_params()), decoder=int(self.dec.count_params()))


def load_rubin_model(cfg, run):
    rd = data.deblend_dir(cfg) / "runs" / str(run)
    if not (rd / "DONE").exists():
        raise RuntimeError(f"no finished Rubin VAE in {rd}")
    d = int(cfg["deblend"]["latent_dim"])
    n_r, b_r, _ = train.sizes(cfg)
    sr = np.asarray(data.load_norm_stats(cfg)["rubin"]["scale"], np.float32)
    if train.model_setting(rd, "factorized", False):
        from .models import FactorizedRubinVAE
        m = json.loads((Path(rd) / "run.json").read_text())["settings"]["model"]
        fact = FactorizedRubinVAE(n_r, b_r, sr, np.asarray(m["amp_ref"], np.float32), d,
                                  head_hidden=int(m.get("head_hidden") or 128),
                                  prior_hidden=int(m.get("prior_hidden", 64)), name="rubin_vae")
        nc = data.n_cond(cfg)
        x0 = dict(r_in=ops.zeros((1, n_r, n_r, b_r)), r_flux=ops.zeros((1, n_r, n_r, b_r)),
                  r_w=ops.zeros((1, n_r, n_r, b_r)))
        if nc:
            x0["r_psf"] = ops.zeros((1, nc))
        fact(x0)
        fact.encoder(x0["r_in"], cond=x0.get("r_psf"))     # (the model calls its parts, not the encoder as a whole)
        for k in ("encoder", "decoder", "amp_head", "amp_prior"):
            getattr(fact, k).load_weights(str(rd / f"{k}_best.weights.h5"))
        fact.trainable = False
        return RubinModel(run, d + b_r, sr, fact=fact)
    enc = train.load_rubin_encoder(cfg, rd, d)
    dec = train.load_decoder(rd / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    return RubinModel(run, d, sr, enc=enc, dec=dec)
