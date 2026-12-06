# models.py
# Anna Preto
# AstroDeep Project
# Trainable models of every stage. Each is a keras.Model whose call() returns a dict and whose compute_loss() turns it
# into the training objective (backend agnostic: no custom train_step). Image likelihoods are observational
# Gaussians in physical units (likelihood.gaussian_nll): decoders output the expected signal in units of the
# per-band scale s_b of norm_stats.json, multiplied back before comparison with the observed flux.
#
#   ImageVAE        one instrument: Rubin reference VAE (6 bands) or K1 (Euclid VIS, mask-aware input); diagonal
#                   Gaussian q(z | image), loss  E_q[-log p(image | z)] + beta KL(q || N(0, I)).
#   K2Model         frozen K1 encoder, z_E ~ q_E(z | E), new Rubin decoder; loss E_z[-log p_R(R | z_E)].
#   RunAModel       Rubin blend CNN, M MC-dropout draws z_B; target one draw of q_E(z | E_c, M_E) (K1 frozen), both
#                   in the standardised K1 latent space; loss: energy score of the draws against the target.
#   CFMStudent      Rubin blend CNN context h(X) + velocity field; targets: samples of a frozen teacher (K1 for
#                   Run B; the C2 teacher r(z | X, E_c) plus a D1 replay with q_A(z | R, E) for C3).
#   JointVAE        C1: Rubin and Euclid embedders, fusion MLP, diagonal Gaussian q_A(z | R, E), two decoders;
#                   loss E_q[-log p_R(R | z) - log p_E(E | z)] + beta KL(q_A || N(0, I)).
#   C2Model         Gaussian student s(z | X) and teacher r(z | X, E_c), full covariance, sharing one Rubin
#                   backbone (initialised from C1's); frozen C1 Euclid decoder; loss on D2
#                   E_r[-log p_E(E_c | z)] + KL(r || s), plus lambda_D1 (1/2 KL(q_A || s(R)) + 1/2 KL(q_A || r(R, E)))
#                   on D1 examples, q_A from the frozen C1 encoder.
#
# Changes of 2026-11-28:
# - PSF conditioning (deblend.psf_condition): the standardised Rubin PSF moments of the example (18 scalars, keys
#   r_psf on D1, x_psf on D2) are appended to every Rubin embedding (before the latent heads and the fusion) and to
#   the latent at the input of every Rubin decoder. Euclid parts get none (only a constant VIS FWHM is known).
# - Runs A and B replay D1 like C2 and C3 (mixed batches, keys d2_* and d1_*): the same objective on the isolated
#   pairs (Rubin isolated R as input, K1 on E as teacher), 50 / 50 with D2.
# - Training step counter n_updates (a non-trainable variable, so a resumed run keeps it): linear KL warm-up of the
#   VAEs, and the lambda_D1 protocol of C2.
# - Validation on fixed draws given by the loader (keys eps_z, eps_t, a_masks, cfm_u / cfm_z0 / cfm_eps, eps_r):
#   the same reparametrisation noise, dropout masks and flow triplets for every checkpoint, so that validation
#   losses compare checkpoints and not draws. The latents themselves move with the encoders.

import keras
import numpy as np
from keras import layers, ops

from . import cfm
from .layers import (INPUT_NORM, MLP, ConvDecoder, ConvEmbedder, DiagGaussianHead, FlatEmbedder,  # noqa: F401
                     LatentResBlock, MLPDiagGaussianHead, TriLGaussianHead, make_embedder, sample_diag, sample_tril,
                     with_cond, CentralAttention)
from .likelihood import (chi2_per_pixel, diag_to_tril, energy_score, gaussian_nll, kl_diag_diag, kl_diag_std,
                         kl_tril_tril, pixel_energy_score)


def _t(a):
    return ops.convert_to_tensor(np.asarray(a, np.float32))


def ramp(step, n):
    # min(1, step / n), 1 when n <= 0.
    if not n or float(n) <= 0:
        return 1.0
    return ops.clip(ops.cast(step, "float32") / float(n), 0.0, 1.0)


def active_dims(mu, threshold=0.01):
    # Latent dimensions in use (Burda et al. 2016): variance over the batch of the posterior mean above threshold.
    return ops.sum(ops.cast(ops.var(mu, axis=0) > threshold, "float32"))


def halves(x):
    # (name, key prefix, image side) of each part of a batch: mixed D2 / D1 batches (keys d2_*, d1_*; D2 input x_*,
    # D1 input r_*) or a plain D2 batch.
    if "d2_x_in" in x:
        out = [("d2", "d2_", "x")]
        if "d1_r_in" in x:
            out.append(("d1", "d1_", "r"))
        return out
    return [("d2", "", "x")]


def draw_diag(mu, log_var, eps, seed, training):
    # One draw of a diagonal Gaussian: the loader's fixed eps in validation when given, a new one otherwise.
    if not training and eps is not None:
        return mu + ops.exp(0.5 * log_var) * eps
    return sample_diag(mu, log_var, seed)


def draws_diag(mu, log_var, eps):
    # (B, d), eps (B, M, d) -> (B, M, d).
    return mu[:, None, :] + ops.exp(0.5 * log_var)[:, None, :] * eps


def draws_tril(mu, L, eps):
    return mu[:, None, :] + ops.einsum("bij,bkj->bki", L, eps)


class Tracked(keras.Model):
    # Mean trackers for every loss term (shown in logs and history.csv), and the count of training updates.
    def setup_trackers(self, names):
        self.trackers = {k: keras.metrics.Mean(name=k) for k in names}
        self.n_updates = self.add_weight(shape=(), initializer="zeros", trainable=False, name="n_updates")

    @property
    def metrics(self):
        return list(self.trackers.values())

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
        t = self.loss_terms(x, y_pred, training=training)
        for k, v in t.items():
            if k in self.trackers:
                self.trackers[k].update_state(v)
        if training:
            self.n_updates.assign(self.n_updates + 1.0)
        return t["total_loss"]


class ImageEncoder(keras.Model):
    # image -> (mu, log_var): ConvEmbedder + diagonal head; cond: Rubin PSF (Rubin encoders only).
    # res_hidden > 0: a LatentResBlock between the embedding (after the PSF concatenation) and the head.
    # arch: "conv" (ConvEmbedder: four levels, 1x1 convolution, dense embedding) or "flat8" (FlatEmbedder: three
    # levels, a dilated convolution, flatten; the head reads the 8 x 8 x 128 map and the PSF directly).
    # head_hidden > 0: a non-linear variational head (layers.MLPDiagGaussianHead: Dense(head_hidden) -> PReLU ->
    # Dense(2 d)) instead of the linear one.
    # side ("rubin" / "euclid") and proj (dbl3, 2026-11-29): the flat8 backbone of that instrument (layers.FLAT8)
    # and its compact embedding Dense(proj) + PReLU (0: none, as the flat8 Rubin VAE; K1 of dbl3: 128).
    # ivar_scale (per band, 2026-11-29): the inverse variances of the likelihood (w: ivar on the observed pixels
    # of the target, 0 elsewhere; augmented with the image) enter as extra channels log1p(w / ivar_scale_b) after the
    # normalised flux (flat8 only); call(..., w=) then required.
    def __init__(self, d, embed=256, filters=(32, 64, 128, 256), res_hidden=0, arch="conv", head_hidden=0,
                 side="rubin", proj=0, ivar_scale=None, **kw):
        super().__init__(**kw)
        if arch not in ("conv", "flat8"):
            raise ValueError(f"encoder architecture {arch!r}: conv or flat8")
        if ivar_scale is not None and arch != "flat8":
            raise ValueError("inverse-variance input channels need the flat8 encoder")
        self.arch = arch
        self.ivar_scale = None if ivar_scale is None else np.asarray(ivar_scale, np.float32)
        self.embed = make_embedder(arch, side, embed if arch == "conv" else int(proj), name="embed",
                                   conv_filters=filters)
        self.res = LatentResBlock(int(res_hidden), name="res") if res_hidden else None
        self.head = (MLPDiagGaussianHead(d, int(head_hidden), name="head") if head_hidden
                     else DiagGaussianHead(d, name="head"))

    def call(self, x, cond=None, training=False, w=None):
        if self.ivar_scale is None:
            h = self.embed(x, cond=cond, training=training)
        else:
            if w is None:
                raise ValueError("this encoder reads the inverse variances: call it with w= (the likelihood weights)")
            aux = ops.log1p(ops.maximum(ops.cast(w, "float32"), 0.0) / ops.convert_to_tensor(self.ivar_scale))
            h = self.embed(x, cond=cond, training=training, aux=aux)
        return self.head(h if self.res is None else self.res(h))


class ImageVAE(Tracked):
    # encoder_extra_every = k > 0 (2026-11-29, after He et al. 2019, "Lagging inference networks"): before every
    # k-th joint update, one extra update of the encoder alone on the same batch and the same ELBO (train_step).
    def __init__(self, side, n, out_channels, scale, d=32, beta=1.0, seed=0, res_hidden=0, arch="conv",
                 head_hidden=0, proj=0, ivar_scale=None, encoder_extra_every=0, **kw):
        super().__init__(**kw)
        self.side = side                          # "rubin" (keys r_*) or "euclid" (keys e_*)
        self.k = "r" if side == "rubin" else "e"
        self.encoder = ImageEncoder(d, res_hidden=res_hidden, arch=arch, head_hidden=head_hidden, side=side,
                                    proj=proj, ivar_scale=ivar_scale, name="encoder")
        self.encoder_extra_every = int(encoder_extra_every or 0)
        self.decoder = ConvDecoder(n, out_channels, name="decoder")
        self.scale = _t(scale)
        self.beta = float(beta)
        self.kl_warmup = 0                        # steps of the linear KL warm-up (train.build)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "nll", "kl", "chi2", "beta_eff", "active_dims"])

    def call(self, x, training=False):
        c = x.get("r_psf") if self.k == "r" else None
        kw = {} if self.encoder.ivar_scale is None else dict(w=x[f"{self.k}_w"])
        mu, lv = self.encoder(x[f"{self.k}_in"], cond=c, training=training, **kw)
        eps = x.get("eps_z")
        z = draw_diag(mu, lv, eps, self.seed_gen, training) if (training or eps is not None) else mu
        return dict(mu=mu, log_var=lv, mean=self.decoder(z, cond=c) * self.scale)

    def loss_terms(self, x, out, training=False):
        nll = ops.mean(gaussian_nll(x[f"{self.k}_flux"], out["mean"], x[f"{self.k}_w"]))
        kl = ops.mean(kl_diag_std(out["mu"], out["log_var"]))
        # Validation always at the full beta (the ELBO at beta = 1), also during the warm-up.
        beta = self.beta * ramp(self.n_updates, self.kl_warmup) if training else self.beta
        return dict(total_loss=nll + beta * kl, nll=nll, kl=kl, beta_eff=ops.convert_to_tensor(beta, "float32"),
                    chi2=ops.mean(chi2_per_pixel(x[f"{self.k}_flux"], out["mean"], x[f"{self.k}_w"])),
                    active_dims=active_dims(out["mu"]))


    # ----------------------------------------------------------------- encoder-only extra updates (JAX backend)
    def _extra_maps(self):
        # Built once at trace time: which trainable variables are the encoder's, and which optimizer variables an
        # encoder-only update must leave untouched (the update counter, the decoder's Adam moments, the gradient-norm
        # statistics of the joint updates). Positions follow the optimizer's own variable list.
        if getattr(self, "_extra_cache", None) is not None:
            return self._extra_cache
        opt = self.optimizer
        enc_ids = {id(v) for v in self.encoder.trainable_variables}
        tv = list(opt._trainable_variables)
        enc_mask = [id(v) in enc_ids for v in tv]
        pos = {id(v): i for i, v in enumerate(opt.variables)}
        keep = set()
        keep.add(pos[id(opt.iterations)])
        for slots in (getattr(opt, "_momentums", []), getattr(opt, "_velocities", [])):
            for i, sv in enumerate(slots):
                if sv is not None and not enc_mask[i]:
                    keep.add(pos[id(sv)])
        for name in ("gn_sum", "gn_max", "gn_count", "gn_clipped", "gn_nonfinite", "gn_hist_epoch", "gn_hist_all",
                     "gn_hist_steady"):
            v = getattr(opt, name, None)
            if v is not None:
                keep.add(pos[id(v)])
        extra_vars = {k: pos[id(getattr(opt, k))] for k in ("extra_count", "extra_clipped", "extra_norm_sum")
                      if getattr(opt, k, None) is not None}
        self._extra_cache = (enc_mask, [i in keep for i in range(len(opt.variables))], pos[id(opt.iterations)],
                             extra_vars, float(getattr(opt, "clip_threshold", 0.0) or 0.0))
        return self._extra_cache

    def _encoder_only_update(self, tv, ntv, ov, mv, x, y=None, sw=None):
        # One update of the encoder alone (stateless, JAX): the same ELBO, the decoder's gradients set to zero (the
        # loss is still back-propagated through the decoder), Adam applied, then every variable such an update must
        # not move restored (_extra_maps). The non-trainable state (KL warm-up counter, seeds) and the metrics are
        # not returned: the joint update that follows sees them unchanged, on the same batch. -> (tv, ov).
        import jax
        import jax.numpy as jnp
        enc_mask, keep, it_pos, extra_vars, thr = self._extra_maps()
        grad_fn = jax.value_and_grad(self.compute_loss_and_updates, has_aux=True)
        _, g = grad_fn(list(tv), list(ntv), list(mv), x, y, sw, training=True, optimizer_variables=list(ov))
        g = [gi if m else jnp.zeros_like(gi) for gi, m in zip(g, enc_mask)]
        n = jnp.sqrt(sum(jnp.sum(jnp.square(gi.astype("float32"))) for gi in g))
        tv2, ov2 = self.optimizer.stateless_apply(list(ov), g, list(tv))
        tv2 = [a if m else b for a, b, m in zip(tv2, tv, enc_mask)]
        ov2 = [b if kp else a for a, b, kp in zip(ov2, ov, keep)]
        if extra_vars:
            fin = jnp.isfinite(n).astype("float32")
            ov2[extra_vars["extra_count"]] = ov[extra_vars["extra_count"]] + 1.0
            ov2[extra_vars["extra_norm_sum"]] = ov[extra_vars["extra_norm_sum"]] + jnp.where(fin > 0, n, 0.0)
            if thr > 0:
                ov2[extra_vars["extra_clipped"]] = ov[extra_vars["extra_clipped"]] + fin * (n > thr).astype("float32")
        return list(tv2), list(ov2)

    def train_step(self, *args):
        # encoder_extra_every = k: before the joint updates number k, 2k, ... (optimizer iterations k - 1, 2k - 1, ...
        # counted from 0, i.e. joint updates only), one encoder-only update on the same batch. The learning rate and
        # the KL warm-up are indexed on the joint updates (the encoder-only update leaves both counters as they are).
        k = int(getattr(self, "encoder_extra_every", 0) or 0)
        if not k:
            return super().train_step(*args)
        if keras.backend.backend() != "jax":
            raise NotImplementedError("encoder_extra_every needs the JAX backend")
        import jax
        import jax.numpy as jnp
        from keras.src.trainers.data_adapters import data_adapter_utils
        state, data = args
        tv, ntv, ov, mv = state
        x, y, sw = data_adapter_utils.unpack_x_y_sample_weight(data)
        it_pos = self._extra_maps()[2]
        do = jnp.equal(jnp.mod(ov[it_pos], k), k - 1)
        tv, ov = jax.lax.cond(do, lambda a, b: self._encoder_only_update(a, ntv, b, mv, x, y, sw),
                              lambda a, b: (list(a), list(b)), list(tv), list(ov))
        return super().train_step((tv, ntv, ov, mv), data)


# ----------------------------------------------------------------------------- K1' (deblending Euclid VAE)
class K1DModel(Tracked):
    # K1' (2026-12-02, Anna): the Euclid VAE of K1 (same encoder, 32-D diagonal posterior, decoder, likelihood and
    # beta) trained under a deblending constraint, on mixed batches:
    #   D1 (d1_*): the isolated VIS stamp (neighbours sky-filled, as K1) -> the same stamp;
    #   D2 (d2_*): the whole VIS blend (central + companion, the foreign sources sky-filled and out of the likelihood:
    #       hrdata.d2_items) -> the masked central E_c (the companion's segment sky-filled, weight 0 there).
    # L = weight_d2 (NLL_D2 + beta KL_D2) + (1 - weight_d2) (NLL_D1 + beta KL_D1), means per half: the two data sets
    # contribute equally whatever their share of the batch. Saved as encoder / decoder, read back as K1 by K2', B'.
    def __init__(self, n, scale, d=32, beta=1.0, seed=0, res_hidden=0, arch="conv", head_hidden=0, proj=0,
                 weight_d2=0.5, **kw):
        super().__init__(**kw)
        self.encoder = ImageEncoder(d, res_hidden=res_hidden, arch=arch, head_hidden=head_hidden, side="euclid",
                                    proj=proj, name="encoder")
        self.decoder = ConvDecoder(n, 1, name="decoder")
        self.scale = _t(scale)
        self.beta = float(beta)
        self.weight_d2 = float(weight_d2)
        self.kl_warmup = 0
        self.seed_gen = keras.random.SeedGenerator(seed)
        # per half: NLL (sum over the valid pixels), chi2 per valid pixel (comparable across halves: D2 has fewer
        # valid pixels, the neighbours being out of the likelihood), number of valid pixels, KL, active dimensions
        self.setup_trackers(["total_loss", "nll_d2", "nll_d1", "kl_d2", "kl_d1", "chi2_d2", "chi2_d1", "npix_d2",
                             "npix_d1", "active_dims_d2", "active_dims_d1", "beta_eff", "active_dims"])

    def call(self, x, training=False):
        out = {}
        for name in ("d2", "d1"):
            p = name + "_"
            if p + "e_in" not in x:
                continue
            mu, lv = self.encoder(x[p + "e_in"], training=training)
            eps = x.get(p + "eps_z")
            z = draw_diag(mu, lv, eps, self.seed_gen, training) if (training or eps is not None) else mu
            out[f"mu_{name}"], out[f"log_var_{name}"] = mu, lv
            out[f"mean_{name}"] = self.decoder(z) * self.scale
        return out

    def loss_terms(self, x, out, training=False):
        beta = self.beta * ramp(self.n_updates, self.kl_warmup) if training else self.beta
        t, total, mus = {}, 0.0, []
        for name, w in (("d2", self.weight_d2), ("d1", 1.0 - self.weight_d2)):
            if f"mean_{name}" not in out:
                continue
            p = name + "_"
            t[f"nll_{name}"] = ops.mean(gaussian_nll(x[p + "e_flux"], out[f"mean_{name}"], x[p + "e_w"]))
            t[f"kl_{name}"] = ops.mean(kl_diag_std(out[f"mu_{name}"], out[f"log_var_{name}"]))
            t[f"chi2_{name}"] = ops.mean(chi2_per_pixel(x[p + "e_flux"], out[f"mean_{name}"], x[p + "e_w"]))
            t[f"npix_{name}"] = ops.mean(ops.sum(ops.cast(x[p + "e_w"] > 0, "float32"), axis=(1, 2, 3)))
            t[f"active_dims_{name}"] = active_dims(out[f"mu_{name}"])
            total = total + w * (t[f"nll_{name}"] + beta * t[f"kl_{name}"])
            mus.append(out[f"mu_{name}"])
        t["total_loss"] = total
        t["beta_eff"] = ops.convert_to_tensor(beta, "float32")
        t["active_dims"] = active_dims(ops.concatenate(mus, axis=0))
        return t


def raw_morph(pred, obs, w, sigma_w, kind="shape", min_snr=20.0, max_masked=0.5, psf_cov=None, min_res=0.0):
    # The morphological term of a reconstruction against the observed image (B, n, n), raw masked weighted moments
    # (shape_proxy.masked_moments: Gaussian weight sigma_w px, centroid iterated, the observation's valid pixels
    # w > 0 for both, no PSF correction: the same convention on both sides). The observation's moments are constants.
    #   shape    squared difference of the raw distortions (e1, e2);
    #   moments  squared difference of (Qxx, Qyy, Qxy) over the observation's trace (flux-normalised moments).
    # References kept: aperture S/N of the observation >= min_snr (shape_proxy.aperture_snr), at most max_masked of
    # the centred Gaussian weight on excluded pixels, positive weighted flux and trace, |e_obs| < 1, all finite.
    # psf_cov (2, 2) given (K1'-Shape-PSF, 2026-12-03): PSF-corrected distortions instead (shape_proxy.
    # psf_corrected_masked: unweighted moments minus the PSF covariance, same mask), references also kept only when
    # their resolution R = 1 - T_psf / T_obs >= min_res and both sides' corrections are valid (kind shape only).
    # -> (per-example term (B,), keep (B,) in {0, 1}, e_pred, e_obs, log trace pred, log trace obs)
    from . import shape_proxy as sp
    mask = ops.cast(w > 0, "float32")
    if psf_cov is not None:
        if kind != "shape":
            raise ValueError("the PSF-corrected morphological term supports kind shape only")
        ep, tp, _, okp = sp.psf_corrected_masked(pred, mask, psf_cov, sigma_w)
        eo, to, ro, oko = sp.psf_corrected_masked(ops.stop_gradient(obs), mask, psf_cov, sigma_w)
        eo, to, ro = ops.stop_gradient(eo), ops.stop_gradient(to), ops.stop_gradient(ro)
        _, _, fo = sp.masked_moments(obs, mask, sigma_w)
        snr = sp.aperture_snr(obs, w, sigma_w)
        frac = sp.masked_weight_fraction(mask, sigma_w)
        fin = ops.all(ops.isfinite(eo), -1) & ops.isfinite(snr) & ops.all(ops.isfinite(ep), -1)
        keep = (snr >= min_snr) & (frac <= max_masked) & oko & okp & (to > sp.MIN_TRACE_VIS) & (ro >= min_res) & \
            (ops.sum(eo * eo, -1) < 1.0) & (ops.stop_gradient(fo) > 0) & fin
        keep = ops.stop_gradient(ops.cast(keep, "float32"))
        per = ops.where(keep > 0, ops.sum((ep - eo) ** 2, -1), 0.0)
        return (per, keep, ep, eo, ops.log(ops.maximum(tp, sp.MIN_TRACE_VIS)),
                ops.log(ops.maximum(to, sp.MIN_TRACE_VIS)))
    _, qp, _ = sp.masked_moments(pred, mask, sigma_w)
    _, qo, fo = sp.masked_moments(obs, mask, sigma_w)
    qo, fo = ops.stop_gradient(qo), ops.stop_gradient(fo)
    tp = qp[..., 0, 0] + qp[..., 1, 1]
    to = qo[..., 0, 0] + qo[..., 1, 1]
    to_s = ops.where(to > 1e-3, to, 1e-3)
    tp_s = ops.where(tp > 1e-3, tp, 1e-3)
    ep = ops.stack([(qp[..., 0, 0] - qp[..., 1, 1]) / tp_s, 2.0 * qp[..., 0, 1] / tp_s], -1)
    eo = ops.stack([(qo[..., 0, 0] - qo[..., 1, 1]) / to_s, 2.0 * qo[..., 0, 1] / to_s], -1)
    snr = sp.aperture_snr(obs, w, sigma_w)
    frac = sp.masked_weight_fraction(mask, sigma_w)
    e_ok = ops.sum(eo * eo, -1) < 1.0
    fin = ops.all(ops.isfinite(eo), -1) & ops.isfinite(snr)
    keep = (snr >= min_snr) & (frac <= max_masked) & (to > 1e-3) & (fo > 0) & e_ok & fin
    keep = ops.stop_gradient(ops.cast(keep, "float32"))
    if kind == "shape":
        per = ops.sum((ep - eo) ** 2, -1)
    else:
        d = ops.stack([qp[..., 0, 0] - qo[..., 0, 0], qp[..., 1, 1] - qo[..., 1, 1], qp[..., 0, 1] - qo[..., 0, 1]],
                      -1) / to_s[:, None]
        per = ops.sum(d ** 2, -1)
    per = ops.where(keep > 0, per, 0.0)                 # no NaN of a discarded reference reaches the gradient
    return per, keep, ep, eo, ops.log(tp_s), ops.log(to_s)


class K1DShapeModel(K1DModel):
    # K1'-Shape (2026-12-03, Anna): K1' (models.K1DModel) fine-tuned from its best checkpoint, encoder AND decoder
    # trained, on its own two tasks, batches and loss weights (D2 whole VIS blend -> masked central, D1 isolated ->
    # isolated; ELBO 0.5 / 0.5 per half), plus a morphological term against the TRUE observed VIS image of each half
    # (the target the ELBO already reads: the masked central on D2, the isolated stamp on D1), never a teacher's
    # reconstruction: raw masked weighted moments (raw_morph, sigma_w VIS px), the neighbours out of the measurement
    # by their zero weight (e_w = 0 there, as in the likelihood), not given to the encoder (its D2 input is the whole
    # blend). L = ELBO + lambda_morph (weight_d2 M_D2 + (1 - weight_d2) M_D1), M the mean over the kept references.
    # lambda from the encoder gradient norms (aux_init: lambda_target_ratio x |g_elbo| / |g_morph|).
    main_term = "elbo"
    aux_terms = ("morph",)

    # K1'-Shape-PSF (2026-12-03, Anna): psf_cov (2, 2) = the PSF covariance of the mean real VIS PSF (the term on
    # PSF-corrected distortions, references with resolution >= min_res); per_half: one loss weight per half
    # (aux_terms morph_d2, morph_d1, each calibrated against the ELBO gradient: lambda_target_morph_d2 / _d1), so that
    # D2 gets its own share instead of following D1's larger gradients.
    def __init__(self, encoder, decoder, scale, d=32, beta=1.0, seed=0, weight_d2=0.5, kind="shape", sigma_w=6.0,
                 min_snr=20.0, max_masked=0.5, lambda_morph=0.0, psf_cov=None, min_res=0.0, per_half=False,
                 lambda_d2=0.0, lambda_d1=0.0, **kw):
        Tracked.__init__(self, **kw)
        self.psf_cov = None if psf_cov is None else np.asarray(psf_cov, np.float32)
        self.min_res, self.per_half = float(min_res), bool(per_half)
        self.lambda_d2, self.lambda_d1 = float(lambda_d2), float(lambda_d1)
        if self.per_half:
            self.aux_terms = ("morph_d2", "morph_d1")
        if kind not in ("shape", "moments"):
            raise ValueError(f"morphological term {kind!r}: shape or moments")
        self.encoder, self.decoder = encoder, decoder
        self.encoder.trainable, self.decoder.trainable = True, True
        self.scale = _t(scale)
        self.beta, self.weight_d2, self.kl_warmup = float(beta), float(weight_d2), 0
        self.kind, self.sigma_w, self.min_snr, self.max_masked = kind, float(sigma_w), float(min_snr), float(max_masked)
        self.lambda_morph = float(lambda_morph)
        self.seed_gen = keras.random.SeedGenerator(seed)
        names = ["total_loss", "elbo", "morph", "beta_eff", "active_dims"]
        for h in ("d2", "d1"):
            names += [f"{k}_{h}" for k in ("elbo", "nll", "kl", "chi2", "npix", "active_dims", "morph", "morph_kept",
                                           "de_rms", "dlogsize_rms")]
        self.setup_trackers(names)

    @property
    def lambdas(self):
        if self.per_half:
            return dict(morph_d2=self.lambda_d2, morph_d1=self.lambda_d1)
        return dict(morph=self.lambda_morph)

    def set_lambdas(self, lam):
        if self.per_half:
            self.lambda_d2, self.lambda_d1 = float(lam["morph_d2"]), float(lam["morph_d1"])
        else:
            self.lambda_morph = float(lam["morph"])

    def lambda_of(self, half):
        # the weight applied to one half's (unweighted) morphological term
        if self.per_half:
            return self.lambda_d2 if half == "d2" else self.lambda_d1
        return self.lambda_morph * (self.weight_d2 if half == "d2" else 1.0 - self.weight_d2)

    def backbone(self):
        return self.encoder

    def grad_groups(self):
        return dict(encoder=self.encoder.trainable_variables, decoder=self.decoder.trainable_variables)

    def half_terms(self, x, out, name):
        p = name + "_"
        per, keep, ep, eo, ltp, lto = raw_morph(out[f"mean_{name}"][..., 0], x[p + "e_flux"][..., 0],
                                                x[p + "e_w"][..., 0], self.sigma_w, self.kind, self.min_snr,
                                                self.max_masked, self.psf_cov, self.min_res)
        nk = ops.maximum(ops.sum(keep), 1.0)
        de = ops.where(keep > 0, ops.sum((ep - eo) ** 2, -1), 0.0)
        ds = ops.where(keep > 0, (ltp - lto) ** 2, 0.0)
        return {f"morph_{name}": ops.sum(per) / nk, f"morph_kept_{name}": ops.mean(keep),
                f"de_rms_{name}": ops.sqrt(ops.sum(de) / nk), f"dlogsize_rms_{name}": ops.sqrt(ops.sum(ds) / nk)}

    def terms(self, x, out, training=False):
        t = K1DModel.loss_terms(self, x, out, training=training)
        elbo, morph = 0.0, 0.0
        for name, w in (("d2", self.weight_d2), ("d1", 1.0 - self.weight_d2)):
            if f"mean_{name}" not in out:
                continue
            t[f"elbo_{name}"] = t[f"nll_{name}"] + t["beta_eff"] * t[f"kl_{name}"]
            t.update(self.half_terms(x, out, name))
            elbo = elbo + w * t[f"elbo_{name}"]
            morph = morph + w * t[f"morph_{name}"]
        t["elbo"], t["morph"] = elbo, morph
        g = dict(elbo=elbo, morph=morph)
        for name in ("d2", "d1"):
            if f"morph_{name}" in t:
                g[f"morph_{name}"] = t[f"morph_{name}"]
        return t, g

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out, training=training)
        if self.per_half:
            t["total_loss"] = g["elbo"] + self.lambda_d2 * g.get("morph_d2", 0.0) + \
                self.lambda_d1 * g.get("morph_d1", 0.0)
        else:
            t["total_loss"] = g["elbo"] + self.lambda_morph * g["morph"]
        return t


# ----------------------------------------------------------------------------- factorised amplitude / morphology
class AmpHead(keras.Model):
    # Shared encoder features -> (mu_a, log var_a) of the per-band log-amplitudes; one Dense (2 bands).
    def __init__(self, bands, **kw):
        super().__init__(**kw)
        self.nb = int(bands)
        self.dense = layers.Dense(2 * self.nb)

    def call(self, h):
        p = self.dense(h)
        return p[:, :self.nb], ops.clip(p[:, self.nb:], -12.0, 8.0)


class AmpPrior(keras.Model):
    # Conditional prior p(a | z_m, PSF): concat(z_m, PSF) -> Dense 64 + PReLU -> Dense (2 bands): (mu_p, log var_p).
    def __init__(self, bands, hidden=64, **kw):
        super().__init__(**kw)
        self.nb = int(bands)
        self.d1 = layers.Dense(int(hidden))
        self.act = layers.PReLU()
        self.d2 = layers.Dense(2 * self.nb, kernel_initializer="zeros")

    def call(self, z, cond=None):
        p = self.d2(self.act(self.d1(with_cond(z, cond))))
        return p[:, :self.nb], ops.clip(p[:, self.nb:], -12.0, 8.0)


class FactorizedRubinVAE(Tracked):
    # Hierarchical Rubin VAE with an amplitude / morphology factorised decoder (2026-11-29, after the latent-geometry
    # diagnostics: the stiff latent directions that fix the shapes also move the per-band fluxes).
    #   q(z_m | x, PSF): the flat8 + MLP-head encoder (32-D); q(a | x, PSF): AmpHead on the same features (6-D
    #   log-amplitudes); p(z_m) = N(0, I); p(a | z_m, PSF) = AmpPrior.
    #   T_b = decoder_b(z_m, PSF) in physical units (after the crop), S_b = T_b / sqrt(||T_b||^2 + (eps A_ref,b)^2),
    #   D_b = A_ref,b exp(a_b) S_b; A_ref (per band, positive) fixed from the train split (train.build).
    #   Loss: NLL(x | D) + KL(q(z_m) || N(0, I)) + KL(q(a) || p(a | z_m, PSF)), the last at the sampled z_m
    #   (one draw in training; the fixed eps_z / eps_a in validation), beta = 1 throughout.
    def __init__(self, n, bands, scale, a_ref, d=32, seed=0, head_hidden=128, prior_hidden=64, eps_rel=1e-6, **kw):
        super().__init__(**kw)
        self.side, self.k = "rubin", "r"
        self.nb, self.d = int(bands), int(d)
        self.encoder = ImageEncoder(d, arch="flat8", head_hidden=head_hidden, side="rubin", name="encoder")
        self.amp_head = AmpHead(bands, name="amp_head")
        self.amp_prior = AmpPrior(bands, prior_hidden, name="amp_prior")
        self.decoder = ConvDecoder(n, bands, name="decoder")
        self.scale = _t(scale)
        self.a_ref = _t(a_ref)
        self.eps_rel = float(eps_rel)
        self.beta = 1.0
        self.kl_warmup = 0
        self.encoder_extra_every = 0
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "nll", "kl", "kl_m", "kl_a", "chi2", "active_dims", "amp_mu_mean",
                             "amp_mu_std", "amp_logsig_mean", "prior_logsig_mean", "log_profile_norm"])

    def encode(self, x_in, cond=None, training=False):
        h = self.encoder.embed(x_in, cond=cond, training=training)
        mu, lv = self.encoder.head(h)
        mu_a, lv_a = self.amp_head(h)
        return mu, lv, mu_a, lv_a, h

    def profiles(self, z_m, cond=None):
        T = self.decoder(z_m, cond=cond) * self.scale
        nrm = ops.sqrt(ops.sum(T * T, axis=(1, 2)) + (self.eps_rel * self.a_ref) ** 2)
        return T / nrm[:, None, None, :], nrm

    def render(self, z_m, a, cond=None):
        S, nrm = self.profiles(z_m, cond)
        return S * (self.a_ref * ops.exp(a))[:, None, None, :], nrm

    def call(self, x, training=False):
        c = x.get("r_psf")
        mu, lv, mu_a, lv_a, _ = self.encode(x["r_in"], c, training)
        eps, eps_a = x.get("eps_z"), x.get("eps_a")
        z = draw_diag(mu, lv, eps, self.seed_gen, training) if (training or eps is not None) else mu
        a = draw_diag(mu_a, lv_a, eps_a, self.seed_gen, training) if (training or eps_a is not None) else mu_a
        D, nrm = self.render(z, a, c)
        mu_p, lv_p = self.amp_prior(z, cond=c)
        return dict(mu=mu, log_var=lv, mu_a=mu_a, lv_a=lv_a, mu_p=mu_p, lv_p=lv_p, mean=D, log_norm=ops.log(nrm))

    def loss_terms(self, x, out, training=False):
        nll = ops.mean(gaussian_nll(x["r_flux"], out["mean"], x["r_w"]))
        kl_m = ops.mean(kl_diag_std(out["mu"], out["log_var"]))
        kl_a = ops.mean(kl_diag_diag(out["mu_a"], out["lv_a"], out["mu_p"], out["lv_p"]))
        return dict(total_loss=nll + kl_m + kl_a, nll=nll, kl=kl_m + kl_a, kl_m=kl_m, kl_a=kl_a,
                    chi2=ops.mean(chi2_per_pixel(x["r_flux"], out["mean"], x["r_w"])),
                    active_dims=active_dims(out["mu"]), amp_mu_mean=ops.mean(out["mu_a"]),
                    amp_mu_std=ops.mean(ops.std(out["mu_a"], axis=0)), amp_logsig_mean=0.5 * ops.mean(out["lv_a"]),
                    prior_logsig_mean=0.5 * ops.mean(out["lv_p"]), log_profile_norm=ops.mean(out["log_norm"]))


class K2Model(Tracked):
    # Rubin decoder trained from the frozen Euclid latent; it never sees a Rubin image as input (only the Rubin PSF).
    def __init__(self, k1_encoder, n_r, bands_r, scale_r, seed=0, **kw):
        super().__init__(**kw)
        self.k1_encoder = k1_encoder
        self.k1_encoder.trainable = False
        self.decoder = ConvDecoder(n_r, bands_r, name="rubin_decoder")
        self.scale = _t(scale_r)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "nll", "chi2"])

    def call(self, x, training=False):
        mu, lv = self.k1_encoder(x["e_in"], training=False)
        mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
        eps = x.get("eps_z")
        z = draw_diag(mu, lv, eps, self.seed_gen, training) if (training or eps is not None) else mu
        return dict(mean=self.decoder(z, cond=x.get("r_psf")) * self.scale)

    def loss_terms(self, x, out, training=False):
        nll = ops.mean(gaussian_nll(x["r_flux"], out["mean"], x["r_w"]))
        return dict(total_loss=nll, nll=nll, chi2=ops.mean(chi2_per_pixel(x["r_flux"], out["mean"], x["r_w"])))


class K2FTModel(Tracked):
    # K2'-Shape / K2'-Moments (2026-12-03, Anna): the K2 Rubin decoder fine-tuned from its best checkpoint with its
    # usual likelihood (NLL on the whole D1 batch, the frozen K1 posterior draw as input, Rubin PSF conditioning) plus
    # a morphological term on the i band against the true isolated Rubin galaxy of D1, for the galaxies with catalogue
    # S/N_i >= morph_min_snr only:
    #   shape    MSE of the raw distortions (e1, e2);
    #   moments  squared difference of the raw weighted quadrupole moments (Qxx, Qyy, Qxy), each divided by the
    #            target's trace Qxx + Qyy (and the moments are flux-normalised): neither the larger nor the brighter
    #            galaxies dominate, shape, orientation and size all enter.
    # Raw moments (shape_proxy.masked_moments: Gaussian weight sigma_w Rubin px, centroid iterated, the target's valid
    # pixels r_w > 0 for both the reconstruction and the observation, no PSF correction: the same convention on both).
    # L = NLL + lambda_morph M. The K1 encoder (K1' here) is frozen.
    main_term = "rec"
    aux_terms = ("morph",)

    def __init__(self, k1_encoder, decoder, scale_r, kind="shape", band_index=3, sigma_w=3.0, min_snr=50.0,
                 lambda_morph=0.0, seed=0, **kw):
        super().__init__(**kw)
        if kind not in ("shape", "moments"):
            raise ValueError(f"morphological term {kind!r}: shape or moments")
        self.k1_encoder = k1_encoder
        self.k1_encoder.trainable = False
        self.decoder = decoder
        self.scale = _t(scale_r)
        self.kind, self.band, self.sigma_w, self.min_snr = kind, int(band_index), float(sigma_w), float(min_snr)
        self.lambda_morph = float(lambda_morph)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "nll", "chi2", "morph", "morph_kept", "de_rms", "dlogsize_rms"])

    @property
    def lambdas(self):
        return dict(morph=self.lambda_morph)

    def set_lambdas(self, lam):
        self.lambda_morph = float(lam["morph"])

    def backbone(self):
        return self.decoder

    def grad_groups(self):
        return dict(decoder=self.decoder.trainable_variables)

    def call(self, x, training=False):
        mu, lv = self.k1_encoder(x["e_in"], training=False)
        mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
        eps = x.get("eps_z")
        z = draw_diag(mu, lv, eps, self.seed_gen, training) if (training or eps is not None) else mu
        return dict(mean=self.decoder(z, cond=x.get("r_psf")) * self.scale)

    def morph_terms(self, x, out):
        from . import shape_proxy as sp
        pred = out["mean"][..., self.band]
        obs = x["r_flux"][..., self.band]
        mask = ops.cast(x["r_w"][..., self.band] > 0, "float32")
        _, qp, _ = sp.masked_moments(pred, mask, self.sigma_w)
        _, qo, fo = sp.masked_moments(obs, mask, self.sigma_w)
        qo = ops.stop_gradient(qo)
        tp = qp[..., 0, 0] + qp[..., 1, 1]
        to = qo[..., 0, 0] + qo[..., 1, 1]
        to_s = ops.where(to > 1e-3, to, 1e-3)
        tp_s = ops.where(tp > 1e-3, tp, 1e-3)
        ep = ops.stack([(qp[..., 0, 0] - qp[..., 1, 1]) / tp_s, 2.0 * qp[..., 0, 1] / tp_s], -1)
        eo = ops.stack([(qo[..., 0, 0] - qo[..., 1, 1]) / to_s, 2.0 * qo[..., 0, 1] / to_s], -1)
        snr = x.get("snr_i")
        keep = ops.ones_like(to) if snr is None else ops.cast(ops.nan_to_num(snr, nan=-1.0) >= self.min_snr, "float32")
        keep = ops.stop_gradient(keep * ops.cast((to > 1e-3) & (fo > 0), "float32"))
        if self.kind == "shape":
            per = ops.sum((ep - eo) ** 2, -1)
        else:
            d = ops.stack([qp[..., 0, 0] - qo[..., 0, 0], qp[..., 1, 1] - qo[..., 1, 1], qp[..., 0, 1] - qo[..., 0, 1]],
                          -1) / to_s[:, None]
            per = ops.sum(d ** 2, -1)
        nk = ops.maximum(ops.sum(keep), 1.0)
        return dict(morph=ops.sum(keep * per) / nk, morph_kept=ops.mean(keep),
                    de_rms=ops.sqrt(ops.sum(keep * ops.sum((ep - eo) ** 2, -1)) / nk),
                    dlogsize_rms=ops.sqrt(ops.sum(keep * (ops.log(tp_s) - ops.log(to_s)) ** 2) / nk))

    def terms(self, x, out):
        nll = ops.mean(gaussian_nll(x["r_flux"], out["mean"], x["r_w"]))
        t = dict(nll=nll, chi2=ops.mean(chi2_per_pixel(x["r_flux"], out["mean"], x["r_w"])))
        t.update(self.morph_terms(x, out))
        return t, dict(rec=nll, morph=t["morph"])

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out)
        t["total_loss"] = g["rec"] + self.lambda_morph * g["morph"]
        return t


class RubinBlendRegressor(keras.Model):
    # Run A student: CNN embedding h(X) computed once per blend; each draw applies its own dropout mask to it (rate
    # `dropout`, inverted scaling), appends the PSF and maps linearly to the (standardised K1) latent. The masks come
    # from uniform draws u (B, M, embed): kept where u >= rate. Kept active at inference: the draws are the samples.
    # arch "flat8" (dbl3): flat8 Rubin backbone, flatten 8 192 -> Dense(embed) + PReLU, then the masks.
    def __init__(self, d=32, embed=128, dropout=0.1, arch="conv", **kw):
        super().__init__(**kw)
        self.embed_dim = int(embed)
        self.embed = make_embedder(arch, "rubin", int(embed), name="embed")
        self.out = layers.Dense(d)
        self.rate = float(dropout)

    def call(self, x_in, cond=None, training=False):
        # The draw without dropout (all units kept); builds the layers.
        return self.out(with_cond(self.embed(x_in, training=training), cond))

    def draws(self, x_in, cond, u, training=False):
        h = self.embed(x_in, training=training)
        keep = ops.cast(u >= self.rate, h.dtype) / (1.0 - self.rate)
        hm = h[:, None, :] * keep
        if cond is not None:
            c = ops.cast(cond, hm.dtype)[:, None, :]
            hm = ops.concatenate([hm, ops.repeat(c, int(u.shape[1]), axis=1)], axis=-1)
        return self.out(hm)

    def sample(self, x_in, cond, k, seed):
        u = keras.random.uniform((ops.shape(x_in)[0], int(k), self.embed_dim), seed=seed)
        return self.draws(x_in, cond, u)


class RunAModel(Tracked):
    # Energy score of M dropout draws of the student against one draw of the frozen K1 posterior, per object and per
    # step, both standardised with the K1 latent statistics shared with Run B (train.shared_k1_stats). D2 and, with
    # mixed batches, the D1 replay (weight lambda_replay). Checkpoints are chosen on the D2 term (val_es_d2).
    def __init__(self, k1_encoder, d=32, embed=128, dropout=0.1, draws=8, stats=None, lambda_replay=1.0, seed=0,
                 arch="conv", **kw):
        super().__init__(**kw)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.student = RubinBlendRegressor(d, embed, dropout, arch, name="student")
        self.n_draws = int(draws)
        self.stats = stats
        self.lambda_replay = float(lambda_replay)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "es_d2", "err_d2", "spread_d2", "es_d1", "err_d1", "spread_d1"])

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            mu, lv = self.teacher(x[p + "e_in"], training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            y = draw_diag(mu, lv, x.get(p + "eps_t"), self.seed_gen, training)
            u = None if training else x.get(p + "a_masks")
            if u is None:
                u = keras.random.uniform((ops.shape(mu)[0], self.n_draws, self.student.embed_dim), seed=self.seed_gen)
            xin, c = x[p + side + "_in"], x.get(p + side + "_psf")
            if not self.student.built:
                self.student(xin, cond=c)            # builds the student (draws() alone does not mark it built)
            out[f"z_{name}"] = self.student.draws(xin, c, u, training=training)
            out[f"y_{name}"] = cfm.standardise(y, self.stats)
        return out

    def loss_terms(self, x, out, training=False):
        t, total = {}, 0.0
        for name, w in (("d2", 1.0), ("d1", self.lambda_replay)):
            if f"z_{name}" not in out:
                continue
            es, err, spread = energy_score(out[f"z_{name}"], out[f"y_{name}"])
            t[f"es_{name}"], t[f"err_{name}"], t[f"spread_{name}"] = ops.mean(es), ops.mean(err), ops.mean(spread)
            total = total + w * t[f"es_{name}"]
        t["total_loss"] = total
        return t


class CFMStudent(keras.Model):
    # Rubin blend (+ PSF) -> context h(X) -> velocity field. Inference: sample(x_in, cond, k, nfe, method, seed).
    # arch "flat8" (dbl3): flat8 Rubin backbone, flatten 8 192 -> Dense(context) + PReLU, then the PSF.
    def __init__(self, d=32, context=128, hidden=(128, 128), stats=None, time_dim=0, arch="conv", **kw):
        super().__init__(**kw)
        self.context = make_embedder(arch, "rubin", int(context), name="context")
        self.field = cfm.VelocityField(d, hidden, time_dim, name="field")
        self.stats = stats

    def call(self, x_in, cond=None, training=False):
        h = self.context(x_in, cond=cond, training=training)
        if not self.field.built:
            # The field is otherwise first called inside the loss: its variables must exist before compilation.
            n = ops.shape(h)[0]
            self.field(ops.zeros((n, self.field.d)), ops.zeros((n, 1)), h)
        return h

    def sample(self, x_in, cond, k, nfe, method, seed):
        h = self.context(x_in, cond=cond, training=False)
        return cfm.sample(self.field, h, k, nfe, method, seed, self.stats)


class AttnCFMStudent(CFMStudent):
    # B-Attention (2026-12-03, Anna): B's student (flat8 Rubin backbone, Dense(context) + PReLU, the PSF, the velocity
    # field) with a residual central attention (layers.CentralAttention) on the backbone's 8 x 8 x 128 map:
    #   h = [embedding(map) + delta(map), PSF]
    # delta starts at zero (exactly B). The context keeps its 128 dimensions and the 18 PSF scalars; nothing else is
    # given (no neighbour position or detection). embed() also returns the central representation c and the
    # attention weights a (64 tokens).
    def __init__(self, d=32, context=128, hidden=(128, 128), stats=None, time_dim=0, arch="flat8", key_dim=64, **kw):
        super().__init__(d, context, hidden, stats, time_dim, arch, **kw)
        self.attn = CentralAttention(int(context), int(key_dim), name="attn")

    def embed(self, x_in, cond=None, training=False):
        f = self.context.trunk(x_in)
        base = self.context.head_of(f, None, training)
        delta, c, a = self.attn(f)
        return with_cond(base + delta, cond), c, a, base, delta

    def call(self, x_in, cond=None, training=False):
        h = self.embed(x_in, cond, training)[0]
        if not self.field.built:
            n = ops.shape(h)[0]
            self.field(ops.zeros((n, self.field.d)), ops.zeros((n, 1)), h)
        return h

    def sample(self, x_in, cond, k, nfe, method, seed):
        h = self.embed(x_in, cond, False)[0]
        return cfm.sample(self.field, h, k, nfe, method, seed, self.stats)


def _cfm_targets(out, name, x, p, training, stats, seed, mu, scale, tril=False):
    # Teacher targets of one half: one random draw (training, or validation without fixed draws), or the M fixed
    # triplets of the loader (validation: p + cfm_eps teacher noise, p + cfm_u, p + cfm_z0).
    eps = None if training else x.get(p + "cfm_eps")
    if eps is not None:
        z1s = draws_tril(mu, scale, eps) if tril else draws_diag(mu, scale, eps)
        out.update({f"z1s_{name}": cfm.standardise(z1s, stats), f"u_{name}": x[p + "cfm_u"],
                    f"z0_{name}": x[p + "cfm_z0"]})
    else:
        z1 = sample_tril(mu, scale, seed) if tril else sample_diag(mu, scale, seed)
        out[f"z1_{name}"] = cfm.standardise(z1, stats)


def _cfm_loss(field, out, name, seed):
    if f"z1s_{name}" in out:
        return cfm.fixed_loss(field, out[f"z1s_{name}"], out[f"h_{name}"], out[f"u_{name}"], out[f"z0_{name}"])
    return cfm.cfm_loss(field, out[f"z1_{name}"], out[f"h_{name}"], seed)


class RunBModel(Tracked):
    # CFM student on draws of the frozen K1 teacher: D2 and, with mixed batches, the D1 replay (weight
    # lambda_replay). Checkpoints are chosen on the D2 term (val_cfm_d2).
    def __init__(self, k1_encoder, d=32, context=128, hidden=(128, 128), stats=None, seed=0, time_dim=0,
                 lambda_replay=1.0, arch="conv", **kw):
        super().__init__(**kw)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.student = CFMStudent(d, context, hidden, stats, time_dim, arch, name="student")
        self.lambda_replay = float(lambda_replay)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1"])

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            mu, lv = self.teacher(x[p + "e_in"], training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            out[f"h_{name}"] = self.student(x[p + side + "_in"], cond=x.get(p + side + "_psf"), training=training)
            _cfm_targets(out, name, x, p, training, self.student.stats, self.seed_gen, mu, lv)
        return out

    def loss_terms(self, x, out, training=False):
        t, total = {}, 0.0
        for name, w in (("d2", 1.0), ("d1", self.lambda_replay)):
            if f"h_{name}" in out:
                t[f"cfm_{name}"] = _cfm_loss(self.student.field, out, name, self.seed_gen)
                total = total + w * t[f"cfm_{name}"]
        t["total_loss"] = total
        return t


class AuxHead(keras.Model):
    # B2's auxiliary head: Dense(d) on the student's embedding (a Model, so that it is saved with its run)
    def __init__(self, d=32, **kw):
        super().__init__(**kw)
        self.dense = keras.layers.Dense(int(d), name="dense")

    def call(self, h):
        return self.dense(h)


class RunB2Model(Tracked):
    # B2 (2026-11-30, Anna): Run B resumed with an auxiliary reconstruction supervision. The CFM student (backbone +
    # velocity field, from B's best checkpoint) keeps its objective unchanged; an auxiliary Dense(d) head on the
    # PSF-conditioned embedding h predicts one deterministic standardised latent m(X), which the frozen K1 VIS decoder
    # and the frozen K2 Rubin decoder turn into images (gradients through the frozen decoders into the head and the
    # backbone; never through the ODE solver):
    #   L = CFM_D2 + lambda_replay CFM_D1 + lambda_e (NLL_VIS,D2 + NLL_VIS,D1) + lambda_r NLL_Rubin,D1
    # NLL_VIS against the VIS target E (D2: the masked central, D1: the isolated galaxy) with its validity weights,
    # NLL_Rubin against the isolated D1 Rubin stamp (never the blend). No latent MSE, no ellipticity term.
    # lambda_e, lambda_r: fixed before training from the gradient norms on the shared backbone (train.b2_calibrate).
    def __init__(self, k1_encoder, student, aux, dec_e, dec_r, scale_e, scale_r, stats, lambda_replay=1.0,
                 lambda_e=0.0, lambda_r=0.0, seed=0, **kw):
        super().__init__(**kw)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.student, self.aux = student, aux
        self.dec_e, self.dec_r = dec_e, dec_r
        self.dec_e.trainable = False
        self.dec_r.trainable = False
        self.scale_e, self.scale_r = _t(scale_e), _t(scale_r)
        self.z_mean, self.z_std = _t(stats["mean"]), _t(stats["std"])
        self.lambda_replay, self.lambda_e, self.lambda_r = float(lambda_replay), float(lambda_e), float(lambda_r)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1", "nll_e_d2", "nll_e_d1", "nll_r_d1", "chi2_e_d2",
                             "chi2_e_d1", "chi2_r_d1"])

    # the auxiliary objectives and their weights (shared interface with RunB3Model: optim.term_grad_stats,
    # train.aux_init, optim.AuxGradMonitor)
    aux_terms = ("vis", "rubin")

    @property
    def lambdas(self):
        return dict(vis=self.lambda_e, rubin=self.lambda_r)

    def set_lambdas(self, lam):
        self.lambda_e, self.lambda_r = float(lam["vis"]), float(lam["rubin"])

    def grad_groups(self):
        return dict(backbone=self.student.context.trainable_variables,
                    field=self.student.field.trainable_variables, aux=self.aux.trainable_variables)

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            mu, lv = self.teacher(x[p + "e_in"], training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            c = x.get(p + side + "_psf")
            h = self.student(x[p + side + "_in"], cond=c, training=training)
            out[f"h_{name}"] = h
            _cfm_targets(out, name, x, p, training, self.student.stats, self.seed_gen, mu, lv)
            z = self.aux(h) * self.z_std + self.z_mean
            out[f"mean_e_{name}"] = self.dec_e(z) * self.scale_e
            if name == "d1":
                out["mean_r_d1"] = self.dec_r(z, cond=c) * self.scale_r
        return out

    def terms(self, x, out):
        # unweighted terms: cfm (D2 + lambda_replay D1), vis (NLL_VIS D2 + D1), rubin (NLL_Rubin D1)
        t = {}
        for name, p, side in halves(x):
            t[f"cfm_{name}"] = _cfm_loss(self.student.field, out, name, self.seed_gen)
            t[f"nll_e_{name}"] = ops.mean(gaussian_nll(x[p + "e_flux"], out[f"mean_e_{name}"], x[p + "e_w"]))
            t[f"chi2_e_{name}"] = ops.mean(chi2_per_pixel(x[p + "e_flux"], out[f"mean_e_{name}"], x[p + "e_w"]))
            if name == "d1":
                t["nll_r_d1"] = ops.mean(gaussian_nll(x[p + "r_flux"], out["mean_r_d1"], x[p + "r_w"]))
                t["chi2_r_d1"] = ops.mean(chi2_per_pixel(x[p + "r_flux"], out["mean_r_d1"], x[p + "r_w"]))
        g = dict(cfm=t["cfm_d2"] + self.lambda_replay * t.get("cfm_d1", 0.0),
                 vis=t["nll_e_d2"] + t.get("nll_e_d1", 0.0), rubin=t.get("nll_r_d1", 0.0))
        return t, g

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out)
        t["total_loss"] = g["cfm"] + self.lambda_e * g["vis"] + self.lambda_r * g["rubin"]
        return t


class ClipHeads(keras.Model):
    # B-CLIP (2026-12-03, Anna): projections of the Rubin backbone's feature map (8 x 8 x 128, before its flatten and
    # compact embedding: the encoder probes showed the morphology fading in the last layers) and of the frozen K1'
    # trunk's VIS feature map (15 x 15 x 128, before K1''s embedding, which learnt to drop the neighbours) onto a
    # common unit sphere, and the learnt temperature (CLIP: log of the inverse temperature, initialised at 1 / 0.07,
    # capped at 100).
    #   Rubin  Conv 3x3 128 -> 32, PReLU, flatten 2 048, Dense 256, PReLU, Dense proj
    #   VIS    Conv 3x3 stride 2 128 -> 64, PReLU (8 x 8), Conv 3x3 64 -> 32, PReLU, flatten 2 048, Dense 256, PReLU,
    #          Dense proj
    def __init__(self, proj=128, temperature=0.07, **kw):
        super().__init__(**kw)
        L = keras.layers
        self.r = [L.Conv2D(32, 3, padding="same"), L.PReLU(shared_axes=[1, 2]), L.Flatten(), L.Dense(256), L.PReLU(),
                  L.Dense(int(proj))]
        self.e = [L.Conv2D(64, 3, strides=2, padding="same"), L.PReLU(shared_axes=[1, 2]),
                  L.Conv2D(32, 3, padding="same"), L.PReLU(shared_axes=[1, 2]), L.Flatten(), L.Dense(256), L.PReLU(),
                  L.Dense(int(proj))]
        self.log_scale = self.add_weight(shape=(), initializer=keras.initializers.Constant(np.log(1.0 / temperature)),
                                         name="log_scale")

    @staticmethod
    def _run(layers_, x):
        for lay in layers_:
            x = lay(x)
        return x / ops.sqrt(ops.sum(x * x, axis=-1, keepdims=True) + 1e-12)

    def rubin(self, f):
        return self._run(self.r, f)

    def vis(self, f):
        return self._run(self.e, f)

    def scale(self):
        return ops.exp(ops.minimum(self.log_scale, np.log(100.0)))

    def call(self, f_r, f_e):
        return self.rubin(f_r), self.vis(f_e)


def clip_valid_pairs(grp, xy, radius_px):
    # (B, B) mask of the pairs kept as negatives: every off-diagonal pair except the false negatives, cutouts of the
    # same (tract, patch) closer than radius_px (their stamps overlap: the same sources); the diagonal is the positive
    if grp is None:
        return None
    g = ops.cast(grp, "int32")
    same = ops.equal(g[:, None], g[None, :])
    d2 = ops.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1)
    close = same & (d2 < float(radius_px) ** 2)
    eye = ops.eye(ops.shape(g)[0], dtype="bool")
    return ops.logical_or(ops.logical_not(close), eye)


def clip_loss(z_r, z_e, scale, valid=None):
    # symmetric InfoNCE over the batch (Rubin -> VIS and VIS -> Rubin), the false negatives out of the softmax;
    # returns (loss, top-1 accuracy Rubin -> VIS)
    logits = scale * ops.matmul(z_r, ops.transpose(z_e))
    if valid is not None:
        logits = ops.where(valid, logits, -1e9)
    n = ops.shape(logits)[0]
    lab = ops.arange(n)
    ce = lambda lg: -ops.mean(ops.take_along_axis(ops.log_softmax(lg, axis=-1), lab[:, None], axis=-1))  # noqa: E731
    loss = 0.5 * (ce(logits) + ce(ops.transpose(logits)))
    acc = ops.mean(ops.cast(ops.equal(ops.argmax(logits, axis=-1), lab), "float32"))
    return loss, acc


class RunBClipModel(Tracked):
    # B-CLIP (2026-12-03, Anna): Run B fine-tuned with an auxiliary contrastive objective between the whole Rubin blend
    # and the whole VIS scene of the same D2 target. The CFM student (backbone + field, from B's best checkpoint)
    # keeps B's objective and targets exactly (the frozen K1 on the masked central, D2, and the D1 replay); one pass
    # of the Rubin backbone (FlatEmbedder.features) gives its feature map to the CLIP head and its PSF-conditioned
    # embedding to the CFM field. The VIS side is the frozen K1' trunk (on the fly: no cache, the D4 augmentation
    # synchronised by the loader) and a trainable head. D2 only:
    #   L = CFM_D2 + lambda_replay CFM_D1 + lambda_clip CLIP_D2
    # lambda_clip = 0: B-FT, the control (same data, updates and heads, no contrastive gradient). At inference nothing
    # changes: Rubin blend -> backbone -> CFM -> 32-D latent -> K2. Validation also reports the retrieval accuracy
    # with the VIS view reduced to the central only (neighbours masked) and to the companion only (central masked):
    # which of the two the contrastive match relies on.
    main_term = "cfm"
    aux_terms = ("clip",)

    def __init__(self, k1_encoder, student, k1d_embed, heads, stats, lambda_replay=1.0, lambda_clip=0.0,
                 fn_radius_px=30.0, seed=0, **kw):
        super().__init__(**kw)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.vis_trunk = k1d_embed
        self.vis_trunk.trainable = False
        self.student, self.heads = student, heads
        self.lambda_replay, self.lambda_clip = float(lambda_replay), float(lambda_clip)
        self.fn_radius_px = float(fn_radius_px)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1", "clip", "clip_acc", "clip_scale", "clip_acc_central",
                             "clip_acc_companion"])

    @property
    def lambdas(self):
        return dict(clip=self.lambda_clip)

    def set_lambdas(self, lam):
        self.lambda_clip = float(lam["clip"])

    def grad_groups(self):
        return dict(backbone=self.student.context.trainable_variables,
                    field=self.student.field.trainable_variables, clip=self.heads.trainable_variables)

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            # B's teacher input: the masked central (e_in_c when the loader also gives the scene as e_in)
            t_in = x.get(p + "e_in_c", x[p + "e_in"])
            mu, lv = self.teacher(t_in, training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            f, h = self.student.context.features(x[p + side + "_in"], cond=x.get(p + side + "_psf"),
                                                 training=training)
            out[f"h_{name}"] = h
            _cfm_targets(out, name, x, p, training, self.student.stats, self.seed_gen, mu, lv)
            if name == "d2" and p + "e_in_c" in x:
                out["z_r"], out["z_e"] = self.heads(f, ops.stop_gradient(self.vis_trunk.trunk(x[p + "e_in"])))
                for v, key in (("central", "e_in_conly"), ("companion", "e_in_ronly")):
                    if p + key in x:
                        out[f"z_e_{v}"] = self.heads.vis(ops.stop_gradient(self.vis_trunk.trunk(x[p + key])))
        return out

    def _valid(self, x, p):
        g = x.get(p + "clip_grp")
        return None if g is None else clip_valid_pairs(g, ops.cast(x[p + "clip_xy"], "float32"), self.fn_radius_px)

    def terms(self, x, out):
        t = {}
        p2 = ""
        for name, p, side in halves(x):
            t[f"cfm_{name}"] = _cfm_loss(self.student.field, out, name, self.seed_gen)
            if name == "d2":
                p2 = p
        clip = 0.0
        if "z_r" in out:
            valid = self._valid(x, p2)
            clip, t["clip_acc"] = clip_loss(out["z_r"], out["z_e"], self.heads.scale(), valid)
            t["clip"] = clip
            t["clip_scale"] = self.heads.scale()
            for v in ("central", "companion"):
                if f"z_e_{v}" in out:
                    t[f"clip_acc_{v}"] = clip_loss(out["z_r"], out[f"z_e_{v}"], self.heads.scale(), valid)[1]
        g = dict(cfm=t["cfm_d2"] + self.lambda_replay * t.get("cfm_d1", 0.0), clip=clip)
        return t, g

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out)
        t["total_loss"] = g["cfm"] + self.lambda_clip * g["clip"]
        return t


class CentralClipHeads(keras.Model):
    # B-Attention-CLIP (2026-12-03, Anna): the projections of the contrastive objective centred on the central.
    #   Rubin  the central representation c of the attention (128) -> Dense 256, PReLU, Dense proj
    #   VIS    the frozen K1' trunk's map of an individual recentred view (63 x 63 VIS px -> 8 x 8 x 128) ->
    #          Conv 3x3 stride 2 128 -> 64, PReLU, Conv 3x3 64 -> 32, PReLU, flatten 512, Dense 256, PReLU, Dense proj
    # both on the unit sphere; the learnt inverse temperature as ClipHeads (1 / 0.07, capped at 100).
    def __init__(self, proj=128, temperature=0.07, **kw):
        super().__init__(**kw)
        L = keras.layers
        self.r = [L.Dense(256), L.PReLU(), L.Dense(int(proj))]
        self.e = [L.Conv2D(64, 3, strides=2, padding="same"), L.PReLU(shared_axes=[1, 2]),
                  L.Conv2D(32, 3, padding="same"), L.PReLU(shared_axes=[1, 2]), L.Flatten(), L.Dense(256), L.PReLU(),
                  L.Dense(int(proj))]
        self.log_scale = self.add_weight(shape=(), initializer=keras.initializers.Constant(np.log(1.0 / temperature)),
                                         name="log_scale")

    rubin = lambda self, c: ClipHeads._run(self.r, c)  # noqa: E731
    vis = lambda self, f: ClipHeads._run(self.e, f)  # noqa: E731

    def scale(self):
        return ops.exp(ops.minimum(self.log_scale, np.log(100.0)))

    def call(self, c, f_e):
        return self.rubin(c), self.vis(f_e)


def central_clip_loss(z_r, z_c, z_o, scale, valid=None, own_ok=None):
    # InfoNCE of the Rubin anchor of each blend i (its central representation) over the VIS candidates: the central
    # views of every blend of the batch (positive: its own; the other scenes' centrals are negatives, except the false
    # negatives of valid: overlapping cutouts, e.g. the same pair seen from its other member) and its OWN companion
    # view (the hard negative; left out where own_ok is 0: no companion segment). -> (loss, top-1 accuracy, pair
    # accuracy: sim(anchor, own central) > sim(anchor, own companion) over own_ok, mean margin of that pair)
    lc = scale * ops.matmul(z_r, ops.transpose(z_c))                      # (B, B)
    if valid is not None:
        lc = ops.where(valid, lc, -1e9)
    so, sc = ops.sum(z_r * z_o, axis=-1), ops.sum(z_r * z_c, axis=-1)     # own companion / own central similarity
    ok = ops.ones_like(so) if own_ok is None else ops.cast(own_ok, so.dtype)
    lo = ops.where(ok > 0, scale * so, -1e9)[:, None]
    logits = ops.concatenate([lc, lo], axis=-1)
    n = ops.shape(lc)[0]
    lab = ops.arange(n)
    loss = -ops.mean(ops.take_along_axis(ops.log_softmax(logits, axis=-1), lab[:, None], axis=-1))
    acc = ops.mean(ops.cast(ops.equal(ops.argmax(logits, axis=-1), lab), "float32"))
    nk = ops.maximum(ops.sum(ok), 1.0)
    pair = ops.sum(ok * ops.cast(sc > so, "float32")) / nk
    margin = ops.sum(ok * (sc - so)) / nk
    return loss, acc, pair, margin


class RunBAttnModel(Tracked):
    # B-Attention / B-Attention-CLIP (2026-12-03, Anna): B fine-tuned from its best checkpoint with the residual
    # central attention (AttnCFMStudent), B's objective and targets unchanged (frozen K1 on the masked central, D2 and
    # the D1 replay), plus, for B-Attention-CLIP, lambda_cclip x an intra-scene contrastive term: anchor = the
    # attention's central representation c of the Rubin blend (it also feeds the CFM through the residual);
    # candidates = the VIS central view of the same scene (positive), the VIS companion view of the same scene (hard
    # negative) and the central views of the other scenes of the batch. The VIS views are individual, recentred on
    # their own source, 63 x 63 px, the other source replaced by sky, the same preprocessing and an all-ones validity
    # channel (no mask geometry), read by the frozen K1' trunk and a trainable head (CentralClipHeads). D2 only.
    #   L = CFM_D2 + lambda_replay CFM_D1 + lambda_cclip CCLIP_D2
    # lambda_cclip = 0: B-Attention (the attention's architectural contribution alone; the contrastive metrics are
    # still measured at validation, as a control). At inference: Rubin blend -> backbone + attention -> CFM -> K2;
    # nothing from Euclid. Trackers of the attention: entropy (over log 64), mass on the 4 central tokens, and the
    # residual's size |delta| / |embedding|.
    main_term = "cfm"
    aux_terms = ("cclip",)

    # active: the contrastive term is computed in training (lambda_cclip null, to be calibrated, or non-zero); at
    # lambda_cclip = 0 (B-Attention) only the validation measures it.
    def __init__(self, k1_encoder, student, k1d_embed, heads, stats, lambda_replay=1.0, lambda_cclip=0.0,
                 fn_radius_px=30.0, seed=0, active=True, **kw):
        super().__init__(**kw)
        self.active = bool(active)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.vis_trunk = k1d_embed
        self.vis_trunk.trainable = False
        self.student, self.heads = student, heads
        self.lambda_replay, self.lambda_cclip = float(lambda_replay), float(lambda_cclip)
        self.fn_radius_px = float(fn_radius_px)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1", "cclip", "cclip_acc", "cclip_pair_acc",
                             "cclip_margin", "cclip_scale", "cclip_own_ok", "attn_entropy", "attn_center",
                             "attn_res_ratio"])

    @property
    def lambdas(self):
        return dict(cclip=self.lambda_cclip)

    def set_lambdas(self, lam):
        self.lambda_cclip = float(lam["cclip"])

    def grad_groups(self):
        return dict(backbone=self.student.context.trainable_variables, attn=self.student.attn.trainable_variables,
                    field=self.student.field.trainable_variables, cclip=self.heads.trainable_variables)

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            t_in = x.get(p + "e_in_c", x[p + "e_in"])
            mu, lv = self.teacher(t_in, training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            h, c, a, base, delta = self.student.embed(x[p + side + "_in"], cond=x.get(p + side + "_psf"),
                                                      training=training)
            out[f"h_{name}"] = h
            _cfm_targets(out, name, x, p, training, self.student.stats, self.seed_gen, mu, lv)
            if name == "d2":
                out["attn"], out["attn_base"], out["attn_delta"] = a, base, delta
                use = (not training) or self.active
                if use and p + "e_view_c" in x:
                    out["z_r"] = self.heads.rubin(c)
                    out["z_c"] = self.heads.vis(ops.stop_gradient(self.vis_trunk.trunk(x[p + "e_view_c"])))
                    out["z_o"] = self.heads.vis(ops.stop_gradient(self.vis_trunk.trunk(x[p + "e_view_r"])))
        return out

    def terms(self, x, out):
        t = {}
        p2 = ""
        for name, p, side in halves(x):
            t[f"cfm_{name}"] = _cfm_loss(self.student.field, out, name, self.seed_gen)
            if name == "d2":
                p2 = p
        cc = 0.0
        if "z_r" in out:
            g = x.get(p2 + "clip_grp")
            valid = None if g is None else clip_valid_pairs(g, ops.cast(x[p2 + "clip_xy"], "float32"),
                                                            self.fn_radius_px)
            own = x.get(p2 + "view_ok")
            cc, t["cclip_acc"], t["cclip_pair_acc"], t["cclip_margin"] = central_clip_loss(
                out["z_r"], out["z_c"], out["z_o"], self.heads.scale(), valid, own)
            t["cclip"], t["cclip_scale"] = cc, self.heads.scale()
            t["cclip_own_ok"] = ops.mean(ops.cast(own, "float32")) if own is not None else ops.ones(())
        if "attn" in out:
            a = out["attn"]
            n_tok = ops.shape(a)[-1]
            t["attn_entropy"] = ops.mean(-ops.sum(a * ops.log(a + 1e-12), axis=-1)) / ops.log(
                ops.cast(n_tok, "float32"))
            side_ = int(round(float(np.sqrt(int(a.shape[-1])))))
            cen = [r * side_ + col for r in (side_ // 2 - 1, side_ // 2) for col in (side_ // 2 - 1, side_ // 2)]
            t["attn_center"] = ops.mean(ops.sum(ops.take(a, cen, axis=-1), axis=-1))
            nb = ops.sqrt(ops.sum(out["attn_base"] ** 2, axis=-1) + 1e-12)
            nd = ops.sqrt(ops.sum(out["attn_delta"] ** 2, axis=-1))
            t["attn_res_ratio"] = ops.mean(nd / nb)
        g_ = dict(cfm=t["cfm_d2"] + self.lambda_replay * t.get("cfm_d1", 0.0), cclip=cc)
        return t, g_

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out)
        t["total_loss"] = g["cfm"] + self.lambda_cclip * g["cclip"]
        return t


class RunBShapeModel(Tracked):
    # B-Jacobienne / B-Hermite (2026-12-03, Anna): Run B fine-tuned from its best checkpoint with B's CFM loss and
    # targets unchanged (frozen K1 on the masked central, D2 and the D1 replay) plus a shape term built on the
    # one-step latent prediction of the CFM example, z1_hat = z_t + (1 - t) v(z_t, t, h) (the path z_t = (1 - t) z0 +
    # t z1, z1 the teacher draw of that same example), and on the PSF-corrected ellipticity e(z) of the frozen K2
    # Rubin i decoding (shape_proxy.ellipticity, catalogue Gaussian PSF of the i band):
    #   jac   || J_e(z1_hat_B0) (z1_hat - z1) ||^2, the Jacobian taken at the one-step prediction of B frozen (its
    #         starting weights) on the same z_t, t: the local change of (e1, e2) that the latent error induces;
    #   herm  the energy int_0^1 |p'(s)|^2 ds of the cubic Hermite interpolant between e(z1_hat) and e(z1) with the
    #         slopes J_e(.) (z1 - z1_hat) at both ends (exact 3-point Gauss-Legendre); the gradient flows into
    #         z1_hat (the teacher end is a constant).
    # L = CFM_D2 + lambda_replay CFM_D1 + lambda_shape (S_D2 + lambda_replay S_D1). Validation: B's fixed triplets for
    # the CFM terms, the first triplet of each example for the shape term. JAX only (jax.jvp).
    main_term = "cfm"
    aux_terms = ("shape",)

    def __init__(self, kind, k1_encoder, student, frozen_student, dec_r, scale_r, stats, psf_stats, band_index,
                 pixel_scale, lambda_replay=1.0, lambda_shape=0.0, seed=0, min_resolution=0.0, **kw):
        super().__init__(**kw)
        if kind not in ("jac", "herm"):
            raise ValueError(f"shape term {kind!r}: jac or herm")
        self.kind = kind
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.student = student
        self.frozen = frozen_student
        if self.frozen is not None:
            self.frozen.trainable = False
        self.dec_r = dec_r
        self.dec_r.trainable = False
        self.scale_r = _t(scale_r)
        self.stats = stats
        self.z_mean, self.z_std = _t(stats["mean"]), _t(stats["std"])
        self.psf_stats, self.band, self.pixel_scale = psf_stats, int(band_index), float(pixel_scale)
        self.lambda_replay, self.lambda_shape = float(lambda_replay), float(lambda_shape)
        # min_resolution > 0: the shape term ignores the examples whose reference image (frozen B's prediction for
        # jac, the teacher for herm) has a proxy resolution R = 1 - T_psf / T_obs below it (unresolved: the
        # PSF-corrected ellipticity is a ratio of small numbers there, shape_proxy_check reports its derivatives)
        self.min_resolution = float(min_resolution)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1", "shape_d2", "shape_d1", "de_onestep_d2",
                             "shape_kept_d2"])

    @property
    def lambdas(self):
        return dict(shape=self.lambda_shape)

    def set_lambdas(self, lam):
        self.lambda_shape = float(lam["shape"])

    def grad_groups(self):
        return dict(backbone=self.student.context.trainable_variables,
                    field=self.student.field.trainable_variables)

    def e_of(self, z_raw, cond):
        # PSF-corrected (e1, e2) of the K2 Rubin i decoding of raw latents (B, d)
        from . import shape_proxy as sp
        img = (self.dec_r(z_raw, cond=cond) * self.scale_r)[..., self.band]
        P = sp.psf_cov_from_cond(cond, self.psf_stats, self.band, self.pixel_scale)
        return sp.ellipticity(img, P)

    def keep_of(self, z_raw, cond):
        # 1 for the examples the shape term uses, 0 for the unresolved ones (min_resolution), no gradient
        from . import shape_proxy as sp
        if self.min_resolution <= 0:
            return ops.ones((ops.shape(z_raw)[0],))
        img = (self.dec_r(z_raw, cond=cond) * self.scale_r)[..., self.band]
        P = sp.psf_cov_from_cond(cond, self.psf_stats, self.band, self.pixel_scale)
        return ops.stop_gradient(ops.cast(sp.resolution(img, P) >= self.min_resolution, "float32"))

    def _jvp(self, z_raw, dz, cond):
        import jax
        return jax.jvp(lambda z: self.e_of(z, cond), (z_raw,), (dz,))[1]

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            mu, lv = self.teacher(x[p + "e_in"], training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            xin, c = x[p + side + "_in"], x.get(p + side + "_psf")
            h = self.student(xin, cond=c, training=training)
            eps = None if training else x.get(p + "cfm_eps")
            if eps is not None:
                # validation: B's fixed triplets for the CFM term, the first one for the shape term
                z1s = cfm.standardise(draws_diag(mu, lv, eps), self.stats)
                out[f"cfm_{name}"] = cfm.fixed_loss(self.student.field, z1s, h, x[p + "cfm_u"], x[p + "cfm_z0"])
                M = z1s.shape[1]
                z1 = z1s[:, 0]
                t = (x[p + "cfm_u"][:, :1]) / float(M)
                z0 = x[p + "cfm_z0"][:, 0]
            else:
                z1 = cfm.standardise(sample_diag(mu, lv, self.seed_gen), self.stats)
                z0 = keras.random.normal(ops.shape(z1), seed=self.seed_gen)
                t = keras.random.uniform((ops.shape(z1)[0], 1), seed=self.seed_gen)
            zt = (1.0 - t) * z0 + t * z1
            v = self.student.field(zt, t, h)
            if eps is None:
                out[f"cfm_{name}"] = ops.mean(ops.square(v - (z1 - z0)))
            zhat = zt + (1.0 - t) * v
            zhat_raw = zhat * self.z_std + self.z_mean
            z1_raw = ops.stop_gradient(z1 * self.z_std + self.z_mean)
            if self.kind == "jac":
                hf = self.frozen.context(xin, cond=c, training=False)
                zf = ops.stop_gradient(zt + (1.0 - t) * self.frozen.field(zt, t, hf))
                zf_raw = zf * self.z_std + self.z_mean
                de = self._jvp(zf_raw, zhat_raw - z1_raw, c)
                keep = self.keep_of(zf_raw, c)
                out[f"shape_{name}"] = ops.mean(keep * ops.sum(de * de, axis=-1))
            else:
                from .shape_proxy import hermite_energy
                f0, f1 = self.e_of(zhat_raw, c), ops.stop_gradient(self.e_of(z1_raw, c))
                dz = z1_raw - zhat_raw
                m0, m1 = self._jvp(zhat_raw, dz, c), self._jvp(z1_raw, dz, c)
                keep = self.keep_of(z1_raw, c)
                out[f"shape_{name}"] = ops.mean(keep * hermite_energy(f0, f1, m0, m1))
                if name == "d2":
                    out["de_onestep_d2"] = ops.sqrt(ops.mean(ops.sum((f0 - f1) ** 2, axis=-1)))
            if name == "d2":
                out["shape_kept_d2"] = ops.mean(keep)
        return out

    def terms(self, x, out):
        t = {k: out[k] for k in out if k.startswith(("cfm_", "shape_", "de_"))}
        g = dict(cfm=t["cfm_d2"] + self.lambda_replay * t.get("cfm_d1", 0.0),
                 shape=t["shape_d2"] + self.lambda_replay * t.get("shape_d1", 0.0))
        return t, g

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out)
        t["total_loss"] = g["cfm"] + self.lambda_shape * g["shape"]
        return t


class RunBESModel(Tracked):
    # B-ES (2026-12-03, Anna): Run B fine-tuned from its best checkpoint with B's CFM loss, targets and D1 replay
    # unchanged, plus a morphological energy score of real flow samples against the observed VIS shape:
    #   for the first es_blends D2 blends of the batch, n_draws samples z ~ the CFM flow from noise (cfm.integrate,
    #   es_steps fixed steps of es_method, differentiable: the gradient goes through the solver into the field and the
    #   Rubin backbone, h computed once per blend), de-standardised, decoded by the frozen K1 VIS decoder; when
    #   es_add_noise, the VIS noise of the observed target (1 / sqrt(its ivar), reparameterised) is added, so that
    #   the draws and the observation are the same kind of measurement (the ES does not then ask the draws to spread
    #   to cover the VIS measurement noise); raw (no PSF correction) masked weighted moments of both
    #   (shape_proxy.raw_ellipticity, the observed target's validity mask for both, the neighbours out);
    #   ES = unbiased multivariate energy score of the (e1, e2) draws for the observed (e1, e2).
    # Blends whose central is mostly masked (masked Gaussian-weight fraction > es_max_masked), too faint in the
    # moments' aperture (S/N < es_min_snr, shape_proxy.aperture_snr: there the noisy weighted flux nears zero and the
    # raw moments, ratios, diverge: job 1165544), with observed moments not finite / not positive or |e_obs| >= 1, or
    # with a draw whose weighted flux or trace is not positive, are left out of the ES; the draws' (e1, e2) are brought
    # back into the unit disk (shape_proxy.unit_disk).
    # L = CFM_D2 + lambda_replay CFM_D1 + lambda_es ES_D2. K1 / K2 frozen.
    main_term = "cfm"
    aux_terms = ("es",)

    def __init__(self, k1_encoder, student, dec_e, scale_e, stats, n_draws=4, es_steps=4, es_method="heun",
                 es_blends=128, es_add_noise=True, es_max_masked=0.5, sigma_w=6.0, lambda_replay=1.0, lambda_es=0.0,
                 seed=0, es_min_snr=20.0, **kw):
        super().__init__(**kw)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.student = student
        self.dec_e = dec_e
        self.dec_e.trainable = False
        self.scale_e = _t(scale_e)
        self.stats = stats
        self.z_mean, self.z_std = _t(stats["mean"]), _t(stats["std"])
        self.n_draws, self.es_steps, self.es_method = int(n_draws), int(es_steps), str(es_method)
        self.es_blends, self.es_add_noise = int(es_blends), bool(es_add_noise)
        self.es_max_masked, self.sigma_w = float(es_max_masked), float(sigma_w)
        self.es_min_snr = float(es_min_snr)
        self.lambda_replay, self.lambda_es = float(lambda_replay), float(lambda_es)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1", "es", "es_kept", "es_spread", "es_dist_obs",
                             "es_draw_out_of_disk"])

    @property
    def lambdas(self):
        return dict(es=self.lambda_es)

    def set_lambdas(self, lam):
        self.lambda_es = float(lam["es"])

    def grad_groups(self):
        return dict(backbone=self.student.context.trainable_variables,
                    field=self.student.field.trainable_variables)

    def flow_draws(self, h, n_draws, n_steps, method, z0=None):
        # (B, c) -> standardised samples (B, n, d) of the flow from noise, differentiable
        B = ops.shape(h)[0]
        d = self.student.field.d
        if z0 is None:
            z0 = keras.random.normal((B * n_draws, d), seed=self.seed_gen)
        hh = ops.reshape(ops.repeat(h[:, None, :], n_draws, axis=1), (B * n_draws, ops.shape(h)[-1]))
        z = cfm.integrate(self.student.field, z0, hh, n_steps, method)
        return ops.reshape(z, (B, n_draws, d))

    def vis_images(self, z_std):
        # standardised latents (N, d) -> K1 VIS decodings (N, n, n), physical units
        return (self.dec_e(z_std * self.z_std + self.z_mean) * self.scale_e)[..., 0]

    def es_inputs(self, x, p):
        # observed target, its weights and the mask of the first es_blends D2 examples
        k = self.es_blends
        flux, w = x[p + "e_flux"][:k, ..., 0], x[p + "e_w"][:k, ..., 0]
        return flux, w, ops.cast(w > 0, "float32")

    def es_term(self, h, flux, w, mask):
        from . import shape_proxy as sp
        B, m = ops.shape(h)[0], self.n_draws
        z = self.flow_draws(h, m, self.es_steps, self.es_method)                     # (B, m, d)
        img = self.vis_images(ops.reshape(z, (B * m, -1)))
        n = img.shape[-1]
        img = ops.reshape(img, (B, m, n, n))
        if self.es_add_noise:
            sig = ops.where(w > 0, 1.0 / ops.sqrt(ops.maximum(w, 1e-30)), 0.0)
            img = img + keras.random.normal(ops.shape(img), seed=self.seed_gen) * sig[:, None]
        mrep = ops.reshape(ops.repeat(mask[:, None], m, axis=1), (B * m, n, n))
        _, q_d, f_d = sp.masked_moments(ops.reshape(img, (B * m, n, n)), mrep, self.sigma_w)
        tr_d = q_d[..., 0, 0] + q_d[..., 1, 1]
        trs = ops.where(tr_d > 1e-6, tr_d, 1e-6)
        e_raw = ops.stack([(q_d[..., 0, 0] - q_d[..., 1, 1]) / trs, 2.0 * q_d[..., 0, 1] / trs], -1)
        draw_ok = ops.reshape((f_d > 0) & (tr_d > 0) & ops.all(ops.isfinite(e_raw), axis=-1), (B, m))
        out_disk = ops.mean(ops.cast(ops.sqrt(ops.sum(ops.where(ops.isfinite(e_raw), e_raw, 0.0) ** 2, -1)) > 1.0,
                                     "float32"))
        e_pred = ops.reshape(sp.unit_disk(ops.where(ops.isfinite(e_raw), e_raw, 0.0)), (B, m, 2))
        e_obs, tr_obs = sp.raw_ellipticity(flux, mask, self.sigma_w)
        e_obs = ops.stop_gradient(e_obs)
        frac = sp.masked_weight_fraction(mask, self.sigma_w)
        snr = sp.aperture_snr(flux, w, self.sigma_w)
        e_ok = ops.all(ops.isfinite(e_obs), axis=-1)
        e_obs = ops.where(ops.isfinite(e_obs), e_obs, 0.0)
        keep = ops.stop_gradient(ops.cast((frac <= self.es_max_masked) & (tr_obs > 0) & e_ok
                                          & (ops.sqrt(ops.sum(e_obs ** 2, -1)) < 1.0) & (snr >= self.es_min_snr)
                                          & ops.all(draw_ok, axis=-1), "float32"))
        es = sp.energy_score(e_pred, e_obs)
        dist = ops.mean(ops.sqrt(ops.sum((e_pred - e_obs[:, None]) ** 2, -1) + 1e-12), 1)
        nk = ops.maximum(ops.sum(keep), 1.0)
        return dict(es=ops.sum(keep * es) / nk, es_kept=ops.mean(keep), es_dist_obs=ops.sum(keep * dist) / nk,
                    es_spread=ops.sum(keep * (dist - es)) / nk, es_draw_out_of_disk=out_disk)

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            mu, lv = self.teacher(x[p + "e_in"], training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            h = self.student(x[p + side + "_in"], cond=x.get(p + side + "_psf"), training=training)
            out[f"h_{name}"] = h
            _cfm_targets(out, name, x, p, training, self.student.stats, self.seed_gen, mu, lv)
            if name == "d2":
                flux, w, mask = self.es_inputs(x, p)
                out.update(self.es_term(h[:self.es_blends], flux, w, mask))
        return out

    def terms(self, x, out):
        t = {}
        for name, p, side in halves(x):
            t[f"cfm_{name}"] = _cfm_loss(self.student.field, out, name, self.seed_gen)
        for k in ("es", "es_kept", "es_spread", "es_dist_obs", "es_draw_out_of_disk"):
            t[k] = out[k]
        g = dict(cfm=t["cfm_d2"] + self.lambda_replay * t.get("cfm_d1", 0.0), es=t["es"])
        return t, g

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out)
        t["total_loss"] = g["cfm"] + self.lambda_es * g["es"]
        return t


class ShapeHead(keras.Model):
    # B3's frozen parameter decoder MLP1: K1 latent (raw units) + PSF features -> (e1, e2); MLP 256 -> 128 -> 2 (SiLU)
    # on inputs standardised with its own training statistics (xm, xs), outputs in units of (ym, ys): the statistics
    # are weights of the model, so that the convention travels with it (train.b3_shape_head fits it).
    def __init__(self, d_in, **kw):
        super().__init__(**kw)
        self.net = keras.Sequential([keras.layers.Dense(256, activation="silu"), keras.layers.Dense(128, activation="silu"),
                                     keras.layers.Dense(2)], name="net")
        self.xm = self.add_weight(shape=(int(d_in),), initializer="zeros", trainable=False, name="xm")
        self.xs = self.add_weight(shape=(int(d_in),), initializer="ones", trainable=False, name="xs")
        self.ym = self.add_weight(shape=(2,), initializer="zeros", trainable=False, name="ym")
        self.ys = self.add_weight(shape=(2,), initializer="ones", trainable=False, name="ys")

    def call(self, z, cond=None):
        x = z if cond is None else ops.concatenate([z, cond], -1)
        return self.net((x - self.xm) / self.xs) * self.ys + self.ym


class RunB3Model(Tracked):
    # B3 (2026-12-01, Anna): as B2, with an auxiliary ellipticity supervision instead of the image reconstructions:
    # the auxiliary Dense(d) head on the PSF-conditioned embedding predicts a standardised latent, turned into B's
    # raw latent units and read by the frozen MLP1 (ShapeHead, fitted on K1's posterior draws -> VIS shape) with the
    # PSF features:
    #   L = CFM_D2 + lambda_replay CFM_D1 + lambda_s (MSE_e,D2 + MSE_e,D1)
    # MSE over the valid VIS shape targets only (x["e_shape"], data.shape_targets_of; D4-transformed with the images).
    # Gradients into the head and the backbone, never through the ODE; no latent MSE.
    aux_terms = ("shape",)

    def __init__(self, k1_encoder, student, aux, shape_head, stats, lambda_replay=1.0, lambda_s=0.0, seed=0, **kw):
        super().__init__(**kw)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.student, self.aux, self.shape_head = student, aux, shape_head
        self.shape_head.trainable = False
        self.z_mean, self.z_std = _t(stats["mean"]), _t(stats["std"])
        self.lambda_replay, self.lambda_s = float(lambda_replay), float(lambda_s)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1", "mse_e_d2", "mse_e_d1", "n_valid_e_d2", "n_valid_e_d1"])

    @property
    def lambdas(self):
        return dict(shape=self.lambda_s)

    def set_lambdas(self, lam):
        self.lambda_s = float(lam["shape"])

    def grad_groups(self):
        return dict(backbone=self.student.context.trainable_variables,
                    field=self.student.field.trainable_variables, aux=self.aux.trainable_variables)

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            mu, lv = self.teacher(x[p + "e_in"], training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            c = x.get(p + side + "_psf")
            h = self.student(x[p + side + "_in"], cond=c, training=training)
            out[f"h_{name}"] = h
            _cfm_targets(out, name, x, p, training, self.student.stats, self.seed_gen, mu, lv)
            z = self.aux(h) * self.z_std + self.z_mean
            out[f"e_{name}"] = self.shape_head(z, cond=c)
        return out

    def terms(self, x, out):
        t = {}
        for name, p, side in halves(x):
            t[f"cfm_{name}"] = _cfm_loss(self.student.field, out, name, self.seed_gen)
            y = x[p + "e_shape"]
            ok = ops.cast(ops.all(ops.isfinite(y), axis=-1), "float32")
            d = ops.where(ops.isfinite(y), out[f"e_{name}"] - ops.nan_to_num(y), 0.0)
            n = ops.maximum(ops.sum(ok), 1.0)
            t[f"mse_e_{name}"] = ops.sum(ops.sum(d * d, axis=-1) * ok) / n
            t[f"n_valid_e_{name}"] = ops.sum(ok)
        g = dict(cfm=t["cfm_d2"] + self.lambda_replay * t.get("cfm_d1", 0.0),
                 shape=t["mse_e_d2"] + t.get("mse_e_d1", 0.0))
        return t, g

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out)
        t["total_loss"] = g["cfm"] + self.lambda_s * g["shape"]
        return t


class RunA2Model(Tracked):
    # A2 (2026-12-01, Anna): Run A resumed from its best checkpoint (flat8 CNN, Dense 128 embedding, PSF, MC dropout
    # 0.1, Dense 32 head: all trainable) with energy scores in image space on its own probabilistic draws, decoded by
    # the frozen K1 VIS and K2 Rubin decoders after de-standardisation (no auxiliary deterministic branch):
    #   L = ES_latent,D2 + lambda_replay ES_latent,D1 + lambda_e (ES_VIS,D2 + ES_VIS,D1) + lambda_r ES_Rubin,D1
    # ES_latent: Run A's own (energy_score of the dropout draws against one K1 posterior draw, standardised latent).
    # ES_VIS / ES_Rubin: likelihood.pixel_energy_score of the first `pixel_draws` of the same draws (8 in training: all
    # of them; validation reuses the first 8 of A's 32 fixed masks) against the VIS observation of the central (D2: the
    # masked central, D1: the isolated galaxy) and the isolated Rubin stamp (D1 only), with their validity weights; the
    # predictive is the decoded signal convolved with the known noise (analytic expectation). Gradients through the
    # frozen decoders into the head and the backbone. lambda_e, lambda_r: from the backbone gradient norms
    # (train.aux_init, as B2), then fixed. remat: recompute the decoders' activations in the backward pass (memory).
    aux_terms = ("vis", "rubin")
    main_term = "es"

    def __init__(self, k1_encoder, student, dec_e, dec_r, scale_e, scale_r, stats, draws=8, pixel_draws=8,
                 lambda_replay=1.0, lambda_e=0.0, lambda_r=0.0, seed=0, noise="analytic", remat=False, **kw):
        super().__init__(**kw)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.student = student
        self.dec_e, self.dec_r = dec_e, dec_r
        self.dec_e.trainable = False
        self.dec_r.trainable = False
        self.scale_e, self.scale_r = _t(scale_e), _t(scale_r)
        self.stats = stats
        self.z_mean, self.z_std = _t(stats["mean"]), _t(stats["std"])
        self.n_draws, self.pixel_draws = int(draws), int(pixel_draws)
        self.lambda_replay, self.lambda_e, self.lambda_r = float(lambda_replay), float(lambda_e), float(lambda_r)
        self.noise, self.remat = str(noise), bool(remat)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "es_d2", "err_d2", "spread_d2", "es_d1", "err_d1", "spread_d1",
                             "es_vis_d2", "es_vis_d1", "es_rubin_d1", "chi2_vis_d2", "chi2_vis_d1", "chi2_rubin_d1",
                             "spread_vis_d2", "spread_vis_d1", "spread_rubin_d1"])

    @property
    def lambdas(self):
        return dict(vis=self.lambda_e, rubin=self.lambda_r)

    def set_lambdas(self, lam):
        self.lambda_e, self.lambda_r = float(lam["vis"]), float(lam["rubin"])

    def backbone(self):
        return self.student.embed

    def grad_groups(self):
        return dict(backbone=self.student.embed.trainable_variables, head=self.student.out.trainable_variables)

    def _decode(self, dec, z, cond=None):
        # z (B, M, d) standardised -> (B, M, n, n, C) physical units (the scale applied by the caller)
        B, M = ops.shape(z)[0], int(z.shape[1])
        zr = ops.reshape(z * self.z_std + self.z_mean, (-1, int(z.shape[-1])))
        if cond is not None:
            cond = ops.reshape(ops.repeat(ops.cast(cond, zr.dtype)[:, None, :], M, axis=1), (-1, int(cond.shape[-1])))
        f = (lambda a, c: dec(a, cond=c)) if cond is not None else (lambda a, c: dec(a))
        img = keras.remat(f)(zr, cond) if self.remat else f(zr, cond)
        return ops.reshape(img, (B, M) + tuple(int(v) for v in img.shape[1:]))

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            mu, lv = self.teacher(x[p + "e_in"], training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            y = draw_diag(mu, lv, x.get(p + "eps_t"), self.seed_gen, training)
            u = None if training else x.get(p + "a_masks")
            if u is None:
                u = keras.random.uniform((ops.shape(mu)[0], self.n_draws, self.student.embed_dim), seed=self.seed_gen)
            xin, c = x[p + side + "_in"], x.get(p + side + "_psf")
            if not self.student.built:
                self.student(xin, cond=c)
            z = self.student.draws(xin, c, u, training=training)
            out[f"z_{name}"] = z
            out[f"y_{name}"] = cfm.standardise(y, self.stats)
            zp = z[:, :self.pixel_draws]
            out[f"img_e_{name}"] = self._decode(self.dec_e, zp) * self.scale_e
            if name == "d1":
                out["img_r_d1"] = self._decode(self.dec_r, zp, c) * self.scale_r
        return out

    def terms(self, x, out):
        t = {}
        for name, p, side in halves(x):
            es, err, spread = energy_score(out[f"z_{name}"], out[f"y_{name}"])
            t[f"es_{name}"], t[f"err_{name}"], t[f"spread_{name}"] = ops.mean(es), ops.mean(err), ops.mean(spread)
            pe = pixel_energy_score(out[f"img_e_{name}"], x[p + "e_flux"], x[p + "e_w"], self.noise, self.seed_gen)
            t[f"es_vis_{name}"], t[f"chi2_vis_{name}"], t[f"spread_vis_{name}"] = (ops.mean(v) for v in pe[:3])
            if name == "d1":
                pr = pixel_energy_score(out["img_r_d1"], x[p + "r_flux"], x[p + "r_w"], self.noise, self.seed_gen)
                t["es_rubin_d1"], t["chi2_rubin_d1"], t["spread_rubin_d1"] = (ops.mean(v) for v in pr[:3])
        g = dict(es=t["es_d2"] + self.lambda_replay * t.get("es_d1", 0.0),
                 vis=t["es_vis_d2"] + t.get("es_vis_d1", 0.0), rubin=t.get("es_rubin_d1", 0.0))
        return t, g

    def loss_terms(self, x, out, training=False):
        t, g = self.terms(x, out)
        t["total_loss"] = g["es"] + self.lambda_e * g["vis"] + self.lambda_r * g["rubin"]
        return t


class K12Model(Tracked):
    # Joint fine-tuning of the teacher (2026-11-30, Anna): K1's VIS encoder (trainable) and K2's Rubin decoder
    # (trainable) from their best checkpoints, K1's VIS decoder frozen; one latent draw from q(z | VIS) decoded into
    # both instruments; L = NLL_Rubin + NLL_VIS + beta KL(q(z | VIS) || N(0, I)), beta = 1 without KL warm-up. The
    # encoder still reads the VIS image and its validity only (no Rubin input): a latent made for both instruments.
    # weight_e (2026-11-30, K12_RubinOnly): 0 drops NLL_VIS from the loss (L = NLL_Rubin + KL) and the frozen VIS
    # decoder is not run in training (only in validation, where NLL_VIS is still reported).
    def __init__(self, encoder, dec_e, dec_r, scale_r, scale_e, beta=1.0, seed=0, weight_e=1.0, **kw):
        super().__init__(**kw)
        self.encoder, self.dec_e, self.dec_r = encoder, dec_e, dec_r
        self.weight_e = float(weight_e)
        self.encoder.trainable = True
        self.dec_r.trainable = True
        self.dec_e.trainable = False
        self.scale_r, self.scale_e = _t(scale_r), _t(scale_e)
        self.beta = float(beta)
        self.kl_warmup = 0
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "nll_r", "nll_e", "kl", "chi2_r", "chi2_e", "active_dims"])

    def grad_groups(self):
        # the gradient norms monitored apart (optim.DeblendAdam groups)
        return dict(k1_encoder=self.encoder.trainable_variables, k2_decoder=self.dec_r.trainable_variables)

    def call(self, x, training=False):
        mu, lv = self.encoder(x["e_in"], training=training)
        eps = x.get("eps_z")
        z = draw_diag(mu, lv, eps, self.seed_gen, training) if (training or eps is not None) else mu
        out = dict(mu=mu, log_var=lv, mean_r=self.dec_r(z, cond=x.get("r_psf")) * self.scale_r)
        if self.weight_e > 0 or not training:
            out["mean_e"] = self.dec_e(z) * self.scale_e
        return out

    def loss_terms(self, x, out, training=False):
        nr = ops.mean(gaussian_nll(x["r_flux"], out["mean_r"], x["r_w"]))
        kl = ops.mean(kl_diag_std(out["mu"], out["log_var"]))
        t = dict(nll_r=nr, kl=kl, chi2_r=ops.mean(chi2_per_pixel(x["r_flux"], out["mean_r"], x["r_w"])),
                 active_dims=active_dims(out["mu"]))
        total = nr + self.beta * kl
        if "mean_e" in out:
            ne = ops.mean(gaussian_nll(x["e_flux"], out["mean_e"], x["e_w"]))
            t.update(nll_e=ne, chi2_e=ops.mean(chi2_per_pixel(x["e_flux"], out["mean_e"], x["e_w"])))
            total = total + self.weight_e * ne
        t["total_loss"] = total
        return t


class JointEncoder(keras.Model):
    # (R, E) -> embeddings (the Rubin one with the PSF) -> fusion MLP -> diagonal Gaussian (C1's q_A).
    # res_hidden > 0: a LatentResBlock between the fusion and the head.
    # arch "flat8" (dbl3): Rubin flat8 (flatten 8 192) and Euclid flat15 (flatten 28 800) backbones, each ->
    # Dense(embed) + PReLU (the PSF after the Rubin one: 146 + 128), then the same fusion and head.
    def __init__(self, d=32, embed=128, fusion=(256,), res_hidden=0, arch="conv", **kw):
        super().__init__(**kw)
        self.r_embed = make_embedder(arch, "rubin", int(embed), name="r_embed")
        self.e_embed = make_embedder(arch, "euclid", int(embed), name="e_embed")
        self.fusion = MLP(fusion, fusion[-1], name="fusion")
        self.res = LatentResBlock(int(res_hidden), name="res") if res_hidden else None
        self.head = DiagGaussianHead(d, name="head")

    def call(self, r_in, e_in, cond=None, training=False, off=None):
        # off (B, 2): the Rubin / VIS frame offset (data.frame_offset_raw), appended to the fusion input when given
        # (C1 with deblend.c1.frame_offset)
        parts = [self.r_embed(r_in, cond=cond, training=training), self.e_embed(e_in, training=training)]
        if off is not None:
            parts.append(ops.cast(off, parts[0].dtype))
        h = ops.silu(self.fusion(ops.concatenate(parts, -1)))
        return self.head(h if self.res is None else self.res(h))


class JointVAE(Tracked):
    # frame_offset (2026-11-30, deblend.c1.frame_offset): the two scalars of the Rubin / VIS frame offset (x["e_off"])
    # enter the fusion and condition the VIS decoder; the Rubin decoder, latent, backbones, losses and beta unchanged.
    def __init__(self, n_r, bands_r, n_e, scale_r, scale_e, d=32, embed=128, fusion=(256,), beta=1.0,
                 weight_r=1.0, weight_e=1.0, seed=0, res_hidden=0, arch="conv", frame_offset=False, **kw):
        super().__init__(**kw)
        self.encoder = JointEncoder(d, embed, fusion, res_hidden, arch, name="encoder")
        self.dec_r = ConvDecoder(n_r, bands_r, name="dec_r")
        self.dec_e = ConvDecoder(n_e, 1, name="dec_e")
        self.frame_offset = bool(frame_offset)
        self.scale_r, self.scale_e = _t(scale_r), _t(scale_e)
        self.beta, self.w_r, self.w_e = float(beta), float(weight_r), float(weight_e)
        self.kl_warmup = 0
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "nll_r", "nll_e", "kl", "chi2_r", "chi2_e", "beta_eff", "active_dims"])

    def call(self, x, training=False):
        c = x.get("r_psf")
        off = None
        if self.frame_offset:
            if "e_off" not in x:
                raise ValueError("C1 with frame_offset: the batch has no e_off (D1 metadata without the offset "
                                 "columns?)")
            off = x["e_off"]
        mu, lv = self.encoder(x["r_in"], x["e_in"], cond=c, training=training, off=off)
        eps = x.get("eps_z")
        z = draw_diag(mu, lv, eps, self.seed_gen, training) if (training or eps is not None) else mu
        return dict(mu=mu, log_var=lv, mean_r=self.dec_r(z, cond=c) * self.scale_r,
                    mean_e=self.dec_e(z, cond=off) * self.scale_e)

    def loss_terms(self, x, out, training=False):
        nr = ops.mean(gaussian_nll(x["r_flux"], out["mean_r"], x["r_w"]))
        ne = ops.mean(gaussian_nll(x["e_flux"], out["mean_e"], x["e_w"]))
        kl = ops.mean(kl_diag_std(out["mu"], out["log_var"]))
        beta = self.beta * ramp(self.n_updates, self.kl_warmup) if training else self.beta
        return dict(total_loss=self.w_r * nr + self.w_e * ne + beta * kl, nll_r=nr, nll_e=ne, kl=kl,
                    beta_eff=ops.convert_to_tensor(beta, "float32"),
                    chi2_r=ops.mean(chi2_per_pixel(x["r_flux"], out["mean_r"], x["r_w"])),
                    chi2_e=ops.mean(chi2_per_pixel(x["e_flux"], out["mean_e"], x["e_w"])),
                    active_dims=active_dims(out["mu"]))


class C2Branches(keras.Model):
    # Shared Rubin backbone (with the PSF); student head s(z | X); teacher = Euclid embedder + fusion + head
    # r(z | X, E_c).
    # arch: that of C1 (its embedders are copied in).
    def __init__(self, d=32, embed=128, fusion=(256,), arch="conv", **kw):
        super().__init__(**kw)
        self.r_embed = make_embedder(arch, "rubin", int(embed), name="r_embed")
        self.e_embed = make_embedder(arch, "euclid", int(embed), name="e_embed")
        self.s_head = TriLGaussianHead(d, name="s_head")
        self.fusion = MLP(fusion, fusion[-1], name="fusion")
        self.r_head = TriLGaussianHead(d, name="r_head")

    def student(self, x_in, cond=None, training=False):
        return self.s_head(self.r_embed(x_in, cond=cond, training=training))

    def teacher(self, x_in, e_in, cond=None, training=False, h_r=None):
        # h_r: the shared Rubin embedding (with the PSF) when already computed.
        if h_r is None:
            h_r = self.r_embed(x_in, cond=cond, training=training)
        h = ops.concatenate([h_r, self.e_embed(e_in, training=training)], -1)
        return self.r_head(ops.silu(self.fusion(h)))

    def call(self, x_in, e_in, cond=None, training=False):
        # The shared Rubin backbone runs once for both heads (2026-11-29: it ran twice; same function, same
        # gradients, one backbone pass fewer).
        h_r = self.r_embed(x_in, cond=cond, training=training)
        return self.s_head(h_r), self.teacher(x_in, e_in, cond, training, h_r=h_r)


# lambda_D1 protocol of C2 (deblend.c2.lambda_d1 = auto, 2026-11-28), in training updates: lambda_D1 = 1 for `warm`
# updates; the gradient norms of the two objectives on the shared backbone are measured during the next `measure`
# (train.LambdaD1Protocol); lambda_D1 then moves linearly to the median ratio over `ramp` updates and stays there.
LAMBDA_PROTOCOL = dict(warm=500, measure=200, ramp=200, every=10, batches=2)


class C2Model(Tracked):
    def __init__(self, c1_encoder, c1_dec_e, scale_e, d=32, embed=128, fusion=(256,), lambda_d1=1.0, seed=0,
                 lambda_auto=False, protocol=None, arch="conv", **kw):
        super().__init__(**kw)
        self.c1_encoder = c1_encoder
        self.c1_encoder.trainable = False
        self.dec_e = c1_dec_e
        self.dec_e.trainable = False
        self.branches = C2Branches(d, embed, fusion, arch, name="branches")
        self.scale_e = _t(scale_e)
        self.lambda_d1 = float(lambda_d1)
        self.lambda_auto = bool(lambda_auto)
        self.protocol = dict(LAMBDA_PROTOCOL, **(protocol or {}))
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "d2_nll_e", "d2_kl_rs", "d1_kl_s", "d1_kl_r", "d2_chi2_e", "lambda_d1"])
        # Target of the protocol, set once by train.LambdaD1Protocol (kept in the backups: a resumed run keeps it).
        self.lambda_target = self.add_weight(shape=(), initializer="ones", trainable=False, name="lambda_target")

    def current_lambda(self):
        if not self.lambda_auto:
            return ops.convert_to_tensor(self.lambda_d1, "float32")
        p = self.protocol
        frac = ops.clip((self.n_updates - float(p["warm"] + p["measure"])) / float(max(p["ramp"], 1)), 0.0, 1.0)
        return 1.0 + (self.lambda_target - 1.0) * frac

    def call(self, x, training=False):
        out = {}
        (mu_s, L_s), (mu_r, L_r) = self.branches(x["d2_x_in"], x["d2_e_in"], cond=x.get("d2_x_psf"),
                                                 training=training)
        eps = None if training else x.get("d2_eps_r")
        z = mu_r + ops.squeeze(ops.matmul(L_r, eps[..., None]), -1) if eps is not None else \
            sample_tril(mu_r, L_r, self.seed_gen)
        out.update(mu_s=mu_s, L_s=L_s, mu_r=mu_r, L_r=L_r, mean_e=self.dec_e(z) * self.scale_e)
        if "d1_r_in" in x:
            c1 = x.get("d1_r_psf")
            mu_a, lv_a = self.c1_encoder(x["d1_r_in"], x["d1_e_in"], cond=c1, training=False)
            out.update(mu_a=ops.stop_gradient(mu_a), L_a=ops.stop_gradient(diag_to_tril(lv_a)))
            (out["mu_s1"], out["L_s1"]), (out["mu_r1"], out["L_r1"]) = \
                self.branches(x["d1_r_in"], x["d1_e_in"], cond=c1, training=training)
        return out

    def loss_terms(self, x, out, training=False):
        nll = ops.mean(gaussian_nll(x["d2_e_flux"], out["mean_e"], x["d2_e_w"]))
        kl_rs = ops.mean(kl_tril_tril(out["mu_r"], out["L_r"], out["mu_s"], out["L_s"]))
        lam = self.current_lambda()
        t = dict(d2_nll_e=nll, d2_kl_rs=kl_rs, lambda_d1=lam,
                 d2_chi2_e=ops.mean(chi2_per_pixel(x["d2_e_flux"], out["mean_e"], x["d2_e_w"])))
        total = nll + kl_rs
        if "mu_a" in out:
            ks = ops.mean(kl_tril_tril(out["mu_a"], out["L_a"], out["mu_s1"], out["L_s1"]))
            kr = ops.mean(kl_tril_tril(out["mu_a"], out["L_a"], out["mu_r1"], out["L_r1"]))
            t.update(d1_kl_s=ks, d1_kl_r=kr)
            total = total + lam * (0.5 * ks + 0.5 * kr)
        t["total_loss"] = total
        return t


class C3Model(Tracked):
    # CFM student on draws of the frozen C2 teacher r(z | X, E_c) (D2) and of the frozen C1 q_A(z | R, E) (D1
    # replay). Checkpoints are chosen on the D2 term (val_cfm_d2).
    def __init__(self, c2_branches, c1_encoder, d=32, context=128, hidden=(128, 128), stats=None,
                 lambda_replay=1.0, seed=0, time_dim=0, arch="conv", **kw):
        super().__init__(**kw)
        self.teacher = c2_branches
        self.teacher.trainable = False
        self.c1_encoder = c1_encoder
        self.c1_encoder.trainable = False
        self.student = CFMStudent(d, context, hidden, stats, time_dim, arch, name="student")
        self.lambda_replay = float(lambda_replay)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1"])

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            c = x.get(p + side + "_psf")
            if name == "d2":
                mu, L = self.teacher.teacher(x[p + "x_in"], x[p + "e_in"], cond=c, training=False)
                tril = True
            else:
                mu, L = self.c1_encoder(x[p + "r_in"], x[p + "e_in"], cond=c, training=False)
                tril = False
            mu, L = ops.stop_gradient(mu), ops.stop_gradient(L)
            out[f"h_{name}"] = self.student(x[p + side + "_in"], cond=c, training=training)
            _cfm_targets(out, name, x, p, training, self.student.stats, self.seed_gen, mu, L, tril=tril)
        return out

    def loss_terms(self, x, out, training=False):
        t, total = {}, 0.0
        for name, w in (("d2", 1.0), ("d1", self.lambda_replay)):
            if f"h_{name}" in out:
                t[f"cfm_{name}"] = _cfm_loss(self.student.field, out, name, self.seed_gen)
                total = total + w * t[f"cfm_{name}"]
        t["total_loss"] = total
        return t


# ----------------------------------------------------------------------------- B-Oracle and NoRecon-CFM (2026-12-01)
class OracleCFMStudent(CFMStudent):
    # B-Oracle (Anna, 2026-12-01): Run B's student (flat8 context + PSF -> velocity field) given the true blend
    # geometry measured in Euclid (geometry.py: central / companion positions, log flux ratio, log companion size,
    # presence; raw (B, 7) values, standardised here with the training statistics kept as weights):
    #   (1) two localisation maps (central, companion) at the resolution of the last ConvBlock's input (15 x 15 for
    #       the Rubin stamps), Gaussians of one feature step (4 Rubin pixels) at the two positions, the companion's
    #       zero where it is absent; injected before the last downsampling by a 3x3 convolution added to that block's
    #       first convolution (= concatenated input channels), kernel zero at the start; localisation hints, not
    #       flux-attribution masks;
    #   (2) the 7 standardised values appended to the CFM context [embedding, PSF], entering the field's first layer
    #       through their own zero kernel (cfm.GeoVelocityField).
    # With B's weights copied in (oracle_from_b), the student is exactly B at the start.
    def __init__(self, d=32, context=128, hidden=(128, 128), stats=None, time_dim=0, arch="flat8", n_in=59,
                 geo_stats=None, **kw):
        keras.Model.__init__(self, **kw)
        from . import geometry
        from .layers import FLAT8, make_embedder
        if arch != "flat8":
            raise ValueError("B-Oracle needs the flat8 backbone (its maps enter before the last downsampling)")
        self.context = make_embedder(arch, "rubin", int(context), name="context")
        self.field = cfm.GeoVelocityField(d, hidden, time_dim, geometry.N_GEO, name="field")
        self.stats = stats
        levels = len(FLAT8["rubin"]["filters"]) - 1
        c, self.m = geometry.feature_centres(int(n_in), levels)
        self.centres = c.astype(np.float32)
        self.map_sigma = float(c[1] - c[0]) if len(c) > 1 else 1.0
        self.geo_conv = layers.Conv2D(int(FLAT8["rubin"]["filters"][-1]), 3, padding="same", use_bias=False,
                                      kernel_initializer="zeros", name="geo_conv")
        gs = geo_stats or dict(pos_scale=1.0, mean=[0.0, 0.0], std=[1.0, 1.0])
        cst = keras.initializers.Constant
        self.pos_scale = self.add_weight(shape=(), initializer=cst(float(gs["pos_scale"])), trainable=False,
                                         name="pos_scale")
        self.g_mean = self.add_weight(shape=(2,), initializer=cst(np.asarray(gs["mean"], np.float32)),
                                      trainable=False, name="g_mean")
        self.g_std = self.add_weight(shape=(2,), initializer=cst(np.asarray(gs["std"], np.float32)),
                                     trainable=False, name="g_std")

    def geo_inputs(self, geo):
        # raw (B, 7) -> standardised (B, 7), maps (B, m, m, 2) (rows = y, columns = x)
        geo = ops.cast(geo, "float32")
        pres = geo[:, 6:7]
        pos = geo[:, 0:4] / self.pos_scale
        sc = (geo[:, 4:6] - self.g_mean) / self.g_std
        std = ops.concatenate([pos[:, 0:2], pos[:, 2:4] * pres, sc * pres, pres], axis=-1)
        c = ops.convert_to_tensor(self.centres)
        s2 = 2.0 * self.map_sigma ** 2

        def blob(x, y):
            gx = ops.exp(-((c[None, :] - x[:, None]) ** 2) / s2)          # (B, m) along the columns
            gy = ops.exp(-((c[None, :] - y[:, None]) ** 2) / s2)          # (B, m) along the rows
            return gy[:, :, None] * gx[:, None, :]
        maps = ops.stack([blob(geo[:, 0], geo[:, 1]), blob(geo[:, 2], geo[:, 3]) * pres[:, :, None]], axis=-1)
        return std, maps

    def embed(self, x_in, cond=None, geo=None, training=False):
        std, maps = self.geo_inputs(geo)
        h = self.context(x_in, cond=cond, training=training, extra=self.geo_conv(maps))
        return ops.concatenate([h, std], axis=-1)

    def call(self, x_in, cond=None, geo=None, training=False):
        h = self.embed(x_in, cond, geo, training)
        if not self.field.built:
            n = ops.shape(h)[0]
            self.field(ops.zeros((n, self.field.d)), ops.zeros((n, 1)), h)
        return h

    def sample(self, x_in, cond, k, nfe, method, seed, geo=None):
        h = self.embed(x_in, cond, geo, training=False)
        return cfm.sample(self.field, h, k, nfe, method, seed, self.stats)


def oracle_from_b(oracle, b_student):
    # B's weights into B-Oracle (both built): the context and every field layer as they are; geo_conv and the field's
    # geometry kernel stay zero.
    oracle.context.set_weights(b_student.context.get_weights())
    for a, b in zip(oracle.field.hidden, b_student.field.hidden):
        a.set_weights(b.get_weights())
    oracle.field.out.set_weights(b_student.field.out.get_weights())
    for v in (oracle.geo_conv.kernel, oracle.field.geo.kernel):
        if float(np.max(np.abs(ops.convert_to_numpy(v)))) != 0.0:
            raise RuntimeError("B-Oracle: the geometry kernels must start at zero")


class RunBOracleModel(Tracked):
    # B-Oracle: Run B's loss (CFM on draws of the frozen K1 teacher, D2 + lambda_replay D1, no auxiliary loss), the
    # student given the true geometry (x[p + "geo"], D4-transformed by the loader; D1: the central only).
    def __init__(self, k1_encoder, student, lambda_replay=1.0, seed=0, **kw):
        super().__init__(**kw)
        self.teacher = k1_encoder
        self.teacher.trainable = False
        self.student = student
        self.lambda_replay = float(lambda_replay)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1"])

    def grad_groups(self):
        geo = self.student.geo_conv.trainable_variables + self.student.field.geo.trainable_variables
        ids = {id(v) for v in geo}
        return dict(backbone=self.student.context.trainable_variables,
                    field=[v for v in self.student.field.trainable_variables if id(v) not in ids], geo=geo)

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            mu, lv = self.teacher(x[p + "e_in"], training=False)
            mu, lv = ops.stop_gradient(mu), ops.stop_gradient(lv)
            out[f"h_{name}"] = self.student(x[p + side + "_in"], cond=x.get(p + side + "_psf"), geo=x[p + "geo"],
                                            training=training)
            _cfm_targets(out, name, x, p, training, self.student.stats, self.seed_gen, mu, lv)
        return out

    def loss_terms(self, x, out, training=False):
        t, total = {}, 0.0
        for name, w in (("d2", 1.0), ("d1", self.lambda_replay)):
            if f"h_{name}" in out:
                t[f"cfm_{name}"] = _cfm_loss(self.student.field, out, name, self.seed_gen)
                total = total + w * t[f"cfm_{name}"]
        t["total_loss"] = total
        return t


def _masked_mean(v, ok):
    return ops.sum(v * ok) / ops.maximum(ops.sum(ok), 1.0)


class RunNoReconModel(Tracked):
    # NoRecon-CFM (Anna, 2026-12-01): direct probabilistic inference of the central's observed VIS ellipticity, end
    # to end, no VAE, no teacher latent, no decoder: Rubin blend -> flat8 CNN -> embedding 128 + PSF -> CFM in 2-D ->
    # (e1, e2). Flow matching on the VIS adaptive-moment distortion of the central (data.shape_targets_of: e1_vis,
    # e2_vis, valid measurements only, D4-turned as spin 2), standardised with the training statistics (stats):
    #   z0 ~ N(0, I_2), z1 = (e - mean) / std, z_t = (1 - t) z0 + t z1, L = |v(z_t, t, h) - (z1 - z0)|^2
    # averaged over the examples with a valid target, D2 + lambda_replay D1. Validation: M fixed (t, z0) per example
    # (the loader's cfm_u, cfm_z0). The draws estimate the distribution of the observed (noisy) VIS ellipticity, not
    # of the intrinsic one.
    def __init__(self, student, lambda_replay=1.0, seed=0, **kw):
        super().__init__(**kw)
        self.student = student
        self.lambda_replay = float(lambda_replay)
        self.seed_gen = keras.random.SeedGenerator(seed)
        self.setup_trackers(["total_loss", "cfm_d2", "cfm_d1", "n_valid_e_d2", "n_valid_e_d1"])

    def grad_groups(self):
        return dict(backbone=self.student.context.trainable_variables, field=self.student.field.trainable_variables)

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            out[f"h_{name}"] = self.student(x[p + side + "_in"], cond=x.get(p + side + "_psf"), training=training)
            y = x[p + "e_shape"]
            ok = ops.cast(ops.all(ops.isfinite(y), axis=-1), "float32")
            out[f"ok_{name}"] = ok
            out[f"z1_{name}"] = cfm.standardise(ops.nan_to_num(y), self.student.stats) * ok[:, None]
            if not training and (p + "cfm_u") in x:
                out[f"u_{name}"], out[f"z0_{name}"] = x[p + "cfm_u"], x[p + "cfm_z0"]
        return out

    def _per_example(self, name, out):
        f, z1, h = self.student.field, out[f"z1_{name}"], out[f"h_{name}"]
        if f"u_{name}" in out:
            u, z0 = out[f"u_{name}"], out[f"z0_{name}"]
            B, M, d = ops.shape(z0)[0], z0.shape[1], z0.shape[2]
            t = ((ops.convert_to_tensor(np.arange(M, dtype=np.float32))[None, :] + u) / float(M))[..., None]
            zt = (1.0 - t) * z0 + t * z1[:, None, :]
            hh = ops.reshape(ops.repeat(h[:, None, :], M, axis=1), (B * M, ops.shape(h)[-1]))
            v = f(ops.reshape(zt, (B * M, d)), ops.reshape(t, (B * M, 1)), hh)
            r = ops.reshape(v, (B, M, d)) - (z1[:, None, :] - z0)
            return ops.mean(ops.square(r), axis=(1, 2))
        zt, t, u = cfm.cfm_pair(z1, self.seed_gen)
        return ops.mean(ops.square(f(zt, t, h) - u), axis=-1)

    def loss_terms(self, x, out, training=False):
        t, total = {}, 0.0
        for name, w in (("d2", 1.0), ("d1", self.lambda_replay)):
            if f"h_{name}" in out:
                ok = out[f"ok_{name}"]
                t[f"cfm_{name}"] = _masked_mean(self._per_example(name, out), ok)
                t[f"n_valid_e_{name}"] = ops.sum(ok)
                total = total + w * t[f"cfm_{name}"]
        t["total_loss"] = total
        return t


class RunDVRealModel(Tracked):
    # DebVAder-Real (Anna, 2026-12-01): DebVAder with pseudo ground truths from Euclid. Deblender = A's student used
    # deterministically (flat8 CNN, Dense 128 + PSF, Dense 32; no dropout draw, no CFM, no latent matching, no
    # auxiliary branch), its standardised latent mapped back with A's statistics (z x std + mean) and decoded by the
    # frozen K2 with the Rubin PSF, in physical units (x scale_r). One loss family, the Gaussian NLL of the Rubin
    # reconstruction (sum over the valid pixels, likelihood.gaussian_nll):
    #   L = w_d1 mean_D1 NLL(true isolated Rubin, its ivar) + w_d2 mean_D2 NLL(pseudo-target K1 -> K2, blend ivar)
    # (each mean over its own half; the D2 ivar is a weighting metric, not the uncertainty of the Euclid -> Rubin
    # transfer; nothing is added to the pseudo-targets). No KL, no latent term.
    def __init__(self, student, dec_r, scale_r, stats, w_d1=0.25, w_d2=0.75, **kw):
        super().__init__(**kw)
        self.student = student
        self.dec_r = dec_r
        self.dec_r.trainable = False
        self.scale_np = np.asarray(scale_r, np.float32)
        self.scale = _t(scale_r)
        self.z_mean, self.z_std = _t(stats["mean"]), _t(stats["std"])
        self.w = dict(d1=float(w_d1), d2=float(w_d2))
        self.setup_trackers(["total_loss", "nll_d1", "nll_d2", "chi2_d1", "chi2_d2"])

    def decode(self, x_in, cond=None, training=False):
        z = self.student(x_in, cond=cond, training=training) * self.z_std + self.z_mean
        return self.dec_r(z, cond=cond) * self.scale

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            out[f"img_{name}"] = self.decode(x[p + side + "_in"], x.get(p + side + "_psf"), training)
        return out

    def loss_terms(self, x, out, training=False):
        t, total = {}, 0.0
        for name, p, side in halves(x):
            if name == "d1":
                y, w = x[p + "r_flux"], x[p + "r_w"]
            else:
                y, w = x[p + "pseudo"] * self.scale, x[p + "pseudo_w"]
            m = out[f"img_{name}"]
            t[f"nll_{name}"] = ops.mean(gaussian_nll(y, m, w))
            t[f"chi2_{name}"] = ops.mean(chi2_per_pixel(y, m, w))
            total = total + self.w[name] * t[f"nll_{name}"]
        t["total_loss"] = total
        return t


class RunDVGModel(Tracked):
    # Gaussian DebVAder on real blends with K2 pseudo ground truths (2026-12-06, Anna; docs/pseudo_gt_debvader.md
    # section 5). The Rubin VAE's encoder (flat8, PSF-conditioned) reads the D2 blend x and gives q(z | x) = N(mu, diag
    # sigma^2); the frozen decoder (the Rubin VAE's for Option R, K2 for Option K) turns z into the isolated central
    # (K2 frame, decoder units x scale). Targets: one of the N stored draws of the central per presentation (the
    # loader picks k), never averaged. loss:
    #   "image"  (a) DebVAder as published: 1/2 ||y_k - D(z)||^2_W + beta KL(q || N(0, I)), z ~ q (W: the blend's ivar
    #            in K2's frame). Same expected gradient as the mean target: sigma is not taught K2's spread.
    #   "latent" (b) Gaussian NLL of the stored latent: sum_d 1/2 log sigma_d^2 + (z_k,d - mu_d)^2 / (2 sigma_d^2)
    #            (without 1/2 log 2 pi); its minimiser is mu = E[z | x], sigma^2 = Var[z | x]. analytic (Option K
    #            only): KL(q_K1 || q) from the stored K1 posterior instead (infinitely many draws, lower variance).
    #   "both"   (a) + lambda_latent (b).
    # D1 replay (w_d1 > 0, mixed batches): the true isolated Rubin image, (a) on it. Total = w_d2 L_D2 + w_d1 L_D1.
    # The image target is the stored image or, without stored images, D(z_k) decoded here by the frozen decoder (no
    # gradient: the same numbers, the decoder being deterministic).
    LOSSES = ("image", "latent", "both")

    def __init__(self, encoder, dec, scale, loss="latent", beta=1.0, lambda_latent=1.0, analytic=False, w_d1=0.0,
                 w_d2=1.0, seed=0, k1_space=False, latent_targets=True, **kw):
        super().__init__(**kw)
        if loss not in self.LOSSES:
            raise ValueError(f"deblend.dvg.loss {loss!r}: one of {self.LOSSES}")
        if analytic and not k1_space:
            raise ValueError("the analytic latent loss needs the latents in K1's space (Option K)")
        # k1_space (Option K): B's latent is in K1's space, so KL(q_K1 || q) and |mu - mu_K1| are tracked (meaningless
        # with Option R, whose latent is the Rubin VAE's)
        self.k1_space = bool(k1_space)
        # latent_targets False (2026-12-06 evening): the stored latents are not in the frozen decoder's space (K2
        # images as targets of the Rubin VAE decoder): no latent term, not even tracked
        self.latent_targets = bool(latent_targets)
        if not self.latent_targets and loss != "image":
            raise ValueError("without latent targets in the decoder's space only the image loss is possible")
        self.encoder, self.dec = encoder, dec
        self.dec.trainable = False
        self.scale = _t(scale)
        self.loss, self.beta, self.lam, self.analytic = loss, float(beta), float(lambda_latent), bool(analytic)
        self.w = dict(d1=float(w_d1), d2=float(w_d2))
        self.seed_gen = keras.random.SeedGenerator(seed)
        names = ["total_loss", "loss_d2", "nll_d2", "chi2_d2", "kl_d2", "sigma_mean_d2", "lv_mean_d2",
                 "active_dims_d2"] + (["znll_d2"] if self.latent_targets else []) + \
            (["kl_teacher_d2", "dmu_rms_d2"] if self.k1_space else [])
        if self.w["d1"] > 0:
            names += ["loss_d1", "nll_d1", "chi2_d1", "kl_d1"]
        self.setup_trackers(names)

    def encode(self, x_in, cond=None, w=None, training=False):
        kw = {} if self.encoder.ivar_scale is None else dict(w=w)
        return self.encoder(x_in, cond=cond, training=training, **kw)

    def call(self, x, training=False):
        out = {}
        for name, p, side in halves(x):
            c = x.get(p + side + "_psf")
            mu, lv = self.encode(x[p + side + "_in"], c, x.get(p + side + "_w"), training)
            out[f"mu_{name}"], out[f"lv_{name}"] = mu, lv
            if name == "d1" or self.loss != "latent" or not training:
                eps = x.get(p + "eps_z")
                z = draw_diag(mu, lv, eps, self.seed_gen, training) if (training or eps is not None) else mu
                out[f"img_{name}"] = self.dec(z, cond=c) * self.scale
        return out

    def target(self, x, p):
        if p + "pgt_img" in x:
            return x[p + "pgt_img"] * self.scale
        return ops.stop_gradient(self.dec(x[p + "pgt_z"], cond=x.get(p + "x_psf"))) * self.scale

    def loss_terms(self, x, out, training=False):
        t, total = {}, 0.0
        for name, p, side in halves(x):
            mu, lv = out[f"mu_{name}"], out[f"lv_{name}"]
            kl = ops.mean(kl_diag_std(mu, lv))
            t[f"kl_{name}"] = kl
            if name == "d1":
                y, w, m = x[p + "r_flux"], x[p + "r_w"], out["img_d1"]
                t["nll_d1"] = ops.mean(gaussian_nll(y, m, w))
                t["chi2_d1"] = ops.mean(chi2_per_pixel(y, m, w))
                t["loss_d1"] = t["nll_d1"] + self.beta * kl
            else:
                term = 0.0
                if "img_d2" in out:
                    y, w = self.target(x, p), x[p + "pgt_w"]
                    t["nll_d2"] = ops.mean(gaussian_nll(y, out["img_d2"], w))
                    t["chi2_d2"] = ops.mean(chi2_per_pixel(y, out["img_d2"], w))
                    if self.loss != "latent":
                        term = term + t["nll_d2"] + self.beta * kl
                zk, post = x[p + "pgt_z"], x[p + "pgt_post"]
                if self.latent_targets:
                    t["znll_d2"] = ops.mean(0.5 * ops.sum(lv + (zk - mu) ** 2 / ops.exp(lv), axis=-1))
                if self.k1_space:
                    t["kl_teacher_d2"] = ops.mean(kl_diag_diag(post[:, 0], post[:, 1], mu, lv))
                    t["dmu_rms_d2"] = ops.sqrt(ops.mean((mu - post[:, 0]) ** 2))
                if self.loss != "image":
                    term = term + self.lam * (t["kl_teacher_d2"] if self.analytic else t["znll_d2"])
                t["loss_d2"] = term
                t["sigma_mean_d2"] = ops.mean(ops.exp(0.5 * lv))
                t["lv_mean_d2"] = ops.mean(lv)
                t["active_dims_d2"] = active_dims(mu)
            total = total + self.w[name] * t[f"loss_{name}"]
        t["total_loss"] = total
        return t


# ----------------------------------------------------------------------------- HR-VAE Stage 1A (2026-12-01)
# Positive decoders (2026-12-01): image = tau softplus(raw / tau), tau = the sky noise in decoder units (sigma_sky /
# scale): linear (slope 1) for the signal, a floor of 0.69 sigma at raw = 0, 0.05 sigma at raw = -3 tau with the
# gradient still alive. The unscaled versions (softplus(raw - 4), softplus(5 raw) / 5, softplus(raw)) started 30 to
# 140 sigma above the sky on the test data: the NLL drove every pixel into the flat part of the softplus within 50
# updates and both decoders stayed at 0 (the overfit test caught it).


class PositiveDecoder(keras.Model):
    # ConvDecoder whose image is softplus(k raw) / k >= 0 (astrophysical signal; decoder units, the caller multiplies
    # by the scale): linear (slope 1) for the signal, a background floor ln 2 / k at raw = 0 that the NLL removes as
    # raw goes negative; the floor is tracked in training (floor_*: mean model / sigma on the outer ring).
    def __init__(self, n, channels, tau=1.0, positive=False, **kw):
        super().__init__(**kw)
        self.net = ConvDecoder(n, channels, name="net")
        self.tau = float(tau)
        self.positive = bool(positive)

    def call(self, z, cond=None):
        # (image, raw / tau). positive=False (default since 2026-12-01, Anna): the linear output of K1 / K2 (the image is
        # raw itself); the softplus version saturated the central decoder within 25 updates (pilot 1081640)
        r = self.net(z, cond=cond)
        if not self.positive:
            return r, r / self.tau
        r = r / self.tau
        return self.tau * ops.softplus(r), r


class ResidualEncoder(keras.Model):
    # q_r(z_r | E, Delta E, z_c): flat15 embedding (Dense proj + PReLU) of [normalised scene, validity, asinh(Delta E /
    # scale)], concatenated with z_c, MLP hidden + SiLU -> (mu, log_var) of d_r dimensions.
    def __init__(self, d_r=32, proj=128, hidden=128, use_zc=True, **kw):
        super().__init__(**kw)
        self.use_zc = bool(use_zc)            # False (2026-12-02, residual_input raw): q_r(z_r | R_raw) only
        self.embed = make_embedder("flat8", "euclid", int(proj), name="embed")
        self.h = layers.Dense(int(hidden), activation="silu")
        self.head = layers.Dense(2 * int(d_r))
        self.d_r = int(d_r)

    def call(self, x_in, z_c, aux=None, training=False):
        # x_in: the scene as the encoders read it (raw or CPU-normalised: FlatEmbedder normalises it in both modes);
        # aux: asinh(2.5 Delta E / scale), appended after that normalisation (FlatEmbedder's aux channels)
        h = self.embed(x_in, training=training, aux=aux)
        p = self.head(self.h(ops.concatenate([h, z_c], axis=-1) if self.use_zc else h))
        return p[:, :self.d_r], p[:, self.d_r:]


LV_MIN, LV_MAX = -10.0, 5.0      # log-variance bounds of q_c and q_r (Anna, 2026-12-01)
DIAG_KEYS = ("lv_c_max", "lv_r_max", "mu_r_max", "z_c_max", "z_r_max", "ec_max_sig", "er_max_sig", "neg_c", "neg_r",
             "cancel", "data_chi2", "data_chi2_max")


def hr1a_options(m):
    # HRVAE1AModel keyword arguments of the two-phase training (2026-12-02) from the settings' model block (training
    # and the inspection scripts)
    ri = str(m.get("residual_input", "scene"))
    if ri not in ("scene", "raw"):
        raise ValueError(f"deblend.hr1a.residual_input must be scene or raw, not {ri!r}")
    return dict(scene_grad_r=bool(m.get("residual_scene_grad", True)), residual_raw=ri == "raw",
                central_grad_r=bool(m.get("central_residual_grad", True)), no_residual=bool(m.get("no_residual", False)))


def hr_halves(x):
    return [(n, p) for n, p in (("d2", "d2_"), ("d1", "d1_")) if p + "e_in" in x] or [("d2", "")]


class HRVAE1AModel(Tracked):
    # HR-VAE Stage 1A (Anna, 2026-12-01): hierarchical Euclid deblending VAE on real D1 / D2 scenes (hrdata.py).
    #   q_c(z_c | E): flat15 + Dense 128 + diagonal head (32), from the whole scene E (normalised + validity channel;
    #       no separation mask as input); E_c^ = D_c(z_c) (positive VIS decoder)
    #   Delta E = E - E_c^ (physical units, not detached); q_r(z_r | E, Delta E, z_c) (ResidualEncoder, 32);
    #       E_r^ = D_r(z_r) (a second positive decoder; no skip of Delta E: the residual goes through its bottleneck)
    #   L = scene NLL(E, E_c^ + E_r^; W) + lambda_c NLL(E_c, E_c^; W M_c) + lambda_r NLL(E_r, E_r^; W M_r)
    #       + beta (KL(q_c || N(0, I)) + KL(q_r || N(0, I)))   (one joint draw (z_c, z_r) per example: the second KL
    #       is the single-draw estimate of E_{q_c} KL(q_r || p))
    # per half (D2, D1 replay; weights 1, lambda_replay), means over the examples of the half. A regularised
    # variational objective, not an exact ELBO: the scene and the individual terms reuse the same observations (on
    # D1 the central target is the scene itself: the central reconstruction is counted twice there, the residual
    # term pulls E_r^ to 0 with the same weights).
    def __init__(self, n_e, scale_e, d=32, d_r=32, lambda_c=1.0, lambda_r=1.0, beta=1.0, lambda_replay=1.0, seed=0,
                 proj=128, tau=1.0, positive=False, beta_r=1.0, scene_grad_r=True, residual_raw=False,
                 central_grad_r=True, no_residual=False, **kw):
        super().__init__(**kw)
        self.beta_r = float(beta_r)          # factor of the residual KL (diagnostic beta_r = 0, 2026-12-01)
        # Two-phase hierarchical training (Anna, 2026-12-02, after the overfitting tests A / B / C, job 1096897: the
        # three succeed on 32 fixed blends, but E_r^ also reproduces the central's errors and the sky, its peak at the
        # central, 15-22 % parasitic flux). hr1a keys:
        #   residual_input raw (residual_raw): q_r(z_r | R_raw), R_raw = E - E_c^ (the encoders' noise-filled scene
        #       minus the central reconstruction, same input format as the scene: flux, validity), no z_c, no scene
        #       channel; scene (default): the first version, q_r(z_r | E, asinh(2.5 Delta E / scale), z_c);
        #   residual_scene_grad false (scene_grad_r): the scene NLL is NLL(E, E_c^ + stop_gradient(E_r^)): it trains
        #       the central branch only;
        #   central_residual_grad false (central_grad_r): R_raw = E - stop_gradient(E_c^) (and z_c detached in the
        #       scene mode): the residual NLL and KL train the residual branch only. The residual still depends on
        #       the current central reconstruction (hierarchical conditioning), it no longer moves it;
        #   no_residual: E_r^ = 0 and the residual terms out of the loss (the central fine-tuned alone, control).
        # Phase 1: central frozen (freeze_central), residual_input raw, residual_scene_grad false. Phase 2: both
        # branches trainable, plus central_residual_grad false: L_c = NLL_c + beta KL_c + NLL_scene(E_c^ + sg(E_r^)),
        # L_r = NLL_r + beta beta_r KL_r, minimised as one sum whose gradients do not cross. This asymmetric
        # optimisation is NOT the exact optimisation of the joint ELBO: each branch ignores the other's terms (the
        # residual branch no longer sees the scene likelihood, the central no longer sees the residual terms), a
        # block-wise scheme with stop-gradients whose fixed points need not be stationary points of the joint
        # objective.
        self.scene_grad_r, self.residual_raw = bool(scene_grad_r), bool(residual_raw)
        self.central_grad_r, self.no_residual = bool(central_grad_r), bool(no_residual)
        self.enc_c = ImageEncoder(d, arch="flat8", side="euclid", proj=int(proj), name="enc_c")
        self.enc_r = ResidualEncoder(d_r, proj, use_zc=not self.residual_raw, name="enc_r")
        self.dec_c = PositiveDecoder(n_e, 1, tau, positive, name="dec_c")
        self.dec_r = PositiveDecoder(n_e, 1, tau, positive, name="dec_r")
        self.scale = _t(scale_e)
        self.lam = dict(c=float(lambda_c), r=float(lambda_r))
        self.beta, self.lambda_replay = float(beta), float(lambda_replay)
        self.kl_warmup = 0
        self.seed_gen = keras.random.SeedGenerator(seed)
        names = ["total_loss"]
        for h in ("d2", "d1"):
            names += [f"{k}_{h}" for k in ("scene", "central", "residual", "kl_c", "kl_r", "chi2_scene", "floor",
                                           "res_flux", "cen_flux", "active_c") + DIAG_KEYS]
        self.setup_trackers(names + ["beta_eff"])

    def grad_groups(self):
        return dict(enc_c=self.enc_c.trainable_variables, enc_r=self.enc_r.trainable_variables,
                    dec_c=self.dec_c.trainable_variables, dec_r=self.dec_r.trainable_variables)

    def call(self, x, training=False):
        out = {}
        for name, p in hr_halves(x):
            e_in = x[p + "e_in"]
            mu_c, lv_c0 = self.enc_c(e_in, training=training)
            lv_c = ops.clip(lv_c0, LV_MIN, LV_MAX)          # bounded log-variances (2026-12-01, after hr_1a's epoch 1)
            z_c = draw_diag(mu_c, lv_c, x.get(p + "eps_c"), self.seed_gen, training)
            ec, raw_c = self.dec_c(z_c)
            ec = ec * self.scale
            ec_in = ec if self.central_grad_r else ops.stop_gradient(ec)
            zc_in = z_c if self.central_grad_r else ops.stop_gradient(z_c)
            if self.residual_raw:
                # R_raw in the encoders' input format: (flux, validity); the flux normalised as the scene's (on the
                # GPU by FlatEmbedder when INPUT_NORM is set, here otherwise)
                f_in = e_in[..., :1] if INPUT_NORM else ops.sinh(e_in[..., :1]) * self.scale / 2.5
                r = f_in - ec_in
                r = r if INPUT_NORM else ops.arcsinh(2.5 * r / self.scale)
                mu_r, lv_r0 = self.enc_r(ops.concatenate([r, e_in[..., 1:2]], axis=-1), zc_in, training=training)
            else:
                de = x[p + "e_scene"] - ec_in
                mu_r, lv_r0 = self.enc_r(e_in, zc_in, aux=ops.arcsinh(2.5 * de / self.scale), training=training)
            lv_r = ops.clip(lv_r0, LV_MIN, LV_MAX)
            z_r = draw_diag(mu_r, lv_r, x.get(p + "eps_r"), self.seed_gen, training)
            er, raw_r = self.dec_r(z_r)
            er = er * self.scale
            if self.no_residual:
                er = ops.zeros_like(ec)
            out.update({f"{k}_{name}": v for k, v in dict(mu_c=mu_c, lv_c=lv_c, mu_r=mu_r, lv_r=lv_r, ec=ec,
                                                          er=er, lv_c0=lv_c0, lv_r0=lv_r0, z_c=z_c, z_r=z_r,
                                                          raw_c=raw_c, raw_r=raw_r, scene=ec + er).items()})
        return out

    def terms(self, x, out):
        # unweighted loss terms per half (gradient audit) and the tracked diagnostics
        t = {}
        for name, p in hr_halves(x):
            ec, er = out[f"ec_{name}"], out[f"er_{name}"]
            w = x[p + "e_scene_w"]
            er_s = er if self.scene_grad_r else ops.stop_gradient(er)
            nll = dict(scene=gaussian_nll(x[p + "e_scene"], ec + er_s, w),
                       central=gaussian_nll(x[p + "e_c"], ec, x[p + "e_c_w"]),
                       residual=gaussian_nll(x[p + "e_r"], er, x[p + "e_r_w"]))
            for k, v in nll.items():
                t[f"{k}_{name}"] = ops.mean(v)
            t[f"kl_c_{name}"] = ops.mean(kl_diag_std(out[f"mu_c_{name}"], out[f"lv_c_{name}"]))
            t[f"kl_r_{name}"] = ops.mean(kl_diag_std(out[f"mu_r_{name}"], out[f"lv_r_{name}"]))
            t[f"chi2_scene_{name}"] = ops.mean(chi2_per_pixel(x[p + "e_scene"], ec + er, w))
            # background floor: mean model signal / sigma on the outer ring (> 0.45 n from the centre)
            n = int(ec.shape[1])
            yy, xx = np.indices((n, n))
            ring = _t((np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) > 0.45 * n).astype(np.float32))[None, :, :, None]
            sig = ops.sqrt(ops.maximum(w, 0.0)) * ring
            t[f"floor_{name}"] = ops.sum((ec + er) * sig) / ops.maximum(ops.sum(ops.cast(sig > 0, "float32")), 1.0)
            # reconstructed flux of each component relative to the OBSERVED scene flux (signed sum over the valid
            # pixels: noise averages out); the first definition, residual / (central + residual), was a ratio of two
            # floors once both decoders had collapsed (hr_1a epoch 1: "93 %")
            vmask = ops.cast(w > 0, "float32")
            f_obs = ops.maximum(ops.sum(x[p + "e_scene"] * vmask), 1e-12)
            t[f"res_flux_{name}"] = ops.sum(er * vmask) / f_obs
            t[f"cen_flux_{name}"] = ops.sum(ec * vmask) / f_obs
            t[f"active_c_{name}"] = active_dims(out[f"mu_c_{name}"])
            # explosion / saturation diagnostics (batch maxima / fractions)
            if f"lv_c0_{name}" in out:
                nz = lambda v: ops.sqrt(ops.sum(v * v, axis=-1))  # noqa: E731
                t[f"lv_c_max_{name}"] = ops.max(out[f"lv_c0_{name}"])
                t[f"lv_r_max_{name}"] = ops.max(out[f"lv_r0_{name}"])
                t[f"mu_r_max_{name}"] = ops.max(nz(out[f"mu_r_{name}"]))
                t[f"z_c_max_{name}"] = ops.max(nz(out[f"z_c_{name}"]))
                t[f"z_r_max_{name}"] = ops.max(nz(out[f"z_r_{name}"]))
                t[f"ec_max_sig_{name}"] = ops.max(ec * ops.sqrt(ops.maximum(w, 0.0)))
                t[f"er_max_sig_{name}"] = ops.max(er * ops.sqrt(ops.maximum(w, 0.0)))
                # linear outputs (2026-12-01): negative flux of each component relative to the observed scene flux,
                # and the cancellation between them, sum(|E_c^| + |E_r^|) / sum(|E_c^ + E_r^|) over the valid pixels
                # (1: no compensation; >> 1: the two components cancel each other)
                t[f"neg_c_{name}"] = -ops.sum(ops.minimum(ec, 0.0) * vmask) / f_obs
                t[f"neg_r_{name}"] = -ops.sum(ops.minimum(er, 0.0) * vmask) / f_obs
                t[f"cancel_{name}"] = ops.sum((ops.abs(ec) + ops.abs(er)) * vmask) / ops.maximum(
                    ops.sum(ops.abs(ec + er) * vmask), 1e-12)
                # the observed scene against a zero model: chi2 per valid pixel, batch mean and max (outliers)
                e0 = ops.sum(w * x[p + "e_scene"] ** 2, axis=(1, 2, 3)) / ops.maximum(
                    ops.sum(vmask, axis=(1, 2, 3)), 1.0)
                t[f"data_chi2_{name}"] = ops.mean(e0)
                t[f"data_chi2_max_{name}"] = ops.max(e0)
        return t

    def loss_terms(self, x, out, training=False):
        t = self.terms(x, out)
        beta = self.beta * ramp(self.n_updates, self.kl_warmup) if training else self.beta
        total = 0.0
        for name, _ in hr_halves(x):
            wh = 1.0 if name == "d2" else self.lambda_replay
            lr_, br_ = (0.0, 0.0) if self.no_residual else (self.lam["r"], self.beta_r)
            total = total + wh * (t[f"scene_{name}"] + self.lam["c"] * t[f"central_{name}"]
                                  + lr_ * t[f"residual_{name}"]
                                  + beta * (t[f"kl_c_{name}"] + br_ * t[f"kl_r_{name}"]))
        t["total_loss"] = total
        t["beta_eff"] = ops.convert_to_tensor(beta, "float32")
        return t


def k1d_grad_split(model, x):
    # K1' (2026-12-02, Anna): the gradient of each half's ELBO term (NLL + beta KL, unweighted and weighted by its
    # loss weight) with respect to the ENCODER, on one batch (one latent draw each); norms and their cosine. JAX.
    import jax
    tv = [v.value for v in model.trainable_variables]
    ntv = [v.value for v in model.non_trainable_variables]
    enc = {id(v) for v in model.encoder.trainable_variables}
    ii = [i for i, v in enumerate(model.trainable_variables) if id(v) in enc]
    xx = {k: jax.numpy.asarray(v) for k, v in x.items()}

    def term(p, name):
        mapping = list(zip(model.trainable_variables, p)) + list(zip(model.non_trainable_variables, ntv))
        with keras.StatelessScope(state_mapping=mapping):
            t = model.loss_terms(xx, model(xx, training=True), training=False)
            return t[f"nll_{name}"] + model.beta * t[f"kl_{name}"]
    g = {}
    for name in ("d2", "d1"):
        gr = jax.grad(lambda p, name=name: term(p, name))(tv)
        g[name] = np.concatenate([np.asarray(gr[i]).ravel() for i in ii])
    n2, n1 = float(np.linalg.norm(g["d2"])), float(np.linalg.norm(g["d1"]))
    w2, w1 = model.weight_d2, 1.0 - model.weight_d2
    return dict(g_d2=n2, g_d1=n1, g_d2_weighted=w2 * n2, g_d1_weighted=w1 * n1,
                share_d2_weighted=w2 * n2 / max(w2 * n2 + w1 * n1, 1e-30),
                cos_d2_d1=float(np.dot(g["d2"], g["d1"]) / max(n2 * n1, 1e-30)))


def k1s_grad_split(model, x):
    # K1'-Shape (2026-12-03, Anna): the gradients of each half's ELBO and morphological terms (unweighted: neither the
    # half weight nor lambda) with respect to the encoder and to the decoder, on one batch (one latent draw); norms,
    # lambda-weighted morph / ELBO ratios and the cosines ELBO vs morph per half and group, and D2 vs D1 per term. JAX.
    import jax
    tv = [v.value for v in model.trainable_variables]
    ntv = [v.value for v in model.non_trainable_variables]
    groups = {g: [i for i, v in enumerate(model.trainable_variables) if id(v) in {id(u) for u in vs}]
              for g, vs in model.grad_groups().items()}
    xx = {k: jax.numpy.asarray(v) for k, v in x.items()}
    names = ("elbo_d2", "elbo_d1", "morph_d2", "morph_d1")

    def term(p, which):
        mapping = list(zip(model.trainable_variables, p)) + list(zip(model.non_trainable_variables, ntv))
        with keras.StatelessScope(state_mapping=mapping):
            return model.terms(xx, model(xx, training=True))[0][which]
    g = {k: jax.grad(lambda p, k=k: term(p, k))(tv) for k in names}
    res = {}
    for gn, ii in groups.items():
        vec = {k: np.concatenate([np.asarray(g[k][i]).ravel() for i in ii]) for k in names}
        nrm = {k: float(np.linalg.norm(v)) for k, v in vec.items()}
        cos = lambda a, b: float(np.dot(vec[a], vec[b]) / max(nrm[a] * nrm[b], 1e-30))  # noqa: E731
        for k in names:
            res[f"{gn}_g_{k}"] = nrm[k]
        for h in ("d2", "d1"):
            # the applied weight of the half's morphological term (models.K1DShapeModel.lambda_of) against the
            # half's ELBO weighted the same way (its loss weight)
            wh = model.weight_d2 if h == "d2" else 1.0 - model.weight_d2
            res[f"{gn}_ratio_{h}"] = model.lambda_of(h) * nrm[f"morph_{h}"] / max(wh * nrm[f"elbo_{h}"], 1e-30)
            res[f"{gn}_cos_elbo_morph_{h}"] = cos(f"elbo_{h}", f"morph_{h}")
        res[f"{gn}_cos_morph_d2_d1"] = cos("morph_d2", "morph_d1")
        res[f"{gn}_cos_elbo_d2_d1"] = cos("elbo_d2", "elbo_d1")
    return res


def hr_grad_audit(model, x, groups=None):
    # Gradient norm of every loss term (unweighted, summed over the halves) with respect to every parameter group;
    # JAX. Returns {term: {group: norm}}.
    import jax
    groups = groups or model.grad_groups()
    tv = [v.value for v in model.trainable_variables]
    ntv = [v.value for v in model.non_trainable_variables]
    idx = {g: [i for i, v in enumerate(model.trainable_variables) if id(v) in {id(u) for u in vs}]
           for g, vs in groups.items()}
    names = ("scene", "central", "residual", "kl_c", "kl_r")

    def term(p, which, x_):
        mapping = list(zip(model.trainable_variables, p)) + list(zip(model.non_trainable_variables, ntv))
        with keras.StatelessScope(state_mapping=mapping):
            out = model(x_, training=True)
            t = model.terms(x_, out)
            return sum(t[k] for k in t if k.startswith(which + "_") and not k.startswith("chi2")
                       and (which != "kl_c" or k.startswith("kl_c_")))
    xx = {k: jax.numpy.asarray(v) for k, v in x.items()}
    res = {}
    for k in names:
        g = jax.grad(lambda p, k=k: term(p, k, xx))(tv)
        res[k] = {gn: float(np.sqrt(sum(float(jax.numpy.sum(g[i] ** 2)) for i in ii))) for gn, ii in idx.items()}
    return res
