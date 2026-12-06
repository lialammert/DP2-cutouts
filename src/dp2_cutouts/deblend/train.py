# train.py
# Anna Preto
# AstroDeep Project
# One entry point per stage: dp2-ml <cfg> deblend-train <stage> [--seed S]. Stages and what they need:
#   rubin_vae  D1                     reference Rubin VAE (classical, Rubin in, Rubin out), for the D1 comparisons
#   k1         D1 (euclid_fill)       Euclid VIS VAE, frozen afterwards (shared by Runs A and B)
#   k2         D1, k1                 Rubin decoder from the Euclid latent, frozen afterwards (shared by A and B)
#   A          D2 + D1 replay, k1     MC-dropout student of K1 latents, energy score
#   B          D2 + D1 replay, k1     CFM student of K1 latents
#   c1         D1                     joint Rubin-Euclid VAE, frozen afterwards
#   c2         D2 + D1 replay, c1     conditional teacher r(z | X, E_c) and Gaussian student s(z | X)
#   c3         D2 + D1 replay, c1, c2 CFM student of the C2 teacher (and of q_A on D1)
# Run folders: <ml_root>/deblend/runs/<deblend.runs[stage]>[_s<seed>]. Each holds run.json (settings, the
# dependencies' run folders and weight fingerprints, environment), the config snapshot, history.csv,
# <submodel>_best / _last weights, backup/ (resume after a walltime cut), frozen_check.json, DONE.
# Hyperparameters: deblend.train (common) overridden by deblend.<stage>.train. Checkpoints are selected on the
# validation loss of the stage only (never on test or holdout): val_total_loss, or the D2 term of the students that
# replay D1 (A: val_es_d2, B and C3: val_cfm_d2).
#
# Recipe of 2026-11-28 (deblend.train): a budget in epochs (20 on D1, 60 on D2; an epoch of a mixed stage is one
# pass over D2 plus as many D1 examples, new ones at every epoch), linear warm-up over the first 2 % of the updates
# then cosine decay to 1 % of the peak (optim.lr_schedule), Adam with the global gradient norm clipped at 1
# (optim.DeblendAdam), early stopping after 10 epochs without improvement as a safety net, the best validation
# checkpoint kept. VAEs: linear KL warm-up from beta = 0 over the first 10 % of the updates (validation always at the
# full beta). CFM students: EMA of the weights (0.999), used for validation and saved as the best weights.
#
# Latent residual block and warm start (2026-11-28, after the amortisation-gap diagnostics of the beta = 1 Rubin VAE,
# GPT's decision adopted by Anna), for the VAEs (rubin_vae, k1, c1):
#   deblend.<stage>.latent_res_hidden: 256   a LatentResBlock (Dense 256 -> PReLU -> Dense, last one at zero) between
#                                            the embedding (after the PSF) or the fusion and the variational head;
#   deblend.<stage>.init_from: <run name>    every weight of that finished run of the same stage copied in (the
#                                            encoder's backbone and head, the decoders); the new block starts at zero,
#                                            so the posteriors are exactly the source's at the first update;
#   deblend.<stage>.freeze_decoders: true    the decoders stay fixed (FrozenGuard), the whole encoder trains.
# The block's width is read back from each run's run.json wherever an encoder is reloaded (load_*_encoder).
#
# Encoder architecture (2026-11-29, after scripts/inspect/encoder_probes.py), deblend.<stage>.encoder for the
# single-instrument VAEs (rubin_vae, k1): conv (default: ConvEmbedder, the architecture of every run before) or
# flat8 (layers.FlatEmbedder: three levels, a dilated 3x3 convolution, flatten 8 x 8 x 128, PSF, the head directly).
# Read back from run.json too.

import json
import os
import time
from pathlib import Path

import keras
import numpy as np
from keras import ops

from ..ml.training import (FrozenGuard, callbacks, environment, prepare_run_dir, schedule, set_seeds,
                           validation_indices, write_json)
from . import data
from .campaign import DEPENDS, EXTRA_STAGES, STAGES, run_dir, run_name  # noqa: F401  (shared with the campaign)
from .layers import ConvDecoder
from .models import (LAMBDA_PROTOCOL, C2Branches, C2Model, C3Model, CFMStudent, FactorizedRubinVAE, ImageEncoder,
                     AuxHead, ImageVAE, JointEncoder, JointVAE, K2Model, K12Model, RubinBlendRegressor, RunAModel,
                     RunA2Model, RunB2Model, RunB3Model, ShapeHead,
                     RunBModel, halves, OracleCFMStudent, RunBOracleModel, RunNoReconModel, oracle_from_b,
                     RunDVRealModel, HRVAE1AModel, hr1a_options, K1DModel,
                     k1d_grad_split, ClipHeads, RunBClipModel, RunBShapeModel, RunBESModel, K2FTModel,
                     K1DShapeModel, k1s_grad_split, AttnCFMStudent, CentralClipHeads, RunBAttnModel, RunDVGModel)
from .optim import (AuxGradMonitor, DeblendAdam, EMAValidation, EMAWeights, GradNormLogger, LambdaD1Protocol, lr_schedule,
                    main_term, term_grad_stats)
from .tracking import WandbLogger, images_enabled

# Metric each stage's checkpoints are selected (and early-stopped) on, unless deblend.<stage>.monitor says otherwise.
MONITOR = dict(A="val_es_d2", B="val_cfm_d2", c3="val_cfm_d2", b2="val_cfm_d2", b3="val_cfm_d2", a2="val_total_loss",
               boracle="val_cfm_d2", norecon="val_cfm_d2", dvreal="val_total_loss", hr1a="val_total_loss",
               k1d="val_total_loss", bclip="val_cfm_d2", bjac="val_cfm_d2", bherm="val_cfm_d2", bes="val_cfm_d2",
               k2f="val_nll", k1s="val_total_loss", battn="val_cfm_d2", dvg="val_total_loss")


# ----------------------------------------------------------------------------- settings and folders
def settings(cfg, stage):
    db = json.loads(json.dumps(cfg["deblend"]))
    st = dict(db.get(stage, db.get(stage.lower(), {})) or {})
    tr = dict(db["train"])
    tr.update(st.pop("train", {}) or {})
    g = int(tr.get("gpus", 1) or 1)
    if g > 1:
        # Data parallel: batch_size examples per GPU, the optimiser sees g x batch_size per step.
        tr["batch_size_per_device"] = int(tr["batch_size"])
        tr["batch_size"] = int(tr["batch_size"]) * g
    return dict(stage=stage, d=int(db["latent_dim"]), train=scale_for_batch(tr), model=st)


def data_parallel(n):
    # Replicates the model on the first n devices and splits every batch between them (keras.distribution
    # DataParallel, JAX: gradients averaged across devices at every step). Set before the model is built.
    devs = keras.distribution.list_devices()
    if len(devs) < n:
        raise RuntimeError(f"deblend.train.gpus = {n} but only {len(devs)} devices: {devs} (sbatch --gres=gpu:{n})")
    keras.distribution.set_distribution(keras.distribution.DataParallel(devices=devs[:n]))
    print(f"data parallel on {n} devices: {devs[:n]}", flush=True)


def _trim(rows, g):
    # Validation rows: a multiple of the number of devices, so that every batch splits evenly.
    return rows if rows is None or g <= 1 else rows[:len(rows) - len(rows) % g]


def scale_for_batch(tr):
    # Batch sizes larger than the recipe's: the learning rate follows lr_scaling (sqrt: x sqrt(B /
    # lr_reference_batch), linear, or none). train_examples (optional): a budget in examples that sets the number of
    # steps (train_steps); without it the budget is in epochs. At B = lr_reference_batch nothing changes.
    tr = dict(tr)
    b = int(tr["batch_size"])
    ref = tr.get("lr_reference_batch")
    mode = str(tr.get("lr_scaling") or "none")
    if ref and mode != "none":
        f = {"sqrt": (b / int(ref)) ** 0.5, "linear": b / int(ref)}.get(mode)
        if f is None:
            raise ValueError(f"deblend.train.lr_scaling must be sqrt, linear or none, not {mode!r}")
        tr["learning_rate_reference"] = float(tr["learning_rate"])
        tr["learning_rate"] = float(tr["learning_rate"]) * f
    if tr.get("train_examples"):
        tr["train_steps"] = int(np.ceil(int(tr["train_examples"]) / b))
    return tr


def dep_dir(cfg, stage, seed=None):
    # Dependencies are shared across seeds of a later stage unless deblend.replicate_dependencies is true.
    rep = bool(cfg["deblend"].get("replicate_dependencies", False))
    d = run_dir(cfg, stage, seed if rep else None)
    if not (d / "DONE").exists():
        raise RuntimeError(f"{stage} run {d} is not finished (no DONE): train it first")
    return d


def sizes(cfg):
    return int(cfg["rubin"]["stamp_px"]), len(cfg["rubin"]["bands"]), int(cfg["euclid"]["stamp_px"])


def _c0(cfg):
    # Dummy Rubin conditioning for building a part (None without PSF conditioning).
    nc = data.n_cond(cfg)
    return ops.zeros((1, nc)) if nc else None


# ----------------------------------------------------------------------------- loading frozen parts
def _load(model, path, *dummy, **kw):
    model(*[ops.zeros(s) for s in dummy], **kw)
    model.load_weights(str(path))
    model.trainable = False
    return model


def model_setting(d_run, key, default=None):
    # deblend.<stage>.<key> as recorded in a run's run.json (default when absent, as in the runs from before it).
    p = Path(d_run) / "run.json"
    if not p.exists():
        return default
    v = (json.loads(p.read_text()).get("settings", {}).get("model", {}) or {}).get(key)
    return default if v is None else v


def res_hidden_of(d_run):
    # Width of the latent residual block of a finished run (0: none, as every run before 2026-11-28).
    return int(model_setting(d_run, "latent_res_hidden", 0) or 0)


def head_hidden_of(d_run):
    # Width of the non-linear variational head of a finished run (0: the linear head of every run before 2026-11-29).
    return int(model_setting(d_run, "head_hidden", 0) or 0)


def encoder_of(d_run):
    # Encoder architecture of a finished run: conv (every run before 2026-11-29) or flat8.
    return str(model_setting(d_run, "encoder", "conv"))


def ivar_scale_of(d_run):
    # Per-band scales of the inverse-variance input channels of a Rubin VAE run (None: no such input).
    v = model_setting(d_run, "ivar_scale", None)
    return None if v is None else [float(a) for a in v]


def embed_proj_of(d_run):
    # Compact embedding after the flat8 flatten of a VAE run (0: none, as the flat8 Rubin VAE; K1 of dbl3: 128).
    return int(model_setting(d_run, "embed_proj", 0) or 0)


def load_k1_encoder(cfg, d_k1, d):
    _, _, n_e = sizes(cfg)
    return _load(ImageEncoder(d, res_hidden=res_hidden_of(d_k1), arch=encoder_of(d_k1),
                              head_hidden=head_hidden_of(d_k1), side="euclid", proj=embed_proj_of(d_k1),
                              name="encoder"),
                 d_k1 / "encoder_best.weights.h5", (1, n_e, n_e, 2))


def load_rubin_encoder(cfg, d_run, d):
    n_r, b_r, _ = sizes(cfg)
    return _load(ImageEncoder(d, res_hidden=res_hidden_of(d_run), arch=encoder_of(d_run),
                              head_hidden=head_hidden_of(d_run), side="rubin", proj=embed_proj_of(d_run),
                              ivar_scale=ivar_scale_of(d_run), name="encoder"),
                 d_run / "encoder_best.weights.h5", (1, n_r, n_r, b_r), cond=_c0(cfg),
                 **({} if ivar_scale_of(d_run) is None else dict(w=ops.ones((1, n_r, n_r, b_r)))))


def load_decoder(path, n, channels, d, cfg=None, cond_dim=None):
    # cfg given: a Rubin decoder (conditioned on the Rubin PSF when deblend.psf_condition); cond_dim: a decoder
    # conditioned on that many scalars (C1's VIS decoder with frame_offset: 2); neither: no conditioning.
    dec = ConvDecoder(n, channels, name="decoder")
    cond = _c0(cfg) if cfg is not None else (ops.zeros((1, int(cond_dim))) if cond_dim else None)
    return _load(dec, path, (1, d), cond=cond)


def load_k12(cfg, d_k12, d):
    # A K12 run (joint fine-tuning of K1's encoder and K2): (encoder, frozen VIS decoder of K1, Rubin decoder), the
    # encoder built with the architecture of the K1 run it started from (run.json dependencies).
    deps = json.loads((Path(d_k12) / "run.json").read_text()).get("dependencies") or {}
    d_k1 = Path(deps["k1"])
    n_r, b_r, n_e = sizes(cfg)
    enc = load_k1_encoder(cfg, d_k1, d)
    enc.load_weights(str(Path(d_k12) / "encoder_best.weights.h5"))
    return (enc, load_decoder(d_k1 / "decoder_best.weights.h5", n_e, 1, d),
            load_decoder(Path(d_k12) / "dec_r_best.weights.h5", n_r, b_r, d, cfg))


def c1_frame_offset(s):
    # whether a C1 run (its run.json settings) was trained with the Rubin / VIS frame offset (2026-11-30)
    return bool((s.get("model") or {}).get("frame_offset", False))


def no_offset_yet(stage, s_c1):
    if c1_frame_offset(s_c1):
        raise RuntimeError(f"{stage}: C1 was trained with frame_offset, which {stage} does not handle yet (the D2 "
                           "offset, data.frame_offset_raw(..., 'd2'), is not wired into the C2 / C3 teachers)")


def load_joint_encoder(cfg, d_c1, d, s):
    n_r, b_r, n_e = sizes(cfg)
    enc = JointEncoder(d, s["model"].get("embed", 128), tuple(s["model"].get("fusion", [256])),
                       int(s["model"].get("latent_res_hidden") or 0), str(s["model"].get("encoder") or "conv"),
                       name="encoder")
    enc(ops.zeros((1, n_r, n_r, b_r)), ops.zeros((1, n_e, n_e, 2)), cond=_c0(cfg),
        off=ops.zeros((1, 2)) if c1_frame_offset(s) else None)
    enc.load_weights(str(d_c1 / "encoder_best.weights.h5"))
    enc.trainable = False
    return enc


def load_c1(cfg, d_c1, d):
    # A finished C1: (joint encoder, Rubin decoder, VIS decoder, frame_offset); with frame_offset the encoder takes
    # off= and the VIS decoder cond= the batch's e_off.
    s = json.loads((Path(d_c1) / "run.json").read_text())["settings"]
    n_r, b_r, n_e = sizes(cfg)
    fo = c1_frame_offset(s)
    return (load_joint_encoder(cfg, d_c1, d, s),
            load_decoder(Path(d_c1) / "dec_r_best.weights.h5", n_r, b_r, d, cfg),
            load_decoder(Path(d_c1) / "dec_e_best.weights.h5", n_e, 1, d, cond_dim=2 if fo else None), fo)


def load_c2_branches(cfg, d_c2, d, s_c2):
    n_r, b_r, n_e = sizes(cfg)
    m = s_c2["model"]
    br = C2Branches(d, m.get("embed", 128), tuple(m.get("fusion", [256])), str(m.get("encoder") or "conv"),
                    name="branches")
    br(ops.zeros((1, n_r, n_r, b_r)), ops.zeros((1, n_e, n_e, 2)), cond=_c0(cfg))
    br.load_weights(str(d_c2 / "branches_best.weights.h5"))
    br.trainable = False
    return br


def _cfm_student(m, d, stats):
    if m.get("attention"):
        # B-Attention (2026-12-03): B's student with the residual central attention
        return AttnCFMStudent(d, m.get("context", 128), tuple(m.get("hidden", [128, 128])), stats,
                              int(m.get("time_dim", 0)), str(m.get("encoder") or "conv"),
                              key_dim=int(m.get("key_dim", 64)), name="student")
    return CFMStudent(d, m.get("context", 128), tuple(m.get("hidden", [128, 128])), stats,
                      int(m.get("time_dim", 0)), str(m.get("encoder") or "conv"), name="student")


def load_student(cfg, stage, d_run, d, s):
    # Trained student of Run A / B / C (C = stage c3) for inference, with its latent standardisation.
    n_r, b_r, _ = sizes(cfg)
    m = s["model"]
    stats = json.loads((d_run / "latent_stats.json").read_text()) if (d_run / "latent_stats.json").exists() \
        else None
    kw = {}
    if stage == "A":
        st = RubinBlendRegressor(d, m.get("embed", 128), float(m.get("dropout", 0.1)),
                                 str(m.get("encoder") or "conv"), name="student")
        st.stats = stats
    elif m.get("geometry"):
        # B-Oracle (2026-12-01), also when it stands for B (deblend.runs.B overridden): the geometry is an input
        from . import geometry
        st = OracleCFMStudent(d, m.get("context", 128), tuple(m.get("hidden", [128, 128])), stats,
                              int(m.get("time_dim", 0)), str(m.get("encoder") or "conv"), n_r,
                              json.loads((d_run / "geo_stats.json").read_text()), name="student")
        kw = dict(geo=ops.zeros((1, geometry.N_GEO)))
    elif m.get("shape_targets"):
        st = _cfm_student(m, 2, stats)          # NoRecon-CFM: the flow runs on (e1, e2)
    else:
        st = _cfm_student(m, d, stats)
    st(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg), **kw)
    # deblend.student_checkpoint (2026-12-03): best (the monitored validation's) or last (the last epoch's; EMA
    # weights for the EMA runs): B-CLIP's best was its first epoch, its EMA still half B's weights
    ck = str(cfg["deblend"].get("student_checkpoint") or "best")
    st.load_weights(str(d_run / f"student_{ck}.weights.h5"))
    st.trainable = False
    return st


# ----------------------------------------------------------------------------- warm start of a VAE
def init_dir(cfg, stage, s):
    # Finished run named by deblend.<stage>.init_from (None without it).
    name = s["model"].get("init_from")
    if not name:
        return None
    d = data.deblend_dir(cfg) / "runs" / str(name)
    if not (d / "DONE").exists():
        raise RuntimeError(f"deblend.{stage}.init_from: {d} is not a finished run (no DONE)")
    return d


def expand_input_channels(src_w, dst_w):
    # Weights of an embedder copied into the same embedder with more input channels (2026-11-29: the Rubin inverse
    # variances appended to the normalised fluxes): every weight copied, the first convolution's kernel padded with
    # zeros on its input-channel axis, so that the new channels do not change the function at the start.
    out, padded = [], 0
    for a, b in zip(src_w, dst_w):
        if a.shape == b.shape:
            out.append(a)
        elif a.ndim == 4 and a.shape[:2] == b.shape[:2] and a.shape[3] == b.shape[3] and b.shape[2] > a.shape[2]:
            z = np.zeros(b.shape, a.dtype)
            z[:, :, :a.shape[2], :] = a
            out.append(z)
            padded += 1
        else:
            raise ValueError(f"embedder weights of shapes {a.shape} and {b.shape} cannot be matched")
    if padded != 1:
        raise ValueError(f"expected one widened input convolution, found {padded}")
    return out


def expand_dense_inputs(src_w, dst_w, extra):
    # Weights of a dense stack copied into the same stack whose first layer takes `extra` more inputs, appended last
    # (C1 frame_offset, 2026-11-30: the two offsets after the embeddings in the fusion, after z in the VIS decoder):
    # the new kernel rows start at zero, so that the function is unchanged at the start.
    out, padded = [], 0
    for a, b in zip(src_w, dst_w):
        if a.shape == b.shape:
            out.append(a)
        elif a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[1] and b.shape[0] == a.shape[0] + int(extra):
            z = np.zeros(b.shape, a.dtype)
            z[:a.shape[0]] = a
            out.append(z)
            padded += 1
        else:
            raise ValueError(f"dense weights of shapes {a.shape} and {b.shape} cannot be matched")
    if padded != 1:
        raise ValueError(f"expected one widened input kernel, found {padded}")
    return out


def warm_start(cfg, stage, model, src, freeze_decoders, x0=None, check=None):
    # Copies every weight of the finished VAE run `src` (same stage) into the built `model`: the encoder's parts by
    # name (its new LatentResBlock, absent from the source, keeps its zero start), the decoders whole. A linear source
    # head copied into a non-linear one (MLPDiagGaussianHead) is turned into the same function (init_from_linear).
    # Returns the decoders, frozen when freeze_decoders. x0 (a batch) and check (a dict, rubin_vae / k1): the
    # posteriors and reconstructions of the source and of the warm-started model on x0, their largest differences
    # written into check (the run stops if the posteriors differ by more than 1e-4).
    d = int(model.encoder.head.d)
    # C1 with frame_offset from a C1 without it (2026-11-30): the two offset inputs of the fusion and of the VIS
    # decoder are new kernel rows at zero (expand_dense_inputs), every other weight copied.
    widen = stage == "c1" and getattr(model, "frame_offset", False) and \
        not c1_frame_offset(json.loads((src / "run.json").read_text())["settings"])
    if stage == "c1":
        s_src = json.loads((src / "run.json").read_text())["settings"]
        enc = load_joint_encoder(cfg, src, d, s_src)
        parts = ("r_embed", "e_embed", "fusion", "res", "head")
        decs = dict(dec_r=(model.dec_r, "dec_r", cfg), dec_e=(model.dec_e, "dec_e", None))
        n_r, b_r, n_e = sizes(cfg)
        shapes = dict(dec_r=(n_r, b_r), dec_e=(n_e, 1))
        if c1_frame_offset(s_src) != bool(getattr(model, "frame_offset", False)) and not widen:
            raise RuntimeError(f"deblend c1: init_from {src} was trained with frame_offset; the new run must be too")
    else:
        enc = (load_rubin_encoder if stage == "rubin_vae" else load_k1_encoder)(cfg, src, d)
        parts = ("embed", "res", "head")
        decs = dict(decoder=(model.decoder, "decoder", cfg if stage == "rubin_vae" else None))
        shapes = dict(decoder=(model.decoder.n, model.decoder.channels))
    copied = []
    for p in parts:
        a, b = getattr(enc, p, None), getattr(model.encoder, p, None)
        if a is not None and b is not None:
            if p == "head" and hasattr(b, "init_from_linear") and not hasattr(a, "init_from_linear"):
                b.init_from_linear(*a.dense.get_weights())
                copied.append("head (linear -> MLP, same function)")
            elif p == "embed" and getattr(model.encoder, "ivar_scale", None) is not None and \
                    getattr(enc, "ivar_scale", None) is None:
                b.set_weights(expand_input_channels(a.get_weights(), b.get_weights()))
                copied.append("embed (inverse-variance input channels at zero, same function)")
            elif p == "fusion" and widen:
                b.set_weights(expand_dense_inputs(a.get_weights(), b.get_weights(), 2))
                copied.append("fusion (frame-offset inputs at zero, same function)")
            else:
                b.set_weights(a.get_weights())
                copied.append(p)
    out = {}
    src_decs = {}
    for k, (dec, f, c) in decs.items():
        cd = 2 if (k == "dec_e" and stage == "c1" and not widen and getattr(model, "frame_offset", False)) else None
        src_dec = load_decoder(src / f"{f}_best.weights.h5", *shapes[k], d, c, cond_dim=cd)
        if k == "dec_e" and widen:
            dec.set_weights(expand_dense_inputs(src_dec.get_weights(), dec.get_weights(), 2))
        else:
            dec.set_weights(src_dec.get_weights())
        src_decs[k] = src_dec
        if freeze_decoders:
            dec.trainable = False
        out[k] = dec
    if x0 is not None and check is not None and stage == "c1":
        # The warm-started C1 against its source on x0: posteriors, both reconstructions (exact conservation of the
        # source's predictions, frame offsets included).
        c = x0.get("r_psf")
        off = x0.get("e_off") if getattr(model, "frame_offset", False) else None
        if getattr(model, "frame_offset", False) and off is None:
            raise RuntimeError("deblend c1: frame_offset but the batch has no e_off")
        mu_a, lv_a = (_n(v) for v in enc(x0["r_in"], x0["e_in"], cond=c, off=None if widen else off))
        mu_b, lv_b = (_n(v) for v in model.encoder(x0["r_in"], x0["e_in"], cond=c, off=off))
        ra, rb = _n(src_decs["dec_r"](mu_a, cond=c)), _n(model.dec_r(mu_b, cond=c))
        ea, eb = _n(src_decs["dec_e"](mu_a, cond=None if widen else off)), _n(model.dec_e(mu_b, cond=off))
        check.update(n=int(len(mu_a)), frame_offset_widened=bool(widen),
                     max_abs_mu=float(np.max(np.abs(mu_a - mu_b))),
                     max_abs_log_var=float(np.max(np.abs(lv_a - lv_b))),
                     max_abs_recon_r=float(np.max(np.abs(ra - rb))), max_abs_recon_e=float(np.max(np.abs(ea - eb))),
                     max_abs_recon_rel=float(max(np.max(np.abs(ra - rb)) / max(np.max(np.abs(ra)), 1e-30),
                                                 np.max(np.abs(ea - eb)) / max(np.max(np.abs(ea)), 1e-30))))
        print(f"deblend c1: warm-start check on {len(mu_a)} validation examples (frame offsets "
              f"{'new, at zero' if widen else 'as the source'}): max |d mu| {check['max_abs_mu']:.2e}, max |d log var| "
              f"{check['max_abs_log_var']:.2e}, max |d Rubin| {check['max_abs_recon_r']:.2e}, max |d VIS| "
              f"{check['max_abs_recon_e']:.2e} ({check['max_abs_recon_rel']:.2e} of the largest value)", flush=True)
        if max(check["max_abs_mu"], check["max_abs_log_var"]) > 1e-4 or check["max_abs_recon_rel"] > 1e-5:
            raise RuntimeError(f"deblend c1: the warm-started model differs from {src}: {check}")
    print(f"deblend {stage}: warm start from {src} (encoder parts {copied}, decoders {sorted(out)}"
          + (", frozen" if freeze_decoders else "") + ")", flush=True)
    if x0 is not None and check is not None and stage in ("rubin_vae", "k1"):
        k = "r" if stage == "rubin_vae" else "e"
        c = x0.get("r_psf") if k == "r" else None
        mu_a, lv_a = (np.asarray(ops.convert_to_numpy(v)) for v in enc(x0[f"{k}_in"], cond=c))
        wkw = {} if getattr(model.encoder, "ivar_scale", None) is None else dict(w=x0[f"{k}_w"])
        mu_b, lv_b = (np.asarray(ops.convert_to_numpy(v)) for v in model.encoder(x0[f"{k}_in"], cond=c, **wkw))
        dec_src = load_decoder(src / "decoder_best.weights.h5", *shapes["decoder"], d,
                               cfg if stage == "rubin_vae" else None)
        rec_a = np.asarray(ops.convert_to_numpy(dec_src(mu_a, cond=c)))
        rec_b = np.asarray(ops.convert_to_numpy(model.decoder(mu_b, cond=c)))
        check.update(n=int(len(mu_a)), max_abs_mu=float(np.max(np.abs(mu_a - mu_b))),
                     max_abs_log_var=float(np.max(np.abs(lv_a - lv_b))),
                     max_abs_recon=float(np.max(np.abs(rec_a - rec_b))),
                     max_abs_recon_rel=float(np.max(np.abs(rec_a - rec_b)) / max(np.max(np.abs(rec_a)), 1e-30)))
        print(f"deblend {stage}: warm-start check on {len(mu_a)} validation examples: max |d mu| "
              f"{check['max_abs_mu']:.2e}, max |d log var| {check['max_abs_log_var']:.2e}, max |d reconstruction| "
              f"{check['max_abs_recon']:.2e} ({check['max_abs_recon_rel']:.2e} of the largest value)", flush=True)
        if check["max_abs_mu"] > 1e-4 or check["max_abs_log_var"] > 1e-4:
            raise RuntimeError(f"deblend {stage}: the warm-started posteriors differ from {src}: {check}")
    return out


# ----------------------------------------------------------------------------- latent standardisation
def moments(mus, variances):
    # Mean and standard deviation per dimension of draws of Gaussian posteriors N(mu_i, diag var_i), computed
    # exactly (law of total variance: E[var] + Var[mu]) rather than from random draws, so that every run that needs
    # them gets the same numbers.
    mu, var = np.concatenate(mus), np.concatenate(variances)
    std = np.sqrt(var.mean(0) + mu.var(0))
    return dict(mean=mu.mean(0).tolist(), std=np.maximum(std, 1e-3).tolist(), n=int(len(mu)))


def _n(a):
    return np.asarray(ops.convert_to_numpy(a))


def shared_k1_stats(cfg, enc, d_k1, ds, n_batches=100):
    # Standardisation of the K1 latent shared by Runs A and B and all their seeds: posterior moments of K1 on the
    # first n_batches training batches of the stage (balanced D2 / D1 with the replay), computed by the first run
    # that needs them and written next to the campaign (deblend/latent_stats/), keyed by the K1 run and its
    # weights; every later run reads that file. (The batches come from the stage's own loader: a second D2 loader
    # would hold a second in-memory copy of D2.)
    from ..ml.debvader_bridge import weights_fingerprint
    # (the number of batches is in the key: deblend-bench asks for one batch and must not set the campaign's file)
    p = data.deblend_dir(cfg) / "latent_stats" / \
        f"k1_{Path(d_k1).name}_{weights_fingerprint(enc)}_b{int(n_batches)}.json"
    if p.exists():
        return json.loads(p.read_text())
    mus, vs = [], []
    for i in range(min(len(ds), int(n_batches))):
        x, _ = ds[i]
        for key in ("d2_e_in", "d1_e_in", "e_in"):
            if key in x:
                mu, lv = enc(x[key], training=False)
                mus.append(_n(mu))
                vs.append(np.exp(_n(lv)))
    s = dict(moments(mus, vs), source=dict(k1_run=str(d_k1), batches=int(min(len(ds), int(n_batches))),
                                           what="K1 posterior moments on the training batches of the first "
                                                "student (D2 and D1 replay)"))
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        data._write_json_atomic(p, s)
    # Two runs started together: both use the file that stayed.
    return json.loads(p.read_text())


def c3_stats(br, enc, ds, n_batches):
    # Moments of the two targets of C3 on mixed train batches: the C2 teacher r (full covariance: its diagonal) on
    # D2, q_A of C1 on D1.
    mus, vs = [], []
    for i in range(min(len(ds), int(n_batches))):
        x, _ = ds[i]
        mu, L = br.teacher(x["d2_x_in"], x["d2_e_in"], cond=x.get("d2_x_psf"))
        mus.append(_n(mu))
        vs.append((_n(L) ** 2).sum(-1))
        if "d1_r_in" in x:
            mu, lv = enc(x["d1_r_in"], x["d1_e_in"], cond=x.get("d1_r_psf"))
            mus.append(_n(mu))
            vs.append(np.exp(_n(lv)))
    return dict(moments(mus, vs), what="C2 teacher on D2 and C1 q_A on D1, mixed train batches")


# ----------------------------------------------------------------------------- fixed validation draws
def val_noise(stage, s):
    # Draws of the validation batches, fixed per object (data.fixed_draws), by half of a batch: {"d2": spec,
    # "d1": spec} (a D1-only stage uses "d1").
    d, m = s["d"], s["model"]
    if stage == "rubin_vae" and m.get("factorized"):
        return dict(d1=dict(eps_z=("normal", (d,)), eps_a=("normal", (int(m.get("amp_bands", 6)),))))
    if stage in ("rubin_vae", "k1", "k2", "c1", "k12", "k2f"):
        return dict(d1=dict(eps_z=("normal", (d,))))
    if stage in ("k1d", "k1s", "dvg"):
        return dict(d2=dict(eps_z=("normal", (d,))), d1=dict(eps_z=("normal", (d,))))
    if stage in ("A", "a2"):
        sp = dict(eps_t=("normal", (d,)), a_masks=("uniform", (int(m.get("val_draws", 32)), int(m.get("embed", 128)))))
        return dict(d2=sp, d1=sp)
    if stage == "hr1a":
        sp = dict(eps_c=("normal", (d,)), eps_r=("normal", (int(m.get("d_r", 32)),)))
        return dict(d2=sp, d1=sp)
    if stage == "norecon":
        M = int(m.get("val_triplets", 8))
        sp = dict(cfm_u=("uniform", (M,)), cfm_z0=("normal", (M, 2)))
        return dict(d2=sp, d1=sp)
    if stage in ("B", "c3", "b2", "b3", "boracle", "bclip", "bjac", "bherm", "bes", "battn"):
        M = int(m.get("val_triplets", 8))
        sp = dict(cfm_eps=("normal", (M, d)), cfm_u=("uniform", (M,)), cfm_z0=("normal", (M, d)))
        return dict(d2=sp, d1=sp)
    if stage == "c2":
        return dict(d2=dict(eps_r=("normal", (d,))))
    return {}


# ----------------------------------------------------------------------------- stage builders
def _loaders(cfg, s, which, seed, workers=None, noise=None):
    tr = s["train"]
    bs = int(tr["batch_size"])
    w = workers or tr.get("workers", 4)
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK") or 8) if w == "auto" else int(w)
    g = int(tr.get("gpus", 1) or 1)
    blk = tr.get("read_block", 1)
    kw = dict(workers=workers, use_multiprocessing=False, max_queue_size=8,
              block=blk if blk == "auto" else int(blk or 1))
    noise = noise or {}
    # Validation loaders read with the same threads as the training ones (2026-11-29: they had one, and the end of
    # every epoch of dbl2_rubin_vae_flat8 left the GPU at ~20 % for ~2.5 min while 20 000 val galaxies were read from
    # Lustre). Same batches in the same order (no `block`: validation rows keep their order), so the same results.
    vkw = {k: v for k, v in kw.items() if k != "block"}
    shp = s["model"].get("aux") == "shape" or bool(s["model"].get("shape_targets"))
    geo = bool(s["model"].get("geometry"))
    # the whole D2 VIS scene (hrdata.d2_items: e_in = central + companion, foreign sources sky-filled): HR-VAE, K1'
    # (its D2 input) and B' (teacher_input scene: its D2 teacher targets K1'(whole blend))
    hr = s["stage"] in ("hr1a", "k1d", "bclip", "k1s", "battn") or str(s["model"].get("teacher_input", "central")) == "scene"
    # B-CLIP (2026-12-03): the D2 loaders also give B's masked-central teacher input, the contrastive groups and the
    # validation views; the VIS scene with or without the foreign sources (deblend.bclip.mask_foreign, default false:
    # the whole scene, as the Rubin blend sees it)
    clip = s["stage"] in ("bclip", "battn")
    # K2'-Shape / -Moments (2026-12-03): the catalogue S/N_i of every D1 example (the morphological term's selection)
    d1kw = dict(extra_meta=("snr_i",)) if s["stage"] == "k2f" else {}
    ckw = dict(clip=True, mask_foreign=bool(s["model"].get("mask_foreign", False))) if clip else {}
    if s["stage"] == "battn":
        # B-Attention-CLIP (2026-12-03): the individual recentred VIS views of the central and of its companion
        ckw.update(cviews=True, view_half=int(s["model"].get("view_half", 31)))
    from . import geometry as geo_
    if which == "d1":
        cols = tuple(data.train_columns(cfg, "d1")) + (data.SHAPE_COLUMNS if shp else ()) + \
            (geo_.D1_COLUMNS if geo else ()) + (("snr_i",) if d1kw else ())
        vmin = tr.get("val_min_snr")
        if vmin is not None:
            cols = tuple(cols) + ("snr_i",)
        st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
        keep, info = data.d1_keep(cfg, st.meta)
        if info:
            print(f"D1 selection (deblend.d1_selection): {info}")
        if vmin is not None:
            # val_min_snr: validation on val_max_examples val galaxies at S/N_i >= val_min_snr (a short run judged
            # where the shapes are reliable), a fixed random choice; their draws are fixed per row as always.
            cand = np.flatnonzero((st.meta["split"] == "val").to_numpy() & keep &
                                  (st.meta["snr_i"].to_numpy(float) >= float(vmin)))
            n = int(tr.get("val_max_examples") or len(cand))
            vidx = np.sort(np.random.default_rng(seed).choice(cand, min(n, len(cand)), replace=False))
            print(f"validation: {len(vidx)} val galaxies at S/N_i >= {float(vmin):g}")
        else:
            vidx = validation_indices(st.meta, "val", tr.get("val_max_examples"), seed)
        if vidx is not None:
            vidx = vidx[keep[vidx]]
        elif g > 1:
            vidx = np.flatnonzero((st.meta["split"] == "val").to_numpy() & keep)
        vidx = _trim(vidx, g)
        fields = s.get("fields", ("rubin", "euclid"))
        pool = s.get("mask_pool")
        prob = float(s["model"].get("mask_augment_prob", 0.0))
        return (data.D1Batches(cfg, "train", bs, True, seed, fields=fields, mask_pool=pool, mask_prob=prob,
                               meta_columns=cols, shape_targets=shp, geometry=geo, hr=hr, **d1kw, **kw),
                data.D1Batches(cfg, "val", bs, False, seed, indices=vidx, fields=fields, meta_columns=cols,
                               val_noise=noise.get("d1"), shape_targets=shp, geometry=geo, hr=hr, **d1kw, **vkw))
    if which == "d2":
        cols = tuple(data.train_columns(cfg, "d2")) + (data.SHAPE_COLUMNS if shp else ()) + \
            (geo_.D2_COLUMNS if geo or hr else ()) + (("euclid_subpixel_dx", "euclid_subpixel_dy") if hr else ()) +             (("tract", "patch", "x_tract", "y_tract") if clip else ())
        cols = tuple(dict.fromkeys(cols))
        f2 = tuple(s.get("d2_fields", ("blend", "euclid")))
        st = data.Store(cfg.dataset_dir("d2"), cols, shared=True)
        keep, info = data.d2_keep(cfg, st.meta)
        print(f"D2 selection (deblend.d2_selection): {info or 'none'}")
        rows = data.d2_rows(st.meta, "val", cfg["deblend"]["d2_centering"], keep)
        mx = tr.get("val_max_examples")
        if mx and len(rows) > int(mx):
            rows = np.sort(np.random.default_rng(seed).choice(rows, int(mx), replace=False))
        ps = s.get("pseudo") or {}
        # Gaussian DebVAder (2026-12-06): the pseudo-GT readers, whether the images are read, whether D4 is applied;
        # eligible: the rows kept by deblend.dvg.max_masked_ap_frac (train and val), the others left in D2
        dv = s.get("_dvg") or {}
        gkw = (lambda sp: dict(pseudo_gt=dv["pseudo_gt"][sp], pgt_images=dv["images"])) if dv else (lambda sp: {})
        tkw = {}
        if dv.get("eligible") is not None:
            rows = rows[np.isin(rows, dv["eligible"]["val"])]
            r_tr = data.d2_rows(st.meta, "train", cfg["deblend"]["d2_centering"], keep)
            tkw = dict(indices=r_tr[np.isin(r_tr, dv["eligible"]["train"])])
        rows = _trim(rows, g)
        return (data.D2Batches(cfg, "train", bs, True, seed, fields=f2, meta_columns=cols, shape_targets=shp,
                               geometry=geo, pseudo=ps.get("train"), hr=hr, augment=dv.get("augment", True),
                               **gkw("train"), **tkw, **ckw, **kw),
                data.D2Batches(cfg, "val", bs, False, seed, indices=rows, fields=f2, meta_columns=cols,
                               val_noise=noise.get("d2"), shape_targets=shp, geometry=geo, pseudo=ps.get("val"),
                               hr=hr, **gkw("val"), **ckw, **vkw))
    if which == "mixed":
        # Balanced D2 / D1 batches (deblend.<stage>.d1_batch_size, default = batch_size): an epoch is one pass
        # over D2; the D1 batch of step i is batch i of D1's own order, reshuffled at every epoch.
        b1 = int(s["model"].get("d1_batch_size", bs))
        d2_tr, d2_va = _loaders(cfg, s, "d2", seed, workers, noise)
        s1 = dict(s, train=dict(tr, batch_size=b1))
        d1_tr, d1_va = _loaders(cfg, s1, "d1", seed + 1, workers, noise)
        mkw = {k: v for k, v in kw.items() if k != "block"}
        return data.Mixed(d2_tr, d1_tr, **mkw), data.Mixed(d2_va, d1_va, **mkw)
    raise ValueError(which)


def inherit_encoder(stage, m, s_src, src):
    # C2 and C3 take the embedder architecture of the run they start from (C1, C2); recorded in their own settings
    # (run.json) so that their reloads follow it. A different explicit deblend.<stage>.encoder is an error.
    a = str(s_src["model"].get("encoder") or "conv")
    if m.get("encoder") not in (None, a):
        raise RuntimeError(f"deblend.{stage}.encoder {m.get('encoder')!r} differs from {src}'s {a!r}")
    m["encoder"] = a


def build_dvg(cfg, s, seed, deps, noise):
    # Gaussian DebVAder on real D2 blends with K2 pseudo ground truths (2026-12-06, Anna; docs/pseudo_gt_debvader.md
    # section 5; models.RunDVGModel). deblend.dvg:
    #   pseudo_gt_tag   the generated pseudo-GT (scripts/inspect/pseudo_gt.py), required
    #   decoder         auto (the pseudo-GT's: K2 for Option K, the Rubin VAE's for Option R, checked by fingerprint) |
    #                   rubin_vae | k2. 2026-12-06 evening (Anna's baseline): the K2 images (Option K generation,
    #                   --subpixel rubin) as image targets of B = the Rubin VAE encoder + its frozen decoder; the
    #                   stored latents (K1 space) are then traceability only: image loss and stored images required
    #   max_masked_ap_frac   eligibility (default 0.15): rows whose masked VIS pixel fraction in the aperture is larger
    #                   are left out of training and validation (counted in run.json, kept in D2)
    #   loss            image (a) | latent (b) | both; lambda_latent (both), beta (image term, default 1),
    #                   analytic (Option K only: KL(q_K1 || q) instead of the NLL of the stored draw)
    #   init            rubin_vae (the whole Rubin VAE encoder; Option R default) | trunk (its embedding, a new head;
    #                   Option K default: the head maps into another latent space) | scratch
    #   weight_d1       D1 replay (true isolated Rubin, image term), 0 = none (default); weight_d2 (default 1)
    #   augment         D4 on D2 (default true), applied only with the image loss on stored images
    #   monitor_batches, panel_every   the DVGMonitor callback (dvg.py)
    from . import pseudo_gt as pg
    n_r, b_r, _ = sizes(cfg)
    d, m = s["d"], s["model"]
    tag = m.get("pseudo_gt_tag")
    if not tag:
        raise RuntimeError("deblend.dvg.pseudo_gt_tag is required (the folder under <deblend>/pseudo_gt/)")
    loss = str(m.get("loss", "latent"))
    if loss not in RunDVGModel.LOSSES:
        raise ValueError(f"deblend.dvg.loss {loss!r}: one of {RunDVGModel.LOSSES}")
    readers = {sp: pg.PseudoGT(cfg, tag, sp, images=loss != "latent") for sp in ("train", "val")}
    opt_ = readers["train"].option
    if readers["val"].option != opt_ or (m.get("option") and str(m["option"]).upper() != opt_):
        raise RuntimeError(f"deblend.dvg.option {m.get('option')!r} vs the pseudo-GT's {opt_!r}")
    m["option"] = opt_
    rd_rv = deps["rubin_vae"]
    dname = str(m.get("decoder") or "auto")
    if dname == "auto":
        dname = "k2" if opt_ == "K" else "rubin_vae"
    if dname not in ("k2", "rubin_vae"):
        raise ValueError(f"deblend.dvg.decoder {m.get('decoder')!r}: auto, k2 or rubin_vae")
    m["decoder"] = dname
    # the stored latents are in the frozen decoder's space only when it is the pseudo-GT's own decoder
    latent_match = (dname == "k2") == (opt_ == "K")
    m["latent_targets_valid"] = latent_match
    dec = load_decoder((deps["k2"] if dname == "k2" else rd_rv) / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    if latent_match:
        for r in readers.values():
            r.check(dec)
    else:
        if loss != "image":
            raise RuntimeError(f"deblend.dvg: decoder {dname} with Option {opt_} pseudo-GT: the stored latents are "
                               "not in its space, only loss: image is possible")
        if not all(r.has_images for r in readers.values()):
            raise RuntimeError(f"{tag}: decoder {dname} with Option {opt_}: the targets must be the stored images "
                               "(generate with --images all)")
    if opt_ == "K" and loss != "latent" and readers["train"].info.get("subpixel", "none") != "none" and \
            not readers["train"].has_images:
        # without stored images the target would be K2(z_k) decoded here, without the sub-pixel translation
        raise RuntimeError(f"{tag}: Option K with a sub-pixel correction needs the stored train images for an "
                           "image loss")
    # B's encoder: the Rubin VAE encoder's architecture (recorded for the reloads)
    m.update(encoder=encoder_of(rd_rv), head_hidden=head_hidden_of(rd_rv), latent_res_hidden=res_hidden_of(rd_rv),
             embed_proj=embed_proj_of(rd_rv), ivar_scale=ivar_scale_of(rd_rv))
    encoder = ImageEncoder(d, res_hidden=m["latent_res_hidden"], arch=m["encoder"], head_hidden=m["head_hidden"],
                           side="rubin", proj=m["embed_proj"], ivar_scale=m["ivar_scale"], name="encoder")
    wkw = {} if m["ivar_scale"] is None else dict(w=ops.ones((1, n_r, n_r, b_r)))
    encoder(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg), **wkw)
    init = str(m.get("init") or ("rubin_vae" if dname == "rubin_vae" else "trunk"))
    m["init"] = init
    if init in ("rubin_vae", "trunk"):
        src = load_rubin_encoder(cfg, rd_rv, d)
        if init == "rubin_vae":
            encoder.set_weights(src.get_weights())
        else:
            encoder.embed.set_weights(src.embed.get_weights())
            if encoder.res is not None:
                encoder.res.set_weights(src.res.get_weights())
        s["init_from_run"] = str(rd_rv)
    elif init != "scratch":
        raise ValueError(f"deblend.dvg.init {init!r}: rubin_vae, trunk or scratch")
    encoder.trainable = True
    aug = loss == "image" and readers["train"].has_images and bool(m.get("augment", True))
    m["augment_d2"] = aug
    w_d1 = float(m.get("weight_d1", 0.0))
    thr = m.get("max_masked_ap_frac", 0.15)
    elig = {sp: r.eligible(thr) for sp, r in readers.items()}
    s["eligibility"] = dict(max_masked_ap_frac=thr, **{
        sp: dict(generated=int(len(r.rows)), eligible=int(len(elig[sp])),
                 excluded=int(len(r.rows) - len(elig[sp])), not_measured=int(np.isnan(r.frac_ap).sum()))
        for sp, r in readers.items()})
    print(f"dvg eligibility (masked VIS aperture pixels <= {thr}): {s['eligibility']}", flush=True)
    s["_dvg"] = dict(pseudo_gt=readers, augment=aug, images=loss != "latent", eligible=elig)
    s["fields"], s["d2_fields"] = ("rubin",), ("blend",)
    loaders = _loaders(cfg, s, "mixed" if w_d1 > 0 else "d2", seed, noise=noise)
    s.pop("_dvg")
    for ld, sp in zip(loaders, ("train", "val")):
        d2 = ld.a if isinstance(ld, data.Mixed) else ld
        miss = int((~np.isin(d2.rows_all, readers[sp].rows)).sum())
        if miss:
            raise RuntimeError(f"{miss} D2 {sp} rows have no pseudo-GT in {tag} (another D2 selection?)")
    s["pseudo_gt"] = {sp: {k: v for k, v in r.info.items() if k != "environment"} for sp, r in readers.items()}
    s["_dvg_readers"] = readers
    model = RunDVGModel(encoder, dec, data.load_norm_stats(cfg)["rubin"]["scale"], loss, float(m.get("beta", 1.0)),
                        float(m.get("lambda_latent", 1.0)), bool(m.get("analytic", False)), w_d1,
                        float(m.get("weight_d2", 1.0)), seed, k1_space=dname == "k2" and opt_ == "K",
                        latent_targets=latent_match, name="run_dvg")
    return model, loaders, dict(dec=dec), dict(encoder=encoder)


def build(cfg, stage, s, seed, deps):
    n_r, b_r, n_e = sizes(cfg)
    stats = data.load_norm_stats(cfg)
    sr, se = stats["rubin"]["scale"], stats["euclid"]["scale"]
    d, m = s["d"], s["model"]
    frozen, subs = {}, {}
    if stage in ("b2", "b3", "boracle", "norecon", "bclip", "bjac", "bherm", "bes", "battn"):
        # B2 / B3 (and B-Oracle, NoRecon-CFM: 2026-12-01) take B's architecture, data and validation settings from dbl3_runB's run.json (before the validation
        # draws are set: the same fixed triplets as B, so that its start validates exactly as B's best checkpoint)
        s_b = json.loads((deps["B"] / "run.json").read_text())["settings"]
        for k in ("context", "hidden", "time_dim", "encoder", "standardise", "stats_batches", "replay", "lambda_replay",
                  "ema", "val_triplets", "d1_batch_size"):
            if k in s_b["model"]:
                if k in m and m[k] != s_b["model"][k] and k in ("context", "hidden", "time_dim", "encoder"):
                    raise RuntimeError(f"deblend.b2.{k} {m[k]!r} differs from B's {s_b['model'][k]!r}")
                m.setdefault(k, s_b["model"][k])
    if stage == "dvreal":
        # DebVAder-Real takes A's backbone architecture and standardisation (its latent head is A's)
        s_a = json.loads((deps["A"] / "run.json").read_text())["settings"]
        for k in ("embed", "encoder", "standardise"):
            if k in s_a["model"]:
                m.setdefault(k, s_a["model"][k])
    if stage == "a2":
        # A2 takes A's architecture, draws, data and validation settings from dbl3_runA's run.json (before the
        # validation draws are set: A's fixed masks, so that its start validates as A's best on the latent term)
        s_a = json.loads((deps["A"] / "run.json").read_text())["settings"]
        for k in ("embed", "dropout", "draws", "val_draws", "encoder", "standardise", "stats_batches", "replay",
                  "lambda_replay", "d1_batch_size"):
            if k in s_a["model"]:
                if k in m and m[k] != s_a["model"][k] and k in ("embed", "dropout", "draws", "encoder"):
                    raise RuntimeError(f"deblend.a2.{k} {m[k]!r} differs from A's {s_a['model'][k]!r}")
                m.setdefault(k, s_a["model"][k])
    noise = val_noise(stage, s)
    replay = "mixed" if m.get("replay", True) else "d2"
    if stage == "rubin_vae" and m.get("factorized"):
        # Factorised amplitude / morphology Rubin VAE (2026-11-29): A_ref and the amplitude head from the source
        # run (deblend.rubin_vae.init_from) on the first train batches; see factorized_amp_init.
        s["fields"] = ("rubin",)
        loaders = _loaders(cfg, s, "d1", seed, noise=noise)
        src = init_dir(cfg, stage, s)
        if src is None:
            raise RuntimeError("deblend.rubin_vae.factorized needs init_from (the flat8 + MLP run)")
        a_ref, amp_init = factorized_amp_init(cfg, src, loaders[0], int(m.get("amp_init_batches", 16)))
        m["amp_ref"] = [float(v) for v in a_ref]
        s["amp_init"] = {k: v for k, v in amp_init.items() if not k.startswith("_")}
        model = FactorizedRubinVAE(n_r, b_r, sr, a_ref, d, seed, head_hidden=int(m.get("head_hidden") or 128),
                                   prior_hidden=int(m.get("prior_hidden", 64)), name="rubin_vae")
        subs = dict(encoder=model.encoder, decoder=model.decoder, amp_head=model.amp_head, amp_prior=model.amp_prior)
        s["_amp_init"] = amp_init
    elif stage == "rubin_vae":
        s["fields"] = ("rubin",)
        if m.get("ivar_input"):
            m["ivar_scale"] = data.load_ivar_stats(cfg)["scale"]      # recorded in run.json for the reloads
        model = ImageVAE("rubin", n_r, b_r, sr, d, float(m.get("beta", 1.0)), seed,
                         int(m.get("latent_res_hidden") or 0), str(m.get("encoder") or "conv"),
                         head_hidden=int(m.get("head_hidden") or 0), proj=int(m.get("embed_proj") or 0),
                         ivar_scale=m.get("ivar_scale") if m.get("ivar_input") else None,
                         encoder_extra_every=int(m.get("encoder_extra_every") or 0), name="rubin_vae")
        subs = dict(encoder=model.encoder, decoder=model.decoder)
        loaders = _loaders(cfg, s, "d1", seed, noise=noise)
    elif stage == "k1":
        s["fields"] = ("euclid",)
        if float(m.get("mask_augment_prob", 0.0)) > 0:
            s["mask_pool"] = data.d2_mask_pool(cfg, int(m.get("mask_pool_size", 5000)), seed)
        model = ImageVAE("euclid", n_e, 1, se, d, float(m.get("beta", 1.0)), seed,
                         int(m.get("latent_res_hidden") or 0), str(m.get("encoder") or "conv"),
                         head_hidden=int(m.get("head_hidden") or 0), proj=int(m.get("embed_proj") or 0), name="k1")
        subs = dict(encoder=model.encoder, decoder=model.decoder)
        loaders = _loaders(cfg, s, "d1", seed, noise=noise)
    elif stage == "k1d":
        # K1' (2026-12-02, Anna): K1's architecture and settings on mixed batches, D2 whole VIS blend -> masked
        # central, D1 isolated -> isolated (models.K1DModel); Euclid only on both halves
        s["fields"], s["d2_fields"] = ("euclid",), ("euclid",)
        model = K1DModel(n_e, se, d, float(m.get("beta", 1.0)), seed, int(m.get("latent_res_hidden") or 0),
                         str(m.get("encoder") or "conv"), head_hidden=int(m.get("head_hidden") or 0),
                         proj=int(m.get("embed_proj") or 0), weight_d2=float(m.get("weight_d2", 0.5)), name="k1d")
        subs = dict(encoder=model.encoder, decoder=model.decoder)
        loaders = _loaders(cfg, s, "mixed", seed, noise=noise)
    elif stage == "k1s":
        # K1'-Shape (2026-12-03, Anna): K1' (deblend.runs.k1d) from its best checkpoint, encoder and decoder trained
        # on K1''s two tasks, batches and loss weights, plus lambda_morph x the raw VIS morphological term against
        # the observed VIS of each half (models.K1DShapeModel). lambda_morph: a number fixes it, null calibrates it
        # once (lambda_target_ratio x |g_elbo| / |g_morph| on the encoder, aux_init). K1''s settings (beta, weight_d2,
        # D1 batch size, architecture) are read from its run.json; deblend.k1s overrides only what it sets.
        s_k1d = json.loads((deps["k1d"] / "run.json").read_text())["settings"]["model"]
        for k in ("beta", "weight_d2", "d1_batch_size", "encoder", "embed_proj", "head_hidden", "latent_res_hidden"):
            if k in s_k1d and k not in m:
                m[k] = s_k1d[k]
        s["fields"], s["d2_fields"] = ("euclid",), ("euclid",)
        enc = load_k1_encoder(cfg, deps["k1d"], d)
        dec = load_decoder(deps["k1d"] / "decoder_best.weights.h5", n_e, 1, d)
        lam = m.get("lambda_morph")
        # K1'-Shape-PSF (2026-12-03): estimator psf = PSF-corrected distortions with the mean real VIS PSF (the
        # median of the true VIS PSFs of psf_bench/eval/vis_psf_eval.npz, or deblend.k1s.vis_psf_file), written to
        # <run>/vis_mean_psf.npz; per_half: one calibrated weight per half
        psf_cov = None
        if str(m.get("estimator", "raw")) == "psf":
            from . import shape_proxy as sp_
            pf = Path(m.get("vis_psf_file") or Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval" /
                      "vis_psf_eval.npz")
            mpsf, psf_cov, n_psf = sp_.vis_mean_psf(pf, float(m.get("sigma_w", 6.0)))
            s["vis_mean_psf"] = dict(file=str(pf), n=n_psf, cov=psf_cov.tolist())
            if s.get("_run_dir"):
                np.savez(Path(s["_run_dir"]) / "vis_mean_psf.npz", psf=mpsf, cov=psf_cov, n=n_psf)
            print(f"deblend k1s: PSF-corrected term, mean real VIS PSF of {n_psf} PSFs ({pf}), covariance "
                  f"{np.round(psf_cov, 4).tolist()} px^2", flush=True)
        elif str(m.get("estimator", "raw")) != "raw":
            raise ValueError("deblend.k1s.estimator must be raw or psf")
        lh = m.get("lambda_morph_halves") or {}
        model = K1DShapeModel(enc, dec, se, d, float(m.get("beta", 1.0)), seed, float(m.get("weight_d2", 0.5)),
                              str(m.get("kind", "shape")), float(m.get("sigma_w", 6.0)),
                              float(m.get("morph_min_snr", 20.0)), float(m.get("morph_max_masked", 0.5)),
                              0.0 if lam is None else float(lam), psf_cov=psf_cov,
                              min_res=float(m.get("morph_min_res", 0.0)), per_half=bool(m.get("per_half", False)),
                              lambda_d2=float(lh.get("d2", 0.0)), lambda_d1=float(lh.get("d1", 0.0)), name="k1s")
        subs = dict(encoder=enc, decoder=dec)
        loaders = _loaders(cfg, s, "mixed", seed, noise=noise)
        s["init_from_run"] = str(deps["k1d"])
    elif stage == "k12":
        # Joint fine-tuning of the teacher (2026-11-30): K1's encoder and K2's Rubin decoder from their best
        # checkpoints (read only: this run writes its own weights), K1's VIS decoder frozen.
        enc = load_k1_encoder(cfg, deps["k1"], d)
        dec_e = load_decoder(deps["k1"] / "decoder_best.weights.h5", n_e, 1, d)
        dec_r = load_decoder(deps["k2"] / "decoder_best.weights.h5", n_r, b_r, d, cfg)
        model = K12Model(enc, dec_e, dec_r, sr, se, float(m.get("beta", 1.0)), seed,
                         weight_e=float(m.get("weight_e", 1.0)), name="k12")
        frozen, subs = dict(dec_e=dec_e), dict(encoder=model.encoder, dec_r=model.dec_r)
        loaders = _loaders(cfg, s, "d1", seed, noise=noise)
        s["init_from_run"] = str(deps["k1"])          # validation before the first update (start_val.json)
    elif stage == "k2":
        enc = load_k1_encoder(cfg, deps["k1"], d)
        model = K2Model(enc, n_r, b_r, sr, seed, name="k2")
        frozen, subs = dict(k1_encoder=enc), dict(decoder=model.decoder)
        loaders = _loaders(cfg, s, "d1", seed, noise=noise)
    elif stage == "k2f":
        # K2'-Shape / K2'-Moments (2026-12-03, Anna): the K2 decoder (deblend.runs.k2, K2' here) from its best
        # checkpoint, trained, its NLL on D1 as K2 plus the morphological term (models.K2FTModel); the K1 encoder
        # (deblend.runs.k1, K1' here) frozen. lambda_morph: a number fixes it, null calibrates it once
        # (lambda_target_ratio x |g_rec| / |g_morph| on the decoder, aux_init).
        enc = load_k1_encoder(cfg, deps["k1"], d)
        dec = load_decoder(deps["k2"] / "decoder_best.weights.h5", n_r, b_r, d, cfg)
        dec.trainable = True
        lam = m.get("lambda_morph")
        model = K2FTModel(enc, dec, sr, str(m.get("kind", "shape")), list(cfg["rubin"]["bands"]).index("i"),
                          float(m.get("sigma_w", 3.0)), float(m.get("morph_min_snr", 50.0)),
                          0.0 if lam is None else float(lam), seed, name="k2f")
        frozen, subs = dict(k1_encoder=enc), dict(decoder=dec)
        loaders = _loaders(cfg, s, "d1", seed, noise=noise)
        s["init_from_run"] = str(deps["k2"])
    elif stage in ("A", "B"):
        enc = load_k1_encoder(cfg, deps["k1"], d)
        if str(m.get("teacher_input", "central")) not in ("central", "scene"):
            raise ValueError(f"deblend.{stage}.teacher_input must be central or scene")
        # teacher_input scene (B', 2026-12-02): the D2 teacher reads the whole VIS blend (d2_e_in from
        # hrdata.d2_items) instead of the masked central; the D1 replay is unchanged
        print(f"deblend {stage}: teacher input on D2 = {m.get('teacher_input', 'central')}", flush=True)
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        st_ = shared_k1_stats(cfg, enc, deps["k1"], loaders[0], int(m.get("stats_batches", 100))) \
            if m.get("standardise", True) else None
        lam = float(m.get("lambda_replay", 1.0))
        if stage == "A":
            model = RunAModel(enc, d, int(m.get("embed", 128)), float(m.get("dropout", 0.1)),
                              int(m.get("draws", 8)), st_, lam, seed, str(m.get("encoder") or "conv"), name="run_a")
        else:
            model = RunBModel(enc, d, int(m.get("context", 128)), tuple(m.get("hidden", [128, 128])), st_, seed,
                              int(m.get("time_dim", 0)), lam, str(m.get("encoder") or "conv"), name="run_b")
        frozen, subs = dict(k1_encoder=enc), dict(student=model.student)
        s["latent_stats"] = st_
    elif stage == "b2":
        # B2 (2026-11-30): Run B's student (backbone + CFM field) from B's best checkpoint, trainable, with B's
        # architecture, latent standardisation and data settings; an auxiliary Dense(d) head on its PSF-conditioned
        # embedding, decoded by the frozen K1 VIS and K2 Rubin decoders (models.RunB2Model). The head starts from a
        # ridge of the teacher mean on the embedding, the loss weights from the backbone gradient norms (aux_init).
        # (B's settings were merged into m at the top of build: the validation draws follow them)
        enc = load_k1_encoder(cfg, deps["k1"], d)
        dec_e = load_decoder(deps["k1"] / "decoder_best.weights.h5", n_e, 1, d)
        dec_r = load_decoder(deps["k2"] / "decoder_best.weights.h5", n_r, b_r, d, cfg)
        stats_b = json.loads((deps["B"] / "latent_stats.json").read_text())
        student = _cfm_student(m, d, stats_b)
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        student.load_weights(str(deps["B"] / "student_best.weights.h5"))
        student.trainable = True
        aux = AuxHead(d, name="aux_head")
        m["aux"] = "recon"
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        model = RunB2Model(enc, student, aux, dec_e, dec_r, se, sr, stats_b, float(m.get("lambda_replay", 1.0)),
                           seed=seed, name="run_b2")
        frozen, subs = dict(k1_encoder=enc, dec_e=dec_e, dec_r=dec_r), dict(student=student, aux=aux)
        s["latent_stats"] = stats_b
        s["init_from_run"] = str(deps["B"])
    elif stage == "bclip":
        # B-CLIP / B-FT (2026-12-03, Anna): B's student (backbone + CFM field) from B's best checkpoint, trainable,
        # B's architecture, standardisation, data, replay and targets (the frozen K1 on the masked central); the
        # contrastive heads on the backbone's feature map and on the frozen K1' trunk's VIS feature map
        # (models.RunBClipModel). lambda_clip: a number fixes it (0: B-FT, the control), null calibrates it once from
        # the backbone gradient norms (lambda_target_ratio x |g_cfm| / |g_clip|, aux_init).
        enc = load_k1_encoder(cfg, deps["k1"], d)
        k1d = load_k1_encoder(cfg, deps["k1d"], d)
        stats_b = json.loads((deps["B"] / "latent_stats.json").read_text())
        student = _cfm_student(m, d, stats_b)
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        student.load_weights(str(deps["B"] / "student_best.weights.h5"))
        student.trainable = True
        heads = ClipHeads(int(m.get("proj_dim", 128)), float(m.get("temperature", 0.07)), name="clip_heads")
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        lam = m.get("lambda_clip")
        model = RunBClipModel(enc, student, k1d.embed, heads, stats_b, float(m.get("lambda_replay", 1.0)),
                              0.0 if lam is None else float(lam), float(m.get("fn_radius_px", 30.0)), seed=seed,
                              name="run_bclip")
        frozen, subs = dict(k1_encoder=enc, k1d_encoder=k1d), dict(student=student, clip_heads=heads)
        s["latent_stats"] = stats_b
        s["init_from_run"] = str(deps["B"])
    elif stage == "battn":
        # B-Attention / B-Attention-CLIP (2026-12-03, Anna): B's student from B's best checkpoint (backbone, embedding
        # and field copied exactly) with the residual central attention (models.AttnCFMStudent, its output at zero:
        # the start is B), trainable; B's settings, data, replay and targets (frozen K1 on the masked central); the
        # contrastive heads on the attention's central representation and on the frozen K1' trunk's maps of the
        # individual recentred VIS views (models.RunBAttnModel). lambda_cclip: 0 = B-Attention (the attention alone),
        # null = calibrated once from the backbone gradient norms (lambda_target_ratio x |g_cfm| / |g_cclip|).
        m["attention"] = True
        enc = load_k1_encoder(cfg, deps["k1"], d)
        k1d = load_k1_encoder(cfg, deps["k1d"], d)
        stats_b = json.loads((deps["B"] / "latent_stats.json").read_text())
        plain = _cfm_student(dict(m, attention=False), d, stats_b)
        plain(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        plain.load_weights(str(deps["B"] / "student_best.weights.h5"))
        student = _cfm_student(m, d, stats_b)
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        student.context.set_weights(plain.context.get_weights())
        student.field.set_weights(plain.field.get_weights())
        student.trainable = True
        heads = CentralClipHeads(int(m.get("proj_dim", 128)), float(m.get("temperature", 0.07)), name="cclip_heads")
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        lam = m.get("lambda_cclip")
        model = RunBAttnModel(enc, student, k1d.embed, heads, stats_b, float(m.get("lambda_replay", 1.0)),
                              0.0 if lam is None else float(lam), float(m.get("fn_radius_px", 30.0)), seed=seed,
                              active=lam is None or float(lam) != 0.0, name="run_battn")
        x0_, _ = loaders[1][0]
        if "d2_e_view_c" in x0_:
            # the VIS head built on the views' shape before the first call (its variables before compilation)
            heads(ops.zeros((1, int(m.get("context", 128)))), k1d.embed.trunk(ops.convert_to_tensor(
                np.asarray(x0_["d2_e_view_c"])[:1])))
        frozen, subs = dict(k1_encoder=enc, k1d_encoder=k1d), dict(student=student, cclip_heads=heads)
        s["latent_stats"] = stats_b
        s["init_from_run"] = str(deps["B"])
    elif stage in ("bjac", "bherm"):
        # B-Jacobienne / B-Hermite (2026-12-03, Anna): B's student from B's best checkpoint, trainable, B's settings,
        # data, replay and CFM targets; the frozen K2 Rubin decoder for the PSF-corrected ellipticity of the one-step
        # latent prediction (models.RunBShapeModel); bjac also keeps a frozen copy of B's student (the Jacobian is
        # taken at its prediction). lambda_shape: a number fixes it, null calibrates it once from the backbone
        # gradient norms (lambda_target_ratio x |g_cfm| / |g_shape|, aux_init).
        enc = load_k1_encoder(cfg, deps["k1"], d)
        dec_r = load_decoder(deps["k2"] / "decoder_best.weights.h5", n_r, b_r, d, cfg)
        stats_b = json.loads((deps["B"] / "latent_stats.json").read_text())

        def b_student(trainable):
            st_ = _cfm_student(m, d, stats_b)
            st_(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
            st_.load_weights(str(deps["B"] / "student_best.weights.h5"))
            st_.trainable = trainable
            return st_
        student = b_student(True)
        frozen_b = b_student(False) if stage == "bjac" else None
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        lam = m.get("lambda_shape")
        model = RunBShapeModel("jac" if stage == "bjac" else "herm", enc, student, frozen_b, dec_r, sr, stats_b,
                               data.load_psf_stats(cfg), list(cfg["rubin"]["bands"]).index("i"),
                               float(cfg["rubin"].get("pixel_scale", 0.2)), float(m.get("lambda_replay", 1.0)),
                               0.0 if lam is None else float(lam), seed=seed,
                               min_resolution=float(m.get("min_resolution", 0.0)), name=f"run_{stage}")
        frozen = dict(k1_encoder=enc, dec_r=dec_r, **({"b_frozen": frozen_b} if frozen_b is not None else {}))
        subs = dict(student=student)
        s["latent_stats"] = stats_b
        s["init_from_run"] = str(deps["B"])
    elif stage == "bes":
        # B-ES (2026-12-03, Anna): B's student from B's best checkpoint, trainable, B's settings, data, replay and CFM
        # targets, plus the morphological energy score of real flow samples decoded by the frozen K1 VIS decoder
        # against the observed VIS shape (models.RunBESModel). lambda_es: a number fixes it, null calibrates it once
        # (lambda_target_ratio x |g_cfm| / |g_es| on the backbone, aux_init).
        enc = load_k1_encoder(cfg, deps["k1"], d)
        dec_e = load_decoder(deps["k1"] / "decoder_best.weights.h5", n_e, 1, d)
        stats_b = json.loads((deps["B"] / "latent_stats.json").read_text())
        student = _cfm_student(m, d, stats_b)
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        student.load_weights(str(deps["B"] / "student_best.weights.h5"))
        student.trainable = True
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        lam = m.get("lambda_es")
        model = RunBESModel(enc, student, dec_e, se, stats_b, int(m.get("n_draws", 4)), int(m.get("es_steps", 4)),
                            str(m.get("es_method", "heun")), int(m.get("es_blends", 128)),
                            bool(m.get("es_add_noise", True)), float(m.get("es_max_masked", 0.5)),
                            float(m.get("sigma_w", 6.0)), float(m.get("lambda_replay", 1.0)),
                            0.0 if lam is None else float(lam), seed=seed, es_min_snr=float(m.get("es_min_snr", 20.0)),
                            name="run_bes")
        frozen, subs = dict(k1_encoder=enc, dec_e=dec_e), dict(student=student)
        s["latent_stats"] = stats_b
        s["init_from_run"] = str(deps["B"])
    elif stage == "b3":
        # B3 (2026-12-01): B's student as in B2, the same auxiliary Dense(d) head, read by a frozen MLP1 (ShapeHead)
        # fitted here, before training, on K1's posterior draws of training batches -> their VIS shape targets
        # (b3_shape_head); models.RunB3Model.
        enc = load_k1_encoder(cfg, deps["k1"], d)
        replay = "mixed" if m.get("replay", True) else "d2"
        stats_b = json.loads((deps["B"] / "latent_stats.json").read_text())
        student = _cfm_student(m, d, stats_b)
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        student.load_weights(str(deps["B"] / "student_best.weights.h5"))
        student.trainable = True
        aux = AuxHead(d, name="aux_head")
        m["aux"] = "shape"
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        head, s["shape_head"] = b3_shape_head(enc, loaders[0], m, d, data.n_cond(cfg), seed)
        model = RunB3Model(enc, student, aux, head, stats_b, float(m.get("lambda_replay", 1.0)), seed=seed,
                           name="run_b3")
        frozen, subs = dict(k1_encoder=enc, shape_head=head), dict(student=student, aux=aux, shape_head=head)
        s["latent_stats"] = stats_b
        s["init_from_run"] = str(deps["B"])
    elif stage == "boracle":
        # B-Oracle (2026-12-01, Anna): Run B's student from B's best checkpoint, trainable, given the true blend
        # geometry measured in Euclid (models.OracleCFMStudent; geometry.py); B's loss, data, D4, replay and EMA;
        # the geometry standardised with the training rows only (geo_stats.json); exactly B at the start.
        enc = load_k1_encoder(cfg, deps["k1"], d)
        stats_b = json.loads((deps["B"] / "latent_stats.json").read_text())
        b_st = _cfm_student(m, d, stats_b)
        b_st(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        b_st.load_weights(str(deps["B"] / "student_best.weights.h5"))
        m["geometry"] = True
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        t2, t1 = (loaders[0].a, loaders[0].b) if replay == "mixed" else (loaders[0], None)
        from . import geometry
        gstats = geometry.stats(t2.geo[np.asarray(t2.rows_all, int)],
                                t1.geo[np.asarray(t1.rows_all, int)] if t1 is not None else np.zeros((0, 7)))
        print(f"B-Oracle geometry (train rows): {gstats}", flush=True)
        student = OracleCFMStudent(d, int(m.get("context", 128)), tuple(m.get("hidden", [128, 128])), stats_b,
                                   int(m.get("time_dim", 0)), str(m.get("encoder") or "conv"), n_r, gstats,
                                   name="student")
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg), geo=ops.zeros((1, geometry.N_GEO)))
        oracle_from_b(student, b_st)
        student.trainable = True
        model = RunBOracleModel(enc, student, float(m.get("lambda_replay", 1.0)), seed=seed, name="run_boracle")
        frozen, subs = dict(k1_encoder=enc), dict(student=student)
        s["latent_stats"], s["geo_stats"] = stats_b, gstats
        s["init_from_run"] = str(deps["B"])
    elif stage == "norecon":
        # NoRecon-CFM (2026-12-01, Anna): B's flat8 backbone (embedding 128 + PSF) from B's best checkpoint, all
        # trainable, and a new velocity field on the 2-D VIS ellipticity of the central (models.RunNoReconModel);
        # no VAE, no teacher, no decoder: the loaders read the Rubin stamps and the shape targets only.
        stats_b = json.loads((deps["B"] / "latent_stats.json").read_text())
        b_st = _cfm_student(m, d, stats_b)
        b_st(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        b_st.load_weights(str(deps["B"] / "student_best.weights.h5"))
        m["shape_targets"] = True
        s["fields"], s["d2_fields"] = ("rubin",), ("blend",)
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        t2, t1 = (loaders[0].a, loaders[0].b) if replay == "mixed" else (loaders[0], None)
        e_all = [t2.shapes[np.asarray(t2.rows_all, int)]] + \
            ([t1.shapes[np.asarray(t1.rows_all, int)]] if t1 is not None else [])
        e_tr = np.concatenate(e_all)
        e_tr = e_tr[np.all(np.isfinite(e_tr), 1)]
        # D4 makes the training distribution symmetric (e -> -e under a quarter turn): mean 0, std = RMS per
        # component of the valid training targets
        estats = dict(mean=[0.0, 0.0], std=[float(np.sqrt(np.mean(e_tr[:, j] ** 2))) for j in (0, 1)],
                      n=int(len(e_tr)), raw_mean=[float(v) for v in e_tr.mean(0)])
        print(f"NoRecon-CFM targets (valid train VIS shapes): {estats}", flush=True)
        student = _cfm_student(m, 2, estats)
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        student.context.set_weights(b_st.context.get_weights())
        student.trainable = True
        model = RunNoReconModel(student, float(m.get("lambda_replay", 1.0)), seed=seed, name="run_norecon")
        frozen, subs = {}, dict(student=student)
        s["latent_stats"] = estats
        s["init_from_run"] = str(deps["B"])
    elif stage == "dvreal":
        # DebVAder-Real (2026-12-01, Anna): DebVAder's principle on real data. A's student (flat8 CNN, Dense 128 +
        # PSF, Dense 32) from A's best checkpoint, deterministic (no dropout draw), all trainable; its latent,
        # de-standardised with A's statistics, decoded by the frozen K2 (models.RunDVRealModel). Targets: D1 the true
        # isolated Rubin stamp (its ivar); D2 the cached K1 -> K2 pseudo-target (pseudo.py) with the blend's ivar as
        # metric, moved into K2's frame. Batches 25 % D1 / 75 % D2 (d1_batch_size / batch_size), L = 0.25 NLL_D1 +
        # 0.75 NLL_D2 (each the mean over its own half). No K1 at training (the targets are cached).
        from . import pseudo as pseudo_
        stats_a = json.loads((deps["A"] / "latent_stats.json").read_text())
        dec_r = load_decoder(deps["k2"] / "decoder_best.weights.h5", n_r, b_r, d, cfg)
        Mp = int(m.get("pseudo_draws", 32))
        caches = {sp: pseudo_.PseudoCache(cfg, sp, Mp) for sp in ("train", "val")}
        enc = load_k1_encoder(cfg, deps["k1"], d)
        for c_ in caches.values():
            c_.check(enc, dec_r)
        del enc
        s["pseudo"] = caches
        s["fields"], s["d2_fields"] = ("rubin",), ("blend",)
        loaders = _loaders(cfg, s, "mixed", seed, noise=noise)
        s.pop("pseudo")
        s["pseudo_targets"] = {sp: c_.info for sp, c_ in caches.items()}
        student = RubinBlendRegressor(d, int(m.get("embed", 128)), 0.0, str(m.get("encoder") or "conv"),
                                      name="student")
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        student.load_weights(str(deps["A"] / "student_best.weights.h5"))
        student.trainable = True
        m["dropout"] = 0.0                       # reloads (load_student) as a deterministic A
        model = RunDVRealModel(student, dec_r, sr, stats_a, float(m.get("weight_d1", 0.25)),
                               float(m.get("weight_d2", 0.75)), name="run_dvreal")
        frozen, subs = dict(dec_r=dec_r), dict(student=student)
        s["latent_stats"] = stats_a
        s["init_from_run"] = str(deps["A"])
    elif stage == "dvg":
        model, loaders, frozen, subs = build_dvg(cfg, s, seed, deps, noise)
    elif stage == "hr1a":
        # HR-VAE Stage 1A (2026-12-01, Anna): hierarchical Euclid deblending VAE from scratch on real D1 / D2 scenes
        # (models.HRVAE1AModel, hrdata.py): the loaders read the Euclid side only (D2: the unmasked scene, the masks
        # and the targets from the store; D1: the filled isolated stamp), balanced D2 / D1 batches.
        s["fields"], s["d2_fields"] = ("euclid",), ()
        # replay false (diagnostic, 2026-12-01): D2 only
        loaders = _loaders(cfg, s, "mixed" if m.get("replay", True) else "d2", seed, noise=noise)
        if "tau" not in m:
            # positive decoders: tau = the median VIS sky noise of training batches in decoder units (recorded)
            sig = []
            for i in range(min(8, len(loaders[0]))):
                xb, _ = loaders[0][i]
                w = np.asarray(xb["d2_e_scene_w"] if "d2_e_scene_w" in xb else xb["e_scene_w"])   # mixed / D2 only
                sig.append(np.median(1.0 / np.sqrt(w[w > 0])))
            m["tau"] = float(np.median(sig) / float(np.ravel(se)[0]))
        pos_ = bool(m.get("positive_output", False))
        print(f"HR-VAE 1A: {'positive (softplus)' if pos_ else 'linear'} decoder outputs; sky sigma in decoder units "
              f"tau = {m['tau']:.4g}" + ("" if pos_ else " (used by the softplus only: not here)"), flush=True)
        model = HRVAE1AModel(n_e, se, d, int(m.get("d_r", 32)), float(m.get("lambda_c", 1.0)),
                             float(m.get("lambda_r", 1.0)), float(m.get("beta", 1.0)),
                             float(m.get("lambda_replay", 1.0)), seed, int(m.get("embed_proj", 128)),
                             tau=float(m["tau"]), positive=bool(m.get("positive_output", False)),
                             beta_r=float(m.get("beta_r", 1.0)), **hr1a_options(m), name="hr1a")
        print("HR-VAE 1A options: " + ", ".join(f"{k} {v}" for k, v in hr1a_options(m).items()), flush=True)
        subs = dict(enc_c=model.enc_c, enc_r=model.enc_r, dec_c=model.dec_c, dec_r=model.dec_r)
        if m.get("init_from"):
            # diagnostic (2026-12-01): every part from another run's best checkpoint; freeze_central keeps the central
            # encoder and decoder fixed (FrozenGuard), only the residual branch trains
            src_ = data.deblend_dir(cfg) / "runs" / str(m["init_from"])
            xb, _ = loaders[1][0]
            model({k: v[:2] for k, v in xb.items()})
            # init_parts: the parts loaded (default all four; "central": enc_c and dec_c, a fresh residual branch)
            parts = m.get("init_parts") or list(subs)
            for name in (["enc_c", "dec_c"] if parts == "central" else parts):
                subs[name].load_weights(str(src_ / f"{name}_best.weights.h5"))
            s["init_from_run"] = str(src_)
            if m.get("freeze_central"):
                model.enc_c.trainable = False
                model.dec_c.trainable = False
                frozen = dict(enc_c=model.enc_c, dec_c=model.dec_c)
    elif stage == "a2":
        # A2 (2026-12-01): Run A's student (flat8 CNN, Dense 128, PSF, MC dropout, Dense 32) from A's best checkpoint,
        # trainable; its own dropout draws decoded by the frozen K1 VIS and K2 Rubin decoders; latent energy score as
        # A plus pixel energy scores (models.RunA2Model); loss weights from the backbone gradient norms (aux_init).
        enc = load_k1_encoder(cfg, deps["k1"], d)
        dec_e = load_decoder(deps["k1"] / "decoder_best.weights.h5", n_e, 1, d)
        dec_r = load_decoder(deps["k2"] / "decoder_best.weights.h5", n_r, b_r, d, cfg)
        stats_a = json.loads((deps["A"] / "latent_stats.json").read_text())
        student = RubinBlendRegressor(d, int(m.get("embed", 128)), float(m.get("dropout", 0.1)),
                                      str(m.get("encoder") or "conv"), name="student")
        student(ops.zeros((1, n_r, n_r, b_r)), cond=_c0(cfg))
        student.load_weights(str(deps["A"] / "student_best.weights.h5"))
        student.trainable = True
        loaders = _loaders(cfg, s, replay, seed, noise=noise)
        model = RunA2Model(enc, student, dec_e, dec_r, se, sr, stats_a, int(m.get("draws", 8)),
                           int(m.get("pixel_draws", m.get("draws", 8))), float(m.get("lambda_replay", 1.0)),
                           seed=seed, noise=str(m.get("pixel_noise", "analytic")), remat=bool(m.get("remat", False)),
                           name="run_a2")
        frozen, subs = dict(k1_encoder=enc, dec_e=dec_e, dec_r=dec_r), dict(student=student)
        s["latent_stats"] = stats_a
        s["init_from_run"] = str(deps["A"])
    elif stage == "c1":
        model = JointVAE(n_r, b_r, n_e, sr, se, d, int(m.get("embed", 128)), tuple(m.get("fusion", [256])),
                         float(m.get("beta", 1.0)), float(m.get("weight_r", 1.0)), float(m.get("weight_e", 1.0)),
                         seed, int(m.get("latent_res_hidden") or 0), str(m.get("encoder") or "conv"),
                         frame_offset=bool(m.get("frame_offset", False)), name="c1")
        subs = dict(encoder=model.encoder, dec_r=model.dec_r, dec_e=model.dec_e)
        loaders = _loaders(cfg, s, "d1", seed, noise=noise)
    elif stage == "c2":
        s_c1 = json.loads((deps["c1"] / "run.json").read_text())["settings"]
        no_offset_yet(stage, s_c1)
        inherit_encoder(stage, m, s_c1, "c1")
        if int(m.get("embed", 128)) != int(s_c1["model"].get("embed", 128)):
            raise RuntimeError("deblend.c2.embed must be C1's (its embedders are copied in)")
        enc = load_joint_encoder(cfg, deps["c1"], d, s_c1)
        dec_e = load_decoder(deps["c1"] / "dec_e_best.weights.h5", n_e, 1, d)
        lam = m.get("lambda_d1", 1.0)
        auto = lam == "auto"
        model = C2Model(enc, dec_e, se, d, int(m.get("embed", 128)), tuple(m.get("fusion", [256])),
                        1.0 if auto else float(lam), seed, lambda_auto=auto,
                        protocol=dict(LAMBDA_PROTOCOL, **(m.get("lambda_protocol") or {})),
                        arch=str(m["encoder"]), name="c2")
        loaders = _loaders(cfg, s, "mixed", seed, noise=noise)
        x0, _ = loaders[1][0]
        model({k: v[:2] for k, v in x0.items()})
        # Backbones initialised from copies of the C1 embedders (the C1 encoder itself stays frozen).
        model.branches.r_embed.set_weights(enc.r_embed.get_weights())
        model.branches.e_embed.set_weights(enc.e_embed.get_weights())
        frozen, subs = dict(c1_encoder=enc, c1_dec_e=dec_e), dict(branches=model.branches)
    elif stage == "c3":
        s_c1 = json.loads((deps["c1"] / "run.json").read_text())["settings"]
        s_c2 = json.loads((deps["c2"] / "run.json").read_text())["settings"]
        no_offset_yet(stage, s_c1)
        inherit_encoder(stage, m, s_c2, "c2")
        if m.get("init_context_from_c2", True) and m["encoder"] == "flat8" and \
                int(m.get("context", 128)) != int(s_c2["model"].get("embed", 128)):
            raise RuntimeError("deblend.c3.context must be C2's embed to start the context from C2's Rubin backbone")
        enc = load_joint_encoder(cfg, deps["c1"], d, s_c1)
        br = load_c2_branches(cfg, deps["c2"], d, s_c2)
        loaders = _loaders(cfg, s, "mixed", seed, noise=noise)
        st_ = c3_stats(br, enc, loaders[0], int(m.get("stats_batches", 100))) if m.get("standardise", True) \
            else None
        model = C3Model(br, enc, d, int(m.get("context", 128)), tuple(m.get("hidden", [128, 128])), st_,
                        float(m.get("lambda_replay", 1.0)), seed, int(m.get("time_dim", 0)), str(m["encoder"]),
                        name="c3")
        x0, _ = loaders[1][0]
        model({k: v[:2] for k, v in x0.items()})
        if m.get("init_context_from_c2", True):
            # The context starts as a copy of C2's Rubin backbone and is trained.
            model.student.context.set_weights(br.r_embed.get_weights())
        frozen, subs = dict(c2_branches=br, c1_encoder=enc), dict(student=model.student)
        s["latent_stats"] = st_
    else:
        raise ValueError(f"unknown deblend stage {stage!r}; known: {STAGES}")
    x0, _ = loaders[1][0]
    model({k: v[:2] for k, v in x0.items()})
    if stage == "bes" and s.get("_run_dir") and not (Path(s["_run_dir"]) / "es_check.json").exists():
        # the B-ES start checks before the loss weight and the training (they stop the job when they fail, unless
        # deblend.bes.es_check_strict is false: the toy tests' untrained networks)
        write_json(Path(s["_run_dir"]) / "es_check.json",
                   bes_start_check(model, loaders[1], m, strict=bool(m.get("es_check_strict", True)), tr=loaders[0]))
    if stage == "k2f" and s.get("_run_dir") and not (Path(s["_run_dir"]) / "morph_check.json").exists():
        # the K2'-Shape / -Moments start checks before the loss weight and the training (stop the job on failure)
        write_json(Path(s["_run_dir"]) / "morph_check.json",
                   k2f_start_check(model, loaders[1], strict=bool(m.get("morph_check_strict", True))))
    if stage == "k1s" and s.get("_run_dir") and not (Path(s["_run_dir"]) / "morph_check.json").exists():
        # the K1'-Shape start checks before the loss weight and the training (stop the job on failure)
        write_json(Path(s["_run_dir"]) / "morph_check.json",
                   k1s_start_check(model, loaders[1], strict=bool(m.get("morph_check_strict", True))))
    aux_auto = stage in ("b2", "b3", "a2") or (stage == "bclip" and m.get("lambda_clip") is None) or \
        (stage == "battn" and m.get("lambda_cclip") is None) or \
        (stage in ("bjac", "bherm") and m.get("lambda_shape") is None) or \
        (stage == "bes" and m.get("lambda_es") is None) or         (stage in ("k2f", "k1s") and m.get("lambda_morph") is None)
    if aux_auto:
        s["aux_init"] = aux_init(model, loaders[0], m, s.get("_run_dir"),
                                 ridge=stage not in ("a2", "bclip", "bjac", "bherm", "bes", "k2f", "k1s", "battn"))
    src = init_dir(cfg, stage, s) if stage in ("rubin_vae", "k1", "c1") else None
    if src is not None:
        s["warm_start_check"] = {}
        decs = warm_start(cfg, stage, model, src, bool(m.get("freeze_decoders", False)), x0, s["warm_start_check"])
        if m.get("freeze_decoders"):
            frozen = dict(frozen, **decs)        # still saved with the run (subs): later stages read them there
        s["init_from_run"] = str(src)
    if s.get("_amp_init") is not None:
        ai = s.pop("_amp_init")
        model.amp_head.dense.set_weights([ai["_kernel"].astype(np.float32), ai["_bias"].astype(np.float32)])
        k2, b2 = model.amp_prior.d2.get_weights()
        model.amp_prior.d2.set_weights([np.zeros_like(k2), ai["_prior_bias"].astype(np.float32)])
        print(f"deblend {stage}: amplitude head from a ridge on {ai['n']} train galaxies (held-out R^2 per band "
              + ", ".join(f"{v:.3f}" for v in ai["holdout_R2"]) + f"), A_ref {np.round(ai['a_ref'], 3).tolist()}, "
              f"prior at the marginal amplitude distribution", flush=True)
    return model, loaders, frozen, subs


def b2_aux_ridge(model, ds, n_batches=40, holdout=0.2, lams=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), seed=0):
    # B2's auxiliary head from a ridge of the standardised teacher mean on the embedding h of B's student, on the
    # first n_batches training batches (both halves): penalty lam x mean diagonal of the centred Gram matrix chosen
    # on a held-out fraction, then refitted on all. (The ridge of the Test 3 probes is dual, on Gram matrices of other
    # galaxies: not in this network's basis, so it is recomputed here in primal form.)
    H, Y = [], []
    zm, zs = np.asarray(_n(model.z_mean), np.float64), np.asarray(_n(model.z_std), np.float64)
    for i in range(min(len(ds), int(n_batches))):
        x, _ = ds[i]
        for name, p, side in halves(x):
            mu, _ = model.teacher(x[p + "e_in"], training=False)
            h = model.student(x[p + side + "_in"], cond=x.get(p + side + "_psf"), training=False)
            H.append(_n(h).astype(np.float64))
            Y.append((_n(mu).astype(np.float64) - zm) / zs)
    H, Y = np.concatenate(H), np.concatenate(Y)
    n = len(H)
    perm = np.random.default_rng(seed).permutation(n)
    nte = max(1, int(holdout * n))
    te, tr = perm[:nte], perm[nte:]

    def fit(rows, lam):
        hm, ym = H[rows].mean(0), Y[rows].mean(0)
        Hc = H[rows] - hm
        A = Hc.T @ Hc
        W = np.linalg.solve(A + lam * np.trace(A) / A.shape[0] * np.eye(A.shape[0]), Hc.T @ (Y[rows] - ym))
        return W, ym - hm @ W

    def r2(W, b):
        P = H[te] @ W + b
        sse, sst = ((Y[te] - P) ** 2).sum(0), ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
        return float(1 - sse.sum() / sst.sum()), float(np.nanmean(1 - sse / np.where(sst > 0, sst, np.nan)))
    scores = {lam: r2(*fit(tr, lam)) for lam in lams}
    lam = max(scores, key=lambda k: scores[k][0])
    W, b = fit(np.arange(n), lam)
    model.aux.dense.set_weights([W.astype(np.float32), b.astype(np.float32)])
    return dict(n=int(n), features=int(H.shape[1]), lam_rel=float(lam),
                holdout_R2_variance_weighted=scores[lam][0], holdout_R2_mean_per_dim=scores[lam][1],
                holdout_R2_by_lam={f"{k:g}": v[0] for k, v in scores.items()})


def b3_shape_head(enc, ds, m, d, n_cond, seed=0):
    # MLP1 of B3, with the protocol of scripts/inspect/noreco_ablation.py (2026-12-01): on shape_mlp_batches training
    # batches (both halves, D4-augmented as in training), M = shape_mlp_draws draws of K1's posterior per galaxy (raw
    # latent units) + the batch's PSF features -> the galaxy's VIS shape target (data.shape_targets_of, valid ones
    # only); MLP 256 -> 128 -> 2 (SiLU), inputs / targets standardised with these training statistics (kept in the
    # model), MSE, Adam 1e-3, early stopping on 15 % of the galaxies (whole galaxies: their draws stay together).
    # The ablation's own MLP1 was not saved; this one is refitted on the targets B3 is trained on, from training
    # galaxies only. Held-out R^2 of the teacher mean reported.
    import keras as K
    rng = np.random.default_rng(seed)
    M = int(m.get("shape_mlp_draws", 8))
    X, Y, G, XM, YM, GM = [], [], [], [], [], []
    gid = 0
    nb = min(len(ds), int(m.get("shape_mlp_batches", 60)))
    for j in range(nb):
        x, _ = ds[(j * 7919) % len(ds)]
        for name, p, side in halves(x):
            if p + "e_shape" not in x:
                continue
            mu, lv = enc(x[p + "e_in"], training=False)
            mu, lv = _n(mu).astype(np.float64), _n(lv).astype(np.float64)
            c = _n(x[p + side + "_psf"]).astype(np.float64) if (p + side + "_psf") in x else np.zeros((len(mu), 0))
            y = np.asarray(x[p + "e_shape"], np.float64)
            ok = np.isfinite(y).all(1)
            mu, lv, c, y = mu[ok], lv[ok], c[ok], y[ok]
            n = len(mu)
            z = mu[:, None] + np.exp(0.5 * lv)[:, None] * rng.standard_normal((n, M, d))
            X.append(np.c_[z.reshape(-1, d), np.repeat(c, M, 0)])
            Y.append(np.repeat(y, M, 0))
            G.append(np.repeat(np.arange(gid, gid + n), M))
            XM.append(np.c_[mu, c])
            YM.append(y)
            GM.append(np.arange(gid, gid + n))
            gid += n
    X, Y, G = np.concatenate(X), np.concatenate(Y), np.concatenate(G)
    XM, YM, GM = np.concatenate(XM), np.concatenate(YM), np.concatenate(GM)
    xm, xs = X.mean(0), X.std(0) + 1e-6
    ym, ys = Y.mean(0), Y.std(0) + 1e-6
    held_g = rng.permutation(gid)[:max(int(0.15 * gid), 1)]
    held = np.isin(G, held_g)
    head = ShapeHead(d + n_cond, name="shape_head")
    head(ops.zeros((1, d)), cond=ops.zeros((1, n_cond)) if n_cond else None)
    head.net.compile(optimizer=K.optimizers.Adam(1e-3), loss="mse")
    Xn, Yn = ((X - xm) / xs).astype(np.float32), ((Y - ym) / ys).astype(np.float32)
    h = head.net.fit(Xn[~held], Yn[~held], validation_data=(Xn[held], Yn[held]), epochs=int(m.get("shape_mlp_epochs", 600)),
                     batch_size=256, verbose=0,
                     callbacks=[K.callbacks.EarlyStopping(patience=40, restore_best_weights=True)])
    head.xm.assign(xm.astype(np.float32))
    head.xs.assign(xs.astype(np.float32))
    head.ym.assign(ym.astype(np.float32))
    head.ys.assign(ys.astype(np.float32))
    hm = np.isin(GM, held_g)
    P = _n(head(XM[hm, :d].astype(np.float32), cond=XM[hm, d:].astype(np.float32) if n_cond else None))
    r2 = [float(1 - np.sum((YM[hm, k] - P[:, k]) ** 2) / np.sum((YM[hm, k] - YM[hm, k].mean()) ** 2)) for k in range(2)]
    info = dict(galaxies=int(gid), rows=int(len(X)), draws_per_galaxy=M, batches=int(nb), epochs=len(h.history["loss"]),
                best_val_mse_std=float(np.min(h.history["val_loss"])), heldout_R2_teacher_mean=r2,
                target="VIS adaptive-moment distortion (e1_vis, e2_vis), D4-transformed")
    print(f"deblend b3: MLP1 fitted on {gid} training galaxies x {M} K1 draws ({info['epochs']} epochs); held-out R^2 "
          f"of the VIS shape from the teacher mean: e1 {r2[0]:.3f}, e2 {r2[1]:.3f}", flush=True)
    return head, info


def aux_init(model, ds, m, run_dir=None, ridge=True):
    # The auxiliary head (b2_aux_ridge: the same initialisation for B2 and B3), then the loss weights of the
    # auxiliary objectives (model.aux_terms): on calib_batches training batches, the norms of the unweighted
    # gradients on the shared backbone (optim.term_grad_stats); lambda_k = target x median(|g_cfm| / |g_k|), then
    # fixed (B2: target 0.5 for each of its two NLL; B3: 1.0, the combined target of B2's two; A2: 0.5 for each of
    # its two pixel energy scores, against A's latent energy score, model.main_term). A resumed run takes them from
    # <run>/aux_calibration.json (its weights come back from the backup). ridge=False (A2): no auxiliary head.
    p = Path(run_dir) / "aux_calibration.json" if run_dir else None
    g0 = f"g_{main_term(model)}"
    if ridge:
        ridge = b2_aux_ridge(model, ds, int(m.get("ridge_batches", 40)))
        print(f"deblend aux: head from a ridge on {ridge['n']} galaxies ({ridge['features']} features, lambda "
              f"{ridge['lam_rel']:g}): held-out R^2 of the teacher mean {ridge['holdout_R2_variance_weighted']:.3f} "
              f"(variance-weighted), {ridge['holdout_R2_mean_per_dim']:.3f} (mean per dimension)", flush=True)
    else:
        ridge = None
    rmin = m.get("min_ridge_r2", 0.2)
    if ridge is not None and rmin is not None and not ridge["holdout_R2_variance_weighted"] >= float(rmin):
        # a degenerate head has ~zero weights: its gradients on the backbone are ~zero and the calibration would
        # give absurd loss weights (the toy campaign: lambda ~ 1e8)
        raise RuntimeError(f"deblend aux: the ridge head explains R^2 {ridge['holdout_R2_variance_weighted']:.3f} < "
                           f"min_ridge_r2 {rmin} of the teacher mean: not training with a degenerate head")
    if p is not None and p.exists():
        c = json.loads(p.read_text())
        model.set_lambdas(c["lambdas"])
        print(f"deblend aux: loss weights from {p}: {model.lambdas}", flush=True)
        return dict(ridge=ridge, calibration={k: v for k, v in c.items() if k != "records"})
    target = float(m.get("lambda_target_ratio", 0.5))
    # one target per auxiliary term when deblend.<stage>.lambda_target_<term> is set (K1'-Shape-PSF: morph_d2 /
    # morph_d1), the common lambda_target_ratio otherwise
    targets = {k: float(m.get(f"lambda_target_{k}", target)) for k in model.aux_terms}
    recs = []
    nb = int(m.get("calib_batches", 8))
    for j in range(nb):
        x, _ = ds[(j * 7919) % len(ds)]
        recs.append(term_grad_stats(model, x))
    lam = {k: targets[k] * float(np.median([r[g0] / max(r[f"g_{k}"], 1e-30) for r in recs])) for k in model.aux_terms}
    model.set_lambdas(lam)
    names = (g0,) + tuple(f"g_{k}" for k in model.aux_terms)
    c = dict(lambdas=lam, target_ratio=target, targets=targets, batches=nb,
             median_norms={k: float(np.median([r[k] for r in recs])) for k in names},
             median_cosines={k: float(np.median([r[k] for r in recs])) for k in recs[0] if k.startswith("cos_")},
             records=recs)
    print(f"deblend aux: loss weights for {targets} x the {g0[2:]} gradient norm on the backbone: {lam}; median norms "
          f"{c['median_norms']}; median cosines {c['median_cosines']}", flush=True)
    if p is not None:
        write_json(p, c)
    return dict(ridge=ridge, calibration={k: v for k, v in c.items() if k != "records"})


def dvreal_start_check(cfg, model, src, s, va):
    # DebVAder-Real (2026-12-01): the decoded image of the model equals K2(A's latent de-standardised), computed apart
    # from A's checkpoint reloaded afresh (its no-dropout output x std + mean, decoded by infer.decode_flat), on a
    # validation batch of each half; raises otherwise.
    from . import infer
    s_a = json.loads((src / "run.json").read_text())["settings"]
    ref = load_student(cfg, "A", src, s["d"], s_a)
    st = json.loads((src / "latent_stats.json").read_text())
    x, _ = va[0]
    out = model(x)
    res = {}
    for name, p, side in halves(x):
        xin, c = x[p + side + "_in"], x.get(p + side + "_psf")
        z = _n(ref(xin, cond=c)) * np.asarray(st["std"], np.float32) + np.asarray(st["mean"], np.float32)
        img = infer.decode_flat(model.dec_r, z, model.scale_np, c)
        res[name] = float(np.max(np.abs(_n(out[f"img_{name}"]) - img)) / max(float(np.max(np.abs(img))), 1e-12))
    ok = all(v < 1e-5 for v in res.values())
    print(f"DebVAder-Real start check (model image vs K2(A latent x std + mean)): max relative difference {res}"
          + (" -> ok" if ok else " -> FAILED"), flush=True)
    if not ok:
        raise RuntimeError(f"DebVAder-Real de-standardisation check failed: {res}")
    return dict(max_rel_diff=res, ok=ok)


class HRPilotMonitor(keras.callbacks.Callback):
    # HR-1A (2026-12-01): during the first `steps` updates, every `every` updates, the gradient norm of every loss
    # term (scene, central, residual, KL_c, KL_r) with respect to every module, for the D2 and the D1 halves of a fixed
    # training batch apart (models.hr_grad_audit), and the batch's diagnostics (log-variances before bounding, latent
    # norms, reconstruction maxima, pre-softplus saturation, zero-model chi2 of the scenes); <run>/pilot_audit.json.
    def __init__(self, model, ds, run_dir, every=25, steps=200):
        super().__init__()
        self.m, self.ds, self.rd, self.every, self.steps = model, ds, Path(run_dir), int(every), int(steps)
        self.rec, self.k = [], 0

    def on_train_batch_end(self, batch, logs=None):
        self.k += 1
        if self.k > self.steps or (self.k != 1 and self.k % self.every):
            return
        from .models import hr_grad_audit
        if hasattr(self.m, "jax_state_sync"):
            self.m.jax_state_sync()             # JAX fit keeps the variables in its own state between updates
        x, _ = self.ds[0]
        x = {k: v[:16] for k, v in x.items()}
        r = dict(step=self.k)
        for h in ("d2", "d1"):
            xh = {k: v for k, v in x.items() if k.startswith(h + "_")}
            if not xh:                      # D2-only batches (replay false): unprefixed keys
                if h == "d1":
                    continue
                xh = x
            r[h] = hr_grad_audit(self.m, xh)
        r["logs"] = {k: float(v) for k, v in (logs or {}).items()}
        self.rec.append(r)
        keys = ("total_loss", "central_d2", "central_d1", "residual_d1", "kl_c_d2", "active_c_d2", "cen_flux_d2",
                "res_flux_d2", "cen_flux_d1", "res_flux_d1", "neg_c_d2", "neg_r_d2", "cancel_d2", "cancel_d1",
                "lv_c_max_d2", "z_c_max_d2", "data_chi2_max_d2", "residual_d2", "kl_r_d2", "residual",
                "kl_r", "res_flux", "cen_flux")
        print(f"batch {self.k}: " + ", ".join(f"{k} {r['logs'][k]:.4g}" for k in keys if k in r["logs"]), flush=True)
        write_json(self.rd / "pilot_audit.json", self.rec)
        print(f"audit {self.k}: " + " | ".join(
            f"{h} " + ", ".join(f"{t} " + "/".join(f"{v:.2g}" for v in g.values()) for t, g in r[h].items())
            for h in ("d2", "d1") if h in r) + " (enc_c/enc_r/dec_c/dec_r)", flush=True)


class DivergenceGuard(keras.callbacks.Callback):
    # Stops the training at the first non-finite batch loss, or when a batch loss exceeds `factor` times the median of
    # the last 50 (after 50 updates); writes <run>/diverged.json (no DONE: the run is not finished).
    def __init__(self, run_dir, factor=100.0):
        super().__init__()
        self.rd, self.factor, self.hist = Path(run_dir), float(factor), []

    def on_train_batch_end(self, batch, logs=None):
        v = float((logs or {}).get("total_loss", np.nan))
        med = float(np.median(self.hist[-50:])) if len(self.hist) >= 50 else None
        bad = not np.isfinite(v) or (med is not None and med > 0 and v > self.factor * med)
        self.hist.append(v)
        if bad:
            write_json(self.rd / "diverged.json", dict(update=len(self.hist), loss=v, median_last_50=med,
                                                      logs={k: float(x) for k, x in (logs or {}).items()}))
            print(f"DIVERGENCE at update {len(self.hist)}: loss {v:g} (median of the last 50: {med}); stopping",
                  flush=True)
            self.model.stop_training = True


class UnphysicalDraws(keras.callbacks.Callback):
    # NoRecon-CFM (2026-12-01): at the end of every epoch, the fraction of non-physical draws (|e| >= 1 for the
    # distortion e = (a^2 - b^2) / (a^2 + b^2) of the adaptive moments) among k draws of the first n validation batches
    # (EMA weights when they are used, Euler with nfe steps), logged as val_unphysical_frac_d2 / _d1.
    def __init__(self, student, va, opt, n_batches=4, k=16, nfe=20, seed=0):
        super().__init__()
        self.student, self.va, self.opt = student, va, opt
        self.n, self.k, self.nfe = int(n_batches), int(k), int(nfe)
        self.seed_gen = keras.random.SeedGenerator(seed)

    def on_epoch_end(self, epoch, logs=None):
        cnt = {}
        with EMAWeights(self.opt):
            for b in range(min(self.n, len(self.va))):
                x, _ = self.va[b]
                for name, p, side in halves(x):
                    z = _n(self.student.sample(x[p + side + "_in"], x.get(p + side + "_psf"), self.k, self.nfe,
                                               "euler", self.seed_gen))
                    a = cnt.setdefault(name, [0, 0])
                    a[0] += int((np.hypot(z[..., 0], z[..., 1]) >= 1).sum())
                    a[1] += int(z[..., 0].size)
        for name, (bad, n) in cnt.items():
            if logs is not None:
                logs[f"val_unphysical_frac_{name}"] = bad / max(n, 1)
        print("non-physical draws (|e| >= 1): " + ", ".join(f"{k_} {b_ / max(n_, 1):.4f} of {n_}"
                                                            for k_, (b_, n_) in cnt.items()), flush=True)


def ema_start_check(cfg, model, opt, src, d, va, outputs=True):
    # B2 / B3 (2026-12-01): before the first update, the optimizer's EMA weights of the student must be exactly B's
    # checkpoint: every average equal to its weight, and the student's outputs (embedding h, velocity field on fixed
    # inputs) with the EMA weights swapped in identical to those of B's student loaded afresh from its best weights,
    # on a validation batch of each half. Raises otherwise (nothing is trained).
    opt.build(model.trainable_variables)
    pairs = list(zip(opt._trainable_variables, opt._model_variables_moving_average))
    diff_w = max(float(np.max(np.abs(_n(a.value) - _n(v.value)))) for v, a in pairs if a is not None)
    if not outputs:
        # NoRecon-CFM (new field: no reference model): the averages must start exactly at the weights
        res = dict(max_abs_diff_weights=diff_w, exact=diff_w == 0.0)
        print(f"EMA start check: weights max |avg - w| {diff_w:g}" + (" -> exact" if res["exact"] else
                                                                       " -> NOT EXACT"), flush=True)
        if not res["exact"]:
            raise RuntimeError(f"EMA start check failed: {res}")
        return res
    s_b = json.loads((src / "run.json").read_text())["settings"]
    ref = load_student(cfg, "B", src, d, s_b)
    x, _ = va[0]
    out = {}
    for name, p, side in halves(x):
        xin, c = x[p + side + "_in"], x.get(p + side + "_psf")
        n = int(np.asarray(xin).shape[0])
        rng = np.random.default_rng(0)
        zt = ops.convert_to_tensor(rng.normal(size=(n, d)).astype(np.float32))
        tt = ops.convert_to_tensor(rng.uniform(size=(n, 1)).astype(np.float32))
        kw = dict(geo=x[p + "geo"]) if (p + "geo") in x else {}
        with EMAWeights(opt, force=True):
            h1 = _n(model.student(xin, cond=c, **kw))
            v1 = _n(model.student.field(zt, tt, ops.convert_to_tensor(h1)))
        h0 = _n(ref(xin, cond=c))
        v0 = _n(ref.field(zt, tt, ops.convert_to_tensor(h0)))
        h1 = h1[:, :h0.shape[1]]          # B-Oracle: B's context, then the geometry
        out[name] = dict(max_abs_diff_embedding=float(np.max(np.abs(h1 - h0))),
                         max_abs_diff_velocity=float(np.max(np.abs(v1 - v0))), n=n)
    res = dict(max_abs_diff_weights=diff_w, outputs=out, source=str(src))
    ok = diff_w == 0.0 and all(r["max_abs_diff_embedding"] == 0.0 and r["max_abs_diff_velocity"] == 0.0
                               for r in out.values())
    res["exact"] = bool(ok)
    print(f"EMA start check: weights max |avg - w| {diff_w:g}; outputs vs B's checkpoint "
          + ", ".join(f"{k}: h {r['max_abs_diff_embedding']:g}, field {r['max_abs_diff_velocity']:g}"
                      for k, r in out.items()) + (" -> exact" if ok else " -> NOT EXACT"), flush=True)
    if not ok:
        raise RuntimeError(f"EMA start check failed: {res}")
    return res


def factorized_amp_init(cfg, src, loader, n_batches=16, lam_rel=1e-2, holdout=0.2, lv_a0=-6.0, seed=0):
    # From the source flat8 + MLP run on the first n_batches train batches: the encoder features h (flatten + PSF),
    # the reconstruction D = decoder(mu) in physical units and its per-band L2 norm. A_ref,b = exp(median log
    # ||D_b||); the amplitude head predicts y_b = log ||D_b|| - log A_ref,b by ridge (dual form, penalty lam_rel x
    # mean of the centred Gram diagonal; R^2 on a held-out fraction, then refitted on all), log variance lv_a0
    # (sigma 0.05); the prior bias at the mean and log variance of y (its kernel at zero). With these, the
    # factorised decoder reproduces the source's reconstructions only approximately (the ridge is not exact).
    d = int(cfg["deblend"]["latent_dim"])
    n_r, b_r, _ = sizes(cfg)
    enc = load_rubin_encoder(cfg, src, d)
    dec = load_decoder(src / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    sr = np.asarray(data.load_norm_stats(cfg)["rubin"]["scale"], np.float32)
    H, LN = [], []
    for i in range(min(int(n_batches), len(loader))):
        x, _ = loader[i]
        c = x.get("r_psf")
        h = enc.embed(x["r_in"], cond=c)
        mu, _ = enc.head(h)
        D = _n(dec(mu, cond=c)) * sr
        H.append(_n(h).astype(np.float64))
        LN.append(np.log(np.sqrt((D.astype(np.float64) ** 2).sum((1, 2))) + 1e-30))
    H, LN = np.concatenate(H), np.concatenate(LN)
    a_ref = np.exp(np.median(LN, 0))
    Y = LN - np.log(a_ref)
    n = len(H)
    perm = np.random.default_rng(seed).permutation(n)
    nte = max(1, int(holdout * n))
    te, tr = perm[:nte], perm[nte:]

    def fit(rows):
        hm, ym = H[rows].mean(0), Y[rows].mean(0)
        Hc = H[rows] - hm
        K = Hc @ Hc.T
        lam = lam_rel * np.trace(K) / len(rows)
        alpha = np.linalg.solve(K + lam * np.eye(len(rows)), Y[rows] - ym)
        W = Hc.T @ alpha
        return W, ym - hm @ W

    W, b = fit(tr)
    P = H[te] @ W + b
    ss = ((Y[te] - Y[te].mean(0)) ** 2).sum(0)
    r2 = 1 - ((Y[te] - P) ** 2).sum(0) / np.where(ss > 0, ss, np.nan)
    W, b = fit(np.arange(n))
    nb = Y.shape[1]
    kernel = np.zeros((H.shape[1], 2 * nb))
    kernel[:, :nb] = W
    bias = np.concatenate([b, np.full(nb, float(lv_a0))])
    prior_bias = np.concatenate([Y.mean(0), np.log(np.maximum(Y.var(0), 1e-6))])
    return a_ref, dict(n=int(n), lam_rel=lam_rel, holdout_R2=[float(v) for v in r2], a_ref=a_ref.tolist(),
                       y_mean=Y.mean(0).tolist(), y_std=Y.std(0).tolist(), lv_a0=lv_a0, _kernel=kernel, _bias=bias,
                       _prior_bias=prior_bias)


def _selection(loader):
    # deblend.d2_selection as applied by the D2 loader of this stage (None for D1-only stages).
    for d in (loader, getattr(loader, "a", None)):
        if d is not None and hasattr(d, "selection"):
            return d.selection
    return None


def nonfinite_report(model, x):
    # Which inputs, outputs and loss terms of one batch are not finite: printed, nothing changed.
    bad_in = {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in x.items()
              if np.issubdtype(np.asarray(v).dtype, np.floating)}
    out = model(x, training=False)
    t = model.loss_terms(x, out)
    bad_out = {k: int((~np.isfinite(np.asarray(v))).sum()) for k, v in out.items()}
    terms = {k: float(v) for k, v in t.items()}
    print(f"nonfinite inputs {bad_in}", flush=True)
    print(f"nonfinite outputs {bad_out}", flush=True)
    print(f"loss terms {terms}", flush=True)


class TimeBudget(keras.callbacks.Callback):
    # Stops training after `seconds` (counted from `t0`) at the end of a batch, so that a job of the dev QoS ends
    # on its own before its walltime. The backup is then written with the epoch in progress, which a resumed run
    # restarts (keras 3 resumes at epoch boundaries), so no completed step is lost to the cut.
    def __init__(self, seconds, backup, t0):
        super().__init__()
        self.seconds, self.backup, self.t0, self.hit = float(seconds), backup, float(t0), False
        self._epoch = 0

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch = epoch

    def on_train_batch_end(self, batch, logs=None):
        if not self.hit and time.time() - self.t0 > self.seconds:
            self.hit = True
            self.model.stop_training = True
            print(f"time budget of {self.seconds / 60:.0f} min reached at epoch {self._epoch} batch {batch}: "
                  "saving the backup and stopping (the next job resumes)")

    def on_epoch_end(self, epoch, logs=None):
        # After BackupAndRestore.on_epoch_end (earlier in the list), which counts the cut epoch as completed.
        if self.hit and self.backup is not None:
            self.backup._current_epoch = epoch
            self.backup._last_batch_seen = 0
            self.backup._save_model()


def bes_start_check(model, va, m, n_check=32, n_batches_ref=8, strict=True, tr=None, n_batches_grad=8):
    # B-ES start checks (2026-12-03, Anna), on validation batches, before the loss weight and the training:
    #   moments    the raw masked weighted moments of a Gaussian (exact: weighted covariance (C^-1 + W^-1)^-1), and the
    #              jvp of e(K1 decoding) along random latent directions against central finite differences;
    #   solver     the short differentiable solver (es_steps, es_method) against the evaluation one (Heun, NFE 40) on
    #              the same noise: latent rms difference / rms, and |delta e| of the noiseless decodings;
    #   gradients  d ES / d draws per blend: finite, p99 / median of the norms;
    #   references the observed VIS targets of n_batches_ref batches: finite moments, masked Gaussian-weight fraction,
    #              share above es_max_masked, share of poorly resolved centrals (trace < 2 x the VIS PSF's).
    # Raises (the job stops before training) when a check fails.
    import jax
    import jax.numpy as jnp

    from . import shape_proxy as sp
    sw = float(model.sigma_w)
    res, ok = {}, {}
    n = 119
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2.0
    C = np.array([[9.0, 2.0], [2.0, 5.0]])
    r_ = np.stack([xx, yy], -1)
    g = np.exp(-0.5 * np.einsum("...i,ij,...j->...", r_, np.linalg.inv(C), r_)).astype(np.float32)
    Cw = np.linalg.inv(np.linalg.inv(C) + np.eye(2) / sw ** 2)
    e_true = np.array([(Cw[0, 0] - Cw[1, 1]) / np.trace(Cw), 2 * Cw[0, 1] / np.trace(Cw)])
    e_g, _ = sp.raw_ellipticity(jnp.asarray(g[None]), jnp.ones((1, n, n)), sw)
    res["gaussian_abs_err"] = float(np.max(np.abs(np.asarray(e_g)[0] - e_true)))
    ok["gaussian"] = res["gaussian_abs_err"] < 2e-3
    x, _ = va[0]
    p = "d2_" if "d2_x_in" in x else ""
    K = min(int(n_check), int(model.es_blends), int(np.asarray(x[p + "x_in"]).shape[0]))
    h = model.student(np.asarray(x[p + "x_in"])[:K], cond=None if x.get(p + "x_psf") is None
                      else np.asarray(x[p + "x_psf"])[:K])
    flux, w = np.asarray(x[p + "e_flux"])[:K, ..., 0], np.asarray(x[p + "e_w"])[:K, ..., 0]
    mask = (w > 0).astype(np.float32)
    nd, d = model.n_draws, model.student.field.d
    z0 = jnp.asarray(np.random.default_rng(0).normal(size=(K * nd, d)).astype(np.float32))
    zs = model.flow_draws(h, nd, model.es_steps, model.es_method, z0)
    zr = model.flow_draws(h, nd, 20, "heun", z0)
    zs, zr = np.asarray(zs).reshape(K * nd, d), np.asarray(zr).reshape(K * nd, d)
    res["solver_latent_rel_rms"] = float(np.sqrt(np.mean((zs - zr) ** 2)) / np.sqrt(np.mean(zr ** 2)))
    mrep = jnp.asarray(np.repeat(mask, nd, 0))
    e_s = np.asarray(sp.raw_ellipticity(model.vis_images(jnp.asarray(zs)), mrep, sw)[0])
    e_r = np.asarray(sp.raw_ellipticity(model.vis_images(jnp.asarray(zr)), mrep, sw)[0])
    de = np.linalg.norm(e_s - e_r, axis=-1)
    res["solver_delta_e_median"], res["solver_delta_e_p90"] = float(np.median(de)), float(np.percentile(de, 90))
    ok["solver"] = res["solver_latent_rel_rms"] < 0.15 and res["solver_delta_e_median"] < 0.02
    # jvp of the raw VIS ellipticity against finite differences
    v = jnp.asarray(np.random.default_rng(1).normal(size=(K * nd, d)).astype(np.float32))

    def fe(z):
        return sp.raw_ellipticity(model.vis_images(z), mrep, sw)[0]
    _, tj = jax.jvp(fe, (jnp.asarray(zr),), (v,))
    hh = 0.05
    fd = (np.asarray(fe(jnp.asarray(zr) + hh * v)) - np.asarray(fe(jnp.asarray(zr) - hh * v))) / (2 * hh)
    tj = np.asarray(tj)
    nz = np.linalg.norm(tj, axis=-1) > 1e-6
    rel = np.linalg.norm(tj - fd, axis=-1)[nz] / np.linalg.norm(tj, axis=-1)[nz]
    res["jvp_vs_fd_median"] = float(np.median(rel)) if nz.any() else None
    ok["moments_jvp"] = res["jvp_vs_fd_median"] is not None and res["jvp_vs_fd_median"] < 0.1
    # gradients of the energy score with respect to the draws (noise off: deterministic)
    e_obs, tr_obs = sp.raw_ellipticity(jnp.asarray(flux), jnp.asarray(mask), sw)

    def es_of(z):
        e = sp.raw_ellipticity(model.vis_images(z), mrep, sw)[0].reshape(K, nd, 2)
        return jnp.sum(sp.energy_score(e, jnp.where(jnp.isfinite(e_obs), e_obs, 0.0)))
    gz = np.asarray(jax.grad(es_of)(jnp.asarray(zr))).reshape(K, nd * d)
    gn = np.linalg.norm(gz, axis=-1)
    res["grad_finite"] = bool(np.isfinite(gz).all())
    res["grad_norm_median"], res["grad_norm_p99"] = float(np.median(gn)), float(np.percentile(gn, 99))
    ok["gradients"] = res["grad_finite"] and res["grad_norm_p99"] <= 50.0 * max(res["grad_norm_median"], 1e-12)
    # the VIS references
    fr, fin, poor, n_ = [], [], [], 0
    t_psf = 2.0 * ((0.17 / 2.3548 / 0.1) ** 2 * sw ** 2 / ((0.17 / 2.3548 / 0.1) ** 2 + sw ** 2))
    for i in range(min(int(n_batches_ref), len(va))):
        xb, _ = va[i]
        fb, wb = np.asarray(xb[p + "e_flux"])[..., 0], np.asarray(xb[p + "e_w"])[..., 0]
        mb = (wb > 0).astype(np.float32)
        eb, tb = sp.raw_ellipticity(jnp.asarray(fb), jnp.asarray(mb), sw)
        eb, tb = np.asarray(eb), np.asarray(tb)
        fr.append(np.asarray(sp.masked_weight_fraction(jnp.asarray(mb), sw)))
        fin.append(np.isfinite(eb).all(-1) & (tb > 0))
        poor.append(tb < 2.0 * t_psf)
        n_ += len(fb)
    fr, fin, poor = np.concatenate(fr), np.concatenate(fin), np.concatenate(poor)
    mx = float(model.es_max_masked)
    res["references"] = dict(n=int(n_), finite_share=float(fin.mean()), masked_frac_median=float(np.median(fr)),
                             masked_frac_p90=float(np.percentile(fr, 90)), share_above_max_masked=float((fr > mx).mean()),
                             share_poorly_resolved=float(poor.mean()),
                             share_kept=float((fin & (fr <= mx)).mean()))
    ok["references"] = res["references"]["share_kept"] >= 0.8
    # the training path itself (2026-12-03, after job 1165544): noise on, the reference selection, on several
    # training batches: the ES finite and bounded, the share of draws out of the unit disk, the share of blends kept,
    # and the backbone gradient norms of the ES against the CFM's (optim.term_grad_stats), whose spread across batches
    # must stay moderate (max / median), since the loss weight is set from their median
    if tr is not None:
        from .optim import term_grad_stats
        recs, es_v, kept, outd = [], [], [], []
        for j in range(min(int(n_batches_grad), len(tr))):
            xb, _ = tr[(j * 7919) % len(tr)]
            o = model(xb, training=False)
            es_v.append(float(np.asarray(o["es"])))
            kept.append(float(np.asarray(o["es_kept"])))
            outd.append(float(np.asarray(o["es_draw_out_of_disk"])))
            recs.append(term_grad_stats(model, xb))
        g_es = np.array([r["g_es"] for r in recs])
        g_cfm = np.array([r["g_cfm"] for r in recs])
        res["train_path"] = dict(es=es_v, es_kept=kept, draw_out_of_disk=outd, g_es=g_es.tolist(),
                                 g_cfm=g_cfm.tolist(), g_es_max_over_median=float(np.max(g_es) / max(np.median(g_es),
                                                                                                    1e-30)))
        ok["train_path"] = bool(np.all(np.isfinite(es_v)) and max(es_v) < 2.0 and min(kept) > 0.3
                                and np.all(np.isfinite(g_es)) and res["train_path"]["g_es_max_over_median"] <= 20.0)
    res["checks"] = ok
    res["passed"] = bool(all(ok.values()))
    print("B-ES start checks: " + json.dumps({k: v for k, v in res.items() if k != "references"})
          + " | references " + json.dumps(res["references"]), flush=True)
    if not res["passed"] and strict:
        raise RuntimeError(f"B-ES start checks failed: {ok}")
    return res


def k2f_start_check(model, va, n_batches=4, strict=True):
    # K2'-Shape / -Moments start checks (2026-12-03, Anna), on validation batches:
    #   moments    raw masked weighted moments of a Gaussian (exact: (C^-1 + W^-1)^-1), and the jvp of the
    #              reconstruction's (e1, e2, log trace) along random latent directions against central differences;
    #   gradients  d morph / d decoder weights on a batch: finite; per-example d morph / d image norms: p99 / median;
    #   references the share of D1 examples with S/N_i >= morph_min_snr and finite, positive target moments.
    import jax
    import jax.numpy as jnp

    from . import shape_proxy as sp
    sw, res, ok = float(model.sigma_w), {}, {}
    n = 59
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2.0
    C = np.array([[5.0, 1.2], [1.2, 3.0]])
    r_ = np.stack([xx, yy], -1)
    g = np.exp(-0.5 * np.einsum("...i,ij,...j->...", r_, np.linalg.inv(C), r_)).astype(np.float32)
    Cw = np.linalg.inv(np.linalg.inv(C) + np.eye(2) / sw ** 2)
    _, q, _ = sp.masked_moments(jnp.asarray(g[None]), jnp.ones((1, n, n)), sw)
    res["gaussian_abs_err"] = float(np.max(np.abs(np.asarray(q)[0] - Cw)))
    ok["gaussian"] = res["gaussian_abs_err"] < 2e-3 * float(np.trace(Cw))
    x, _ = va[0]
    mu, _ = model.k1_encoder(np.asarray(x["e_in"]), training=False)
    mu = jnp.asarray(np.asarray(mu))
    cond = None if x.get("r_psf") is None else jnp.asarray(np.asarray(x["r_psf"]))
    mask = jnp.asarray((np.asarray(x["r_w"])[..., model.band] > 0).astype(np.float32))

    def f(z):
        img = (model.decoder(z, cond=cond) * model.scale)[..., model.band]
        e, tr = sp.raw_ellipticity(img, mask, sw)
        return jnp.concatenate([e, jnp.log(jnp.maximum(tr, 1e-6))[:, None]], -1)
    # unit directions and central differences at h and h / 2, Richardson-extrapolated (4 d(h/2) - d(h)) / 3: the
    # truncation error of a single difference is not the derivative's error (jobs 1165759 / 60 stopped on 0.103
    # with a raw Gaussian direction of norm ~ 5.7 and h = 0.05)
    v = np.random.default_rng(0).normal(size=mu.shape).astype(np.float32)
    v = jnp.asarray(v / np.linalg.norm(v, axis=-1, keepdims=True))
    _, tj = jax.jvp(f, (mu,), (v,))
    hh = 0.05
    fd1 = (np.asarray(f(mu + hh * v)) - np.asarray(f(mu - hh * v))) / (2 * hh)
    fd2 = (np.asarray(f(mu + 0.5 * hh * v)) - np.asarray(f(mu - 0.5 * hh * v))) / hh
    fd = (4.0 * fd2 - fd1) / 3.0
    tj = np.asarray(tj)
    nz = np.linalg.norm(tj, axis=-1) > 1e-6
    rel = np.linalg.norm(tj - fd, axis=-1)[nz] / np.linalg.norm(tj, axis=-1)[nz]
    rel1 = np.linalg.norm(tj - fd1, axis=-1)[nz] / np.linalg.norm(tj, axis=-1)[nz]
    res["jvp_vs_fd_median"] = float(np.median(rel)) if nz.any() else None
    res["jvp_vs_fd_single_h_median"] = float(np.median(rel1)) if nz.any() else None
    ok["moments_jvp"] = res["jvp_vs_fd_median"] is not None and res["jvp_vs_fd_median"] < 0.1
    out = model(x, training=False)
    obs = jnp.asarray(np.asarray(x["r_flux"]))

    def per_image(img_band):
        o = dict(mean=jnp.concatenate([jnp.asarray(np.asarray(out["mean"]))[..., :model.band], img_band[..., None],
                                       jnp.asarray(np.asarray(out["mean"]))[..., model.band + 1:]], -1))
        return model.morph_terms(dict(x, r_flux=obs), o)["morph"]
    gi = np.asarray(jax.grad(per_image)(jnp.asarray(np.asarray(out["mean"]))[..., model.band]))
    gn = np.linalg.norm(gi.reshape(len(gi), -1), axis=-1)
    gn = gn[gn > 0]
    res["grad_finite"] = bool(np.isfinite(gi).all())
    res["grad_norm_median"] = float(np.median(gn)) if len(gn) else None
    res["grad_norm_p99"] = float(np.percentile(gn, 99)) if len(gn) else None
    ok["gradients"] = res["grad_finite"] and res["grad_norm_median"] is not None and \
        res["grad_norm_p99"] <= 50.0 * res["grad_norm_median"]
    kept, n_ = 0, 0
    for i in range(min(int(n_batches), len(va))):
        xb, _ = va[i]
        o = model(xb, training=False)
        t = model.morph_terms(xb, o)
        kept += float(np.asarray(t["morph_kept"])) * len(np.asarray(xb["r_flux"]))
        n_ += len(np.asarray(xb["r_flux"]))
    res["share_supervised"] = kept / max(n_, 1)
    ok["references"] = res["share_supervised"] > 0.02
    res["checks"] = ok
    res["passed"] = bool(all(ok.values()))
    print("K2' morphological start checks: " + json.dumps(res), flush=True)
    if not res["passed"] and strict:
        raise RuntimeError(f"K2' morphological start checks failed: {ok}")
    return res


def k1s_start_check(model, va, n_batches=4, strict=True):
    # K1'-Shape start checks (2026-12-03, Anna), on validation batches of both halves:
    #   moments     raw masked weighted moments of a Gaussian (exact: (C^-1 + W^-1)^-1);
    #   exclusion   the observation's moments ignore the excluded pixels (w = 0: neighbours, masked pixels): the
    #               reference (e, trace) unchanged when those pixels are replaced by large values;
    #   jvp         per half, the jvp of the reconstruction's (e1, e2, log trace) along unit latent directions through
    #               the VIS decoder against Richardson-extrapolated central differences (h, h / 2);
    #   gradients   d morph / d reconstructed image per half: finite, p99 / median of the per-example norms;
    #   references  the share of each half kept by the selection (aperture S/N, masked weight, |e| < 1).
    import jax
    import jax.numpy as jnp

    from . import shape_proxy as sp
    from .models import raw_morph
    sw, res, ok = float(model.sigma_w), {}, {}
    n = 59
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2.0
    C = np.array([[5.0, 1.2], [1.2, 3.0]])
    r_ = np.stack([xx, yy], -1)
    g = np.exp(-0.5 * np.einsum("...i,ij,...j->...", r_, np.linalg.inv(C), r_)).astype(np.float32)
    Cw = np.linalg.inv(np.linalg.inv(C) + np.eye(2) / sw ** 2)
    _, q, _ = sp.masked_moments(jnp.asarray(g[None]), jnp.ones((1, n, n)), sw)
    res["gaussian_abs_err"] = float(np.max(np.abs(np.asarray(q)[0] - Cw)))
    ok["gaussian"] = res["gaussian_abs_err"] < 2e-3 * float(np.trace(Cw))
    P = model.psf_cov
    if P is not None:
        # K1'-Shape-PSF: a Gaussian galaxy C seen through a Gaussian PSF (the observed image is the Gaussian of
        # C + Pg) gives back C's distortions exactly (masked weighted moments, unweighting, PSF subtraction)
        Pg = np.array([[0.6, 0.05], [0.05, 0.5]])
        T = C + Pg
        go = np.exp(-0.5 * np.einsum("...i,ij,...j->...", r_, np.linalg.inv(T), r_)).astype(np.float32)
        e_, _, rr, okk = sp.psf_corrected_masked(jnp.asarray(go[None]), jnp.ones((1, n, n)), jnp.asarray(Pg), sw)
        e_true = np.array([(C[0, 0] - C[1, 1]) / np.trace(C), 2 * C[0, 1] / np.trace(C)])
        res["psf_gaussian_abs_err"] = float(np.max(np.abs(np.asarray(e_)[0] - e_true)))
        res["psf_cov"] = np.asarray(P).tolist()
        ok["psf_gaussian"] = bool(np.asarray(okk)[0]) and res["psf_gaussian_abs_err"] < 2e-3
    x, _ = va[0]
    out = model(x, training=False)
    for h in ("d2", "d1"):
        p = h + "_"
        obs = np.asarray(x[p + "e_flux"])[..., 0]
        w = np.asarray(x[p + "e_w"])[..., 0]
        mask = jnp.asarray((w > 0).astype(np.float32))
        e0, t0 = sp.raw_ellipticity(jnp.asarray(obs), mask, sw)
        big = np.where(w > 0, obs, 1e3 * (np.abs(obs).max() + 1.0)).astype(np.float32)
        e1_, t1_ = sp.raw_ellipticity(jnp.asarray(big), mask, sw)
        fin = np.isfinite(np.asarray(e0)).all(-1)
        res[f"exclusion_max_abs_de_{h}"] = float(np.max(np.abs(np.asarray(e1_) - np.asarray(e0))[fin])) if fin.any() \
            else None
        res[f"share_masked_pixels_{h}"] = float(np.mean(w <= 0))
        ok[f"exclusion_{h}"] = res[f"exclusion_max_abs_de_{h}"] is not None and res[f"exclusion_max_abs_de_{h}"] < 1e-4
        mu, _ = model.encoder(np.asarray(x[p + "e_in"]), training=False)
        mu = jnp.asarray(np.asarray(mu))

        def f(z):
            img = (model.decoder(z) * model.scale)[..., 0]
            if P is None:
                e, tr = sp.raw_ellipticity(img, mask, sw)
            else:
                e, tr, _, _ = sp.psf_corrected_masked(img, mask, P, sw)
            return jnp.concatenate([e, jnp.log(jnp.maximum(tr, 1e-6))[:, None]], -1)
        v = np.random.default_rng(0).normal(size=mu.shape).astype(np.float32)
        v = jnp.asarray(v / np.linalg.norm(v, axis=-1, keepdims=True))
        _, tj = jax.jvp(f, (mu,), (v,))
        hh = 0.05
        fd1 = (np.asarray(f(mu + hh * v)) - np.asarray(f(mu - hh * v))) / (2 * hh)
        fd2 = (np.asarray(f(mu + 0.5 * hh * v)) - np.asarray(f(mu - 0.5 * hh * v))) / hh
        fd = (4.0 * fd2 - fd1) / 3.0
        tj = np.asarray(tj)
        nz = np.linalg.norm(tj, axis=-1) > 1e-6
        rel = np.linalg.norm(tj - fd, axis=-1)[nz] / np.linalg.norm(tj, axis=-1)[nz]
        rel1 = np.linalg.norm(tj - fd1, axis=-1)[nz] / np.linalg.norm(tj, axis=-1)[nz]
        res[f"jvp_vs_fd_median_{h}"] = float(np.median(rel)) if nz.any() else None
        res[f"jvp_vs_fd_single_h_median_{h}"] = float(np.median(rel1)) if nz.any() else None
        ok[f"moments_jvp_{h}"] = res[f"jvp_vs_fd_median_{h}"] is not None and res[f"jvp_vs_fd_median_{h}"] < 0.1
        pred = jnp.asarray(np.asarray(out[f"mean_{h}"]))[..., 0]

        def per_image(img):
            return jnp.sum(raw_morph(img, jnp.asarray(obs), jnp.asarray(w), sw, model.kind, model.min_snr,
                                     model.max_masked, P, model.min_res)[0])
        gi = np.asarray(jax.grad(per_image)(pred))
        gn = np.linalg.norm(gi.reshape(len(gi), -1), axis=-1)
        gn = gn[gn > 0]
        res[f"grad_finite_{h}"] = bool(np.isfinite(gi).all())
        res[f"grad_norm_median_{h}"] = float(np.median(gn)) if len(gn) else None
        res[f"grad_norm_p99_{h}"] = float(np.percentile(gn, 99)) if len(gn) else None
        ok[f"gradients_{h}"] = res[f"grad_finite_{h}"] and res[f"grad_norm_median_{h}"] is not None and \
            res[f"grad_norm_p99_{h}"] <= 50.0 * res[f"grad_norm_median_{h}"]
    kept = {"d2": [], "d1": []}
    for i in range(min(int(n_batches), len(va))):
        xb, _ = va[i]
        t, _ = model.terms(xb, model(xb, training=False))
        for h in kept:
            kept[h].append(float(np.asarray(t[f"morph_kept_{h}"])))
    for h in kept:
        res[f"share_supervised_{h}"] = float(np.mean(kept[h]))
        ok[f"references_{h}"] = res[f"share_supervised_{h}"] > 0.05
    res["checks"] = ok
    res["passed"] = bool(all(ok.values()))
    print("K1' morphological start checks: " + json.dumps(res), flush=True)
    if not res["passed"] and strict:
        raise RuntimeError(f"K1' morphological start checks failed: {ok}")
    return res


class _FirstBatches(keras.utils.PyDataset):
    # the first n batches of a validation dataset (the same rows and fixed draws as the full validation)
    def __init__(self, ds, n):
        super().__init__()
        self.ds, self.n = ds, min(int(n), len(ds))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.ds[i]


class RawValidation(keras.callbacks.Callback):
    # B-CLIP (2026-12-03, Anna): with an EMA, the validation measures the averaged weights, which lag the fine-tuning
    # (B's EMA 0.999: after 300 updates 74 % of the starting point, and the new heads start from random weights).
    # At every epoch end, after the EMA validation (the current weights are back in place), the current weights are
    # also evaluated on the first n validation batches (raw_val_<metric> in the epoch logs: history.csv, W&B) and
    # saved as <submodel>_raw_last.weights.h5.
    # steps (2026-12-03, Anna: B-CLIP / B-FT on 5 epochs with an intermediate check of the trained weights): also
    # at these training updates (counted from this fit's start), the current weights on the same batches, written to
    # <run>/raw_val_steps.json and printed (not in the epoch logs).
    def __init__(self, va, n_batches, subs, run_dir, steps=()):
        super().__init__()
        self.va = _FirstBatches(va, n_batches)
        self.subs, self.run_dir = subs, Path(run_dir)
        self.steps, self._step = {int(x) for x in (steps or ())}, 0

    def on_train_batch_end(self, batch, logs=None):
        self._step += 1
        if self._step not in self.steps:
            return
        from .optim import _sync
        _sync(self.model)
        v = self.model.evaluate(self.va, verbose=0, return_dict=True)
        p = self.run_dir / "raw_val_steps.json"
        rec = json.loads(p.read_text()) if p.exists() else []
        rec.append(dict(step=self._step, **{k: float(x) for k, x in v.items()}))
        p.write_text(json.dumps(rec, indent=1))
        for name, sm in self.subs.items():
            sm.save_weights(str(self.run_dir / f"{name}_raw_step{self._step}.weights.h5"))
        print(f"current (non-EMA) weights at update {self._step}, {len(self.va)} validation batches: "
              + ", ".join(f"{k} {float(x):.5g}" for k, x in v.items()), flush=True)

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        v = self.model.evaluate(self.va, verbose=0, return_dict=True)
        logs.update({f"raw_val_{k}": float(x) for k, x in v.items()})
        for name, sm in self.subs.items():
            sm.save_weights(str(self.run_dir / f"{name}_raw_last.weights.h5"))
        print("current (non-EMA) weights, " + f"{len(self.va)} validation batches: "
              + ", ".join(f"{k} {float(x):.5g}" for k, x in v.items()), flush=True)


class StepTimer(keras.callbacks.Callback):
    # Wall time per training update outside compilation and validation (2026-12-02, Anna): the gaps between
    # consecutive on_train_batch_end of an epoch, its first 10 updates left out (compilation, warm-up of the loaders);
    # the validation passes timed apart. Printed at every epoch end and written to <run>/step_time.json.
    SKIP = 10

    def __init__(self, rd):
        super().__init__()
        self.rd, self.rec = Path(rd), []

    def on_epoch_begin(self, epoch, logs=None):
        self._last, self._gaps, self._n = None, [], 0

    def on_train_batch_end(self, batch, logs=None):
        now = time.perf_counter()
        self._n += 1
        if self._last is not None and self._n > self.SKIP:
            self._gaps.append(now - self._last)
        self._last = now

    def on_test_begin(self, logs=None):
        self._t_val = time.perf_counter()

    def on_test_end(self, logs=None):
        self._val_s = time.perf_counter() - self._t_val

    def on_epoch_end(self, epoch, logs=None):
        g = np.asarray(self._gaps)
        r = dict(epoch=int(epoch), updates_timed=int(len(g)),
                 step_s_median=float(np.median(g)) if len(g) else None,
                 step_s_mean=float(np.mean(g)) if len(g) else None,
                 step_s_q90=float(np.percentile(g, 90)) if len(g) else None,
                 validation_s=float(getattr(self, "_val_s", float("nan"))))
        self.rec.append(r)
        write_json(self.rd / "step_time.json", self.rec)
        print("step time (outside compilation and validation): " + ", ".join(
            f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)


def _k1d_grad_split(model, tr, rd, when, n_batches=4, per_half=32, fn=None):
    # K1': encoder gradient norms of the D2 and D1 terms (models.k1d_grad_split; K1'-Shape: models.k1s_grad_split,
    # ELBO and morphological terms per half, encoder and decoder) on the first train batches (32 examples of each
    # half), written to <run>/grad_split_<when>.json
    fn = fn or k1d_grad_split
    recs = []
    for i in range(min(n_batches, len(tr))):
        x, _ = tr[i]
        x = {k: v[:per_half] for k, v in x.items()}
        if not model.built:
            model(x)
        recs.append(fn(model, x))
    mean = {k: float(np.mean([r[k] for r in recs])) for k in recs[0]}
    write_json(Path(rd) / f"grad_split_{when}.json", dict(batches=recs, mean=mean, per_half=per_half))
    print(f"deblend k1d encoder gradients ({when}, {len(recs)} batches x {per_half} per half): "
          + ", ".join(f"{k} {v:.4g}" for k, v in mean.items()), flush=True)


def train(cfg, stage, seed=None, resume=True, force=False, max_steps=None, time_budget_s=None):
    # time_budget_s: stop after that many seconds (from this call) without writing DONE; the same command resumes
    # from <run>/backup. Ignored with max_steps (pilot runs are short and not resumable).
    t0 = time.time()
    seed_v = int(cfg["deblend"]["seed"]) if seed is None else int(seed)
    set_seeds(seed_v)
    rd = run_dir(cfg, stage, seed)
    rd.mkdir(parents=True, exist_ok=True)
    if not prepare_run_dir(rd, resume, force):
        return rd
    s = settings(cfg, stage)
    if max_steps:
        s["train"].update(train_steps=int(max_steps), backup_every_steps=None)
    deps = {k: dep_dir(cfg, k, seed) for k in DEPENDS[stage]}
    gpus = int(s["train"].get("gpus", 1) or 1)
    if gpus > 1:
        data_parallel(gpus)
    try:
        return _train(cfg, stage, seed, s, deps, rd, seed_v, t0, resume, max_steps, time_budget_s)
    finally:
        if gpus > 1:
            keras.distribution.set_distribution(None)


def plan(s, n_batches, max_steps=None):
    # Epochs, updates per epoch and total updates of a stage: train_steps (a budget in updates) or epochs; a pilot
    # (max_steps) runs that many updates. updates_per_epoch (with train_steps): shorter "epochs", i.e. a validation
    # and a checkpoint every that many updates (each one on new batches: the order is redrawn at every epoch).
    tr = s["train"]
    upe = tr.get("updates_per_epoch")
    if upe and not max_steps:
        spe = min(int(n_batches), int(upe))
        epochs = max(1, int(np.ceil(int(tr.get("train_steps") or spe) / spe)))
        return epochs, spe, epochs * spe
    spe = min(int(n_batches), int(max_steps)) if max_steps else int(n_batches)
    epochs = schedule(tr, n_batches)
    return epochs, spe, epochs * spe


def scaled_protocol(p, total):
    # The lambda_D1 protocol must end before 60 % of the run (pilots of a few hundred updates): shrunk otherwise.
    p = dict(p)
    end = p["warm"] + p["measure"] + p["ramp"]
    if end > 0.6 * total:
        f = 0.6 * total / end
        for k in ("warm", "measure", "ramp"):
            p[k] = max(int(p[k] * f), 1)
        p["every"] = max(1, min(int(p["every"]), p["measure"] // 4 or 1))
    return p


def _train(cfg, stage, seed, s, deps, rd, seed_v, t0, resume, max_steps, time_budget_s):
    s["_run_dir"] = str(rd)
    model, (tr, va), frozen, subs = build(cfg, stage, s, seed_v, deps)
    s.pop("_run_dir", None)
    dvg_readers = s.pop("_dvg_readers", None)
    guard = FrozenGuard(**frozen) if frozen else None
    from ..ml.debvader_bridge import weights_fingerprint
    t = s["train"]
    epochs, spe, total = plan(s, len(tr), max_steps)
    sched, warm = lr_schedule(t["learning_rate"], total, t.get("warmup_frac", 0.02), t.get("final_lr_frac", 0.01))
    m = s["model"]
    if hasattr(model, "kl_warmup"):
        model.kl_warmup = int(round(float(m.get("kl_warmup_frac", 0.0)) * total))
    start_epoch, extra = 0, []
    if getattr(model, "lambda_auto", False):
        model.protocol = scaled_protocol(model.protocol, total)
        p = model.protocol
        # Best checkpoint and early stopping count only once lambda_D1 is fixed.
        start_epoch = min(int(np.ceil((p["warm"] + p["measure"] + p["ramp"]) / spe)), max(epochs - 1, 0))
        extra.append(LambdaD1Protocol(tr, rd, p))
    if stage in ("b2", "b3", "a2", "bclip", "bjac", "bherm", "bes", "k2f", "k1s", "battn"):
        extra.append(AuxGradMonitor(tr, rd, int(m.get("grad_monitor_every", 200)),
                                   int(m.get("grad_monitor_batches", 1))))
    ema = float(m["ema"]) if m.get("ema") else None
    # Steady-state gradient norms (the clipping threshold is read from them): after the warm-up, and for C2 once
    # lambda_D1 is fixed.
    stats_from = warm
    if getattr(model, "lambda_auto", False):
        p = model.protocol
        stats_from = max(warm, int(p["warm"] + p["measure"] + p["ramp"]))
    lr_mult = None
    if stage == "battn" and float(m.get("new_lr_mult", 1.0)) != 1.0:
        # B-Attention (2026-12-03): the parts that start from scratch (attention, contrastive heads) learn new_lr_mult
        # times faster than B's fine-tuned weights
        lr_mult = dict(new=(model.student.attn.trainable_variables + model.heads.trainable_variables,
                            float(m["new_lr_mult"])))
    opt = DeblendAdam(sched, t.get("global_clipnorm"), ema=ema, ema_start=warm, stats_from=stats_from,
                      groups=model.grad_groups() if hasattr(model, "grad_groups") else None, lr_mult=lr_mult)
    monitor = m.get("monitor") or MONITOR.get(stage, "val_total_loss")
    s["schedule"] = dict(epochs=epochs, updates_per_epoch=spe, total_updates=total, warmup_updates=warm,
                         peak_lr=float(t["learning_rate"]), final_lr=float(t["learning_rate"]) *
                         float(t.get("final_lr_frac", 0.01)), kl_warmup_updates=getattr(model, "kl_warmup", None),
                         lambda_protocol=getattr(model, "protocol", None) if getattr(model, "lambda_auto", False)
                         else None, monitor=monitor, select_from_epoch=start_epoch, ema=ema,
                         global_clipnorm=t.get("global_clipnorm"), grad_stats_from=stats_from)
    if s.get("latent_stats") is not None:
        write_json(rd / "latent_stats.json", s["latent_stats"])
    if s.get("geo_stats") is not None:
        write_json(rd / "geo_stats.json", s["geo_stats"])
    cfg.snapshot(rd / "ml_config.yaml")
    record = {k: v for k, v in s.items() if k not in ("mask_pool",)}
    write_json(rd / "run.json", dict(stage=stage, run_name=rd.name, seed=seed_v, settings=record,
                                     dependencies={k: str(v) for k, v in deps.items()},
                                     dependency_fingerprints={k: weights_fingerprint(v) for k, v in frozen.items()},
                                     n_params={k: int(v.count_params()) for k, v in subs.items()},
                                     n_train_batches=len(tr), d2_selection=_selection(tr),
                                     environment=environment()))
    print(f"deblend {stage}: {epochs} epochs x {spe} updates = {total}, warm-up {warm}, peak lr "
          f"{t['learning_rate']:.3g}, monitor {monitor}, global clipnorm {t.get('global_clipnorm')}"
          + (f", EMA {ema}" if ema else "") + "; parameters: "
          + ", ".join(f"{k} {int(v.count_params()):,}" for k, v in subs.items()), flush=True)
    model.compile(optimizer=opt)
    if ema and stage in ("b2", "b3", "boracle", "norecon", "bclip", "battn") and not (rd / "ema_start_check.json").exists():
        write_json(rd / "ema_start_check.json", ema_start_check(cfg, model, opt, deps["B"], s["d"], va,
                                                                 outputs=stage != "norecon"))
    if stage == "dvreal" and not (rd / "destandardisation_check.json").exists():
        write_json(rd / "destandardisation_check.json", dvreal_start_check(cfg, model, deps["A"], s, va))
    if stage == "hr1a":
        extra.append(HRPilotMonitor(model, tr, rd, int(m.get("audit_every", 25)), int(m.get("audit_steps", 200))))
        extra.append(DivergenceGuard(rd, float(m.get("divergence_factor", 100.0))))
    if stage == "norecon":
        extra.append(UnphysicalDraws(model.student, va, opt, int(m.get("unphysical_batches", 4)),
                                     int(m.get("unphysical_k", 16)), int(m.get("unphysical_nfe", 20)), seed_v))
    if s.get("init_from_run") and not (rd / "start_val.json").exists():
        # Validation before the first update of a warm-started run: the source's posteriors (the new block starts
        # at zero), on the same galaxies and draws as every later checkpoint.
        v = model.evaluate(va, verbose=0, return_dict=True)
        write_json(rd / "start_val.json", {k: float(x) for k, x in v.items()})
        print("validation before the first update: " + ", ".join(f"val_{k} {float(x):.6g}" for k, x in v.items()),
              flush=True)
        if m.get("keep_start_if_best"):
            # The starting point competes for the best checkpoint: a later epoch is kept only if it beats the
            # source on the monitored validation loss (deblend.<stage>.keep_start_if_best).
            key = monitor[4:] if monitor.startswith("val_") else monitor
            if key in v and np.isfinite(float(v[key])):
                for name, sm in subs.items():
                    sm.save_weights(str(rd / f"{name}_best.weights.h5"))
                write_json(rd / "best.json", dict(value=float(v[key]), epoch=0, monitor=monitor,
                                                  time=time.strftime("%Y-%m-%d %H:%M:%S"), note="starting point"))
                print(f"starting point saved as the best checkpoint ({monitor} {float(v[key]):.6g})", flush=True)
    resumable = resume and not max_steps
    # W&B (DP2_WANDB=1, offline on the compute nodes): after GradNormLogger, so that its entries are in the epoch logs.
    wb = WandbLogger(rd, rd.name, str(cfg["deblend"].get("run_suffix") or "") or "campaign",
                     dict(stage=stage, seed=seed_v, **{k: v for k, v in record.items() if k in ("train", "model",
                                                                                                "schedule", "d")}),
                     preview=({k: v[:4] for k, v in va[0][0].items()} if images_enabled() else None))
    raw = [RawValidation(va, int(m.get("raw_val_batches", 40)), subs, rd, m.get("raw_val_steps") or ())] \
        if ema and stage in ("bclip", "battn") else []
    if stage == "dvg":
        # before the W&B logger: its epoch scalars (dvg_*) then go into the epoch logs
        from .dvg import DVGMonitor
        k1sp = "K" if (m.get("decoder", "k2") == "k2" and m["option"] == "K") else "R"
        raw = raw + [DVGMonitor(cfg, va, rd, dvg_readers, k1sp, s["d"], wb, int(m.get("monitor_batches", 8)),
                                int(m.get("panel_every", 5)), seed_v, max_frac_ap=m.get("max_masked_ap_frac", 0.15),
                                n_fixed=int(m.get("panel_fixed", 4)), n_random=int(m.get("panel_random", 2)))]
    first = [GradNormLogger(rd)] + raw + [wb] + ([EMAValidation()] if ema else []) + extra
    cbs = callbacks(rd, subs, t["early_stopping_patience"], resumable, t.get("backup_every_steps"),
                    monitor=monitor, start_epoch=start_epoch, ema=(lambda: EMAWeights(opt)) if ema else None,
                    first=first)
    budget = None
    if time_budget_s and resumable:
        backup = next(c for c in cbs if isinstance(c, keras.callbacks.BackupAndRestore))
        budget = TimeBudget(time_budget_s, backup, t0)
        cbs.append(budget)
    short = bool(max_steps) or (bool(t.get("updates_per_epoch")) and spe < len(tr))
    timer = StepTimer(rd)
    cbs.append(timer)
    gsplit = dict(k1d=None, k1s=k1s_grad_split)
    if stage == "k1s" and not (rd / "grad_split_start.json").exists():
        _k1d_grad_split(model, tr, rd, "start", fn=k1s_grad_split)
    if stage == "k1d" and not (rd / "grad_split_start.json").exists():
        # once per run (a resumed chunk keeps the first measurement); eager calls: on V100 they can trip the cuDNN
        # autotuning fallback, run the full training with DP2_V100_AUTOTUNE=0 (K1's level)
        _k1d_grad_split(model, tr, rd, "start")
    model.fit(tr, validation_data=va, epochs=epochs, steps_per_epoch=spe if short else None, callbacks=cbs,
              verbose=2)
    if stage in gsplit and not (budget is not None and budget.hit):
        _k1d_grad_split(model, tr, rd, "end", fn=gsplit[stage])
    try:
        import jax
        ms = jax.devices()[0].memory_stats() or {}
        if ms.get("peak_bytes_in_use"):
            write_json(rd / "gpu_memory.json", dict(peak_bytes_in_use=int(ms["peak_bytes_in_use"]),
                                                    bytes_limit=int(ms.get("bytes_limit", 0))))
            print(f"GPU memory: peak {ms['peak_bytes_in_use'] / 1e9:.2f} GB of {ms.get('bytes_limit', 0) / 1e9:.1f} GB",
                  flush=True)
    except Exception:  # noqa: BLE001 - CPU backends have no memory stats
        pass
    if budget is not None and budget.hit:
        print(f"deblend {stage}: stopped on the time budget, not finished (no DONE); the same command resumes")
        return rd
    if guard is not None:
        after = guard.check()
        write_json(rd / "frozen_check.json", dict(before=guard.before, after=after, unchanged=True))
    (rd / "DONE").write_text(f"deblend stage {stage} finished\n")
    print(f"deblend {stage} -> {rd}")
    return rd


# Former name, kept for the scripts that compile a stage outside a training (bench, speed_probe).
def optimizer(lr, clipnorm=None, warmup_steps=0):
    return DeblendAdam(float(lr), clipnorm)
