# pseudo_gt.py
# Anna Preto
# AstroDeep Project
# K2 pseudo ground truths of the real D2 blends (2026-12-06, Anna; docs/pseudo_gt_debvader.md section 4): for every
# D2 central, N draws of K1's posterior of its masked VIS stamp, decoded by the frozen K2 with the Rubin PSF of the
# object. The draws are kept apart: they are never averaged (unlike pseudo.py, DVReal's mean target). They are the
# targets of the Gaussian DebVAder stage (train.py stage "dvg", models.RunDVGModel).
#
# Option K: latent z_k = mu_K1 + sigma_K1 eps_k in K1's space, image K2(z_k, psf). B's frozen decoder is then K2.
# Option R: the K2 image y_k re-projected into the frozen Rubin VAE's latent space by a MAP fit,
#     z_R,k = argmin_z 1/2 sum W (y_k - D_R(z) scale)^2 + 1/2 |z|^2,
#     W = the blend's inverse variance moved into K2's frame (DVReal's metric), Adam from the Rubin VAE encoder's
#     mean of the clean y_k, `map_steps` steps (lr, then lr / 5 for the second half); image stored = D_R(z_R,k), so
#     that the stored latent and image match exactly under B's decoder (the Rubin VAE decoder).
# eps_k of galaxy `row` (its D2 row) = default_rng([seed, row, k]).standard_normal(d): any draw can be made again
# alone, from post.npy and the seed.
#
# Layout: <deblend>/pseudo_gt/<tag>/<split>/part_<k>of<n>/ (one part per job of a sharded generation, contiguous
# ranges of the split's rows; a single job writes part_1of1), each with
#   rows.npy (n,) int64 D2 rows, in the order of every array
#   latents.npy (n, N, d) float32; post.npy (n, 2, d) float32 (mu, log var of K1); cond.npy (n, n_cond) float32 (the
#   PSF features the decoders took, not augmented)
#   images.npy (n, N, side, side, bands) float16, DECODER UNITS (x the Rubin scale of norm_stats.json = physical flux),
#   K2's frame (centred on the Euclid target, as D1 and every K2 decoding); absent with images="none"
#   fit.npy (n, N, 3) float32, Option R only: MAP chi2 per valid pixel against the K2 draw, flux ratio MAP / draw
#   (sum over the valid pixels and bands), steps
#   extra.npy (n, 3 + bands) float32: masked VIS flux fraction (K1's VIS model of the central, decoded from mu_K1),
#   masked VIS pixel fraction (stamp), masked VIS pixel fraction in the aperture (r <= 3 sigma_vis_px around the
#   target, k2_draws' frac_pix_ap: the eligibility cut of B, deblend.dvg.max_masked_ap_frac), sky sigma per band in
#   decoder units (from the blend's ivar)
#   shift.npy (n, 2) float32: the sub-pixel translation applied to every K2 image (Rubin pixels, x column, y row)
#   done.npy (n_blocks,) bool: blocks of `block` galaxies written; a restart skips them (resumable)
#   manifest.parquet (written when every block is done): D2 row, catalogue columns, extra columns
#   info.json: settings, runs and weight fingerprints, config hash, git commit, units, frame, timings, checks
#   panels/ (only with DP2_WANDB_IMAGES): PNG panels (DP2 pixels: never copied off Jean Zay except to W&B)
# Nothing existing is overwritten: an existing part with other settings is an error.

import json
import time
from pathlib import Path

import numpy as np

MANIFEST_COLUMNS = ("split", "group_id", "euclid_object_id", "rubin_object_id", "object_id", "tract", "patch",
                    "rc_offset_x_px", "rc_offset_y_px", "snr_i", "snr_vis", "euclid_vis_mag", "partner_vis_mag",
                    "partner_sep_arcsec", "sigma_vis_px", "n_rubin_in_group", "n_euclid_in_group")
BAND_I = 3
N_EXTRA = 3                     # extra.npy columns before the sky sigmas
AP_SIGMA, AP_DEFAULT_PX = 3.0, 9.0   # aperture of the masked-pixel fraction: 3 sigma_vis_px (9 VIS px without it)


def root(cfg):
    from .data import deblend_dir
    return deblend_dir(cfg) / "pseudo_gt"


def default_tag(option, N, seed, k1_dir, k2_dir, map_steps=None, subpixel="none"):
    t = f"{option}_N{int(N)}_s{int(seed)}_{Path(k1_dir).name}_{Path(k2_dir).name}"
    t += "" if subpixel == "none" else f"_sub{subpixel}"
    return t + (f"_map{int(map_steps)}" if option == "R" else "")


def part_name(shard):
    k, n = shard
    return f"part_{int(k) + 1}of{int(n)}"


def eps_of(seed, rows, N, d):
    # (B, N, d): eps_k of every row, rng([seed, row, k])
    return np.stack([np.stack([np.random.default_rng([int(seed), int(r), k]).standard_normal(d) for k in range(N)])
                     for r in rows]).astype(np.float32)


def _np(a):
    from keras import ops
    return np.asarray(ops.convert_to_numpy(a))


def decode(dec, z, cond, chunk=512):
    # frozen decoder, decoder units, in chunks
    from keras import ops
    out = []
    for i in range(0, len(z), chunk):
        c = None if cond is None else ops.convert_to_tensor(np.asarray(cond[i:i + chunk], np.float32))
        out.append(_np(dec(ops.convert_to_tensor(np.asarray(z[i:i + chunk], np.float32)), cond=c)))
    return np.concatenate(out)


def fourier_shift(a, dx, dy, pad=8, chunk=256):
    # Sub-pixel translation of noiseless model images by a phase ramp: a (B, n, n, C), dx / dy (B,) in pixels;
    # out(x, y) = a(x - dx, y - dy), i.e. the light moves by +dx columns (x) and +dy rows (y). Zero padding by `pad`
    # pixels (the padded side made odd: no Nyquist term, so the result is exactly real) against the circular wrap;
    # the total flux is kept exactly (the k = 0 term is untouched) up to what leaves the padded frame. Meant for
    # band-limited images (PSF-convolved models), not for noisy observations.
    import scipy.fft as sfft
    a = np.asarray(a, np.float32)
    B, n, m, C = a.shape
    dx, dy = np.broadcast_to(np.asarray(dx, np.float64), (B,)), np.broadcast_to(np.asarray(dy, np.float64), (B,))
    p = int(pad) + int((n + 2 * int(pad)) % 2 == 0)
    N = n + 2 * p
    ky = np.fft.fftfreq(N)[:, None]
    kx = np.fft.fftfreq(N)[None, :]
    out = np.empty_like(a)
    for s in range(0, B, int(chunk)):
        e = min(B, s + int(chunk))
        ap = np.zeros((e - s, N, N, C), np.float32)
        ap[:, p:p + n, p:p + m] = a[s:e]
        F = sfft.fft2(ap, axes=(1, 2), workers=-1)
        ph = np.exp(-2j * np.pi * (kx[None] * dx[s:e, None, None] + ky[None] * dy[s:e, None, None]))
        r = sfft.ifft2(F * ph[..., None].astype(np.complex64), axes=(1, 2), workers=-1)
        out[s:e] = np.real(r[:, p:p + n, p:p + m])
    return out


SUBPIXEL_MODES = ("none", "rubin", "frame")


def subpixel_shift(cfg, meta, rows, mode, which="d2"):
    # (len(rows), 2) float32, Rubin pixels (x column, y row): where the galaxy lies in the K2 frame stamp minus where
    # K2 puts it, under one of two models of what K2 learnt (subpixel_check.py measures which holds):
    #   "rubin"  K2 puts the galaxy at the stamp centre: the shift is the galaxy's sub-pixel position in the Rubin
    #            grid: D2 (K2 frame = the Rubin stamp centred on the Euclid target, integer rc_offset excluded) the
    #            Euclid position through the Rubin WCS (rubin_subpixel_dx / dy of D2); D1 (stamp centred on the
    #            Rubin object) its sub-pixel position + the Euclid - Rubin astrometric offset;
    #   "frame"  K2 copies the galaxy's position in the VIS stamp: the shift is the offset of the VIS stamp centre
    #            from the Rubin stamp centre (data.frame_offset_raw, rc_offset = 0: the K2 frame), in Rubin pixels.
    # The integer rc_offset of a Rubin-centred D2 blend is never included: it is applied apart (pseudo.to_k2_frame).
    from ..pairs.common import RUBIN_SCALE
    from . import data
    rows = np.asarray(rows, np.int64)
    if mode == "none":
        return np.zeros((len(rows), 2), np.float32)
    if mode not in SUBPIXEL_MODES:
        raise ValueError(f"sub-pixel mode {mode!r}: one of {SUBPIXEL_MODES}")
    m = meta.iloc[rows]
    rs, vs = float(RUBIN_SCALE), float(cfg["euclid"]["pixel_scale"])
    g = lambda c: m[c].to_numpy(np.float64) if c in m else np.zeros(len(m))  # noqa: E731
    if mode == "frame":
        off = data.frame_offset_raw(m, cfg, which, centering="euclid") * vs / rs
        return np.asarray(off, np.float32)
    sx, sy = g("rubin_subpixel_dx"), g("rubin_subpixel_dy")
    if which == "d1":
        sx, sy = sx + g("astrometric_west_arcsec") / rs, sy + g("astrometric_north_arcsec") / rs
    return np.nan_to_num(np.stack([sx, sy], 1)).astype(np.float32)


def make_map_fitter(dec, scale, steps, lr=0.05, chunk=512, prior=1.0):
    # MAP fit of z under the frozen decoder (JAX, the whole Adam loop compiled once per chunk size; the last chunk is
    # padded with zero weights). prior: weight of 1/2 |z|^2 (0: maximum likelihood, the decoder's own reach).
    # -> fit(z0, y, w, c) -> z
    import jax
    import jax.numpy as jnp
    sc = jnp.asarray(np.asarray(scale, np.float32))
    steps = int(steps)
    pw = float(prior)

    def loss(z, y, w, c):
        img = dec(z, cond=c) * sc
        return jnp.sum(0.5 * jnp.sum(w * (y - img) ** 2, axis=(1, 2, 3)) + 0.5 * pw * jnp.sum(z * z, axis=1))

    g_fn = jax.grad(loss)

    @jax.jit
    def run(z0, y, w, c):
        def body(t, st):
            z, m, v = st
            g = g_fn(z, y, w, c)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            tt = (t + 1).astype(jnp.float32)
            a = jnp.where(t < steps // 2, lr, lr / 5)
            z = z - a * (m / (1 - 0.9 ** tt)) / (jnp.sqrt(v / (1 - 0.999 ** tt)) + 1e-8)
            return z, m, v
        z, _, _ = jax.lax.fori_loop(0, steps, body, (z0, jnp.zeros_like(z0), jnp.zeros_like(z0)))
        return z

    def fit(z0, y, w, c):
        out = []
        for i in range(0, len(z0), chunk):
            n = min(chunk, len(z0) - i)
            def pad(a):
                return np.concatenate([a, np.zeros((chunk - n,) + a.shape[1:], a.dtype)]) if n < chunk else a
            zz = run(jnp.asarray(pad(np.asarray(z0[i:i + n], np.float32))), jnp.asarray(pad(y[i:i + n])),
                     jnp.asarray(pad(w[i:i + n])), None if c is None else jnp.asarray(pad(c[i:i + n])))
            out.append(np.asarray(zz)[:n])
        return np.concatenate(out)
    return fit


def chi2_valid(a, ref, w):
    # (B, n, n, C) -> (B,): mean of w (a - ref)^2 over the valid pixels
    ok = w > 0
    return np.where(ok, w * (a - ref) ** 2, 0.0).sum((1, 2, 3)) / np.maximum(ok.sum((1, 2, 3)), 1)


def _stretch(a):
    s = np.nanpercentile(np.abs(a), 99.5) or 1.0
    return np.arcsinh(a / (0.05 * s))


def panel_png(path, items, title):
    # items: [(name, 2D array)], one row, arcsinh-stretched per panel
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(items), figsize=(1.6 * len(items), 1.9))
    for a, (name, img) in zip(np.atleast_1d(ax), items):
        a.imshow(_stretch(np.asarray(img, np.float32)), origin="lower", cmap="gray")
        a.set_title(name, fontsize=6)
        a.set_axis_off()
    fig.suptitle(title, fontsize=7)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _wandb(name, config):
    from . import tracking
    if not tracking.enabled():
        return None
    wandb = tracking._import_wandb()
    if wandb is None:
        return None
    import os
    os.environ.setdefault("WANDB_MODE", "offline")
    try:
        return wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"),
                          entity=os.environ.get("WANDB_ENTITY") or None, name=name, group="pseudo_gt",
                          config=config, dir=os.environ.get("WANDB_DIR") or None, reinit=True)
    except Exception as e:  # noqa: BLE001 - tracking must never stop the generation
        print(f"[wandb] init failed ({e}): no tracking", flush=True)
        return None


def _cell_pick(snr, sep, frac, cell):
    # the galaxy of a batch nearest to one of 8 cells (S/N_i low / high x separation low / high x masked flux
    # fraction low / high), by ranks within the batch: reproducible, no random draw
    def rank(a):
        a = np.nan_to_num(np.asarray(a, float), nan=np.nanmedian(a) if np.isfinite(a).any() else 0.0)
        return (np.argsort(np.argsort(a)) + 0.5) / len(a)
    tgt = np.array([(cell >> 0) & 1, (cell >> 1) & 1, (cell >> 2) & 1]) * 0.5 + 0.25
    r = np.stack([rank(snr), rank(sep), rank(frac)], 1)
    return int(np.argmin(((r - tgt) ** 2).sum(1)))


def masked_ap_frac(msk, meta, rows, cfg):
    # (B,) fraction of the VIS pixels with no weight in the central's input (masked partner or invalid) within
    # AP_SIGMA sigma_vis_px of the target (VIS stamp centre + its sub-pixel position): k2_draws' frac_pix_ap
    n_e = msk.shape[-1]
    c = (n_e - 1) / 2.0
    g = lambda col: meta[col].to_numpy(float)[rows] if col in meta else np.full(len(rows), np.nan)  # noqa: E731
    sig = g("sigma_vis_px")
    rad = np.where(np.isfinite(sig) & (sig > 0), AP_SIGMA * sig, AP_DEFAULT_PX)
    ex, ey = np.nan_to_num(g("euclid_subpixel_dx")), np.nan_to_num(g("euclid_subpixel_dy"))
    yy, xx = np.indices((n_e, n_e))
    ap = np.hypot(xx[None] - (c + ex)[:, None, None], yy[None] - (c + ey)[:, None, None]) <= rad[:, None, None]
    return ((msk & ap).sum((1, 2)) / np.maximum(ap.sum((1, 2)), 1)).astype(np.float32)


def gen_panel(path, cfg, ds, x, q, row, draws, msk, sky, rc, title):
    # one galaxy of the generation: blend, Euclid original and masked, mask, 4 pseudo-GT draws, their mean and pixel
    # std, blend - mean (sky sigmas); the pseudo-GT moved into the blend's frame (-rc_offset, integer), six bands + RGB
    from .panels import band_scales, grid_png
    from .pseudo import shift_int
    vis_b = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    key = "euclid_flux_unmasked" if "euclid_flux_unmasked" in ds.st.names() else "euclid_flux"
    v_orig = np.asarray(ds.st.take(key, np.array([row])))[0, ..., vis_b]
    to_b = (lambda a: shift_int(a, -rc[0], -rc[1])) if rc is not None else (lambda a: a)
    dr = np.stack([to_b(a) for a in draws])
    blend = np.asarray(x["x_flux"][q], np.float32)
    n = blend.shape[0]
    centre = ((n - 1) / 2.0 - (rc[0] if rc is not None else 0), (n - 1) / 2.0 - (rc[1] if rc is not None else 0))
    sc = band_scales(blend, centre)
    vm = np.where(msk, 0.0, np.asarray(x["e_flux"][q, ..., 0]))
    rows = [("blend", blend, "img"), ("Euclid VIS", v_orig, "vis"), ("VIS masked", vm, "vis"),
            ("mask", msk.astype(float), "mask")]
    rows += [(f"pseudo-GT {k}", dr[k], "img") for k in range(min(4, len(dr)))]
    rows += [("mean draws", dr.mean(0), "img"), ("std draws", dr.std(0), "std"),
             ("blend - mean", blend - dr.mean(0), "resid")]
    vs = float(np.nanpercentile(np.abs(v_orig), 99.5) or 1.0)
    return grid_png(path, rows, title, sc, np.where(np.isfinite(sky) & (sky > 0), sky, 1.0), vis_scale=vs)


def frame_checks(cfg, meta, rows, arr, info, idx):
    # the stored images in the frame B's targets live in: rc_offset integer (to_k2_frame moves the blend's weights by
    # whole pixels only), the stored shift equal to the mode's (applied once: the light centroid of the mean draw of
    # bright centrals, i band, moves by the stored shift from the stamp centre, slope ~ 1, never ~ 2 or 0)
    out = {}
    if cfg["deblend"]["d2_centering"] == "rubin":
        rc = np.stack([meta["rc_offset_x_px"].to_numpy(float)[rows], meta["rc_offset_y_px"].to_numpy(float)[rows]], 1)
        out["rc_offset_integer"] = bool(np.all(np.abs(rc - np.round(rc)) < 1e-6))
    sh = np.asarray(arr["shift"])
    exp = subpixel_shift(cfg, meta, rows, info.get("subpixel", "none"), "d2")
    out["shift_matches_mode"] = bool(np.allclose(sh, exp, atol=1e-5))
    out["shift_abs_max_px"] = float(np.abs(sh).max()) if len(sh) else 0.0
    if "images" in arr and len(idx) >= 8:
        img = np.asarray(arr["images"][idx], np.float32).mean(1)[..., BAND_I]           # (m, n, n) decoder units
        n = img.shape[-1]
        c = (n - 1) / 2.0
        yy, xx = np.indices((n, n))
        ap = np.hypot(xx - c, yy - c) <= 4.0
        wgt = np.clip(np.where(ap, img, 0.0), 0, None)
        tot = wgt.sum((1, 2))
        ok = tot > 0
        cx = (wgt * xx).sum((1, 2)) / np.where(ok, tot, 1) - c
        cy = (wgt * yy).sum((1, 2)) / np.where(ok, tot, 1) - c
        s = sh[idx]
        if ok.sum() >= 8 and np.std(s[ok, 0]) > 0:
            out["centroid_vs_shift_slope_x"] = float(np.polyfit(s[ok, 0], cx[ok], 1)[0])
            out["centroid_vs_shift_slope_y"] = float(np.polyfit(s[ok, 1], cy[ok], 1)[0])
            out["centroid_minus_shift_rms_px"] = float(np.sqrt(np.mean((cx[ok] - s[ok, 0]) ** 2 +
                                                                     (cy[ok] - s[ok, 1]) ** 2) / 2))
    return out


# ----------------------------------------------------------------------------- generation
def generate(cfg, k1_dir, k2_dir, rvae_dir=None, option="K", N=16, splits=("train", "val"), seed=0, images="all",
             chunk=128, block=1024, map_steps=200, map_lr=0.05, map_chunk=512, shard=(0, 1), tag=None, max_n=None,
             time_budget_s=None, subpixel="none", log=print):
    # subpixel (2026-12-06, subpixel_check.py): "none", "rubin" or "frame": every K2 image translated by
    # subpixel_shift (fourier_shift) before it is stored or re-projected (Option R): the central where it lies in
    # the Rubin grid of its blend, not where K2 puts it. Stored in shift.npy.
    # images: "all" (every split), "val" (only the non-train splits: the light layout, B decodes its train targets
    # on the fly from the latents), "none". Returns {split: info}. Resumable: the same call continues.
    from ..ml.debvader_bridge import weights_fingerprint
    from ..ml.training import environment
    from . import data, train, tracking
    from .pseudo import to_k2_frame
    option = str(option).upper()
    if option not in ("K", "R"):
        raise ValueError(f"option {option!r}: K or R")
    if images not in ("all", "val", "none"):
        raise ValueError(f"images {images!r}: all, val or none")
    if subpixel not in SUBPIXEL_MODES:
        raise ValueError(f"subpixel {subpixel!r}: one of {SUBPIXEL_MODES}")
    if int(block) % int(chunk):
        raise ValueError(f"block ({block}) must be a multiple of chunk ({chunk})")
    t_start = time.time()
    d = int(cfg["deblend"]["latent_dim"])
    n_r, b_r, n_e = train.sizes(cfg)
    stats = data.load_norm_stats(cfg)
    sr = np.asarray(stats["rubin"]["scale"], np.float32)
    se = np.asarray(stats["euclid"]["scale"], np.float32)
    k1_dir, k2_dir = Path(k1_dir), Path(k2_dir)
    enc_k1 = train.load_k1_encoder(cfg, k1_dir, d)
    dec_k1 = train.load_decoder(k1_dir / "decoder_best.weights.h5", n_e, 1, d)
    dec_k2 = train.load_decoder(k2_dir / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    enc_rv = dec_rv = fitter = None
    if option == "R":
        if rvae_dir is None:
            raise ValueError("option R needs the Rubin VAE run")
        rvae_dir = Path(rvae_dir)
        enc_rv = train.load_rubin_encoder(cfg, rvae_dir, d)
        dec_rv = train.load_decoder(rvae_dir / "decoder_best.weights.h5", n_r, b_r, d, cfg)
        fitter = make_map_fitter(dec_rv, sr, map_steps, map_lr, map_chunk)
    dec_b = dec_k2 if option == "K" else dec_rv
    tag = tag or default_tag(option, N, seed, k1_dir, k2_dir, map_steps, subpixel)
    fp = dict(k1_encoder=weights_fingerprint(enc_k1), k1_decoder=weights_fingerprint(dec_k1),
              k2=weights_fingerprint(dec_k2))
    if option == "R":
        fp.update(rvae_encoder=weights_fingerprint(enc_rv), rvae_decoder=weights_fingerprint(dec_rv))
    settings = dict(option=option, N=int(N), seed=int(seed), latent_dim=d, block=int(block),
                    map_steps=int(map_steps) if option == "R" else None,
                    map_lr=float(map_lr) if option == "R" else None,
                    k1_run=str(k1_dir), k2_run=str(k2_dir), rvae_run=str(rvae_dir) if option == "R" else None,
                    fingerprints=fp, decoder="K2" if option == "K" else "Rubin VAE",
                    decoder_fingerprint=fp["k2"] if option == "K" else fp["rvae_decoder"],
                    config_fingerprint=cfg.fingerprint(["rubin", "euclid", "datasets", "deblend"]),
                    d2_selection=cfg["deblend"].get("d2_selection"), d2_centering=cfg["deblend"]["d2_centering"],
                    subpixel=subpixel)
    out = {}
    for sp in splits:
        st = data.Store(cfg.dataset_dir("d2"), None, shared=True)
        keep, _ = data.d2_keep(cfg, st.meta)
        rows_sp = np.asarray(data.d2_rows(st.meta, sp, cfg["deblend"]["d2_centering"], keep), np.int64)
        if max_n:
            rows_sp = rows_sp[:int(max_n)]
        k_, n_ = int(shard[0]), int(shard[1])
        nb_sp = -(-len(rows_sp) // int(block))
        b0, b1 = nb_sp * k_ // n_, nb_sp * (k_ + 1) // n_
        rows = rows_sp[b0 * int(block):min(b1 * int(block), len(rows_sp))]
        meta = st.meta
        pdir = root(cfg) / tag / sp / part_name(shard)
        with_img = images == "all" or (images == "val" and sp != "train")
        info = dict(settings, split=sp, shard=[k_ + 1, n_], n=int(len(rows)), n_split=int(len(rows_sp)),
                    images=bool(with_img), frame="K2 (centred on the Euclid target)",
                    units="decoder units (x rubin scale of norm_stats.json = physical flux)",
                    rubin_scale=[float(v) for v in sr], euclid_scale=[float(v) for v in se],
                    eps_rule="eps_k = default_rng([seed, d2_row, k]).standard_normal(latent_dim)",
                    tag=tag, complete=False, environment=environment())
        if not len(rows):
            # a shard with no block of this split (more shards than blocks): an empty, complete part
            pdir.mkdir(parents=True, exist_ok=True)
            info.update(complete=True, checks={}, gib=0.0)
            (pdir / "info.json").write_text(json.dumps(info, indent=1, default=str))
            out[sp] = info
            continue
        out[sp] = _generate_part(cfg, pdir, rows, meta, info, enc_k1, dec_k1, dec_k2, enc_rv, dec_rv, dec_b, fitter,
                                 sr, se, chunk, block, with_img, t_start, time_budget_s, log, to_k2_frame, tracking)
        if not out[sp].get("complete"):
            break
    return out


def _open_arrays(pdir, rows, info, n_r, b_r, nc, with_img):
    n, N, d = len(rows), info["N"], info["latent_dim"]
    nb = -(-n // info["block"])
    shapes = dict(latents=((n, N, d), np.float32), post=((n, 2, d), np.float32), cond=((n, nc), np.float32),
                  shift=((n, 2), np.float32),
                  extra=((n, N_EXTRA + b_r), np.float32), done=((nb,), bool))
    if with_img:
        shapes["images"] = ((n, N, n_r, n_r, b_r), np.float16)
    if info["option"] == "R":
        shapes["fit"] = ((n, N, 3), np.float32)
    fresh = not (pdir / "rows.npy").exists()
    if fresh:
        pdir.mkdir(parents=True, exist_ok=True)
        for k, (s, dt) in shapes.items():
            np.lib.format.open_memmap(pdir / f"{k}.npy", mode="w+", dtype=dt, shape=s).flush()
        np.save(pdir / "rows.npy", rows)
        (pdir / "info.json").write_text(json.dumps(info, indent=1, default=str))
    else:
        old = json.loads((pdir / "info.json").read_text())
        keys = ("option", "N", "seed", "latent_dim", "block", "map_steps", "map_lr", "fingerprints", "images",
                "subpixel")
        diff = {k: (old.get(k), info.get(k)) for k in keys if old.get(k) != info.get(k)}
        if diff or not np.array_equal(np.load(pdir / "rows.npy"), rows):
            raise RuntimeError(f"{pdir} exists with other settings or rows ({diff}): choose another tag")
    arr = {k: np.load(pdir / f"{k}.npy", mmap_mode="r+") for k in shapes}
    return arr, fresh


def _generate_part(cfg, pdir, rows, meta, info, enc_k1, dec_k1, dec_k2, enc_rv, dec_rv, dec_b, fitter, sr, se,
                   chunk, block, with_img, t_start, time_budget_s, log, to_k2_frame, tracking):
    from keras import ops

    from . import data
    n_r, b_r = int(cfg["rubin"]["stamp_px"]), len(cfg["rubin"]["bands"])
    nc = data.n_cond(cfg)
    N, d, seed, option = info["N"], info["latent_dim"], info["seed"], info["option"]
    arr, _ = _open_arrays(pdir, rows, info, n_r, b_r, nc, with_img)
    if arr["done"].all():
        log(f"pseudo-GT {pdir}: already complete")
        return json.loads((pdir / "info.json").read_text())
    ds = data.D2Batches(cfg, info["split"], int(chunk), False, indices=rows, fields=("blend", "euclid"))
    rc_all = np.stack([meta["rc_offset_x_px"].to_numpy(float), meta["rc_offset_y_px"].to_numpy(float)], 1) \
        if cfg["deblend"]["d2_centering"] == "rubin" else None
    g = lambda c: meta[c].to_numpy(float) if c in meta else np.full(len(meta), np.nan)  # noqa: E731
    snr_all, sep_all = g("snr_i"), g("partner_sep_arcsec")
    run = _wandb(f"pgt_{info['tag']}_{info['split']}_{pdir.name}",
                 {k: v for k, v in info.items() if k != "environment"})
    show = run is not None and tracking.images_enabled()
    bpb = int(block) // int(chunk)
    nb = len(arr["done"])
    t0, n_new, t_map = time.time(), 0, 0.0
    for b in range(nb):
        if arr["done"][b]:
            continue
        if time_budget_s and time.time() - t_start > float(time_budget_s):
            log(f"pseudo-GT {pdir}: time budget reached at block {b}/{nb}; the same command resumes")
            break
        for i in range(b * bpb, min((b + 1) * bpb, len(ds))):
            x, _ = ds[i]
            br = np.asarray(ds.rows(i), np.int64)
            B, j0 = len(br), i * int(chunk)
            J = slice(j0, j0 + B)
            mu, lv = enc_k1(ops.convert_to_tensor(x["e_in"]), training=False)
            mu, lv = _np(mu).astype(np.float32), _np(lv).astype(np.float32)
            eps = eps_of(seed, br, N, d)
            z = (mu[:, None] + np.exp(0.5 * lv)[:, None] * eps).reshape(B * N, d)
            c = np.asarray(x["x_psf"], np.float32) if "x_psf" in x else None
            c_rep = None if c is None else np.repeat(c, N, axis=0)
            y = decode(dec_k2, z, c_rep)                                        # decoder units, K2 frame
            sh = subpixel_shift(cfg, meta, br, info["subpixel"], "d2")
            if info["subpixel"] != "none":
                y = fourier_shift(y, np.repeat(sh[:, 0], N), np.repeat(sh[:, 1], N))
            arr["shift"][J] = sh
            w = np.asarray(x["x_w"], np.float32)
            if rc_all is not None:
                w = to_k2_frame(w, data.offset_features(rc_all[br], np.zeros(B, int), np.zeros(B, bool)))
            if option == "K":
                lat, img = z, y
            else:
                t1 = time.time()
                w_rep = np.repeat(w, N, axis=0)
                rng = np.random.default_rng([seed, int(br[0]), 999])
                y_phys = y * sr
                kw = {} if enc_rv.ivar_scale is None else dict(w=ops.convert_to_tensor(w_rep))
                x0 = ds.prep.rubin_w(y_phys, w_rep, rng, filled=True)[0]
                z0, _ = enc_rv(ops.convert_to_tensor(x0), cond=None if c_rep is None else ops.convert_to_tensor(c_rep),
                               training=False, **kw)
                lat = fitter(_np(z0), y_phys, w_rep, c_rep)
                img = decode(dec_rv, lat, c_rep)
                ok = w_rep > 0
                num, den = np.where(ok, img, 0).sum((1, 2, 3)), np.where(ok, y, 0).sum((1, 2, 3))
                fr = num / np.where(den != 0, den, np.nan)
                arr["fit"][J] = np.stack([chi2_valid(img * sr, y_phys, w_rep), fr,
                                          np.full(B * N, info["map_steps"], np.float32)], 1).reshape(B, N, 3)
                t_map += time.time() - t1
            arr["latents"][J] = lat.reshape(B, N, d)
            arr["post"][J] = np.stack([mu, lv], 1)
            if c is not None:
                arr["cond"][J] = c
            if with_img:
                v = img.reshape(B, N, n_r, n_r, b_r)
                if np.abs(v).max() > 6.0e4:
                    raise RuntimeError(f"pseudo-GT: |value| {np.abs(v).max():g} too large for float16")
                arr["images"][J] = v.astype(np.float16)
            # masked VIS fraction (K1's VIS model of the central from mu), sky sigma per band (decoder units)
            vis = np.maximum(decode(dec_k1, mu, None)[..., 0] * se[0], 0.0)
            msk = ~(np.asarray(x["e_w"])[..., 0] > 0)
            ff = (vis * msk).sum((1, 2)) / np.maximum(vis.sum((1, 2)), 1e-30)
            fpix = msk.mean((1, 2))
            fap = masked_ap_frac(msk, meta, br, cfg)
            wpos = np.where(w > 0, w, np.nan)
            with np.errstate(all="ignore"):
                ssky = 1.0 / np.sqrt(np.nanmedian(wpos.reshape(B, -1, b_r), axis=1)) / sr
            arr["extra"][J] = np.concatenate([ff[:, None], fpix[:, None], fap[:, None], ssky], 1).astype(np.float32)
            n_new += B
            if i == b * bpb and (run is not None or tracking.images_enabled()):
                q = _cell_pick(snr_all[br], sep_all[br], ff, b % 8)
                ttl = (f"{info['split']} row {br[q]}  S/N_i {snr_all[br[q]]:.0f}  sep {sep_all[br[q]]:.2f}\"  "
                       f"masked flux {ff[q]:.2f}  masked ap. pix {fap[q]:.2f}  shift {np.round(sh[q], 2)} px")
                if tracking.images_enabled():
                    p = gen_panel(pdir / "panels" / f"panel_{br[q]}.png", cfg, ds, x, q, int(br[q]),
                                  img.reshape(B, N, n_r, n_r, b_r)[q] * sr, msk[q], ssky[q] * sr,
                                  None if rc_all is None else rc_all[br[q]], ttl)
                    if show:
                        try:
                            run.log({"panels": tracking._import_wandb().Image(str(p), caption=ttl)})
                        except Exception as e:  # noqa: BLE001
                            log(f"[wandb] panel skipped ({e})")
        for k in arr:
            arr[k].flush()
        arr["done"][b] = True
        arr["done"].flush()
        el = time.time() - t0
        msg = dict(block=b + 1, of=nb, galaxies=int(n_new), seconds=round(el, 1),
                   galaxies_per_s=round(n_new / max(el, 1e-9), 2))
        if option == "R":
            msg["map_s_per_galaxy"] = round(t_map / max(n_new, 1), 3)
            ch = arr["fit"][b * int(block):(b + 1) * int(block), :, 0]
            msg["map_chi2_median"] = float(np.nanmedian(ch))
        log(f"pseudo-GT {pdir.name} {info['split']}: {msg}")
        if run is not None:
            try:
                run.log({f"pgt/{k}": v for k, v in msg.items()})
            except Exception:  # noqa: BLE001
                pass
    info = json.loads((pdir / "info.json").read_text())
    if arr["done"].all():
        info.update(finalise(cfg, pdir, rows, meta, arr, info, dec_b, log))
        (pdir / "info.json").write_text(json.dumps(info, indent=1, default=str))
        if run is not None:
            try:
                wandb = tracking._import_wandb()
                art = wandb.Artifact(f"pgt_{info['tag']}_{info['split']}_{pdir.name}", type="pseudo_gt_info")
                art.add_file(str(pdir / "info.json"))
                run.log_artifact(art)
            except Exception as e:  # noqa: BLE001
                log(f"[wandb] artifact skipped ({e})")
    if run is not None:
        try:
            run.finish()
        except Exception:  # noqa: BLE001
            pass
    return info


def finalise(cfg, pdir, rows, meta, arr, info, dec_b, log=print, n_check=None):
    # checks (re-decoding, eps rule, unique rows, no row in another split) and the manifest
    import pandas as pd
    N, d, seed = info["N"], info["latent_dim"], info["seed"]
    n = len(rows)
    rng = np.random.default_rng([int(seed), 7])
    idx = np.sort(rng.choice(n, min(n, max(8, int(n_check or np.ceil(0.01 * n)))), replace=False))
    chk = dict(n_checked=int(len(idx)))
    lat = np.asarray(arr["latents"][idx])
    cond = np.asarray(arr["cond"][idx]) if arr["cond"].shape[1] else None
    c_rep = None if cond is None else np.repeat(cond, N, axis=0)
    if "images" in arr:
        img = decode(dec_b, lat.reshape(-1, d), c_rep)
        if info["option"] == "K" and info.get("subpixel", "none") != "none":
            sh = np.repeat(np.asarray(arr["shift"][idx]), N, axis=0)
            img = fourier_shift(img, sh[:, 0], sh[:, 1])
        st = np.asarray(arr["images"][idx], np.float32).reshape(img.shape)
        sky = np.repeat(np.asarray(arr["extra"][idx, N_EXTRA:], np.float32), N, axis=0)[:, None, None, :]
        sky = np.where(np.isfinite(sky) & (sky > 0), sky, np.nanmedian(sky))
        r = np.abs(img - st) / (1e-3 * np.abs(img) + 1e-2 * sky)
        chk["redecode_max_ratio"] = float(np.nanmax(r))
        chk["redecode_ok"] = bool(np.nanmax(r) <= 1.0)
    if info["option"] == "K":
        post = np.asarray(arr["post"][idx])
        z = post[:, 0][:, None] + np.exp(0.5 * post[:, 1])[:, None] * eps_of(seed, rows[idx], N, d)
        chk["eps_rule_max_abs"] = float(np.abs(z - lat).max())
        chk["eps_rule_ok"] = bool(np.abs(z - lat).max() < 1e-4)
    else:
        ch = np.asarray(arr["fit"][..., 0])
        fr = np.asarray(arr["fit"][..., 1])
        chk["map_chi2_quantiles"] = {str(q): float(np.nanquantile(ch, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
        chk["map_flux_ratio_quantiles"] = {str(q): float(np.nanquantile(fr, q)) for q in (0.05, 0.5, 0.95)}
    chk.update(frame_checks(cfg, meta, rows, arr, info, idx))
    chk["rows_unique"] = bool(len(np.unique(rows)) == n)
    chk["rows_in_split"] = bool((meta["split"].to_numpy()[rows] == info["split"]).all())
    others = []
    for p in (pdir.parent.parent).glob("*/part_*/rows.npy"):
        if p.parent.parent.name != info["split"]:
            others.append(np.load(p))
    chk["rows_in_other_splits"] = int(np.isin(rows, np.concatenate(others)).sum()) if others else 0
    ok = chk["rows_unique"] and chk["rows_in_split"] and chk["rows_in_other_splits"] == 0 and \
        chk.get("redecode_ok", True) and chk.get("eps_rule_ok", True) and chk.get("rc_offset_integer", True) and \
        chk.get("shift_matches_mode", True)
    if not ok:
        raise RuntimeError(f"pseudo-GT {pdir}: checks failed {chk}")
    man = pd.DataFrame({"d2_row": rows})
    for c in MANIFEST_COLUMNS:
        if c in meta:
            man[c] = meta[c].to_numpy()[rows]
    if "partner_vis_mag" in man and "euclid_vis_mag" in man:
        man["partner_flux_ratio_vis"] = 10 ** (-0.4 * (man["partner_vis_mag"].astype(float) -
                                                      man["euclid_vis_mag"].astype(float)))
    ex = np.asarray(arr["extra"])
    man["masked_vis_flux_frac"], man["masked_vis_pix_frac"] = ex[:, 0], ex[:, 1]
    man["masked_vis_pix_frac_ap"] = ex[:, 2]
    sh = np.asarray(arr["shift"])
    man["shift_x_px"], man["shift_y_px"] = sh[:, 0], sh[:, 1]
    for j, bnd in enumerate(cfg["rubin"]["bands"]):
        man[f"sky_sigma_{bnd}"] = ex[:, N_EXTRA + j]
    man["n_draws"] = int(N)
    man["draw_seeds"] = f"default_rng([{int(seed)}, d2_row, k]), k = 0..{int(N) - 1}"
    man["part"] = pdir.name
    man["index_in_part"] = np.arange(n)
    man["seed"] = int(seed)
    man["d2_store"] = str(cfg.dataset_dir("d2"))
    man["euclid_masked_key"] = "euclid_flux (masked central E_c), euclid_fill, euclid_mask"
    man["euclid_original_key"] = "euclid_flux_unmasked"
    man["rubin_blend_key"] = "rubin_flux_rc" if cfg["deblend"]["d2_centering"] == "rubin" else "rubin_flux"
    man.to_parquet(pdir / "manifest.parquet", index=False)
    gib = sum(p.stat().st_size for p in pdir.glob("*.npy")) / 2 ** 30
    log(f"pseudo-GT {pdir}: complete, {n} galaxies, {gib:.2f} GiB, checks {chk}")
    return dict(complete=True, checks=chk, gib=round(gib, 3), finished=time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- reading (training of B)
class PseudoGT:
    # One split of a pseudo-GT tag, every part: take(rows, ks) -> latents z_k (B, d), the K1 posterior (B, 2, d) and,
    # when stored, images (B, side, side, bands) float32 decoder units, K2 frame, not augmented.
    def __init__(self, cfg, tag, split, images=True):
        d = root(cfg) / tag / split
        parts = sorted(d.glob("part_*"))
        if not parts:
            raise RuntimeError(f"no pseudo-GT {d}: run scripts/inspect/pseudo_gt.py first")
        self.parts, rows, fr_ap = [], [], []
        infos = [json.loads((p / "info.json").read_text()) for p in parts]
        nparts = {i["shard"][1] for i in infos}
        if len(nparts) != 1 or len(parts) != nparts.pop():
            raise RuntimeError(f"pseudo-GT {d}: incomplete set of parts {[p.name for p in parts]}")
        for p, info in zip(parts, infos):
            if not info.get("complete"):
                raise RuntimeError(f"pseudo-GT {p} is not complete: finish the generation first")
            if not info.get("n"):
                continue                              # an empty shard
            a = dict(latents=np.load(p / "latents.npy", mmap_mode="r"), post=np.load(p / "post.npy", mmap_mode="r"))
            ex = np.load(p / "extra.npy", mmap_mode="r")
            b_r = len(info.get("rubin_scale") or [])
            # masked VIS pixel fraction in the aperture (absent from the parts written before 2026-12-06 evening)
            fr_ap.append(np.asarray(ex[:, 2], np.float32) if ex.shape[1] == N_EXTRA + b_r else
                         np.full(len(ex), np.nan, np.float32))
            if images and info.get("images"):
                a["images"] = np.load(p / "images.npy", mmap_mode="r")
            self.parts.append(a)
            rows.append(np.load(p / "rows.npy"))
        ref = {k: infos[0].get(k) for k in ("option", "N", "seed", "decoder_fingerprint", "tag")}
        for info in infos[1:]:
            if any(info.get(k) != v for k, v in ref.items()):
                raise RuntimeError(f"pseudo-GT {d}: parts made with other settings")
        if not rows:
            raise RuntimeError(f"pseudo-GT {d}: no galaxy")
        first = next(i for i in infos if i.get("n"))
        self.info = dict(first, n=int(sum(len(r) for r in rows)), parts=len(parts))
        self.N, self.option = int(ref["N"]), ref["option"]
        self.has_images = all("images" in a for a in self.parts)
        part = np.concatenate([np.full(len(r), j) for j, r in enumerate(rows)])
        local = np.concatenate([np.arange(len(r)) for r in rows])
        allr = np.concatenate(rows)
        o = np.argsort(allr)
        self.sorted, self.part, self.local = allr[o], part[o], local[o]
        self.frac_ap = np.concatenate(fr_ap)[o]
        if len(np.unique(allr)) != len(allr):
            raise RuntimeError(f"pseudo-GT {d}: a row appears twice")

    @property
    def rows(self):
        return self.sorted

    def eligible(self, max_frac_ap=None):
        # rows usable for training / validation: masked VIS pixel fraction in the aperture <= max_frac_ap (None: all;
        # NaN, i.e. not measured, counts as eligible)
        if max_frac_ap is None:
            return self.sorted
        return self.sorted[~(self.frac_ap > float(max_frac_ap))]

    def check(self, dec):
        from ..ml.debvader_bridge import weights_fingerprint
        fp = weights_fingerprint(dec)
        if fp != self.info["decoder_fingerprint"]:
            raise RuntimeError(f"pseudo-GT {self.info['tag']} was made for decoder {self.info['decoder_fingerprint']}"
                               f" ({self.info['decoder']}), not {fp}")

    def locate(self, rows):
        rows = np.asarray(rows, np.int64)
        i = np.searchsorted(self.sorted, rows)
        if np.any(i >= len(self.sorted)) or np.any(self.sorted[np.minimum(i, len(self.sorted) - 1)] != rows):
            raise KeyError("D2 rows without a pseudo-GT")
        return self.part[i], self.local[i]

    def take(self, rows, ks, images=True):
        pj, lj = self.locate(rows)
        ks = np.asarray(ks, int)
        B = len(lj)
        a0 = self.parts[0]
        out = dict(z=np.empty((B,) + a0["latents"].shape[2:], np.float32),
                   post=np.empty((B,) + a0["post"].shape[1:], np.float32))
        img = images and self.has_images
        if img:
            out["img"] = np.empty((B,) + a0["images"].shape[2:], np.float32)
        for j in np.unique(pj):
            s = np.flatnonzero(pj == j)
            s = s[np.argsort(lj[s])]                  # sorted reads of the memory maps
            a = self.parts[j]
            out["z"][s] = a["latents"][lj[s], ks[s]]
            out["post"][s] = a["post"][lj[s]]
            if img:
                out["img"][s] = a["images"][lj[s], ks[s]]
        return out


def val_draw(seed, rows, N):
    # the fixed draw k of every validation row (the same at every epoch)
    return np.array([np.random.default_rng([int(seed), int(r), 31]).integers(N) for r in rows], int)
