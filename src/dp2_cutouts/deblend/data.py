# data.py
# Anna Preto
# AstroDeep Project
# Streaming batches of D1 and D2 (memory-mapped stores of the pairs package, rows read per batch, never the whole
# split), as keras PyDatasets (backend agnostic).
#
# What each image carries:
#   *_in    network input: arcsinh(2.5 f / s_b) per band (s_b: norm_stats.json, D1 train split), pixels that
#           are not observations of the target replaced by a noise draw at their own ivar before normalisation;
#           the Euclid input has a second channel = validity (1 observed target pixel, 0 otherwise): the encoder is
#           mask-aware, so a masked neighbour is never mistaken for sky;
#   *_flux  observed flux in the dataset units (Rubin nJy, Euclid as delivered: MER microJy per pixel);
#   *_w     likelihood weight = ivar on pixels that are observations of the target, 0 elsewhere;
#   r_psf / x_psf  (deblend.psf_condition) the Rubin PSF of the example, 18 standardised scalars: sigma, e1, e2 of
#           the catalogue PSF moments in every band (D1: the object's; D2: those of the Rubin object of the group,
#           the centre of the stamp), e1 / e2 transformed with the image by the augmentation;
#   validation only: fixed draws per example (val_noise; see fixed_draws).
# Not observations of the target: Rubin pixels flagged by the MMU mask (NO_DATA, SATURATED, CR, INTERPOLATED,
# DETECTION_EDGE) or with ivar <= 0; Euclid pixels flagged by the MMU mask, with ivar <= 0, or belonging to another
# source (euclid_fill: D2 always, D1 when built with dataset1.euclid_neighbour_mask). The Rubin pixels that the
# stamp pipeline filled with sky are real sky pixels of the same region and count as observations.
#
# D2 input centring (deblend.d2_centering):
#   rubin   (default) the Rubin blend stamp centred on the Rubin object of the group (rubin_*_rc), i.e. what a
#           Rubin-only user has; the target is the Euclid member of the group nearest to that centre, one example
#           per group, so that one input never has two targets;
#   euclid  the stamp centred on the Euclid target (rubin_*): the centring then carries Euclid information that is
#           not available at inference (kept for diagnostics only).
# Augmentation (train only): the same rotation by k x 90 degrees and flip on every image of an example. Optional
# masking augmentation of D1 Euclid inputs with real D2 neighbour masks (deblend.k1.mask_augment_prob).
# Reading (deblend.data): from the compact copies of deblend/compact.py when deblend.data.compact is on (flux and
# weight per side, VIS only; identical batches), the training rows of the datasets listed in deblend.data.in_memory
# copied into memory when they fit.

import json
import os
import time

import keras
import numpy as np
import pandas as pd

from ..ml.data import aug_images, aug_mask2d
from ..pairs.store import Store
from .compact import euclid_fw, noise_fill, open_scene, open_sides, position_key, rubin_fw  # noqa: F401 (noise_fill: callers)


def asinh_norm(f, s):
    # arcsinh(2.5 f / s_b), no tanh (2026-11-28): the same function as layers.normalise_input.
    return np.arcsinh(2.5 * f / s).astype(np.float32)


def compute_norm_stats(cfg, max_examples=20000, seed=0):
    # Per-band scales s_b on the D1 train split, DebVAder's definition (mean over stamps of the maximum in the
    # central 21 x 21 pixels; 41 x 41 Euclid pixels for the same sky area), and the median sky sigma per band.
    st = Store(cfg.dataset_dir("d1"))
    rows = np.flatnonzero((st.meta["split"] == "train").to_numpy())
    if len(rows) > max_examples:
        rows = np.sort(np.random.default_rng(seed).choice(rows, max_examples, replace=False))
    e_bands = list(cfg["euclid"]["bands"])
    vis = e_bands.index(cfg["deblend"]["euclid_band"])
    out = {}
    for side, key, h, ch in (("rubin", "rubin", 10, None), ("euclid", "euclid", 20, vis)):
        mx, sky = [], []
        for s in range(0, len(rows), 1024):
            r = rows[s:s + 1024]
            f = st.take(f"{key}_flux", r)
            iv = st.take(f"{key}_ivar", r)
            m = st.take(f"{key}_mask", r)
            if ch is not None:
                f, iv, m = f[..., ch:ch + 1], iv[..., ch:ch + 1], m[..., ch:ch + 1]
            n = f.shape[1]
            c = n // 2
            h = min(h, c)
            mx.append(f[:, c - h:c + h + 1, c - h:c + h + 1].reshape(len(r), -1, f.shape[-1]).max(axis=1))
            ok = ~m & (iv > 0) & np.isfinite(iv)
            sig = np.where(ok, 1.0 / np.sqrt(np.where(ok, iv, 1.0)), np.nan)
            sky.append(np.nanmedian(sig.reshape(len(r), -1, f.shape[-1]), axis=1))
        out[side] = dict(scale=np.nanmean(np.concatenate(mx), axis=0).astype(float).tolist(),
                         sky_sigma=np.nanmedian(np.concatenate(sky), axis=0).astype(float).tolist())
    out["n_examples"] = int(len(rows))
    out["rubin_bands"] = list(cfg["rubin"]["bands"])
    out["euclid_band"] = cfg["deblend"]["euclid_band"]
    out["definition"] = "scale: mean of per-stamp max in the central 21x21 (Rubin) / 41x41 (Euclid) px, D1 train"
    return out


def deblend_dir(cfg):
    return cfg.root / "deblend"


# ----------------------------------------------------------------------------- PSF conditioning (2026-11-28)
PSF_QUANTITIES = ("sigma", "e1", "e2")


def psf_enabled(cfg):
    return bool(cfg["deblend"].get("psf_condition", False))


def psf_columns(cfg):
    # The 18 metadata columns, band by band: psf_sigma_<b> (arcsec), psf_e1_<b>, psf_e2_<b> (distortions of the
    # catalogue PSF moments, stages/catalog_table.py). Already in the D1 and D2 metadata: nothing is recomputed.
    return [f"psf_{q}_{b}" for b in cfg["rubin"]["bands"] for q in PSF_QUANTITIES]


def n_cond(cfg):
    return len(psf_columns(cfg)) if psf_enabled(cfg) else 0


def _write_json_atomic(path, obj):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def load_psf_stats(cfg):
    # Standardisation of the PSF scalars, from the D1 train split (deblend/psf_stats.json, written on first use: the
    # same numbers for every stage and seed). sigma: mean and standard deviation; e1, e2: mean 0 and their rms (the
    # augmentation by quarter turns and flips makes their distribution symmetric about 0, so a non-zero train mean
    # would not describe what the networks see).
    p = deblend_dir(cfg) / "psf_stats.json"
    cols = psf_columns(cfg)
    if p.exists():
        s = json.loads(p.read_text())
        if s.get("columns") == cols:
            return s
    import pyarrow.parquet as pq
    path = cfg.dataset_dir("d1") / "meta.parquet"
    missing = [c for c in cols if c not in set(pq.read_schema(path).names)]
    if missing:
        raise RuntimeError(f"deblend.psf_condition: D1 metadata has no {missing}")
    m = pd.read_parquet(path, columns=["split"] + cols)
    sub = m.loc[m["split"] == "train", cols].astype(float)
    mean, std = [], []
    for c in cols:
        v = sub[c].to_numpy()
        v = v[np.isfinite(v)]
        if c.startswith("psf_sigma_"):
            mu, sd = float(v.mean()), float(v.std())
        else:
            mu, sd = 0.0, float(np.sqrt(np.mean(v ** 2)))
        mean.append(mu)
        std.append(sd if sd > 0 else 1.0)
    s = dict(columns=cols, mean=mean, std=std, nan_fraction=sub.isna().mean().round(6).tolist(),
             n_train=int(len(sub)), definition="D1 train; sigma: mean / std; e1, e2: 0 / rms (augmentation symmetry)")
    p.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(p, s)
    return s


def psf_raw(meta, cfg):
    # (n rows, bands, 3) float32 array of the PSF scalars of every metadata row.
    cols = psf_columns(cfg)
    missing = [c for c in cols if c not in meta.columns]
    if missing:
        raise RuntimeError(f"deblend.psf_condition: the metadata has no {missing} (read them: train_columns)")
    return meta[cols].to_numpy(np.float32).reshape(len(meta), len(cfg["rubin"]["bands"]), len(PSF_QUANTITIES))


def psf_features(raw, ks, flips, stats):
    # raw (B, bands, 3) -> (B, 3 bands) standardised, e1 / e2 transformed like the images: a quarter turn swaps the
    # axes (e1 -> -e1, e2 -> -e2), a flip of the columns reverses the cross moment (e2 -> -e2) (ml/data.py
    # aug_ellipticity, applied in the original units, before the standardisation). Missing values -> 0 (the mean).
    raw = np.asarray(raw, np.float32)
    s = np.where(np.asarray(ks) % 2 == 1, -1.0, 1.0).astype(np.float32)[:, None]
    f = np.where(np.asarray(flips, bool), -1.0, 1.0).astype(np.float32)[:, None]
    v = np.stack([raw[..., 0], raw[..., 1] * s, raw[..., 2] * s * f], -1).reshape(len(raw), -1)
    v = (v - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32)
    return np.where(np.isfinite(v), v, 0.0).astype(np.float32)


# ----------------------------------------------------------------------------- Rubin / VIS frame offset (2026-11-30)
# The Rubin and VIS stamps of one example are not centred on the same sky position (c1_vis_probe.py, 2026-11-30):
# the Rubin stamp on the integer pixel nearest to the Rubin catalogue position (D1) or to the Euclid target
# (D2, then moved by rc_offset to the Rubin object), the VIS stamp on the Euclid catalogue position, which MMU puts
# between the four central pixels of its 160 px cutouts, so that the 119 px crop is centred half a VIS pixel away
# (euclid_subpixel_dx = dy = -0.5 on every D1 and D2 row). C1's single latent then has to place the galaxy in two
# frames (its VIS centroid error followed 40 % of the Rubin - VIS difference). The offset of the VIS stamp centre
# from the Rubin stamp centre is known from the catalogues and the cutting conventions alone (never from a measured
# centroid), x along the columns (west), y along the rows (north), in VIS pixels:
#   D1: (astrometric_west + 0.2 rubin_subpixel_dx - 0.1 euclid_subpixel_dx) / 0.1, the same in y with north;
#   D2: (0.2 (rubin_subpixel_dx - rc_offset_x_px) - 0.1 euclid_subpixel_dx) / 0.1 (Rubin-centred input; the
#       sub-pixel is measured from the Euclid target, so no astrometric term), rc_offset 0 with d2_centering euclid.
# Clipped to +-OFFSET_CLIP_PX (D1 astrometric offsets reach 4" on a few pairs; 1-99 %: +-0.32"). Turned with the
# images by the D4 augmentation (both stamps have odd sizes: the rotation is about the exact centre, the offset is a
# displacement, ml/data.py aug_shift). Used by C1 when deblend.c1.frame_offset (fusion input and VIS decoder
# condition); every other stage ignores it.
OFFSET_COLUMNS = dict(d1=("astrometric_west_arcsec", "astrometric_north_arcsec", "rubin_subpixel_dx",
                          "rubin_subpixel_dy", "euclid_subpixel_dx", "euclid_subpixel_dy"),
                      d2=("rubin_subpixel_dx", "rubin_subpixel_dy", "rc_offset_x_px", "rc_offset_y_px",
                          "euclid_subpixel_dx", "euclid_subpixel_dy"))
OFFSET_CLIP_PX = 5.0


def frame_offset_enabled(cfg):
    return bool((cfg["deblend"].get("c1") or {}).get("frame_offset", False))


def has_offset_columns(meta, which):
    return all(c in meta.columns for c in OFFSET_COLUMNS[which])


def frame_offset_raw(meta, cfg, which="d1", centering="rubin"):
    # (N, 2) float32: the VIS stamp centre relative to the Rubin stamp centre, VIS pixels (x column, y row).
    from ..pairs.common import RUBIN_SCALE
    rs, vs = float(RUBIN_SCALE), float(cfg["euclid"]["pixel_scale"])

    def g(c):
        return meta[c].to_numpy(np.float64)
    if which == "d1":
        ox = g("astrometric_west_arcsec") + rs * g("rubin_subpixel_dx") - vs * g("euclid_subpixel_dx")
        oy = g("astrometric_north_arcsec") + rs * g("rubin_subpixel_dy") - vs * g("euclid_subpixel_dy")
    elif which == "d2":
        rx, ry = (g("rc_offset_x_px"), g("rc_offset_y_px")) if centering == "rubin" else (0.0, 0.0)
        ox = rs * (g("rubin_subpixel_dx") - rx) - vs * g("euclid_subpixel_dx")
        oy = rs * (g("rubin_subpixel_dy") - ry) - vs * g("euclid_subpixel_dy")
    else:
        raise ValueError(f"frame offset of {which!r}: d1 or d2")
    off = np.stack([ox, oy], -1) / vs
    off = np.where(np.isfinite(off), off, 0.0)
    return np.clip(off, -OFFSET_CLIP_PX, OFFSET_CLIP_PX).astype(np.float32)


def offset_features(raw, ks, flips):
    # raw (B, 2) displacements (x column, y row) -> the same under the augmentation of each example (aug_shift,
    # vectorised: a quarter turn sends (dx, dy) to (dy, -dx), the flip of the columns dx to -dx).
    raw = np.asarray(raw, np.float32)
    k = np.asarray(ks, int) % 4
    dx, dy = raw[:, 0], raw[:, 1]
    x = np.select([k == 0, k == 1, k == 2, k == 3], [dx, dy, -dx, -dy])
    y = np.select([k == 0, k == 1, k == 2, k == 3], [dy, -dx, -dy, dx])
    x = np.where(np.asarray(flips, bool), -x, x)
    return np.stack([x, y], -1).astype(np.float32)


# ----------------------------------------------------------------------------- inverse-variance input (2026-11-29)
def load_ivar_stats(cfg, n_rows=20000, seed=0):
    # Per-band scale of the Rubin inverse variances given to an encoder (deblend.rubin_vae.ivar_input): the median
    # of the positive likelihood weights r_w (ivar on the observed pixels of the target) over n_rows random D1 train
    # rows, read by the D1 loader without augmentation (the medians do not depend on it). Written once to
    # deblend/ivar_stats.json; every run reads that file (and records the values in its run.json).
    p = deblend_dir(cfg) / "ivar_stats.json"
    if p.exists():
        return json.loads(p.read_text())
    st = Store(cfg.dataset_dir("d1"), list(train_columns(cfg, "d1")), shared=True)
    keep, _ = d1_keep(cfg, st.meta)
    rows = np.flatnonzero((st.meta["split"] == "train").to_numpy() & np.asarray(keep, bool))
    rows = np.sort(np.random.default_rng(seed).choice(rows, min(int(n_rows), len(rows)), replace=False))
    ds = D1Batches(cfg, "train", 512, False, indices=rows, fields=("rubin",), meta_columns=list(st.meta.columns))
    vals = [[] for _ in cfg["rubin"]["bands"]]
    for i in range(len(ds)):
        w = np.asarray(ds[i][0]["r_w"])
        for b in range(w.shape[-1]):
            v = w[..., b]
            vals[b].append(v[v > 0].astype(np.float64))
    scale = [float(np.median(np.concatenate(v))) for v in vals]
    s = dict(bands=list(cfg["rubin"]["bands"]), scale=scale, n_rows=int(len(rows)),
             definition="median of the positive likelihood weights r_w (ivar of the observed target pixels), D1 train")
    p.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(p, s)
    return s


# ----------------------------------------------------------------------------- fixed validation draws (2026-11-28)
VAL_NOISE_SEED = 20261128


def fixed_draws(rows, spec, salt):
    # Draws that depend only on the dataset row (and on the dataset, salt): the same for every validation of every
    # checkpoint, whatever the batch composition. spec {key: (kind, shape)}, kind normal or uniform.
    out = {k: np.empty((len(rows),) + tuple(shape), np.float32) for k, (_, shape) in spec.items()}
    for i, r in enumerate(rows):
        g = np.random.default_rng([VAL_NOISE_SEED, int(salt), int(r)])
        for k in sorted(spec):
            kind, shape = spec[k]
            out[k][i] = g.standard_normal(shape) if kind == "normal" else g.random(shape)
    return out


def load_norm_stats(cfg):
    p = deblend_dir(cfg) / "norm_stats.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `dp2-ml <cfg> deblend-stats` first")
    return json.loads(p.read_text())


class Norm:
    def __init__(self, stats):
        self.r_scale = np.asarray(stats["rubin"]["scale"], np.float32)
        self.e_scale = np.asarray(stats["euclid"]["scale"], np.float32)
        for name, s in (("rubin", self.r_scale), ("euclid", self.e_scale)):
            if not np.all(np.isfinite(s) & (s > 0)):
                raise ValueError(f"invalid {name} normalisation scale {s}")


def d2_rows(meta, split, centering, keep=None):
    # Rows of D2 used for a split; with Rubin centring, one target per group: the Euclid member nearest to the
    # centre of the Rubin stamp (smallest |rc_offset|; ties by euclid_object_id). keep: boolean array over meta (the
    # selection of d2_keep), applied after the choice of the target, so that a group whose nearest member fails is
    # dropped rather than given its farther member as target.
    sel = meta[meta["split"] == split]
    if centering == "euclid":
        rows = np.sort(sel.index.to_numpy())
    elif centering == "rubin":
        d = np.hypot(sel["rc_offset_x_px"].astype(float), sel["rc_offset_y_px"].astype(float))
        order = sel.assign(_d=d.to_numpy()).sort_values(["group_id", "_d", "euclid_object_id"])
        rows = np.sort(order.groupby("group_id", sort=False).head(1).index.to_numpy())
    else:
        raise ValueError(f"deblend.d2_centering must be rubin or euclid, not {centering!r}")
    return rows if keep is None else rows[np.asarray(keep, bool)[rows]]


def d1_vis_mag_limit(cfg, quantile):
    # VIS magnitude below which a fraction `quantile` of the D1 train galaxies lie (D1 is selected on Rubin S/N).
    m = pd.read_parquet(cfg.dataset_dir("d1") / "meta.parquet", columns=["split", "euclid_vis_mag"])
    v = m.loc[m["split"] == "train", "euclid_vis_mag"].to_numpy(float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        raise RuntimeError("no finite euclid_vis_mag in the D1 train split")
    return float(np.quantile(v, float(quantile)))


def d2_keep(cfg, meta):
    # Selection of the D2 targets used for training and evaluation (deblend.d2_selection; absent or null: all).
    # D2 itself is not changed. Returns (boolean array over meta, description).
    sel = cfg["deblend"].get("d2_selection")
    keep = np.ones(len(meta), bool)
    info = {}
    if not sel:
        return keep, info
    ba = sel.get("before_after")
    if ba:
        # The target measured on VIS before and after the neighbours are masked: the masking must leave it
        # unchanged (a failed measurement, NaN, fails).
        for col, key in (("sep_delta_e", "max_delta_e"), ("sep_centroid_shift_arcsec", "max_centroid_shift_arcsec"),
                         ("sep_rel_size_change", "max_rel_size_change"),
                         ("sep_rel_flux_change", "max_rel_flux_change")):
            if ba.get(key) is not None:
                ok = meta[col].to_numpy(float) < float(ba[key])
                info[f"pass_{key}"] = float(ok.mean())
                keep &= ok
    lim = sel.get("vis_mag_max")
    if lim is not None:
        if lim == "auto":
            lim = d1_vis_mag_limit(cfg, sel.get("vis_mag_quantile", 0.95))
        ok = meta["euclid_vis_mag"].to_numpy(float) <= float(lim)
        info.update(vis_mag_max=float(lim), pass_vis_mag=float(ok.mean()))
        keep &= ok
    if sel.get("euclid_cut1"):
        # D1's cut 1 (Euclid object neither point-like nor spurious), from d2/euclid_flags.parquet (dp2-ml d2-flags).
        from ..pairs import euclid_flags
        ok = euclid_flags.cut1_for(cfg, meta["euclid_object_id"])
        info["pass_euclid_cut1"] = float(ok.mean())
        keep &= ok
    if sel.get("max_lost_flux_frac") is not None:
        # Target VIS light hidden by the neighbour masks (pairs/mask_loss.py, dp2-ml mask-loss d2): a target losing
        # more than max_lost_flux_frac, by more than lost_sigma uncertainties, is left out. Targets not measured
        # (outside the rows mask-loss d2 was run on) are kept.
        from ..pairs import mask_loss
        t = mask_loss.read(cfg, "d2").set_index("euclid_object_id")
        ids = meta["euclid_object_id"].astype("int64").to_numpy()
        frac = t["lost_flux_frac"].reindex(ids).to_numpy(float)
        sig = t["lost_flux_sigma"].reindex(ids).to_numpy(float)
        ok = mask_loss.cut_pass(frac, sig, sel["max_lost_flux_frac"], sel.get("lost_sigma", 3.0))
        info["pass_lost_flux"] = float(ok[keep].mean()) if keep.any() else 1.0
        keep &= ok
    info["kept"] = float(keep.mean())
    return keep, info


def d1_keep(cfg, meta):
    # Selection of the D1 pairs used for training and evaluation (deblend.d1_selection; absent or null: all), on
    # the Rubin light the neighbour masks hide (pairs/mask_loss.py, dp2-ml mask-loss d1). D1 itself is not changed.
    # Returns (boolean array over meta, description).
    sel = cfg["deblend"].get("d1_selection") or {}
    keep = np.ones(len(meta), bool)
    if sel.get("max_lost_flux_frac") is None:
        return keep, {}
    from ..pairs import mask_loss
    t = mask_loss.read(cfg, "d1")
    if len(t) != len(meta) or not (t["object_id"].to_numpy() == meta["object_id"].astype("int64").to_numpy()).all():
        raise RuntimeError("d1/mask_loss.parquet does not match D1's rows: run dp2-ml mask-loss d1 again")
    keep = mask_loss.cut_pass(t["lost_flux_frac"], t["lost_flux_sigma"], sel["max_lost_flux_frac"],
                              sel.get("lost_sigma", 3.0))
    return keep, dict(max_lost_flux_frac=float(sel["max_lost_flux_frac"]), lost_sigma=float(sel.get("lost_sigma", 3.0)),
                      kept=float(keep.mean()))


class Batches(keras.utils.PyDataset):
    # Common machinery: row order, epoch shuffling, augmentation draw.
    # block (deblend.train.read_block): training batches are made of blocks of `block` consecutive rows of the
    # store, the blocks shuffled. Rows drawn one by one meant hundreds of scattered reads per batch in arrays of
    # ~1 TB on Lustre (the pilot of 2026-11-26 ran at 5-9 s per step, the GPU waiting); consecutive rows are read
    # in one go. A batch of 128 in blocks of 16 still mixes 8 places of the store (patches).
    # key: position of every dataset row in the compact copy (compact.position_key): training rows are then ordered
    # by position, so that a block is one contiguous run of an already shuffled copy. block "auto": batch_size / 4
    # (a batch mixes 4 runs; with the compact copy only, consecutive rows of the original arrays are one patch).
    def __init__(self, rows, batch_size, train, seed, block=1, key=None, **kw):
        super().__init__(**kw)
        rows = np.asarray(rows, np.int64)
        if not train:
            self.rows_all = rows
        elif key is not None:
            self.rows_all = rows[np.argsort(key[rows], kind="stable")]
        else:
            self.rows_all = np.sort(rows)
        self.batch_size = int(batch_size)
        if block == "auto":
            block = max(self.batch_size // 4, 1) if key is not None else 16
        self.block = max(int(block or 1), 1)
        self.train = bool(train)
        self.seed = int(seed)
        self.epoch = 0
        self.timers = None                  # {phase: seconds} when profiling (deblend-bench, one thread)
        self._order()

    def tick(self, name, t0):
        # Adds the time since t0 to phase `name` when profiling; returns now.
        t = time.perf_counter()
        if self.timers is not None:
            self.timers[name] = self.timers.get(name, 0.0) + t - t0
        return t

    def _order(self):
        if not self.train:
            self.order = self.rows_all
            return
        rng = np.random.default_rng([self.seed, self.epoch])
        if self.block == 1:
            self.order = rng.permutation(self.rows_all)
            return
        n, k = len(self.rows_all), self.block
        idx = (rng.permutation(-(-n // k))[:, None] * k + np.arange(k)).ravel()
        self.order = self.rows_all[idx[idx < n]]

    def __len__(self):
        n = len(self.rows_all) // self.batch_size if self.train else -(-len(self.rows_all) // self.batch_size)
        return max(n, 1)

    def on_epoch_end(self):
        self.epoch += 1
        self._order()

    def rows(self, i):
        return self.order[i * self.batch_size:(i + 1) * self.batch_size]

    def rng(self, i):
        return np.random.default_rng([self.seed, self.epoch, int(i)])

    def augment(self, rng, n):
        if not self.train or not getattr(self, "aug", True):
            return np.zeros(n, int), np.zeros(n, bool)
        return rng.integers(0, 4, n), rng.integers(0, 2, n).astype(bool)


def _apply_aug(a, ks, flips, two_d=False):
    # The same rotation / flip on every image of an example; applied per group of examples sharing it (8 groups at
    # most, square stamps) instead of example by example.
    f = aug_mask2d if two_d else aug_images
    a = np.asarray(a)
    out = np.empty_like(a)
    ks, flips = np.asarray(ks, int), np.asarray(flips, bool)
    for k in np.unique(ks):
        for fl in (False, True):
            sel = np.flatnonzero((ks == k) & (flips == fl))
            if len(sel):
                out[sel] = f(a[sel], int(k), bool(fl))
    return out


class Prepare:
    # Turns stored arrays into network inputs, fluxes and likelihood weights.
    def __init__(self, cfg, stats):
        self.norm = Norm(stats)
        e_bands = list(cfg["euclid"]["bands"])
        self.vis = e_bands.index(cfg["deblend"]["euclid_band"])
        # deblend.data.normalise_on: cpu (here, default) or gpu (in the encoders, layers.normalise_input).
        where = str((cfg["deblend"].get("data") or {}).get("normalise_on", "cpu"))
        if where not in ("cpu", "gpu"):
            raise ValueError(f"deblend.data.normalise_on must be cpu or gpu, not {where!r}")
        self.on_gpu = where == "gpu"
        from . import layers as _layers
        _layers.INPUT_NORM.clear()
        if self.on_gpu:
            _layers.INPUT_NORM.update(rubin=self.norm.r_scale, euclid=self.norm.e_scale)

    def _norm(self, f, scale):
        return f.astype(np.float32) if self.on_gpu else asinh_norm(f, scale)

    # Everything derives from (flux, w), w = likelihood weight (compact.py): the stored arrays and the compact copies
    # give the same batches.
    # filled: the pixels of weight 0 already hold a sky-noise draw (compact copies): the input is asinh(flux) only.
    def rubin_w(self, f, w, rng, filled=False):
        x = self._norm(f if filled else noise_fill(f, w, ~(w > 0), rng), self.norm.r_scale)
        return x, f, w

    def euclid_w(self, f, w, rng, filled=False):
        ok = w > 0
        x = self._norm(f if filled else noise_fill(f, w, ~ok, rng), self.norm.e_scale)
        return np.concatenate([x, ok.astype(np.float32)], axis=-1), f, w

    def rubin(self, f, iv, m, rng):
        return self.rubin_w(*rubin_fw(f, iv, m), rng)

    def euclid(self, f, iv, m, fill, rng):
        return self.euclid_w(*euclid_fw(f, iv, m, fill, self.vis), rng)


# Metadata columns a training needs (the evaluations read every column): split, the selections, the D2 targets,
# and the PSF scalars when the networks are conditioned on them (train_columns).
D1_TRAIN_COLUMNS = ("split", "object_id")
D2_TRAIN_COLUMNS = ("split", "group_id", "euclid_object_id", "rc_offset_x_px", "rc_offset_y_px", "euclid_vis_mag",
                    "sep_delta_e", "sep_centroid_shift_arcsec", "sep_rel_size_change", "sep_rel_flux_change")


def train_columns(cfg, which):
    base = D1_TRAIN_COLUMNS if which == "d1" else D2_TRAIN_COLUMNS
    off = OFFSET_COLUMNS[which] if frame_offset_enabled(cfg) else ()
    return tuple(base) + (tuple(psf_columns(cfg)) if psf_enabled(cfg) else ()) + tuple(off)


class D1Batches(Batches):
    # D1 examples: Rubin isolated R and Euclid isolated E. fields: which of "rubin", "euclid" to read.
    # meta_columns: metadata columns to load (None: all), shared between the loaders of one process.
    def __init__(self, cfg, split, batch_size, train, seed=0, indices=None, fields=("rubin", "euclid"),
                 mask_pool=None, mask_prob=0.0, meta_columns=None, val_noise=None, shape_targets=False,
                 geometry=False, hr=False, extra_meta=(), **kw):
        self.st = Store(cfg.dataset_dir("d1"), meta_columns, shared=True)
        self.hr = bool(hr)                    # HR-VAE Stage 1A (hrdata.d1_items)
        # catalogue scalars given with every batch (K2'-Shape / -Moments, 2026-12-03: snr_i), NaN when absent
        self.extra = {c: (self.st.meta[c].to_numpy(np.float32) if c in self.st.meta else
                          np.full(len(self.st.meta), np.nan, np.float32)) for c in extra_meta}
        self.shapes = shape_targets_of(self.st.meta) if shape_targets else None
        self.keep, self.selection = d1_keep(cfg, self.st.meta)
        rows = np.flatnonzero((self.st.meta["split"] == split).to_numpy() & self.keep) if indices is None else indices
        super().__init__(rows, batch_size, train, seed, key=position_key(cfg, "d1"), **kw)
        self.prep = Prepare(cfg, load_norm_stats(cfg))
        self.fields = tuple(fields)
        self.has_fill = "euclid_fill" in self.st.names()
        if "euclid" in self.fields and not self.has_fill and cfg["deblend"].get("require_d1_euclid_fill", True):
            raise RuntimeError("D1 has no euclid_fill array: rebuild D1 with dataset1.euclid_neighbour_mask, or set "
                               "deblend.require_d1_euclid_fill: false (Euclid neighbours then count as target)")
        self.mask_pool = mask_pool          # (M, n_e, n_e) bool: real D2 neighbour masks
        self.mask_prob = float(mask_prob) if train else 0.0
        self.sides = open_sides(cfg, "d1", self.rows_all, train)
        self.val_noise = dict(val_noise or {})
        self.psf, self.psf_stats = None, None
        if psf_enabled(cfg) and "rubin" in self.fields:
            self.psf, self.psf_stats = psf_raw(self.st.meta, cfg), load_psf_stats(cfg)
        # e_off (frame offset, VIS pixels) whenever the metadata has its columns (the stages that do not use it
        # ignore it; a training reads them only with deblend.c1.frame_offset, train_columns)
        self.off = frame_offset_raw(self.st.meta, cfg, "d1") \
            if "euclid" in self.fields and has_offset_columns(self.st.meta, "d1") else None
        # B-Oracle (2026-12-01): the blend geometry (geometry.py; D1: the central's position only)
        self.geo = None
        if geometry:
            from . import geometry as geo_
            self.geo = geo_.raw_d1(self.st.meta)

    def __getitem__(self, i):
        rows = self.rows(i)
        rng = self.rng(i)
        ks, fl = self.augment(rng, len(rows))
        x = {}
        if "rubin" in self.fields:
            if "rubin" in self.sides:
                t = time.perf_counter()
                fw = self.sides["rubin"].take(rows)
                t = self.tick("read", t)
                fw = _apply_aug(fw, ks, fl)
                t = self.tick("augment", t)
                h = fw.shape[-1] // 2
                x["r_in"], x["r_flux"], x["r_w"] = self.prep.rubin_w(fw[..., :h], fw[..., h:], rng, filled=True)
                self.tick("prepare", t)
            else:
                f, iv, m = (_apply_aug(self.st.take(k, rows), ks, fl)
                            for k in ("rubin_flux", "rubin_ivar", "rubin_mask"))
                x["r_in"], x["r_flux"], x["r_w"] = self.prep.rubin(f, iv, m, rng)
            if self.psf is not None:
                x["r_psf"] = psf_features(self.psf[rows], ks, fl, self.psf_stats)
        if "euclid" in self.fields:
            filled = "euclid" in self.sides
            if filled:
                t = time.perf_counter()
                fw = self.sides["euclid"].take(rows)
                t = self.tick("read", t)
                fw = _apply_aug(fw, ks, fl)
                self.tick("augment", t)
                f, w = fw[..., :1], fw[..., 1:]
            else:
                f, iv, m = (_apply_aug(self.st.take(k, rows), ks, fl) for k in ("euclid_flux", "euclid_ivar",
                                                                              "euclid_mask"))
                fill = _apply_aug(self.st.take("euclid_fill", rows), ks, fl, two_d=True) if self.has_fill \
                    else None
                f, w = euclid_fw(f, iv, m, fill, self.prep.vis)
            if self.mask_pool is not None and self.mask_prob > 0:
                use = rng.random(len(rows)) < self.mask_prob
                pick = rng.integers(0, len(self.mask_pool), len(rows))
                extra = np.where(use[:, None, None], self.mask_pool[pick], False)
                w = np.where(extra[..., None], 0.0, w).astype(np.float32)
                x["e_aug_masked"] = use.astype(np.float32)
                filled = filled and not use.any()        # the added masked pixels need their noise draw
            t = time.perf_counter()
            x["e_in"], x["e_flux"], x["e_w"] = self.prep.euclid_w(f, w, rng, filled=filled)
            self.tick("prepare", t)
            if self.off is not None:
                x["e_off"] = offset_features(self.off[rows], ks, fl)
        if self.shapes is not None:
            x["e_shape"] = aug_shape(self.shapes[rows], ks, fl)
        if self.geo is not None:
            from . import geometry as geo_
            x["geo"] = geo_.augment(self.geo[rows], ks, fl)
        if self.hr:
            from . import hrdata
            hrdata.d1_items(x)
        for c, v in self.extra.items():
            x[c] = v[rows]
        if not self.train and self.val_noise:
            x.update(fixed_draws(rows, self.val_noise, salt=1))
        return x, np.zeros((len(rows),), np.float32)


# VIS shape targets (2026-12-01, B3): the adaptive-moment distortion of the Euclid target measured when D1 / D2 were
# built (e1_vis, e2_vis: HSM FindAdaptiveMom on the VIS stamp, the neighbours masked in D2; x column, y row), NaN where
# the measurement failed (hsm_vis_ok false, non-finite, |e| >= 1); turned with the images by the D4 augmentation.
SHAPE_COLUMNS = ("e1_vis", "e2_vis", "hsm_vis_ok")


def shape_targets_of(meta):
    e1, e2 = meta["e1_vis"].to_numpy(float), meta["e2_vis"].to_numpy(float)
    ok = np.isfinite(e1) & np.isfinite(e2) & (np.hypot(e1, e2) < 1)
    if "hsm_vis_ok" in meta:
        ok &= meta["hsm_vis_ok"].to_numpy(bool)
    return np.where(ok[:, None], np.stack([e1, e2], 1), np.nan).astype(np.float32)


def aug_shape(e, ks, flips):
    # (B, 2) distortions under the batch's D4 elements (as ml/data.aug_ellipticity and psf_features)
    s = np.where(np.asarray(ks) % 2 == 1, -1.0, 1.0).astype(np.float32)
    f = np.where(np.asarray(flips, bool), -1.0, 1.0).astype(np.float32)
    return np.stack([e[:, 0] * s, e[:, 1] * s * f], 1).astype(np.float32)


class D2Batches(Batches):
    # D2 examples: Rubin blend X (input) and the masked Euclid central E_c (teacher input / likelihood target).
    def __init__(self, cfg, split, batch_size, train, seed=0, indices=None, fields=("blend", "euclid"),
                 meta_columns=None, val_noise=None, shape_targets=False, geometry=False, pseudo=None, hr=False,
                 clip=False, mask_foreign=None, cviews=False, view_half=31, pseudo_gt=None, pgt_images=True,
                 augment=True, **kw):
        self.st = Store(cfg.dataset_dir("d2"), meta_columns, shared=True)
        # Gaussian DebVAder (2026-12-06): pseudo_gt.PseudoGT of this split; one of its N draws per presentation
        # (train: drawn at random every time; validation: fixed per row), x["pgt_z"], x["pgt_post"], x["pgt_img"]
        # (when stored and pgt_images), x["pgt_w"]. augment=False: no D4 element (latent targets cannot be turned).
        self.pseudo_gt, self.pgt_images, self.aug = pseudo_gt, bool(pgt_images), bool(augment)
        self.hr = bool(hr)                    # HR-VAE Stage 1A: the unmasked scene and its targets (hrdata.d2_items)
        # B-CLIP (2026-12-03): with hr, the masked central input kept as e_in_c (B's teacher input; e_in is the
        # scene), the (tract, patch) group and Rubin tract position of every row (false negatives of the contrastive
        # loss) and, for validation, the central-only and companion-only VIS views (e_in_conly, e_in_ronly)
        self.clip = bool(clip) and self.hr
        # B-Attention-CLIP (2026-12-03): individual recentred VIS views of the central and of its companion
        # (hrdata.single_views), in training and validation
        self.cviews, self.view_half = bool(cviews) and self.hr, int(view_half)
        self.comp_xy = None
        # DebVAder-Real (2026-12-01): pseudo.PseudoCache of this split (x["pseudo"], x["pseudo_w"])
        self.pseudo = pseudo
        self.shapes = shape_targets_of(self.st.meta) if shape_targets else None
        self.centering = cfg["deblend"]["d2_centering"]
        keep, self.selection = d2_keep(cfg, self.st.meta)
        rows = d2_rows(self.st.meta, split, self.centering, keep) if indices is None else indices
        super().__init__(rows, batch_size, train, seed, key=position_key(cfg, "d2"), **kw)
        self.prep = Prepare(cfg, load_norm_stats(cfg))
        self.fields = tuple(fields)
        sfx = "_rc" if self.centering == "rubin" else ""
        self.rkeys = tuple(f"rubin_{q}{sfx}" for q in ("flux", "ivar", "mask"))
        self.sides = open_sides(cfg, "d2", self.rows_all, train)
        # the whole VIS blend (HR-VAE, K1', B'): the compact scene side when built (compact.build_scene)
        self.scene = open_scene(cfg, self.rows_all, train) if self.hr else None
        self.val_noise = dict(val_noise or {})
        self.psf, self.psf_stats = None, None
        if psf_enabled(cfg) and "blend" in self.fields:
            self.psf, self.psf_stats = psf_raw(self.st.meta, cfg), load_psf_stats(cfg)
        mf = (cfg["deblend"].get("hr1a") or {}).get("mask_foreign", True) if mask_foreign is None else mask_foreign
        self.clip_grp, self.clip_xy = None, None
        if self.clip:
            m_ = self.st.meta
            if {"tract", "patch", "x_tract", "y_tract"} <= set(m_.columns):
                key = m_["tract"].astype(str) + "/" + m_["patch"].astype(str)
                self.clip_grp = pd.factorize(key)[0].astype(np.int32)
                self.clip_xy = np.stack([m_["x_tract"].to_numpy(float), m_["y_tract"].to_numpy(float)], 1)
                self.clip_xy = np.nan_to_num(self.clip_xy, nan=-1e9).astype(np.float32)
            else:
                print("D2 CLIP: no tract / patch / x_tract / y_tract columns: no false-negative masking", flush=True)
        if self.hr and bool(mf):
            # the companion's VIS position of every row: the sources foreign to the blend are masked (hrdata)
            from . import geometry as geo_
            from . import hrdata
            self.comp_xy = hrdata.companion_xy(self.st.meta, geo_.load_partner_table(cfg),
                                               int(cfg["euclid"]["stamp_px"]), float(cfg["euclid"]["pixel_scale"]))
        # B-Oracle (2026-12-01): the blend geometry of every row (geometry.py, the partner table of the D2 folder)
        self.geo = None
        if geometry:
            from . import geometry as geo_
            self.geo = geo_.raw_d2(self.st.meta, geo_.load_partner_table(cfg), self.centering)

    def __getitem__(self, i):
        rows = self.rows(i)
        rng = self.rng(i)
        ks, fl = self.augment(rng, len(rows))
        x = {}
        if "blend" in self.fields:
            if "rubin" in self.sides:
                t = time.perf_counter()
                fw = self.sides["rubin"].take(rows)
                t = self.tick("read", t)
                fw = _apply_aug(fw, ks, fl)
                t = self.tick("augment", t)
                h = fw.shape[-1] // 2
                x["x_in"], x["x_flux"], x["x_w"] = self.prep.rubin_w(fw[..., :h], fw[..., h:], rng, filled=True)
                self.tick("prepare", t)
            else:
                f, iv, m = (_apply_aug(self.st.take(k, rows), ks, fl) for k in self.rkeys)
                x["x_in"], x["x_flux"], x["x_w"] = self.prep.rubin(f, iv, m, rng)
            if self.psf is not None:
                x["x_psf"] = psf_features(self.psf[rows], ks, fl, self.psf_stats)
        if "euclid" in self.fields:
            if "euclid" in self.sides:
                t = time.perf_counter()
                fw = self.sides["euclid"].take(rows)
                t = self.tick("read", t)
                fw = _apply_aug(fw, ks, fl)
                t = self.tick("augment", t)
                x["e_in"], x["e_flux"], x["e_w"] = self.prep.euclid_w(fw[..., :1], fw[..., 1:], rng, filled=True)
                self.tick("prepare", t)
            else:
                f, iv, m = (_apply_aug(self.st.take(k, rows), ks, fl) for k in ("euclid_flux", "euclid_ivar",
                                                                              "euclid_mask"))
                fill = _apply_aug(self.st.take("euclid_fill", rows), ks, fl, two_d=True)
                x["e_in"], x["e_flux"], x["e_w"] = self.prep.euclid(f, iv, m, fill, rng)
        if self.shapes is not None:
            x["e_shape"] = aug_shape(self.shapes[rows], ks, fl)
        if self.geo is not None:
            from . import geometry as geo_
            x["geo"] = geo_.augment(self.geo[rows], ks, fl)
        if self.hr:
            from . import hrdata
            e_in_c = x.get("e_in")
            x.update(hrdata.d2_items(self.st, rows, self.prep.vis, ks, fl, rng, self.prep, _apply_aug,
                                     None if self.comp_xy is None else self.comp_xy[rows], scene=self.scene))
            if self.clip:
                if e_in_c is not None:
                    x["e_in_c"] = e_in_c
                if self.clip_grp is not None:
                    x["clip_grp"] = self.clip_grp[rows]
                    x["clip_xy"] = self.clip_xy[rows]
                if not self.train:
                    x["e_in_conly"] = self.prep.euclid_w(x["e_c"], x["e_c_w"], rng, filled=False)[0]
                    x["e_in_ronly"] = self.prep.euclid_w(x["e_r"], x["e_r_w"], rng, filled=False)[0]
            if self.cviews:
                vc, vr, ok = hrdata.single_views(x["e_c"][..., 0], x["e_r"][..., 0], x["e_r_w"][..., 0],
                                                 x["e_scene_w"][..., 0], rng, self.view_half)
                one = np.ones_like(vc)[..., None]
                x["e_view_c"] = self.prep.euclid_w(vc[..., None], one, rng, filled=True)[0]
                x["e_view_r"] = self.prep.euclid_w(vr[..., None], one, rng, filled=True)[0]
                x["view_ok"] = ok.astype(np.float32)
        if self.pseudo is not None or self.pseudo_gt is not None:
            # the pseudo-target (K2 frame) with the batch's D4 element; the blend's weights moved into the K2 frame by
            # +rc_offset (Rubin-centred input; the displacement turned with the same element)
            from .pseudo import to_k2_frame
            if self.centering == "rubin":
                rc = np.stack([self.st.meta["rc_offset_x_px"].to_numpy(float)[rows],
                               self.st.meta["rc_offset_y_px"].to_numpy(float)[rows]], 1)
                pw = to_k2_frame(np.asarray(x["x_w"]), offset_features(rc, ks, fl))
            else:
                pw = np.asarray(x["x_w"], np.float32)
            if self.pseudo is not None:
                x["pseudo"] = _apply_aug(self.pseudo.take(rows), ks, fl).astype(np.float32)
                x["pseudo_w"] = pw
            if self.pseudo_gt is not None:
                from .pseudo_gt import val_draw
                N = self.pseudo_gt.N
                kk = rng.integers(0, N, len(rows)) if self.train else val_draw(self.seed, rows, N)
                t = self.pseudo_gt.take(rows, kk, images=self.pgt_images)
                x["pgt_z"], x["pgt_post"], x["pgt_w"] = t["z"], t["post"], pw
                if "img" in t:
                    x["pgt_img"] = _apply_aug(t["img"], ks, fl).astype(np.float32)
        if not self.train and self.val_noise:
            x.update(fixed_draws(rows, self.val_noise, salt=2))
        return x, np.zeros((len(rows),), np.float32)


class Mixed(keras.utils.PyDataset):
    # Interleaves two datasets batch by batch (D2 and the D1 replay): batch i of the mix = batch i of each, keys
    # prefixed d2_ / d1_. Length = that of the first.
    def __init__(self, first, second, **kw):
        super().__init__(**kw)
        self.a, self.b = first, second

    def __len__(self):
        return len(self.a)

    def on_epoch_end(self):
        self.a.on_epoch_end()
        self.b.on_epoch_end()

    def __getitem__(self, i):
        xa, ya = self.a[i]
        xb, _ = self.b[i % len(self.b)]
        x = {f"d2_{k}": v for k, v in xa.items()}
        x.update({f"d1_{k}": v for k, v in xb.items()})
        return x, ya


def d2_mask_pool(cfg, n=5000, seed=0):
    # Real neighbour masks of D2 train examples (euclid_fill), for the masking augmentation / robustness test.
    st = Store(cfg.dataset_dir("d2"))
    rows = np.flatnonzero((st.meta["split"] == "train").to_numpy())
    if len(rows) == 0:
        raise RuntimeError("no D2 train example for the mask pool")
    rows = np.sort(np.random.default_rng(seed).choice(rows, min(n, len(rows)), replace=False))
    return st.take("euclid_fill", rows)
