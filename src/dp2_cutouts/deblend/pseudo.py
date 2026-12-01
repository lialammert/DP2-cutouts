# pseudo.py
# Anna Preto
# AstroDeep Project
# Pseudo ground truths of DebVAder-Real (2026-12-01, Anna): the isolated Rubin image of a D2 central, obtained from
# Euclid: its masked VIS stamp E_c through the frozen K1 encoder, then the frozen K2 decoder with the Rubin PSF of
# the object:
#     T = (1/M) sum_m K2(z_m, psf),  z_m ~ q_K1(z | E_c)   (the MEAN OF THE DECODED IMAGES over M posterior draws,
#                                                          not the decoding of the posterior mean)
# Stored once per D2 split (train, val: the campaign's selections and splits, data.D2Batches without augmentation),
# float16 in decoder units (x the Rubin scale = physical flux), in K2's frame (the stamp centred on the Euclid target,
# as D1 and as every K2 decoding; the D2 input stamp is centred on the Rubin object, rc_offset pixels away): the
# training reads it with the batch's D4 element (data.D2Batches(pseudo=...)), and moves the D2 weights (the Rubin
# inverse variances of the blend stamp) into the same frame by the integer rc_offset (turned with D4).
# <deblend>/pseudo/k1k2_mean_M<M>_<split>.npy (N, n, n, bands), _rows.npy (the D2 rows, in that order), .json
# (M, seed, the K1 / K2 runs and weight fingerprints, timings).

import json
import time

import numpy as np


def cache_dir(cfg):
    from .data import deblend_dir
    return deblend_dir(cfg) / "pseudo"


def paths(cfg, split, M):
    d = cache_dir(cfg)
    b = d / f"k1k2_mean_M{int(M)}_{split}"
    return b.with_suffix(".npy"), d / f"{b.name}_rows.npy", b.with_suffix(".json")


def build(cfg, k1_dir, k2_dir, M=32, chunk=128, splits=("train", "val"), seed=0, log=print):
    from keras import ops

    from ..ml.debvader_bridge import weights_fingerprint
    from . import data, train
    d = int(cfg["deblend"]["latent_dim"])
    n_r, b_r, _ = train.sizes(cfg)
    enc = train.load_k1_encoder(cfg, k1_dir, d)
    dec = train.load_decoder(k2_dir / "decoder_best.weights.h5", n_r, b_r, d, cfg)
    cache_dir(cfg).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed))
    info_all = {}
    for sp in splits:
        t0 = time.time()
        ds = data.D2Batches(cfg, sp, int(chunk), False, fields=("blend", "euclid"))
        n = len(ds.rows_all)
        p_img, p_rows, p_info = paths(cfg, sp, M)
        tmp = p_img.with_suffix(".tmp.npy")
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, n_r, n_r, b_r))
        rows, k, vmax = [], 0, 0.0
        for i in range(len(ds)):
            x, _ = ds[i]
            br = np.asarray(ds.rows(i), int)
            mu, lv = enc(ops.convert_to_tensor(x["e_in"]), training=False)
            mu, lv = np.asarray(ops.convert_to_numpy(mu)), np.asarray(ops.convert_to_numpy(lv))
            B = len(br)
            z = mu[:, None] + np.exp(0.5 * lv)[:, None] * rng.standard_normal((B, M, d)).astype(np.float32)
            c = np.repeat(np.asarray(x["x_psf"], np.float32), M, axis=0) if "x_psf" in x else None
            img = dec(ops.convert_to_tensor(z.reshape(B * M, d).astype(np.float32)),
                      cond=None if c is None else ops.convert_to_tensor(c))
            img = np.asarray(ops.convert_to_numpy(img)).reshape(B, M, n_r, n_r, b_r).mean(1)
            vmax = max(vmax, float(np.abs(img).max()))
            out[k:k + B] = img.astype(np.float16)
            rows.append(br)
            k += B
            if i % 50 == 0:
                log(f"pseudo-targets {sp}: batch {i + 1}/{len(ds)} ({time.time() - t0:.0f} s)")
        out.flush()
        del out
        rows = np.concatenate(rows)
        if k != n or len(np.unique(rows)) != n:
            raise RuntimeError(f"pseudo-targets {sp}: {k} written for {n} rows")
        if vmax > 6.0e4:
            raise RuntimeError(f"pseudo-targets {sp}: |value| {vmax:g} too large for float16")
        tmp.replace(p_img)
        np.save(p_rows, rows)
        info = dict(split=sp, n=int(n), M=int(M), seed=int(seed), frame="K2 (centred on the Euclid target)",
                    units="K2 decoder output (x Rubin scale = physical)", max_abs=vmax,
                    k1_run=str(k1_dir), k2_run=str(k2_dir),
                    k1_fingerprint=weights_fingerprint(enc), k2_fingerprint=weights_fingerprint(dec),
                    seconds=round(time.time() - t0, 1), gib=round(p_img.stat().st_size / 2 ** 30, 2))
        p_info.write_text(json.dumps(info, indent=1))
        info_all[sp] = info
        log(f"pseudo-targets {sp}: {info}")
    return info_all


class PseudoCache:
    # Read access to one split's pseudo-targets by D2 row (float32, decoder units, K2 frame, not augmented).
    def __init__(self, cfg, split, M):
        p_img, p_rows, p_info = paths(cfg, split, M)
        if not p_img.exists():
            raise RuntimeError(f"no pseudo-targets {p_img}: run scripts/inspect/pseudo_targets.py first")
        self.info = json.loads(p_info.read_text())
        self.arr = np.load(p_img, mmap_mode="r")
        rows = np.load(p_rows)
        self.order = np.argsort(rows)
        self.sorted = rows[self.order]

    def check(self, k1_enc, k2_dec):
        # the cache must come from the very K1 / K2 weights of the run
        from ..ml.debvader_bridge import weights_fingerprint
        ok = (self.info["k1_fingerprint"] == weights_fingerprint(k1_enc) if k1_enc is not None else True) and \
            self.info["k2_fingerprint"] == weights_fingerprint(k2_dec)
        if not ok:
            raise RuntimeError(f"pseudo-targets made with other K1 / K2 weights: {self.info}")

    def take(self, rows):
        rows = np.asarray(rows, int)
        i = np.searchsorted(self.sorted, rows)
        if np.any(i >= len(self.sorted)) or np.any(self.sorted[np.minimum(i, len(self.sorted) - 1)] != rows):
            raise KeyError("D2 rows without a pseudo-target")
        idx = self.order[i]
        s = np.argsort(idx)                        # sorted reads of the memory map, then back in batch order
        out = np.empty((len(rows),) + self.arr.shape[1:], np.float32)
        out[s] = self.arr[idx[s]]
        return out


def shift_int(a, dx, dy):
    # a (n, n, C): out[y + dy, x + dx] = a[y, x], zero fill (ab_common.shift_int)
    out = np.zeros_like(a)
    H, W = a.shape[0], a.shape[1]
    dx, dy = int(round(dx)), int(round(dy))
    out[max(0, dy):min(H, H + dy), max(0, dx):min(W, W + dx)] = a[max(0, -dy):min(H, H - dy), max(0, -dx):min(W, W - dx)]
    return out


def to_k2_frame(w, off):
    # weights of the D2 input stamp (centred on the Rubin object) moved into K2's frame (centred on the Euclid
    # target): the inverse of ab_common.to_rc_frame, a shift by +rc_offset (off: (B, 2), x column, y row, already
    # turned with the batch's D4 element); pixels coming from outside the input stamp get weight 0.
    return np.stack([shift_int(w[j], off[j, 0], off[j, 1]) for j in range(len(w))]).astype(np.float32)
