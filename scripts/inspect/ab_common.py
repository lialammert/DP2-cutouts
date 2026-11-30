# ab_common.py
# Anna Preto
# AstroDeep Project
# Shared by ab_predict.py (GPU: one pass of the models, cached), ab_eval.py (central galaxy, VIS decoding of the
# student latents) and unrecognized_blends.py (companions recovered in the residuals) (2026-11-30, Anna's evaluation
# plan of A and B). Geometry of the stamps, detection, matching, shape measurements at a position, plotting style.
#
# Frames: x = column (west), y = row (north), pixels from the array origin, stamp centre (n - 1) / 2; Rubin 0.2"/px,
# VIS 0.1"/px. D2 Rubin input stamp centred on the Rubin object (rc_offset from the Euclid-centred one): the Euclid
# target at (c + rubin_subpixel - rc_offset), the partner at the target + its sky offset from the catalogues; VIS stamp:
# the target at (c_e + euclid_subpixel), the partner at the target + the same sky offset.
#
# Detection (LSST-like; the LSST stack is not installed on Jean Zay): the PSF-matched filter of
# SourceDetectionTask: S = (I w) * P, Var(S) = (V w) * P^2 (P: the PSF image, unit sum; V = 1 / ivar), significance
# S / sqrt(Var(S)), threshold in sigma (LSST default 5), footprints = 8-connected pixels above it, one detection per
# local maximum of the significance in a footprint (sub-pixel position from a 3 x 3 parabola). Pixels of weight 0
# (masked) carry no signal and no variance; detections where the PSF-weighted coverage of valid pixels is below 0.5
# are dropped. The PSF is the elliptical Gaussian of the catalogue PSF moments (the PSF images are not in the
# datasets; the full PSF models exist for 128 D1 val galaxies only).

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RS = 0.2                      # Rubin arcsec / px
IB = 3                        # i in ugrizy
MODELS = ("teacher", "A", "B")


# ----------------------------------------------------------------------------- cache
def cache_dir(cfg, out=None):
    from dp2_cutouts.deblend import data
    d = Path(out or data.deblend_dir(cfg) / "diagnostics" / "ab_eval")
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_path(d, dataset, split):
    return Path(d) / f"cache_{dataset}_{split}.npz"


def load_cache(d, dataset, split):
    p = cache_path(d, dataset, split)
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------- geometry
def sky_offset(ra0, dec0, ra1, dec1):
    from dp2_cutouts.pairs.common import sky_offset_arcsec
    return sky_offset_arcsec(ra0, dec0, ra1, dec1)


def positions_d2(meta, partner, n_r, n_e, vs):
    # (target, partner) positions in the Rubin input stamp and in the VIS stamp, pixels (x, y), from the catalogues.
    # partner: DataFrame aligned with meta, euclid_ra / euclid_dec of the partner (NaN where unknown).
    c, ce = (n_r - 1) / 2.0, (n_e - 1) / 2.0
    g = lambda k, d=0.0: meta[k].to_numpy(float) if k in meta else np.full(len(meta), d)  # noqa: E731
    tx = c + g("rubin_subpixel_dx") - g("rc_offset_x_px")
    ty = c + g("rubin_subpixel_dy") - g("rc_offset_y_px")
    ex, ey = ce + g("euclid_subpixel_dx", -0.5), ce + g("euclid_subpixel_dy", -0.5)
    w, n = sky_offset(g("euclid_ra"), g("euclid_dec"), partner["euclid_ra"].to_numpy(float),
                      partner["euclid_dec"].to_numpy(float))
    # fallback: the integer Rubin-pixel offset of the partner's own stamp (partner_dx_px), +-0.5 px
    miss = ~(np.isfinite(w) & np.isfinite(n))
    if miss.any() and "partner_dx_px" in meta:
        w = np.where(miss, g("partner_dx_px") * RS, w)
        n = np.where(miss, g("partner_dy_px") * RS, n)
    return dict(t_r=np.stack([tx, ty], 1), p_r=np.stack([tx + w / RS, ty + n / RS], 1),
                t_e=np.stack([ex, ey], 1), p_e=np.stack([ex + w / vs, ey + n / vs], 1),
                sep_arcsec=np.hypot(w, n), angle=np.arctan2(n, w), exact=~miss)


def shift_int(a, dx, dy, axes=(-3, -2)):
    # integer shift with zero fill: out[y + dy, x + dx] = a[y, x] (axes: rows, columns)
    out = np.zeros_like(a)
    ya, xa = axes
    H, W = a.shape[ya], a.shape[xa]
    dx, dy = int(round(dx)), int(round(dy))
    src, dst = [slice(None)] * a.ndim, [slice(None)] * a.ndim
    src[ya], dst[ya] = slice(max(0, -dy), min(H, H - dy)), slice(max(0, dy), min(H, H + dy))
    src[xa], dst[xa] = slice(max(0, -dx), min(W, W - dx)), slice(max(0, dx), min(W, W + dx))
    out[tuple(dst)] = a[tuple(src)]
    return out


def to_rc_frame(imgs, rc_x, rc_y, axes=(-3, -2)):
    # D2 (2026-11-30): K2 draws the target at the centre of a stamp centred on the Euclid target, while the D2 Rubin
    # input is centred on the Rubin object, rc_offset pixels away: the decoded Rubin images are moved by -rc_offset
    # (integer pixels, exact for this change of frame) before any comparison or subtraction with the input.
    out = np.empty_like(imgs)
    for i in range(len(imgs)):
        out[i] = shift_int(imgs[i], -rc_x[i], -rc_y[i], axes)
    return out


# ----------------------------------------------------------------------------- PSF, detection, matching
def psf_image(sigma_px, e1, e2, n=None):
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    n = n or int(2 * np.ceil(4 * max(float(sigma_px), 0.5)) + 1)
    p = gaussian_psf_image(sigma_px, e1, e2, n=n)
    return p / p.sum()


def significance(img, ivar, valid, psf):
    # PSF-matched-filter significance map (see the header)
    from scipy.signal import fftconvolve
    w = (valid & (ivar > 0)).astype(float)
    V = np.where(w > 0, 1.0 / np.maximum(ivar, 1e-30), 0.0)
    S = fftconvolve(np.where(w > 0, img, 0.0), psf, mode="same")
    VS = fftconvolve(V, psf ** 2, mode="same")
    cov = fftconvolve(w, psf, mode="same")
    return np.where((VS > 0) & (cov >= 0.5), S / np.sqrt(np.maximum(VS, 1e-30)), 0.0)


def detect(img, ivar, valid, psf, thresh=5.0, edge=2, snr=None):
    # LSST-like PSF-matched-filter detection (see the header) -> (list of dicts x, y, snr, npix, fp; significance)
    from scipy import ndimage
    if snr is None:
        snr = significance(img, ivar, valid, psf)
    above = snr > thresh
    if not above.any():
        return [], snr
    lab, _ = ndimage.label(above, structure=np.ones((3, 3)))
    peak = above & (snr == ndimage.maximum_filter(snr, size=3, mode="constant", cval=-np.inf))
    n = img.shape[0]
    out = []
    for r, cc in zip(*np.nonzero(peak)):
        if r < edge or cc < edge or r >= n - edge or cc >= n - edge:
            continue
        dx = dy = 0.0
        if 0 < r < n - 1 and 0 < cc < n - 1:
            a, b, d = snr[r, cc - 1], snr[r, cc], snr[r, cc + 1]
            den = a - 2 * b + d
            dx = float(np.clip(0.5 * (a - d) / den, -0.5, 0.5)) if den < 0 else 0.0
            a, d = snr[r - 1, cc], snr[r + 1, cc]
            den = a - 2 * b + d
            dy = float(np.clip(0.5 * (a - d) / den, -0.5, 0.5)) if den < 0 else 0.0
        fp = int(lab[r, cc])
        out.append(dict(x=cc + dx, y=r + dy, snr=float(snr[r, cc]), fp=fp, npix=int((lab == fp).sum())))
    return out, snr


def match(det_xy, cat_xy, radius):
    # one-to-one matching (Hungarian, distance cost) within radius -> list of (i_det, j_cat, distance)
    from scipy.optimize import linear_sum_assignment
    det_xy, cat_xy = np.asarray(det_xy, float).reshape(-1, 2), np.asarray(cat_xy, float).reshape(-1, 2)
    if not len(det_xy) or not len(cat_xy):
        return []
    d = np.hypot(det_xy[:, None, 0] - cat_xy[None, :, 0], det_xy[:, None, 1] - cat_xy[None, :, 1])
    big = 1e6
    i, j = linear_sum_assignment(np.where(d <= radius, d, big))
    return [(int(a), int(b), float(d[a, b])) for a, b in zip(i, j) if d[a, b] <= radius]


# ----------------------------------------------------------------------------- shapes at a position
def shape_at(img, weight, xy, psf_sigma_px, psf_e1=0.0, psf_e2=0.0):
    # Adaptive moments and REGAUSS (Gaussian PSF) starting at xy (x, y pixels); weight: pixels used (bool). NaN on
    # failure. Returns e1, e2 (raw), sigma, x, y, flux (moments amplitude), e1_rg, e2_rg, ok, ok_rg.
    import galsim
    from dp2_cutouts.deblend.shapes import gaussian_psf_image
    from dp2_cutouts.pairs import common
    out = dict(e1=np.nan, e2=np.nan, sigma=np.nan, x=np.nan, y=np.nan, flux=np.nan, ok=False, e1_rg=np.nan,
               e2_rg=np.nan, ok_rg=False)
    if not np.all(np.isfinite(xy)):
        return out
    m = common.moments(img, weight.astype(np.int32), (float(xy[0]), float(xy[1])))
    out.update({k: m[k] for k in ("e1", "e2", "sigma", "x", "y", "flux")}, ok=bool(m["ok"]))
    try:
        gi = galsim.Image(np.ascontiguousarray(img, np.float64), scale=1.0)
        bad = galsim.Image((~weight.astype(bool)).astype(np.int32), scale=1.0)
        pi = galsim.Image(gaussian_psf_image(psf_sigma_px, psf_e1, psf_e2), scale=1.0)
        r = galsim.hsm.EstimateShear(gi, pi, badpix=bad, shear_est="REGAUSS", strict=False,
                                     guess_centroid=galsim.PositionD(float(xy[0]) + 1.0, float(xy[1]) + 1.0))
        # |e| >= 1: a REGAUSS failure (objects much smaller than the PSF), not a shape
        if not r.error_message and np.hypot(r.corrected_e1, r.corrected_e2) < 1:
            out.update(e1_rg=float(r.corrected_e1), e2_rg=float(r.corrected_e2), ok_rg=True)
    except Exception:  # noqa: BLE001 - recorded as a failure
        pass
    return out


def _shape_job(items):
    return [shape_at(*a) for a in items]


_POOL = None


def shapes_at_many(items):
    # shape_at over a list of argument tuples, spread over the job's cores (spawn pool, as deblend/shapes.py)
    global _POOL
    from dp2_cutouts.deblend.shapes import n_workers
    w = n_workers()
    if w <= 1 or len(items) < 64:
        return _shape_job(items)
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"))
    size = int(np.ceil(len(items) / (4 * w)))
    out = []
    for part in _POOL.map(_shape_job, [items[s:s + size] for s in range(0, len(items), size)]):
        out.extend(part)
    return out


def voronoi_weight(shape, own, other):
    # pixels closer to `own` (x, y) than to `other` (the half-plane split of a pair)
    yy, xx = np.indices(shape)
    return np.hypot(xx - own[0], yy - own[1]) <= np.hypot(xx - other[0], yy - other[1])


def component_at(mask, xy, max_dist=3.0):
    # the connected component of `mask` containing xy (else the nearest one within max_dist px), bool image
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n == 0 or not np.all(np.isfinite(xy)):
        return np.zeros_like(mask, bool)
    r, c = int(round(xy[1])), int(round(xy[0]))
    if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1] and lab[r, c]:
        return lab == lab[r, c]
    yy, xx = np.nonzero(lab)
    d = np.hypot(xx - xy[0], yy - xy[1])
    k = int(np.argmin(d))
    return lab == lab[yy[k], xx[k]] if d[k] <= max_dist else np.zeros_like(mask, bool)


def orientation(e1, e2):
    return 0.5 * np.arctan2(e2, e1)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


# ----------------------------------------------------------------------------- plots
def style(usetex=False):
    # SciencePlots when installed (style "science", LaTeX with --usetex), else the house style of
    # plot_k1_ellipticity.py (Computer Modern mathtext); the same fonts and ticks in every figure.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import scienceplots  # noqa: F401
        plt.style.use(["science"] + ([] if usetex else ["no-latex"]))
    except ImportError:
        import plot_k1_ellipticity as pk
        pk.style(usetex)
    return plt


def asinh_stretch(img, top, soft):
    return np.clip(np.arcsinh(img / soft) / np.arcsinh(top / soft), -0.05, 1)
