# shape_proxy.py
# Anna Preto
# AstroDeep Project
# A differentiable (JAX) PSF-corrected ellipticity of a decoded Rubin image, for the shape-aware fine-tunings of B
# (2026-12-03, Anna: B-Jacobienne, B-Hermite) and their check against ngmix (scripts/inspect/shape_proxy_check.py).
#   moments  Gaussian-weighted second moments Q_w (weight sigma_w px, centred on the weighted centroid, two
#            iterations from the stamp centre) of the noiseless image;
#   unweight Q = (Q_w^-1 - W^-1)^-1, W = sigma_w^2 I: exact for a Gaussian profile (its weighted covariance is
#            (C^-1 + W^-1)^-1), an approximation otherwise;
#   PSF      G = Q - P, P the PSF covariance (unweighted the same way when measured on a PSF image, or the Gaussian of
#            the catalogue moments: psf_sigma (arcsec, det^1/4) and its distortions);
#   e        (e1, e2) = (G_xx - G_yy, 2 G_xy) / (G_xx + G_yy): distortions, the convention of ngmix after g_to_e.
# Everything is a smooth function of the image: jax.jvp / jax.grad go through it (and through the decoder before).

import jax
import jax.numpy as jnp
import numpy as np

SIGMA_W = 8.0          # px (1.6" at Rubin's 0.2"): broad, the decoded images are noiseless and isolated
MIN_TRACE = 0.05       # px^2: floor of the PSF-corrected trace (unresolved galaxies)


def weighted_moments(img, sigma_w=SIGMA_W, iters=2):
    # img (B, n, n) -> centroid (B, 2) (x column, y row) and weighted covariance (B, 2, 2)
    n = img.shape[-1]
    yy, xx = jnp.mgrid[:n, :n].astype(jnp.float32)
    c = jnp.full(img.shape[:-2] + (2,), (n - 1) / 2.0, jnp.float32)
    for _ in range(iters + 1):
        dx, dy = xx - c[..., 0, None, None], yy - c[..., 1, None, None]
        w = jnp.exp(-0.5 * (dx * dx + dy * dy) / sigma_w ** 2) * img
        f = jnp.sum(w, axis=(-2, -1))
        f = jnp.where(jnp.abs(f) > 1e-30, f, 1e-30)
        c = c + jnp.stack([jnp.sum(w * dx, (-2, -1)), jnp.sum(w * dy, (-2, -1))], -1) / f[..., None]
    dx, dy = xx - c[..., 0, None, None], yy - c[..., 1, None, None]
    w = jnp.exp(-0.5 * (dx * dx + dy * dy) / sigma_w ** 2) * img
    f = jnp.sum(w, axis=(-2, -1))
    f = jnp.where(jnp.abs(f) > 1e-30, f, 1e-30)
    qxx = jnp.sum(w * dx * dx, (-2, -1)) / f
    qyy = jnp.sum(w * dy * dy, (-2, -1)) / f
    qxy = jnp.sum(w * dx * dy, (-2, -1)) / f
    q = jnp.stack([jnp.stack([qxx, qxy], -1), jnp.stack([qxy, qyy], -1)], -2)
    return c, q


def unweight(q, sigma_w=SIGMA_W):
    # (Q_w^-1 - W^-1)^-1 for 2 x 2 matrices (B, 2, 2)
    inv = jnp.linalg.inv(q) - jnp.eye(2, dtype=q.dtype) / sigma_w ** 2
    return jnp.linalg.inv(inv)


def gaussian_psf_cov(sigma_px, e1, e2):
    # covariance of a Gaussian PSF from its det^1/4 size (px) and distortions (B,) -> (B, 2, 2)
    s2 = sigma_px ** 2 / jnp.sqrt(jnp.clip(1.0 - e1 ** 2 - e2 ** 2, 1e-4, 1.0))
    return s2[..., None, None] * jnp.stack([jnp.stack([1.0 + e1, e2], -1), jnp.stack([e2, 1.0 - e1], -1)], -2)


def psf_cov_from_image(kernel, sigma_w=SIGMA_W):
    # unweighted-equivalent covariance of a PSF image (B, m, m)
    return unweight(weighted_moments(kernel, sigma_w)[1], sigma_w)


def ellipticity(img, psf_cov, sigma_w=SIGMA_W):
    # PSF-corrected distortions (B, 2) of noiseless images (B, n, n)
    g = unweight(weighted_moments(img, sigma_w)[1], sigma_w) - psf_cov
    tr = jnp.maximum(g[..., 0, 0] + g[..., 1, 1], MIN_TRACE)
    return jnp.stack([(g[..., 0, 0] - g[..., 1, 1]) / tr, 2.0 * g[..., 0, 1] / tr], -1)


def psf_cov_from_cond(cond, stats, band_index, pixel_scale):
    # the Gaussian PSF covariance (px) of one band from the standardised PSF features of the loaders
    # (data.psf_features: 3 values per band, sigma (arcsec), e1, e2, standardised with psf_stats)
    mean = jnp.asarray(np.asarray(stats["mean"], np.float32))
    std = jnp.asarray(np.asarray(stats["std"], np.float32))
    raw = cond * std + mean
    k = 3 * int(band_index)
    return gaussian_psf_cov(raw[..., k] / float(pixel_scale), raw[..., k + 1], raw[..., k + 2])


def hermite_energy(f0, f1, m0, m1):
    # integral over s in [0, 1] of |p'(s)|^2 for the cubic Hermite interpolant p with p(0) = f0, p(1) = f1,
    # p'(0) = m0, p'(1) = m1 (arrays (B, k)); p' is quadratic, so 3-point Gauss-Legendre is exact -> (B,)
    nodes = (0.5 - 0.5 * np.sqrt(3.0 / 5.0), 0.5, 0.5 + 0.5 * np.sqrt(3.0 / 5.0))
    weights = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)
    out = 0.0
    for s, w in zip(nodes, weights):
        # derivatives of the Hermite basis h00, h10, h01, h11
        dp = ((6 * s * s - 6 * s) * f0 + (3 * s * s - 4 * s + 1) * m0 + (-6 * s * s + 6 * s) * f1
              + (3 * s * s - 2 * s) * m1)
        out = out + w * jnp.sum(dp * dp, axis=-1)
    return out


def resolution(img, psf_cov, sigma_w=SIGMA_W):
    # R = 1 - T_psf / T_obs (unweighted-equivalent traces), (B,): ~0 unresolved, -> 1 well resolved
    q = unweight(weighted_moments(img, sigma_w)[1], sigma_w)
    t_obs = q[..., 0, 0] + q[..., 1, 1]
    t_psf = psf_cov[..., 0, 0] + psf_cov[..., 1, 1]
    return 1.0 - t_psf / jnp.maximum(t_obs, 1e-6)


def floored(img, psf_cov, sigma_w=SIGMA_W):
    # True where the PSF-corrected trace hits MIN_TRACE (the ellipticity is then a ratio over the floor)
    g = unweight(weighted_moments(img, sigma_w)[1], sigma_w) - psf_cov
    return (g[..., 0, 0] + g[..., 1, 1]) < MIN_TRACE


# ----------------------------------------------------------------------------- raw VIS moments (B-ES, 2026-12-03)
# Raw (no PSF correction) Gaussian-weighted second moments of VIS images with the neighbours' pixels excluded: the
# weight is the Gaussian times the validity mask of the observed target (its likelihood weights > 0), the SAME mask for
# the observed central and for the decoded draws, centred on the weighted centroid (iterations from the stamp centre).
SIGMA_W_VIS = 6.0      # VIS px (0.6")


def masked_moments(img, mask, sigma_w=SIGMA_W_VIS, iters=2):
    # img, mask (B, n, n) -> centroid (B, 2), weighted covariance (B, 2, 2), weighted flux (B,)
    n = img.shape[-1]
    yy, xx = jnp.mgrid[:n, :n].astype(jnp.float32)
    m = mask.astype(jnp.float32)
    c = jnp.full(img.shape[:-2] + (2,), (n - 1) / 2.0, jnp.float32)
    for _ in range(iters):
        dx, dy = xx - c[..., 0, None, None], yy - c[..., 1, None, None]
        w = jnp.exp(-0.5 * (dx * dx + dy * dy) / sigma_w ** 2) * m * img
        f = jnp.sum(w, axis=(-2, -1))
        f = jnp.where(jnp.abs(f) > 1e-30, f, 1e-30)
        step = jnp.stack([jnp.sum(w * dx, (-2, -1)), jnp.sum(w * dy, (-2, -1))], -1) / f[..., None]
        c = c + jnp.clip(step, -3.0, 3.0)            # no runaway centroid on a noisy or empty image
    dx, dy = xx - c[..., 0, None, None], yy - c[..., 1, None, None]
    w = jnp.exp(-0.5 * (dx * dx + dy * dy) / sigma_w ** 2) * m * img
    f = jnp.sum(w, axis=(-2, -1))
    fs = jnp.where(jnp.abs(f) > 1e-30, f, 1e-30)
    qxx = jnp.sum(w * dx * dx, (-2, -1)) / fs
    qyy = jnp.sum(w * dy * dy, (-2, -1)) / fs
    qxy = jnp.sum(w * dx * dy, (-2, -1)) / fs
    return c, jnp.stack([jnp.stack([qxx, qxy], -1), jnp.stack([qxy, qyy], -1)], -2), f


def raw_ellipticity(img, mask, sigma_w=SIGMA_W_VIS):
    # raw distortions (B, 2) and trace (B,) of the masked weighted moments
    _, q, _ = masked_moments(img, mask, sigma_w)
    tr = q[..., 0, 0] + q[..., 1, 1]
    trs = jnp.where(tr > 1e-6, tr, 1e-6)
    return jnp.stack([(q[..., 0, 0] - q[..., 1, 1]) / trs, 2.0 * q[..., 0, 1] / trs], -1), tr


def masked_weight_fraction(mask, sigma_w=SIGMA_W_VIS):
    # fraction of the centred Gaussian weight that falls on excluded pixels (B,): 0 unmasked, 1 fully masked
    n = mask.shape[-1]
    yy, xx = jnp.mgrid[:n, :n].astype(jnp.float32)
    g = jnp.exp(-0.5 * ((xx - (n - 1) / 2.0) ** 2 + (yy - (n - 1) / 2.0) ** 2) / sigma_w ** 2)
    return 1.0 - jnp.sum(g * mask.astype(jnp.float32), (-2, -1)) / jnp.sum(g)


def energy_score(x, y, eps=1e-12):
    # multivariate energy score (beta = 1) of m draws x (B, m, k) for the observation y (B, k), unbiased form:
    # ES = mean_i |x_i - y| - 1 / (2 m (m - 1)) sum_{i != j} |x_i - x_j|  -> (B,)
    m = x.shape[1]
    d_obs = jnp.sqrt(jnp.sum((x - y[:, None, :]) ** 2, -1) + eps)
    dd = jnp.sqrt(jnp.sum((x[:, :, None, :] - x[:, None, :, :]) ** 2, -1) + eps)
    off = (1.0 - jnp.eye(m))[None]
    return jnp.mean(d_obs, 1) - jnp.sum(dd * off, (1, 2)) / (2.0 * m * (m - 1))


def aperture_snr(img, w, sigma_w=SIGMA_W_VIS):
    # S/N of the centred Gaussian-weighted flux of an observed image (B, n, n) with inverse variances w (0: excluded):
    # sum(g f) / sqrt(sum(g^2 / w)), the aperture of the raw moments (B-ES reference selection)
    n = img.shape[-1]
    yy, xx = jnp.mgrid[:n, :n].astype(jnp.float32)
    g = jnp.exp(-0.5 * ((xx - (n - 1) / 2.0) ** 2 + (yy - (n - 1) / 2.0) ** 2) / sigma_w ** 2)
    ok = w > 0
    num = jnp.sum(jnp.where(ok, g * img, 0.0), (-2, -1))
    var = jnp.sum(jnp.where(ok, g * g / jnp.where(ok, w, 1.0), 0.0), (-2, -1))
    return num / jnp.sqrt(jnp.maximum(var, 1e-30))


def unit_disk(e):
    # (e1, e2) brought back into the unit disk (|e| <= 1): e / max(1, |e|)
    r = jnp.sqrt(jnp.sum(e * e, -1, keepdims=True) + 1e-12)
    return e / jnp.maximum(1.0, r)


# ----------------------------------------------------------------------------- PSF-corrected VIS moments (K1'-Shape-PSF)
# K1'-Shape-PSF (2026-12-03, Anna): the raw masked moments above, unweighted ((Q_w^-1 - W^-1)^-1, exact for a
# Gaussian) and corrected for a PSF covariance P measured on a real VIS PSF image (psf_cov_from_image), the neighbours'
# pixels still out of the weight. Every inverse is guarded (a noisy observation can give a weighted covariance that is
# not positive definite, or one too close to the weight to unweight): `ok` marks the valid ones, whose values and
# gradients are the formulas', the others get finite placeholders (no NaN reaches a gradient).
MIN_TRACE_VIS = 0.05   # VIS px^2: floor of the PSF-corrected trace


def psf_corrected_masked(img, mask, psf_cov, sigma_w=SIGMA_W_VIS):
    # img, mask (B, n, n), psf_cov (2, 2) or (B, 2, 2) -> e (B, 2), PSF-corrected trace (B,), resolution
    # R = 1 - T_psf / T_obs (B,), ok (B,)
    _, qw, f = masked_moments(img, mask, sigma_w)
    a, b, d = qw[..., 0, 0], qw[..., 0, 1], qw[..., 1, 1]
    det = a * d - b * b
    ok1 = (a > 1e-6) & (d > 1e-6) & (det > 1e-12) & (f > 0)
    a_, b_, d_ = jnp.where(ok1, a, 1.0), jnp.where(ok1, b, 0.0), jnp.where(ok1, d, 1.0)
    det_ = jnp.where(ok1, det, 1.0)
    w2 = 1.0 / float(sigma_w) ** 2
    A, B, D = d_ / det_ - w2, -b_ / det_, a_ / det_ - w2          # Q_w^-1 - W^-1
    detA = A * D - B * B
    ok = ok1 & (A > 1e-9) & (D > 1e-9) & (detA > 1e-12)
    A_, B_, D_ = jnp.where(ok, A, 1.0), jnp.where(ok, B, 0.0), jnp.where(ok, D, 1.0)
    detA_ = jnp.where(ok, detA, 1.0)
    qxx, qxy, qyy = D_ / detA_, -B_ / detA_, A_ / detA_            # unweighted-equivalent covariance
    P = jnp.asarray(psf_cov, jnp.float32)
    gxx, gxy, gyy = qxx - P[..., 0, 0], qxy - P[..., 0, 1], qyy - P[..., 1, 1]
    t = gxx + gyy
    ts = jnp.maximum(t, MIN_TRACE_VIS)
    e = jnp.stack([(gxx - gyy) / ts, 2.0 * gxy / ts], -1)
    r = 1.0 - (P[..., 0, 0] + P[..., 1, 1]) / jnp.maximum(qxx + qyy, 1e-6)
    return e, t, r, ok


def mean_psf(psfs, ok=None):
    # the pixel-wise median of unit-sum PSF images (N, m, m) (the valid, finite ones) -> (unit-sum (m, m), N used)
    p = np.asarray(psfs, np.float64)
    if ok is not None:
        p = p[np.asarray(ok, bool)]
    p = p[np.all(np.isfinite(p), axis=(1, 2)) & (p.sum((1, 2)) > 0)]
    if not len(p):
        raise ValueError("no valid PSF image")
    p = p / p.sum((1, 2), keepdims=True)
    m = np.median(p, 0)
    return (m / m.sum()).astype(np.float32), int(len(p))


def vis_mean_psf(path, sigma_w=SIGMA_W_VIS):
    # the mean real VIS PSF of a psf_bench file (vis_psf_eval.npz: psf (N, m, m), ok (N,)) and its unweighted-
    # equivalent covariance -> (psf (m, m), cov (2, 2) numpy, number of PSFs)
    V = np.load(path)
    m, n = mean_psf(V["psf"], V["ok"] if "ok" in V.files else None)
    cov = np.asarray(psf_cov_from_image(jnp.asarray(m[None]), sigma_w))[0]
    return m, cov.astype(np.float32), n
