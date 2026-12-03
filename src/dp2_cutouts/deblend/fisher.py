# fisher.py
# Anna Preto
# AstroDeep Project
# Fisher information of an observed stamp on the parameters of elliptical Sérsic sources (2026-12-04, Anna: is the
# limit on the central's ellipticity mathematical or architectural? Sánchez et al. 2021, arXiv:2103.02078). JAX; the
# caller enables float64 (jax.config.update("jax_enable_x64", True)) before any array is made.
#   profile   circular Sérsic of index n (N_MIN..N_MAX), half-light radius 1, unit flux, truncated at R_TRUNC r_e
#             (smooth taper over the last r_e), written as a mixture of NG concentric Gaussians of FIXED variances
#             V_j (r_e^2 units) whose amplitudes a_j(n) are fitted by ridge least squares on the enclosed light, on a
#             grid of n (sersic_table), linearly interpolated in n (a smooth function of n: the ridge keeps a_j(n)
#             continuous; the n-derivative is the grid's finite difference, checked against wider steps in the tests);
#   source    parameters (x, y, ln r_e, n, e1, e2, flux_b...) in pixels of the stamp (x column, y row, pixel centres at
#             integer indices): Gaussian j has covariance V_j r_e^2 M(e), M = [[1+e1, e2], [e2, 1-e1]] / sqrt(1-|e|^2)
#             (det M = 1: r_e is the circularised half-light radius; e the distortion (a^2-b^2)/(a^2+b^2) of every
#             isophote, the convention of ngmix after g_to_e and of the VIS / Rubin shape files);
#   image     in Fourier space, sum_j a_j exp(-k^T C_j k / 2) exp(-i k.(x, y)) flux_b P_b(k), P_b the DFT of the TRUE
#             pixelised PSF kernel of band b (unit sum, centre on its central pixel: the pixel response is in it), an
#             inverse real FFT on a padded N x N grid, cropped to the stamp; the galaxy's spectrum is its exact
#             continuous transform (no aliasing of the profile's cusp), the PSF bounds it below Nyquist;
#   fit       Levenberg-Marquardt on chi2 = sum w (d - m)^2, parameters projected on their box after every step,
#             fixed number of iterations, vmappable (one compiled program for a batch of scenes);
#   Fisher    F = J^T W J (W = inverse variance, 0 on invalid / masked pixels), J = dm/dtheta (forward mode).
# Marginal information on a block (e1, e2): the generalised Schur complement F_ee - F_en F_nn^+ F_ne. For a positive
# semi-definite F, F_ne lies in the range of F_nn, so the Moore-Penrose inverse gives the exact marginal information
# even when F_nn is singular (nuisances that cannot be identified but do not touch e); a direction of e that cannot be
# identified shows as a zero eigenvalue of the complement (an infinite Cramér-Rao bound), never regularised away.

import numpy as np

import jax
import jax.numpy as jnp

N_MIN, N_MAX = 0.5, 6.0
E_MAX = 0.95
R_TRUNC = 8.0
NG = 20
V = np.logspace(-6.0, 1.6, NG)                      # Gaussian variances, r_e^2 units
N_STEP = 0.01
N_GRID = np.round(np.arange(N_MIN, N_MAX + 0.5 * N_STEP, N_STEP), 6)
NPAR = 6                                            # x, y, ln r_e, n, e1, e2 (then one flux per band)
I_X, I_Y, I_LNR, I_N, I_E1, I_E2 = range(NPAR)
_TABLE = None


# ----------------------------------------------------------------------------- Sérsic as a Gaussian mixture
def sersic_profile(n, r):
    # circular Sérsic of half-light radius 1 (before truncation), I(1) = 1, tapered to 0 between R_TRUNC - 1 and
    # R_TRUNC
    from scipy.special import gammaincinv
    b = gammaincinv(2.0 * n, 0.5)
    i = np.exp(-b * (np.power(r, 1.0 / n) - 1.0))
    t = np.clip(r - (R_TRUNC - 1.0), 0.0, 1.0)
    return i * (1.0 - t * t) ** 2


def _enclosed(prof, r):
    # light within r of a radial profile sampled on r (trapezoid in r, 2 pi r dr)
    f = 2.0 * np.pi * r * prof
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(r))])


def sersic_table(ridge=1e-7):
    # amplitudes (len(N_GRID), NG) of the unit-flux Gaussians that reproduce the unit-flux truncated Sérsic: least
    # squares on the enclosed light L(<r) (what a PSF-convolved image is sensitive to) on a log grid of r, the total
    # flux constrained to 1 by a heavy row, a small ridge (continuity of a_j in n)
    global _TABLE
    if _TABLE is not None:
        return _TABLE
    r = np.concatenate([[0.0], np.logspace(-4, np.log10(R_TRUNC), 1500)])
    # enclosed light of each unit-flux Gaussian: 1 - exp(-r^2 / (2 v))
    G = 1.0 - np.exp(-0.5 * r[:, None] ** 2 / V[None, :])
    rs = np.logspace(-3.5, np.log10(R_TRUNC), 400)
    Gs = 1.0 - np.exp(-0.5 * rs[:, None] ** 2 / V[None, :])
    out = np.zeros((len(N_GRID), NG))
    for k, n in enumerate(N_GRID):
        L = _enclosed(sersic_profile(n, r), r)
        Ls = np.interp(rs, r, L / L[-1])
        A = np.vstack([Gs, 1e3 * np.ones((1, NG)), np.sqrt(ridge) * np.eye(NG)])
        y = np.concatenate([Ls, [1e3], np.zeros(NG)])
        out[k] = np.linalg.lstsq(A, y, rcond=None)[0]
    _TABLE = out
    return out


def amplitudes(n, table):
    # a_j(n), linear interpolation on N_GRID (n clipped to the grid)
    u = (jnp.clip(n, N_MIN, N_MAX) - N_MIN) / N_STEP
    i0 = jnp.clip(jnp.floor(u).astype(jnp.int32), 0, table.shape[0] - 2)
    t = u - i0
    return (1.0 - t) * table[i0] + t * table[i0 + 1]


def mog_enclosed(n, r, table=None):
    # enclosed light of the mixture at radii r (numpy; tests)
    a = np.asarray(amplitudes(jnp.asarray(n), jnp.asarray(table if table is not None else sersic_table())))
    return (a[None, :] * (1.0 - np.exp(-0.5 * np.asarray(r)[:, None] ** 2 / V[None, :]))).sum(1)


# ----------------------------------------------------------------------------- rendering
def pad_size(n_pix, psf_px):
    # an FFT-friendly size >= n_pix + psf_px (room for the light that leaves the stamp)
    need = int(n_pix) + int(psf_px)
    for s in (64, 80, 96, 112, 128, 144, 160, 192, 224, 256, 288, 320, 384, 448, 512):
        if s >= need:
            return s
    return int(2 ** np.ceil(np.log2(need)))


def psf_hat(kernel, N):
    # rfft2 of the unit-sum kernel, its central pixel moved to the origin (numpy, complex128 (N, N // 2 + 1))
    k = np.asarray(kernel, np.float64)
    s = k.sum()
    k = k / (s if abs(s) > 0 else 1.0)
    m = k.shape[0]
    c = m // 2
    P = np.zeros((N, N))
    P[:m, :m] = k
    P = np.roll(P, (-c, -c), axis=(0, 1))
    return np.fft.rfft2(P)


def kgrid(N):
    ky = 2.0 * np.pi * np.fft.fftfreq(N)[:, None]
    kx = 2.0 * np.pi * np.fft.rfftfreq(N)[None, :]
    return jnp.asarray(kx), jnp.asarray(ky)


def source_hat(p, kx, ky, table):
    # unit-flux spectrum (N, N // 2 + 1) of one source p = (x, y, ln r_e, n, e1, e2, ...)
    x, y, lnr, n, e1, e2 = p[0], p[1], p[2], p[3], p[4], p[5]
    a = amplitudes(n, table)
    s = 1.0 / jnp.sqrt(jnp.maximum(1.0 - e1 * e1 - e2 * e2, 1e-6))
    q = jnp.exp(2.0 * lnr) * s * ((1.0 + e1) * kx * kx + 2.0 * e2 * kx * ky + (1.0 - e1) * ky * ky)
    g = jnp.sum(a[:, None, None] * jnp.exp(-0.5 * jnp.asarray(V)[:, None, None] * q[None]), axis=0)
    return g * jnp.exp(-1j * (kx * x + ky * y))


def render(theta, psfh, n_pix, table):
    # theta (S, NPAR + nb), psfh (nb, N, N // 2 + 1) -> image (nb, n_pix, n_pix)
    N = psfh.shape[1]
    kx, ky = kgrid(N)
    spec = jnp.zeros(psfh.shape, psfh.dtype)
    for s in range(theta.shape[0]):
        spec = spec + source_hat(theta[s], kx, ky, table)[None] * theta[s, NPAR:, None, None]
    img = jnp.fft.irfft2(spec * psfh, s=(N, N))
    return img[:, :n_pix, :n_pix]


def render_flat(t, shape, psfh, n_pix, table):
    return render(t.reshape(shape), psfh, n_pix, table)


# ----------------------------------------------------------------------------- Fisher
def fisher(theta, w, psfh, n_pix, table):
    # F (P, P), P = theta.size, at theta (S, NPAR + nb), inverse variances w (nb, n_pix, n_pix)
    shape = theta.shape
    J = jax.jacfwd(render_flat)(theta.reshape(-1), shape, psfh, n_pix, table)     # (nb, n, n, P)
    Jw = J * jnp.sqrt(w)[..., None]
    Jw = Jw.reshape(-1, Jw.shape[-1])
    return Jw.T @ Jw


def marginal_info(F, keep, rtol=1e-12):
    # generalised Schur complement on the indices `keep` (numpy, float64): F_kk - F_kn F_nn^+ F_nk. The rank of F_nn
    # is decided at rtol x its largest eigenvalue, after a diagonal scaling (parameters of different units).
    F = np.asarray(F, np.float64)
    P = F.shape[0]
    keep = np.asarray(keep, int)
    rest = np.setdiff1d(np.arange(P), keep)
    d = np.sqrt(np.clip(np.diag(F), 1e-300, None))
    Fs = F / d[:, None] / d[None, :]
    if len(rest) == 0:
        S = Fs[np.ix_(keep, keep)]
    else:
        Fnn = Fs[np.ix_(rest, rest)]
        lam, U = np.linalg.eigh(Fnn)
        good = lam > rtol * max(lam.max(), 1e-300)
        inv = (U[:, good] / lam[good]) @ U[:, good].T
        Fkn = Fs[np.ix_(keep, rest)]
        S = Fs[np.ix_(keep, keep)] - Fkn @ inv @ Fkn.T
    S = 0.5 * (S + S.T)
    return S * d[keep][:, None] * d[keep][None, :]


def crb(I, rtol=1e-10):
    # Cramér-Rao standard deviations (k,) from a marginal information I (k, k); inf along an unidentifiable direction
    # (an eigenvalue <= rtol x the trace, or negative from round-off) with a non-zero component on that parameter
    I = 0.5 * (np.asarray(I, np.float64) + np.asarray(I, np.float64).T)
    lam, U = np.linalg.eigh(I)
    tr = max(float(np.trace(I)), 1e-300)
    bad = lam <= rtol * tr
    var = np.sum(U[:, ~bad] ** 2 / lam[None, ~bad], axis=1)
    hit = np.any((np.abs(U[:, bad]) > 1e-6), axis=1) if bad.any() else np.zeros(len(lam), bool)
    return np.where(hit, np.inf, np.sqrt(var)), dict(min_eig=float(lam.min()), cond=float(lam.max() / max(lam.min(),
                                                                                                         1e-300)))


def condition(F):
    # condition number of the diagonally scaled F (correlation form) and its smallest eigenvalue
    F = np.asarray(F, np.float64)
    d = np.sqrt(np.clip(np.diag(F), 1e-300, None))
    lam = np.linalg.eigvalsh(F / d[:, None] / d[None, :])
    return float(lam.max() / max(lam.min(), 1e-300)), float(lam.min())


# ----------------------------------------------------------------------------- fitting
def project(t, lo, hi):
    # the box, then |e| <= E_MAX for every source (t (S, P_s))
    t = jnp.clip(t, lo, hi)
    e = jnp.sqrt(t[:, I_E1] ** 2 + t[:, I_E2] ** 2)
    f = jnp.where(e > E_MAX, E_MAX / jnp.maximum(e, 1e-12), 1.0)
    return t.at[:, I_E1].multiply(f).at[:, I_E2].multiply(f)


def linear_fluxes(theta, d, w, psfh, n_pix, table):
    # the fluxes that minimise chi2 for the morphology of theta (band by band, all sources jointly): fluxes are linear
    S, nb = theta.shape[0], psfh.shape[0]
    unit = theta.at[:, NPAR:].set(0.0)
    cols = []
    for s in range(S):
        # source s alone (the others at zero flux), unit flux in every band
        cols.append(render(unit.at[s, NPAR:].set(1.0), psfh, n_pix, table))
    M = jnp.stack(cols, -1).reshape(nb, -1, S)                                    # (nb, pix, S)
    ww = w.reshape(nb, -1)
    A = jnp.einsum("bps,bp,bpt->bst", M, ww, M) + 1e-12 * jnp.eye(S)[None]
    y = jnp.einsum("bps,bp,bp->bs", M, ww, d.reshape(nb, -1))
    f = jnp.linalg.solve(A, y[..., None])[..., 0]                                  # (nb, S)
    return theta.at[:, NPAR:].set(f.T)


def chi2(theta, d, w, psfh, n_pix, table):
    r = d - render(theta, psfh, n_pix, table)
    return jnp.sum(w * r * r)


def lm_fit(theta0, d, w, psfh, free, lo, hi, n_pix, table, n_iter=60, lam0=1e-2):
    # Levenberg-Marquardt (Marquardt's diagonal scaling) -> (theta, chi2, accepted steps)
    shape = theta0.shape
    sw = jnp.sqrt(w)
    fm = free.reshape(-1)

    def resid(t):
        return ((d - render(t.reshape(shape), psfh, n_pix, table)) * sw).reshape(-1)

    def step(carry, _):
        t, lam, c, nacc = carry
        r = resid(t)
        J = jax.jacfwd(resid)(t)
        A = J.T @ J
        g = -J.T @ r
        A = jnp.where(fm[:, None] & fm[None, :], A, 0.0) + jnp.diag(jnp.where(fm, 0.0, 1.0))
        g = jnp.where(fm, g, 0.0)
        D = jnp.where(fm, jnp.maximum(jnp.diag(A), 1e-30), 1.0)
        dt = jnp.linalg.solve(A + lam * jnp.diag(D), g)
        dt = jnp.where(jnp.all(jnp.isfinite(dt)), dt, 0.0)
        tn = project((t + dt).reshape(shape), lo, hi).reshape(-1)
        cn = jnp.sum(resid(tn) ** 2)
        acc = jnp.isfinite(cn) & (cn < c)
        t = jnp.where(acc, tn, t)
        c = jnp.where(acc, cn, c)
        lam = jnp.clip(jnp.where(acc, lam * 0.3, lam * 5.0), 1e-8, 1e8)
        return (t, lam, c, nacc + acc.astype(jnp.int32)), None

    t0 = project(theta0, lo, hi).reshape(-1)
    c0 = jnp.sum(resid(t0) ** 2)
    (t, _, c, nacc), _ = jax.lax.scan(step, (t0, jnp.asarray(lam0, t0.dtype), c0, jnp.asarray(0, jnp.int32)), None,
                                      length=int(n_iter))
    return t.reshape(shape), c, nacc


def at_bounds(theta, lo, hi, tol=1e-3):
    # (S,) bool: a parameter of the source on its box (positions, size, n) or |e| at E_MAX
    t, lo, hi = np.asarray(theta), np.asarray(lo), np.asarray(hi)
    idx = [I_X, I_Y, I_LNR, I_N]
    b = np.any((np.abs(t[:, idx] - lo[:, idx]) < tol) | (np.abs(t[:, idx] - hi[:, idx]) < tol), axis=1)
    return b | (np.hypot(t[:, I_E1], t[:, I_E2]) > E_MAX - tol)


# ----------------------------------------------------------------------------- initial values from moments
def moments_init(img, w, xy, sigma_w, psf_cov, n0=1.0):
    # (x, y, ln r_e, n0, e1, e2) of a source from its masked Gaussian-weighted moments (numpy): weighted centroid
    # (two iterations from xy, moved at most 2 px), the weighted covariance unweighted ((Q_w^-1 - W^-1)^-1) and the
    # PSF covariance subtracted (floored), r_e = 1.177 sqrt(det^1/2) (Gaussian), e its distortion
    n = img.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    m = (w > 0).astype(np.float64)
    im = np.where(m > 0, img, 0.0)
    c = np.asarray(xy, np.float64).copy()
    c0 = c.copy()
    for _ in range(2):
        g = np.exp(-0.5 * ((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / sigma_w ** 2) * im
        f = g.sum()
        if not f > 0:
            break
        c = np.array([(g * xx).sum() / f, (g * yy).sum() / f])
        if np.hypot(*(c - c0)) > 2.0:
            c = c0 + 2.0 * (c - c0) / np.hypot(*(c - c0))
    dx, dy = xx - c[0], yy - c[1]
    g = np.exp(-0.5 * (dx * dx + dy * dy) / sigma_w ** 2) * im
    f = g.sum()
    if f > 0:
        Q = np.array([[(g * dx * dx).sum(), (g * dx * dy).sum()], [(g * dx * dy).sum(), (g * dy * dy).sum()]]) / f
        try:
            Q = np.linalg.inv(np.linalg.inv(Q) - np.eye(2) / sigma_w ** 2)
        except np.linalg.LinAlgError:
            pass
        G = Q - np.asarray(psf_cov, np.float64)
        lam, U = np.linalg.eigh(0.5 * (G + G.T))
        lam = np.clip(lam, 0.15, None)
        G = (U * lam) @ U.T
    else:
        G = np.eye(2)
    tr = G[0, 0] + G[1, 1]
    e1, e2 = (G[0, 0] - G[1, 1]) / tr, 2 * G[0, 1] / tr
    ee = np.hypot(e1, e2)
    if ee > 0.8:
        e1, e2 = 0.8 * e1 / ee, 0.8 * e2 / ee
    sig = np.linalg.det(G) ** 0.25 if np.linalg.det(G) > 0 else 1.0
    return np.array([c[0], c[1], np.log(max(1.177 * sig, 0.3)), n0, e1, e2])


def psf_cov_of(kernel):
    # unweighted second moments of a unit-sum PSF kernel about its centroid (px^2)
    k = np.asarray(kernel, np.float64)
    k = k / k.sum()
    n = k.shape[0]
    yy, xx = np.mgrid[:n, :n].astype(np.float64)
    cx, cy = (k * xx).sum(), (k * yy).sum()
    dx, dy = xx - cx, yy - cy
    return np.array([[(k * dx * dx).sum(), (k * dx * dy).sum()], [(k * dx * dy).sum(), (k * dy * dy).sum()]])


def boxes(theta, pos_box, lnr_lo, lnr_hi, flux_box=1e30):
    # lo / hi (S, P_s) around theta: positions +- pos_box px, ln r_e and n on their ranges, e within +-E_MAX
    S, P = theta.shape
    lo = np.full((S, P), -flux_box)
    hi = np.full((S, P), flux_box)
    lo[:, I_X], hi[:, I_X] = theta[:, I_X] - pos_box, theta[:, I_X] + pos_box
    lo[:, I_Y], hi[:, I_Y] = theta[:, I_Y] - pos_box, theta[:, I_Y] + pos_box
    lo[:, I_LNR], hi[:, I_LNR] = lnr_lo, lnr_hi
    lo[:, I_N], hi[:, I_N] = N_MIN, N_MAX
    lo[:, I_E1], hi[:, I_E1] = -E_MAX, E_MAX
    lo[:, I_E2], hi[:, I_E2] = -E_MAX, E_MAX
    return lo, hi


def poisson_slope(var, model, valid):
    # per band b >= 0 of var = a + b model over the valid pixels (how much of the variance plane follows the sources'
    # light: the source photon noise when the coadd variance includes it), least squares
    out = np.zeros(var.shape[0])
    for k in range(var.shape[0]):
        v, m = var[k][valid[k]], model[k][valid[k]]
        if len(v) < 20 or np.std(m) <= 0:
            continue
        A = np.stack([np.ones_like(m), m], 1)
        out[k] = max(float(np.linalg.lstsq(A, v, rcond=None)[0][1]), 0.0)
    return out
