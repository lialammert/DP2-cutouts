# likelihood.py
# Anna Preto
# AstroDeep Project
# Observational likelihoods and divergences, keras.ops only.
#
# Gaussian likelihood with known per-pixel variance: for an observation x with inverse variance w (0 on pixels that
# are not observations of the target: invalid, or replaced by sky / belonging to another source),
#     -log p(x | mu) = 1/2 sum_pixels w (x - mu)^2  + const,
# summed (not averaged) over the pixels of one example, so that the reconstruction terms of two instruments and the
# KL divergences are on the same footing (a proper ELBO at beta = 1). The constant (log-determinant of the noise)
# does not depend on the parameters and is dropped; per-pixel chi2 values are reported separately as diagnostics.
# Coadd noise is spatially correlated; the per-pixel ivar ignores it, which this likelihood inherits.
#
# Divergences between Gaussians: diagonal to N(0, I), full covariance to N(0, I), and full covariance to full
# covariance (Cholesky factors, triangular solves).

import numpy as np
from keras import ops


def gaussian_nll(x, mu, w):
    # x, mu, w (B, H, W, C) -> (B,): 1/2 sum w (x - mu)^2.
    r = x - mu
    return 0.5 * ops.sum(w * r * r, axis=(1, 2, 3))


def chi2_per_pixel(x, mu, w):
    # Mean of w (x - mu)^2 over the pixels with w > 0, per example (diagnostic).
    r = x - mu
    n = ops.maximum(ops.sum(ops.cast(w > 0, "float32"), axis=(1, 2, 3)), 1.0)
    return ops.sum(w * r * r, axis=(1, 2, 3)) / n


def kl_diag_std(mu, log_var):
    # KL(N(mu, diag exp(log_var)) || N(0, I)), (B,).
    return 0.5 * ops.sum(ops.exp(log_var) + mu * mu - 1.0 - log_var, axis=-1)


def kl_diag_diag(mu_q, lv_q, mu_p, lv_p):
    # KL(N(mu_q, diag exp(lv_q)) || N(mu_p, diag exp(lv_p))), (B,).
    return 0.5 * ops.sum(lv_p - lv_q + (ops.exp(lv_q) + (mu_q - mu_p) ** 2) / ops.exp(lv_p) - 1.0, axis=-1)


def logdet_tril(L):
    d = ops.diagonal(L, axis1=-2, axis2=-1)
    return 2.0 * ops.sum(ops.log(d), axis=-1)


def kl_tril_std(mu, L):
    # KL(N(mu, L L^T) || N(0, I)) = 1/2 (tr(L L^T) + mu^T mu - d - log det(L L^T)), (B,).
    d = ops.shape(mu)[-1]
    tr = ops.sum(L * L, axis=(-2, -1))
    return 0.5 * (tr + ops.sum(mu * mu, axis=-1) - float(d) - logdet_tril(L))


def kl_tril_tril(mu_q, L_q, mu_p, L_p):
    # KL(N(mu_q, Lq Lq^T) || N(mu_p, Lp Lp^T)), (B,):
    #   1/2 ( ||Lp^-1 Lq||_F^2 + ||Lp^-1 (mu_p - mu_q)||^2 - d + log det Sp - log det Sq ).
    d = ops.shape(mu_q)[-1]
    A = ops.solve_triangular(L_p, L_q, lower=True)
    b = ops.solve_triangular(L_p, (mu_p - mu_q)[..., None], lower=True)[..., 0]
    return 0.5 * (ops.sum(A * A, axis=(-2, -1)) + ops.sum(b * b, axis=-1) - float(d)
                  + logdet_tril(L_p) - logdet_tril(L_q))


def kl_tril_tril_numpy(mu_q, Sq, mu_p, Sp):
    # Reference implementation on covariance matrices (tests).
    d = len(mu_q)
    Sp_inv = np.linalg.inv(Sp)
    dm = mu_p - mu_q
    return 0.5 * (np.trace(Sp_inv @ Sq) + dm @ Sp_inv @ dm - d + np.log(np.linalg.det(Sp) / np.linalg.det(Sq)))


def diag_to_tril(log_var):
    # Diagonal Gaussian scale as a Cholesky factor (B, d, d).
    s = ops.exp(0.5 * log_var)
    eye = ops.convert_to_tensor(np.eye(int(log_var.shape[-1]), dtype=np.float32))
    return s[..., None] * eye


# Energy score (Gneiting & Raftery 2007), a strictly proper scoring rule for a distribution known by samples:
#     ES(P, y) = E ||Z - y|| - 1/2 E ||Z - Z'||,  Z, Z' ~ P independent.
# Run A's loss (2026-11-28, as Pacchiardi et al. 2024 for implicit generative networks): Z = M dropout draws of the
# student, y = one draw of the teacher posterior. Unbiased estimator with plain (not squared) Euclidean distances,
# the pairs i < j only (no diagonal term):
#     (1/M) sum_i ||z_i - y||  -  1/(M (M - 1)) sum_{i<j} ||z_i - z_j||
# (the 1/2 is already in the pair count: sum_{i<j} is half of sum_{i != j}).
def safe_norm(v):
    # ||v|| on the last axis, with a zero (sub)gradient where v = 0 (two identical draws): sqrt'(0) is infinite.
    n2 = ops.sum(v * v, axis=-1)
    pos = n2 > 0
    return ops.where(pos, ops.sqrt(ops.where(pos, n2, 1.0)), 0.0)


def _safe_sqrt(a):
    pos = a > 0
    return ops.where(pos, ops.sqrt(ops.where(pos, a, 1.0)), 0.0)


# Pixel energy score (A2, 2026-12-01, Anna): M decoded signal images D_i of one example against its observation x with
# inverse variance w (0 = not an observation of the target: masked, invalid). Metric: the whitened Euclidean distance
# on the valid pixels, ||a - b||_w = ||sqrt(w) (a - b)||, the same in the fidelity and the diversity terms. The
# predictive of an observation is the signal convolved with the known noise, Y_i = D_i + e_i, e_i ~ N(0, 1 / w)
# independent per sample, with the nominal observational variances 1 / w (nothing is added to x, which already
# carries its own noise; no rescaling of the variances). With N valid pixels, the expectations over e are replaced by
# an APPROXIMATION of the non-central chi mean, not its exact value:
#     E||v + g|| ~= sqrt(|v|^2 + N - 1/2),  g ~ N(0, I_N)
# (the exact value is sqrt(2) Gamma((N+1)/2) / Gamma(N/2) 1F1(-1/2; N/2; -|v|^2 / 2)). Checked by quadrature
# (2026-12-01) over |v|^2 / N in [0, 10]: relative error of the value <= 0.063 / N (6.3e-4 at N = 100, 1.3e-5 at
# N = 5000, 3e-6 at N = 20 886), of its derivative in |v|^2 <= 0.44 / N (4.4e-3, 8.9e-5 at N = 5000). The VIS stamps
# have N up to 14 161 valid pixels, the Rubin ones up to 20 886. So:
#     fidelity  E||Y_i - x||_w   = sqrt(||D_i - x||_w^2 + N - 1/2)        (noise of Y_i only: variance 1 per pixel)
#     diversity E||Y_i - Y_j||_w = sqrt(||D_i - D_j||_w^2 + 2N - 1)       (two independent noises: variance 2)
#     ES = (1/M) sum_i fidelity_i - 1/(M (M - 1)) sum_{i<j} diversity_ij   (the unbiased form of energy_score)
# noise="sampled" draws the e_i instead (one per sample, exact norms): the same expectation, with Monte Carlo noise in
# the gradient (tests). The pairwise distances come from the Gram matrix of the draws centred on their mean (B, M, M);
# the (B, M (M - 1) / 2, pixels) differences are never formed.
# Caveats (reported with the run): (1) where the noise dominates (||D_i - x||_w^2 << 2N) the score is, to first order,
# ||mean_i D_i - x||_w^2 / (2 sqrt(2N)) + const: the trace of the predictive covariance cancels between the two terms,
# so the pixel score constrains the mean image strongly and the spread of the draws only at second order; the spread
# is then set mostly by the latent energy score. (2) The per-pixel w ignores the correlated noise of the coadds (as the
# Gaussian likelihoods of the campaign): the first-order cancellation only needs the marginal variances, but the
# gradient noise of a correlated observation is larger. (3) Pixels with w = 0 carry no information: nothing here
# calibrates the masked regions.
def pixel_energy_score(D, x, w, noise="analytic", seed=None):
    # D (B, M, H, W, C), x and w (B, H, W, C) -> (score, chi2 per valid pixel of the draws incl. the observation's
    # noise, mean squared whitened distance between two draws per valid pixel, N valid pixels), each (B,). M >= 2.
    M = int(D.shape[1])
    if M < 2:
        raise ValueError("the energy score needs at least two samples per example")
    valid = ops.cast(w > 0, "float32")
    s = ops.sqrt(ops.maximum(w, 0.0)) * valid
    n = ops.sum(valid, axis=(1, 2, 3))
    B = ops.shape(D)[0]
    U = ops.reshape(D * s[:, None], (B, M, -1))
    X = ops.reshape(ops.where(valid > 0, x, 0.0) * s, (B, 1, -1))
    if noise == "sampled":
        U = U + keras_normal(ops.shape(U), seed) * ops.reshape(valid, (B, 1, -1))
    elif noise != "analytic":
        raise ValueError(f"pixel_energy_score: noise must be analytic or sampled, not {noise!r}")
    fid2 = ops.sum((U - X) ** 2, axis=-1)
    Uc = U - ops.mean(U, axis=1, keepdims=True)
    G = ops.einsum("bmp,bnp->bmn", Uc, Uc)
    sq = ops.diagonal(G, axis1=1, axis2=2)
    i, j = np.triu_indices(M, 1)
    gij = ops.take(ops.reshape(G, (B, M * M)), ops.convert_to_tensor(i * M + j), axis=1)
    d2 = ops.maximum(ops.take(sq, ops.convert_to_tensor(i), axis=1) + ops.take(sq, ops.convert_to_tensor(j), axis=1)
                     - 2.0 * gij, 0.0)
    if noise == "analytic":
        fid = _safe_sqrt(fid2 + ops.maximum(n - 0.5, 0.0)[:, None])
        pair = _safe_sqrt(d2 + ops.maximum(2.0 * n - 1.0, 0.0)[:, None])
    else:
        fid, pair = _safe_sqrt(fid2), _safe_sqrt(d2)
    es = ops.mean(fid, axis=1) - ops.sum(pair, axis=1) / float(M * (M - 1))
    ok = n > 0
    nn = ops.maximum(n, 1.0)
    return (ops.where(ok, es, 0.0), ops.where(ok, ops.mean(fid2, axis=1) / nn, 0.0),
            ops.where(ok, ops.mean(d2, axis=1) / nn, 0.0), n)


def keras_normal(shape, seed):
    import keras
    return keras.random.normal(shape, seed=seed)


def energy_score(z, y):
    # z (B, M, d) samples, y (B, d) observation -> (score, mean distance to y, mean distance between two samples),
    # each (B,). M >= 2 (static).
    M = int(z.shape[1])
    if M < 2:
        raise ValueError("the energy score needs at least two samples per example")
    err = ops.mean(safe_norm(z - y[:, None, :]), axis=1)
    i, j = np.triu_indices(M, 1)
    dz = ops.take(z, ops.convert_to_tensor(i), axis=1) - ops.take(z, ops.convert_to_tensor(j), axis=1)
    pair_sum = ops.sum(safe_norm(dz), axis=1)
    return err - pair_sum / float(M * (M - 1)), err, 2.0 * pair_sum / float(M * (M - 1))
