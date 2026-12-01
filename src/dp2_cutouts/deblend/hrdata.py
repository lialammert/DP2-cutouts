# hrdata.py
# Anna Preto
# AstroDeep Project
# HR-VAE Stage 1A (2026-12-01, Anna): the Euclid VIS scene and its individual central / residual targets, from the
# existing D1 / D2 arrays (no MER tile re-read, no new D2 cut; decisions validated with hrvae_masks_check.py and
# hrvae_contamination.py on D2 val):
#   D2  E   = euclid_flux_unmasked (the whole observed scene), W = its inverse variance, 0 on masked / invalid pixels
#       M_c = ~dilate(fill, D_OUT) & valid      the central's pixels, an exclusion band of D_OUT px outside the
#                                               neighbours' mask (their wings: 0.8 % of the central flux at 2 px)
#       M_r =  erode(fill, E_IN)   & valid      the residual's pixels, E_IN px inside the neighbours' mask removed
#                                               (the central's wings in the companion's segment: median 0.6 % at 1 px)
#       (fill = euclid_fill, the neighbours' segmentation pixels of the D2 build; 3x3 square steps, D4-symmetric so
#       they commute with the augmentation; the stamp edge does not erode). The band pixels stay in the scene NLL.
#   D1  the already-filled isolated stamp is the scene and the central target; the residual target is 0 with the
#       same weights (D1 neighbours were replaced by sky in the D1 build).
# The individual targets hold the observation inside their mask and 4x4 blocks of sky elsewhere (sky_block_fill:
# blocks copied from source-free regions of the same stamp, so that the short-range noise correlations are kept);
# those pixels have weight 0: they never enter a loss. The masks are weights only, never encoder inputs.
# Keys: e_in (normalised scene + validity channel, the encoders' input), e_scene / e_scene_w, e_c / e_c_w,
# e_r / e_r_w (physical units, weights = inverse variance x mask).

import numpy as np

D_OUT, E_IN = 2, 1
POOL_FILL_DILATE, POOL_MIN_RADIUS = 4, 20.0       # sky blocks: 4 px away from the neighbours, 2" from the centre


def masks(fill, valid, d_out=D_OUT, e_in=E_IN):
    # fill, valid (B, n, n) bool -> M_c, M_r (B, n, n) bool
    from scipy import ndimage
    sq = np.ones((1, 3, 3), bool)
    dil = ndimage.binary_dilation(fill, sq, iterations=int(d_out)) if d_out else fill
    ero = ndimage.binary_erosion(fill, sq, iterations=int(e_in), border_value=1) if e_in else fill
    return ~dil & valid, ero & valid


def sky_pool(fill, valid):
    from scipy import ndimage
    n = fill.shape[-1]
    yy, xx = np.indices((n, n))
    far = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) >= POOL_MIN_RADIUS
    near_src = ndimage.binary_dilation(fill, np.ones((1, 3, 3), bool), iterations=POOL_FILL_DILATE)
    return valid & ~near_src & far[None]


def sky_block_fill(img, need, pool, rng, b=4):
    # img (B, n, n) -> copy whose `need` pixels hold sky from b x b blocks of the same image taken where the whole
    # block is in `pool` (the cells of a b-grid are filled block by block, so short-range correlations are kept);
    # without such a block, the pixels are drawn one by one from the pool (dataset2.fill_with_sky), else 0.
    from numpy.lib.stride_tricks import sliding_window_view
    out = np.array(img, np.float32, copy=True)
    B, n, _ = img.shape
    dy, dx = np.divmod(np.arange(b * b), b)                                  # offsets inside a block
    for i in range(B):
        if not need[i].any():
            continue
        ok = sliding_window_view(pool[i], (b, b)).all(axis=(-1, -2))          # (n-b+1, n-b+1) block origins
        oy, ox = np.nonzero(ok)
        if len(oy):
            ty, tx = np.nonzero(need[i])
            cells = np.unique((ty // b) * n + (tx // b))                      # the b-grid cells holding needed pixels
            cy, cx = (cells // n) * b, (cells % n) * b
            k = rng.integers(0, len(oy), len(cells))
            Y, X = cy[:, None] + dy[None], cx[:, None] + dx[None]             # (cells, b*b) target pixels
            SY, SX = oy[k][:, None] + dy[None], ox[k][:, None] + dx[None]     # the source block's pixels
            inside = (Y < n) & (X < n)
            Y, X, SY, SX = Y[inside], X[inside], SY[inside], SX[inside]
            m = need[i][Y, X]
            out[i][Y[m], X[m]] = img[i][SY[m], SX[m]]
        else:
            pp = np.flatnonzero(pool[i].ravel())
            out[i][need[i]] = img[i].ravel()[rng.choice(pp, int(need[i].sum()))] if len(pp) else 0.0
    return out


def d2_items(st, rows, vis, ks, fl, rng, prep, apply_aug):
    # the D2 scene and targets of a batch (augmented with the batch's D4 elements)
    src = "euclid_flux_unmasked" if "euclid_flux_unmasked" in st.names() else "euclid_flux"   # (toy stores)
    E = apply_aug(st.take(src, rows)[..., vis:vis + 1], ks, fl).astype(np.float32)
    iv = apply_aug(st.take("euclid_ivar", rows)[..., vis:vis + 1], ks, fl).astype(np.float32)
    bad = apply_aug(st.take("euclid_mask", rows)[..., vis:vis + 1], ks, fl).astype(bool)
    fill = apply_aug(st.take("euclid_fill", rows), ks, fl, two_d=True).astype(bool)
    valid = ~bad[..., 0] & (iv[..., 0] > 0) & np.isfinite(E[..., 0])
    W = np.where(valid, iv[..., 0], 0.0).astype(np.float32)[..., None]
    E = np.where(np.isfinite(E), E, 0.0)
    mc, mr = masks(fill, valid)
    pool = sky_pool(fill, valid)
    x = {}
    x["e_in"], _, _ = prep.euclid_w(E, W, rng, filled=False)
    x["e_scene"], x["e_scene_w"] = E, W
    x["e_c"] = sky_block_fill(E[..., 0], ~mc, pool, rng)[..., None]
    x["e_r"] = sky_block_fill(E[..., 0], ~mr, pool, rng)[..., None]
    x["e_c_w"], x["e_r_w"] = W * mc[..., None], W * mr[..., None]
    return x


def d1_items(x):
    # D1: scene = central target = the filled isolated stamp (its weights); residual target 0 with the same weights
    x["e_scene"], x["e_scene_w"] = x["e_flux"], x["e_w"]
    x["e_c"], x["e_c_w"] = x["e_flux"], x["e_w"]
    x["e_r"], x["e_r_w"] = np.zeros_like(x["e_flux"]), x["e_w"]
    return x
