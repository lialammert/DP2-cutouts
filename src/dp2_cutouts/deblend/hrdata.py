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


def companion_xy(meta, partner, n_e, vs):
    # (N, 2) VIS pixel position (x column, y row) of each D2 row's companion in its stamp (catalogue: the target at
    # the stamp centre + its sub-pixel offset, the companion at its sky offset; ab_common.positions_d2); NaN unknown
    from ..pairs.common import sky_offset_arcsec
    g = lambda k, d=0.0: meta[k].to_numpy(float) if k in meta else np.full(len(meta), d)  # noqa: E731
    key = partner.set_index(["group_id", "euclid_object_id"])
    p = key.reindex(list(zip(meta["group_id"].astype(str), meta["euclid_object_id"].astype(np.int64))))
    w, n = sky_offset_arcsec(g("euclid_ra"), g("euclid_dec"), p["partner_ra"].to_numpy(float),
                             p["partner_dec"].to_numpy(float))
    c = (n_e - 1) / 2.0
    tx, ty = c + g("euclid_subpixel_dx", -0.5), c + g("euclid_subpixel_dy", -0.5)
    # third column: the companion's kept radius, COMP_K x its catalogue semi-major axis a_e (VIS px), >= COMP_MIN_PX
    r = np.maximum(COMP_K * p["partner_a_e"].to_numpy(float), COMP_MIN_PX)
    return np.stack([tx + np.asarray(w) / vs, ty + np.asarray(n) / vs, r], 1).astype(np.float32)


COMP_K, COMP_MIN_PX = 4.0, 5.0


def foreign_mask(fill, comp_xy, max_dist=3.0):
    # fill (B, n, n): the neighbours' segments; comp_xy (B, 2): the companion's position. Sources foreign to the blend
    # (2026-12-01, Anna) = every connected component of fill except the one holding the companion (or nearest to it
    # within max_dist px); without a companion position, nothing is foreign. A component merging the companion with
    # a foreign source stays whole (the binary mask does not separate the MER segments).
    from scipy import ndimage
    out = np.zeros_like(fill, bool)
    for i in range(len(fill)):
        lab, k = ndimage.label(fill[i])
        if k == 0 or not np.all(np.isfinite(comp_xy[i])):
            continue
        x, y = float(comp_xy[i, 0]), float(comp_xy[i, 1])
        r, c = int(round(y)), int(round(x))
        own = lab[r, c] if 0 <= r < lab.shape[0] and 0 <= c < lab.shape[1] else 0
        if own == 0:
            yy, xx = np.nonzero(lab)
            d = np.hypot(xx - x, yy - y)
            j = int(np.argmin(d))
            own = lab[yy[j], xx[j]] if d[j] <= max_dist else 0
        keep = lab == own
        if own and comp_xy.shape[1] > 2 and np.isfinite(comp_xy[i, 2]):
            # only the companion's catalogue extent of its component: a bright star whose segment (with its
            # diffraction spikes) reaches the companion's position is foreign beyond it (first version, components
            # only: 5 of the 6 worst scenes kept their star)
            yy, xx = np.indices(lab.shape)
            keep &= np.hypot(xx - x, yy - y) <= float(comp_xy[i, 2])
        out[i] = (lab > 0) & ~keep
    return out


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


def d2_items(st, rows, vis, ks, fl, rng, prep, apply_aug, comp_xy=None, scene=None):
    # the D2 scene and targets of a batch (augmented with the batch's D4 elements). comp_xy (B, 2): the companion's
    # VIS position (unaugmented); the foreign sources (foreign_mask) get weight 0: sky noise in the encoders' input,
    # out of the three NLL (2026-12-01, Anna)
    if scene is not None:
        # the compact scene side (compact.build_scene): raw VIS [unmasked flux, ivar, mask, fill], same values
        S = scene.take(rows)
        E = apply_aug(S[..., 0:1], ks, fl).astype(np.float32)
        iv = apply_aug(S[..., 1:2], ks, fl).astype(np.float32)
        bad = apply_aug(S[..., 2:3] > 0.5, ks, fl).astype(bool)
        fill0 = S[..., 3] > 0.5
    else:
        src = "euclid_flux_unmasked" if "euclid_flux_unmasked" in st.names() else "euclid_flux"   # (toy stores)
        E = apply_aug(st.take(src, rows)[..., vis:vis + 1], ks, fl).astype(np.float32)
        iv = apply_aug(st.take("euclid_ivar", rows)[..., vis:vis + 1], ks, fl).astype(np.float32)
        bad = apply_aug(st.take("euclid_mask", rows)[..., vis:vis + 1], ks, fl).astype(bool)
        fill0 = st.take("euclid_fill", rows).astype(bool)
    foreign = apply_aug(foreign_mask(fill0, comp_xy), ks, fl, two_d=True).astype(bool) if comp_xy is not None \
        else np.zeros_like(fill0)
    fill = apply_aug(fill0, ks, fl, two_d=True).astype(bool)
    valid = ~bad[..., 0] & (iv[..., 0] > 0) & np.isfinite(E[..., 0]) & ~foreign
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


def single_views(e_c, e_r, r_w, scene_w, rng, half=31, min_pix=3):
    # B-Attention-CLIP (2026-12-03, Anna): individual VIS views of the central and of its companion, each recentred on
    # its own source and preprocessed the same way, so that neither the position in the stamp nor the masks tell them
    # apart. e_c / e_r (B, n, n): the central-only / residual (companion) targets of d2_items (the other sources
    # already replaced by sky blocks of the same stamp), r_w: the residual's weights (> 0 on the companion's segment),
    # scene_w: the scene's weights (the sky level). Each view is the (2 half + 1)^2 window centred on its source:
    # the stamp centre for the central, the flux-weighted centroid of the companion's segment (its pixel centroid
    # when the flux is not positive) for the companion; pixels beyond the stamp are Gaussian sky noise at the stamp's
    # median noise level. ok (B,): the companion view exists (at least min_pix segment pixels).
    # -> (view_c, view_r (B, 2 half + 1, 2 half + 1), ok)
    B, n, _ = e_c.shape
    c0 = (n - 1) // 2
    m = 2 * int(half) + 1
    vc = np.zeros((B, m, m), np.float32)
    vr = np.zeros((B, m, m), np.float32)
    ok = np.zeros(B, bool)
    yy, xx = np.indices((n, n))

    def window(img, cy, cx, sig):
        out = rng.normal(0.0, sig, size=(m, m)).astype(np.float32)
        y0, x0 = cy - int(half), cx - int(half)
        ys, ye, xs, xe = max(0, y0), min(n, y0 + m), max(0, x0), min(n, x0 + m)
        if ye > ys and xe > xs:
            out[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
        return out

    for i in range(B):
        w = scene_w[i]
        sig = float(1.0 / np.sqrt(np.median(w[w > 0]))) if (w > 0).any() else 0.0
        vc[i] = window(e_c[i], c0, c0, sig)
        seg = r_w[i] > 0
        if seg.sum() >= int(min_pix):
            f = np.where(seg, np.maximum(e_r[i], 0.0), 0.0)
            if f.sum() > 0:
                cy, cx = float((f * yy).sum() / f.sum()), float((f * xx).sum() / f.sum())
            else:
                cy, cx = float(yy[seg].mean()), float(xx[seg].mean())
            vr[i] = window(e_r[i], int(round(cy)), int(round(cx)), sig)
            ok[i] = True
        else:
            vr[i] = window(e_r[i], c0, c0, sig)
    return vc, vr, ok
