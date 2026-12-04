# masking.method "dilation" (ported from the masking-exploration branch, dp2_masking/masks.py), synthetic masks.
import numpy as np
from scipy.ndimage import binary_dilation

from dp2_cutouts.stages.stamps import companion_mask_dilation, target_footprint


def disk(shape, xc, yc, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return np.hypot(xx - xc, yy - yc) <= r


def branch_geometry(det, target_fp, n_iter):
    # mask_neighbors on the branch: segmap 1 = target, 2 = other detected; replaced = dilate(all) & ~dilate(target)
    sources = binary_dilation(det | target_fp, iterations=n_iter)
    return sources & ~binary_dilation(target_fp, iterations=n_iter)


def test_matches_branch_formula():
    n = 41
    det = disk((n, n), 20, 20, 5) | disk((n, n), 31, 12, 3) | disk((n, n), 8, 33, 2)
    m = companion_mask_dilation(det, (n, n), 0, 0, (20.0, 20.0), 5, 5)
    np.testing.assert_array_equal(m, branch_geometry(det, disk((n, n), 20, 20, 5), 5))
    assert not m[20, 20] and m[12, 31] and m[33, 8]


def test_box_offset_and_protected_ring():
    n, big = 31, 61
    det = disk((big, big), 30, 30, 4) | disk((big, big), 39, 30, 2)   # companion 9 px away
    ox = oy = 15
    m = companion_mask_dilation(det, (n, n), ox, oy, (15.0, 15.0), 3, 3)
    tfp = disk((n, n), 15, 15, 4)
    assert not (m & binary_dilation(tfp, iterations=3)).any()          # nothing within 3 px of the target
    assert m[15, 24]                                                   # companion centre replaced
    # no protection: the companion's grown mask reaches closer to the target
    m0 = companion_mask_dilation(det, (n, n), ox, oy, (15.0, 15.0), 3, 0)
    assert m0.sum() > m.sum() and not (m0 & tfp).any()


def test_target_not_detected_uses_nearest_component():
    det = np.zeros((21, 21), bool)
    det[10, 12:15] = True                      # 2 px right of the centre
    det[2, 2] = True
    fp = target_footprint(det, 10.0, 10.0, search_px=2)
    assert fp[10, 12] and fp.sum() == 3
    assert not target_footprint(det, 10.0, 10.0, search_px=1).any()


def test_no_companion_no_mask():
    n = 21
    det = disk((n, n), 10, 10, 4)
    assert not companion_mask_dilation(det, (n, n), 0, 0, (10.0, 10.0), 5, 5).any()
    # undetected target: every detected pixel is a companion
    m = companion_mask_dilation(disk((n, n), 3, 3, 1), (n, n), 0, 0, (10.0, 10.0), 1, 1)
    assert m[3, 3] and not m[10, 10]


# ----------------------------------------------------------------------------- masking.fill gaussian / shuffle
from dp2_cutouts.common import masks
from dp2_cutouts.stages.stamps import FILL_MIN_BG_PX, fill_local


def _patch(n=61, C=2, sigma=(2.0, 5.0), seed=0):
    rng = np.random.default_rng(seed)
    flux = np.stack([rng.normal(0, s, (n, n)) for s in sigma]).astype(np.float32)
    var = np.stack([np.full((n, n), s ** 2) for s in sigma]).astype(np.float32)
    det = disk((n, n), 30, 30, 4) | disk((n, n), 45, 30, 3)
    flux[:, det] += 1000.0
    var[:, det] *= 10.0                                     # source Poisson noise in the variance plane
    bits = np.zeros((C, n, n), np.int32)
    bits[:, det] |= 32
    img = dict(flux=flux, var=var, mask=bits, detected=det)
    need = binary_dilation(disk((n, n), 45, 30, 3), iterations=2)
    return img, det, need


def test_gaussian_fill_matches_sky_noise_and_sets_variance():
    img, det, need = _patch()
    f, v, mb, info = fill_local(img, 0, 0, 61, need, det, "gaussian", np.random.default_rng(1), 3)
    assert not info["fill_fallback"] and info["fill_bg_px"] >= FILL_MIN_BG_PX
    for b, s in enumerate((2.0, 5.0)):
        assert abs(np.sqrt(v[b][need][0]) - s) < 0.15 * s           # MAD sigma of the real sky
        assert np.all(v[b][need] == v[b][need][0])
        assert abs(f[b][need].std() - s) < 0.25 * s
    assert np.all(mb[:, need] == masks.FILLED_BIT)
    np.testing.assert_array_equal(f[:, ~need], img["flux"][:, ~need])  # nothing else touched
    assert f[0, 30, 30] > 500                                         # target intact


def test_shuffle_fill_copies_real_background_pixels():
    img, det, need = _patch()
    f, v, mb, info = fill_local(img, 0, 0, 61, need, det, "shuffle", np.random.default_rng(1), 3)
    assert not info["fill_fallback"]
    bg = ~det & ~need & ~binary_dilation(det, iterations=3)
    pairs = set(zip(img["flux"][0][bg].tolist(), img["flux"][1][bg].tolist()))
    assert all(p in pairs for p in zip(f[0][need].tolist(), f[1][need].tolist()))   # same draw in every band
    assert np.all(mb[:, need] & masks.FILLED_BIT) and np.all(v[:, need] < 30)      # sky variance, not source


def test_fallback_to_variance_plane_when_no_background():
    img, det, need = _patch()
    crowded = np.ones_like(det)                                       # everything unusable
    f, v, mb, info = fill_local(img, 0, 0, 61, need, crowded, "shuffle", np.random.default_rng(1), 3)
    assert info["fill_fallback"] and info["fill_bg_px"] == 0
    assert np.isfinite(f[:, need]).all() and np.all(v[:, need] > 0)


def test_no_need_returns_copy():
    img, det, need = _patch()
    f, v, mb, info = fill_local(img, 0, 0, 61, np.zeros_like(need), det, "gaussian", np.random.default_rng(1), 3)
    np.testing.assert_array_equal(f, img["flux"])

