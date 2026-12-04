# stamps.py
# Anna Preto
# AstroDeep Project
# Cuts the stamps from the six images of a region, applies the pixel cuts, masks companions and
# fills them with empty sky, and takes the masking decision. Each cut records its continuous quantity next to its
# condition; no target is removed here.
#
# Two things not to get wrong:
# - the WCS returns (x, y) = (column, row), whereas an array is indexed [row, column];
# - astropy returns 0-based positions (the first FITS pixel is 1): nothing is added or subtracted.
# The integer centre of a stamp is floor(x + 0.5); the fractional position is kept for measurements.

import json
import time

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, label

from ..common import masks
from ..common.ellipse import (FWHM2SIGMA, euclid_ellipse, moments_to_ellipse, psf_ellipse,
                              radius_map)
from ..common.shapes import adaptive_moments, circular_weight, delta_e
from ..common.progress import Progress, elapsed_since, log
from ..sources.rubin_soda import tract_origin
from .catalog_table import copaings_dir
from ..config import RUBIN_DIR, TABLES_DIR

NJY_ZEROPOINT = 31.4  # AB magnitude of a 1 nJy flux


# ----------------------------------------------------------------------------- images
def load_images(cfg, tract=None, patch=None):
    if cfg["pixels"].get("source", "soda") == "butler":
        from ..sources import rubin_butler
        return rubin_butler.load_patch(cfg, tract, patch)
    
    return _load_images_soda(cfg)


def _load_images_soda(cfg):
    img_dir = cfg.data(RUBIN_DIR, "images", "x").parent
    meta = json.load(open(img_dir / "images.json"))
    flux, var, mask, wcs, origins, bits = [], [], [], [], [], []
    for b in cfg["bands"]:
        with fits.open(img_dir / meta["files"][b]) as h:
            flux.append(h["IMAGE"].data.astype(np.float32))
            var.append(h["VARIANCE"].data.astype(np.float32))
            mask.append(h["MASK"].data.astype(np.int32))
            wcs.append(WCS(h["IMAGE"].header))
            origins.append(tract_origin(h["IMAGE"].header))
            bits.append(masks.plane_bits(h["MASK"].header))
    if len({f.shape for f in flux}) != 1 or len(set(origins)) != 1 or any(bt != bits[0] for bt in bits):
        raise RuntimeError("the six images do not share the same pixel grid or the same mask planes")
    mask = np.stack(mask)
    # Pixels detected in at least one band: a companion may be detected in some cfg["bands"] only.
    detected = np.any((mask & masks.bitmask(bits[0], ["DETECTED"])) != 0, axis=0)
    return dict(flux=np.stack(flux), var=np.stack(var), mask=mask, detected=detected, wcs=wcs, x0=origins[0][0],
                y0=origins[0][1], bits=bits[0], meta=meta)


# ----------------------------------------------------------------------------- companions
def companions(cfg, img, cat):
    # Every known object in the region, without any cut: Rubin (including point-like objects and those without
    # i_extendedness) and Euclid (including stars), each with its ellipse in the region pixels.
    w = img["wcs"][cfg["bands"].index("i")]
    raw = pd.read_parquet(cfg.data(RUBIN_DIR, "catalog", "object_box.parquet"))
    a, b, th = moments_to_ellipse(raw["i_ixx"], raw["i_iyy"], raw["i_ixy"])
    ap, bp, thp = psf_ellipse(raw["i_ixxPSF"], raw["i_iyyPSF"])
    bad = ~(np.isfinite(a) & np.isfinite(b) & (b > 0))
    a, b, th = np.where(bad, ap, a), np.where(bad, bp, b), np.where(bad, thp, th)
    x, y = w.world_to_pixel_values(raw["coord_ra"].values, raw["coord_dec"].values)
    rubin = pd.DataFrame(dict(survey="rubin", id=raw["objectId"].astype("int64"), x=x, y=y, a=a, b=b, theta=th))

    # Euclid ellipses: same construction as the copaings overlap test (catalogs.build_euclid then true_params),
    # read from the tiles that copaings read, hence with the same angle convention.
    from .run_copaings import _import_copaings, make_case
    catalogs, _, _ = _import_copaings(cfg)
    case = make_case(cfg)
    lsst_cop = pd.read_parquet(copaings_dir(cfg) / "catalogs" / "lsst.parquet")
    eu = catalogs.build_euclid(case, lsst_cop)
    # PSF: median Rubin i-band PSF over the region (copaings uses that of the first group member).
    fwhm = float(np.nanmedian(np.asarray(cat["psf_sigma_i"], float))) * FWHM2SIGMA
    ea, eb, eth = euclid_ellipse(eu["size_true"], eu["size_minor_true"], eu["position_angle_true"], fwhm)
    ex, ey = w.world_to_pixel_values(eu["ra"].values, eu["dec"].values)
    euclid = pd.DataFrame(dict(survey="euclid", ra=eu["ra"].values, dec=eu["dec"].values, x=ex, y=ey,
                               a=ea, b=eb, theta=eth))
    ok = np.isfinite(euclid["a"]) & np.isfinite(euclid["b"])
    euclid = euclid[ok].reset_index(drop=True)
    return rubin, euclid


def companion_mask(shape, ox, oy, comp, pad):
    # "ellipse" method of the recipe: union of the companions' half-light ellipses, box with origin (ox, oy).
    h, w = shape
    sel = ((comp["x"] > ox - pad) & (comp["x"] < ox + w + pad) & (comp["y"] > oy - pad) & (comp["y"] < oy + h + pad))
    m = np.zeros(shape, bool)
    for r in comp[sel].itertuples():
        m |= radius_map(shape, r.x - ox, r.y - oy, r.a, r.b, r.theta) <= 1.0
    return m


def companion_mask_footprint(detected, shape, ox, oy, target, comp, pad, grow_px, shared_k):
    # "footprint" method (validated deviation from the recipe): the half-light ellipse left the bright wings of
    # companions around sky-filled holes. It relies on the detection footprints (DETECTED plane, in at least one
    # band, connected components):
    # - the footprint that contains the target belongs to it: left untouched, its wings stay whole;
    # - every other footprint in the box is another source: masked whole, grown by grow_px pixels without
    #   eating into the target footprint;
    # - a companion whose centre falls inside the target footprint (shared footprint): shared_k times its
    #   ellipse, within that footprint;
    # - an undetected companion (seen by Euclid only): its half-light ellipse.
    h, w = shape
    det = detected[oy:oy + h, ox:ox + w]
    labels, _ = label(det, structure=np.ones((3, 3), int))
    xt, yt = target[0], target[1]
    it, jt = int(np.floor(yt + 0.5)), int(np.floor(xt + 0.5))
    lt = labels[it, jt] if (0 <= it < h and 0 <= jt < w) else 0
    target_fp = labels == lt if lt > 0 else np.zeros(shape, bool)

    m = det & ~target_fp
    if grow_px > 0 and m.any():
        m = binary_dilation(m, iterations=int(grow_px)) & ~target_fp
    sel = ((comp["x"] > ox - pad) & (comp["x"] < ox + w + pad) & (comp["y"] > oy - pad) & (comp["y"] < oy + h + pad))
    for r in comp[sel].itertuples():
        x, y = r.x - ox, r.y - oy
        ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
        inside = 0 <= ix < w and 0 <= iy < h
        if inside and target_fp[iy, ix]:
            m |= (radius_map(shape, x, y, r.a, r.b, r.theta) <= shared_k) & target_fp
        elif not (inside and det[iy, ix]):
            m |= radius_map(shape, x, y, r.a, r.b, r.theta) <= 1.0
    return m


def target_footprint(det, xt, yt, search_px=2):
    """8-connected component of `det` that contains the target pixel; if that pixel is not detected, the component
    nearest to it within search_px pixels (Chebyshev distance); empty if there is none."""
    h, w = det.shape
    labels, _ = label(det, structure=np.ones((3, 3), int))
    it, jt = int(np.floor(yt + 0.5)), int(np.floor(xt + 0.5))
    if 0 <= it < h and 0 <= jt < w and labels[it, jt] > 0:
        return labels == labels[it, jt]
    i0, i1, j0, j1 = max(0, it - search_px), min(h, it + search_px + 1), max(0, jt - search_px), min(w, jt + search_px + 1)
    ii, jj = np.nonzero(labels[i0:i1, j0:j1])
    if len(ii) == 0:
        return np.zeros(det.shape, bool)
    k = np.argmin(np.hypot(ii + i0 - yt, jj + j0 - xt))
    return labels == labels[ii[k] + i0, jj[k] + j0]


def companion_mask_dilation(detected, shape, ox, oy, target, dilate_px, protect_px, search_px=2):
    # "dilation" method (L. Lammert, branch masking-exploration, dp2_masking/masks.py: mask_neighbors), on the
    # DETECTED plane in at least one band (the branch used each band's own plane; here one mask for all bands):
    # - target footprint: the detected component at the target centre, or the nearest within search_px pixels;
    # - pixels replaced: every other detected pixel, grown by dilate_px, minus the target footprint grown by
    #   protect_px (dilate(all sources) & ~dilate(target) in the branch, where both use the same n_iter).
    # The protected ring keeps the target's faint outskirts beyond its footprint; neighbour flux inside that ring
    # stays. Unlike "footprint", no catalogue object is used: a companion inside the target footprint or seen by
    # Euclid only is not masked.
    h, w = shape
    det = detected[oy:oy + h, ox:ox + w]
    target_fp = target_footprint(det, target[0], target[1], search_px)
    others = det & ~target_fp
    if not others.any():
        return np.zeros(shape, bool)
    m = binary_dilation(others, iterations=int(dilate_px)) if dilate_px > 0 else others
    protected = binary_dilation(target_fp, iterations=int(protect_px)) if (protect_px > 0 and target_fp.any()) \
        else target_fp
    return m & ~protected

# ----------------------------------------------------------------------------- empty sky
class SkyBank:
    # Sky windows of the region with no detected, damaged or unexposed pixel, in any band.
    def __init__(self, img, unusable_mask, size, stride=4):
        self.unusable = np.any((img["mask"] & unusable_mask) != 0, axis=0)
        H, W = self.unusable.shape
        rr, cc = np.meshgrid(np.arange(0, H - size + 1, stride), np.arange(0, W - size + 1, stride), indexing="ij")
        self.corners = np.column_stack([rr.ravel(), cc.ravel()])
        self.size = size

    def find(self, need, rng, tries):
        # Window whose usable pixels cover every pixel to fill; failing that, the least bad one.
        n = self.size
        order = rng.permutation(len(self.corners))[:tries]
        best, best_bad = None, np.inf
        for k in order:
            r, c = self.corners[k]
            nbad = int(np.count_nonzero(self.unusable[r:r + n, c:c + n] & need))
            if nbad < best_bad:
                best, best_bad = (r, c), nbad
                if nbad == 0:
                    break
        return best, best_bad


def fill(img, ox, oy, size, need, window):
    # Copies flux, variance and bits of the chosen sky onto the pixels to fill, and sets the FILLED_SKY bit.
    sl = np.s_[:, oy:oy + size, ox:ox + size]
    flux, var, mbits = img["flux"][sl].copy(), img["var"][sl].copy(), img["mask"][sl].copy()
    if need.any():
        r, c = window
        ws = np.s_[:, r:r + size, c:c + size]
        flux[:, need] = img["flux"][ws][:, need]
        var[:, need] = img["var"][ws][:, need]
        mbits[:, need] = img["mask"][ws][:, need] | masks.FILLED_BIT
    return flux, var, mbits


FILL_MIN_BG_PX = 50     # fewer background pixels in the stamp: fall back to the variance plane (gaussian)


def fill_local(img, ox, oy, size, need, unusable, method, rng, bg_grow_px):
    """
    masking.fill "gaussian" or "shuffle" (branch masking-exploration, dp2_masking/masks.py: mask_neighbors): the
    sky comes from the stamp itself instead of a clean window elsewhere in the patch.

    Background pixels: in the stamp, not masked, not unusable in any band (DETECTED, NO_DATA, bad planes) and
    farther than bg_grow_px from any detected pixel (the branch: outside the dilated sources).
      gaussian  per band, N(0, sigma) with sigma from the MAD of the background pixels (the branch used their
                standard deviation; MAD is this pipeline's noise estimator); the variance plane of the filled
                pixels is set to sigma^2 and their mask bits to FILLED_SKY only. White noise: the pixel-to-pixel
                correlation of the coadd noise is not reproduced.
      shuffle   background pixels drawn with replacement, the same draws in every band (a drawn pixel keeps its
                colours); flux, variance and mask bits are copied from it, plus FILLED_SKY. The values follow the
                real sky distribution, their spatial correlation is lost.
    With fewer than FILL_MIN_BG_PX background pixels both fall back to gaussian with sigma^2 the median of the
    variance plane over the usable pixels (the branch fell back to the standard deviation of the whole stamp,
    sources included).
    Returns flux, variance, mask bits (C, size, size) and {fill_bg_px, fill_fallback}.
    """
    sl = np.s_[:, oy:oy + size, ox:ox + size]
    flux0, var0, bits0 = img["flux"][sl], img["var"][sl], img["mask"][sl]
    flux, var, mbits = flux0.copy(), var0.copy(), bits0.copy()
    info = dict(fill_bg_px=0, fill_fallback=False)
    if not need.any():
        return flux, var, mbits, info
    usable = ~unusable[oy:oy + size, ox:ox + size]
    det = img["detected"][oy:oy + size, ox:ox + size]
    bg = usable & ~need
    if bg_grow_px > 0 and det.any():
        bg &= ~binary_dilation(det, iterations=int(bg_grow_px))
    info["fill_bg_px"] = n_bg = int(bg.sum())
    k = int(need.sum())
    C = flux.shape[0]

    if method == "shuffle" and n_bg >= FILL_MIN_BG_PX:
        pick = rng.choice(np.flatnonzero(bg.ravel()), size=k)
        flux[:, need] = flux0.reshape(C, -1)[:, pick]
        var[:, need] = var0.reshape(C, -1)[:, pick]
        mbits[:, need] = bits0.reshape(C, -1)[:, pick] | masks.FILLED_BIT
        return flux, var, mbits, info
    if method not in ("gaussian", "shuffle"):
        raise ValueError(f'fill_local: method must be "gaussian" or "shuffle", got {method!r}')

    info["fill_fallback"] = n_bg < FILL_MIN_BG_PX
    for b in range(C):
        if not info["fill_fallback"]:
            v = flux0[b][bg]
            sigma = 1.4826 * float(np.median(np.abs(v - np.median(v))))
        else:
            ref = usable & ~need & np.isfinite(var0[b]) & (var0[b] > 0)
            if not ref.any():
                ref = np.isfinite(var0[b]) & (var0[b] > 0)
            sigma = float(np.sqrt(np.median(var0[b][ref]))) if ref.any() else np.nan
        flux[b, need] = rng.normal(0.0, sigma, k)
        var[b, need] = sigma ** 2
    mbits[:, need] = masks.FILLED_BIT
    return flux, var, mbits, info


# ----------------------------------------------------------------------------- one target
def process_target(row, img, cfg, rubin, euclid, banks, rng):
    cc = cfg["cuts"]
    half, dhalf = cc["stamp_px"] // 2, cc["diag_px"] // 2
    H, W = img["flux"].shape[1:]
    bits = img["bits"]
    nodata = masks.bitmask(bits, ["NO_DATA"])
    bad = masks.bitmask(bits, cc["bad_planes"])
    out = dict(object_id=row.object_id)

    # Positions in each band; cut 7: same integer pixel everywhere.
    pos = np.array([w.world_to_pixel_values(row.ra, row.dec) for w in img["wcs"]], float)
    ib = cfg["bands"].index(cc["shape_band"])
    x, y = pos[cfg["bands"].index("i")]
    ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
    centers = np.floor(pos + 0.5).astype(int)
    out["x_tract"], out["y_tract"] = img["x0"] + x, img["y0"] + y
    out["cut7_value"] = float(np.max(np.hypot(*(pos - pos[cfg["bands"].index("i")]).T)))
    out["cut7_pass"] = bool(np.all(centers == centers[cfg["bands"].index("i")]))

    # Local demo: the stamp must fit inside the downloaded region (on the platform, it is the whole patch).
    out["in_region"] = bool(half <= ix < W - half and half <= iy < H - half)
    if not out["in_region"]:
        return out, None

    # Cut 3: integer margin inside the patch bounding box, tract frame.
    pb = img["meta"]["patch_bbox"]
    tx, ty = img["x0"] + ix, img["y0"] + iy
    margin = min(tx - pb["x_min"], pb["x_max"] - tx, ty - pb["y_min"], pb["y_max"] - ty)
    out["cut3_value"] = int(margin)
    out["cut3_pass"] = bool(margin >= cc["margin_px"])

    n = cc["stamp_px"]
    ox, oy = ix - half, iy - half
    xc, yc = x - ox, y - oy  # fractional position in the stamp (column, row)
    out["offset_x"], out["offset_y"] = float(xc - half), float(yc - half)   # within [-0.5, 0.5] px
    box = np.s_[:, oy:oy + n, ox:ox + n]
    mbox = img["mask"][box]

    # PSF stamp per band at the object's position (Butler path only: the SODA cutouts carry no PSF model).
    # x, y are local array coordinates; the PSF model takes tract pixels. psf_pass is False when the coadd has
    # no PSF for this object's cell in some band (the object cannot be forward-modelled): a cut, "psf" in
    # export.apply.
    psf = None
    if "psf" in img:
        from ..common.psf import fwhm_from_stamp
        from ..sources.rubin_butler import psf_stamp

        size = int(cfg["psf_px"])
        stamps_k = [psf_stamp(img, k, img["x0"] + x, img["y0"] + y, size) for k in range(len(cfg["bands"]))]
        out["psf_pass"] = all(p is not None for p in stamps_k)
        out["psf_value"] = int(sum(p is None for p in stamps_k))           # number of bands without a PSF
        for k, b in enumerate(cfg["bands"]):
            ok = stamps_k[k] is not None
            out[f"psf_fwhm_{b}"] = float(fwhm_from_stamp(stamps_k[k], cfg["pixel_scale"])) if ok else np.nan
        if out["psf_pass"]:
            psf = np.stack(stamps_k)                                        # (C, P, P)

    # Cut 4: no unexposed pixel in the box, in any band.
    nod = (mbox & nodata) != 0
    out["cut4_value"] = int(nod.sum())
    out["cut4_pass"] = out["cut4_value"] == 0

    # Cut 5: reduced radius of the nearest damaged pixel, in units of the target ellipse.
    a, b, th = row.ellipse_a, row.ellipse_b, row.ellipse_theta
    if not (np.isfinite(a) and np.isfinite(b) and b > 0):
        a = b = float(np.sqrt(2 * np.log(2)) * row.psf_sigma_i / cfg["pixel_scale"])
        th = 0.0
    rmap = radius_map((n, n), xc, yc, a, b, th)
    badpix = np.any((mbox & bad) != 0, axis=0)
    out["cut5_value"] = float(rmap[badpix].min()) if badpix.any() else np.inf
    out["cut5_n_bad_in_k"] = int(np.count_nonzero(badpix & (rmap <= cc["k_ellipse"])))
    out["cut5_pass"] = bool(out["cut5_value"] > cc["k_ellipse"])

    # INEXACT_PSF (cell coadds): an input visit had an artifact at this pixel, so the cell PSF may not describe it.
    # Recorded, never cut on. Measured on the original pixels, before the companion sky fill.
    if "INEXACT_PSF" in bits:
        inexact = (mbox & masks.bitmask(bits, ["INEXACT_PSF"])) != 0                 # (C, n, n)
        for k, band in enumerate(cfg["bands"]):
            out[f"inexact_psf_frac_{band}"] = float(inexact[k].mean())
        core = rmap <= cc["k_ellipse"]
        out["inexact_psf_frac_in_k"] = float(np.any(inexact, axis=0)[core].mean()) if core.any() else np.nan

    # Companions: every object in the box outside the target group (the Rubin target and its Euclid counterpart).
    rc = rubin[rubin["id"] != row.object_id]
    ec = euclid
    if pd.notna(row.euclid_ra):
        ec = euclid[~((euclid["ra"] == row.euclid_ra) & (euclid["dec"] == row.euclid_dec))]
    comp = pd.concat([rc[["x", "y", "a", "b", "theta"]], ec[["x", "y", "a", "b", "theta"]]], ignore_index=True)
    pad = float(np.nanmax(comp["a"])) if len(comp) else 0.0
    pad = min(pad, 50.0)
    mc = cfg["masking"]

    def make_need(size, bx, by):
        if mc["method"] == "ellipse":
            return companion_mask((size, size), bx, by, comp, pad)
        if mc["method"] == "footprint":
            return companion_mask_footprint(img["detected"], (size, size), bx, by, (x - bx, y - by, a, b, th),
                                            comp, pad, mc["grow_px"], mc["shared_k"])
        if mc["method"] == "dilation":
            return companion_mask_dilation(img["detected"], (size, size), bx, by, (x - bx, y - by),
                                           mc.get("dilate_px", 5), mc.get("protect_px", mc.get("dilate_px", 5)),
                                           mc.get("search_px", 2))
        raise ValueError('masking.method must be "ellipse", "footprint" or "dilation"')

    # How the masked pixels are filled (masking.fill): "sky_window" (default) copies a clean sky window of the
    # patch; "gaussian" and "shuffle" take the sky from the stamp itself (see fill_local).
    fill_method = mc.get("fill", "sky_window")
    bg_grow = mc.get("fill_bg_grow_px", mc.get("dilate_px", 5))

    def do_fill(size, bx, by, need_):
        if fill_method == "sky_window":
            win, nbad = banks[size].find(need_, rng, cc["sky_tries"]) if need_.any() else (None, 0)
            f, v, mb = fill(img, bx, by, size, need_, win)
            return f, v, mb, dict(window=win, bad_frac=float(nbad / need_.sum()) if need_.any() else 0.0)
        if fill_method in ("gaussian", "shuffle"):
            f, v, mb, info = fill_local(img, bx, by, size, need_, banks[size].unusable, fill_method, rng, bg_grow)
            return f, v, mb, dict(window=None, bad_frac=0.0, **info)
        raise ValueError('masking.fill must be "sky_window", "gaussian" or "shuffle"')

    need = make_need(n, ox, oy)
    out["masked_fraction"] = float(need.mean())
    # Cut fill: fraction of the pixels within k_ellipse of the target that are replaced by sky (companion masks)
    core = rmap <= cc["k_ellipse"]
    masked_frac = float(need[core].mean()) if core.any() else np.nan
    out["masked_fraction_in_ellipse"] = masked_frac
    out["fill_pass"] = bool(not np.isfinite(masked_frac) or masked_frac <= cc["fill_center_max"])
    out["n_companions"] = int(((comp["x"] - ox + 0.5).between(0, n) & (comp["y"] - oy + 0.5).between(0, n)).sum())

    flux, var, mbits, finfo = do_fill(n, ox, oy, need)
    window = finfo["window"]
    out["sky_fill_bad_frac"] = finfo["bad_frac"]
    if fill_method != "sky_window":
        out["fill_bg_px"], out["fill_fallback"] = finfo["fill_bg_px"], finfo["fill_fallback"]
    if window is not None:
        out["sky_window_x_tract"], out["sky_window_y_tract"] = img["x0"] + window[1], img["y0"] + window[0]

    # Masking decision: ellipticity offset before / after, in the shape band.
    weight = (~np.any(nod, axis=0)).astype(np.int32)
    m0 = adaptive_moments(img["flux"][box][ib], weight, (xc, yc))
    m1 = adaptive_moments(flux[ib], weight, (xc, yc))
    out.update(e1_before=m0["e1"], e2_before=m0["e2"], e1=m1["e1"], e2=m1["e2"], sigma_hsm=m1["sigma"],
               shape_ok=bool(m0["ok"] and m1["ok"]))
    out["delta_e_mask"] = delta_e(m0, m1) if out["shape_ok"] else np.nan
    # Shape measurement never selects: a failed measurement does not reject the stamp.
    out["mask_pass"] = bool(not np.isfinite(out["delta_e_mask"]) or out["delta_e_mask"] <= cc["delta_e_max"])

    # Local depth: median sky variance (pixels neither detected nor unexposed), 5-sigma limiting magnitude for a
    # point source the size of the PSF.
    det = masks.bitmask(bits, ["DETECTED", "NO_DATA"])
    for k, band in enumerate(cfg["bands"]):
        sky = (mbox[k] & det) == 0
        v = float(np.median(img["var"][box][k][sky])) if sky.any() else np.nan
        s_pix = float(getattr(row, f"psf_sigma_{band}")) / cfg["pixel_scale"]
        out[f"sky_var_{band}"] = v
        out[f"depth5_{band}"] = NJY_ZEROPOINT - 2.5 * np.log10(5.0 * np.sqrt(4 * np.pi * s_pix ** 2 * v))

    # Cut 8: diagnostic stamp twice as large, masked the same way, shape measured in two circular apertures.
    nd = cc["diag_px"]
    dox, doy = ix - dhalf, iy - dhalf
    diag = None
    out["cut8_evaluated"] = False
    if 0 <= dox and dox + nd <= W and 0 <= doy and doy + nd <= H:
        dneed = make_need(nd, dox, doy)
        dflux, _, dbits, dinfo = do_fill(nd, dox, doy, dneed)
        dxc, dyc = x - dox, y - doy
        dok = ((dbits[ib] & nodata) == 0)
        r_in, r_out = cc["aperture_radii"]
        ma = adaptive_moments(dflux[ib], circular_weight((nd, nd), dxc, dyc, r_in) * dok, (dxc, dyc))
        mb = adaptive_moments(dflux[ib], circular_weight((nd, nd), dxc, dyc, r_out) * dok, (dxc, dyc))
        out["cut8_value"] = delta_e(ma, mb) if (ma["ok"] and mb["ok"]) else np.nan
        out["cut8_evaluated"] = bool(np.isfinite(out["cut8_value"]))
        out["diag_sky_fill_bad_frac"] = dinfo["bad_frac"]
        diag = dict(diag_flux=dflux[ib].astype(np.float32).ravel(), diag_need=dneed.ravel())
    out["cut8_pass"] = bool(not out["cut8_evaluated"] or out["cut8_value"] <= cc["delta_e_max"])

    with np.errstate(divide="ignore"):
        ivar = np.where((var > 0) & ((mbits & nodata) == 0), 1.0 / var, 0.0).astype(np.float32)
    arrays = dict(object_id=row.object_id,
                  flux_raw=img["flux"][box].astype(np.float32).ravel(),
                  flux=flux.astype(np.float32).ravel(), 
                  ivar=ivar.ravel(), 
                  maskbits=mbits.astype(np.int32).ravel(),
                  variance=var.astype(np.float32).ravel(),
                  companion_mask=need.ravel())
    if psf is not None:
        arrays["psf"] = psf.astype(np.float32).ravel()
    if diag:
        arrays.update(diag)
    return out, arrays


def patch_files_path(cfg, kind, tract, patch, suffix="parquet"):
    """<working folder>/tables_and_stamps/patch_files/<kind>_<tract>_<patch>.<suffix>"""
    return cfg.data(TABLES_DIR, "patch_files", f"{kind}_{tract}_{patch}.{suffix}")


def patch_list(cfg, cat):
    """The (tract, patch) pairs to process: pixels.patches if given, else every patch with catalogue objects."""
    given = cfg["pixels"].get("patches")
    if given:
        return [(int(t), int(p)) for t, p in given]
    return sorted({(int(t), int(p)) for t, p in zip(cat["tract"], cat["patch"])})


# Version of what the patch files hold. Bump it in any commit that adds, removes or redefines a column of the
# table_* files or an array of the stamps_* files (a new cut, a changed definition, a new mask bit): patch files
# written by an older version are then recomputed instead of being silently reused.
#   1  "ok" marker, before the fingerprint (any done marker that is not JSON counts as 1)
#   2  fill cut (fill_pass, masked_fraction_in_ellipse), FILLED_SKY bit, INEXACT_PSF columns
#   3  masking.method "dilation", masking.fill "gaussian" / "shuffle" (columns fill_bg_px, fill_fallback)
STAMPS_FORMAT = 3


def _stamps_input_paths(cfg):
    """Files of the working folder that the stamps step reads (written by SelectSources' steps)."""
    return {"catalog": cfg.data(TABLES_DIR, "catalog.parquet", makedirs=False),
            "rubin_objects": cfg.data(RUBIN_DIR, "catalog", "object_box.parquet", makedirs=False),
            "copaings_lsst": copaings_dir(cfg) / "catalogs" / "lsst.parquet"}


def _sha256(path, chunk=1 << 24):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def stamps_params(cfg):
    """
    Fingerprint of the stamps patch files: everything run_patch depends on apart from the coadd pixels, which are
    identified by the Butler repo and collections (or the SODA source). It includes the content hash of the input
    catalogues, so a SelectSources re-run that changes them invalidates the patch files. Stored in the `done`
    marker; a patch whose marker differs is recomputed. The patch list is left out: adding a patch must not
    recompute the others. Returned in its JSON round-trip form, so it compares equal to a marker read back.
    """
    pixels = {k: v for k, v in dict(cfg["pixels"]).items() if k != "patches"}
    inputs = {name: (_sha256(p) if p.exists() else None) for name, p in _stamps_input_paths(cfg).items()}
    params = dict(format=STAMPS_FORMAT, bands=list(cfg["bands"]), pixel_scale=float(cfg["pixel_scale"]),
                  psf_px=int(cfg["psf_px"]), cuts=dict(cfg["cuts"]), masking=dict(cfg["masking"]),
                  targets=(cfg.raw.get("stamps") or {}).get("targets", "isolated"), pixels=pixels,
                  butler=cfg.raw.get("butler"), inputs=inputs)
    return json.loads(json.dumps(params, sort_keys=True, default=str))


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def marker_differences(done, params):
    """
    Why the patch files behind the `done` marker cannot be reused with `params`: [] if they can, else readable
    differences ("key: old -> new"). A marker that is not a JSON object (the old "ok" marker) never matches.
    """
    try:
        old = json.loads(done.read_text())
    except FileNotFoundError:
        return ["no done marker"]
    except ValueError:
        old = None
    if not isinstance(old, dict):
        return [f"format: 1 (marker without a fingerprint) -> {params['format']}"]
    a, b = _flatten(old), _flatten(params)
    return [f"{k}: {a.get(k, 'absent')} -> {b.get(k, 'absent')}"
            for k in sorted(set(a) | set(b)) if a.get(k, "absent") != b.get(k, "absent")]


def run(cfg):
    """Cut the stamps patch by patch. Each patch writes three patch files and, last, a `done` marker holding the
    fingerprint of the run (stamps_params). A patch whose marker matches the current fingerprint is skipped, so an
    interrupted run resumes where it stopped; a patch made with other settings, other input catalogues or an older
    STAMPS_FORMAT is recomputed. Delete the done marker to force a recompute."""
    cat = pd.read_parquet(cfg.data(TABLES_DIR, "catalog.parquet"))
    patches = patch_list(cfg, cat)
    log(f"stamps: {len(patches)} patch(es): {', '.join(f'{t}/{p}' for t, p in patches)}")
    params = stamps_params(cfg)
    for n_done, (tract, patch) in enumerate(patches):
        done = patch_files_path(cfg, "done", tract, patch, "txt")
        if done.exists():
            diff = marker_differences(done, params)
            if not diff:
                log(f"patch {tract}/{patch}: already done with the same settings and inputs, skipped")
                continue
            shown = diff if len(diff) <= 10 else diff[:10] + [f"... and {len(diff) - 10} more"]
            log(f"patch {tract}/{patch}: patch files made with other settings or inputs, recomputing:\n    "
                + "\n    ".join(shown))
            done.unlink()               # while recomputing, the old files must not count as complete
        log(f"patch {tract}/{patch} ({n_done + 1} of {len(patches)}): loading the coadds")
        t0 = time.monotonic()
        img = load_images(cfg, tract, patch)
        log(f"patch {tract}/{patch}: coadds loaded ({elapsed_since(t0)})")
        table, stamps_df, info = run_patch(cfg, img, cat, tract, patch)
        log(f"patch {tract}/{patch}: writing the patch files")
        table.to_parquet(patch_files_path(cfg, "table", tract, patch), index=False)
        stamps_df.to_parquet(patch_files_path(cfg, "stamps", tract, patch), index=False)
        with open(patch_files_path(cfg, "stamps", tract, patch, "json"), "w") as f:
            json.dump(info, f, indent=2)
        # Written last: its presence means the three files are complete, its content says what made them.
        done.write_text(json.dumps(params, indent=1, sort_keys=True) + "\n")
        log(f"patch {tract}/{patch}: done ({elapsed_since(t0)} in total)")
        del img


def run_patch(cfg, img, cat, tract, patch):
    """Process the targets of one patch. Returns (table, stamps, info):
    table   the catalogue rows of this patch, with the pixel-cut columns of the targets
    stamps  one row per target that fits in the image: the pixel arrays, flattened
    info    bands, sizes and mask-plane bits needed to read the arrays back
    """
    cc = cfg["cuts"]
    in_patch = (cat["tract"] == tract) & (cat["patch"] == patch)
    # Targets: the Euclid-isolated objects (cuts 1 and 2), or every object of the patch with stamps.targets: all
    # (for evaluation on real objects, including blends).
    if (cfg.raw.get("stamps") or {}).get("targets", "isolated") == "all":
        targets = cat[in_patch]
    else:
        targets = cat[in_patch & cat["cut1_pass"] & cat["cut2_pass"]]

    rubin, euclid = companions(cfg, img, cat)
    log(f"patch {tract}/{patch}: companions read ({len(rubin):,} Rubin, {len(euclid):,} Euclid)")
    unusable = masks.bitmask(img["bits"], ["DETECTED", "NO_DATA"] + list(cc["bad_planes"]))
    banks = {n: SkyBank(img, unusable, n) for n in (cc["stamp_px"], cc["diag_px"])}
    log(f"patch {tract}/{patch}: empty-sky banks built")
    rows, arrays = [], []
    progress = Progress(len(targets), f"patch {tract}/{patch} targets")
    for row in targets.itertuples(index=False):
        rng = np.random.default_rng([int(cc["seed"]), int(row.object_id) & 0x7FFFFFFF])
        out, arr = process_target(row, img, cfg, rubin, euclid, banks, rng)
        rows.append(out)
        if arr is not None:
            arrays.append(arr)
        progress.update()
    res = pd.DataFrame(rows) if rows else pd.DataFrame({"object_id": pd.Series([], dtype="int64")})

    # This patch's catalogue rows; pixel columns are empty for the objects that were not targets.
    table = cat[in_patch].merge(res, on="object_id", how="left")
    table["pixel_target"] = table["object_id"].isin(res["object_id"])
    if "in_region" not in table:
        table["in_region"] = False
    table["in_region"] = table["in_region"].astype("boolean").fillna(False).astype(bool)

    st = pd.DataFrame(arrays)
    st.attrs = {}
    info = dict(bands=list(cfg["bands"]), stamp_px=int(cc["stamp_px"]), diag_px=int(cc["diag_px"]),
                psf_px=int(cfg["psf_px"]) if "psf" in img else None, plane_bits=img["bits"],
                filled_bit=masks.FILLED_BIT, tract=int(tract), patch=int(patch), x0=int(img["x0"]),
                y0=int(img["y0"]))

    t = table[table["in_region"]]
    msg = {k: int(t[f"{k}_pass"].sum()) for k in ("cut3", "cut4", "cut5", "cut6", "cut7", "cut8", "mask")
           if f"{k}_pass" in t}
    if "shape_ok" in t:
        msg["shape_failed"] = int((~t["shape_ok"].astype("boolean").fillna(False)).sum())
    log(f"patch {tract}/{patch}: targets {len(targets):,}; in region {len(t):,}; passing: {msg}")
    return table, st, info


def split_of(tract, patch, split_cfg, x_tract=None, y_tract=None):
    """Train / validation / test split of an object: 0 train, 1 validation, 2 test.

    The split is a hash of the sky region, never of the object, because neighbours share PSF, depth and
    artefacts. split_cfg:
      train, val, test   fractions (test = the rest)
      seed               changes the drawing
      unit               "patch" (default): one split per patch, for the full field;
                         "block": square blocks of block_px tract pixels (default 600 = 2 arcmin), so that a single
                         patch still provides all three splits during development
    """
    import hashlib
    unit = split_cfg.get("unit", "patch")
    if unit == "patch":
        key = f"{split_cfg['seed']}:{tract}:{patch}"
    elif unit == "block":
        if x_tract is None or y_tract is None:
            raise ValueError("split unit 'block' needs the tract-pixel position")
        b = int(split_cfg.get("block_px", 600))
        key = f"{split_cfg['seed']}:{tract}:{int(x_tract) // b}:{int(y_tract) // b}"
    else:
        raise ValueError(f"split.unit must be 'patch' or 'block', got {unit!r}")
    u = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 0 if u < split_cfg["train"] else 1 if u < split_cfg["train"] + split_cfg["val"] else 2
