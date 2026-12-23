# Lia Lammert

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import binary_dilation, distance_transform_edt
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from astropy.table import Row
from astropy.visualization import simple_norm
from sklearn import neighbors

FLAG_TO_PLANE = {
    "no_data": "NO_DATA",
    "nodata": "NO_DATA",
    "interpolated": "INTERPOLATED",
    "cr": "COSMIC_RAY",
    "cosmic": "COSMIC_RAY",
    "saturated": "SATURATED",
    "edge": "DETECTION_EDGE",
    "clipped": "CLIPPED",
    "rejected": "REJECTED",
    "inexact_psf": "INEXACT_PSF",
    "inexactpsf": "INEXACT_PSF",
}


def extract_mask_plane_mapping(mask_hdu: fits.ImageHDU) -> dict[str, int]:
    """Return {'NO_DATA': 1, ..., 'DETECTED': 128, ...} from MSKN#### / MSKM#### cards."""
    hdr = mask_hdu.header
    return {
        str(val).strip(): int(hdr[f"MSKM{key[4:]}"])
        for key, val in hdr.items()
        if key.startswith("MSKN")
    }


def decode_mask_planes(mask_data: np.ndarray, plane_bits: dict[str, int]) -> dict[str, np.ndarray]:
    """Decode an int32 bitmask array into boolean arrays per plane."""
    return {name: (mask_data & bit_val) > 0 for name, bit_val in plane_bits.items()}


def extract_source_footprint(
    image_shape: tuple,
    cx: float,
    cy: float,
    shape_xx: float,
    shape_yy: float,
    shape_xy: float,
    scale: float = 3.0,
    search_radius: int = 2,
) -> np.ndarray:
    """
    Construct an elliptical footprint from second moments.
    Returns a Boolean image mask. An invalid shape produces an all-False mask.
    """

    ny, nx = image_shape

    # Validate centroid
    if not np.all(np.isfinite([cx, cy])):
        return np.zeros(image_shape, dtype=bool)

    if not (0 <= cx < nx and 0 <= cy < ny):
        print(
            f"Centroid outside image: cx={cx}, cy={cy}, "
            f"image_shape={image_shape}"
        )

    values = [shape_xx, shape_yy, shape_xy, scale]

    if not np.all(np.isfinite(values)) or scale <= 0:
        return np.zeros(image_shape, dtype=bool)

    det = shape_xx * shape_yy - shape_xy**2

    # Require a positive-definite covariance matrix
    values = [shape_xx, shape_yy, shape_xy, scale]

    if not np.all(np.isfinite(values)) or scale <= 0:
        return np.zeros(image_shape, dtype=bool)

    det = shape_xx * shape_yy - shape_xy**2

    if shape_xx <= 0 or shape_yy <= 0 or det <= 0:
        print(
            f"Invalid moments: "
            f"xx={shape_xx}, yy={shape_yy}, "
            f"xy={shape_xy}, det={det}"
        )
        return np.zeros(image_shape, dtype=bool)

    yy, xx = np.ogrid[:ny, :nx]

    dx = xx - cx
    dy = yy - cy

    r2 = (
        shape_yy * dx**2
        - 2 * shape_xy * dx * dy
        + shape_xx * dy**2
    ) / det

    return r2 <= scale**2


def get_sersic_ellipse(tab, arcsec_per_pix):
    """
    Calculate Sérsic ellipse parameters.
    Applies the documented 2*ln(2) correction to both axes.

    Returns:
        r_major_pix: major-axis radius in pixels
        ba: minor/major axis ratio
        pa: position angle in degrees
    """

    correction = 2 * np.log(2)

    try:
        rx = float(tab["sersic_reff_x"].iloc[0]) * correction
        ry = float(tab["sersic_reff_y"].iloc[0]) * correction
        rho = float(tab["sersic_rho"].iloc[0])
    except (KeyError, IndexError, TypeError, ValueError):
        return None

    values = [rx, ry, rho, arcsec_per_pix]

    if not np.all(np.isfinite(values)):
        return None

    if rx <= 0 or ry <= 0:
        return None

    if abs(rho) >= 1 or arcsec_per_pix <= 0:
        return None

    covariance = np.array([
        [rx**2, rho * rx * ry],
        [rho * rx * ry, ry**2],
    ])

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    if np.any(eigenvalues <= 0):
        return None

    # Sort eigenvalues from largest to smallest
    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    r_major_arcsec = np.sqrt(eigenvalues[0])
    r_minor_arcsec = np.sqrt(eigenvalues[1])

    ba = r_minor_arcsec / r_major_arcsec

    major_vector = eigenvectors[:, 0]

    pa = np.degrees(
        np.arctan2(major_vector[1], major_vector[0])
    )

    r_major_pix = r_major_arcsec / arcsec_per_pix

    return r_major_pix, ba, pa


def ellipse_footprint(
    image_shape,
    cx,
    cy,
    a_pix,
    ba,
    pa_deg,
    scale=3.0,
):
    """
    Construct an elliptical footprint.

    a_pix: semi-major effective radius in pixels
    ba: minor/major axis ratio
    pa_deg: position angle in degrees
    scale: multiplier applied to both axes
    """

    values = np.asarray(
        [cx, cy, a_pix, ba, pa_deg, scale],
        dtype=float,
    )

    if not np.all(np.isfinite(values)):
        return np.zeros(image_shape, dtype=bool)

    if a_pix <= 0 or ba <= 0 or ba > 1 or scale <= 0:
        return np.zeros(image_shape, dtype=bool)

    yy, xx = np.ogrid[:image_shape[0], :image_shape[1]]

    dx = xx - cx
    dy = yy - cy

    theta = np.deg2rad(pa_deg)

    xr = dx * np.cos(theta) + dy * np.sin(theta)
    yr = -dx * np.sin(theta) + dy * np.cos(theta)

    b_pix = a_pix * ba

    return (
        (xr / (scale * a_pix))**2
        + (yr / (scale * b_pix))**2
    ) <= 1

def circular_footprint(image_shape, cx, cy, radius_pix):
    ny, nx = image_shape
    yy, xx = np.ogrid[:ny, :nx]

    return (xx - cx)**2 + (yy - cy)**2 <= radius_pix**2


def build_source_footprint(
    source,
    image_shape,
    arcsec_per_pix,
    scale=3.0,
    allow_fallback=True,
):
    """
    Builds a boolean footprint using measured moments first,
    otherwise falls back to a Sérsic ellipse and finally a circular footprint.
    Only applied to companions, not the target source.
    """

    shape_constructed = False

    # First choice: measured moments
    try:
        cx = float(source["cx"])
        cy = float(source["cy"])
        xx = float(source["shape_xx"])
        yy = float(source["shape_yy"])
        xy = float(source["shape_xy"])

        det = xx * yy - xy**2

        if not np.all(np.isfinite([cx, cy, xx, yy, xy])):
            reason = "non-finite values"

        elif xx <= 0 or yy <= 0 or det <= 0:
            reason = f"invalid covariance: xx={xx}, yy={yy}, det={det}"

        else:

            shape_constructed = True
            
            footprint = extract_source_footprint(
                image_shape=image_shape,
                cx=cx,
                cy=cy,
                shape_xx=xx,
                shape_yy=yy,
                shape_xy=xy,
                scale=scale,
            )

            if np.any(footprint):
                return footprint, "moments"

            reason = f"empty footprint: cx={cx}, cy={cy}"

    except (KeyError, TypeError, ValueError) as e:
        reason = f"moments exception: {e}"

    print(
        f"Moments failed for {source.get('objectId')}: {reason}"
    )

    # Second choice: Sérsic ellipse
    if allow_fallback:
        try:
            sersic_params = get_sersic_ellipse(
                pd.DataFrame([source]),
                arcsec_per_pix,
            )

            if sersic_params is not None:
                r_major, ba, pa = sersic_params

                footprint = ellipse_footprint(
                    image_shape=image_shape,
                    cx=float(source["cx"]),
                    cy=float(source["cy"]),
                    a_pix=r_major,
                    ba=ba,
                    pa_deg=pa,
                    scale=scale,
                )

                shape_constructed = True

                if np.any(footprint):
                    return footprint, "sersic"

        except (KeyError, TypeError, ValueError):
            pass

        # Third choice: circular fallback for companions
    if allow_fallback:
        try:
            cx = float(source["cx"])
            cy = float(source["cy"])

            if np.all(np.isfinite([cx, cy])):
                radius_pix = 5.0  # Initial value to validate

                footprint = circular_footprint(
                    image_shape=image_shape,
                    cx=cx,
                    cy=cy,
                    radius_pix=radius_pix,
                )

                if np.any(footprint):
                    return footprint, "circular"

        except (KeyError, TypeError, ValueError):
            pass

    if shape_constructed:
        return np.zeros(image_shape, dtype=bool), "outside_cutout"

    return np.zeros(image_shape, dtype=bool), "invalid"

# def build_source_footprint(
#     source,
#     image_shape,
#     arcsec_per_pix,
#     scale=3.0,
#     allow_fallback=True,
# ):
#     """
#     Builds a boolean footprint mask, using measured moments if valid, otherwise fallsback to Sersic ellipse.
#     """

#     # First choice: measured moments
#     # shape_valid = source.get("shape_valid", False)

#     # if pd.notna(shape_valid) and bool(shape_valid):
#     try:
#         footprint = extract_source_footprint(
#             image_shape=image_shape,
#             cx=float(source["cx"]),
#             cy=float(source["cy"]),
#             xx=float(source["shape_xx"]),
#             yy=float(source["shape_yy"]),
#             xy=float(source["shape_xy"]),
#             scale=scale,
#         )

#         if np.any(footprint):
#             return footprint, "moments"

#     except (KeyError, TypeError, ValueError):
#         pass

#     # Second choice: Sérsic ellipse
#     if allow_fallback:
#         try:
#             sersic_params = get_sersic_ellipse(
#                 pd.DataFrame([source]),
#                 arcsec_per_pix,
#             )

#             if sersic_params is not None:
#                 r_major, ba, pa = sersic_params

#                 footprint = ellipse_footprint(
#                     image_shape=image_shape,
#                     cx=float(source["cx"]),
#                     cy=float(source["cy"]),
#                     a_pix=r_major,
#                     ba=ba,
#                     pa_deg=pa,
#                     scale=scale,
#                 )

#                 if np.any(footprint):
#                     return footprint, "sersic"

#         except (KeyError, TypeError, ValueError):
#             pass

#     return np.zeros(image_shape, dtype=bool), "invalid"


def make_segmap(
    image_shape,
    target_id,
    detections,
    footprints,
):
    """
    Create a segmentation map.
    sky = 0, target = 1, companions = 2 and above
    """

    segmap = np.zeros(image_shape, dtype=np.int32)

    target_valid = (
        target_id in footprints
        and np.any(footprints[target_id])
    )

    # Add companions first
    label = 2

    for _, source in detections.iterrows():
        source_id = source["objectId"]

        if source_id == target_id:
            continue

        if source_id not in footprints:
            continue

        footprint = footprints[source_id]

        if not np.any(footprint):
            continue

        segmap[footprint & (segmap == 0)] = label
        label += 1

    # Add target last, so it has priority
    if target_valid:
        target_fp = footprints[target_id]
        segmap[target_fp] = 1

    if not np.any(segmap):
        return None, target_valid

    return segmap, target_valid



def final_segmap(
    image_arr,
    detections,
    target_id,
    arcsec_per_pix=0.2,
    scale=3.0,
    max_iterations=3,
    tolerance=0.01,
):
    """
    Build source footprints, create segmentation maps, dilate companion masks, and compute sky statistics.
    """

    image_arr = np.asarray(image_arr, dtype=float)
    image_shape = image_arr.shape

    footprints = {}
    footprint_methods = {}

    # 1. Build all source footprints

    for _, source in detections.iterrows():

        source_id = source["objectId"]
        is_target = source_id == target_id

        footprint, method = build_source_footprint(
            source=source,
            image_shape=image_shape,
            arcsec_per_pix=arcsec_per_pix,
            scale=scale,
            allow_fallback=not is_target,
        )
        print(
            f"source={source_id}, "
            f"method={method}, "
            f"n_pixels={int(footprint.sum()) if footprint is not None else 'None'}"
        )
        footprint_methods[source_id] = method

        if np.any(footprint):
            footprints[source_id] = footprint

    # 2. Check target and companion validity

    # target_valid = (
    #     target_id in footprints
    #     and np.any(footprints[target_id])
    # )

    target_fp = footprints.get(target_id)

    n_target_footprint_pixels = (
        int(np.count_nonzero(target_fp))
        if target_fp is not None
        else 0
    )

    target_valid = n_target_footprint_pixels > 0

    companion_rows = detections[
        detections["objectId"] != target_id
    ]

    invalid_companions = [
        source_id
        for source_id in companion_rows["objectId"]
        if footprint_methods.get(source_id) == "invalid"
    ]

    outside_cutout_companions = [
        source_id
        for source_id in companion_rows["objectId"]
        if footprint_methods.get(source_id) == "outside_cutout"
    ]

    n_invalid_companions = len(invalid_companions)
    n_outside_cutout_companions = len(outside_cutout_companions)

    result = {
        "detections": detections,
        "segmap": None,
        "weight_map": None,
        "clean_mask": None,
        "mask_valid": False,
        "target_footprint_valid": False,
        "target_footprint_pixels": n_target_footprint_pixels,
        "n_invalid_companions": n_invalid_companions,
        "all_companions_valid": n_invalid_companions == 0,
        "n_outside_cutout_companions": n_outside_cutout_companions,
        "all_valid": False,
        "overlap_fraction": None,
        "footprints": footprints,
        "footprint_methods": footprint_methods,
        "n_dilations": 0,
        "converged": False,
        "segmap_history": [],
        "sky_median": np.nan,
        "sky_std": np.nan,
    }

    # 3. If no target and no companions, return invalid

    if not footprints:
        return result

    # 4. Keep original footprints; dilate companions only

    original_footprints = {
        source_id: fp.copy()
        for source_id, fp in footprints.items()
    }

    structure = np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ], dtype=bool)

    segmap_history = []

    final_seg = None
    final_clean_mask = None
    final_weight_map = None

    current_footprints = {
        source_id: fp.copy()
        for source_id, fp in original_footprints.items()
    }

    previous_median = None
    previous_std = None
    converged = False

    for iteration in range(max_iterations + 1):

        if iteration > 0:
            current_footprints = {
                source_id: binary_dilation(
                    fp,
                    structure=structure,
                    iterations=1,
                )
                for source_id, fp in current_footprints.items()
            }

        segmap, _ = make_segmap(
            image_shape=image_shape,
            target_id=target_id,
            detections=detections,
            footprints=current_footprints,
        )

        if segmap is None:
            continue

        clean_mask = segmap == 0
        clean_pixels = image_arr[clean_mask & np.isfinite(image_arr)]
        n_clean = clean_pixels.size

        min_clean_pixels = 100
        if n_clean < min_clean_pixels:
            print(
                f"Stopping dilation: only {n_clean} clean pixels remain "
                f"(minimum required: {min_clean_pixels})"
            )
            break

        sky_median = float(np.median(clean_pixels))
        sky_std = float(
            1.4826 * np.median(
                np.abs(clean_pixels - sky_median)
            )
        )

        print(
            f"iteration={iteration}, "
            f"median={sky_median:.6g}, "
            f"std={sky_std:.6g}, "
            f"n_clean={n_clean}"
        )

        segmap_history.append({
            "iteration": iteration,
            "sky_median": sky_median,
            "sky_std": sky_std,
            "n_clean_pixels": int(n_clean),
        })

        final_seg = segmap
        final_clean_mask = clean_mask
        final_weight_map = clean_mask.astype(np.float32)

        # Check convergence
        if previous_median is not None:
            median_converged = (
                abs(sky_median - previous_median)
                <= tolerance * max(abs(previous_median), previous_std, 1e-10)
            )

            std_converged = (
                abs(sky_std - previous_std)
                <= tolerance * max(previous_std, 1e-10)
            )

            if median_converged and std_converged:
                converged = True
                print(f"Converged at iteration {iteration}")
                break

        previous_median = sky_median
        previous_std = sky_std

    # 6. Compute overlap fraction
    overlap_fraction = {}

    # Count how many original footprints cover each pixel
    n_owners = np.zeros(image_shape, dtype=np.int16)

    for footprint in original_footprints.values():
        n_owners += footprint.astype(np.int16)

    # Calculate the fraction of each source footprint that overlaps another
    for source_id, footprint in original_footprints.items():
        source_id = str(source_id)
        n_pixels = int(footprint.sum())

        if n_pixels == 0:
            overlap_fraction[source_id] = np.nan
            continue

        n_overlap = int((footprint & (n_owners > 1)).sum())

        overlap_fraction[source_id] = n_overlap / n_pixels

    footprint_methods_parquet = {
        str(source_id): method
        for source_id, method in footprint_methods.items()
    }

    overlap_fraction_parquet = (
        {
            str(source_id): fraction
            for source_id, fraction in overlap_fraction.items()
        }
        if overlap_fraction is not None
        else None
    )

    # 7. Final result

    result.update({
        "segmap": final_seg,
        "weight_map": final_weight_map,
        "clean_mask": final_clean_mask,
        "mask_valid": final_seg is not None,
        "target_footprint_valid": target_valid,
        "target_footprint_pixels": n_target_footprint_pixels,
        "n_invalid_companions": n_invalid_companions,
        "all_companions_valid": n_invalid_companions == 0,
        "n_outside_cutout_companions": n_outside_cutout_companions,
        "all_valid": target_valid and n_invalid_companions == 0,
        "overlap_fraction": overlap_fraction_parquet,
        "footprints": footprints,
        "footprint_methods": footprint_methods_parquet,
        "n_dilations": iteration,
        "converged": converged,
        "segmap_history": segmap_history,
        "sky_median": (
            segmap_history[-1]["sky_median"]
            if segmap_history else np.nan
        ),
        "sky_std": (
            segmap_history[-1]["sky_std"]
            if segmap_history else np.nan
        ),
    })

    return result



from scipy.ndimage import distance_transform_edt


def mask_neighbors(
    image_arr: np.ndarray,
    segmap: np.ndarray | None,
    variance_arr: np.ndarray,
    noise_arr: np.ndarray | None,
    method: str = "random",
    full_image: np.ndarray | None = None,
    origin: tuple[int, int] | None = None,
    background_size: int = 150,
    background_mask: np.ndarray | None = None,
    n_iter: int = 2,
    feather_sigma: float = 3.0,
    noise_factor: float = 0.0,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, str | None]:

    cleaned_img = np.array(image_arr, dtype=np.float32, copy=True)

    # No valid segmentation map
    if segmap is None:
        return cleaned_img, None, None, None

    cleaned_seg = np.array(segmap, dtype=np.int32, copy=True)
    weight_map = np.ones_like(cleaned_img, dtype=np.float32)

    if cleaned_seg.shape != cleaned_img.shape:
        raise ValueError("segmap and image_arr must have the same shape.")

    neighbor_mask = cleaned_seg > 1

    if n_iter > 0 and np.any(neighbor_mask):
        neighbor_mask &= cleaned_seg != 1
        cleaned_seg[neighbor_mask] = 2

    if not np.any(neighbor_mask):
        return cleaned_img, cleaned_seg, weight_map, None

    sky_pixels = cleaned_img[
        (cleaned_seg == 0) & np.isfinite(cleaned_img)
    ]

    sky_med = (
        float(np.median(sky_pixels))
        if sky_pixels.size > 0 else 0.0
    )

    original_img = cleaned_img.copy()
    replacement_img = cleaned_img.copy()

    # 1. LSST noise realization
    if noise_arr is not None:

        noise_arr = np.asarray(noise_arr, dtype=np.float32)

        if noise_arr.shape != cleaned_img.shape:
            raise ValueError(
                "noise_arr and image_arr must have the same shape."
            )

        noise_values = noise_arr[neighbor_mask]

        if not np.all(np.isfinite(noise_values)):
            raise ValueError(
                "Noise realization contains invalid values "
                "inside companion footprints."
            )

        replacement_img[neighbor_mask] = sky_med + noise_values

        replacement_method = "noise_realization"

    # 2. Gaussian noise fallback
    else:

        rng = np.random.default_rng(seed)

        valid_var = variance_arr[
            np.isfinite(variance_arr) & (variance_arr > 0)
        ]

        if valid_var.size == 0:
            raise ValueError(
                "No valid positive pixels in coadd VARIANCE plane."
            )

        sky_std = float(np.sqrt(np.median(valid_var))) * (
            1.0 + noise_factor
        )

        replacement_img[neighbor_mask] = rng.normal(
            loc=sky_med,
            scale=sky_std,
            size=int(neighbor_mask.sum()),
        ).astype(np.float32)

        replacement_method = "gaussian_noise"

    # 3. Feathering
    if feather_sigma > 0:
        distance = distance_transform_edt(neighbor_mask)
        alpha = np.clip((distance - 1.0) / feather_sigma, 0.0, 1.0)
        alpha = alpha**2 * (3.0 - 2.0 * alpha)

        cleaned_img[neighbor_mask] = (
            (1.0 - alpha[neighbor_mask]) * original_img[neighbor_mask]
            + alpha[neighbor_mask] * replacement_img[neighbor_mask]
        )
        weight_map[neighbor_mask] = (1.0 - alpha[neighbor_mask]).astype(np.float32)
    else:
        cleaned_img[neighbor_mask] = replacement_img[neighbor_mask]
        weight_map[neighbor_mask] = 0.0

    # Keep segmentation map as a hard mask
    cleaned_seg[neighbor_mask] = 0

    return cleaned_img, cleaned_seg, weight_map, replacement_method