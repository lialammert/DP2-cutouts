# Lia Lammert

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation, binary_opening, gaussian_filter, label
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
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

# def extract_target_footprint(
#     detected_mask: np.ndarray,
#     cx: int,
#     cy: int,
#     search_radius: int = 2,
# ) -> np.ndarray:
#     """8-connected component of DETECTED containing (cx, cy)."""
#     labeled, _ = label(detected_mask, structure=np.ones((3, 3), dtype=int))
#     ny, nx = detected_mask.shape

#     target_label = 0
#     if 0 <= cy < ny and 0 <= cx < nx and labeled[cy, cx] > 0:
#         target_label = int(labeled[cy, cx])
#     else:
#         y0, y1 = max(0, cy - search_radius), min(ny, cy + search_radius + 1)
#         x0, x1 = max(0, cx - search_radius), min(nx, cx + search_radius + 1)
#         sub = labeled[y0:y1, x0:x1]
#         nonzero = sub[sub > 0]
#         if nonzero.size > 0:
#             target_label = int(nonzero[0])

#     return (labeled == target_label) if target_label > 0 else np.zeros_like(detected_mask, dtype=bool)

def extract_target_footprint(
    image_shape: tuple,
    cx: int,
    cy: int,
    shape_xx: float,
    shape_yy: float,
    shape_xy: float,
    scale: float = 3.0,
    n_iter: int = 2,
) -> np.ndarray:

    ny, nx = image_shape
    yy, xx = np.ogrid[:ny, :nx]
    dx = xx - cx
    dy = yy - cy
    det = shape_xx * shape_yy - shape_xy**2
    if det <= 0:
        return np.zeros(image_shape, dtype=bool)
    r2 = (shape_yy * dx**2 - 2 * shape_xy * dx * dy + shape_xx * dy**2) / det
    ellipse = r2 <= scale**2
    return binary_dilation(ellipse, iterations=n_iter)


def decode_mask_planes(mask_data: np.ndarray, plane_bits: dict[str, int]) -> dict[str, np.ndarray]:
    """Decode an int32 bitmask array into boolean arrays per plane."""
    return {name: (mask_data & bit_val) > 0 for name, bit_val in plane_bits.items()}

def make_segmap(
    detected: np.ndarray,
    target_fp: np.ndarray,
) -> np.ndarray:
    """Return segmentation map: 0 = sky, 1 = target, 2 = neighbours."""

    detected = detected.astype(bool)
    target_fp = target_fp.astype(bool)
    exclusion_fp = binary_dilation(target_fp,iterations=3)

    segmap = np.zeros_like(target_fp, dtype=np.int32)

    # Neighbour detections, excluding the target footprint
    neighbours = detected.astype(bool) & ~exclusion_fp.astype(bool)

    segmap[neighbours] = 2
    segmap[target_fp] = 1

    overlap_fraction = (np.sum(target_fp & neighbours) /  np.sum(target_fp))

    return segmap, overlap_fraction

def find_sky_window(
    size,
    image_shape,
    euclid_x,
    euclid_y,
    radius=8,
    target_origin=None,
    margin=2,
    seed=None,
):
    ny, nx = image_shape
    yy, xx = np.ogrid[:ny, :nx]
    bad = np.zeros((ny, nx), dtype=bool)
    # Exclude circular regions around Euclid detections
    for x, y in zip(euclid_x, euclid_y):
        bad |= (xx - x)**2 + (yy - y)**2 <= radius**2
    # Add a safety margin around detections
    bad = binary_dilation(bad, iterations=margin)

    # Exclude target cutout
    if target_origin is not None:
        ox, oy = target_origin
        bad[oy:oy+size, ox:ox+size] = True

    # Find clean square patches
    integral = np.pad(bad.astype(int), ((1, 0), (1, 0)))
    integral = integral.cumsum(axis=0).cumsum(axis=1)

    sums = (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )

    candidates = np.argwhere(sums == 0)

    if len(candidates) == 0:
        return None

    rng = np.random.default_rng(seed)
    r, c = candidates[rng.integers(len(candidates))]

    return int(r), int(c)

def mask_neighbors(
    image_arr: np.ndarray,
    segmap: np.ndarray,
    full_image: np.ndarray,
    window: tuple,
    n_iter: int = 0,
) -> tuple[np.ndarray, np.ndarray]:

    if window is None:
        raise ValueError("No clean sky window was found.")
    cleaned_img = image_arr.copy()
    neighbors = segmap == 2
    # if n_iter > 0:
    #     neighbors = binary_dilation(neighbors, iterations=n_iter)
    # Extract donor patch from the full image
    r, c = window
    size_y, size_x = image_arr.shape

    donor = full_image[r:r + size_y, c:c + size_x]
    if donor.shape != image_arr.shape:
        raise ValueError(
            f"Donor shape {donor.shape} does not match "
            f"target shape {image_arr.shape}"
        )

    cleaned_img[neighbors] = donor[neighbors]
    cleaned_seg = (segmap == 1).astype(np.int32)

    return cleaned_img, cleaned_seg


def plot_masking_pipeline_steps(
    img: np.ndarray,
    segmap: np.ndarray,
    n_iter: int = 5,
    shuffle: bool = False,
    seed: int = 42,
    colormap: str = "magma",
) -> dict:
    """Visualize every intermediate step of neighbor masking + residual map."""
    rng = np.random.default_rng(seed)
    sources = binary_dilation(segmap > 0, iterations=n_iter)
    background_mask = ~sources
    central_source = binary_dilation(segmap == 1, iterations=n_iter)
    neighbors_to_mask = sources & (~central_source)

    cleaned_img = img.copy()
    if np.any(neighbors_to_mask):
        if shuffle and np.any(background_mask):
            cleaned_img[neighbors_to_mask] = rng.choice(
                img[background_mask], size=int(neighbors_to_mask.sum())
            )
        else:
            bg_std = float(np.nanstd(img[background_mask])) if np.any(background_mask) else float(np.nanstd(img))
            noise = rng.normal(loc=0.0, scale=bg_std, size=img.shape)
            cleaned_img[neighbors_to_mask] = noise[neighbors_to_mask]

    residual = img - cleaned_img

    # Shared stretch for flux panels
    img_norm = simple_norm(img, stretch="asinh", asinh_a=0.1, percent=99.0)
    seg_cmap = ListedColormap(["#111111", "#3476e8", "#bc58ea"])
    seg_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], seg_cmap.N)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5), tight_layout=True)

    # Row 1: Raw input -> Raw segmap -> Dilated masks overlay
    axes[0, 0].imshow(img, origin="lower", norm=img_norm, cmap=colormap)
    axes[0, 0].set_title("1. Original Stamp")

    axes[0, 1].imshow(segmap, origin="lower", norm=seg_norm, cmap=seg_cmap)
    axes[0, 1].set_title("2. Segmap (1=Target, 2=Neighbors)")

    axes[0, 2].imshow(img, origin="lower", norm=img_norm, cmap="gray")
    axes[0, 2].contour(central_source, levels=[0.5], colors="#3476e8", linewidths=1.5)
    axes[0, 2].contour(neighbors_to_mask, levels=[0.5], colors="#bc58ea", linewidths=1.5)
    axes[0, 2].set_title(f"3. Dilated Zones (n_iter={n_iter})\nBlue=Protected, Purple=Replaced")

    # Row 2: Cleaned output -> Residual removed flux -> Sky/Target pixel histogram
    axes[1, 0].imshow(cleaned_img, origin="lower", norm=img_norm, cmap=colormap)
    axes[1, 0].set_title("4. Cleaned Stamp")

    res_lim = np.nanpercentile(np.abs(residual), 99.5) or 1.0
    axes[1, 1].imshow(residual, origin="lower", vmin=-res_lim, vmax=res_lim, cmap="RdBu_r")
    axes[1, 1].set_title("5. Removed Flux (Original - Cleaned)")

    # Distribution check: sky pixels vs. replaced neighbor pixels
    if np.any(background_mask) and np.any(neighbors_to_mask):
        bins = np.linspace(
            np.nanpercentile(img[background_mask], 0.5),
            np.nanpercentile(img[background_mask], 99.5),
            35,
        )
        axes[1, 2].hist(img[background_mask], bins=bins, density=True, alpha=0.6, label="True Sky", color="#4c72b0")
        axes[1, 2].hist(cleaned_img[neighbors_to_mask], bins=bins, density=True, alpha=0.6, label="Replaced Zone", color="#ff7f0e")
        axes[1, 2].legend(frameon=False, fontsize=9)
    axes[1, 2].set_title("6. Noise Distribution Match")

    for ax in axes.flatten()[:5]:
        ax.set_axis_off()

    plt.show()

    return {
        "n_target_px": int((segmap == 1).sum()),
        "n_neighbor_px": int((segmap == 2).sum()),
        "n_replaced_px": int(neighbors_to_mask.sum()),
        "n_sky_px": int(background_mask.sum()),
        "sky_std": float(np.nanstd(img[background_mask])) if np.any(background_mask) else np.nan,
        "replaced_std": float(np.nanstd(cleaned_img[neighbors_to_mask])) if np.any(neighbors_to_mask) else np.nan,
        "flux_removed": float(np.nansum(residual)),
    }