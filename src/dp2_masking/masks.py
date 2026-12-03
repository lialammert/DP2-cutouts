# Lia Lammert

import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation
from scipy.ndimage import label
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from astropy.visualization import simple_norm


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


def make_segmap(detected: np.ndarray, target_fp: np.ndarray) -> np.ndarray:
    """Return segmentation map with 0 = sky, 1 = central galaxy, 2 = neighbors."""
    segmap = np.zeros_like(detected, dtype=np.int32)
    segmap[detected.astype(bool)] = 2
    segmap[target_fp.astype(bool)] = 1
    return segmap

def mask_neighbors(
    img: np.ndarray,
    segmap: np.ndarray,
    n_iter: int = 5,
    shuffle: bool = False,
    noise_factor: float = 0.0,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Replace neighbor pixels (segmap == 2) around the central galaxy (segmap == 1)
    with sky background noise, and return (cleaned_img, cleaned_segmap).
    """
    rng = np.random.default_rng(seed)
    masked_img = img.copy()

    # Dilate all detected sources vs. central target only
    sources = binary_dilation(segmap > 0, iterations=n_iter)
    background_mask = ~sources
    central_source = binary_dilation(segmap == 1, iterations=n_iter)

    # Dilated neighbor region excluding the dilated central target
    neighbors_to_mask = sources & (~central_source)

    if np.any(neighbors_to_mask):
        if shuffle and np.any(background_mask):
            masked_img[neighbors_to_mask] = rng.choice(
                img[background_mask], size=int(neighbors_to_mask.sum())
            )
        else:
            bg_std = float(np.nanstd(img[background_mask])) if np.any(background_mask) else float(np.nanstd(img))
            noise = rng.normal(loc=0.0, scale=bg_std, size=img.shape)
            masked_img[neighbors_to_mask] = noise[neighbors_to_mask]
            if noise_factor != 0:
                masked_img += noise_factor * rng.normal(loc=0.0, scale=bg_std, size=img.shape)

    # Cleaned segmentation map keeps only the central galaxy (1) and background (0)
    cleaned_seg = np.where(segmap == 1, 1, 0).astype(np.int32)
    return masked_img.astype(img.dtype), cleaned_seg


def extract_target_footprint(
    detected_mask: np.ndarray,
    cx: int,
    cy: int,
    search_radius: int = 2,
) -> np.ndarray:
    """8-connected component of DETECTED containing (cx, cy)."""
    labeled, _ = label(detected_mask, structure=np.ones((3, 3), dtype=int))
    ny, nx = detected_mask.shape

    target_label = 0
    if 0 <= cy < ny and 0 <= cx < nx and labeled[cy, cx] > 0:
        target_label = int(labeled[cy, cx])
    else:
        y0, y1 = max(0, cy - search_radius), min(ny, cy + search_radius + 1)
        x0, x1 = max(0, cx - search_radius), min(nx, cx + search_radius + 1)
        sub = labeled[y0:y1, x0:x1]
        nonzero = sub[sub > 0]
        if nonzero.size > 0:
            target_label = int(nonzero[0])

    return (labeled == target_label) if target_label > 0 else np.zeros_like(detected_mask, dtype=bool)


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