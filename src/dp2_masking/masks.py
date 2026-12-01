# Lia Lammert

import numpy as np
from astropy.io import fits
from scipy.ndimage import label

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