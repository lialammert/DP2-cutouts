# Lia Lammert

import io
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

import astropy.units as u
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from .masks import decode_mask_planes, extract_mask_plane_mapping, extract_target_footprint
from .sia_soda import (
    PIXEL_SCALE_ARCSEC,
    SharedRateLimiter,
    fetch_full_patch_hdul,
    fetch_soda_cutout_bytes,
    make_session,
    prefetch_datalinks,
)


def _slice_and_package_row(
    row: pd.Series,
    band: str,
    img_hdu: fits.ImageHDU,
    mask_hdu: fits.ImageHDU,
    wcs: WCS,
    plane_bits: dict[str, int],
    cutout_pix: int,
) -> dict:
    """Slice cutout_pix x cutout_pix around (coord_ra, coord_dec) and build Parquet record."""
    ra_deg = float(row["coord_ra"])
    dec_deg = float(row["coord_dec"])
    x_pix, y_pix = wcs.world_to_pixel(SkyCoord(ra_deg * u.deg, dec_deg * u.deg))
    xy_cx, xy_cy = int(round(float(x_pix))), int(round(float(y_pix)))

    ny, nx = img_hdu.data.shape
    half = cutout_pix // 2
    x_min = max(0, xy_cx - half)
    x_max = min(nx, x_min + cutout_pix)
    y_min = max(0, xy_cy - half)
    y_max = min(ny, y_min + cutout_pix)

    image_arr = np.asarray(img_hdu.data[y_min:y_max, x_min:x_max], dtype=np.float32)
    raw_mask_arr = np.asarray(mask_hdu.data[y_min:y_max, x_min:x_max], dtype=np.int32)
    all_planes = decode_mask_planes(raw_mask_arr, plane_bits)

    cx = xy_cx - x_min
    cy = xy_cy - y_min

    if "DETECTED" in all_planes:
        target_fp = extract_target_footprint(all_planes["DETECTED"], cx, cy)
        segmap = np.zeros_like(all_planes["DETECTED"], dtype=np.int32)
        segmap[all_planes["DETECTED"]] = 2
        segmap[target_fp] = 1
        # all_planes["NEIGHBORS"] = all_planes["DETECTED"] & ~target_fp
    else:
        # target_fp = np.zeros_like(image_arr, dtype=bool)
        segmap = np.zeros_like(image_arr, dtype=np.int32)
        # all_planes["NEIGHBORS"] = np.zeros_like(image_arr, dtype=bool)

    plane_stats = {}
    for name, pmask in all_planes.items():
        x0, x1 = max(0, cx - 1), min(pmask.shape[1], cx + 2)
        y0, y1 = max(0, cy - 1), min(pmask.shape[0], cy + 2)
        plane_stats[f"{band}_mask_{name}_npx"] = int(pmask.sum())
        plane_stats[f"{band}_mask_{name}_3x3"] = bool(np.any(pmask[y0:y1, x0:x1]))

    return {
        "objectId": int(row["objectId"]),
        f"{band}_shape": list(image_arr.shape),
        f"{band}_center_xy": [int(cx), int(cy)],
        f"{band}_image": image_arr.ravel().tolist(),
        f"{band}_mask": raw_mask_arr.ravel().tolist(),
        # f"{band}_target_footprint": target_fp.ravel().tolist(),
        # f"{band}_neighbor_mask": all_planes["NEIGHBORS"].ravel().tolist(),
        f"{band}_segmap": segmap.ravel().tolist(),
        f"{band}_mask_plane_bits": json.dumps(plane_bits),
        **plane_stats,
    }


def save_cutouts_parquet(
    cfg: dict,
    df: pd.DataFrame,
    bands: str | list[str],
    output_path: str | Path,
    cutout_pix: int = 59,
    mode: Literal["sequential", "parallel", "full_patch"] = "sequential",
    max_workers: int = 2,
    requests_per_sec: float = 2.0,
) -> pd.DataFrame:
    """
    Build cutouts and masks across `bands` using one of three strategies:
      - 'sequential': 1 worker, cached DataLink + 429 retry (best for < 100 objects)
      - 'parallel':   2 workers + SharedRateLimiter (best for 100-500 objects across many patches)
      - 'full_patch': Downloads full patch FITS once per (tract, patch, band) & slices locally
                      (best for dense catalogs inside a few patches)
    """
    rc = cfg["rubin"]
    band_list = [bands] if isinstance(bands, str) else list(bands)
    sia_url = rc.get("sia_url") or rc["tap_url"].replace("/tap", "/sia")

    pool_size = max_workers if mode == "parallel" else 2
    s = make_session(rc["token_file"], pool_size=pool_size)
    dl_cache = prefetch_datalinks(s, sia_url, df, band_list)
    radius_deg = 0.5 * (cutout_pix + 12) * PIXEL_SCALE_ARCSEC / 3600.0

    merged = df.copy()

    for band in band_list:
        records = []

        if mode == "full_patch":
            for (tract, patch), group in df.groupby(["tract", "patch"]):
                dl = dl_cache[(int(tract), int(patch), band)]
                with fetch_full_patch_hdul(s, dl) as hdul:
                    img_hdu = hdul["IMAGE"]
                    mask_hdu = hdul["MASK"]
                    wcs = WCS(img_hdu.header)
                    plane_bits = extract_mask_plane_mapping(mask_hdu)
                    for _, row in group.iterrows():
                        records.append(
                            _slice_and_package_row(row, band, img_hdu, mask_hdu, wcs, plane_bits, cutout_pix)
                        )

        else:
            limiter = SharedRateLimiter(requests_per_sec=requests_per_sec) if mode == "parallel" else None
            workers = max_workers if mode == "parallel" else 1

            def _fetch_one(row: pd.Series) -> dict:
                dl = dl_cache[(int(row["tract"]), int(row["patch"]), band)]
                raw = fetch_soda_cutout_bytes(
                    s, dl, float(row["coord_ra"]), float(row["coord_dec"]), radius_deg, limiter=limiter
                )
                with fits.open(io.BytesIO(raw)) as hdul:
                    img_hdu = hdul["IMAGE"]
                    mask_hdu = hdul["MASK"]
                    wcs = WCS(img_hdu.header)
                    plane_bits = extract_mask_plane_mapping(mask_hdu)
                    return _slice_and_package_row(row, band, img_hdu, mask_hdu, wcs, plane_bits, cutout_pix)

            if workers == 1:
                for _, row in df.iterrows():
                    records.append(_fetch_one(row))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_fetch_one, row) for _, row in df.iterrows()]
                    for fut in as_completed(futures):
                        records.append(fut.result())

        merged = merged.merge(pd.DataFrame(records), on="objectId", how="inner")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(merged, preserve_index=False), output_path, compression="zstd")
    return merged