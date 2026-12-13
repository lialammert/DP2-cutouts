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
import pyvo
from tqdm import tqdm

from .masks import decode_mask_planes, extract_mask_plane_mapping, extract_target_footprint, make_segmap, find_sky_window, mask_neighbors
from .sia_soda import (
    PIXEL_SCALE_ARCSEC,
    SharedRateLimiter,
    fetch_full_patch_hdul,
    fetch_soda_cutout_bytes,
    make_session,
    prefetch_datalinks,
)

ALL_BANDS = "ugrizy"

def _slice_and_package_row(
    row: pd.Series,
    band: str,
    img_hdu: fits.ImageHDU,
    mask_hdu: fits.ImageHDU,
    wcs: WCS,
    plane_bits: dict[str, int],
    cutout_pix: int,
    window: tuple[int, int],
    save_cleaned: bool = False,
    n_iter: int = 5,
    shuffle: bool = False,
    noise_factor: float = 0.0,
    seed: int | None = None,
    include_all_centers: bool = True,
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

    ox = x_min
    oy = y_min
    size = x_max - x_min

    image_arr = np.asarray(img_hdu.data[y_min:y_max, x_min:x_max], dtype=np.float32)
    raw_mask_arr = np.asarray(mask_hdu.data[y_min:y_max, x_min:x_max], dtype=np.int32)
    all_planes = decode_mask_planes(raw_mask_arr, plane_bits)

    cx = xy_cx - x_min
    cy = xy_cy - y_min

    # Source shape measurements
    shape_xx = float(row[f"{band}_ixx"])
    shape_yy = float(row[f"{band}_iyy"])
    shape_xy = float(row[f"{band}_ixy"])

    # Construct and dilate elliptical footprint
    target_fp = extract_target_footprint(
        image_shape=image_arr.shape,
        cx=cx,
        cy=cy,
        shape_xx=shape_xx,
        shape_yy=shape_yy,
        shape_xy=shape_xy,
        scale=3.0,
        n_iter=2 ## how much to dilate the footprint
    )

    segmap, overlap_fraction = make_segmap(
        detected=all_planes["DETECTED"],
        target_fp=target_fp,
    )

    # # Create segmentation mask
    # segmap = np.zeros_like(target_fp, dtype=np.int32)

    # detected = all_planes["DETECTED"]
    
    # # Neighbour detections, excluding the target footprint
    # neighbours = detected & ~target_fp

    # segmap[neighbours] = 2
    # segmap[target_fp] = 1

    # if "DETECTED" in all_planes:
    #     # target_fp = extract_target_footprint(all_planes["DETECTED"], cx, cy)
    #     target_fp = extract_target_footprint(
    #         image_shape=all_planes["DETECTED"].shape,
    #         cx=cx,
    #         cy=cy,
    #         shape_xx=shape_xx,
    #         shape_yy=shape_yy,
    #         shape_xy=shape_xy,
    #         scale=3.0,
    #         n_iter=5
    #     )
    #     segmap = np.zeros_like(all_planes["DETECTED"], dtype=np.int32)
    #     segmap[all_planes["DETECTED"]] = 2
    #     segmap[target_fp] = 1
    # else:
    #     segmap = np.zeros_like(image_arr, dtype=np.int32)

    plane_stats = {}
    for name, pmask in all_planes.items():
        x0, x1 = max(0, cx - 1), min(pmask.shape[1], cx + 2)
        y0, y1 = max(0, cy - 1), min(pmask.shape[0], cy + 2)
        plane_stats[f"{band}_mask_{name}_npx"] = int(pmask.sum())
        plane_stats[f"{band}_mask_{name}_3x3"] = bool(np.any(pmask[y0:y1, x0:x1]))

    record = {
        "objectId": int(row["objectId"]),
        f"{band}_center_xy": [int(cx), int(cy)],
        f"{band}_shape": list(image_arr.shape),
        f"{band}_image": image_arr.ravel().tolist(),
        f"{band}_mask": raw_mask_arr.ravel().tolist(),
        # f"{band}_target_footprint": target_fp.ravel().tolist(),
        # f"{band}_neighbor_mask": all_planes["NEIGHBORS"].ravel().tolist(),
        f"{band}_segmap": segmap.ravel().tolist(),
        f"{band}_overlap_fraction": float(overlap_fraction),
        f"{band}_mask_plane_bits": json.dumps(plane_bits),
        **plane_stats,
    }

    # print("image_arr:", image_arr.shape)
    # print("segmap:", segmap.shape)
    # print("window:", window)
    # print("origin:", ox, oy)
    # print("size:", size)

    cleaned_img, _ = mask_neighbors(
        image_arr=image_arr,
        segmap=segmap,
        full_image=img_hdu.data,
        window=window,
        n_iter=n_iter,
    )
    record[f"{band}_cleaned_image"] = cleaned_img.ravel().tolist()
    return record

def fetch_euclid_detections(cfg, ra_deg, dec_deg, radius_deg):
    table = cfg["euclid"]["table"]
    tap = pyvo.dal.TAPService(cfg["euclid"]["tap_url"])

    query = f"""
        SELECT right_ascension AS ra, declination AS dec
        FROM {table}
        WHERE 1 = CONTAINS(
            POINT('ICRS', right_ascension, declination),
            CIRCLE('ICRS', {ra_deg}, {dec_deg}, {radius_deg})
        )
    """
    return tap.search(query).to_table()

def get_euclid_pixel_positions(cfg, row, wcs, radius_deg):
    ra_deg = float(row["coord_ra"])
    dec_deg = float(row["coord_dec"])

    euclid = fetch_euclid_detections(
        cfg, ra_deg, dec_deg, radius_deg
    )

    coords = SkyCoord(
        ra=euclid["ra"],
        dec=euclid["dec"],
    )
    target_coord = SkyCoord(ra_deg * u.deg, dec_deg * u.deg)

    return wcs.world_to_pixel(coords), target_coord

def save_cutouts_parquet(
    cfg: dict,
    df: pd.DataFrame,
    bands: str | list[str],
    output_path: str | Path,
    cutout_pix: int = 59,
    mode: Literal["sequential", "parallel", "full_patch"] = "sequential",
    max_workers: int = 2,
    requests_per_sec: float = 2.0,
    save_cleaned: bool = False,
    n_iter: int = 5,
    shuffle: bool = False,
    noise_factor: float = 0.0,
    seed: int | None = None,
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

    df = df.drop_duplicates(subset=["objectId"]).reset_index(drop=True)
    merged = df.copy()

    if not df.empty:
        pool_size = max_workers if mode == "parallel" else 2
        s = make_session(rc["token_file"], pool_size=pool_size)
        dl_cache = prefetch_datalinks(s, sia_url, df, band_list)
        radius_deg = 0.5 * (cutout_pix + 12) * PIXEL_SCALE_ARCSEC / 3600.0

        for band in band_list:
            records = []

            if mode == "full_patch":
                for (tract, patch), group in tqdm(df.groupby(["tract", "patch"])):
                    dl = dl_cache[(int(tract), int(patch), band)]
                    with fetch_full_patch_hdul(s, dl) as hdul:
                        img_hdu = hdul["IMAGE"]
                        mask_hdu = hdul["MASK"]
                        wcs = WCS(img_hdu.header)
                        plane_bits = extract_mask_plane_mapping(mask_hdu)
                        for _, row in tqdm(group.iterrows()):
                            (euclid_x, euclid_y), target_coord = get_euclid_pixel_positions(cfg, row, wcs, radius_deg)
                            target_x, target_y = wcs.world_to_pixel(target_coord)
                            target_x = float(np.asarray(target_x).item())
                            target_y = float(np.asarray(target_y).item())
    
                            target_origin = ( int(round(target_x)) - cutout_pix // 2, int(round(target_y)) - cutout_pix // 2)

                            window = find_sky_window(
                                size=cutout_pix,
                                image_shape=img_hdu.data.shape[-2:],
                                euclid_x=euclid_x,
                                euclid_y=euclid_y,
                                radius=8,
                                target_origin=target_origin,
                                margin=2,
                                seed=seed,
                            )
                            records.append(
                                _slice_and_package_row(
                                    row,
                                    band,
                                    img_hdu,
                                    mask_hdu,
                                    wcs,
                                    plane_bits,
                                    cutout_pix,
                                    window,
                                    save_cleaned=save_cleaned,
                                    n_iter=n_iter,
                                    shuffle=shuffle,
                                    noise_factor=noise_factor,
                                    seed=seed,
                                )
                            )

            else:
                limiter = SharedRateLimiter(requests_per_sec=requests_per_sec) if mode == "parallel" else None
                workers = max_workers if mode == "parallel" else 1

                def _fetch_one(row: pd.Series) -> dict:
                    dl = dl_cache[(int(row["tract"]), int(row["patch"]), band)]
                    ra_deg = float(row["coord_ra"])
                    dec_deg = float(row["coord_dec"])

                    raw = fetch_soda_cutout_bytes(
                        s, dl, ra_deg, dec_deg, radius_deg, limiter=limiter
                    )
                    with fits.open(io.BytesIO(raw)) as hdul:
                        img_hdu = hdul["IMAGE"]
                        mask_hdu = hdul["MASK"]
                        wcs = WCS(img_hdu.header)
                        plane_bits = extract_mask_plane_mapping(mask_hdu)
                        
                        (euclid_x, euclid_y), target_coord = get_euclid_pixel_positions(cfg, row, wcs, radius_deg)
                        target_x, target_y = wcs.world_to_pixel(target_coord)
                        target_x = float(np.asarray(target_x).item())
                        target_y = float(np.asarray(target_y).item())

                        target_origin = ( int(round(target_x)) - cutout_pix // 2, int(round(target_y)) - cutout_pix // 2)

                        # Find a clean donor patch
                        window = find_sky_window(
                            size=cutout_pix,
                            image_shape=img_hdu.data.shape[-2:],
                            euclid_x=euclid_x,
                            euclid_y=euclid_y,
                            radius=8,
                            target_origin=target_origin,
                            margin=2,
                            seed=seed,
                        )
                        print(
                            f"Image shape: {img_hdu.data.shape[-2:]}, "
                            f"window: {window}"
                        )
                        return _slice_and_package_row(
                            row,
                            band,
                            img_hdu,
                            mask_hdu,
                            wcs,
                            plane_bits,
                            cutout_pix,
                            window,
                            save_cleaned=save_cleaned,
                            n_iter=n_iter,
                            shuffle=shuffle,
                            noise_factor=noise_factor,
                            seed=seed
                        )

                if workers == 1:
                    for _, row in df.iterrows():
                        records.append(_fetch_one(row))
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futures = [pool.submit(_fetch_one, row) for _, row in df.iterrows()]
                        for fut in as_completed(futures):
                            records.append(fut.result())

            if records:
                merged = merged.merge(pd.DataFrame(records), on="objectId", how="inner")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(merged, preserve_index=False), output_path, compression="zstd")
    return merged