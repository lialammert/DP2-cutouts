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

from .masks import decode_mask_planes, extract_mask_plane_mapping, final_segmap, mask_neighbors
from .sia_soda import (
    PIXEL_SCALE_ARCSEC,
    SharedRateLimiter,
    fetch_full_patch_hdul,
    fetch_soda_cutout_bytes,
    make_session,
    prefetch_datalinks,
)

ALL_BANDS = "ugrizy"

def _is_valid_moments(ixx: float, iyy: float, ixy: float) -> bool:
    return (
        np.all(np.isfinite([ixx, iyy, ixy]))
        and ixx > 0
        and iyy > 0
        and (ixx * iyy - ixy**2) > 0
    )


def _get_shape_moments(
    row_or_source, band: str = "i",
) -> tuple[float, float, float, str, bool]:
    """Retrieve valid second moments for `band`, falling back to `fallback_band`."""
    getter = row_or_source.get if isinstance(row_or_source, (dict, pd.Series)) else lambda k, d=np.nan: getattr(row_or_source, k, d)

    b = band
    ixx = float(getter(f"{b}_ixx", np.nan))
    iyy = float(getter(f"{b}_iyy", np.nan))
    ixy = float(getter(f"{b}_ixy", np.nan))
    if _is_valid_moments(ixx, iyy, ixy):
        return ixx, iyy, ixy, b, True

    return np.nan, np.nan, np.nan, band, False

def _slice_and_package_row(
    row: pd.Series,
    group: pd.DataFrame,
    band: str,
    img_hdu: fits.ImageHDU,
    mask_hdu: fits.ImageHDU,
    var_hdu: fits.ImageHDU,
    noise_hdu: fits.ImageHDU,
    wcs: WCS,
    patch_planes: dict[str, np.ndarray],
    plane_bits: dict[str, int],
    cutout_pix: int,
    save_cleaned: bool = True,
    n_iter: int = 2,
    masking_method: str = "donor",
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
    x_min = xy_cx - half
    y_min = xy_cy - half
    x_max = x_min + cutout_pix
    y_max = y_min + cutout_pix

    if x_min < 0 or y_min < 0 or x_max > nx or y_max > ny:
        raise ValueError(f"Cutout outside image boundaries: {row['objectId']}")

    image_arr = np.asarray(img_hdu.data[y_min:y_max, x_min:x_max], dtype=np.float32)
    raw_mask_arr = np.asarray(mask_hdu.data[y_min:y_max, x_min:x_max], dtype=np.int32)
    var_arr = np.asarray(var_hdu.data[y_min:y_max, x_min:x_max], dtype=np.float32)
    noise_arr = np.asarray(noise_hdu.data[y_min:y_max, x_min:x_max], dtype=np.float32) if noise_hdu is not None else None
    all_planes = decode_mask_planes(raw_mask_arr, plane_bits)

    cx = xy_cx - x_min
    cy = xy_cy - y_min

    shape_xx, shape_yy, shape_xy, shape_band, valid_shape = _get_shape_moments(
        row, band="i"
    )

    assert valid_shape is not None, f"Invalid shape measurements for objectId {row['objectId']} in band {shape_band}"

    # Find nearby sources in the patch & shift coordinates to cutout frame
    margin = 30
    detections = group[
        (group["x_patch"] >= x_min - margin)
        & (group["x_patch"] < x_max + margin)
        & (group["y_patch"] >= y_min - margin)
        & (group["y_patch"] < y_max + margin)
    ].copy()

    detections["cx"] = detections["x_patch"] - x_min
    detections["cy"] = detections["y_patch"] - y_min

    # Ensure target row is present in `detections` if not already included
    target_id = row["objectId"]
    if target_id not in detections["objectId"].values:
        target_entry = row.to_frame().T.copy()
        target_entry["cx"] = float(cx)
        target_entry["cy"] = float(cy)
        detections = pd.concat([detections, target_entry], ignore_index=True)

    # Preserve original detections before any filtering
    detections = detections.copy()

    shape_xx = []
    shape_yy = []
    shape_xy = []
    shape_bands = []
    shape_valid = []

    for _, row in detections.iterrows():

        xx, yy, xy, shape_band, valid_shape = _get_shape_moments(
            row,
            band="i",
        )

        shape_xx.append(xx)
        shape_yy.append(yy)
        shape_xy.append(xy)
        shape_bands.append(shape_band)
        shape_valid.append(bool(valid_shape))

    detections["shape_xx"] = shape_xx
    detections["shape_yy"] = shape_yy
    detections["shape_xy"] = shape_xy
    detections["shape_band"] = shape_bands
    detections["shape_valid"] = shape_valid

    # Generate segmentation map
    result = final_segmap(
        image_arr=image_arr,
        detections=detections,
        target_id=target_id,
    )

    # Keep the per-detection footprint flags
    detections_from_result = result["detections"]

    # Keep cutout-level quality flags
    mask_valid = result["mask_valid"]
    target_footprint_valid = result["target_footprint_valid"]
    target_footprint_pixels = result["target_footprint_pixels"]
    all_companions_valid = result["all_companions_valid"]
    n_invalid_companions = result["n_invalid_companions"]
    n_outside_cutout_companions = result["n_outside_cutout_companions"]
    all_valid = result["all_valid"]
    footprint_methods_str = result["footprint_methods"]

    # These will be None if the target footprint was invalid
    segmap = result["segmap"]
    weight_map = result["weight_map"]
    clean_mask = result["clean_mask"]
    n_dilations = result["n_dilations"]
    converged = result["converged"]
    segmap_history = result["segmap_history"]
    overlap_fraction = result["overlap_fraction"]


    
    plane_stats = {}
    for name, pmask in all_planes.items():
        x0, x1 = max(0, cx - 1), min(pmask.shape[1], cx + 2)
        y0, y1 = max(0, cy - 1), min(pmask.shape[0], cy + 2)
        plane_stats[f"{band}_mask_{name}_npx"] = int(pmask.sum())
        plane_stats[f"{band}_mask_{name}_3x3"] = bool(np.any(pmask[y0:y1, x0:x1]))


    # Wrap products that may be empty or invalid
    mask_data = (
        {
            # Pixel-level products
            "weight_map": weight_map.ravel().tolist(),
            "segmap": segmap.ravel().tolist(),

            # Mask diagnostics
            "segmap_history": segmap_history,
            "overlap_fraction": overlap_fraction,
            "footprint_methods": footprint_methods_str,
            "n_dilations": int(n_dilations),
            "target_footprint_pixels": int(target_footprint_pixels),

            # Validity information
            "mask_valid": bool(mask_valid),
            "all_companions_valid": bool(all_companions_valid),
            "n_invalid_companions": int(n_invalid_companions),
            "n_outside_cutout_companions": int(n_outside_cutout_companions),
            "all_valid": bool(all_valid),
        }
        if mask_valid
        else {
            "weight_map": None,
            "segmap": None,
            "segmap_history": None,
            "overlap_fraction": None,
            "footprint_methods": None,
            "target_footprint_pixels": None,
            "n_dilations": int(n_dilations),
            "mask_valid": False,
            "all_companions_valid": bool(all_companions_valid),
            "n_invalid_companions": int(n_invalid_companions),
            "all_valid": bool(all_valid),
            "n_outside_cutout_companions": int(n_outside_cutout_companions),
        }
    )

    record = {
        "objectId": int(target_id),
        "center_xy": [int(cx), int(cy)],
        "shape": list(image_arr.shape),
        "detections": detections_from_result.to_dict("records"),
        "footprint_shape_band": shape_band,
        "footprint_valid": bool(valid_shape),

        # Image products
        "image": image_arr.ravel().tolist(),
        "mask": raw_mask_arr.ravel().tolist(),
        "variance": var_arr.ravel().tolist(),
        "noise_realization": noise_arr.ravel().tolist(),

        # Mask products and diagnostics
        **mask_data,

        # Other metadata
        "mask_plane_bits": json.dumps(plane_bits),
        **plane_stats,
    }

    if save_cleaned:
        cleaned_img, cleaned_seg, weight_map, method = mask_neighbors(
            image_arr=image_arr,
            variance_arr=var_arr,
            noise_arr=noise_arr,
            segmap=segmap,
            method=masking_method,
            full_image=img_hdu.data,
            origin=(x_min, y_min),
            background_size=150,
            # shuffle=shuffle,
            feather_sigma=4.0,
            noise_factor=noise_factor,
            seed=seed,
        )
        record[f"cleaned_image"] = (
                cleaned_img.ravel().tolist()
                if cleaned_img is not None
                else None
            )
        record[f"cleaned_seg"] = (
                cleaned_seg.ravel().tolist()
                if cleaned_seg is not None
                else None
            )
        record["weight_map"] = (weight_map.ravel().tolist() if weight_map is not None else None)
        record["masking_method"] = method
    return record

# def fetch_euclid_detections(cfg, ra_deg, dec_deg, radius_deg):
#     table = cfg["euclid"]["table"]
#     tap = pyvo.dal.TAPService(cfg["euclid"]["tap_url"])

#     query = f"""
#         SELECT right_ascension AS ra, declination AS dec
#         FROM {table}
#         WHERE 1 = CONTAINS(
#             POINT('ICRS', right_ascension, declination),
#             CIRCLE('ICRS', {ra_deg}, {dec_deg}, {radius_deg})
#         )
#     """
#     return tap.search(query).to_table()

# def get_euclid_pixel_positions(cfg, row, wcs, radius_deg):
#     ra_deg = float(row["coord_ra"])
#     dec_deg = float(row["coord_dec"])

#     euclid = fetch_euclid_detections(
#         cfg, ra_deg, dec_deg, radius_deg
#     )

#     coords = SkyCoord(
#         ra=euclid["ra"],
#         dec=euclid["dec"],
#     )
#     target_coord = SkyCoord(ra_deg * u.deg, dec_deg * u.deg)

#     return wcs.world_to_pixel(coords), target_coord

def save_cutouts_parquet(
    cfg: dict,
    df_all: pd.DataFrame,
    df: pd.DataFrame,
    bands: str | list[str],
    output_path: str | Path,
    cutout_pix: int = 59,
    mode: Literal["sequential", "parallel", "full_patch"] = "full_patch",
    max_workers: int = 2,
    requests_per_sec: float = 2.0,
    save_cleaned: bool = True,
    n_iter: int = 2,
    masking_method: str = "donor",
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

    # Group full uncut catalog by (tract, patch) for neighbor lookup
    all_by_patch = {
        (int(t), int(p)): g.copy()
        for (t, p), g in df_all.groupby(["tract", "patch"])
    }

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

                for (tract, patch), group in tqdm(df.groupby(["tract", "patch"]),desc="Processing patches",):
                    tract_i, patch_i = int(tract), int(patch)
                    group_all = all_by_patch[(tract_i, patch_i)]
                    dl = dl_cache[(int(tract), int(patch), band)]

                    with fetch_full_patch_hdul(s, dl) as hdul:
                        img_hdu = hdul["IMAGE"]
                        mask_hdu = hdul["MASK"]
                        var_hdu = hdul["VARIANCE"]
                        noise_hdu = hdul["NOISE_REALIZATIONS/0"] if "NOISE_REALIZATIONS/0" in hdul else None

                        wcs = WCS(img_hdu.header)
                        plane_bits = extract_mask_plane_mapping(mask_hdu)
                        patch_planes = decode_mask_planes(np.asarray(mask_hdu.data, dtype=np.int32), plane_bits)

                        coords_all = SkyCoord(
                            ra=group_all["coord_ra"].to_numpy() * u.deg,
                            dec=group_all["coord_dec"].to_numpy() * u.deg,
                        )
                        group_all["x_patch"], group_all["y_patch"] = wcs.world_to_pixel(coords_all)

                        # Map precomputed patch pixel coords onto target subset via objectId
                        xy_lookup = group_all.set_index("objectId")[["x_patch", "y_patch"]]
                        target_group = group.join(xy_lookup, on="objectId")

                        rng = np.random.default_rng(seed)

                        # Query Euclid detections once per patch
                        # first_row = group.iloc[0]
                        # (euclid_x, euclid_y), _ = get_euclid_pixel_positions(cfg,first_row,wcs,radius_deg,)

                        # # Prepare donor-search map once per patch
                        # integral = prepare_sky_search(
                        #     image_shape=image_shape,
                        #     euclid_x=euclid_x,
                        #     euclid_y=euclid_y,
                        #     # detected=detected_full,
                        #     radius=8,
                        #     margin=2,
                        # )

                        for row_dict in tqdm(
                            target_group.to_dict("records"),
                            total=len(target_group),
                            desc=f"Tract {tract_i}, patch {patch_i}",
                            leave=False,
                        ):
                            row_seed = int(rng.integers(0, 2**32 - 1)) if seed is not None else None

                            records.append(
                                _slice_and_package_row(
                                    row=row_dict,
                                    group=group_all,  # Full uncut catalog for segmap neighbors
                                    band=band,
                                    img_hdu=img_hdu,
                                    mask_hdu=mask_hdu,
                                    var_hdu=var_hdu,
                                    noise_hdu=noise_hdu,
                                    wcs=wcs,
                                    patch_planes=patch_planes,
                                    plane_bits=plane_bits,
                                    cutout_pix=cutout_pix,
                                    save_cleaned=save_cleaned,
                                    n_iter=n_iter,
                                    masking_method=masking_method,
                                    shuffle=shuffle,
                                    noise_factor=noise_factor,
                                    seed=row_seed,
                                )
                            )

            else:
                limiter = SharedRateLimiter(requests_per_sec=requests_per_sec) if mode == "parallel" else None
                workers = max_workers if mode == "parallel" else 1

                # Pre-group full uncut catalog by (tract, patch) once before workers run
                all_by_patch = {
                    (int(t), int(p)): g
                    for (t, p), g in df_all.groupby(["tract", "patch"])
                }

                # Per-row seeds so parallel workers don't repeat identical noise draws
                rng = np.random.default_rng(seed)
                row_seeds = (
                    rng.integers(0, 2**32 - 1, size=len(df), dtype=np.uint32).tolist()
                    if seed is not None
                    else [None] * len(df)
                )

                def _fetch_one(row_dict: dict, row_seed: int | None) -> dict:
                    tract_i = int(row_dict["tract"])
                    patch_i = int(row_dict["patch"])
                    dl = dl_cache[(tract_i, patch_i, band)]

                    ra_deg = float(row_dict["coord_ra"])
                    dec_deg = float(row_dict["coord_dec"])

                    raw = fetch_soda_cutout_bytes(
                        s, dl, ra_deg, dec_deg, radius_deg, limiter=limiter
                    )
                    with fits.open(io.BytesIO(raw)) as hdul:
                        img_hdu = hdul["IMAGE"]
                        mask_hdu = hdul["MASK"]
                        var_hdu = hdul["VARIANCE"] if "VARIANCE" in hdul else None

                        wcs = WCS(img_hdu.header)
                        plane_bits = extract_mask_plane_mapping(mask_hdu)

                        # Decode mask planes on the SODA stamp
                        raw_mask_stamp = np.asarray(mask_hdu.data, dtype=np.int32)
                        stamp_planes = decode_mask_planes(raw_mask_stamp, plane_bits)
                        detected_stamp = stamp_planes["DETECTED"].astype(bool)

                        # Project uncut patch catalog into the SODA stamp's pixel frame
                        group_all = all_by_patch[(tract_i, patch_i)].copy()
                        coords_all = SkyCoord(
                            ra=group_all["coord_ra"].to_numpy() * u.deg,
                            dec=group_all["coord_dec"].to_numpy() * u.deg,
                        )
                        group_all["x_patch"], group_all["y_patch"] = wcs.world_to_pixel(coords_all)

                        # Keep only sources inside the SODA stamp + margin
                        ny_s, nx_s = img_hdu.data.shape[-2:]
                        in_stamp = (
                            (group_all["x_patch"] >= -30)
                            & (group_all["x_patch"] < nx_s + 30)
                            & (group_all["y_patch"] >= -30)
                            & (group_all["y_patch"] < ny_s + 30)
                        )
                        group_stamp = group_all.loc[in_stamp].copy()

                        # Target pixel position in the SODA stamp
                        target_x, target_y = wcs.world_to_pixel(
                            SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg)
                        )
                        row_dict = dict(row_dict)
                        row_dict["x_patch"] = float(np.asarray(target_x).item())
                        row_dict["y_patch"] = float(np.asarray(target_y).item())

                        return _slice_and_package_row(
                            row=row_dict,
                            group=group_stamp,
                            band=band,
                            img_hdu=img_hdu,
                            mask_hdu=mask_hdu,
                            var_hdu=var_hdu,
                            patch_planes=stamp_planes,
                            plane_bits=plane_bits,
                            cutout_pix=cutout_pix,
                            # detected_full=detected_stamp,
                            save_cleaned=save_cleaned,
                            n_iter=n_iter,
                            masking_method=masking_method,
                            shuffle=shuffle,
                            noise_factor=noise_factor,
                            seed=row_seed,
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

    # Check the type of the first key in each dict in the column
    merged["footprint_methods"] = merged["footprint_methods"].apply(
        lambda d: json.dumps(d) if isinstance(d, dict) else None
    )

    output_path = Path(output_path).with_suffix(".parquet")
    pq.write_table(pa.Table.from_pandas(merged, preserve_index=False), output_path, compression="zstd")
    return merged