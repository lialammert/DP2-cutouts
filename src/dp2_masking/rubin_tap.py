# Lia Lammert

import os
import requests
import numpy as np
import pandas as pd
import pyvo

BANDS = "ugrizy"

FLAG_SUFFIXES = (
    "pixelFlags_saturatedCenter",
    "pixelFlags_crCenter",
    "pixelFlags_interpolatedCenter",
    "pixelFlags_clippedCenter",
    "pixelFlags_inexact_psfCenter",
    "pixelFlags_nodata",
)

FLAG_TO_PLANE = {
    "no_data": "NO_DATA",
    "interpolated": "INTERPOLATED",
    # "cr": "COSMIC_RAY",
    # "saturated": "SATURATED",
    "edge": "DETECTION_EDGE",
    # "clipped": "CLIPPED",
    "rejected": "REJECTED",
    # "inexact_psf": "INEXACT_PSF",
}

def get_flag_columns(bands: list[str]) -> list[str]:
    """Return pixel flags for each band."""
    return [f"{b}_{s}" for b in BANDS for s in FLAG_SUFFIXES]

def get_columns(bands: list[str], extra_columns: list[str] | None = None) -> list[str]:
    """Return all necessary columns that we want to save."""
    base = [
        "objectId",
        "coord_ra",
        "coord_dec",
        "tract",
        "patch",
        "detect_isIsolated",
        "deblend_blendNChild",
        "deblend_parentNChild",
        *[
            f"{b}_{metric}"
            for b in bands
            for metric in ("extendedness", "cModelFlux", "blendedness", 
                           "ixx", "iyy", "ixy", 
                           "ixxPSF", "iyyPSF",
                           "cModelFlux", "cModelFluxErr")
        ],
    ]
    return list(dict.fromkeys(base + get_flag_columns(bands) + (extra_columns or [])))

def tap_query(url, token_file):
    """Access TAP url and token to start a TAP session."""
    with open(os.path.expanduser(token_file)) as f:
        token = f.read().strip()
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {token}"
    del token
    return pyvo.dal.TAPService(url, session=session)

def make_query(type, table, columns, ra, dec, rad, bands = "i", tracts=None):
    """
    Query dp2.Object either 
    around a circle with center (ra, dec) and radius rad, 
    or using a given tract number, for given band(s).
    """

    adql_type = ("all", "clean", "flagged", "blended")
    if type not in adql_type:
        raise ValueError(f"invalid adql query_type={type!r}. expected on of {adql_type}.")
    
    band_list = [bands] if isinstance(bands, str) else list(bands)
    flag_cols = get_flag_columns(band_list)

    where = [
        f"CONTAINS(POINT('ICRS', coord_ra, coord_dec), CIRCLE('ICRS', {ra}, {dec}, {rad})) = 1",
        *[f"{b}_extendedness > 0.1" for b in band_list],
        *[f"{b}_cModelFlux > 0" for b in band_list],
        ]

    if tracts:
        tract_sql = ", ".join(str(int(t)) for t in tracts)
        where.append(f"tract IN ({tract_sql})")

    if type == "clean":
        # cutouts with no pixel flags
        where.extend(f"{f} = 0" for f in flag_cols)
        # where.append(*[f"{b}_blendedness < 0.1" for b in band_list])
        where.append("(detect_isIsolated = 1)") #(deblend_blendNChild = 1 OR 
    elif type == "flagged":
        # cutouts with flags
        any_flag = " OR ".join(f"{f} = 1" for f in flag_cols)
        where.append(f"({any_flag})")
        # where.append("(deblend_blendNChild = 1 OR detect_isIsolated = 1)")
    elif type == "blended":
        # clean cutouts but blended
        where.extend(f"{f} = 0" for f in flag_cols)
        where.append(*[f"{b}_blendedness > 0.1" for b in band_list])
        where.append("(deblend_blendNChild >= 1 OR deblend_parentNChild > 1)")

    cols_sql = ", ".join(columns)
    where_sql = "\n  AND ".join(where)
    return f"SELECT {cols_sql}\nFROM {table}\nWHERE {where_sql}"

def fetch_catalog(cfg, bands: str | list[str] = "r", query_type: str = "all") -> pd.DataFrame:
    """
    Return pd.DataFrame from the TAP query.
    """
    rc = cfg["rubin"]
    band_list = [bands] if isinstance(bands, str) else list(bands)
    columns = get_columns(band_list)

    ra, dec, rad = rc["RA"], rc["DEC"], rc["rad"]
    query = make_query(
        type=query_type,
        table=rc["table"],
        columns=columns,
        ra=ra,
        dec=dec,
        rad=rad,
        bands=band_list,
        tracts=rc["tracts"],
    )

    tap = tap_query(rc["tap_url"], rc["token_file"])
    job = tap.submit_job(query)
    try:
        job.run()
        job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=1800)
        job.raise_if_error()
        df = job.fetch_result().to_table().to_pandas()
    finally:
        job.delete()

    if df["objectId"].duplicated().any():
        raise RuntimeError("Duplicate objectId returned by TAP query.")

    for col in get_flag_columns(band_list):
        if col in df.columns:
            df[col] = df[col].astype(bool)

    return df

def fetch_box_catalogs_rubin(cfg: dict, bands: list[str], query_type: str = "all") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch Rubin DP2 and Euclid catalogs over cfg['sky_box'] using your existing TAP setup."""
    ra_min, ra_max, dec_min, dec_max = cfg["sky_box"]

    # 1. Rubin DP2 via your existing fetch_catalog (or box ADQL if sky_box is set)
    df_lsst = fetch_catalog(cfg, bands=bands, query_type=query_type)
    df_lsst = df_lsst[
        df_lsst["coord_ra"].between(ra_min, ra_max)
        & df_lsst["coord_dec"].between(dec_min, dec_max)
    ].copy()

    # 2. Euclid over the exact same sky_box (no pre-filtering so n_raw matches 23932)
    ec = cfg["euclid"]
    tap_euclid = pyvo.dal.TAPService(ec["tap_url"])
    adql = f"""
    SELECT
        object_id,
        right_ascension AS ra,
        declination AS dec,
        vis_det,
        flux_detection_total,
        fluxerr_detection_total,
        flux_vis_2fwhm_aper,
        fluxerr_vis_2fwhm_aper,
        kron_radius,
        semimajor_axis,
        ellipticity,
        position_angle,
        deblended_flag,
        spurious_flag
    FROM {ec["table"]}
    WHERE right_ascension BETWEEN {ra_min} AND {ra_max}
      AND declination BETWEEN {dec_min} AND {dec_max}
    """
    job = tap_euclid.submit_job(adql)
    try:
        job.run()
        job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=600)
        job.raise_if_error()
        df_euclid = job.fetch_result().to_table().to_pandas()
    finally:
        job.delete()

    return df_lsst, df_euclid