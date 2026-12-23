# Lia Lammert

import os
import requests
import numpy as np
import pandas as pd
import pyvo
from pathlib import Path
import astropy.units as u

BANDS = "ugrizy"

FLAG_SUFFIXES = (
    "pixelFlags_saturatedCenter",
    "pixelFlags_crCenter",
    "pixelFlags_interpolatedCenter",
    "pixelFlags_clippedCenter",
    "pixelFlags_inexact_psfCenter",
    # "pixelFlags_nodataCenter",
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

def get_flag_columns(bands: str | list[str] = BANDS) -> list[str]:
    """Return pixel flags for each band."""
    return [f"{b}_{s}" for b in bands for s in FLAG_SUFFIXES]

def get_columns(bands: list[str], extra_columns: list[str] | None = None) -> list[str]:
    """Return all necessary columns that we want to save."""
    shape_bands = list(dict.fromkeys(["i", *bands]))
    base = [
        "objectId",
        "coord_ra",
        "coord_dec",
        "sersic_reff_x",
        "sersic_reff_y",
        "sersic_rho",
        "sersic_theta",
        "tract",
        "patch",
        "detect_isIsolated",
        "deblend_blendNChild",
        "deblend_parentNChild",
        *[
            f"{b}_{metric}"
            for b in BANDS
            for metric in ("cModelFlux", "cModelFluxErr", "blendedness",)
        ],
        *[
            f"{b}_{metric}"
            for b in shape_bands
            for metric in ("extendedness", 
                           "ixx", "iyy", "ixy", 
                           "ixxPSF", "iyyPSF",)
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

def make_query(
    type: str,
    table: str,
    columns: list[str],
    ra: float | None = None,
    dec: float | None = None,
    rad: float | None = None,
    sky_box: list[float] | None = None,
    margin: float | None = None,
    bands: str | list[str] = "i",
    tracts: list[int] | None = None,
    apply_band_cuts: bool = True,
) -> str:
    """
    Query dp2.Object either around a circle (ra, dec, rad) or inside a sky_box
    [ra_min, ra_max, dec_min, dec_max], with optional tract and quality filters.
    """

    adql_type = ("all", "clean", "flagged", "blended")
    if type not in adql_type:
        raise ValueError(f"invalid adql query_type={type!r}. expected on of {adql_type}.")
    
    band_list = [bands] if isinstance(bands, str) else list(bands)
    flag_cols = get_flag_columns(band_list)

    if ra is not None and dec is not None and rad is not None:
        where = [
            f"CONTAINS(POINT('ICRS', coord_ra, coord_dec), CIRCLE('ICRS', {ra}, {dec}, {rad})) = 1"
        ]
    elif sky_box is not None:
        ra_min, ra_max, dec_min, dec_max = sky_box
        where = [
            f"coord_ra BETWEEN {ra_min - margin} AND {ra_max + margin}",
            f"coord_dec BETWEEN {dec_min - margin} AND {dec_max + margin}",
        ]
    elif tracts:
        where = []
    else:
        raise ValueError("Provide either (ra, dec, rad) or sky_box=[ra_min, ra_max, dec_min, dec_max].")

    if apply_band_cuts:
        where.extend(f"{b}_extendedness > 0.1" for b in band_list)
        where.extend(f"{b}_cModelFlux > 0" for b in band_list)

    if tracts:
        tract_sql = ", ".join(str(int(t)) for t in tracts)
        where.append(f"tract IN ({tract_sql})")

    if type == "clean":
        # isolated candidate cutouts with no pixel flags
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
        where.extend(*[f"{b}_blendedness > 0.1" for b in band_list])
        where.append("(deblend_blendNChild >= 1 OR deblend_parentNChild > 1)")
    # else, the type is "all" ie not isolated not clean cutouts

    cols_sql = ", ".join(columns)
    where_sql = "\n  AND ".join(where)
    return f"SELECT {cols_sql}\nFROM {table}\nWHERE {where_sql}"

def fetch_catalog(
    cfg: dict,
    bands: str | list[str] = ("i"),
    query_type: str = "clean",
    for_copaings: bool = True
) -> pd.DataFrame:
    """
    Return pd.DataFrame from the Rubin DP2 TAP query over `sky_circle` or `sky_box`.
    """
    rc = cfg["rubin"]
    band_list = [bands] if isinstance(bands, str) else list(bands)
    columns = get_columns(band_list)

    # Resolve spatial region: top-level sky_circle -> rubin circle -> top-level sky_box
    circle = cfg.get("sky_circle") or (
        {"RA": rc["RA"], "DEC": rc["DEC"], "rad": rc["rad"]}
        if all(k in rc for k in ("RA", "DEC", "rad")) and not cfg.get("sky_box")
        else None
    )
    sky_box = cfg.get("sky_box")

    # if type is not "all", band cuts that are different from the cuts in copaings are performed.
    effective_type = "all" if for_copaings else query_type

    m = float(rc.get("margin_deg", 0.0))

    query = make_query(
        type=effective_type,
        table=rc["table"],
        columns=columns,
        ra=circle["RA"] if circle else None,
        dec=circle["DEC"] if circle else None,
        rad=circle["rad"] if circle else None,
        sky_box=sky_box if not circle else None,
        margin=m if not circle else None,
        bands=band_list,
        tracts=rc.get("tracts") if (not circle and not sky_box) else None,
        apply_band_cuts=not for_copaings,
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

    for col in get_flag_columns(BANDS):
        if col in df.columns:
            df[col] = df[col].astype(bool)

    return df

def fetch_companion_catalog(
        cfg: dict,
        bands: str | list[str] = ("i"),
) -> pd.DataFrame:
    """
    Return pd.DataFrame from the Rubin DP2 TAP query over `comparison_region`.
    """
    rc = cfg["rubin"]
    band_list = [bands] if isinstance(bands, str) else list(bands)
    columns = get_columns(band_list)

    comparison_region = cfg.get("comparison_region")
    if not comparison_region:
        raise ValueError("comparison_region not defined in config.yaml")

    ra = comparison_region["ra"]
    dec = comparison_region["dec"]
    rad = comparison_region["radius"]

    query = make_query(
        type="all",
        table=rc["table"],
        columns=columns,
        ra=ra,
        dec=dec,
        rad=rad,
        bands=band_list,
        apply_band_cuts=False,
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

    for b in band_list:
        flux_col = f"{b}_cModelFlux"
        if flux_col in df.columns:
            df[f"{b}_cModel_mag"] = u.nJy.to(
                u.ABmag, np.asarray(df[flux_col], dtype=float)
            )
        ixx_col = f"{b}_ixx"
        iyy_col = f"{b}_iyy"
        ixy_col = f"{b}_ixy"
        if (
            ixx_col in df.columns
            and iyy_col in df.columns
            and ixy_col in df.columns
        ):
            tr = df[ixx_col] + df[iyy_col]
            df[f"{b}_e1"] = (df[ixx_col] - df[iyy_col]) / tr
            df[f"{b}_e2"] = 2.0 * df[ixy_col] / tr
            df[f"{b}_ellipticity"] = np.hypot(df[f"{b}_e1"], df[f"{b}_e2"])

    return df
    

def apply_sample_cuts(
    df: pd.DataFrame,
    cfg: dict | None = None,
    bands: str | list[str] = ("i"),
    query_type: str = "all",
    apply_band_cuts: bool = True,
) -> pd.DataFrame:
    """
    Apply Rubin DP2 quality/flag cuts matching `make_query` on an in-memory DataFrame,
    and deduplicate on `objectId`.
    """
    adql_type = ("all", "clean", "flagged", "blended")
    if query_type not in adql_type:
        raise ValueError(f"invalid query_type={query_type!r}. expected one of {adql_type}.")

    band_list = [bands] if isinstance(bands, str) else list(bands)
    flag_cols = [c for c in get_flag_columns(band_list) if c in df.columns]

    mask = pd.Series(True, index=df.index)

    if apply_band_cuts:
        for b in band_list:
            ext_col = f"{b}_extendedness"
            flux_col = f"{b}_cModelFlux"
            if ext_col in df.columns:
                mask &= df[ext_col] > 0.1
            if flux_col in df.columns:
                mask &= df[flux_col] > 0

    if query_type == "clean":
        for col in flag_cols:
            mask &= ~df[col].fillna(False).astype(bool)
        if "detect_isIsolated" in df.columns:
            mask &= df["detect_isIsolated"].fillna(0).astype(int) == 1
    elif query_type == "flagged":
        if flag_cols:
            any_flag = pd.Series(False, index=df.index)
            for col in flag_cols:
                any_flag |= df[col].fillna(False).astype(bool)
            mask &= any_flag
        else:
            mask &= False
    elif query_type == "blended":
        for col in flag_cols:
            mask &= ~df[col].fillna(False).astype(bool)
        for b in band_list:
            blend_col = f"{b}_blendedness"
            if blend_col in df.columns:
                mask &= df[blend_col] > 0.1
        if "deblend_blendNChild" in df.columns and "deblend_parentNChild" in df.columns:
            mask &= (df["deblend_blendNChild"] >= 1) | (df["deblend_parentNChild"] > 1)

    filtered = df.loc[mask].copy()
    if "objectId" in filtered.columns:
        filtered = filtered.drop_duplicates(subset=["objectId"])
    return filtered.reset_index(drop=True)