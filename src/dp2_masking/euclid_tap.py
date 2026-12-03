# Lia Lammert

import pyvo
import pandas as pd
import numpy as np
import pandas as pd
import pyvo


def fetch_euclid_q1_catalog(cfg: dict) -> pd.DataFrame:
    """Query Euclid Q1 MER catalog over `sky_circle` or `sky_box`."""
    ec = cfg["euclid"]
    table = ec["table"]
    tap_url = ec["tap_url"]
    margin = ec["margin_deg"]

    if cfg.get("sky_circle"):
        ra_deg = cfg["sky_circle"]["RA"]
        dec_deg = cfg["sky_circle"]["DEC"]
        search_rad = cfg["sky_circle"]["rad"]
        where_clause = f"""
        WHERE 1 = CONTAINS(
            POINT('ICRS', right_ascension, declination),
            CIRCLE('ICRS', {ra_deg}, {dec_deg}, {search_rad})
        )
        """
    elif cfg.get("sky_box"):
        ra_min, ra_max, dec_min, dec_max = cfg["sky_box"]
        where_clause = f"""
        WHERE right_ascension BETWEEN {ra_min - margin} AND {ra_max + margin}
          AND declination BETWEEN {dec_min - margin} AND {dec_max + margin}
        """
    else:
        raise ValueError("Config must define either `sky_circle` or `sky_box`.")

    adql = f"""
    SELECT
        object_id,
        right_ascension AS ra,
        declination AS dec,
        vis_det,
        flux_detection_total,
        fluxerr_detection_total,
        flux_vis_1fwhm_aper,
        fluxerr_vis_1fwhm_aper,
        flux_vis_2fwhm_aper,
        fluxerr_vis_2fwhm_aper,
        flux_y_2fwhm_aper,
        flux_j_2fwhm_aper,
        flux_h_2fwhm_aper,
        kron_radius,
        semimajor_axis,
        ellipticity,
        position_angle,
        extended_flag,
        deblended_flag,
        spurious_flag,
        point_like_prob
    FROM {table}
    {where_clause}
    """

    tap = pyvo.dal.TAPService(tap_url)
    job = tap.submit_job(adql)
    try:
        job.run()
        job.wait(phases=["COMPLETED", "ERROR", "ABORTED"], timeout=600)
        job.raise_if_error()
        df_euclid = job.fetch_result().to_table().to_pandas()
    finally:
        job.delete()

    # Optional: compute VIS AB magnitude from total detection flux (uJy -> AB mag, ZP = 23.9)
    if "flux_detection_total" in df_euclid.columns:
        valid = df_euclid["flux_detection_total"] > 0
        df_euclid["mag_vis"] = np.nan
        df_euclid.loc[valid, "mag_vis"] = 23.9 - 2.5 * np.log10(
            df_euclid.loc[valid, "flux_detection_total"]
        )

    # df_euclid["position_angle"] = 90 - df_euclid["position_angle"]

    return df_euclid