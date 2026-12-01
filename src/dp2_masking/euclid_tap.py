# Lia Lammert

import pyvo
import pandas as pd

EUCLID_TAP_URL = "https://eas.esac.esa.int/tap-server/tap"


def fetch_euclid_q1_catalog(
    ra_deg: float,
    dec_deg: float,
    rad_deg: float,
    pad_deg: float = 0.01,
    table: str = "catalogue.mer_catalogue",
    tap_url: str = EUCLID_TAP_URL,
) -> pd.DataFrame:
    """
    Query Euclid Q1 MER catalog around (ra_deg, dec_deg) with a padded radius
    so edge Rubin sources have complete Euclid neighbor coverage for copaigns.
    """
    search_rad = rad_deg + pad_deg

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
        flux_y_2fwhm_aper,
        flux_j_2fwhm_aper,
        flux_h_2fwhm_aper,
        kron_radius,
        semimajor_axis,
        ellipticity,
        position_angle,
        deblended_flag,
        spurious_flag,
        point_like_prob
    FROM {table}
    WHERE 1 = CONTAINS(
        POINT('ICRS', right_ascension, declination),
        CIRCLE('ICRS', {ra_deg}, {dec_deg}, {search_rad})
    )
    AND spurious_flag = 0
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

    # Optional: compute VIS AB magnitude (Euclid MER fluxes are in microJanskys; ZP = 23.9)
    if "flux_detection_total" in df_euclid.columns:
        valid = df_euclid["flux_detection_total"] > 0
        df_euclid["mag_vis"] = float("nan")
        df_euclid.loc[valid, "mag_vis"] = 23.9 - 2.5 * (
            df_euclid.loc[valid, "flux_detection_total"].apply("log10")
        )

    return df_euclid