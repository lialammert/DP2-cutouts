"""
Cut definitions and evaluation for the evaluate_cuts.ipynb workflow.

The cut logic and default thresholds are ported from the notebook. The input
Parquet is expected to contain the same columns/array-valued stamp fields.
"""
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter, center_of_mass
from scipy.stats import ks_2samp

try:
    from dp2_masking.masks import decode_mask_planes
except ImportError as exc:
    raise ImportError(
        "Could not import dp2_masking. Install your dp2_masking project or "
        "add its src directory to PYTHONPATH before running this workflow."
    ) from exc


DEFAULT_WATERFALL_CUTS = [
    "cut_1a_euclid_not_spurious",
    "cut_1b_euclid_extended",
    "cut_2_copaings_sb0",
    "cut_3_margin_29px",
    "cut_4_nodata_target_only",
    "cut_5_damaged_k_ellipse",
    "cut_6_cmodel_snr_gt_5",
    "cut_7_astrometry_match",
    "cut_8_valid_footprint",
    "cut_9_valid_segmap",
    "cut_10_valid_companions",
    "cut_11_no_close_companion",
    "cut_12_not_much_overlap",
]
DAMAGED_PLANES = ("SATURATED", "BAD", "DETECTION_EDGE", "CLIPPED")


def moments_to_ellipse_and_e(ixx, iyy, ixy):
    """Convert second moments (px²) to semi-axes, angle and |ellipticity|."""
    trace = ixx + iyy
    det_pos = np.maximum(0.0, ixx * iyy - ixy**2)
    disc = np.sqrt(np.maximum(0.0, (ixx - iyy)**2 + 4.0 * ixy**2))
    a = np.sqrt(np.maximum(0.0, 0.5 * (trace + disc)))
    b = np.sqrt(np.maximum(0.0, 0.5 * (trace - disc)))
    theta = 0.5 * np.arctan2(2.0 * ixy, ixx - iyy)
    denom = trace + 2.0 * np.sqrt(det_pos)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1 = (ixx - iyy) / denom
        e2 = (2.0 * ixy) / denom
    return a, b, theta, np.hypot(e1, e2)


def add_derived_columns(df: pd.DataFrame, ref_band: str = "i") -> pd.DataFrame:
    """Return a copy with cModel magnitude, SNR, ellipse axes and ellipticity."""
    df = df.copy()
    flux = df[f"{ref_band}_cModelFlux"].to_numpy(dtype=float)
    flux_err = df[f"{ref_band}_cModelFluxErr"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        df[f"{ref_band}_cModel_mag"] = np.where(
            flux > 0, 31.4 - 2.5 * np.log10(flux), np.nan
        )
        df[f"{ref_band}_snr"] = flux / flux_err

    a, b, theta, ellipticity = moments_to_ellipse_and_e(
        df[f"{ref_band}_ixx"].to_numpy(dtype=float),
        df[f"{ref_band}_iyy"].to_numpy(dtype=float),
        df[f"{ref_band}_ixy"].to_numpy(dtype=float),
    )
    df[f"{ref_band}_a_px"] = a
    df[f"{ref_band}_b_px"] = b
    df[f"{ref_band}_theta_rad"] = theta
    df[f"{ref_band}_ellipticity"] = ellipticity
    return df


def _damaged_or_nodata_in_row(
    row: pd.Series,
    planes: Iterable[str],
    ref_band: str,
    k_ellipse: float,
    exclude_neighbors: bool = True,
    use_target_footprint_only: bool = False,
    max_bad_frac: float = 0.0,
) -> bool:
    shape = tuple(row["shape"])
    raw_mask = np.asarray(row["mask"], dtype=np.int32).reshape(shape)
    plane_bits = row["mask_plane_bits"]
    if isinstance(plane_bits, str):
        plane_bits = json.loads(plane_bits)
    decoded = decode_mask_planes(raw_mask, plane_bits)

    bad = np.zeros(shape, dtype=bool)
    for plane in planes:
        if plane in decoded:
            bad |= decoded[plane]
    if not np.any(bad):
        return False

    if use_target_footprint_only and not bool(row.get("target_footprint_valid", False)):
        return False

    seg_data = row.get("segmap")
    if seg_data is None:
        if use_target_footprint_only:
            return False
        seg = np.zeros(shape, dtype=np.int32)
    else:
        seg = np.asarray(seg_data, dtype=np.int32).reshape(shape)

    if use_target_footprint_only:
        region = seg == 1
    else:
        if exclude_neighbors:
            bad &= ~( (seg > 0) & (seg != 1) )
        cx, cy = row["center_xy"]
        a = float(row.get(f"{ref_band}_a_px", np.nan))
        b = float(row.get(f"{ref_band}_b_px", np.nan))
        theta = float(row.get(f"{ref_band}_theta_rad", 0.0))
        if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0):
            return bool(row.get(f"{ref_band}_mask_{tuple(planes)[0]}_3x3", False))
        yy, xx = np.indices(shape)
        dx, dy = xx - float(cx), yy - float(cy)
        xr = dx * np.cos(theta) + dy * np.sin(theta)
        yr = -dx * np.sin(theta) + dy * np.cos(theta)
        region = ((xr / (k_ellipse * a))**2 + (yr / (k_ellipse * b))**2) <= 1.0

    n_region = int(region.sum())
    if n_region == 0:
        return False
    n_bad = int((bad & region).sum())
    return n_bad > 0 if max_bad_frac <= 0 else (n_bad / n_region) > max_bad_frac


def _is_clean_single_target_footprint(
    row, min_peak_dist_px=4.0, secondary_peak_ratio=0.20, min_peak_snr=5.0
) -> bool:
    """Notebook helper retained for experimentation; not part of default cut list."""
    shape = tuple(row["shape"])
    img = np.asarray(row["image"], dtype=np.float32).reshape(shape)
    seg = np.asarray(row["segmap"], dtype=np.int32).reshape(shape)
    target = seg == 1
    if not np.any(target):
        return False
    bg = seg == 0
    bg_std = float(np.nanstd(img[bg])) if np.any(bg) else float(np.nanstd(img))
    if not np.isfinite(bg_std) or bg_std <= 0:
        return True
    cx, cy = map(float, row["center_xy"])
    smooth = gaussian_filter(np.nan_to_num(img, nan=0.0), sigma=1.2)
    peaks = (smooth == maximum_filter(smooth, size=5)) & target & (smooth > min_peak_snr * bg_std)
    py, px = np.where(peaks)
    if len(px) <= 1:
        return True
    vals = smooth[py, px]
    dists = np.hypot(px - cx, py - cy)
    central = vals[dists <= 3.0]
    central_peak = float(central.max()) if len(central) else float(vals.max())
    far = vals[dists >= min_peak_dist_px]
    return central_peak <= 0 or not (len(far) and float(far.max()) >= secondary_peak_ratio * central_peak)


def _has_no_close_companion(row, min_distance_px=5):
    shape = tuple(row["shape"])
    
    seg_data = row.get("segmap")
    if seg_data is None:
        seg = np.zeros(shape, dtype=np.int32)
    else:
        seg = np.asarray(seg_data, dtype=np.int32).reshape(shape)

    target = seg == 1

    if not np.any(target):
        return False

    y, x = np.ogrid[-5:6, -5:6]
    disk_5 = (x**2 + y**2) <= 5**2
    protected_target = binary_dilation(target, structure=disk_5)

    # Find all companion labels.
    companion_labels = np.unique(seg)
    companion_labels = companion_labels[
        (companion_labels != 0) & (companion_labels != 1)
    ]

    for label in companion_labels:
        # Centroid is returned in (y, x) order.
        cy, cx = center_of_mass(seg == label)

        # Convert centroid to nearest pixel.
        cy = int(round(cy))
        cx = int(round(cx))

        # Check whether the centroid lies inside the dilated target.
        if (
            0 <= cy < protected_target.shape[0]
            and 0 <= cx < protected_target.shape[1]
            and protected_target[cy, cx]
        ):
            return False

    return True

def _not_much_overlap(row, max_overlap_frac=0.2, buffer_px=2):
    shape = tuple(row["shape"])
        
    seg_data = row.get("segmap")
    if seg_data is None:
        seg = np.zeros(shape, dtype=np.int32)
    else:
        seg = np.asarray(seg_data, dtype=np.int32).reshape(shape)

    target = seg == 1
    companions = (seg > 1)

    target_area = int(np.sum(target))
    if target_area == 0 or not np.any(companions):
        return True

    # Expand companions slightly since segmap is flattened and can't hold true overlap
    companions_buf = binary_dilation(companions, iterations=buffer_px)
    overlap_pixels = int(np.sum(target & companions_buf))
    overlap_frac = overlap_pixels / target_area

    return overlap_frac <= max_overlap_frac


def build_cuts(
    df: pd.DataFrame,
    ref_band="i",
    cutout_pix=59,
    snr_min=5.0,
    k_ellipse=3.0,
) -> pd.DataFrame:
    """Build the notebook's boolean PASS masks. True means the row passes."""
    cuts = {}
    idx = df.index
    cuts["cut_1a_euclid_not_spurious"] = (
        df["euclid_spurious_flag"].fillna(0) == 0
        if "euclid_spurious_flag" in df else pd.Series(True, index=idx)
    )
    cuts["cut_1b_euclid_extended"] = (
        df["euclid_extended_flag"].fillna(1) == 1
        if "euclid_extended_flag" in df else pd.Series(True, index=idx)
    )
    cuts["cut_2_copaings_sb0"] = (
        df["blending_entropy_Euclid"] == 0.0
        if "blending_entropy_Euclid" in df else pd.Series(True, index=idx)
    )

    half = cutout_pix // 2
    margin_ok = pd.Series(True, index=idx)
    margin_ok &= df["shape"].apply(lambda s: list(s) == [cutout_pix, cutout_pix])
    margin_ok &= df["center_xy"].apply(lambda xy: list(xy) == [half, half])
    cuts["cut_3_margin_29px"] = margin_ok

    cuts["cut_4_nodata_target_only"] = ~df.apply(
        lambda row: _damaged_or_nodata_in_row(
                row, ("NO_DATA",), ref_band, k_ellipse,
                exclude_neighbors=True, use_target_footprint_only=True,
        ),
        axis=1,
    )
    cuts["cut_5_damaged_k_ellipse"] = ~df.apply(
        lambda row: _damaged_or_nodata_in_row(
                row, DAMAGED_PLANES, ref_band, k_ellipse,
                use_target_footprint_only=True, exclude_neighbors=True,
                max_bad_frac=0.2,
        ),
        axis=1,
    )
    cuts["cut_6_cmodel_snr_gt_5"] = df[f"{ref_band}_snr"] > snr_min

    ref_xy = df["center_xy"].apply(tuple)
    astro_ok = pd.Series(True, index=idx)
    astro_ok &= df["center_xy"].apply(tuple) == ref_xy
    cuts["cut_7_astrometry_match"] = astro_ok

    cuts["cut_8_valid_footprint"] = df["footprint_valid"].fillna(False).astype(bool)
    cuts["cut_9_valid_segmap"] = df["mask_valid"].fillna(False).astype(bool)
    cuts["cut_10_valid_companions"] = df["all_companions_valid"].fillna(False).astype(bool)
    
    MIN_COMPANION_DISTANCE = 5
    cuts["cut_11_no_close_companion"] = df.apply(
        lambda row: _has_no_close_companion(
            row,
            min_distance_px=MIN_COMPANION_DISTANCE,
        ),
        axis=1,
    )

    MAX_OVERLAP_FRAC = 0.15
    cuts["cut_12_not_much_overlap"] = df.apply(
        lambda row: _not_much_overlap(
            row,
            max_overlap_frac=MAX_OVERLAP_FRAC,
        ),
        axis=1,
    )
    
    return pd.DataFrame(cuts, index=idx)


def _ks(sub: pd.Series, baseline: pd.Series):
    sub, baseline = sub.dropna(), baseline.dropna()
    if len(sub) < 2 or len(baseline) < 2:
        return np.nan, np.nan
    result = ks_2samp(baseline, sub)
    return float(result.statistic), float(result.pvalue)


def evaluate_cuts(
    input_path,
    output_dir,
    ref_band="i",
    cutout_pix=59,
    k_ellipse=3.0,
    snr_min=5.0,
    waterfall_cuts=None,
):
    """Load input, derive columns, evaluate cuts and write parquet/CSV outputs."""
    input_path, output_dir = Path(input_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(input_path)
    df = add_derived_columns(df, ref_band)
    cuts_df = build_cuts(df, ref_band, cutout_pix, snr_min, k_ellipse)
    cuts_df.to_parquet(output_dir / "cut_masks.parquet")

    waterfall_cuts = waterfall_cuts or DEFAULT_WATERFALL_CUTS
    mag_col, ell_col = f"{ref_band}_cModel_mag", f"{ref_band}_ellipticity"
    mag_base, ell_base = df[mag_col].dropna(), df[ell_col].dropna()
    rows = [dict(
        step="baseline (all)", n_kept=len(df), n_rejected_step=0,
        frac_kept=1.0, seq_ks_mag_D=0.0, seq_ks_mag_p=1.0,
        seq_ks_ell_D=0.0, seq_ks_ell_p=1.0,
        single_ks_mag_D=0.0, single_ks_ell_D=0.0,
    )]
    cumulative = pd.Series(True, index=df.index)
    for name in waterfall_cuts:
        if name not in cuts_df:
            continue
        previous_n = int(cumulative.sum())
        cumulative &= cuts_df[name]
        selected = df.loc[cumulative]
        single = df.loc[cuts_df[name]]
        km_d, km_p = _ks(selected[mag_col], mag_base)
        ke_d, ke_p = _ks(selected[ell_col], ell_base)
        skm_d, _ = _ks(single[mag_col], mag_base)
        ske_d, _ = _ks(single[ell_col], ell_base)
        rows.append(dict(
            step=name, n_kept=int(cumulative.sum()),
            n_rejected_step=previous_n-int(cumulative.sum()),
            frac_kept=float(cumulative.mean()),
            seq_ks_mag_D=km_d, seq_ks_mag_p=km_p,
            seq_ks_ell_D=ke_d, seq_ks_ell_p=ke_p,
            single_ks_mag_D=skm_d, single_ks_ell_D=ske_d,
        ))

    summary = pd.DataFrame(rows)
    final_df = df.loc[cumulative].copy()
    summary.to_csv(output_dir / "cut_summary.csv", index=False)
    final_df.to_parquet(output_dir / "final_sample.parquet")
    df.to_parquet(output_dir / "derived_input.parquet")
    return df, cuts_df, summary, final_df
