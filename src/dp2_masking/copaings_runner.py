# Lia Lammert

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd


def _import_copaings(friendly_path: str):
    """Ensure `friendly` is on sys.path before importing copaings modules."""
    friendly_dir = str(Path(os.path.expanduser(friendly_path)).resolve())
    if friendly_dir not in sys.path:
        sys.path.insert(0, friendly_dir)

    import copaings.stages as cp_stages
    from copaings.catalogs import EUCLID_PIXEL_SCALE, add_ellipticity_lsst, mag_err, nJy2mag
    from copaings.cli import run_stage
    from copaings.config import DEFAULT_LSST_COLUMNS, Case

    return (
        cp_stages,
        Case,
        DEFAULT_LSST_COLUMNS,
        nJy2mag,
        mag_err,
        add_ellipticity_lsst,
        EUCLID_PIXEL_SCALE,
        run_stage,
    )


def _resolve_circle(cfg: dict) -> dict | None:
    """Resolve `sky_circle` from top-level config or fallback `cfg['rubin']`."""
    if cfg.get("sky_circle"):
        print("using sky-circle")
        return cfg["sky_circle"]
    rc = cfg.get("rubin", {})
    if all(k in rc for k in ("RA", "DEC", "rad")) and not cfg.get("sky_box"):
        return {"RA": rc["RA"], "DEC": rc["DEC"], "rad": rc["rad"]}
    return None


def filter_to_config_region(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Apply exact client-side `sky_circle` or `sky_box` filtering to a catalog with `ra`, `dec`."""
    circle = _resolve_circle(cfg)
    if circle is not None:
        ra0 = np.radians(float(circle["RA"]))
        dec0 = np.radians(float(circle["DEC"]))
        r_rad = np.radians(float(circle["rad"]))

        ra = np.radians(df["ra"].to_numpy(dtype=np.float64))
        dec = np.radians(df["dec"].to_numpy(dtype=np.float64))
        dra = ra - ra0
        ddec = dec - dec0
        a = np.sin(ddec / 2.0) ** 2 + np.cos(dec0) * np.cos(dec) * np.sin(dra / 2.0) ** 2
        sep = 2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
        return df[sep <= r_rad].reset_index(drop=True)

    if cfg.get("sky_box"):
        print("Using sky-box")
        r0, r1, d0, d1 = cfg["sky_box"]
        return df[df["ra"].between(r0, r1) & df["dec"].between(d0, d1)].reset_index(drop=True)

    # Tract-only mode (no circle or box filter)
    return df.reset_index(drop=True)


def prepare_case_from_tap(
    cfg: dict,
    df_lsst_tap: pd.DataFrame,
    df_euclid_tap: pd.DataFrame,
    case_name: str = "ecdfs_run",
    out_root: str = "./data/copaings_runs",
):
    """Stage Rubin and Euclid TAP DataFrames into a Euclid-only `copaings` Case."""
    (
        _,
        Case,
        DEFAULT_LSST_COLUMNS,
        nJy2mag,
        mag_err,
        add_ellipticity_lsst,
        EUCLID_PIXEL_SCALE,
        _,
    ) = _import_copaings(cfg["copaings"]["friendly_path"])

    cp = cfg["copaings"]
    sky_box = list(cfg["sky_box"]) if (cfg.get("sky_box") and not _resolve_circle(cfg)) else []

    case = Case(
        name=case_name,
        out_root=out_root,
        sky_box=sky_box,
        linking_length=float(cp["linking_length"]),
        mag_cut=float(cp["mag_cut"]),
        euclid_region=cp["euclid_region"],
        eot_dense_max=int(cp["eot_dense_max"]),
        n_eot_tasks=int(cp["n_eot_tasks"]),
        n_sb_tasks=int(cp["n_sb_tasks"]),
        telescopes=["Euclid"],
    )

    # 1. Format LSST DataFrame
    lsst = pd.DataFrame({
        internal: (df_lsst_tap[tap_col].to_numpy() if tap_col in df_lsst_tap.columns else np.nan)
        for internal, tap_col in DEFAULT_LSST_COLUMNS.items()
    })
    lsst["objectId"] = df_lsst_tap["objectId"].to_numpy()
    lsst["tract_id"] = df_lsst_tap["tract"].to_numpy() if "tract" in df_lsst_tap.columns else 0

    sigma_psf = np.sqrt((lsst["psf_ixx"] + lsst["psf_iyy"]) * case.lsst_pixel_scale**2 / 2.0)
    lsst["psf_fwhm_i"] = 2.0 * np.sqrt(2.0 * np.log(2.0)) * sigma_psf

    if lsst["i_extendedness"].notna().any():
        lsst = lsst[lsst["i_extendedness"] == 1].reset_index(drop=True)

    lsst = filter_to_config_region(lsst, cfg)

    ra0, dec0 = lsst["ra"].mean(), lsst["dec"].mean()
    lsst["x"] = (ra0 - lsst["ra"]) * np.cos(np.radians(lsst["dec"])) * 3600.0 / case.lsst_pixel_scale
    lsst["y"] = (lsst["dec"] - dec0) * 3600.0 / case.lsst_pixel_scale
    add_ellipticity_lsst(lsst)

    with np.errstate(divide="ignore", invalid="ignore"):
        for b in "ugrizy":
            lsst[f"{b}_cModel_mag"] = nJy2mag(lsst[f"{b}_cModelFlux"])

    lsst["vis_blendedness"] = lsst["i_blendedness"]
    lsst["blendedness"] = lsst["i_blendedness"]
    lsst["in_euclid_footprint"] = True

    # 2. Format Euclid DataFrame
    flux_col = (
        "flux_vis_1fwhm_aper"
        if "flux_vis_1fwhm_aper" in df_euclid_tap.columns
        else "flux_vis_2fwhm_aper"
    )
    fluxerr_col = (
        "fluxerr_vis_1fwhm_aper"
        if "fluxerr_vis_1fwhm_aper" in df_euclid_tap.columns
        else "fluxerr_vis_2fwhm_aper"
    )

    euclid = pd.DataFrame({
        "object_id": df_euclid_tap["object_id"].to_numpy(),
        "segmentation_map_id": df_euclid_tap["segmentation_map_id"].to_numpy(),
        "tile_index": df_euclid_tap["tile_index"].to_numpy() if "tile_index" in df_euclid_tap.columns else np.nan,
        "ra": df_euclid_tap["ra"].to_numpy(),
        "dec": df_euclid_tap["dec"].to_numpy(),
        "position_angle_true": df_euclid_tap["position_angle"].to_numpy() + 90.0,
        "size_true": df_euclid_tap["semimajor_axis"].to_numpy() * EUCLID_PIXEL_SCALE,
        "ellipticity": df_euclid_tap["ellipticity"].to_numpy(),
        "vis_flux": df_euclid_tap[flux_col].to_numpy() * 1e3,
        "vis_fluxErr": df_euclid_tap[fluxerr_col].to_numpy() * 1e3,
        "is_extended": (
            df_euclid_tap["extended_flag"].fillna(1).to_numpy()
            if ("extended_flag" in df_euclid_tap.columns and df_euclid_tap["extended_flag"].notna().any())
            else 1
        ),
        "extended_flag": (
            df_euclid_tap["extended_flag"].to_numpy()
            if "extended_flag" in df_euclid_tap.columns
            else np.nan
        ),
        "spurious_flag": (
            df_euclid_tap["spurious_flag"].to_numpy()
            if "spurious_flag" in df_euclid_tap.columns
            else np.nan
        ),
        "point_like_prob": (
            df_euclid_tap["point_like_prob"].to_numpy()
            if "point_like_prob" in df_euclid_tap.columns
            else np.nan
        ),
    })

    euclid = filter_to_config_region(euclid, cfg)
    euclid = euclid.sort_values("object_id").drop_duplicates(subset=["ra", "dec"]).reset_index(drop=True)

    euclid["size_minor_true"] = euclid["size_true"] * (1.0 - euclid["ellipticity"])
    with np.errstate(divide="ignore", invalid="ignore"):
        euclid["vis_mag"] = nJy2mag(euclid["vis_flux"])
        euclid["vis_magErr"] = mag_err(euclid["vis_flux"], euclid["vis_fluxErr"])
    theta = np.radians(euclid["position_angle_true"])
    euclid["e1"] = euclid["ellipticity"] * np.cos(2.0 * theta)
    euclid["e2"] = euclid["ellipticity"] * np.sin(2.0 * theta)
    euclid["in_lsst_footprint"] = True
    euclid["mag_i"] = euclid["vis_mag"]

    # 3. Record n_raw, apply mag_cut, and record n_after_cut
    meta = {"n_raw": {"LSST": len(lsst), "Euclid": len(euclid)}}
    m = case.mag_cut
    lsst = lsst[lsst["i_cModel_mag"] <= m].reset_index(drop=True)
    euclid = euclid[euclid["vis_mag"] <= m].reset_index(drop=True)
    meta["n_after_cut"] = {"LSST": len(lsst), "Euclid": len(euclid)}

    lsst.to_parquet(case.path("catalogs", "lsst.parquet"))
    euclid.to_parquet(case.path("catalogs", "euclid.parquet"))
    with open(case.path("catalogs", "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return case, meta


def verify_against_reference(case, meta: dict, ref: dict, friendly_path: str) -> None:
    """Compare stage counts against reference benchmarks."""
    cp_stages, *_ = _import_copaings(friendly_path)
    with open(case.path("groups", "E_fof_stats.json"), encoding="utf-8") as f:
        fof_stats = json.load(f)
    eot_groups = cp_stages.load_groups(case, "Euclid")
    with open(case.path("sb", "sb_merge_stats.json"), encoding="utf-8") as f:
        sb_stats = json.load(f)["Euclid"]

    actual = {
        "n_raw": meta["n_raw"],
        "n_after_cut": meta["n_after_cut"],
        "fof_groups_Euclid": fof_stats["n_groups"],
        "eot_groups_Euclid": len(eot_groups),
        "sb_merge_Euclid": {
            "n_one_to_one_zero": sb_stats["n_one_to_one_zero"],
            "n_no_overlap_minus1": sb_stats["n_no_overlap_minus1"],
            "n_computed": sb_stats["n_computed"],
        },
    }

    print("\n================ REFERENCE COMPARISON ================")
    for key, exp_val in ref.items():
        got_val = actual[key]
        status = "MATCH" if got_val == exp_val else "DIFF"
        print(f"{key:<20} [{status}]\n  actual:   {got_val}\n  expected: {exp_val}")


def attach_euclid_flags(
    lsst_sb: pd.DataFrame,
    case_dir: Path | str,
    friendly_path: str | None = None,
) -> pd.DataFrame:
    """
    Attach matched Euclid morphology/quality flags (`euclid_object_id`,
    `euclid_extended_flag`, `euclid_spurious_flag`, `euclid_point_like_prob`)
    from `catalogs/euclid.parquet` + `groups/` onto `lsst_sb`.
    """
    case_path = Path(case_dir)
    euclid_path = case_path / "catalogs" / "euclid.parquet"
    if not euclid_path.exists():
        return lsst_sb

    euclid_cat = pd.read_parquet(euclid_path)
    needed = {"object_id", "extended_flag", "spurious_flag", "point_like_prob"}
    if not needed.issubset(euclid_cat.columns):
        return lsst_sb

    if friendly_path is None:
        import copaings.stages as cp_stages
        from copaings.config import Case
    else:
        cp_stages, Case, *_ = _import_copaings(friendly_path)

    case = Case(name=case_path.name, out_root=str(case_path.parent))
    try:
        groups = cp_stages.load_groups(case, "Euclid")
    except FileNotFoundError:
        return lsst_sb

    n_lsst = len(lsst_sb)
    euc_id = np.full(n_lsst, np.nan, dtype=np.float64)
    euc_ext = np.full(n_lsst, np.nan, dtype=np.float64)
    euc_spur = np.full(n_lsst, np.nan, dtype=np.float64)
    euc_plike = np.full(n_lsst, np.nan, dtype=np.float64)
    euc_segmap_id = np.full(n_lsst, np.nan, dtype=np.float64)
    euc_tile_idx = np.full(n_lsst, np.nan, dtype=np.float64)

    vis_mag = euclid_cat["vis_mag"].to_numpy() if "vis_mag" in euclid_cat.columns else np.zeros(len(euclid_cat))
    obj_ids = euclid_cat["object_id"].to_numpy()
    ext_vals = euclid_cat["extended_flag"].to_numpy(dtype=np.float64)
    spur_vals = euclid_cat["spurious_flag"].to_numpy(dtype=np.float64)
    plike_vals = euclid_cat["point_like_prob"].to_numpy(dtype=np.float64)
    seg_map_ids = euclid_cat["segmentation_map_id"].to_numpy(dtype=np.int64)
    tile_idxs = euclid_cat["tile_index"].to_numpy(dtype=np.int64)

    for euc_idxs, lsst_idxs in groups:
        if len(euc_idxs) == 0 or len(lsst_idxs) == 0:
            continue
        euc_arr = np.asarray(euc_idxs, dtype=int)
        if len(euc_arr) == 1:
            primary = int(euc_arr[0])
        else:
            mags = vis_mag[euc_arr]
            primary = int(euc_arr[int(np.nanargmin(mags))]) if np.isfinite(mags).any() else int(euc_arr[0])

        for li in lsst_idxs:
            idx = int(li)
            if 0 <= idx < n_lsst:
                euc_id[idx] = obj_ids[primary]
                euc_ext[idx] = ext_vals[primary]
                euc_spur[idx] = spur_vals[primary]
                euc_plike[idx] = plike_vals[primary]
                euc_segmap_id[idx] = seg_map_ids[primary]
                euc_tile_idx[idx] = tile_idxs[primary]

    out = lsst_sb.copy()
    out["euclid_object_id"] = pd.Series(euc_id, index=out.index).astype("Int64")
    out["euclid_extended_flag"] = euc_ext
    out["euclid_spurious_flag"] = euc_spur
    out["euclid_point_like_prob"] = euc_plike
    out["euclid_segmentation_map_id"] = euc_segmap_id
    out["euclid_tile_index"] = euc_tile_idx
    return out


def run_copaings_pipeline(
    cfg: dict,
    df_lsst_tap: pd.DataFrame,
    df_euclid_tap: pd.DataFrame,
    case_name: str = "ecdfs_run",
    out_root: str = "./copaings_runs",
    verify: bool = False,
) -> pd.DataFrame:
    """
    Execute fof -> eot -> eot_merge -> magfit -> sb -> sb_merge (Euclid-only)
    and return the full Rubin DataFrame enriched with `vis_mag`,
    `blending_entropy_Euclid`, `purity_Euclid`, and matched Euclid flags.
    """
    friendly_path = cfg["copaings"]["friendly_path"]
    cp_stages, *_, run_stage = _import_copaings(friendly_path)
    case, meta = prepare_case_from_tap(
        cfg, df_lsst_tap, df_euclid_tap, case_name=case_name, out_root=out_root
    )

    cp_stages.TELESCOPES = ("Euclid",)
    cp_stages.load_cats = lambda c, lsst_name="lsst": (
        cp_stages.read_cat(c, lsst_name),
        {"Euclid": cp_stages.read_cat(c, "euclid")},
    )
    for stage in ("fof", "eot", "eot_merge", "magfit", "sb", "sb_merge"):
        print(f"--- Running copaings stage: {stage} ---")
        run_stage(case, stage, tel="Euclid", run_all=True)

    if verify and cfg.get("reference"):
        verify_against_reference(case, meta, cfg["reference"], friendly_path)

    lsst_sb = pd.read_parquet(case.path("lsst_sb.parquet"))
    lsst_sb = attach_euclid_flags(lsst_sb, Path(out_root) / case_name, friendly_path=friendly_path)
    lsst_sb = lsst_sb.drop_duplicates(subset=["objectId"])

    # Merge copaings columns back onto df_lsst_tap so all pixelFlags_* and metadata stay intact
    vet_cols = [
        c
        for c in (
            "objectId",
            "vis_mag",
            "blending_entropy_Euclid",
            "purity_Euclid",
            "euclid_object_id",
            "euclid_extended_flag",
            "euclid_spurious_flag",
            "euclid_point_like_prob",
            "euclid_segmentation_map_id",
            "euclid_tile_index",
        )
        if c in lsst_sb.columns
    ]
    df_tap_unique = df_lsst_tap.drop_duplicates(subset=["objectId"])
    df_merged = df_tap_unique.merge(lsst_sb[vet_cols], on="objectId", how="inner")
    return df_merged.drop_duplicates(subset=["objectId"]).reset_index(drop=True)


def select_isolated_galaxies(df_vetted: pd.DataFrame) -> pd.DataFrame:
    """Return confirmed isolated Rubin galaxies (1-to-1 match in Euclid, S_b == 0.0)."""
    return df_vetted[df_vetted["blending_entropy_Euclid"] == 0.0].reset_index(drop=True)