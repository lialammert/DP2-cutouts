# Lia Lammert
# Modes to run script to build dataset, depending on size
# 1. Sequential (safe default for < 100 objects)
# python scripts/build_dataset.py --query-type clean --mode sequential --bands r i --out data/clean_ri.parquet
# 2. Rate-limited parallel (2 workers @ 2 req/s)
# python scripts/build_dataset.py --mode parallel --bands r i --out data/clean_ri.parquet
# 3. Full-patch download + local slicing (fastest for dense patches)
# python scripts/build_dataset.py --mode full_patch --bands r i --out data/clean_ri.parquet

# Lia Lammert
# End-to-end DP2 dataset builder:
#   Step 1 (optional): Query full Rubin + Euclid catalogs and run copaings matching.
#   Step 2: Apply clean sample cuts (Rubin quality/flags + optional Euclid purity/entropy cuts).
#   Step 3: Slice cutouts, build 3-state segmaps (0=sky, 1=target, 2=neighbor), mask companions, save Parquet.
#
# Examples:
# 1. With copaings matching FIRST, then clean cuts, then cutouts + segmaps:
#    uv run python scripts/build_dataset.py \
#        --with-copaings \
#        --query-type clean \
#        --purity-min 0.9 \
#        --entropy-max 0.0 \
#        --mode full_patch \
#        --bands r i \
#        --out data/clean_copaings_ri.parquet
#
# 2. Rubin-only (skip copaings, apply clean cuts directly, save cutouts + segmaps):
#    uv run python scripts/build_dataset.py \
#        --query-type clean \
#        --mode full_patch \
#        --bands r i \
#        --out data/clean_ri.parquet

import argparse
from pathlib import Path
import pandas as pd
import yaml

from dp2_masking.rubin_tap import fetch_catalog, fetch_companion_catalog, apply_sample_cuts
from dp2_masking.euclid_tap import fetch_euclid_catalog
from dp2_masking.copaings_runner import attach_euclid_flags, run_copaings_pipeline
from dp2_masking.io_parquet import save_cutouts_parquet


def main():
    parser = argparse.ArgumentParser(description="Run copaings matching -> clean cuts -> cutouts & segmaps.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"), help="Path to YAML config.")
    parser.add_argument("--with-copaings", action="store_true", help="Step 1: Run LSST x Euclid copaings matching first.")
    parser.add_argument("--compare", action="store_true", help="Fetch comparison region for sanity check.")
    parser.add_argument("--case-name", default="ecdfs_run", help="Case directory name for copaings outputs.")
    parser.add_argument("--out-root", default="./copaings_runs", help="Root folder for intermediate copaings files.")
    parser.add_argument("--reuse-copaings", action="store_true", help="Load existing lsst_sb.parquet instead of re-running.")

    # Step 2: Sample selection cuts
    parser.add_argument(
        "--query-type",
        default=None,
        choices=["all", "clean", "flagged", "blended"],
        help="Rubin sample cuts (defaults to 'all' with --with-copaings, else 'clean').",
    )
    # parser.add_argument("--purity-min", type=float, default=None, help="Minimum purity_Euclid cut (e.g. 0.9).")
    # parser.add_argument("--entropy-max", type=float, default=None, help="Maximum blending_entropy_Euclid cut (e.g. 0.0).")

    # Step 3: Cutout slicing + segmap + companion masking
    parser.add_argument("--bands", nargs="+", default=["r", "i"])
    parser.add_argument("--cutout-pix", type=int, default=59)
    parser.add_argument("--mode", default="full_patch", choices=["sequential", "parallel", "full_patch"])
    parser.add_argument(
        "--save-cleaned",
        action="store_true",
        help="Also call mask_neighbors during packaging and store {band}_cleaned_image in Parquet.",
    )
    # parser.add_argument("--n-iter", type=int, default=5, help="Dilation iterations for --save-cleaned.")
    # parser.add_argument("--masking-method", type=str, default="donor", choices=["donor", "random"], help="Method for filling masked neighbors.")
    parser.add_argument("--shuffle", action="store_true", help="Fill masked neighbors with random sky pixels.")
    parser.add_argument("--noise-factor", type=float, default=0.0, help="Extra sky noise factor for --save-cleaned.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for --save-cleaned.")
    parser.add_argument("--out", type=Path, default=Path("data/dp2_cutouts.parquet"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    query_type = args.query_type or ("all" if args.with_copaings else "clean")

    if args.with_copaings:
        # ------------------------------------------------------------------
        # STEP 1: Fetch UNFILTERED Rubin + Euclid catalogs & run copaings
        # ------------------------------------------------------------------
        print("[Step 1] Querying full Rubin DP2 catalog (unfiltered) for copaings matching...")
        df_lsst = fetch_catalog(cfg, bands=args.bands, query_type="all", for_copaings=True)

        sb_path = Path(args.out_root) / args.case_name / "lsst_sb.parquet"
        if args.reuse_copaings and sb_path.exists():
            print(f"[Step 1] Reusing existing copaings results from {sb_path}")
            lsst_sb = pd.read_parquet(sb_path)
            lsst_sb = attach_euclid_flags(
                lsst_sb,
                Path(args.out_root) / args.case_name,
                friendly_path=cfg["copaings"]["friendly_path"],
            ).drop_duplicates(subset=["objectId"])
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
            df_lsst = df_lsst.merge(lsst_sb[vet_cols], on="objectId", how="inner")
        else:
            print("Fetching Euclid catalog...")
            df_euclid = fetch_euclid_catalog(cfg)
            df_lsst = run_copaings_pipeline(
                cfg=cfg,
                df_lsst_tap=df_lsst,
                df_euclid_tap=df_euclid,
                case_name=args.case_name,
                out_root=args.out_root,
            )
        df_lsst = df_lsst.drop_duplicates(subset=["objectId"]).reset_index(drop=True)
        print(f"[Step 1] {len(df_lsst)} sources after copaings matching.")
        print(len(df_lsst))
        # ------------------------------------------------------------------
        # STEP 2: Apply clean sample cuts AFTER copaings matching
        # ------------------------------------------------------------------
        print(f"[Step 2] Applying '{query_type}' Rubin cuts")
        df_clean = apply_sample_cuts(df_lsst, cfg=cfg, bands=args.bands, query_type=query_type)
        print(f"[Step 2] {len(df_clean)} clean target sources remaining.")
    else:
        # Rubin-only path (no copaings)
        print(f"Querying Rubin DP2 TAP service ({query_type})...")
        df_clean = fetch_catalog(cfg, bands=args.bands, query_type=query_type, for_copaings=False)
        df_clean = df_clean.drop_duplicates(subset=["objectId"]).reset_index(drop=True)
        print(f"Fetched {len(df_clean)} catalog rows.")

    if args.compare:
        print("Fetching comparison region for sanity check...")
        df_comparison = fetch_companion_catalog(cfg, bands=args.bands)
        df_comparison.to_parquet(f"{args.out}_comparison.parquet", index=False)
        print(f"Fetched and saved {len(df_comparison)} comparison-region catalog rows.")

    # ----------------------------------------------------------------------
    # STEP 3: Slice cutouts, build segmaps (0, 1, 2), mask companions, save
    # ----------------------------------------------------------------------
    print(f"[Step 3] Extracting {args.cutout_pix}x{args.cutout_pix} cutouts + segmaps ({args.mode})...")
    #masking parameters
    mask_cfg = cfg["masking"]
    saved = save_cutouts_parquet(
        cfg=cfg,
        df_all=df_lsst,
        df=df_clean,
        bands=args.bands,
        output_path=args.out,
        cutout_pix=args.cutout_pix,
        mode=args.mode,
        save_cleaned=args.save_cleaned,
        masking_method=mask_cfg["masking_method"],
        n_iter=mask_cfg["n_iter"],
        shuffle=args.shuffle,
        noise_factor=args.noise_factor,
        seed=args.seed,
    )
    print(f"[Done] Wrote {len(saved)} rows (cutouts + segmaps + metadata) to {args.out}")


if __name__ == "__main__":
    main()