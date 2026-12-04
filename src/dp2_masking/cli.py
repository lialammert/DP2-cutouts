# Lia Lammert

import argparse
from pathlib import Path
import pandas as pd
import yaml

from dp2_masking.copaings_runner import run_copaings_pipeline, select_isolated_galaxies
from dp2_masking.euclid_tap import fetch_euclid_q1_catalog
from dp2_masking.rubin_tap import fetch_catalog


def main():
    parser = argparse.ArgumentParser(
        description="Fetch Rubin DP2 & Euclid Q1 catalogs and identify isolated galaxies with copaings."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    parser.add_argument("--case-name", default="ecdfs_run", help="Run folder name under out-root.")
    parser.add_argument("--out-root", default="./data/copaings_runs", help="Base directory for copaings outputs.")
    parser.add_argument("--cache-dir", default="./tap_cache", help="Directory to cache raw TAP Parquet files.")
    parser.add_argument("--bands", nargs="+", default=["r", "i"], help="Bands for Rubin shape/flag columns.")
    parser.add_argument("--refresh-tap", action="store_true", help="Re-query TAP even if cache files exist.")
    parser.add_argument("--verify", action="store_true", help="Compare stage counts against cfg['reference'].")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    lsst_cache = cache_dir / f"{args.case_name}_lsst_tap.parquet"
    euclid_cache = cache_dir / f"{args.case_name}_euclid_tap.parquet"

    # 1. Fetch or load cached TAP tables
    if not args.refresh_tap and lsst_cache.exists() and euclid_cache.exists():
        print(f"Loading cached TAP tables from {cache_dir}...")
        df_lsst = pd.read_parquet(lsst_cache)
        df_euclid = pd.read_parquet(euclid_cache)
    else:
        print("Querying Rubin DP2 and Euclid Q1 TAP services...")
        df_lsst = fetch_catalog(cfg, bands=args.bands, query_type="all", for_copaings=True)
        df_euclid = fetch_euclid_q1_catalog(cfg)
        df_lsst.to_parquet(lsst_cache)
        df_euclid.to_parquet(euclid_cache)

    print(f"Loaded {len(df_lsst):,} Rubin objects and {len(df_euclid):,} Euclid objects.")

    # 2. Run copaings (fof -> eot -> eot_merge -> magfit -> sb -> sb_merge)
    df_vetted = run_copaings_pipeline(
        cfg,
        df_lsst,
        df_euclid,
        case_name=args.case_name,
        out_root=args.out_root,
        verify=args.verify,
    )

    # 3. Save vetted full catalog + isolated 1-to-1 galaxy subset
    run_dir = Path(args.out_root) / args.case_name
    vetted_out = run_dir / "rubin_vetted.parquet"
    isolated_out = run_dir / "rubin_isolated.parquet"

    df_isolated = select_isolated_galaxies(df_vetted)
    df_vetted.to_parquet(vetted_out)
    df_isolated.to_parquet(isolated_out)

    print(f"Saved {len(df_vetted):,} vetted Rubin objects  -> {vetted_out}")
    print(f"Saved {len(df_isolated):,} isolated Rubin galaxies -> {isolated_out}")


if __name__ == "__main__":
    main()