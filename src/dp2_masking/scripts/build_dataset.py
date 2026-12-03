# Lia Lammert
# Modes to run script to build dataset, depending on size
# 1. Sequential (safe default for < 100 objects)
# python scripts/build_dataset.py --query-type clean --mode sequential --bands r i --out data/clean_ri.parquet
# 2. Rate-limited parallel (2 workers @ 2 req/s)
# python scripts/build_dataset.py --mode parallel --bands r i --out data/clean_ri.parquet
# 3. Full-patch download + local slicing (fastest for dense patches)
# python scripts/build_dataset.py --mode full_patch --bands r i --out data/clean_ri.parquet

import argparse
from pathlib import Path
import yaml

from dp2_masking.rubin_tap import fetch_catalog
from dp2_masking.io_parquet import save_cutouts_parquet


def main():
    parser = argparse.ArgumentParser(description="Fetch DP2 catalog + cutouts and save to Parquet.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    parser.add_argument("--query-type", default="clean", choices=["all", "clean", "flagged", "blended"])
    parser.add_argument("--bands", nargs="+", default=["r", "i"])
    parser.add_argument("--cutout-pix", type=int, default=59)
    parser.add_argument("--mode", default="sequential", choices=["sequential", "parallel", "full_patch"])
    parser.add_argument("--out", default="data/dp2_cutouts.parquet")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    print("Querying Rubin DP2 TAP service")
    df_lsst = fetch_catalog(cfg, bands=args.bands, query_type=args.query_type, for_copaings=False)
    print(f"Fetched {len(df_lsst)} catalog rows ({args.query_type}).")

    saved = save_cutouts_parquet(
        cfg=cfg,
        df=df_lsst,
        bands=args.bands,
        output_path=Path(args.out),
        cutout_pix=args.cutout_pix,
        mode=args.mode,
    )
    print(f"Wrote {len(saved)} rows to {args.out}")


if __name__ == "__main__":
    main()