#!/usr/bin/env python3
"""
Run the full cut + plotting workflow.

CLI:
  python src/dp2_masking/scripts/run_workflow.py --input data/test_random.parquet --compare --comp-file data/test_random_comparison.parquet --output results
  python src/dp2_masking/scripts/run_workflow.py --input data/test_random.parquet --output results --no-show
  python src/dp2_masking/scripts/run_workflow.py --input data/test_random.parquet --output results \
      --bands i --ref-band i --rejected-cut cut_5_damaged_k_ellipse

Notebook:
  from run_workflow import run
  result = run("data/test_random.parquet", "results", show=True)
  df, cuts_df, summary, final_df = result
"""
import argparse
from pathlib import Path
import pandas as pd

from dp2_masking.apply_cuts import evaluate_cuts
from dp2_masking.plotting import plot_all


def run(input_path, output_dir="results", ref_band="i",
        cutout_pix=59, k_ellipse=3.0, snr_min=5.0,
        rejected_cut="cut_5_damaged_k_ellipse", n_show=12, show=True, compare=False, comp_file=None):
    output_dir = Path(output_dir)
    df, cuts_df, summary, final_df = evaluate_cuts(
        input_path=input_path,
        output_dir=output_dir,
        ref_band=ref_band,
        cutout_pix=cutout_pix,
        k_ellipse=k_ellipse,
        snr_min=snr_min,
    )
    if compare and comp_file is not None:
        comp_df = pd.read_parquet(comp_file)
    summary.to_csv(output_dir / "cut_summary.csv", index=False)
    print("\nCut summary:")
    print(summary.to_string(index=False))
    print(f"\nInput rows: {len(df):,}")
    print(f"Final rows: {len(final_df):,} ({100*len(final_df)/max(len(df),1):.2f}%)")
    plot_all(
        df, cuts_df, summary, final_df,
        ref_band=ref_band, output_dir=output_dir, sort_by="i_snr",
        rejected_cut=rejected_cut, n_show=n_show, show=show, compare=compare, comp_df=comp_df,
    )
    print(f"\nOutputs written to: {output_dir.resolve()}")
    return df, cuts_df, summary, final_df


def main():
    parser = argparse.ArgumentParser(description="Apply catalogue cuts and make diagnostic plots.")
    parser.add_argument("--input", required=True, help="Input Parquet catalogue")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--bands", nargs="+", default=["i"], help="Bands to evaluate")
    parser.add_argument("--ref-band", default="i", help="Reference band for mag/SNR/shape")
    parser.add_argument("--cutout-pix", type=int, default=59)
    parser.add_argument("--k-ellipse", type=float, default=3.0)
    parser.add_argument("--snr-min", type=float, default=5.0)
    parser.add_argument("--rejected-cut", default="cut_5_damaged_k_ellipse",
                        help="Cut whose rejected examples should be plotted; use 'none' to skip")
    parser.add_argument("--n-show", type=int, default=12)
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening windows")
    parser.add_argument("--compare", action="store_true", help="Compare distributions with another region of the sky)")
    parser.add_argument("--comp-file", default=None, help="Parquet file for comparison region (if --compare is set)")
    args = parser.parse_args()
    run(
        args.input, args.output, args.bands, args.ref_band, args.cutout_pix,
        args.k_ellipse, args.snr_min,
        None if args.rejected_cut.lower() == "none" else args.rejected_cut,
        args.n_show, not args.no_show, args.compare, args.comp_file
    )


if __name__ == "__main__":
    main()
