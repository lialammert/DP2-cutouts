# partner_geometry.py
# Anna Preto
# AstroDeep Project
# B-Oracle (2026-12-01): writes <D2>/partner_geometry.parquet (+ .json summary), the companion of every D2 target of a
# group of two Euclid objects (catalogue RA / Dec, VIS magnitude, VIS-PSF-convolved semi-major axis), from the copaings
# Euclid catalogue of each patch (deblend/geometry.build_partner_table). CPU, a few minutes; no image is read.
# Checks: the companion's catalogue magnitude and separation must agree with the D2 metadata (partner_vis_mag,
# partner_sep_arcsec), else nothing is written.
# Usage: python scripts/inspect/partner_geometry.py <ML config>   (DP2_CONFIG: the pipeline config)

import argparse


def main():
    from dp2_cutouts.deblend.geometry import build_partner_table
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    a = ap.parse_args()
    build_partner_table(MLConfig.load(a.config))


if __name__ == "__main__":
    main()
