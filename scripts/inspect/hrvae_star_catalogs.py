# hrvae_star_catalogs.py
# Anna Preto
# AstroDeep Project
# HR-VAE (2026-12-01, Anna): which catalogue classifies the bright peripheral sources that dominate the D2 scene NLL
# (outlier_sources.json, hrvae_outlier_sources.py) as stars. For the top scenes, the source at the peak is looked up in
# every catalogue of its patch: the copaings Euclid table (catalogs/euclid.parquet), the MER box (sources.euclid_hf
# read_box) and the Rubin table (lsst_sb.parquet); all their columns are listed once, then, for each source, the
# values of the columns whose name suggests a classification (point-like, star, extendedness, class, size, flag,
# saturation, probability, mag). Read only. Usage: python scripts/inspect/hrvae_star_catalogs.py <ML config> [--n 10]

import argparse
import json
import re

import numpy as np

KEEP = re.compile(r"point|star|ext|class|size|flag|satur|prob|mag|fwhm|radius|psf|spread|gaia", re.I)


def main():
    import pandas as pd

    from dp2_cutouts.deblend import data
    from dp2_cutouts.mlconfig import MLConfig
    from dp2_cutouts.pairs.common import sky_offset_arcsec
    from dp2_cutouts.pipeline.patches import load_patches, patch_case
    from dp2_cutouts.sources import euclid_hf
    from dp2_cutouts.stages.catalog_table import copaings_dir
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    cfg = MLConfig.load(a.config)
    d = data.deblend_dir(cfg) / "diagnostics" / "hrvae_masks"
    top = [t for t in json.loads((d / "outlier_sources.json").read_text())["top"] if "error" not in t][:a.n]
    st = data.Store(cfg.dataset_dir("d2"), ("group_id", "euclid_ra", "euclid_dec", "euclid_subpixel_dx",
                                            "euclid_subpixel_dy"))
    pcfg = cfg.pipeline()
    vs = float(cfg["euclid"]["pixel_scale"])
    shown = set()
    for t in top:
        m = st.meta.iloc[t["row"]]
        name = str(m["group_id"]).split(":")[0]
        case = patch_case(pcfg, load_patches(pcfg, [name])[0])
        n = 119
        tx, ty = (n - 1) / 2 + float(m["euclid_subpixel_dx"]), (n - 1) / 2 + float(m["euclid_subpixel_dy"])
        w0, n0 = (t["peak_xy"][0] - tx) * vs, (t["peak_xy"][1] - ty) * vs
        cats = {}
        cdir = copaings_dir(case)
        for lab, loader in (("copaings euclid", lambda: pd.read_parquet(cdir / "catalogs" / "euclid.parquet")),
                            ("MER box", lambda: euclid_hf.read_box(case)),
                            ("Rubin lsst_sb", lambda: pd.read_parquet(cdir / "lsst_sb.parquet"))):
            try:
                cats[lab] = loader()
            except Exception as e:  # noqa: BLE001 - reported
                print(f"[{name}] {lab}: not readable ({e!r})")
        print(f"\n===== row {t['row']} (patch {name}), peak {t['peak_sigma']:.3g} sigma at {np.hypot(w0, n0):.1f}\" from the target")
        for lab, c in cats.items():
            ra = next((k for k in c.columns if k.lower() in ("ra", "mer_catalogue_right_ascension", "coord_ra")), None)
            de = next((k for k in c.columns if k.lower() in ("dec", "mer_catalogue_declination", "coord_dec")), None)
            if lab not in shown:
                print(f"  [{lab}] columns ({len(c.columns)}): {list(c.columns)}")
                shown.add(lab)
            if ra is None or de is None:
                print(f"  [{lab}] no RA / Dec column found")
                continue
            w, nn = sky_offset_arcsec(float(m["euclid_ra"]), float(m["euclid_dec"]), c[ra].to_numpy(float),
                                      c[de].to_numpy(float))
            dd = np.hypot(np.asarray(w) - w0, np.asarray(nn) - n0)
            j = int(np.nanargmin(dd))
            vals = {k: c.iloc[j][k] for k in c.columns if KEEP.search(k)}
            print(f"  [{lab}] nearest at {dd[j]:.2f}\": " + ", ".join(f"{k}={v}" for k, v in vals.items()))


if __name__ == "__main__":
    main()
