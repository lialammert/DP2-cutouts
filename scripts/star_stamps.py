"""
Star stamps and cell-PSF stamps for checking the coadd PSF model against real stars
(dbv-pipeline notebooks/psf_investigation.ipynb, section 11; implementation guide §3.4).

For every Rubin point source of one patch (griz_model_extendedness below the threshold) whose stamp fits in the
patch, this writes the coadd flux, variance and mask-bit stamps (size x size, centred on the nearest pixel, all
bands), the cell PSF evaluated at the star (sources.rubin_butler.psf_stamp, the same call as the galaxy stamps), the
sub-pixel offset, the catalogue fluxes and the distance to the nearest other catalogue object. No selection on
magnitude, isolation or masks is made here: the notebook does it.

Run in the data environment (LSST stack), on a node with memory for one patch (a few GB):
    scripts/env_data.sh python <DP2-cutouts>/scripts/star_stamps.py \
        --config /pscratch/sd/l/laliotis/dbv/test1/work/dp2_cutouts/config_MakeCutouts.yaml \
        --tract 5063 --patch 34 --out /pscratch/sd/l/laliotis/dbv/test1/work/star_stamps_5063_34.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dp2_cutouts.config import Config
from dp2_cutouts.sources.rubin_butler import load_patch, psf_stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="DP2-cutouts config (config_MakeCutouts.yaml)")
    parser.add_argument("--tract", type=int, required=True)
    parser.add_argument("--patch", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=None,
                        help="Rubin object table with stars (default <data_root>/rubin_data/catalog/object_box.parquet)")
    parser.add_argument("--size", type=int, default=None, help="stamp size, odd (default: the config's psf_px)")
    parser.add_argument("--extendedness-max", type=float, default=0.5)
    parser.add_argument("--extendedness-column", default="griz_model_extendedness")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    bands = list(cfg["bands"])
    size = int(args.size or cfg["psf_px"])
    if size % 2 != 1:
        raise ValueError("--size must be odd")
    half = size // 2

    cat_path = args.catalog or cfg.data("rubin_data", "catalog", "object_box.parquet", makedirs=False)
    cat = pd.read_parquet(cat_path)
    ra, dec = cat["coord_ra"].to_numpy(float), cat["coord_dec"].to_numpy(float)
    stars = cat[(cat[args.extendedness_column] < args.extendedness_max)
                & (cat["tract"] == args.tract) & (cat["patch"] == args.patch)]
    print(f"{len(stars)} point sources in {args.tract}/{args.patch} (of {len(cat)} objects in the catalogue)")

    # Distance to the nearest other object of the whole catalogue (flat-sky, arcsec)
    cosd = np.cos(np.deg2rad(np.median(dec)))
    xy = np.c_[ra * cosd, dec] * 3600.0
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(xy).query(np.c_[stars["coord_ra"] * cosd, stars["coord_dec"]] * 3600.0, k=2)
    nearest = dist[:, 1]

    img = load_patch(cfg, args.tract, args.patch)
    C, H, W = img["flux"].shape
    out = {k: [] for k in ("object_id", "ra", "dec", "x_tract", "y_tract", "offset_x", "offset_y",
                           "nearest_arcsec", "flux", "variance", "maskbits", "psf", "psf_ok")}
    cmodel = {b: [] for b in bands}
    for (_, row), near in zip(stars.iterrows(), nearest):
        pos = np.array([w.world_to_pixel_values(row.coord_ra, row.coord_dec) for w in img["wcs"]], float)
        x, y = pos[bands.index("i")]
        ix, iy = int(np.floor(x + 0.5)), int(np.floor(y + 0.5))
        if not (half <= ix < W - half and half <= iy < H - half):
            continue
        box = np.s_[:, iy - half:iy + half + 1, ix - half:ix + half + 1]
        xt, yt = img["x0"] + x, img["y0"] + y
        psfs = [psf_stamp(img, k, xt, yt, size) for k in range(C)]
        ok = np.array([p is not None for p in psfs])
        out["object_id"].append(int(row.objectId)); out["ra"].append(row.coord_ra); out["dec"].append(row.coord_dec)
        out["x_tract"].append(xt); out["y_tract"].append(yt)
        out["offset_x"].append(x - ix); out["offset_y"].append(y - iy)
        out["nearest_arcsec"].append(near)
        out["flux"].append(img["flux"][box].astype(np.float32))
        out["variance"].append(img["var"][box].astype(np.float32))
        out["maskbits"].append(img["mask"][box].astype(np.int32))
        out["psf"].append(np.stack([p if p is not None else np.zeros((size, size), np.float32) for p in psfs]))
        out["psf_ok"].append(ok)
        for b in bands:
            cmodel[b].append(row.get(f"{b}_cModelFlux", np.nan))

    arrays = {k: np.asarray(v) for k, v in out.items()}
    for b in bands:
        arrays[f"cmodel_flux_{b}"] = np.asarray(cmodel[b], float)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, bands=np.array(bands), plane_bits=json.dumps(img["bits"]),
                        tract=args.tract, patch=args.patch, size=size, **arrays)
    print(f"{len(arrays['object_id'])} star stamps ({size} x {size}, (N, C, H, W)) -> {args.out}")


if __name__ == "__main__":
    main()
