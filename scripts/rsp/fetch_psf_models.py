# fetch_psf_models.py
# Anna Preto
# AstroDeep Project
# To run ON the Rubin Science Platform (data.lsst.cloud, LSST stack set up), not on Jean Zay. Self-contained: numpy,
# pandas and the LSST stack only, no import of the dp2_cutouts package.
# For the galaxies of targets.csv (written on Jean Zay by scripts/inspect/true_psf_regauss.py export: object_id,
# tract, patch, x_tract, y_tract, stamp origin), reads ONLY the PSF component of the i-band deep_coadd of each
# (tract, patch) (dataset component deep_coadd.psf: the pixels of the coadd are never read), and evaluates it at the
# object's position in the tract frame:
#   kernel   the PSF kernel image, centred on the central pixel (what REGAUSS takes as the PSF image);
#   stellar  the PSF drawn at the exact sub-pixel position of the object, with the tract-frame origin of its box
#            (to check, on Jean Zay, that the PSF is evaluated where the stamp has its galaxy).
# Two PSF interfaces are handled: the cell-coadd one of the DP2 tutorials (compute_kernel_image(x=, y=),
# compute_stellar_image(x=, y=), compute_stellar_bbox(x=, y=)) and the afw one (computeKernelImage(Point2D),
# computeImage(Point2D)). Which one was used, and the PSF class, are written with the arrays.
# Output: one .npz (a few hundred kB for 128 galaxies) to bring back to $SCRATCH on Jean Zay.
# Usage (RSP terminal):
#   source /opt/lsst/software/stack/loadLSST.bash && setup lsst_distrib
#   python fetch_psf_models.py targets.csv psf_models_i.npz [--repo dp2] [--collections dp2] [--band i]
# A notebook cell works too: import fetch_psf_models as f; f.run("targets.csv", "psf_models_i.npz").

import argparse
import json
import time

import numpy as np
import pandas as pd


def _arr(img):
    for name in ("array", "getArray"):
        a = getattr(img, name, None)
        if a is not None:
            return np.asarray(a() if callable(a) else a, dtype=np.float64)
    return np.asarray(img, dtype=np.float64)


def _start(interval):
    for name in ("start", "min", "begin"):
        v = getattr(interval, name, None)
        if v is not None:
            return int(v() if callable(v) else v)
    raise AttributeError(f"no start on {type(interval).__name__}")


def evaluate(psf, x, y):
    # (kernel, stellar, stellar x0, stellar y0, api) at the tract-frame position (x, y).
    if hasattr(psf, "compute_kernel_image"):
        k = _arr(psf.compute_kernel_image(x=float(x), y=float(y)))
        s_img = psf.compute_stellar_image(x=float(x), y=float(y))
        s = _arr(s_img)
        x0 = y0 = None
        try:
            box = psf.compute_stellar_bbox(x=float(x), y=float(y))
            x0, y0 = _start(box.x), _start(box.y)
        except Exception:  # noqa: BLE001 - the origin is a check, not needed for the kernel
            box = getattr(s_img, "bbox", None)
            if box is not None:
                try:
                    x0, y0 = _start(box.x), _start(box.y)
                except Exception:  # noqa: BLE001
                    pass
        return k, s, x0, y0, "cell (compute_kernel_image / compute_stellar_image)"
    from lsst.geom import Point2D
    p = Point2D(float(x), float(y))
    k = psf.computeKernelImage(p)
    s = psf.computeImage(p)
    x0, y0 = s.getXY0()
    return _arr(k), _arr(s), int(x0), int(y0), "afw (computeKernelImage / computeImage)"


def get_psf(butler, tract, patch, band, skymap=None):
    # The PSF component only; the dataset is found by tract / patch / band (as adapters.butler_full_patch).
    where = f"tract = {int(tract)} AND patch = {int(patch)} AND band = '{band}'"
    if skymap:
        where += f" AND skymap = '{skymap}'"
    refs = list(butler.query_datasets("deep_coadd", where=where, limit=None))
    if len(refs) != 1:
        raise RuntimeError(f"{len(refs)} deep_coadd datasets for {where}")
    ref = refs[0]
    try:
        return butler.get(ref.makeComponentRef("psf")), str(ref.id)
    except Exception:  # noqa: BLE001 - component through the parameters of get as a second way
        return butler.get("deep_coadd.psf", dataId=ref.dataId), str(ref.id)


def pad_to(a, n):
    # Centred zero padding of a square odd image to n x n.
    out = np.zeros((n, n))
    h, w = a.shape
    oy, ox = (n - h) // 2, (n - w) // 2
    out[oy:oy + h, ox:ox + w] = a
    return out


def run(targets, out, repo="dp2", collections="dp2", band="i", skymap=None):
    from lsst.daf.butler import Butler
    t0 = time.time()
    t = pd.read_csv(targets)
    butler = Butler(repo, collections=collections)
    res = dict(kernel=[], stellar=[], stellar_x0=[], stellar_y0=[], ok=[], error=[], ref_id=[])
    api = psf_class = None
    cache = {}
    for r in t.itertuples():
        key = (int(r.tract), int(r.patch))
        try:
            if key not in cache:
                cache[key] = get_psf(butler, *key, band, skymap)
            psf, ref_id = cache[key]
            k, s, x0, y0, api = evaluate(psf, r.x_tract, r.y_tract)
            psf_class = type(psf).__module__ + "." + type(psf).__name__
            res["kernel"].append(k)
            res["stellar"].append(s)
            res["stellar_x0"].append(np.nan if x0 is None else x0)
            res["stellar_y0"].append(np.nan if y0 is None else y0)
            res["ok"].append(True)
            res["error"].append("")
            res["ref_id"].append(ref_id)
        except Exception as e:  # noqa: BLE001 - one failed object is recorded, the others go on
            res["kernel"].append(np.zeros((1, 1)))
            res["stellar"].append(np.zeros((1, 1)))
            res["stellar_x0"].append(np.nan)
            res["stellar_y0"].append(np.nan)
            res["ok"].append(False)
            res["error"].append(f"{type(e).__name__}: {e}"[:300])
            res["ref_id"].append("")
        print(f"{len(res['ok'])}/{len(t)} {r.object_id} {'ok' if res['ok'][-1] else res['error'][-1]}", flush=True)
    nk = max(a.shape[0] for a in res["kernel"])
    ns = max(a.shape[0] for a in res["stellar"])
    shapes_k = np.array([a.shape for a in res["kernel"]])
    shapes_s = np.array([a.shape for a in res["stellar"]])
    np.savez_compressed(
        out, object_id=t["object_id"].to_numpy(np.int64), x_tract=t["x_tract"].to_numpy(float),
        y_tract=t["y_tract"].to_numpy(float), kernel=np.stack([pad_to(a, nk) for a in res["kernel"]]),
        kernel_shape=shapes_k, stellar=np.stack([pad_to(a, ns) for a in res["stellar"]]), stellar_shape=shapes_s,
        stellar_x0=np.asarray(res["stellar_x0"], float), stellar_y0=np.asarray(res["stellar_y0"], float),
        ok=np.asarray(res["ok"], bool), error=np.asarray(res["error"]), ref_id=np.asarray(res["ref_id"]),
        meta=json.dumps(dict(repo=repo, collections=collections, band=band, skymap=skymap, api=api,
                             psf_class=psf_class, n=int(len(t)), n_ok=int(np.sum(res["ok"])),
                             n_patches=len(cache), seconds=round(time.time() - t0, 1))))
    print(f"{int(np.sum(res['ok']))}/{len(t)} PSFs from {len(cache)} patches ({api}; {psf_class}) -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets")
    ap.add_argument("out")
    ap.add_argument("--repo", default="dp2")
    ap.add_argument("--collections", default="dp2")
    ap.add_argument("--band", default="i")
    ap.add_argument("--skymap")
    a = ap.parse_args()
    run(a.targets, a.out, a.repo, a.collections, a.band, a.skymap)


if __name__ == "__main__":
    main()
