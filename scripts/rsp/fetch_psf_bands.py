# fetch_psf_bands.py
# Anna Preto
# AstroDeep Project
# To run ON the Rubin Science Platform (data.lsst.cloud, LSST stack set up), not on Jean Zay. Self-contained: numpy,
# pandas and the LSST stack only, no import of the dp2_cutouts package. (2026-12-02, Anna: the PSF benchmark of the
# shape estimators, scripts/inspect/psf_benchmark.py; extends fetch_psf_models.py to the six bands and the WCS.)
# For the galaxies of targets_psf.csv (written on Jean Zay by psf_benchmark.py select: object_id, d1_row, tract, patch,
# x_tract, y_tract, ra, dec, stamp origin), reads ONLY two components of each (tract, patch, band) deep_coadd - never
# its pixels:
#   deep_coadd.psf             evaluated at the object's tract-frame position:
#       kernel   the pixelised PSF kernel centred on the central pixel (what REGAUSS / KSB / ngmix take as the PSF),
#       stellar  the PSF drawn at the exact sub-pixel position, with the tract-frame origin of its box (check, on Jean
#                Zay, that the PSF is evaluated where the stamp has its galaxy);
#   deep_coadd.sky_projection  (else the wcs component) at the same position: the sky coordinates of (x_tract,
#       y_tract) (against the catalogue ra / dec) and the local Jacobian d(xi, eta) / d(x, y) in arcsec per pixel (xi
#       towards east, eta towards north): pixel scale, orientation and parity of the frame, per band.
# Every (tract, patch, band) is read once. One failed object / band is recorded with its error, the others go on.
# Output: one .npz keyed by object_id and d1_row (a few MB for 500 galaxies x 6 bands) to bring back to Jean Zay
# ($SCRATCH/dp2-ml-full/deblend/diagnostics/psf_bench/), reused by later evaluations.
# Usage (RSP terminal):
#   source /opt/lsst/software/stack/loadLSST.bash && setup lsst_distrib
#   python fetch_psf_bands.py targets_psf.csv psf_bands.npz [--bands u g r i z y] [--repo dp2] [--collections dp2]
# A notebook cell works too: import fetch_psf_bands as f; f.run("targets_psf.csv", "psf_bands.npz").

import argparse
import json
import time

import numpy as np
import pandas as pd

BANDS = ("u", "g", "r", "i", "z", "y")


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


def eval_psf(psf, x, y):
    # (kernel, stellar, stellar x0, stellar y0, api) at the tract-frame position (x, y)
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


def _deg(v):
    for name in ("asDegrees", "deg", "degree"):
        a = getattr(v, name, None)
        if a is not None:
            return float(a() if callable(a) else a)
    return float(v)


def pix_to_sky(proj, x, y):
    # (ra, dec) in degrees of the tract-frame pixel (x, y), whatever the projection interface
    if hasattr(proj, "pixelToSky"):
        from lsst.geom import Point2D
        sp = proj.pixelToSky(Point2D(float(x), float(y)))
        return _deg(sp.getRa()), _deg(sp.getDec())
    for name in ("pixel_to_sky", "pixel_to_world"):
        f = getattr(proj, name, None)
        if f is None:
            continue
        try:
            r = f(x=float(x), y=float(y))
        except TypeError:
            r = f(float(x), float(y))
        if hasattr(r, "ra"):
            return _deg(r.ra), _deg(r.dec)
        a = np.asarray(r, float).ravel()
        return float(a[0]), float(a[1])
    raise AttributeError(f"no pixel -> sky method on {type(proj).__name__}")


def local_wcs(proj, x, y, h=0.5):
    # sky position of (x, y) and the Jacobian d(xi, eta) / d(x, y) [arcsec / px] by central differences
    # (xi = (ra - ra0) cos dec0 towards east, eta = dec - dec0 towards north)
    ra0, dec0 = pix_to_sky(proj, x, y)
    c = np.cos(np.radians(dec0))

    def te(xx, yy):
        ra, dec = pix_to_sky(proj, xx, yy)
        d_ra = (ra - ra0 + 180.0) % 360.0 - 180.0
        return np.array([d_ra * c, dec - dec0]) * 3600.0
    jx = (te(x + h, y) - te(x - h, y)) / (2 * h)
    jy = (te(x, y + h) - te(x, y - h)) / (2 * h)
    return (ra0, dec0), np.stack([jx, jy], 1)          # columns: d/dx, d/dy; rows: xi, eta


def get_components(butler, tract, patch, band, skymap=None):
    # the PSF and the sky projection of one deep_coadd (never its pixels); the WCS component as a fallback name
    where = f"tract = {int(tract)} AND patch = {int(patch)} AND band = '{band}'"
    if skymap:
        where += f" AND skymap = '{skymap}'"
    refs = list(butler.query_datasets("deep_coadd", where=where, limit=None))
    if len(refs) != 1:
        raise RuntimeError(f"{len(refs)} deep_coadd datasets for {where}")
    ref = refs[0]
    out = {}
    for comp, names in (("psf", ("psf",)), ("proj", ("sky_projection", "wcs"))):
        err = None
        for name in names:
            try:
                out[comp] = butler.get(ref.makeComponentRef(name))
                out[comp + "_name"] = name
                break
            except Exception as e:  # noqa: BLE001 - next name, then the dataId form
                err = e
                try:
                    out[comp] = butler.get(f"deep_coadd.{name}", dataId=ref.dataId)
                    out[comp + "_name"] = name
                    break
                except Exception as e2:  # noqa: BLE001
                    err = e2
        if comp not in out:
            raise RuntimeError(f"deep_coadd component {names} not readable: {type(err).__name__}: {err}")
    out["ref_id"] = str(ref.id)
    return out


def pad_to(a, n):
    out = np.zeros((n, n))
    h, w = a.shape
    oy, ox = (n - h) // 2, (n - w) // 2
    out[oy:oy + h, ox:ox + w] = a
    return out


def run(targets, out, bands=BANDS, repo="dp2", collections="dp2", skymap=None):
    from lsst.daf.butler import Butler
    t0 = time.time()
    t = pd.read_csv(targets)
    butler = Butler(repo, collections=collections)
    N, B = len(t), len(bands)
    K = [[None] * B for _ in range(N)]
    S = [[None] * B for _ in range(N)]
    sx0, sy0 = np.full((N, B), np.nan), np.full((N, B), np.nan)
    ok = np.zeros((N, B), bool)
    err = np.full((N, B), "", dtype=object)
    ref = np.full((N, B), "", dtype=object)
    radec = np.full((N, B, 2), np.nan)
    jac = np.full((N, B, 2, 2), np.nan)
    cache, info = {}, {}
    for i, r in enumerate(t.itertuples()):
        for b, band in enumerate(bands):
            key = (int(r.tract), int(r.patch), band)
            try:
                if key not in cache:
                    cache[key] = get_components(butler, *key, skymap)
                comp = cache[key]
                k, s, x0, y0, api = eval_psf(comp["psf"], r.x_tract, r.y_tract)
                (ra0, dec0), J = local_wcs(comp["proj"], r.x_tract, r.y_tract)
                K[i][b], S[i][b] = k, s
                sx0[i, b] = np.nan if x0 is None else x0
                sy0[i, b] = np.nan if y0 is None else y0
                radec[i, b] = (ra0, dec0)
                jac[i, b] = J
                ok[i, b] = True
                ref[i, b] = comp["ref_id"]
                info.update(api=api, psf_class=type(comp["psf"]).__module__ + "." + type(comp["psf"]).__name__,
                            proj_class=type(comp["proj"]).__module__ + "." + type(comp["proj"]).__name__,
                            proj_component=comp["proj_name"])
            except Exception as e:  # noqa: BLE001 - recorded, the others go on
                err[i, b] = f"{type(e).__name__}: {e}"[:300]
        print(f"{i + 1}/{N} {r.object_id} ok {''.join(band if ok[i, b] else '-' for b, band in enumerate(bands))}"
              + (f" ({[e for e in err[i] if e][0]})" if not ok[i].all() else ""), flush=True)
    nk = max([a.shape[0] for row in K for a in row if a is not None] or [1])
    ns = max([a.shape[0] for row in S for a in row if a is not None] or [1])
    kern = np.zeros((N, B, nk, nk), np.float32)
    stel = np.zeros((N, B, ns, ns), np.float32)
    kshape = np.zeros((N, B, 2), int)
    sshape = np.zeros((N, B, 2), int)
    for i in range(N):
        for b in range(B):
            if K[i][b] is not None:
                kern[i, b], kshape[i, b] = pad_to(K[i][b], nk), K[i][b].shape
                stel[i, b], sshape[i, b] = pad_to(S[i][b], ns), S[i][b].shape
    cols = {c: t[c].to_numpy() for c in ("dataset", "row", "object_id", "d1_row", "tract", "patch", "x_tract",
                                         "y_tract", "ra", "dec") if c in t}
    if "dataset" in cols:
        cols["dataset"] = cols["dataset"].astype(str)
    np.savez_compressed(
        out, **cols, bands=np.asarray(bands), kernel=kern, kernel_shape=kshape, stellar=stel, stellar_shape=sshape,
        stellar_x0=sx0, stellar_y0=sy0, ok=ok, error=err.astype(str), ref_id=ref.astype(str), wcs_radec=radec,
        wcs_jacobian_arcsec=jac,
        meta=json.dumps(dict(info, repo=repo, collections=collections, skymap=skymap, bands=list(bands), n=N,
                             n_ok=int(ok.sum()), n_datasets=len(cache), seconds=round(time.time() - t0, 1),
                             jacobian="d(xi, eta) / d(x, y) arcsec per pixel, xi east, eta north; columns d/dx, d/dy")))
    print(f"{int(ok.sum())}/{N * B} (object, band) PSFs from {len(cache)} deep_coadd datasets "
          f"({info.get('api')}; {info.get('psf_class')}; projection {info.get('proj_component')}) -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets")
    ap.add_argument("out")
    ap.add_argument("--bands", nargs="+", default=list(BANDS))
    ap.add_argument("--repo", default="dp2")
    ap.add_argument("--collections", default="dp2")
    ap.add_argument("--skymap")
    a = ap.parse_args()
    run(a.targets, a.out, tuple(a.bands), a.repo, a.collections, a.skymap)


if __name__ == "__main__":
    main()
