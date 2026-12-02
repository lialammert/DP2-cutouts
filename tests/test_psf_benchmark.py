# Tests of the PSF benchmark helpers (2026-12-02): the stratified selection and the RSP fetcher's WCS / PSF evaluation
# with stand-in objects (no LSST stack here).
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stratified_selection():
    pb = _load("scripts/inspect/psf_benchmark.py", "psf_benchmark")
    rng = np.random.default_rng(0)
    n = 20000
    snr = np.exp(rng.uniform(np.log(3), np.log(500), n))
    res = rng.uniform(0, 1, n)
    res[snr > 200] = rng.uniform(0, 0.2, (snr > 200).sum())      # a sparse corner: few resolved bright galaxies
    cand = np.arange(n)[::2]
    rows, lab, counts = pb.stratified(snr, res, cand, 500, 0)
    assert len(rows) == 500 and len(set(rows)) == 500 and set(rows) <= set(cand)
    assert np.all(snr[rows] >= 5)
    full = [v for v in counts.values() if v]
    assert max(full) - min(full) <= 30           # close to even where cells are populated
    a, b = pb.stratified(snr, res, cand, 500, 0)[0], pb.stratified(snr, res, cand, 500, 0)[0]
    assert np.array_equal(a, b)                   # fixed seed


class _Proj:
    # TAN-like toy projection: 0.2"/px, x towards west (ra decreases), y towards north, at (60, -50)
    def pixel_to_sky(self, x, y):
        s = 0.2 / 3600.0
        dec = -50.0 + (y - 100.0) * s
        ra = 60.0 - (x - 100.0) * s / np.cos(np.radians(-50.0))
        return ra, dec


class _Psf:
    def compute_kernel_image(self, x, y):
        g = np.exp(-0.5 * (np.arange(-7, 8)[:, None] ** 2 + np.arange(-7, 8)[None, :] ** 2) / 2.0 ** 2)
        return g / g.sum()

    def compute_stellar_image(self, x, y):
        return self.compute_kernel_image(x, y)


def test_fetch_psf_bands_wcs_and_psf():
    fb = _load("scripts/rsp/fetch_psf_bands.py", "fetch_psf_bands")
    (ra, dec), J = fb.local_wcs(_Proj(), 100.0, 100.0)
    assert abs(ra - 60.0) < 1e-9 and abs(dec + 50.0) < 1e-9
    np.testing.assert_allclose(J, [[-0.2, 0.0], [0.0, 0.2]], atol=1e-6)    # x west, y north, 0.2"/px
    k, s, x0, y0, api = fb.eval_psf(_Psf(), 100.0, 100.0)
    assert k.shape == (15, 15) and abs(k.sum() - 1) < 1e-12 and api.startswith("cell")
    assert fb.pad_to(k, 21).shape == (21, 21)
