import numpy as np
import pytest

from dp2_cutouts.sources.rubin_butler import psf_stamp
from dp2_cutouts.stages.export_debvader import bad_mask
from dp2_cutouts.stages.stamps import split_of

SPLIT = dict(train=0.8, val=0.1, test=0.1, seed=0)


def test_split_by_patch_is_a_function_of_the_patch():
    a = split_of(5063, 34, SPLIT, 100, 200)
    assert all(split_of(5063, 34, SPLIT, x, y) == a for x, y in [(0, 0), (5000, 9000)])
    fractions = np.bincount([split_of(5063, p, SPLIT) for p in range(2000)], minlength=3) / 2000
    assert np.allclose(fractions, [0.8, 0.1, 0.1], atol=0.03)


def test_split_by_block():
    cfg = dict(SPLIT, unit="block", block_px=600)
    assert split_of(5063, 34, cfg, 12000, 9000) == split_of(5063, 34, cfg, 12599, 9599)   # same block
    assert len({split_of(5063, 34, cfg, x, y) for x in range(0, 30000, 600) for y in range(0, 6000, 600)}) == 3
    with pytest.raises(ValueError):
        split_of(5063, 34, cfg)


class FakeImage:
    def __init__(self, a):
        self.array = a


class BoundsError(Exception):
    pass


class FakePsf:
    def __init__(self, n=35, missing=False):
        y, x = np.mgrid[:n, :n] - n // 2
        self.k, self.missing = np.exp(-0.5 * (x * x + y * y) / 4.0), missing

    def compute_kernel_image(self, x, y):
        if self.missing:
            raise BoundsError("Cell is missing for this PSF.")
        return FakeImage(self.k)


def test_psf_stamp_centre_and_crop():
    img = {"psf": [FakePsf()]}
    for size in (35, 25, 41):
        p = psf_stamp(img, 0, 0.0, 0.0, size)
        assert p.shape == (size, size) and abs(p.sum() - 1) < 1e-6
        assert np.unravel_index(p.argmax(), p.shape) == (size // 2, size // 2)
    with pytest.raises(ValueError):
        psf_stamp(img, 0, 0.0, 0.0, 34)


def test_psf_stamp_missing_cell_returns_none():
    assert psf_stamp({"psf": [FakePsf(missing=True)]}, 0, 0.0, 0.0, 35) is None


def test_bad_mask():
    bits = {"NO_DATA": 1, "SATURATED": 8, "DETECTED": 128}
    maskbits = np.array([0, 1, 8, 128, 128 | (1 << 16), 0])
    var = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    m = bad_mask(maskbits, var, bits, ["NO_DATA", "SATURATED"])
    # DETECTED and FILLED_SKY (bit 16) are valid pixels; zero variance is not
    assert list(m) == [False, True, True, False, False, True]


# ----------------------------------------------------------------------------- export_isolated, filled.npy
def _synthetic_patch_files(tmp_path, n=4, size=9, p=5, bands="gr"):
    """Minimal stamps patch files: one table, one stamps file and its json, as written by the stamps step."""
    import json

    import pandas as pd

    from dp2_cutouts.common import masks
    from dp2_cutouts.config import TABLES_DIR, Config
    from dp2_cutouts.stages.export_debvader import patch_files_dir

    C = len(bands)
    cfg = Config(raw=dict(name="test", data_root=str(tmp_path), bands=list(bands), pixel_scale=0.2, psf_px=p,
                          cuts=dict(stamp_px=size), split=dict(train=1.0, val=0.0, test=0.0, seed=0),
                          export=dict(apply=["fill"], mask_planes=["NO_DATA"])), path=tmp_path / "cfg.yaml")
    plane_bits = {"NO_DATA": 1, "DETECTED": 32}
    rng = np.random.default_rng(0)
    maskbits = np.zeros((n, C, size, size), np.int32)
    maskbits[:, :, :2, :3] |= masks.FILLED_BIT                 # filled corner, every band
    maskbits[1, 0, -1, :] |= masks.FILLED_BIT | 32             # filled and DETECTED, one band
    maskbits[2, 1, 4, 4] = 1                                   # NO_DATA, not filled
    maskbits[3, 0, 0, 0] |= 1                                  # filled AND NO_DATA
    d = patch_files_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(dict(object_id=np.arange(n) + 100, tract=5063, patch=34, x_tract=100.0 * np.arange(n),
                              y_tract=50.0, sigma_hsm=2.0, fill_pass=[True, True, True, False],
                              masked_fraction_in_ellipse=[0.0, 0.1, 0.05, 0.6],
                              **{f"psf_fwhm_{b}": 0.7 for b in bands}))
    table.to_parquet(d / "table_5063_34.parquet", index=False)
    stamps = pd.DataFrame(dict(
        object_id=table["object_id"],
        flux=[rng.normal(size=C * size * size).astype(np.float32) for _ in range(n)],
        variance=[np.ones(C * size * size, np.float32) for _ in range(n)],
        maskbits=[m.ravel() for m in maskbits],
        psf=[np.full(C * p * p, 1.0 / p ** 2, np.float32) for _ in range(n)]))
    stamps.to_parquet(d / "stamps_5063_34.parquet", index=False)
    json.dump(dict(psf_px=p, plane_bits=plane_bits), open(d / "stamps_5063_34.json", "w"))
    return cfg, maskbits, table


def test_export_writes_filled_flags(tmp_path):
    from dp2_cutouts.common import masks
    from dp2_cutouts.stages.export_debvader import export_isolated

    cfg, maskbits, table = _synthetic_patch_files(tmp_path)
    out = tmp_path / "isolated"
    n = export_isolated(cfg, out)
    keep = table["fill_pass"].to_numpy()
    assert n == keep.sum()                                    # the fill cut removed object 3

    filled = np.load(out / "filled.npy")
    mask = np.load(out / "mask.npy")
    expected = np.moveaxis((maskbits[keep] & masks.FILLED_BIT) != 0, 1, -1)   # (n, size, size, C)
    assert filled.dtype == bool and filled.shape == mask.shape
    np.testing.assert_array_equal(filled, expected)
    # mask.npy is unchanged by the fill flag: only NO_DATA (the listed plane) is masked here
    np.testing.assert_array_equal(mask, np.moveaxis((maskbits[keep] & 1) != 0, 1, -1))
    assert not mask[filled].any()

    meta = np.load(out / "meta.npz")
    np.testing.assert_allclose(meta["masked_fraction_in_ellipse"], table["masked_fraction_in_ellipse"][keep])


def test_export_refuses_stale_patch_tables(tmp_path):
    """A patch table without the column of a cut in export.apply (made before the cut existed) is an error,
    even next to an up-to-date table: after a concat it would otherwise reject its objects silently."""
    import pandas as pd

    from dp2_cutouts.stages.export_debvader import export_isolated, patch_files_dir

    cfg, _, table = _synthetic_patch_files(tmp_path)
    d = patch_files_dir(cfg)
    stale = table.drop(columns=["fill_pass"]).assign(patch=35, object_id=table["object_id"] + 100)
    stale.to_parquet(d / "table_5063_35.parquet", index=False)
    with pytest.raises(RuntimeError, match=r"table_5063_35\.parquet: missing \['fill_pass'\]"):
        export_isolated(cfg, tmp_path / "isolated")
    # the up-to-date table alone is not reported
    with pytest.raises(RuntimeError) as err:
        export_isolated(cfg, tmp_path / "isolated")
    assert "table_5063_34" not in str(err.value)


def test_selection_missing_column_is_an_error():
    import pandas as pd

    from dp2_cutouts.stages.package import selection

    t = pd.DataFrame(dict(cut1_pass=[True, False], in_region=[True, True]))
    assert selection(t, ["cut1", "in_region"]).tolist() == [True, False]
    with pytest.raises(KeyError, match="fill_pass"):
        selection(t, ["cut1", "fill"])
