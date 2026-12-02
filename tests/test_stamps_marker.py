# The done marker of the stamps patch files holds a fingerprint: settings, input-catalogue hashes, STAMPS_FORMAT.
import json

import pytest

from dp2_cutouts.config import RUBIN_DIR, TABLES_DIR, Config
from dp2_cutouts.stages import stamps


def _cfg(tmp_path, **cuts):
    raw = dict(name="test", data_root=str(tmp_path), bands=list("gri"), pixel_scale=0.2, psf_px=35,
               cuts=dict(stamp_px=59, k_ellipse=3.0, fill_center_max=0.2, **cuts),
               masking=dict(method="footprint", grow_px=2, shared_k=1.0),
               pixels=dict(source="butler", patches=[[5063, 34]]),
               butler=dict(repo="dp2", collections="dp2", skymap="cells"))
    cfg = Config(raw=raw, path=tmp_path / "cfg.yaml")
    for p in stamps._stamps_input_paths(cfg).values():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"catalogue v1 " + p.name.encode())
    return cfg


def _marker(cfg, params):
    done = stamps.patch_files_path(cfg, "done", 5063, 34, "txt")
    done.write_text(json.dumps(params, indent=1, sort_keys=True) + "\n")
    return done


def test_same_fingerprint_is_reused(tmp_path):
    cfg = _cfg(tmp_path)
    done = _marker(cfg, stamps.stamps_params(cfg))
    assert stamps.marker_differences(done, stamps.stamps_params(cfg)) == []


def test_old_ok_marker_is_stale(tmp_path):
    cfg = _cfg(tmp_path)
    done = stamps.patch_files_path(cfg, "done", 5063, 34, "txt")
    done.write_text("ok\n")
    diff = stamps.marker_differences(done, stamps.stamps_params(cfg))
    assert len(diff) == 1 and diff[0].startswith("format: 1")


def test_changed_cut_is_stale_and_named(tmp_path):
    done = _marker(_cfg(tmp_path), stamps.stamps_params(_cfg(tmp_path)))
    new = stamps.stamps_params(_cfg(tmp_path, delta_e_max=0.02))
    assert stamps.marker_differences(done, new) == ["cuts.delta_e_max: absent -> 0.02"]


def test_changed_input_catalogue_is_stale(tmp_path):
    cfg = _cfg(tmp_path)
    done = _marker(cfg, stamps.stamps_params(cfg))
    cfg.data(TABLES_DIR, "catalog.parquet").write_bytes(b"catalogue v2")
    diff = stamps.marker_differences(done, stamps.stamps_params(cfg))
    assert len(diff) == 1 and diff[0].startswith("inputs.catalog:")


def test_format_bump_is_stale(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    done = _marker(cfg, stamps.stamps_params(cfg))
    monkeypatch.setattr(stamps, "STAMPS_FORMAT", stamps.STAMPS_FORMAT + 1)
    assert [d.split(":")[0] for d in stamps.marker_differences(done, stamps.stamps_params(cfg))] == ["format"]


def test_patch_list_not_in_fingerprint(tmp_path):
    cfg = _cfg(tmp_path)
    before = stamps.stamps_params(cfg)
    cfg.raw["pixels"]["patches"] = [[5063, 34], [5063, 35]]
    assert stamps.stamps_params(cfg) == before


def test_missing_marker(tmp_path):
    cfg = _cfg(tmp_path)
    done = stamps.patch_files_path(cfg, "done", 5063, 34, "txt")
    assert stamps.marker_differences(done, stamps.stamps_params(cfg)) == ["no done marker"]
