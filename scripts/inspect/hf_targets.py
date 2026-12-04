# hf_targets.py
# Anna Preto
# AstroDeep Project
# A few Euclid-Rubin galaxies chosen elsewhere for their visual quality (2026-12-04, Anna: ids.csv, 8 galaxies of
# r50_VIS 1.5-2.1"): is the visual difference with our stamps due to our selection, our preprocessing or the data?
# Nothing is trained. Two steps:
#   fetch    (prepost: needs internet) the rows of the MultimodalUniverse Euclid Q1 HATS catalogue (euclid.hats_url)
#            read DIRECTLY from Hugging Face (not our mirror): the partitions overlapping each target, each read once,
#            the object_id column first, then the rows streamed up to the last target. Saves the native VIS plane
#            (flux, ivar, MMU mask as stored) and the scalar MER columns of each target (hf_raw.npz).
#   analyse  (CPU, no internet) for every target:
#              where it is: D1 / D2 target, D2 partner, Rubin object of D1 / D2, kept by the training selection
#              (d1_keep / d2_keep); otherwise the dataset's rejection reason (rejected.parquet) and the pipeline's
#              cuts (final/catalog: cut*_pass, in_region, mask_pass);
#              the VIS at each stage, one row per galaxy, all VIS panels on ONE intensity scale (arcsinh(f / 3 sigma),
#              sigma the sky noise of the Hugging Face plane): Hugging Face native plane (our 11.9" stamp outlined),
#              our stored stamp (D1 / D2; absent: our cutout of the Hugging Face plane, euclid_images.parse_mmu_image,
#              i.e. what the pipeline would store), the K1 input (weight-0 pixels replaced by sky noise, as the
#              loader does; contour: weight 0), K1's and K1''s reconstructions (posterior mean), Rubin i (its own
#              sigma, same stretch);
#              numerical checks: Hugging Face crop vs stored (identical pixels?), ivar and mask agreement, pixels and
#              galaxy flux replaced by noise in the K1 input, the arcsinh input round trip (float32), the flux of the
#              native plane outside the 11.9" stamp (truncation), K1 / K1' chi2 per pixel and flux ratio (aperture);
#              sizes and brightness with the dataset's own estimators (HSM sigma_vis_px and snr_vis_aper on the VIS
#              stamp, common.moments / aperture), r50 ~ 1.1774 sigma (Gaussian), mean surface brightness inside r50
#              mu50 = m_VIS + 2.5 log10(2 pi r50^2), S/N_i and resolution_i of the pipeline catalogue, and their
#              percentiles in the kept D1 and D2 (histograms with the targets marked).
# Writes <deblend>/diagnostics/hf_targets/: hf_raw.npz (pixels, stay on Jean Zay), hf_targets.png,
# hf_targets_dist.png, hf_targets.json / .md (no pixel).
# Usage: python scripts/inspect/hf_targets.py <ML config> fetch|analyse|all [--ids CSV] [--out DIR] [--k1d RUN]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

T0 = time.time()
DEFAULT_IDS = Path(__file__).parent / "data" / "hf_targets_ids.csv"
VIS_SCALE = 0.1
APER = 10                     # px, aperture of the reconstruction chi2
K1P = "K1'"
SCALAR_HINTS = ("flux_vis", "fluxerr_vis", "flux_detection_total", "fluxerr_detection_total", "segmentation_area",
                "semimajor_axis", "ellipticity", "position_angle", "point_like", "spurious", "extended", "det_quality",
                "mumax", "kron", "fwhm")


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def out_dir(cfg, out=None):
    if out:
        d = Path(out)
    else:
        from dp2_cutouts.deblend import data
        d = Path(data.deblend_dir(cfg)) / "diagnostics" / "hf_targets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_ids(path):
    import pandas as pd
    t = pd.read_csv(path)
    for c in ("euclid_id", "lsst_id"):
        t[c] = t[c].astype("int64")
    return t


# ----------------------------------------------------------------------------- fetch
def fetch(cfg, ids, out, box_arcsec=5.0):
    import pyarrow.parquet as pq

    from dp2_cutouts.sources import euclid_images as ei
    url = cfg["euclid"]["hats_url"]
    note(f"opening {url} (Hugging Face, not the mirror)")
    cat = ei.open_mmu_catalog(url)
    h = box_arcsec / 3600.0
    by_file = {}
    for r in ids.itertuples():
        cd = np.cos(np.radians(r.euclid_dec_deg))
        box = (r.euclid_ra_deg - h / cd, r.euclid_ra_deg + h / cd, r.euclid_dec_deg - h, r.euclid_dec_deg + h)
        files = ei.mmu_partition_files(url, box, cat=cat)
        if not files:
            note(f"target {r.index}: no partition covers it")
        for f in files:
            by_file.setdefault(str(f), [f, set()])[1].add(int(r.euclid_id))
    rows = {}
    for key, (f, want_ids) in by_file.items():
        names = ei.with_retries(lambda: pq.ParquetFile(f.open("rb")).schema_arrow.names, f"schema of {f.name}")
        scal = [c for c in names if c in ("ra", "dec") or any(s in c for s in SCALAR_HINTS)]
        cols = ["object_id", "image"] + [c for c in scal if c not in ("object_id", "image")]
        import pyarrow as pa
        want = pa.array(sorted(str(v) for v in want_ids), pa.string())

        def sink(t):
            for rr in t.to_pylist():
                rows[int(str(rr["object_id"]))] = rr
        t0 = time.time()
        n = ei.with_retries(lambda: ei._scan_partition(f, want, cols, 16, sink), f"read {f.name}")
        note(f"{f.name}: {n} of {len(want_ids)} targets in {time.time() - t0:.0f} s")
    flat = dict(euclid_id=ids["euclid_id"].to_numpy(), found=np.array([int(e) in rows for e in ids["euclid_id"]]))
    scal = {}
    for k, e in enumerate(ids["euclid_id"]):
        r = rows.get(int(e))
        if r is None:
            continue
        recs = ei._as_records(r["image"])
        vis = [x for x in recs if ei._band_key(x.get("band")) == "VIS"]
        if not vis:
            note(f"target {k + 1}: no VIS plane")
            continue
        v = vis[0]
        flat[f"t{k}_flux"] = ei._stack2d(v["flux"]).astype(np.float32)
        flat[f"t{k}_ivar"] = (ei._stack2d(v["ivar"]) if v.get("ivar") is not None else
                              np.zeros_like(flat[f"t{k}_flux"])).astype(np.float32)
        flat[f"t{k}_mmu_mask"] = (np.asarray([np.asarray(q, bool) for q in v["mask"]]) if v.get("mask") is not None
                                  else np.ones(flat[f"t{k}_flux"].shape, bool))
        flat[f"t{k}_scale"] = np.float64(v.get("scale", np.nan))
        flat[f"t{k}_bands"] = np.array([str(x.get("band")) for x in recs])
        scal[str(int(e))] = {c: (float(x) if isinstance(x, (int, float)) and x is not None else
                                 (None if x is None else str(x)[:80])) for c, x in r.items() if c != "image"}
    np.savez_compressed(out / "hf_raw.npz", **flat)
    (out / "hf_scalars.json").write_text(json.dumps(scal, indent=1))
    note(f"-> {out / 'hf_raw.npz'}: {int(flat['found'].sum())}/{len(ids)} targets")


# ----------------------------------------------------------------------------- locate
def locate(cfg, ids):
    # every target in D1 / D2 (target, partner, Rubin object), the selection, the rejections, the pipeline's cuts
    import pandas as pd

    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs.store import Store
    EU, LS = ids["euclid_id"].to_numpy(), ids["lsst_id"].to_numpy()
    res = [dict(index=int(i)) for i in ids["index"]]
    stores, metas = {}, {}
    want = {"d1": ("split", "object_id", "euclid_object_id", "snr_i", "snr_vis_aper", "sigma_vis_px",
                   "euclid_vis_mag", "resolution_i", "euclid_size", "hsm_vis_ok"),
            "d2": ("split", "group_id", "euclid_object_id", "rubin_object_id", "partner_euclid_object_id", "snr_i",
                   "snr_vis", "sigma_vis_px", "euclid_vis_mag", "resolution_i", "euclid_size", "hsm_vis_ok")}
    for name in ("d1", "d2"):
        st = Store(cfg.dataset_dir(name), tuple(dict.fromkeys(data.train_columns(cfg, name) + want[name])))
        m = st.meta
        keep, _ = (data.d1_keep if name == "d1" else data.d2_keep)(cfg, m)
        stores[name], metas[name] = st, (m, np.asarray(keep, bool))
        eid = m["euclid_object_id"].astype("Int64").fillna(0).astype("int64").to_numpy()             if "euclid_object_id" in m else None
        pid = m["partner_euclid_object_id"].astype("Int64").fillna(0).astype("int64").to_numpy() \
            if "partner_euclid_object_id" in m else None
        rc_ = "object_id" if name == "d1" else "rubin_object_id"
        rid = m[rc_].astype("Int64").fillna(0).astype("int64").to_numpy() if rc_ in m else None
        rej = st.rejected()
        for k in range(len(EU)):
            hits = []
            for how, arr, v in (("target", eid, EU[k]), ("partner", pid, EU[k]), ("rubin_object", rid, LS[k])):
                if arr is None:
                    continue
                for row in np.flatnonzero(arr == v):
                    hits.append(dict(row=int(row), how=how, split=str(m["split"].iloc[row]), kept=bool(keep[row])))
            res[k][name] = hits
            if len(rej):
                hit = np.zeros(len(rej), bool)
                for c, v in (("euclid_object_id", EU[k]), ("object_id", LS[k]), ("rubin_object_id", LS[k])):
                    if c in rej:
                        hit |= rej[c].astype("Int64").fillna(0).astype("int64").to_numpy() == v
                rr = rej[hit]
                res[k][f"{name}_rejected"] = [dict(reason=str(x.get("reason")), detail=str(x.get("detail"))[:80])
                                              for x in rr.to_dict("records")]
    # the pipeline's catalogue (every Rubin object, before the cuts)
    try:
        import pyarrow.compute as pc
        import pyarrow.dataset as ds

        from dp2_cutouts.pairs import common
        root = Path(common.final_dir(cfg.pipeline())) / "catalog"
        d = ds.dataset(root, format="parquet", partitioning="hive")
        names = d.schema.names
        cols = [c for c in names if c in ("object_id", "euclid_object_id", "has_euclid_counterpart", "snr_i",
                                          "resolution_i", "euclid_vis_mag", "euclid_size", "in_region", "mask_pass",
                                          "i_cModel_mag", "tract", "patch")
                or c.endswith("_pass") or c.endswith("_value")]
        t = d.to_table(filter=pc.field("object_id").isin([int(x) for x in LS]) |
                       pc.field("euclid_object_id").isin([int(x) for x in EU]), columns=cols).to_pandas()
        for k in range(len(EU)):
            s = t[(t["object_id"] == LS[k]) | (t["euclid_object_id"].astype("Int64") == EU[k]).fillna(False)]
            res[k]["catalog"] = [{c: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                                  for c, v in row.items()} for row in s.to_dict("records")]
    except Exception as e:  # noqa: BLE001
        note(f"pipeline catalogue not read: {type(e).__name__}: {e}")
    return res, stores, metas


# ----------------------------------------------------------------------------- per-galaxy arrays
def sky_sigma(f, w):
    ok = (w > 0) & np.isfinite(f)
    return float(np.median(1.0 / np.sqrt(w[ok]))) if ok.any() else float(np.nanstd(f))


def central_crop(a, n, fill):
    from dp2_cutouts.sources.euclid_images import crop_center
    c = (a.shape[-1] - 1) / 2.0
    return crop_center(a, c, c, n, fill)[0]


def our_items(cfg, hits, n_e):
    # stored VIS stamp, K1 input, weights and Rubin of the first kept (else first) hit: D1 target, D2 target, ...
    from dp2_cutouts.deblend import data
    order = sorted(hits, key=lambda h: (not h["kept"], {"target": 0, "partner": 1, "rubin_object": 2}[h["how"]],
                                        h["ds"]))
    for h in order:
        if h["how"] == "partner":
            continue
        name, row = h["ds"], h["row"]
        cols = data.train_columns(cfg, name)
        if name == "d1":
            b = data.D1Batches(cfg, h["split"], 1, False, indices=np.array([row]), fields=("rubin", "euclid"),
                               meta_columns=cols)
            x, _ = b[0]
            r_flux, r_w = np.asarray(x["r_flux"])[0], np.asarray(x["r_w"])[0]
        else:
            b = data.D2Batches(cfg, h["split"], 1, False, indices=np.array([row]), fields=("blend", "euclid"),
                               meta_columns=cols)
            x, _ = b[0]
            r_flux, r_w = np.asarray(x["x_flux"])[0], np.asarray(x["x_w"])[0]
        st = b.st
        return dict(source=f"{name} {h['how']} row {row} ({h['split']}, kept {h['kept']})",
                    stored_flux=np.asarray(st.take("euclid_flux", [row]))[0, ..., 0],
                    stored_ivar=np.asarray(st.take("euclid_ivar", [row]))[0, ..., 0],
                    stored_mask=np.asarray(st.take("euclid_mask", [row]))[0, ..., 0],
                    fill=(np.asarray(st.take("euclid_fill", [row]))[0] if "euclid_fill" in st.names() else None),
                    e_in=np.asarray(x["e_in"]), e_flux=np.asarray(x["e_flux"])[0, ..., 0],
                    e_w=np.asarray(x["e_w"])[0, ..., 0], r_flux=r_flux, r_w=r_w)
    return None


def pipeline_items(cfg, hf, n_e, seed=0):
    # absent from D1 / D2: what the pipeline stores (MMU parse + crop), the K1 input built by the loader's Prepare
    from dp2_cutouts.deblend import data
    from dp2_cutouts.sources.euclid_images import parse_mmu_image
    img = [dict(band="VIS", flux=hf["flux"], ivar=hf["ivar"], mask=hf["mmu_mask"], scale=hf["scale"])]
    cut = parse_mmu_image(img, ["VIS"], n_e, VIS_SCALE, bool(cfg["euclid"].get("mmu_mask_true_is_valid", True)))
    prep = data.Prepare(cfg, data.load_norm_stats(cfg))
    f, iv, m = cut["flux"][None], cut["ivar"][None], cut["mask"][None]
    prep.vis = 0
    e_in, e_flux, e_w = prep.euclid(f, iv, m, None, np.random.default_rng(seed))
    return dict(source="not in D1 / D2: our cutout of the Hugging Face plane", stored_flux=cut["flux"][..., 0],
                stored_ivar=cut["ivar"][..., 0], stored_mask=cut["mask"][..., 0], fill=None, e_in=e_in,
                e_flux=e_flux[0, ..., 0], e_w=e_w[0, ..., 0], r_flux=None, r_w=None)


def k1_in_flux(cfg, e_in, se):
    # the K1 input channel 0 in flux units: the noise-filled flux itself (normalise_on gpu: the encoder applies the
    # arcsinh) or the inverse of the loader's arcsinh (cpu)
    from dp2_cutouts.deblend import data
    x = np.asarray(e_in)[0, ..., 0]
    on_gpu = data.Prepare(cfg, data.load_norm_stats(cfg)).on_gpu
    return x if on_gpu else np.sinh(x) * se / 2.5


def checks(hf, it, n_e, se, mask_true_is_valid=True):
    out = {}
    fl, iv = hf["flux"], hf["ivar"]
    hf_mask = ~hf["mmu_mask"] if mask_true_is_valid else hf["mmu_mask"]
    cf, ci = central_crop(fl, n_e, 0.0), central_crop(iv, n_e, 0.0)
    cm = central_crop(hf_mask | ~np.isfinite(fl) | ~(iv > 0), n_e, True)
    sf = it["stored_flux"]
    sig = sky_sigma(fl, np.where(hf_mask, 0, iv))
    both = np.isfinite(cf) & np.isfinite(sf)
    d = np.abs(cf - sf)[both]
    out["hf_vs_stored"] = dict(identical_fraction=float(np.mean(d == 0)) if d.size else None,
                               max_abs_diff_over_sigma=float(d.max() / sig) if d.size else None,
                               ivar_identical_fraction=float(np.mean(ci == it["stored_ivar"])),
                               mask_agreement=float(np.mean(cm == it["stored_mask"])))
    # pixels replaced by noise in the K1 input, and the galaxy light they held (HF crop, inside 2 sigma_HSM or 20 px)
    w0 = ~(it["e_w"] > 0)
    yy, xx = np.indices(cf.shape)
    c = (n_e - 1) / 2
    from dp2_cutouts.pairs import common
    mo = common.moments(np.nan_to_num(cf), (~cm).astype(np.int32), (c, c))
    rr = 2.0 * mo["sigma"] if np.isfinite(mo["sigma"]) else 20.0
    gal = np.hypot(xx - c, yy - c) <= max(rr, 5.0)
    tot = float(np.nansum(np.where(gal, cf, 0)))
    out["k1_input"] = dict(weight0_fraction_stamp=float(w0.mean()), weight0_fraction_galaxy=float(w0[gal].mean()),
                           galaxy_flux_replaced_fraction=float(np.nansum(np.where(gal & w0, cf, 0)) / tot)
                           if tot > 0 else None,
                           fill_fraction=None if it["fill"] is None else float(np.mean(it["fill"])))
    a = np.arcsinh(2.5 * it["e_flux"].astype(np.float32) / np.float32(se))
    back = np.sinh(a) * np.float32(se) / np.float32(2.5)
    out["k1_input"]["asinh_roundtrip_max_over_sigma"] = float(np.max(np.abs(back - it["e_flux"])) / sig)
    out["k1_input"]["asinh_input_range"] = [float(a.min()), float(a.max())]
    # truncation: flux of the native plane outside our stamp (sky-subtracted planes: a sum over the valid pixels)
    nat = fl.shape[-1]
    if nat > n_e:
        ok = ~hf_mask & np.isfinite(fl) & (iv > 0)
        y2, x2 = np.indices(fl.shape)
        c2 = (nat - 1) / 2
        inside = (np.abs(x2 - c2) <= n_e // 2) & (np.abs(y2 - c2) <= n_e // 2)
        ftot = float(fl[ok].sum())
        r2 = np.hypot(x2 - c2, y2 - c2)
        ring = ok & ~inside & (r2 <= 1.5 * n_e / 2)
        out["truncation"] = dict(native_px=int(nat), flux_outside_stamp_fraction=float(fl[ok & ~inside].sum() / ftot)
                                 if ftot > 0 else None,
                                 flux_in_ring_1_to_1p5_stamp_fraction=float(fl[ring].sum() / ftot) if ftot > 0 else None)
    else:
        out["truncation"] = dict(native_px=int(nat), note="native plane not larger than our stamp")
    out["sigma_hf"] = sig
    out["hsm_sigma_px_hf_crop"] = float(mo["sigma"])
    _, snr_ap, _ = common.aperture(np.nan_to_num(cf), np.where(cm, 0, ci), c + 0.0, c + 0.0, 5.0)
    out["snr_vis_aper_hf_crop"] = float(snr_ap)
    return out


def recon_metrics(it, rec):
    w = it["e_w"]
    n = w.shape[-1]
    yy, xx = np.indices(w.shape)
    ap = (w > 0) & (np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) <= APER)
    chi2 = float((w * ap * (it["e_flux"] - rec) ** 2).sum() / max(ap.sum(), 1))
    fr = float((rec * ap).sum() / max(abs((it["e_flux"] * ap).sum()), 1e-30))
    return dict(chi2_pix_aper=chi2, flux_ratio_aper=fr)


# ----------------------------------------------------------------------------- analyse
def models(cfg, k1d):
    from dp2_cutouts.deblend import train
    dl = int(cfg["deblend"]["latent_dim"])
    n_e = train.sizes(cfg)[2]
    root = train.run_dir(cfg, "k1").parent
    out = {}
    for name, run in (("K1", cfg["deblend"]["runs"]["k1"]), ("K1'", k1d)):
        rd = root / str(run)
        if not (rd / "decoder_best.weights.h5").exists():
            note(f"{name}: no weights in {rd}, skipped")
            continue
        out[name] = (train.load_k1_encoder(cfg, rd, dl), train.load_decoder(rd / "decoder_best.weights.h5", n_e, 1, dl))
    return out


def reconstruct(mods, e_in, se):
    from keras import ops

    from dp2_cutouts.deblend import infer
    out = {}
    for name, (enc, dec) in mods.items():
        mu = np.asarray(ops.convert_to_numpy(enc(e_in, training=False)[0]))
        out[name] = np.asarray(infer.decode_flat(dec, mu, se))[0, ..., 0]
    return out


def pct(x, v):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return None if (not len(x) or v is None or not np.isfinite(v)) else float(100.0 * np.mean(x <= v))


def mu50(mag, sigma_px):
    r50 = 1.1774 * np.asarray(sigma_px, float) * VIS_SCALE
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(mag, float) + 2.5 * np.log10(2 * np.pi * r50 ** 2)


def analyse(cfg, ids, out, k1d="dbl4_k1d", seed=0):
    from dp2_cutouts.deblend import data, train
    raw = np.load(out / "hf_raw.npz", allow_pickle=False)
    scal = json.loads((out / "hf_scalars.json").read_text()) if (out / "hf_scalars.json").exists() else {}
    n_e = train.sizes(cfg)[2]
    se = float(np.asarray(data.load_norm_stats(cfg)["euclid"]["scale"]).reshape(-1)[0])
    mtv = bool(cfg["euclid"].get("mmu_mask_true_is_valid", True))
    note("locating the targets in D1 / D2 and the pipeline catalogue")
    loc, stores, metas = locate(cfg, ids)
    mods = models(cfg, k1d)
    rows = []
    for k, r in enumerate(ids.itertuples()):
        e = int(r.euclid_id)
        L = loc[k]
        rec = dict(index=int(r.index), euclid_id=str(e), lsst_id=str(int(r.lsst_id)),
                   r50_csv_arcsec=float(r.euclid_vis_r50_arcsec), location=L, hf_found=bool(raw["found"][k]))
        if not raw["found"][k] or f"t{k}_flux" not in raw.files:
            rows.append((rec, None, None, None))
            continue
        hf = dict(flux=raw[f"t{k}_flux"], ivar=raw[f"t{k}_ivar"], mmu_mask=raw[f"t{k}_mmu_mask"],
                  scale=float(raw[f"t{k}_scale"]))
        hits = [dict(h, ds=name) for name in ("d1", "d2") for h in L.get(name, [])]
        it = our_items(cfg, hits, n_e) if hits else None
        if it is None:
            it = pipeline_items(cfg, hf, n_e, seed)
        it["k1_in_flux"] = k1_in_flux(cfg, it["e_in"], se)
        rec["our_source"] = it["source"]
        rec["checks"] = checks(hf, it, n_e, se, mtv)
        rc = reconstruct(mods, it["e_in"], se) if mods else {}
        rec["recon"] = {k_: recon_metrics(it, v) for k_, v in rc.items()}
        # size / brightness / S/N, the dataset's estimators
        cat = (L.get("catalog") or [{}])[0]
        mag = cat.get("euclid_vis_mag")
        if mag is None:
            fx = scal.get(str(e), {}).get("mer_catalogue_flux_detection_total") or \
                scal.get(str(e), {}).get("mer_catalogue_flux_vis_1fwhm_aper")
            mag = 23.9 - 2.5 * np.log10(fx) if fx and fx > 0 else None
        sg = rec["checks"]["hsm_sigma_px_hf_crop"]
        rec["quantities"] = dict(snr_i=cat.get("snr_i", cat.get("cut6_value")), resolution_i=cat.get("resolution_i"),
                                 euclid_vis_mag=mag, sigma_vis_px=sg, r50_arcsec_from_sigma=1.1774 * sg * VIS_SCALE,
                                 mu50_vis=float(mu50(mag, sg)) if mag is not None else None,
                                 snr_vis_aper=rec["checks"]["snr_vis_aper_hf_crop"])
        rows.append((rec, hf, it, rc))
        note(f"target {r.index}: {it['source']}; HF vs stored identical {rec['checks']['hf_vs_stored']}")
    # distributions of the kept D1 / D2
    dist = {}
    for name in ("d1", "d2"):
        m, keep = metas[name]
        mm = m[keep]
        g = lambda c: mm[c].to_numpy(float) if c in mm else np.full(len(mm), np.nan)  # noqa: E731
        dist[name] = dict(snr_i=g("snr_i"), resolution_i=g("resolution_i"), euclid_vis_mag=g("euclid_vis_mag"),
                          sigma_vis_px=g("sigma_vis_px"), mu50_vis=mu50(g("euclid_vis_mag"), g("sigma_vis_px")))
    for rec, *_ in rows:
        q = rec.get("quantities")
        if q:
            rec["percentile_in"] = {name: {k_: pct(v, q.get(k_)) for k_, v in dd.items()} for name, dd in dist.items()}
    rep = dict(targets=[r[0] for r in rows], n_kept=dict(d1=int(metas["d1"][1].sum()), d2=int(metas["d2"][1].sum())),
               medians={n: {k_: float(np.nanmedian(v)) for k_, v in d.items()} for n, d in dist.items()},
               p99={n: {k_: float(np.nanpercentile(v, 99)) for k_, v in d.items()} for n, d in dist.items()})
    (out / "hf_targets.json").write_text(json.dumps(rep, indent=1, default=str))
    figure(rows, n_e, out / "hf_targets.png")
    dist_figure(dist, rows, out / "hf_targets_dist.png")
    (out / "hf_targets.md").write_text(markdown(rep))
    note(f"-> {out / 'hf_targets.json'}")
    return rep


def figure(rows, n_e, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    cols = ["VIS Hugging Face (native)", "VIS stored (ours)", "K1 input", "K1 reconstruction", "K1' reconstruction",
            "Rubin i (observed)"]
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols), 2.7 * len(rows)), squeeze=False)
    for i, (rec, hf, it, rc) in enumerate(rows):
        for a in axs[i]:
            a.set_xticks([])
            a.set_yticks([])
        axs[i, 0].set_ylabel(f"#{rec['index']} r50 {rec['r50_csv_arcsec']:.2f}\"\n{(rec.get('our_source') or '')[:38]}",
                             fontsize=6)
        if hf is None:
            axs[i, 0].text(0.5, 0.5, "not found on HF", ha="center", transform=axs[i, 0].transAxes)
            continue
        sig = rec["checks"]["sigma_hf"]
        st = lambda im: np.arcsinh(np.asarray(im, float) / (3 * sig))  # noqa: E731
        c_ = st(central_crop(hf["flux"], n_e, np.nan))
        vmax = float(np.nanpercentile(c_, 99.8))
        kw = dict(vmin=-0.5, vmax=max(vmax, 1.0), cmap="gray_r", origin="lower")
        nat = hf["flux"].shape[-1]
        h = nat * VIS_SCALE / 2
        axs[i, 0].imshow(st(hf["flux"]), extent=(-h, h, -h, h), **kw)
        s2 = n_e * VIS_SCALE / 2
        axs[i, 0].add_patch(Rectangle((-s2, -s2), 2 * s2, 2 * s2, fill=False, ec="C3", lw=0.8))
        ex = (-s2, s2, -s2, s2)
        axs[i, 1].imshow(st(np.where(it["stored_mask"], np.nan, it["stored_flux"])), extent=ex, **kw)
        axs[i, 2].imshow(st(it["k1_in_flux"]), extent=ex, **kw)
        if (it["e_w"] <= 0).any():
            axs[i, 2].contour(np.linspace(-s2, s2, n_e), np.linspace(-s2, s2, n_e), (it["e_w"] <= 0).astype(float),
                              levels=[0.5], colors="C1", linewidths=0.6)
        for c, name in ((3, "K1"), (4, "K1'")):
            if name in rc:
                axs[i, c].imshow(st(rc[name]), extent=ex, **kw)
                m_ = rec["recon"][name]
                axs[i, c].text(0.03, 0.03, f"χ² {m_['chi2_pix_aper']:.2f}\nflux {m_['flux_ratio_aper']:.2f}",
                               transform=axs[i, c].transAxes, fontsize=6, color="C3")
        if it["r_flux"] is not None:
            ri, rw = it["r_flux"][..., 3], it["r_w"][..., 3]
            sr = sky_sigma(ri, rw)
            rr = np.arcsinh(ri / (3 * sr))
            nr = ri.shape[-1]
            hr = nr * 0.2 / 2
            axs[i, 5].imshow(rr, extent=(-hr, hr, -hr, hr), vmin=-0.5, vmax=max(float(np.percentile(rr, 99.8)), 1.0),
                             cmap="gray_r", origin="lower")
        else:
            axs[i, 5].text(0.5, 0.5, "Rubin stamp\nnot in D1 / D2", ha="center", va="center", fontsize=7,
                           transform=axs[i, 5].transAxes)
        ch = rec["checks"]
        axs[i, 1].text(0.03, 0.03, f"=HF {ch['hf_vs_stored']['identical_fraction']:.3f}", fontsize=6, color="C3",
                       transform=axs[i, 1].transAxes)
        axs[i, 2].text(0.03, 0.03, f"w=0 gal {ch['k1_input']['weight0_fraction_galaxy']:.2f}\nflux repl. "
                                   f"{(ch['k1_input']['galaxy_flux_replaced_fraction'] or 0):.2f}",
                       fontsize=6, color="C3", transform=axs[i, 2].transAxes)
    for c, t in enumerate(cols):
        axs[0, c].set_title(t, fontsize=8)
    fig.suptitle("VIS panels of a row: one scale, arcsinh(f / 3 sigma_sky of the Hugging Face plane); Rubin i: its own "
                 "sigma; red box: our 11.9\" stamp; orange: weight-0 pixels (noise-filled for K1)", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def dist_figure(dist, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [("snr_i", "S/N_i (catalogue)", True), ("sigma_vis_px", "HSM sigma VIS (px)", True),
            ("mu50_vis", "mu50 VIS (mag/arcsec^2)", False), ("resolution_i", "resolution_i", False),
            ("euclid_vis_mag", "VIS mag", False)]
    fig, axs = plt.subplots(1, len(keys), figsize=(3.3 * len(keys), 2.8))
    for ax, (k, lab, lg) in zip(axs, keys):
        for name, col in (("d1", "C2"), ("d2", "C0")):
            x = dist[name][k]
            x = x[np.isfinite(x) & ((x > 0) if lg else True)]
            if len(x):
                b = np.geomspace(max(np.percentile(x, 0.5), 1e-3), np.percentile(x, 99.9), 50) if lg else \
                    np.linspace(np.percentile(x, 0.5), np.percentile(x, 99.5), 50)
                ax.hist(x, bins=b, histtype="step", density=True, color=col, label=name.upper())
        for rec, *_ in rows:
            v = (rec.get("quantities") or {}).get(k)
            if v is not None and np.isfinite(v):
                ax.axvline(v, color="C3", lw=0.8)
                ax.text(v, ax.get_ylim()[1] * 0.95, str(rec["index"]), fontsize=6, color="C3", ha="center")
        if lg:
            ax.set_xscale("log")
        ax.set_xlabel(lab, fontsize=8)
    axs[0].legend(fontsize=7)
    fig.suptitle("kept D1 / D2 (density) and the targets (red, by index)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def markdown(rep):
    L = ["# Hugging Face targets", "", f"kept: D1 {rep['n_kept']['d1']}, D2 {rep['n_kept']['d2']}", "",
         "| # | where | HF = stored | mask agree | w=0 in galaxy | galaxy flux replaced | flux outside stamp | K1 chi2 "
         "| K1' chi2 | S/N_i | sigma_VIS px | mu50 | res_i | pct D1 (S/N, sigma, mu50) | pct D2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, p=3: "-" if v is None else (f"{v:.{p}g}" if isinstance(v, float) else str(v))  # noqa: E731
    for t in rep["targets"]:
        ch, q, pc_ = t.get("checks") or {}, t.get("quantities") or {}, t.get("percentile_in") or {}
        hv, ki, tr = ch.get("hf_vs_stored", {}), ch.get("k1_input", {}), ch.get("truncation", {})
        rc = t.get("recon", {})
        where = "; ".join(f"{d}:{h['how']}{'' if h['kept'] else ' (not kept)'}" for d in ("d1", "d2")
                          for h in t["location"].get(d, [])) or "absent"
        rej = "; ".join(x["reason"] for d in ("d1", "d2") for x in t["location"].get(f"{d}_rejected", []))
        if rej:
            where += f" [rejected: {rej}]"
        pp = lambda d: "/".join(f(pc_.get(d, {}).get(k), 2) for k in ("snr_i", "sigma_vis_px", "mu50_vis"))  # noqa
        L.append(f"| {t['index']} | {where} | {f(hv.get('identical_fraction'))} | {f(hv.get('mask_agreement'))} | "
                 f"{f(ki.get('weight0_fraction_galaxy'))} | {f(ki.get('galaxy_flux_replaced_fraction'))} | "
                 f"{f(tr.get('flux_outside_stamp_fraction'))} | {f(rc.get('K1', {}).get('chi2_pix_aper'))} | "
                 f"{f(rc.get(K1P, {}).get('chi2_pix_aper'))} | {f(q.get('snr_i'))} | "
                 f"{f(q.get('sigma_vis_px'))} | {f(q.get('mu50_vis'))} | {f(q.get('resolution_i'))} | {pp('d1')} | "
                 f"{pp('d2')} |")
    L += ["", "medians of the kept datasets: " + json.dumps({k: {a: round(b, 3) for a, b in v.items()}
                                                             for k, v in rep["medians"].items()})]
    return "\n".join(L) + "\n"


def main():
    note("start")
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=("fetch", "analyse", "all"))
    ap.add_argument("--ids", default=str(DEFAULT_IDS))
    ap.add_argument("--out")
    ap.add_argument("--k1d", default="dbl4_k1d")
    a = ap.parse_args()
    cfg = MLConfig.load(a.config)
    out = out_dir(cfg, a.out)
    ids = read_ids(a.ids)
    if a.step in ("fetch", "all"):
        fetch(cfg, ids, out)
    if a.step in ("analyse", "all"):
        analyse(cfg, ids, out, a.k1d)


if __name__ == "__main__":
    main()
