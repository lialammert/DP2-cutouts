# psf_benchmark.py
# Anna Preto
# AstroDeep Project
# Benchmark of the shape estimators with the TRUE local PSFs of both instruments (2026-12-02, Anna's step 1), before
# any architecture is questioned. Steps (subcommands):
#   select   (Jean Zay, CPU) ~500 isolated D1 galaxies of the test split (deblend.d1_selection applied), stratified in
#            S/N_i x resolution_i (the same number per cell, a cell short of galaxies completed from its S/N row, then
#            from anywhere); writes <deblend>/diagnostics/psf_bench/targets_psf.csv (object_id, d1_row, tract, patch,
#            x_tract, y_tract, ra, dec, stamp origin, snr_i, resolution_i, cell: no pixels) for the Rubin Science
#            Platform (scripts/rsp/fetch_psf_bands.py: the deep_coadd.psf and deep_coadd.sky_projection components of
#            the six bands) and for the VIS PSFs (Euclid Q1 MER CATALOG-PSF-VIS, next step).
#   vis-psf  (anywhere with internet: public Euclid data, no DP2 pixel) the VIS PSF of every target from the Euclid
#            Q1 MER CATALOG-PSF-VIS file of its tile (IRSA's public S3 bucket nasa-irsa-euclid-q1): the tile whose
#            centre is nearest to the galaxy, then its PSF stamp (21 x 21 at 0.1", table "Stamps information": stamp
#            centre in the PSF image, tile position, RA / Dec, FWHM) nearest on the sky. Writes vis_psf.npz (object_id,
#            d1_row, psf (n, 21, 21) normalised, stamp distance ["], stamp FWHM ["], tile, stamp RA / Dec, the second
#            nearest stamp's FWHM and distance). Read by byte ranges (the table and the 21 image rows of each stamp):
#            these files hold a stamp for every catalogue object (~240 MB each), nothing is written to disk but the
#            tile index (cache/tiles_vis_psf.json).
#            The MER mosaic frame is north up, east left (CD1_1 < 0): x towards west, as the stamps.
#   bench    (Jean Zay, CPU, parallel over galaxies) on the D1 stamps of the targets, the PSF-corrected VIS and Rubin i
#            ellipticities of five estimators, each instrument with its TRUE local PSF (psf_bands.npz i band, vis_psf.npz):
#            REGAUSS, LINEAR, BJ, KSB (galsim.hsm.EstimateShear) and ngmix (Gaussian model, PSF fitted by 3 coelliptic
#            Gaussians, ngmix.bootstrap). Convention: every shape as a distortion e = (a^2 - b^2) / (a^2 + b^2) (KSB and
#            ngmix return a shear g: e = 2 g / (1 + |g|^2)); pixel units of each stamp (0.2" Rubin, 0.1" VIS), both
#            frames x towards west, y towards north (the Rubin WCS Jacobian of psf_bands.npz is checked); the bad pixels
#            (MMU mask, ivar <= 0, non-finite, the VIS neighbour fill) excluded (HSM badpix, ngmix weight 0); start at
#            the catalogue position. Control: REGAUSS with the former Gaussian PSFs (Rubin: the catalogue sigma, e1, e2
#            of the i band; VIS: euclid.vis_psf_fwhm, round), on the same galaxies. Also the raw adaptive moments of
#            both stamps (frame check: positive VIS / Rubin slopes in e1 and e2). Per estimator: VIS vs Rubin R^2,
#            RMSE, OLS and Theil-Sen slopes, additive bias, failure rate, CPU time per measurement, on the galaxies
#            valid for that estimator, overall and by S/N_i and resolution_i; true vs Gaussian PSF for REGAUSS on each
#            instrument; the true PSFs' HSM size and ellipticity against the catalogue / assumed values. Writes
#            bench.json and bench_galaxies.csv (ellipticities, flags, times; no pixels).
#            VIS upsampling (--vis-upsample, default 2; 2026-12-02, first run job 1130232): ~30 % of the MER PSF stamps
#            (the peakiest, 19.6 % of the flux in the central 0.1" pixel) made every HSM estimator fail ("collapsed to
#            singular moment matrix": adaptive moments of an undersampled PSF). The VIS stamp and both its PSFs (true,
#            Gaussian control) are interpolated (lanczos5) onto a k times finer grid before HSM; the bad pixels are
#            set to 0 before the interpolation and their mask grown by one fine pixel. Tested on the peaky stamps
#            convolved with known exponentials (k = 2 and 3 agree, within 0.01-0.03 of the truth) and identical to
#            0.01 where the native measurement works; the native REGAUSS is kept (vis_REGAUSS_native). ngmix and the
#            raw moments stay on the native grid. Summaries also on the galaxies valid for every estimator (common),
#            with bootstrap 95 % intervals of R^2 and of the Theil-Sen slope.
#   export-eval  (Jean Zay, CPU) the galaxies of the A / B evaluation caches (ab_predict: d2_val, d1_test; the
#            same rows as every earlier evaluation) as targets for the true PSFs (2026-12-02, Anna: step 2, kept for
#            later runs, B' included): <psf_bench>/eval/targets_eval.csv with dataset, row, d1_row (= row for D1, -1
#            for D2: the RSP script keys on it), object_id, tract, patch, x_tract, y_tract, ra, dec (D2: the Euclid
#            target's catalogue position). The RSP and VIS steps then run on it unchanged.
# Usage: python scripts/inspect/psf_benchmark.py <ML config> select [--n 500] [--split test] [--seed 0] [--out DIR]
#        python scripts/inspect/psf_benchmark.py <ML config> export-eval --cache DIR_AB_PREDICT [--out DIR]
#        python scripts/inspect/psf_benchmark.py - vis-psf --targets targets_psf.csv --out vis_psf.npz [--cache DIR]
#        python scripts/inspect/psf_benchmark.py <ML config> bench [--estimators ...] [--workers N] [--out DIR]

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SNR_EDGES = (5, 10, 20, 50, 80, 1e9)
RES_EDGES = (0.0, 0.3, 0.5, 0.7, 1e9)
TARGET_COLUMNS = ("object_id", "tract", "patch", "x_tract", "y_tract", "ra", "dec")


def out_dir(cfg, out=None):
    from dp2_cutouts.deblend import data
    d = Path(out or data.deblend_dir(cfg) / "diagnostics" / "psf_bench")
    d.mkdir(parents=True, exist_ok=True)
    return d


def stratified(snr, res, cand, n, seed, snr_edges=SNR_EDGES, res_edges=RES_EDGES):
    # n rows of cand (indices) spread evenly over the S/N x resolution cells; a short cell is completed from the
    # rest of its S/N row, then from any remaining candidate. -> (rows, cell label per row, counts per cell)
    rng = np.random.default_rng(seed)
    ci = np.digitize(snr[cand], snr_edges[1:-1])
    ri = np.digitize(res[cand], res_edges[1:-1])
    ok = (snr[cand] >= snr_edges[0]) & np.isfinite(res[cand]) & np.isfinite(snr[cand])
    ns, nr = len(snr_edges) - 1, len(res_edges) - 1
    per = int(np.ceil(n / (ns * nr)))
    taken = np.zeros(len(cand), bool)
    for a in range(ns):
        for b in range(nr):
            pool = np.flatnonzero(ok & (ci == a) & (ri == b) & ~taken)
            taken[rng.choice(pool, min(per, len(pool)), replace=False)] = True
    for a in range(ns):                                   # complete each S/N row to its share
        want = per * nr - int((taken & (ci == a)).sum())
        pool = np.flatnonzero(ok & (ci == a) & ~taken)
        if want > 0 and len(pool):
            taken[rng.choice(pool, min(want, len(pool)), replace=False)] = True
    want = n - int(taken.sum())
    pool = np.flatnonzero(ok & ~taken)
    if want > 0 and len(pool):
        taken[rng.choice(pool, min(want, len(pool)), replace=False)] = True
    sel = np.flatnonzero(taken)
    if len(sel) > n:                                       # the ceil of per can overshoot: trim at random
        sel = np.sort(rng.choice(sel, n, replace=False))
    lab = np.array([f"snr{ci[k]}_res{ri[k]}" for k in sel])
    counts = {f"snr{a}_res{b}": int(((ci[sel] == a) & (ri[sel] == b)).sum()) for a in range(ns) for b in range(nr)}
    return cand[sel], lab, counts


def select(cfg, n=500, split="test", seed=0, out=None):
    from dp2_cutouts.deblend import data
    d = out_dir(cfg, out)
    import pyarrow.parquet as pq
    have = set(pq.read_schema(cfg.dataset_dir("d1") / "meta.parquet").names)
    miss = [c for c in TARGET_COLUMNS[:5] + ("split", "snr_i", "resolution_i") if c not in have]
    if miss:
        raise RuntimeError(f"D1 metadata lacks {miss}")
    cols = [c for c in TARGET_COLUMNS if c in have]
    m = data.Store(cfg.dataset_dir("d1"), cols + ["split", "snr_i", "resolution_i"], shared=True).meta
    keep, info = data.d1_keep(cfg, m)
    cand = np.flatnonzero((m["split"] == split).to_numpy() & np.asarray(keep, bool))
    rows, lab, counts = stratified(m["snr_i"].to_numpy(float), m["resolution_i"].to_numpy(float), cand, n, seed)
    o = np.argsort(rows)
    rows, lab = rows[o], lab[o]
    t = m.iloc[rows][cols + ["snr_i", "resolution_i"]].reset_index(drop=True)
    half = int(cfg["rubin"]["stamp_px"]) // 2
    t.insert(1, "d1_row", rows)
    t["stamp_x0"] = np.floor(t["x_tract"].to_numpy(float) + 0.5).astype(int) - half
    t["stamp_y0"] = np.floor(t["y_tract"].to_numpy(float) + 0.5).astype(int) - half
    t["stamp_px"] = int(cfg["rubin"]["stamp_px"])
    t["cell"] = lab
    t.to_csv(d / "targets_psf.csv", index=False)
    s = dict(split=split, seed=seed, n=int(len(rows)), candidates=int(len(cand)), d1_selection=info,
             snr_edges=list(SNR_EDGES[:-1]) + ["inf"], res_edges=list(RES_EDGES[:-1]) + ["inf"], cells=counts,
             patches=int(t[["tract", "patch"]].drop_duplicates().shape[0]))
    (d / "selection.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    print(f"-> {d / 'targets_psf.csv'} ({len(t)} galaxies, {s['patches']} patches): copy it to the Rubin Science "
          f"Platform and run scripts/rsp/fetch_psf_bands.py there")
    return t


def export_eval(cfg, cache, out=None, sets=(("d2", "val"), ("d1", "test")), suffix=None):
    # sets / suffix (2026-12-06, the final evaluation on the holdout): --sets d2_holdout d1_holdout --suffix holdout
    # writes targets_eval_holdout.csv; the PSF files fetched from it are then psf_bands_eval_holdout.npz and
    # vis_psf_eval_holdout.npz (psf_eval.py --psf-suffix holdout)
    import pandas as pd
    import pyarrow.parquet as pq

    from dp2_cutouts.deblend import data
    d = out_dir(cfg, out) / "eval"
    d.mkdir(parents=True, exist_ok=True)
    parts = []
    for dset, sp in sets:
        p = Path(cache) / f"cache_{dset}_{sp}.npz"
        if not p.exists():
            print(f"no {p}: skipped", flush=True)
            continue
        rows = np.load(p)["rows"].astype(np.int64)
        have = set(pq.read_schema(cfg.dataset_dir(dset) / "meta.parquet").names)
        ra, dec = ("euclid_ra", "euclid_dec") if dset == "d2" and "euclid_ra" in have else ("ra", "dec")
        # D2 rows are Euclid targets: their id is euclid_object_id (no object_id column)
        oid = "object_id" if "object_id" in have else "euclid_object_id"
        cols = [oid, "tract", "patch", "x_tract", "y_tract", ra, dec]
        miss = [c for c in cols if c not in have]
        if miss:
            raise RuntimeError(f"{dset} metadata lacks {miss}")
        m = data.Store(cfg.dataset_dir(dset), cols, shared=True).meta.iloc[rows].reset_index(drop=True)
        t = m[cols].rename(columns={ra: "ra", dec: "dec", oid: "object_id"})
        t.insert(0, "dataset", f"{dset}_{sp}")
        t.insert(1, "row", rows)
        t.insert(2, "d1_row", rows if dset == "d1" else -1)
        parts.append(t)
        print(f"{dset} {sp}: {len(t)} galaxies, {t[['tract', 'patch']].drop_duplicates().shape[0]} patches", flush=True)
    t = pd.concat(parts, ignore_index=True)
    name = f"targets_eval_{suffix}.csv" if suffix else "targets_eval.csv"
    t.to_csv(d / name, index=False)
    sfx = f"_{suffix}" if suffix else ""
    print(f"-> {d / name} ({len(t)} galaxies): run scripts/rsp/fetch_psf_bands.py {name} psf_bands_eval{sfx}.npz on "
          f"the Rubin Science Platform, and psf_benchmark.py - vis-psf --targets {name} --out vis_psf_eval{sfx}.npz",
          flush=True)
    return t


# ----------------------------------------------------------------------------- VIS PSFs (Euclid Q1 MER)
S3 = "https://nasa-irsa-euclid-q1.s3.amazonaws.com"


def _get(url, rng=None, tries=4):
    import time
    import urllib.request
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - retried, then raised
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def _s3_list(prefix, delimiter=None):
    # keys (or common prefixes with a delimiter) under prefix, all pages
    import re
    import urllib.parse
    out, token = [], None
    while True:
        q = dict({"list-type": "2", "prefix": prefix}, **({"delimiter": delimiter} if delimiter else {}),
                 **({"continuation-token": token} if token else {}))
        x = _get(f"{S3}/?{urllib.parse.urlencode(q)}").decode()
        tag = "Prefix" if delimiter else "Key"
        body = x.split("<CommonPrefixes>", 1)[1] if delimiter and "<CommonPrefixes>" in x else x
        out += re.findall(rf"<{tag}>([^<]+)</{tag}>", body)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return [o for o in out if o != prefix]
        token = m.group(1)


def _psf_header_center(url):
    # CRVAL1 / CRVAL2 of the PSF image extension (the tile centre) from the first blocks of the file
    raw = _get(url, (0, 2880 * 8 - 1)).decode("ascii", "replace")
    cards = [raw[i:i + 80] for i in range(0, len(raw), 80)]
    ext, val = False, {}
    for c in cards:
        if c.startswith("XTENSION"):
            ext = True
        if ext and c[:8].strip() in ("CRVAL1", "CRVAL2"):
            val[c[:8].strip()] = float(c[10:].split("/")[0])
        if ext and c.startswith("END "):
            break
    return val.get("CRVAL1"), val.get("CRVAL2")


def tile_index(cache):
    # {tile: (CATALOG-PSF-VIS key, ra, dec of the tile centre)} of every Q1 MER tile, cached in cache/tiles_vis_psf.json
    p = Path(cache) / "tiles_vis_psf.json"
    if p.exists():
        return json.loads(p.read_text())
    from concurrent.futures import ThreadPoolExecutor
    tiles = [t.rstrip("/").split("/")[-1] for t in _s3_list("q1/MER/", "/")]

    def one(t):
        keys = [k for k in _s3_list(f"q1/MER/{t}/VIS/") if "CATALOG-PSF-VIS" in k]
        if not keys:
            return t, None
        ra, dec = _psf_header_center(f"{S3}/{keys[0]}")
        return t, (keys[0], ra, dec)
    with ThreadPoolExecutor(16) as ex:
        idx = {t: v for t, v in ex.map(one, tiles) if v is not None}
    Path(cache).mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(idx))
    print(f"{len(idx)} Q1 MER tiles with a CATALOG-PSF-VIS file (of {len(tiles)}) -> {p}", flush=True)
    return idx


def _sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = (np.radians(np.asarray(v, float)) for v in (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


class RemoteFits:
    # A FITS file on the S3 bucket read by byte ranges only (2026-12-02: the CATALOG-PSF-VIS files of the DP2 fields
    # hold a PSF stamp for every catalogue object, ~240 MB each; nothing is written to disk). Extension 1: the PSF
    # image (BITPIX -32, big-endian), extension 2: the "Stamps information" table (7 doubles per row).
    def __init__(self, url):
        self.url = url
        self.hdus, off = [], 0
        for _ in range(3):
            hdr, size = self._header(off)
            self.hdus.append(dict(hdr, _off=off + size))
            off = off + size + self._padded(self._data_bytes(hdr))

    def _header(self, off):
        cards, n = [], 0
        while True:
            blk = _get(self.url, (off + n, off + n + 2880 * 4 - 1)).decode("ascii", "replace")
            n += len(blk)
            new = [blk[i:i + 80] for i in range(0, len(blk), 80)]
            cards += new
            if any(c.startswith("END ") or c.rstrip() == "END" for c in new):
                break
        hdr = {}
        for c in cards:
            k = c[:8].strip()
            if k == "END":
                break
            if c[8:10] == "= ":
                v = c[10:].split("/")[0].strip().strip("'").strip()
                try:
                    v = int(v)
                except ValueError:
                    try:
                        v = float(v)
                    except ValueError:
                        pass
                hdr[k] = v
        size = (cards.index(next(c for c in cards if c.startswith("END ") or c.rstrip() == "END")) + 1) * 80
        return hdr, self._padded(size)

    @staticmethod
    def _padded(n):
        return -(-int(n) // 2880) * 2880

    @staticmethod
    def _data_bytes(h):
        if int(h.get("NAXIS", 0)) == 0:
            return 0
        n = abs(int(h["BITPIX"])) // 8
        for k in range(1, int(h["NAXIS"]) + 1):
            n *= int(h[f"NAXIS{k}"])
        return n + int(h.get("PCOUNT", 0))

    def table(self):
        h = self.hdus[2]
        nrow, rb = int(h["NAXIS2"]), int(h["NAXIS1"])
        raw = _get(self.url, (h["_off"], h["_off"] + nrow * rb - 1)) if nrow else b""
        names = [h[f"TTYPE{k}"] for k in range(1, int(h["TFIELDS"]) + 1)]
        a = np.frombuffer(raw, ">f8").reshape(nrow, len(names)).astype(float)
        return {nm: a[:, k] for k, nm in enumerate(names)}

    def stamp(self, x0, y0, ns):
        # rows y0 .. y0 + ns - 1 (0-based), columns x0 .. x0 + ns - 1 of the PSF image, one ranged read
        h = self.hdus[1]
        w = int(h["NAXIS1"])
        if x0 < 0 or y0 < 0 or x0 + ns > w or y0 + ns > int(h["NAXIS2"]):
            return None
        a = h["_off"] + (y0 * w) * 4
        raw = _get(self.url, (a, a + ns * w * 4 - 1))
        return np.frombuffer(raw, ">f4").reshape(ns, w)[:, x0:x0 + ns].astype(np.float64)


def vis_psf(targets, out, cache, max_tile_deg=0.45, good_arcsec=1.0, threads=16, tile_threads=4):
    # the VIS PSF stamp nearest to each galaxy: first in the tile of the nearest centre, then, for the galaxies still
    # farther than good_arcsec from a stamp, in every tile whose centre is within max_tile_deg (overlaps).
    # The ranged reads are concurrent: tile_threads tiles at a time, threads stamp reads per tile (one sequential
    # read per galaxy ran at ~1.3 galaxies/s); a galaxy keeps its nearest stamp whatever the order of the tiles.
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    t = pd.read_csv(targets)
    idx = tile_index(cache)
    names = list(idx)
    tra = np.array([idx[k][1] for k in names])
    tdec = np.array([idx[k][2] for k in names])
    n = len(t)
    res = dict(psf=np.zeros((n, 21, 21), np.float32), dist_arcsec=np.full(n, np.inf), fwhm=np.full(n, np.nan),
               dist2_arcsec=np.full(n, np.nan), fwhm2=np.full(n, np.nan), tile_dist_deg=np.full(n, np.nan),
               stamp_ra=np.full(n, np.nan), stamp_dec=np.full(n, np.nan), tile=np.zeros(n, np.int64),
               ok=np.zeros(n, bool))
    seps = np.stack([_sep_deg(ra, dec, tra, tdec) for ra, dec in zip(t["ra"], t["dec"])])
    used = set()
    lock = threading.Lock()

    def visit(j, gals):
        tile = names[j]
        rf = RemoteFits(f"{S3}/{idx[tile][0]}")
        st = rf.table()
        ns = int(rf.hdus[1].get("STMPSIZE", 21))
        sra, sdec, sfw = st["RA"], st["Dec"], st["FWHM"]
        todo = []
        for i in gals:
            dd = _sep_deg(t["ra"].iloc[i], t["dec"].iloc[i], sra, sdec) * 3600
            o = np.argsort(dd)
            k = o[0]
            if dd[k] >= res["dist_arcsec"][i]:
                continue
            x0, y0 = int(round(st["x_center"][k])) - 1 - ns // 2, int(round(st["y_center"][k])) - 1 - ns // 2
            todo.append((i, k, o[1] if len(o) > 1 else None, dd, x0, y0))   # x_center / y_center are 1-based

        def one(item):
            i, k, k2, dd, x0, y0 = item
            stamp = rf.stamp(x0, y0, ns)
            if stamp is None or not np.isfinite(stamp).all() or stamp.sum() <= 0:
                return
            with lock:
                if dd[k] >= res["dist_arcsec"][i]:
                    return
                used.add(tile)
                res["psf"][i] = (stamp / stamp.sum()).astype(np.float32)
                res["dist_arcsec"][i], res["fwhm"][i] = dd[k], sfw[k]
                if k2 is not None:
                    res["dist2_arcsec"][i], res["fwhm2"][i] = dd[k2], sfw[k2]
                res["stamp_ra"][i], res["stamp_dec"][i] = sra[k], sdec[k]
                res["tile"][i], res["tile_dist_deg"][i], res["ok"][i] = int(tile), seps[i, j], True
        with ThreadPoolExecutor(max(1, int(threads))) as ex:
            list(ex.map(one, todo))
        print(f"tile {tile}: {len(gals)} galaxies, {len(sra)} stamps", flush=True)

    first = np.argmin(seps, axis=1)

    def visit_all(jobs):
        with ThreadPoolExecutor(max(1, int(tile_threads))) as ex:
            list(ex.map(lambda jg: visit(*jg), jobs))

    visit_all([(int(j), list(np.flatnonzero(first == j))) for j in np.unique(first)])
    far = np.flatnonzero(res["dist_arcsec"] > good_arcsec)
    print(f"{len(far)} galaxies farther than {good_arcsec}\" from a stamp of their nearest tile: other tiles", flush=True)
    second = sorted({int(k) for i in far for k in np.flatnonzero(seps[i] <= max_tile_deg)} - set(first[far].tolist()))
    visit_all([(j, g) for j in second if (g := [int(i) for i in far if seps[i, j] <= max_tile_deg])])
    res["dist_arcsec"][~res["ok"]] = np.nan
    keys = {c: (t[c].to_numpy().astype(str) if c == "dataset" else t[c].to_numpy()) for c in ("dataset", "row") if c in t}
    np.savez_compressed(out, object_id=t["object_id"].to_numpy(np.int64), d1_row=t["d1_row"].to_numpy(np.int64),
                        **keys, **res, meta=json.dumps(dict(source="Euclid Q1 MER CATALOG-PSF-VIS (IRSA S3, ranged reads)",
                                                    pixel_arcsec=0.1, frame="tile: x west, y north", stamp=21)))
    ok = res["ok"]
    d = res["dist_arcsec"]
    print(f"{int(ok.sum())}/{n} VIS PSFs from {len(used)} tiles -> {out}; nearest stamp median "
          f"{np.nanmedian(d):.2f} arcsec, > {good_arcsec} arcsec: {int(np.sum(d > good_arcsec))}, max "
          f"{np.nanmax(d):.1f}; FWHM median {np.nanmedian(res['fwhm']):.3f} arcsec "
          f"[{np.nanpercentile(res['fwhm'], 5):.3f}, {np.nanpercentile(res['fwhm'], 95):.3f}]", flush=True)
    return res


# ----------------------------------------------------------------------------- estimators
ESTIMATORS = ("REGAUSS", "LINEAR", "BJ", "KSB", "ngmix")


def g_to_e(g1, g2):
    g = complex(g1, g2)
    e = 2 * g / (1 + abs(g) ** 2)
    return e.real, e.imag


def hsm_shape(img, bad, xy, psf, method):
    # (e1, e2, error) PSF-corrected with galsim.hsm (pixel units, 0-based xy)
    import galsim
    try:
        gi = galsim.Image(np.ascontiguousarray(img, np.float64), scale=1.0)
        bp = galsim.Image(np.ascontiguousarray(bad, np.int32), scale=1.0)
        pi = galsim.Image(np.ascontiguousarray(psf, np.float64), scale=1.0)
        r = galsim.hsm.EstimateShear(gi, pi, badpix=bp, shear_est=method, strict=False,
                                     guess_centroid=galsim.PositionD(float(xy[0]) + 1.0, float(xy[1]) + 1.0))
    except Exception as e:  # noqa: BLE001 - a failure is a result
        return np.nan, np.nan, f"{type(e).__name__}: {e}"[:120]
    if r.error_message:
        return np.nan, np.nan, r.error_message.strip()[:120]
    e1, e2 = g_to_e(r.corrected_g1, r.corrected_g2) if r.meas_type == "g" else (r.corrected_e1, r.corrected_e2)
    if not np.hypot(e1, e2) < 1:
        return np.nan, np.nan, "|e| >= 1"
    return float(e1), float(e2), ""


def raw_moments(img, bad, xy):
    # adaptive moments of the stamp (PSF included): (e1, e2, sigma px, error)
    import galsim
    try:
        m = galsim.hsm.FindAdaptiveMom(galsim.Image(np.ascontiguousarray(img, np.float64), scale=1.0),
                                       badpix=galsim.Image(np.ascontiguousarray(bad, np.int32), scale=1.0),
                                       guess_centroid=galsim.PositionD(float(xy[0]) + 1.0, float(xy[1]) + 1.0),
                                       strict=False)
    except Exception as e:  # noqa: BLE001
        return np.nan, np.nan, np.nan, f"{type(e).__name__}"
    if m.error_message:
        return np.nan, np.nan, np.nan, m.error_message.strip()[:120]
    return float(m.observed_shape.e1), float(m.observed_shape.e2), float(m.moments_sigma), ""


def ngmix_shape(img, wt, xy, psf, seed, t_guess=4.0):
    # Gaussian model convolved with the PSF fitted by 3 coelliptic Gaussians (ngmix.bootstrap) -> (e1, e2, error)
    import ngmix
    try:
        rng = np.random.default_rng(seed)
        pc = (psf.shape[0] - 1) / 2
        pobs = ngmix.Observation(np.asarray(psf, np.float64),
                                 weight=np.full(psf.shape, 1.0 / (1e-4 * float(np.max(psf))) ** 2),
                                 jacobian=ngmix.DiagonalJacobian(row=pc, col=pc, scale=1.0))
        obs = ngmix.Observation(np.asarray(img, np.float64), weight=np.asarray(wt, np.float64),
                                jacobian=ngmix.DiagonalJacobian(row=float(xy[1]), col=float(xy[0]), scale=1.0),
                                psf=pobs)
        prun = ngmix.runners.PSFRunner(fitter=ngmix.fitting.CoellipFitter(ngauss=3),
                                       guesser=ngmix.guessers.CoellipPSFGuesser(rng=rng, ngauss=3), ntry=4)
        run = ngmix.runners.Runner(fitter=ngmix.fitting.Fitter(model="gauss"),
                                   guesser=ngmix.guessers.TPSFFluxGuesser(rng=rng, T=float(t_guess)), ntry=4)
        res = ngmix.bootstrap.bootstrap(obs, runner=run, psf_runner=prun)
    except Exception as e:  # noqa: BLE001
        return np.nan, np.nan, f"{type(e).__name__}: {e}"[:120]
    if res["flags"]:
        return np.nan, np.nan, f"flags {res['flags']}"
    e1, e2 = g_to_e(*res["g"])
    if not np.hypot(e1, e2) < 1:
        return np.nan, np.nan, "|e| >= 1"
    return float(e1), float(e2), ""


def upsample(img, k):
    # the image interpolated (lanczos5) onto a k times finer grid, odd size kept for a PSF (centred)
    import galsim
    if k <= 1:
        return img
    ii = galsim.InterpolatedImage(galsim.Image(np.ascontiguousarray(img, np.float64), scale=1.0),
                                  x_interpolant="lanczos5")
    n = img.shape[0] * k + (1 if img.shape[0] % 2 else 0)
    return ii.drawImage(nx=n, ny=n, scale=1.0 / k, method="no_pixel").array


def fine_xy(xy, k, n_native):
    # a native pixel position on the k times finer grid of upsample (same centre)
    c0, c1 = (n_native - 1) / 2, (n_native * k + (1 if n_native % 2 else 0) - 1) / 2
    return (c1 + k * (xy[0] - c0), c1 + k * (xy[1] - c0))


def fine_mask(bad, k):
    from scipy import ndimage
    if k <= 1:
        return bad
    n = bad.shape[0] * k + (1 if bad.shape[0] % 2 else 0)
    m = np.zeros((n, n), bool)
    m[:bad.shape[0] * k, :bad.shape[1] * k] = np.kron(bad, np.ones((k, k), bool))
    return ndimage.binary_dilation(m, iterations=1)


def measure_one(item):
    # every estimator on both stamps of one galaxy (one process task) -> flat dict
    import time as _t
    out = dict(i=item["i"])
    for side in ("rubin", "vis"):
        d = item[side]
        bad = d["bad"]
        wt = np.where(bad, 0.0, d["ivar"])
        e1, e2, sig, err = raw_moments(d["img"], bad, d["xy"])
        out.update({f"{side}_raw_e1": e1, f"{side}_raw_e2": e2, f"{side}_raw_sigma_px": sig, f"{side}_raw_err": err})
        tg = max(2 * sig ** 2 - 2 * d["psf_sigma_px"] ** 2, 1.0) if np.isfinite(sig) else 4.0
        k = int(d.get("upsample", 1))
        n0 = d["img"].shape[0]
        if k > 1:
            # HSM on a k times finer grid (undersampled VIS PSF, see the header); native REGAUSS kept for reference
            e1, e2, err = hsm_shape(d["img"], bad, d["xy"], d["psf"], "REGAUSS")
            out.update({f"{side}_REGAUSS_native_e1": e1, f"{side}_REGAUSS_native_e2": e2,
                        f"{side}_REGAUSS_native_err": err})
            h_img, h_bad = upsample(np.where(bad, 0.0, d["img"]), k), fine_mask(bad, k)
            h_xy, h_psf, h_gauss = fine_xy(d["xy"], k, n0), upsample(d["psf"], k), upsample(d["psf_gauss"], k)
        else:
            h_img, h_bad, h_xy, h_psf, h_gauss = d["img"], bad, d["xy"], d["psf"], d["psf_gauss"]
        for est in item["estimators"]:
            t0 = _t.perf_counter()
            if est == "ngmix":
                e1, e2, err = ngmix_shape(d["img"], wt, d["xy"], d["psf"], item["seed"], tg)
            else:
                e1, e2, err = hsm_shape(h_img, h_bad, h_xy, h_psf, est)
            out.update({f"{side}_{est}_e1": e1, f"{side}_{est}_e2": e2, f"{side}_{est}_err": err,
                        f"{side}_{est}_s": _t.perf_counter() - t0})
        e1, e2, err = hsm_shape(h_img, h_bad, h_xy, h_gauss, "REGAUSS")
        out.update({f"{side}_REGAUSS_gauss_e1": e1, f"{side}_REGAUSS_gauss_e2": e2, f"{side}_REGAUSS_gauss_err": err})
        ps = raw_moments(d["psf"], np.zeros(d["psf"].shape, bool), ((d["psf"].shape[1] - 1) / 2,) * 2)
        out.update({f"{side}_psf_e1": ps[0], f"{side}_psf_e2": ps[1], f"{side}_psf_sigma_px": ps[2]})
    return out


def _many(items, workers):
    if workers <= 1 or len(items) < 8:
        return [measure_one(x) for x in items]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(measure_one, items, chunksize=4))


# ----------------------------------------------------------------------------- metrics
def theil_sen(x, y):
    from scipy.stats import theilslopes
    return float(theilslopes(y, x)[0]) if len(x) >= 10 else np.nan


def relation(x, y):
    # y (VIS) against x (Rubin), finite pairs: n, R^2 of y = x, RMSE, OLS slope / intercept, Theil-Sen slope, bias
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    r = dict(n=int(ok.sum()))
    if len(x) < 10:
        return r
    ss = np.sum((y - y.mean()) ** 2)
    a, b = np.polyfit(x, y, 1)
    r.update(R2=float(1 - np.sum((y - x) ** 2) / ss) if ss > 0 else np.nan, rmse=float(np.sqrt(np.mean((y - x) ** 2))),
             slope_ols=float(a), intercept_ols=float(b), slope_theil_sen=theil_sen(x, y), bias=float(np.mean(x - y)),
             rho2=float(np.corrcoef(x, y)[0, 1] ** 2))
    return r


def boot_relation(x, y, rng, n_boot=300):
    # relation() plus 95 % intervals: R^2 by bootstrap (vectorised, cheap); the Theil-Sen slope by its own
    # distribution-free interval (scipy.stats.theilslopes, Sen 1968) instead of a bootstrap of it (2026-12-02: 300
    # Theil-Sen fits on ~2000 galaxies per comparison, 2 M pair slopes each, made the step-2 analysis take ~1 h)
    from scipy.stats import theilslopes
    r = relation(x, y)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 20:
        return r
    i = rng.integers(0, len(x), (int(n_boot), len(x)))
    xb, yb = x[i], y[i]
    ss = np.sum((yb - yb.mean(1, keepdims=True)) ** 2, 1)
    r2 = np.where(ss > 0, 1 - np.sum((yb - xb) ** 2, 1) / np.where(ss > 0, ss, 1), np.nan)
    r["R2_ci"] = [float(v) for v in np.nanpercentile(r2, [2.5, 97.5])]
    ts = theilslopes(y, x, alpha=0.95)
    r["slope_theil_sen_ci"] = [float(ts[2]), float(ts[3])]
    return r


def _binned(df, fn, col, edges):
    v = df[col].to_numpy(float)
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (v >= lo) & (v < hi)
        out[f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"] = fn(df[sel])
    return out


def summarise(df, estimators):
    res = dict(n=int(len(df)), estimators={})

    def rel(d, a, b):
        return {q: relation(d[f"{a}_{q}"].to_numpy(float), d[f"{b}_{q}"].to_numpy(float)) for q in ("e1", "e2")}
    for est in estimators:
        fail_r = df[f"rubin_{est}_e1"].isna()
        fail_v = df[f"vis_{est}_e1"].isna()
        r = dict(failure_rubin=float(fail_r.mean()), failure_vis=float(fail_v.mean()),
                 failure_either=float((fail_r | fail_v).mean()),
                 ms_rubin=float(1e3 * df[f"rubin_{est}_s"].median()), ms_vis=float(1e3 * df[f"vis_{est}_s"].median()),
                 errors_rubin=df.loc[fail_r, f"rubin_{est}_err"].value_counts().head(3).to_dict(),
                 errors_vis=df.loc[fail_v, f"vis_{est}_err"].value_counts().head(3).to_dict())
        f = lambda d, est=est: rel(d, f"rubin_{est}", f"vis_{est}")  # noqa: E731
        r["vis_vs_rubin"] = f(df)
        r["by_snr_i"] = _binned(df, f, "snr_i", SNR_EDGES)
        r["by_resolution_i"] = _binned(df, f, "resolution_i", RES_EDGES)
        res["estimators"][est] = r
    # REGAUSS: true vs Gaussian PSF on each instrument, and the VIS / Rubin relation with the Gaussian PSFs
    g = dict(rubin_true_vs_gauss=rel(df, "rubin_REGAUSS_gauss", "rubin_REGAUSS"),
             vis_true_vs_gauss=rel(df, "vis_REGAUSS_gauss", "vis_REGAUSS"),
             vis_vs_rubin_gauss=rel(df, "rubin_REGAUSS_gauss", "vis_REGAUSS_gauss"),
             failure_gauss_rubin=float(df["rubin_REGAUSS_gauss_e1"].isna().mean()),
             failure_gauss_vis=float(df["vis_REGAUSS_gauss_e1"].isna().mean()))
    for side in ("rubin", "vis"):
        a = np.hypot(df[f"{side}_REGAUSS_e1"], df[f"{side}_REGAUSS_e2"])
        b = np.hypot(df[f"{side}_REGAUSS_gauss_e1"], df[f"{side}_REGAUSS_gauss_e2"])
        ok = np.isfinite(a) & np.isfinite(b)
        g[f"{side}_median_abs_e_true_over_gauss"] = float(np.median(a[ok] / np.maximum(b[ok], 1e-6))) if ok.any() else np.nan
        g[f"{side}_by_resolution_i"] = _binned(df, lambda d, side=side: rel(d, f"{side}_REGAUSS_gauss",
                                                                            f"{side}_REGAUSS"), "resolution_i", RES_EDGES)
    res["regauss_gaussian_psf_control"] = g
    # every estimator on the same galaxies (valid for all of them, both instruments), bootstrap intervals
    ok = np.ones(len(df), bool)
    for est in estimators:
        ok &= df[f"rubin_{est}_e1"].notna().to_numpy() & df[f"vis_{est}_e1"].notna().to_numpy()
    com = df[ok]
    rng = np.random.default_rng(0)
    res["common"] = dict(n=int(ok.sum()), estimators={})
    for est in estimators:
        fb = lambda d, est=est: {q: boot_relation(d[f"rubin_{est}_{q}"].to_numpy(float),  # noqa: E731
                                                  d[f"vis_{est}_{q}"].to_numpy(float), rng) for q in ("e1", "e2")}
        res["common"]["estimators"][est] = dict(all=fb(com), snr_ge_50=fb(com[com["snr_i"] >= 50]),
                                                by_snr_i=_binned(com, fb, "snr_i", SNR_EDGES))
    if "vis_REGAUSS_native_e1" in df:
        res["vis_upsampled_vs_native_regauss"] = rel(df, "vis_REGAUSS_native", "vis_REGAUSS")
        res["vis_native_regauss_failure"] = float(df["vis_REGAUSS_native_e1"].isna().mean())
    # frame check: raw moments, VIS against Rubin (positive slopes expected for both components)
    res["frame_check_raw_moments"] = rel(df[df["snr_i"] >= 50], "rubin_raw", "vis_raw")
    # the true PSFs against the catalogue / assumed ones
    res["psf"] = dict(
        rubin_sigma_px_true_median=float(df["rubin_psf_sigma_px"].median()),
        rubin_sigma_px_catalogue_median=float(df["rubin_psf_sigma_cat_px"].median()),
        rubin_sigma_ratio_true_over_catalogue=float((df["rubin_psf_sigma_px"] / df["rubin_psf_sigma_cat_px"]).median()),
        rubin_e1_true_vs_catalogue=relation(df["rubin_psf_e1_cat"].to_numpy(float), df["rubin_psf_e1"].to_numpy(float)),
        rubin_e2_true_vs_catalogue=relation(df["rubin_psf_e2_cat"].to_numpy(float), df["rubin_psf_e2"].to_numpy(float)),
        vis_sigma_px_true_median=float(df["vis_psf_sigma_px"].median()),
        vis_sigma_px_assumed=float(df["vis_psf_sigma_assumed_px"].iloc[0]) if len(df) else np.nan,
        vis_fwhm_mer_median=float(df["vis_fwhm_mer"].median()))
    return res


def bench(cfg, out=None, estimators=ESTIMATORS, workers=None, max_n=None, vis_upsample=2):
    import time
    import pandas as pd
    from dp2_cutouts.deblend import data, shapes
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    d = out_dir(cfg, out)
    t = pd.read_csv(d / "targets_psf.csv")
    R, V = np.load(d / "psf_bands.npz"), np.load(d / "vis_psf.npz")
    if not (np.array_equal(R["d1_row"], t["d1_row"]) and np.array_equal(V["d1_row"], t["d1_row"])):
        raise RuntimeError("targets_psf.csv, psf_bands.npz and vis_psf.npz do not hold the same galaxies in order")
    ib = list(R["bands"]).index("i")
    keep = np.asarray(R["ok"][:, ib], bool) & np.asarray(V["ok"], bool)
    if max_n:
        keep &= np.arange(len(t)) < int(max_n)
    # frame of the Rubin stamps from the coadd WCS: x towards west (d xi / dx < 0), y towards north
    J = np.nanmedian(R["wcs_jacobian_arcsec"][:, ib], axis=0)
    rs = float(cfg["rubin"].get("pixel_scale", 0.2))
    vs = float(cfg["euclid"]["pixel_scale"])
    if not (J[0, 0] < 0 and J[1, 1] > 0 and abs(abs(J[0, 0]) - rs) < 0.01 * rs and abs(J[0, 1]) < 0.01 * rs):
        raise RuntimeError(f"unexpected Rubin pixel frame {J.tolist()}: x west / y north at {rs}\" expected")
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    rows = t["d1_row"].to_numpy(np.int64)
    cols = ["rubin_subpixel_dx", "rubin_subpixel_dy", "euclid_subpixel_dx", "euclid_subpixel_dy", "psf_sigma_i",
            "psf_e1_i", "psf_e2_i"]
    st = data.Store(cfg.dataset_dir("d1"), cols, shared=True)
    m = st.meta.iloc[rows].reset_index(drop=True)
    vfwhm = float(cfg["euclid"].get("vis_psf_fwhm", 0.16))
    vsig_assumed = psf_sigma_arcsec_from_fwhm(vfwhm) / vs
    rf, riv, rmask = (st.take(k, rows)[..., ib] for k in ("rubin_flux", "rubin_ivar", "rubin_mask"))
    ef, eiv, emask = (st.take(k, rows)[..., vis] for k in ("euclid_flux", "euclid_ivar", "euclid_mask"))
    efill = st.take("euclid_fill", rows).astype(bool) if "euclid_fill" in st.names() else np.zeros(ef.shape, bool)
    nr, ne = rf.shape[1], ef.shape[1]
    items = []
    for i in np.flatnonzero(keep):
        mi = m.iloc[i]
        sig_c = float(mi["psf_sigma_i"]) / rs
        r_bad = rmask[i].astype(bool) | ~(riv[i] > 0) | ~np.isfinite(riv[i]) | ~np.isfinite(rf[i])
        v_bad = emask[i].astype(bool) | ~(eiv[i] > 0) | ~np.isfinite(eiv[i]) | ~np.isfinite(ef[i]) | efill[i]
        items.append(dict(
            i=int(i), seed=int(1000 + i), estimators=tuple(estimators),
            rubin=dict(img=np.nan_to_num(rf[i]).astype(np.float64), ivar=np.nan_to_num(riv[i]).astype(np.float64),
                       bad=r_bad, xy=((nr - 1) / 2 + float(mi["rubin_subpixel_dx"]), (nr - 1) / 2 + float(mi["rubin_subpixel_dy"])),
                       psf=R["kernel"][i, ib].astype(np.float64),
                       psf_gauss=shapes.gaussian_psf_image(sig_c, float(mi["psf_e1_i"]), float(mi["psf_e2_i"])),
                       psf_sigma_px=sig_c),
            vis=dict(img=np.nan_to_num(ef[i]).astype(np.float64), ivar=np.nan_to_num(eiv[i]).astype(np.float64),
                     bad=v_bad, xy=((ne - 1) / 2 + float(mi["euclid_subpixel_dx"]), (ne - 1) / 2 + float(mi["euclid_subpixel_dy"])),
                     psf=V["psf"][i].astype(np.float64), psf_gauss=shapes.gaussian_psf_image(vsig_assumed, 0.0, 0.0),
                     psf_sigma_px=vsig_assumed, upsample=int(vis_upsample))))
    w = int(workers or os.environ.get("SLURM_CPUS_PER_TASK") or 4)
    t0 = time.time()
    recs = _many(items, w)
    print(f"{len(recs)} galaxies x 2 stamps x {len(estimators)} estimators (+ controls) in {time.time() - t0:.0f} s "
          f"on {w} processes", flush=True)
    df = pd.DataFrame(recs).set_index("i").sort_index()
    base = t.iloc[df.index][["object_id", "d1_row", "snr_i", "resolution_i", "cell"]]
    df = pd.concat([base, df], axis=1)
    df["rubin_psf_sigma_cat_px"] = m["psf_sigma_i"].to_numpy(float)[df.index] / rs
    df["rubin_psf_e1_cat"] = m["psf_e1_i"].to_numpy(float)[df.index]
    df["rubin_psf_e2_cat"] = m["psf_e2_i"].to_numpy(float)[df.index]
    df["vis_psf_sigma_assumed_px"] = vsig_assumed
    df["vis_fwhm_mer"] = np.asarray(V["fwhm"], float)[df.index]
    df.to_csv(d / "bench_galaxies.csv", index=False)
    res = summarise(df, estimators)
    res.update(n_targets=int(len(t)), n_psf_ok=int(keep.sum()), rubin_frame_jacobian=J.tolist(), vis_psf_fwhm_assumed=vfwhm,
               vis_upsample=int(vis_upsample),
               convention="distortion e = (a^2 - b^2) / (a^2 + b^2), KSB / ngmix shears converted; pixel units")
    (d / "bench.json").write_text(json.dumps(res, indent=1, default=float))
    print_bench(res)
    print(f"-> {d / 'bench.json'}, {d / 'bench_galaxies.csv'}")
    return res


def print_bench(res):
    f = lambda v: "   -  " if v is None or not np.isfinite(v) else f"{v:+.3f}"  # noqa: E731
    print(f"\n===== estimators, VIS vs Rubin i, true PSFs ({res['n']} galaxies) =====")
    for est, r in res["estimators"].items():
        a = r["vis_vs_rubin"]
        print(f"  {est:8s} fail R/V {r['failure_rubin']:.3f}/{r['failure_vis']:.3f}  {r['ms_rubin']:.1f}/{r['ms_vis']:.1f} ms | "
              + " | ".join(f"{q}: n {a[q]['n']} R2 {f(a[q].get('R2'))} rmse {f(a[q].get('rmse'))} slope "
                           f"{f(a[q].get('slope_theil_sen'))} bias {f(a[q].get('bias'))}" for q in ("e1", "e2")))
        for b, v in r["by_snr_i"].items():
            print(f"      S/N {b:8s} " + " | ".join(f"{q}: n {v[q]['n']} R2 {f(v[q].get('R2'))} slope "
                                                    f"{f(v[q].get('slope_theil_sen'))}" for q in ("e1", "e2")))
    c = res.get("common")
    if c:
        print(f"\n===== the same {c['n']} galaxies for every estimator (bootstrap 95 % intervals) =====")
        ci = lambda v, k: (f"{v[k]:+.3f} [{v[k + '_ci'][0]:+.3f}, {v[k + '_ci'][1]:+.3f}]"  # noqa: E731
                           if k + "_ci" in v else f(v.get(k)))
        for est, r in c["estimators"].items():
            for tag in ("all", "snr_ge_50"):
                v = r[tag]
                print(f"  {est:8s} {tag:9s} " + " | ".join(f"{q}: n {v[q]['n']} R2 {ci(v[q], 'R2')} slope "
                                                          f"{ci(v[q], 'slope_theil_sen')}" for q in ("e1", "e2")))
    if "vis_upsampled_vs_native_regauss" in res:
        u = res["vis_upsampled_vs_native_regauss"]
        print(f"  VIS REGAUSS upsampled vs native (where native works; native failures "
              f"{res['vis_native_regauss_failure']:.3f}): " + " | ".join(
                  f"{q}: n {u[q]['n']} slope {f(u[q].get('slope_theil_sen'))} rmse {f(u[q].get('rmse'))}" for q in ("e1", "e2")))
    g = res["regauss_gaussian_psf_control"]
    print("\n===== REGAUSS, Gaussian PSF approximation =====")
    for k in ("rubin_true_vs_gauss", "vis_true_vs_gauss", "vis_vs_rubin_gauss"):
        print(f"  {k:22s} " + " | ".join(f"{q}: R2 {f(g[k][q].get('R2'))} slope {f(g[k][q].get('slope_theil_sen'))} "
                                       f"bias {f(g[k][q].get('bias'))}" for q in ("e1", "e2")))
    print(f"  |e| true / Gaussian PSF (median): Rubin {g['rubin_median_abs_e_true_over_gauss']:.3f}, VIS "
          f"{g['vis_median_abs_e_true_over_gauss']:.3f}; failures with the Gaussian: Rubin {g['failure_gauss_rubin']:.3f}, "
          f"VIS {g['failure_gauss_vis']:.3f}")
    fc = res["frame_check_raw_moments"]
    print("  frame check (raw moments, S/N >= 50): " + " | ".join(
        f"{q} slope {f(fc[q].get('slope_theil_sen'))}" for q in ("e1", "e2")))
    print("  PSFs: " + json.dumps(res["psf"], default=float))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="ML config ('-' for vis-psf)")
    ap.add_argument("step", choices=["select", "vis-psf", "bench", "export-eval"])
    ap.add_argument("--estimators", nargs="+", default=list(ESTIMATORS))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--max-n", type=int)
    ap.add_argument("--vis-upsample", type=int, default=2)
    ap.add_argument("--targets")
    ap.add_argument("--threads", type=int, default=16, help="vis-psf: concurrent stamp reads per tile")
    ap.add_argument("--cache", default="vis_psf_tiles")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--sets", nargs="+", default=["d2_val", "d1_test"], help="export-eval: <d1|d2>_<split> caches")
    ap.add_argument("--suffix", help="export-eval: targets_eval_<suffix>.csv")
    a = ap.parse_args()
    if a.step == "vis-psf":
        vis_psf(a.targets, a.out or "vis_psf.npz", a.cache, threads=a.threads)
        return
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config)
    if a.step == "select":
        select(cfg, a.n, a.split, a.seed, a.out)
    elif a.step == "export-eval":
        if not a.cache or a.cache == "vis_psf_tiles":
            raise SystemExit("export-eval needs --cache DIR (the ab_predict cache directory)")
        export_eval(cfg, a.cache, a.out, tuple(tuple(v.split("_", 1)) for v in a.sets), a.suffix)
    elif a.step == "bench":
        bench(cfg, a.out, tuple(a.estimators), a.workers, a.max_n, a.vis_upsample)


if __name__ == "__main__":
    main()
