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
# Usage: python scripts/inspect/psf_benchmark.py <ML config> select [--n 500] [--split test] [--seed 0] [--out DIR]
#        python scripts/inspect/psf_benchmark.py - vis-psf --targets targets_psf.csv --out vis_psf.npz [--cache DIR]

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


def vis_psf(targets, out, cache, max_tile_deg=0.45, good_arcsec=1.0):
    # the VIS PSF stamp nearest to each galaxy: first in the tile of the nearest centre, then, for the galaxies still
    # farther than good_arcsec from a stamp, in every tile whose centre is within max_tile_deg (overlaps)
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

    def visit(j, gals):
        tile = names[j]
        rf = RemoteFits(f"{S3}/{idx[tile][0]}")
        st = rf.table()
        ns = int(rf.hdus[1].get("STMPSIZE", 21))
        sra, sdec, sfw = st["RA"], st["Dec"], st["FWHM"]
        for i in gals:
            dd = _sep_deg(t["ra"].iloc[i], t["dec"].iloc[i], sra, sdec) * 3600
            o = np.argsort(dd)
            k = o[0]
            if dd[k] >= res["dist_arcsec"][i]:
                continue
            x0, y0 = int(round(st["x_center"][k])) - 1 - ns // 2, int(round(st["y_center"][k])) - 1 - ns // 2
            stamp = rf.stamp(x0, y0, ns)                  # x_center / y_center are 1-based
            if stamp is None or not np.isfinite(stamp).all() or stamp.sum() <= 0:
                continue
            used.add(tile)
            res["psf"][i] = (stamp / stamp.sum()).astype(np.float32)
            res["dist_arcsec"][i], res["fwhm"][i] = dd[k], sfw[k]
            if len(o) > 1:
                res["dist2_arcsec"][i], res["fwhm2"][i] = dd[o[1]], sfw[o[1]]
            res["stamp_ra"][i], res["stamp_dec"][i] = sra[k], sdec[k]
            res["tile"][i], res["tile_dist_deg"][i], res["ok"][i] = int(tile), seps[i, j], True
        print(f"tile {tile}: {len(gals)} galaxies, {len(sra)} stamps", flush=True)

    first = np.argmin(seps, axis=1)
    for j in np.unique(first):
        visit(int(j), list(np.flatnonzero(first == j)))
    far = np.flatnonzero(res["dist_arcsec"] > good_arcsec)
    print(f"{len(far)} galaxies farther than {good_arcsec}\" from a stamp of their nearest tile: other tiles", flush=True)
    for j in sorted({int(k) for i in far for k in np.flatnonzero(seps[i] <= max_tile_deg)} - set(first[far].tolist())):
        gals = [int(i) for i in far if seps[i, j] <= max_tile_deg]
        if gals:
            visit(j, gals)
    res["dist_arcsec"][~res["ok"]] = np.nan
    np.savez_compressed(out, object_id=t["object_id"].to_numpy(np.int64), d1_row=t["d1_row"].to_numpy(np.int64),
                        **res, meta=json.dumps(dict(source="Euclid Q1 MER CATALOG-PSF-VIS (IRSA S3, ranged reads)",
                                                    pixel_arcsec=0.1, frame="tile: x west, y north", stamp=21)))
    ok = res["ok"]
    d = res["dist_arcsec"]
    print(f"{int(ok.sum())}/{n} VIS PSFs from {len(used)} tiles -> {out}; nearest stamp median "
          f"{np.nanmedian(d):.2f} arcsec, > {good_arcsec} arcsec: {int(np.sum(d > good_arcsec))}, max "
          f"{np.nanmax(d):.1f}; FWHM median {np.nanmedian(res['fwhm']):.3f} arcsec "
          f"[{np.nanpercentile(res['fwhm'], 5):.3f}, {np.nanpercentile(res['fwhm'], 95):.3f}]", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="ML config ('-' for vis-psf)")
    ap.add_argument("step", choices=["select", "vis-psf"])
    ap.add_argument("--targets")
    ap.add_argument("--cache", default="vis_psf_tiles")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.step == "vis-psf":
        vis_psf(a.targets, a.out or "vis_psf.npz", a.cache)
        return
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config)
    if a.step == "select":
        select(cfg, a.n, a.split, a.seed, a.out)


if __name__ == "__main__":
    main()
