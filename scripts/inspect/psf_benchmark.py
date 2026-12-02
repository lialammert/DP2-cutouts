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
# Usage: python scripts/inspect/psf_benchmark.py <ML config> select [--n 500] [--split test] [--seed 0] [--out DIR]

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


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("step", choices=["select"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = MLConfig.load(a.config)
    if a.step == "select":
        select(cfg, a.n, a.split, a.seed, a.out)


if __name__ == "__main__":
    main()
