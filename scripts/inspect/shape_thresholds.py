# shape_thresholds.py
# Anna Preto
# AstroDeep Project
# Shape metrics of the shape_compare models on cumulative S/N_i cuts (2026-12-02, Anna): for every threshold t, the
# galaxies with S/N_i >= t (same rows, draws, reference and point estimate as shape_compare.py: the mean of the first k
# draws' ellipticities against the observed VIS adaptive moments e1_vis / e2_vis): n, share of the sample, R^2, m, c,
# RMSE and the 68 % coverage per component. CPU only, reads the caches written by ab_predict / shape_compare.
# Usage: python scripts/inspect/shape_thresholds.py <ML config> --b DIR_B [--o DIR_ORACLE] [--n DIR_NORECON]
#        [--extra NAME=DIR:KEY ...] [--snr 10 20 50 70 80] [--k 16]

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import central_shapes as cs  # noqa: E402
import shape_compare as sc  # noqa: E402


def load_models(b, o, n, extra, dset, sp, k):
    pb = ac.cache_path(b, dset, sp)
    if not pb.exists():
        return None, None
    cb = dict(np.load(pb))
    rows = cb["rows"]
    models = {"B": sc.cache_draws(cb, "B", k)}
    srcs = [("Oracle", o, "B")] if o else []
    srcs += list(extra)
    for name, d, key in srcs:
        p = ac.cache_path(d, dset, sp)
        if p.exists():
            c = dict(np.load(p))
            if not np.array_equal(c["rows"], rows):
                raise RuntimeError(f"{dset} {sp}: {name}'s cache holds other galaxies than B's")
            models[name] = sc.cache_draws(c, key, k)
    if n and (Path(n) / f"norecon_{dset}_{sp}.npz").exists():
        cn = np.load(Path(n) / f"norecon_{dset}_{sp}.npz")
        if not np.array_equal(cn["rows"], rows):
            raise RuntimeError(f"{dset} {sp}: the NoRecon draws are on other galaxies than B's")
        models["NoRecon"] = sc.norecon_draws(cn["e"], k)
    return rows, models


def run(cfg, b, o=None, n=None, extra=(), snr=(10, 20, 50, 70, 80), k=16, out=None, sets=sc.SETS):
    allres = {}
    for dset, sp in sets:
        rows, models = load_models(b, o, n, extra, dset, sp, k)
        if rows is None:
            continue
        e1, e2, _, s = sc.reference(cfg, dset, rows)
        y = np.stack([e1, e2], 1)
        r = {}
        for t in snr:
            sel = s >= float(t)
            r[f">={t:g}"] = dict(n=int(sel.sum()), share=float(sel.mean()), models={
                m: dict({q: cs.metrics(np.nanmean(D[sel], axis=1)[:, j], y[sel, j]) for j, q in enumerate(("e1", "e2"))},
                        coverage=sc.coverage(D[sel], y[sel]))
                for m, (D, _) in models.items()})
        allres[f"{dset}_{sp}"] = r
    f = lambda v: "   -  " if v is None or not np.isfinite(v) else f"{v:+.3f}"  # noqa: E731
    for key, r in allres.items():
        print(f"\n===== {key}: S/N_i >= t (point estimate = mean of the draws' ellipticities) =====")
        for t, x in r.items():
            print(f"  S/N_i {t:6s} n {x['n']:5d} ({100 * x['share']:4.1f} %)")
            for m, v in x["models"].items():
                print(f"    {m:8s} " + " | ".join(
                    f"{q}: R2 {f(v[q].get('R2'))} m {f(v[q].get('m'))} c {f(v[q].get('c'))} RMSE {f(v[q].get('rmse'))}"
                    f" cov68 {f(v['coverage'][q].get('cov68'))}" for q in ("e1", "e2")))
    out = Path(out or b) / "shape_compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / "shape_thresholds.json").write_text(json.dumps(allres, indent=1, default=float))
    print(f"-> {out / 'shape_thresholds.json'}")
    return allres


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--b", required=True, help="ab_predict cache of B (adaptive moments of the draws)")
    ap.add_argument("--o", help="ab_predict cache of B-Oracle, same rows")
    ap.add_argument("--n", help="folder of NoRecon's draws (norecon_<set>_<split>.npz)")
    ap.add_argument("--extra", nargs="*", default=[], help="NAME=DIR:KEY, e.g. A=.../ab_eval_ABam:A")
    ap.add_argument("--snr", nargs="+", type=float, default=[10, 20, 50, 70, 80])
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, a.set)
    extra = [(e.split("=", 1)[0],) + tuple(e.split("=", 1)[1].rsplit(":", 1)) for e in a.extra]
    run(cfg, a.b, a.o, a.n, extra, a.snr, a.k, a.out)


if __name__ == "__main__":
    main()
