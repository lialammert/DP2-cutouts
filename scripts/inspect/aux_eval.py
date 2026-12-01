# aux_eval.py
# Anna Preto
# AstroDeep Project
# The auxiliary branches of B2 / B3 apart from their CFM draws (2026-12-01, Anna). On the rows of a variant's
# ab_predict cache (D2 val, D1 test: the same galaxies as B's), one forward pass of the variant's student embedding
# and auxiliary head (removed at inference in the deblender itself):
#   latent   R^2 (variance-weighted, mean per dimension) of the auxiliary latent and of the CFM mean latent (the
#            cache's draws) against the teacher mean, in B's standardised space: does the branch's gain reach the CFM?
#   shapes   B2: the auxiliary latent decoded by K1 (VIS), REGAUSS against Euclid; B3: the auxiliary ellipticity
#            (MLP1: VIS adaptive-moment convention) against Euclid REGAUSS and against its own training targets
#            (e1_vis, e2_vis); the CFM draws' VIS shapes (cache) on the same galaxies for comparison
# Outputs <out>/aux_eval_<stage>.json and a printed summary. GPU: one forward pass (+ K1 decoding for B2).
# Usage: python scripts/inspect/aux_eval.py <ML config> --stage b2|b3 --cache DIR [--out DIR]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402
import central_shapes as cs  # noqa: E402

T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def latent_r2(Y, P):
    ok = np.all(np.isfinite(P), 1) & np.all(np.isfinite(Y), 1)
    Y, P = Y[ok], P[ok]
    sse, sst = ((Y - P) ** 2).sum(0), ((Y - Y.mean(0)) ** 2).sum(0)
    with np.errstate(all="ignore"):
        per = 1 - sse / sst
    return dict(variance_weighted=float(1 - sse.sum() / sst.sum()), mean_per_dim=float(np.nanmean(per)), n=int(ok.sum()))


def run(cfg, stage, cache, out=None, chunk=64):
    import audit_frugal as af
    from keras import ops

    from dp2_cutouts.deblend import data, evaluate, train
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    from dp2_cutouts.deblend.models import AuxHead, ShapeHead
    rd = train.run_dir(cfg, stage)
    s = json.loads((rd / "run.json").read_text())["settings"]
    d = int(cfg["deblend"]["latent_dim"])
    stu = train.load_student(cfg, "B", rd, d, s)
    stats = json.loads((rd / "latent_stats.json").read_text())
    mean, std = np.asarray(stats["mean"]), np.asarray(stats["std"])
    n_r, b_r, _ = train.sizes(cfg)
    nc = data.n_cond(cfg)
    aux = AuxHead(d, name="aux_head")
    h0 = stu(ops.zeros((1, n_r, n_r, b_r)), cond=train._c0(cfg))
    aux(h0)
    aux.load_weights(str(rd / "aux_best.weights.h5"))
    head = None
    if stage == "b3":
        head = ShapeHead(d + nc, name="shape_head")
        head(ops.zeros((1, d)), cond=ops.zeros((1, nc)) if nc else None)
        head.load_weights(str(rd / "shape_head_best.weights.h5"))
    camp = evaluate.Campaign(cfg, students=False)
    _, k1d = camp.parts["k1"]
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / float(cfg["euclid"]["pixel_scale"])
    res = dict(stage=stage, run=str(rd))
    for dset, sp in (("d2", "val"), ("d1", "test")):
        c = af.load(cache, dset, sp, ("rows", "z_B", "z_teacher_mu", "vis_raw", "vis_w_target", "pos_t_e",
                                       "cal_vis_B_e1_rg", "cal_vis_B_e2_rg"))
        if c is None:
            res[f"{dset}_{sp}"] = dict(missing="cache")
            continue
        rows = c["rows"]
        cls = data.D2Batches if dset == "d2" else data.D1Batches
        cols = list(dict.fromkeys(list(data.train_columns(cfg, dset)) + list(data.psf_columns(cfg))))
        ds = cls(cfg, sp, chunk, False, indices=rows, meta_columns=cols + list(data.SHAPE_COLUMNS),
                 shape_targets=True)
        p_in, p_psf = ("x_in", "x_psf") if dset == "d2" else ("r_in", "r_psf")
        Z, E, T = [], [], []
        for bi in range(len(ds)):
            x, _ = ds[bi]
            cond = x.get(p_psf)
            hz = aux(stu(x[p_in], cond=cond))
            z = np.asarray(ops.convert_to_numpy(hz)) * std + mean
            Z.append(z)
            T.append(np.asarray(x["e_shape"]))
            if head is not None:
                E.append(np.asarray(ops.convert_to_numpy(head(z.astype(np.float32), cond=cond))))
        Z, T = np.concatenate(Z), np.concatenate(T)
        mu = c["z_teacher_mu"].astype(np.float64)
        zb = c["z_B"].astype(np.float64).mean(1)
        r = dict(n=int(len(rows)),
                 latent=dict(aux=latent_r2((mu - mean) / std, (Z - mean) / std),
                             cfm_mean=latent_r2((mu - mean) / std, (zb - mean) / std)))
        # Euclid reference
        sh = ac.shapes_at_many([(c["vis_raw"][i].astype(np.float64), c["vis_w_target"][i] > 0, c["pos_t_e"][i], vpsf)
                                for i in range(len(rows))])
        eu = np.array([[v["e1_rg"] if v["e1_rg"] is not None else np.nan,
                        v["e2_rg"] if v["e2_rg"] is not None else np.nan] for v in sh], float)
        eu[~(np.hypot(eu[:, 0], eu[:, 1]) < 1)] = np.nan
        cal = [np.where(np.abs(c[f"cal_vis_B_{q}"]) < 1, c[f"cal_vis_B_{q}"], np.nan) for q in ("e1_rg", "e2_rg")]
        with np.errstate(all="ignore"):
            cfm_e = np.stack([np.nanmean(cal[0], 1), np.nanmean(cal[1], 1)], 1)
        r["shapes_vs_euclid"] = {"CFM draws (VIS)": {q: cs.metrics(cfm_e[:, j], eu[:, j]) for j, q in enumerate(("e1", "e2"))}}
        if stage == "b2":
            imgs = np.concatenate([np.asarray(camp.decode(k1d, Z[s_:s_ + 128].astype(np.float32), camp.se))[..., 0]
                                   for s_ in range(0, len(Z), 128)])
            one = np.ones(imgs.shape[1:], bool)
            sa = ac.shapes_at_many([(imgs[i].astype(np.float64), one, c["pos_t_e"][i], vpsf) for i in range(len(rows))])
            ea = np.array([[v["e1_rg"] if v["e1_rg"] is not None else np.nan,
                            v["e2_rg"] if v["e2_rg"] is not None else np.nan] for v in sa], float)
            r["shapes_vs_euclid"]["aux latent decoded by K1 (VIS)"] = {q: cs.metrics(ea[:, j], eu[:, j])
                                                                       for j, q in enumerate(("e1", "e2"))}
        else:
            E = np.concatenate(E)
            r["shapes_vs_euclid"]["aux MLP1 ellipticity"] = {q: cs.metrics(E[:, j], eu[:, j]) for j, q in enumerate(("e1", "e2"))}
            r["aux_vs_own_targets"] = {q: cs.metrics(E[:, j], T[:, j]) for j, q in enumerate(("e1", "e2"))}
        res[f"{dset}_{sp}"] = r
        note(f"{stage} {dset} {sp}: done")
    outd = Path(out or Path(cache))
    outd.mkdir(parents=True, exist_ok=True)
    (outd / f"aux_eval_{stage}.json").write_text(json.dumps(res, indent=1, default=float))
    for k, r in res.items():
        if not isinstance(r, dict) or "latent" not in r:
            continue
        la = r["latent"]
        print(f"\n{stage} {k} (n {r['n']}): latent R2 vs teacher: aux {la['aux']['variance_weighted']:+.3f} "
              f"(per dim {la['aux']['mean_per_dim']:+.3f}), CFM mean {la['cfm_mean']['variance_weighted']:+.3f} "
              f"(per dim {la['cfm_mean']['mean_per_dim']:+.3f})")
        for m, v in r["shapes_vs_euclid"].items():
            a, b = v["e1"], v["e2"]
            print(f"  {m:32s} R2 {a.get('R2', np.nan):+.3f}/{b.get('R2', np.nan):+.3f} rho2 {a.get('rho2', np.nan):.3f}/"
                  f"{b.get('rho2', np.nan):.3f} m {a.get('m', np.nan):+.3f}/{b.get('m', np.nan):+.3f}")
        if "aux_vs_own_targets" in r:
            a, b = r["aux_vs_own_targets"]["e1"], r["aux_vs_own_targets"]["e2"]
            print(f"  {'aux vs its VIS-moment targets':32s} R2 {a.get('R2', np.nan):+.3f}/{b.get('R2', np.nan):+.3f}")
    note(f"written to {outd / f'aux_eval_{stage}.json'}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stage", required=True, choices=["b2", "b3"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.stage, a.cache, a.out)


if __name__ == "__main__":
    main()
