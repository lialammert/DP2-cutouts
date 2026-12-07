# ab_predict.py
# Anna Preto
# AstroDeep Project
# The one GPU pass of the A / B evaluation plan (2026-11-30): for a few hundred examples, every model output that
# ab_eval.py and unrecognized_blends.py need, computed once and cached (no evaluation re-runs the students):
#   D2 (unrecognized blends: 2 Euclid objects, 1 Rubin object, the partner position known from the catalogue; the
#   campaign's D2 selection and target choice; --d2-splits, val for the choices, test for the results) and D1
#   (isolated galaxies, the controls; --d1-split);
#   per example: the Rubin input (the 6 bands and their likelihood weights), the raw VIS stamp (unmasked), its inverse
#   variance and the neighbour map (euclid_fill), the target's VIS weight; the K1 posterior of the VIS target (the
#   teacher, privileged information), K draws of the latents of A and B from the Rubin input alone; decoded by K2
#   (Rubin, 6 bands): teacher, mean and standard deviation of A and of B, 2 single draws each; decoded by K1's frozen
#   VIS decoder: teacher, mean and standard deviation of A and of B; the shapes (REGAUSS, Gaussian PSF) of
#   --k-cal single draws of A and B, Rubin i and VIS, at the target position (calibration of the predicted shape
#   distributions); positions of the target and of the partner in both stamps (ab_common.positions_d2).
# B' (2026-12-03: deblend.B.teacher_input = scene): the D2 teacher is K1 (K1' through deblend.runs.k1) on the whole VIS
# blend (hrdata scene, B''s training target), not on the masked central; the VIS target and its weights unchanged.
# Writes <deblend>/diagnostics/ab_eval/cache_<d1|d2>_<split>.npz. --count: the numbers available, no model run.
# Usage: python scripts/inspect/ab_predict.py <ML config> [--n-d2 300] [--n-d1 300] [--k 32] [--count]

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()
META_D2 = ("object_id", "euclid_object_id", "rubin_object_id", "group_id", "tract", "patch", "snr_i", "snr_vis", "sb_rubin",
           "euclid_vis_mag", "partner_vis_mag", "partner_sep_arcsec", "partner_euclid_object_id", "n_rubin_in_group",
           "rc_offset_x_px", "rc_offset_y_px", "rubin_subpixel_dx", "rubin_subpixel_dy", "euclid_subpixel_dx",
           "euclid_subpixel_dy", "ix_tract", "iy_tract", "x_tract", "y_tract", "euclid_ra", "euclid_dec",
           "psf_sigma_i", "psf_e1_i", "psf_e2_i", "resolution_i")
META_D1 = ("object_id", "euclid_object_id", "tract", "patch", "snr_i", "snr_vis_aper", "euclid_vis_mag", "rubin_subpixel_dx",
           "rubin_subpixel_dy", "euclid_subpixel_dx", "euclid_subpixel_dy", "astrometric_west_arcsec",
           "astrometric_north_arcsec", "x_tract", "y_tract", "psf_sigma_i", "psf_e1_i", "psf_e2_i", "resolution_i")


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def columns(cfg, dset):
    # only the metadata columns used (the whole D1 metadata, 1.5 M rows, does not fit a login node's memory)
    from dp2_cutouts.deblend import data
    from dp2_cutouts.deblend import geometry
    base = list(data.train_columns(cfg, dset)) + list(data.psf_columns(cfg)) + list(data.OFFSET_COLUMNS[dset]) + \
        list(geometry.D2_COLUMNS if dset == "d2" else geometry.D1_COLUMNS) + list(data.SHAPE_COLUMNS)
    extra = META_D2 + ("partner_kept", "partner_dx_px", "partner_dy_px") if dset == "d2" else META_D1
    return list(dict.fromkeys(base + list(extra)))


def d2_candidates(cfg, split):
    # the campaign's D2 targets of the split that are unrecognized blends with a located partner
    from dp2_cutouts.deblend import data
    ds = data.D2Batches(cfg, split, 1, False, meta_columns=columns(cfg, "d2"))
    meta = ds.st.meta
    rows = np.asarray(ds.rows_all, int)
    m = meta.iloc[rows]
    ok = np.ones(len(rows), bool)
    info = dict(selected=int(len(rows)))
    if "n_rubin_in_group" in m:
        ok &= m["n_rubin_in_group"].to_numpy(int) == 1
    info["one_rubin_object"] = int(ok.sum())
    if "partner_euclid_object_id" in m:
        ok &= m["partner_euclid_object_id"].to_numpy(np.int64) != -1      # -1: no single partner (ids < 0)
    info["single_partner"] = int(ok.sum())
    part = partner_table(meta, m)
    exact = np.isfinite(part["euclid_ra"].to_numpy(float))
    approx = m["partner_kept"].to_numpy(bool) if "partner_kept" in m else np.zeros(len(m), bool)
    ok &= exact | approx
    info["partner_located"] = int(ok.sum())
    info["partner_exact"] = int((ok & exact).sum())
    return rows[ok], info, ds


def partner_table(meta, m):
    import pandas as pd
    if "partner_euclid_object_id" not in m or "euclid_ra" not in meta:
        return pd.DataFrame(dict(euclid_ra=np.full(len(m), np.nan), euclid_dec=np.full(len(m), np.nan)))
    pos = meta.drop_duplicates("euclid_object_id").set_index("euclid_object_id")[["euclid_ra", "euclid_dec"]]
    return pos.reindex(m["partner_euclid_object_id"].to_numpy(np.int64)).reset_index(drop=True)


def run(cfg, n_d2=300, n_d1=300, d2_splits=("val", "test"), d1_split="test", k=32, k_cal=16, chunk=16, seed=0,
        out=None, count=False, allow_unfinished=(), students=("A", "B"), rows_from=None):
    import pandas as pd

    from dp2_cutouts.deblend import data
    d = ac.cache_dir(cfg, out)
    rng = np.random.default_rng(seed)
    plan = {}
    for sp in d2_splits:
        rows, info, ds = d2_candidates(cfg, sp)
        note(f"D2 {sp}: {info}")
        plan[("d2", sp)] = (np.sort(rng.choice(rows, size=min(int(n_d2), len(rows)), replace=False)), ds)
        if rows_from and ac.cache_path(rows_from, "d2", sp).exists():
            # the exact galaxies of an existing cache (2026-12-01: B2 / B3 on B's galaxies)
            plan[("d2", sp)] = (np.load(ac.cache_path(rows_from, "d2", sp))["rows"], ds)
    if n_d1:
        ds1 = data.D1Batches(cfg, d1_split, 1, False, meta_columns=columns(cfg, "d1"))
        r1 = np.asarray(ds1.rows_all, int)
        note(f"D1 {d1_split}: {len(r1)} isolated galaxies")
        plan[("d1", d1_split)] = (np.sort(rng.choice(r1, size=min(int(n_d1), len(r1)), replace=False)), ds1)
        if rows_from and ac.cache_path(rows_from, "d1", d1_split).exists():
            plan[("d1", d1_split)] = (np.load(ac.cache_path(rows_from, "d1", d1_split))["rows"], ds1)
    if count:
        return {f"{a}_{b}": int(len(v[0])) for (a, b), v in plan.items()}
    from keras import ops

    from dp2_cutouts.deblend import evaluate
    # no student (2026-12-07, holdout of dbl5_dvg_base: the new model alone, evaluated by psf_eval / dvg_eval): the
    # cache holds the galaxies, the observations and the teacher only, A and B are not loaded
    camp = evaluate.Campaign(cfg, students=bool(students), allow_unfinished=tuple(allow_unfinished))
    need = [s for s in ("k1", "k2") + tuple(students) if s in camp.missing]
    if need:
        raise RuntimeError(f"stages not trained: {need} (K2 unfinished: --allow-unfinished k2, previews only)")
    k1e, k1d = camp.parts["k1"]
    k2d = camp.parts["k2"]
    vs = float(cfg["euclid"]["pixel_scale"])
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    vis_psf_px = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / vs
    n_r, b_r, n_e = int(cfg["rubin"]["stamp_px"]), len(cfg["rubin"]["bands"]), int(cfg["euclid"]["stamp_px"])
    # B-Oracle standing for B (deblend.runs.B overridden, 2026-12-01): its samples take the true geometry
    geo = any(getattr(camp.samplers.get(r), "needs_geometry", False) for r in students)
    scene = str((cfg["deblend"].get("B") or {}).get("teacher_input", "central")) == "scene"
    if scene:
        note("teacher on D2 = K1 on the whole VIS blend (deblend.B.teacher_input scene: B')")
    res = {}
    for (dset, sp), (rows, ds_all) in plan.items():
        if not len(rows):
            continue
        st = ds_all.st
        meta = st.meta
        cls = data.D2Batches if dset == "d2" else data.D1Batches
        ds = cls(cfg, sp, int(chunk), False, indices=rows, meta_columns=columns(cfg, dset), geometry=geo,
                 **(dict(hr=True) if scene and dset == "d2" else {}))
        p_in, p_flux, p_w, p_psf = ("x_in", "x_flux", "x_w", "x_psf") if dset == "d2" else \
            ("r_in", "r_flux", "r_w", "r_psf")
        acc = {}

        def put(key, v):
            acc.setdefault(key, []).append(np.asarray(v))
        sig_all = None
        for bi in range(len(ds)):
            x, _ = ds[bi]
            br = np.asarray(ds.rows(bi), int)
            m = meta.iloc[br].reset_index(drop=True)
            cond = x.get(p_psf)
            # D2: the decoded Rubin images moved into the frame of the input (ab_common.to_rc_frame)
            if dset == "d2" and "rc_offset_x_px" in m:
                rcx, rcy = m["rc_offset_x_px"].to_numpy(float), m["rc_offset_y_px"].to_numpy(float)
                rc = lambda a, axes=(-3, -2): ac.to_rc_frame(np.asarray(a), rcx, rcy, axes)  # noqa: E731
            else:
                rc = lambda a, axes=(-3, -2): np.asarray(a)  # noqa: E731
            # positions of the target (and partner) in both stamps, from the catalogues
            if dset == "d2":
                part = partner_table(meta, m)
                put("meta_partner_ra", part["euclid_ra"].to_numpy(float))
                put("meta_partner_dec", part["euclid_dec"].to_numpy(float))
                pos = ac.positions_d2(m, part, n_r, n_e, vs)
                for kk_, vv in (("pos_t_r", pos["t_r"]), ("pos_p_r", pos["p_r"]), ("pos_t_e", pos["t_e"]),
                                ("pos_p_e", pos["p_e"]), ("sep_arcsec", pos["sep_arcsec"]), ("angle", pos["angle"]),
                                ("partner_exact", pos["exact"])):
                    put(kk_, vv)
                t_r, t_e = pos["t_r"], pos["t_e"]
            else:
                cr, ce = (n_r - 1) / 2.0, (n_e - 1) / 2.0
                g = lambda kk_: m[kk_].to_numpy(float) if kk_ in m else np.zeros(len(m))  # noqa: E731
                t_r = np.stack([cr + g("rubin_subpixel_dx"), cr + g("rubin_subpixel_dy")], 1)
                t_e = np.stack([ce + (g("euclid_subpixel_dx") if "euclid_subpixel_dx" in m else -0.5),
                                ce + (g("euclid_subpixel_dy") if "euclid_subpixel_dy" in m else -0.5)], 1)
                put("pos_t_r", t_r)
                put("pos_t_e", t_e)
            sig = m["psf_sigma_i"].to_numpy(float) / ac.RS if "psf_sigma_i" in m else np.full(len(m), 3.5)
            pe1 = m["psf_e1_i"].to_numpy(float) if "psf_e1_i" in m else np.zeros(len(m))
            pe2 = m["psf_e2_i"].to_numpy(float) if "psf_e2_i" in m else np.zeros(len(m))
            # teacher: K1 posterior of the VIS target, decoded by K2 (Rubin) and K1 (VIS)
            mu, lv = camp.post(k1e, x["e_in"])
            put("z_teacher_mu", mu)
            put("z_teacher_lv", lv)
            put("rubin_teacher", rc(camp.decode(k2d, mu, camp.sr, cond)))
            put("vis_teacher", camp.decode(k1d, mu, camp.se)[..., 0])
            # students: K draws from the Rubin input alone; the shapes of k_cal single draws measured here, batch by
            # batch (keeping the draw images for the whole sample did not fit the job's memory at 3 000 galaxies)
            for run in students:
                gk = dict(geo=x["geo"]) if getattr(camp.samplers[run], "needs_geometry", False) else {}
                z, imgs = camp.samplers[run](x[p_in], int(k), cond=cond, **gk)
                z = np.asarray(z)
                imgs = rc(imgs)
                put(f"z_{run}", z)
                put(f"rubin_{run}_mean", imgs.mean(1))
                put(f"rubin_{run}_std", imgs.std(1).astype(np.float16))
                put(f"rubin_{run}_draws", imgs[:, :2].astype(np.float16))
                B, K, dd = z.shape
                v = camp.decode(k1d, z.reshape(B * K, dd), camp.se)[..., 0].reshape(B, K, n_e, n_e)
                put(f"vis_{run}_mean", v.mean(1))
                put(f"vis_{run}_std", v.std(1).astype(np.float16))
                Kc = min(int(k_cal), K)
                ones_r, ones_e = np.ones(imgs.shape[2:4], bool), np.ones((n_e, n_e), bool)
                items_r = [(imgs[i, j, ..., ac.IB], ones_r, t_r[i], float(sig[i]), float(pe1[i]), float(pe2[i]))
                           for i in range(B) for j in range(Kc)]
                items_e = [(v[i, j], ones_e, t_e[i], float(vis_psf_px)) for i in range(B) for j in range(Kc)]
                for side, items in (("rubin", items_r), ("vis", items_e)):
                    sh = ac.shapes_at_many(items)
                    # e1, e2: adaptive moments (2026-12-01: the convention of e1_vis / e2_vis, NoRecon's target)
                    for q in ("e1_rg", "e2_rg", "sigma", "e1", "e2"):
                        put(f"cal_{side}_{run}_{q}", np.array([s_[q] for s_ in sh], float).reshape(B, Kc))
                del imgs, v
            put("rubin_obs", x[p_flux])
            put("rubin_w", x[p_w])
            # D2: the VIS stamp before masking (euclid_flux is the masked E_c: the partner replaced by sky)
            raw = "euclid_flux_unmasked" if dset == "d2" and "euclid_flux_unmasked" in st.names() else "euclid_flux"
            put("vis_raw", st.take(raw, br)[..., vis])
            put("vis_ivar", st.take("euclid_ivar", br)[..., vis])
            put("vis_fill", st.take("euclid_fill", br) if "euclid_fill" in st.names()
                else np.zeros((len(br), n_e, n_e), bool))
            put("vis_w_target", x["e_w"][..., 0])
            put("rows", br)
            if "geo" in x:
                put("geo", x["geo"])
            for c_ in (META_D2 if dset == "d2" else META_D1) + ("e1_vis", "e2_vis", "hsm_vis_ok"):
                if c_ in m:
                    vv = m[c_].to_numpy()
                    put(f"meta_{c_}", vv.astype(str) if vv.dtype == object else
                        (vv.astype(np.int64) if vv.dtype.kind in "iu" else vv.astype(float)))
            note(f"{dset} {sp}: batch {bi + 1}/{len(ds)}")
        c = {}
        for kk in list(acc):                     # concatenated key by key, the parts freed as it goes
            c[kk] = np.concatenate(acc.pop(kk))
        _ = sig_all
        for kk in list(c):                      # float16 for the spreads and single draws only (not the residuals)
            if kk.endswith(("_std", "_draws")):
                c[kk] = c[kk].astype(np.float16)
        c.update(k=np.int64(k), k_cal=np.int64(k_cal), vis_psf_px=np.float64(vis_psf_px), vs=np.float64(vs),
                 unfinished=np.array(camp.unfinished, dtype=str))
        p = ac.cache_path(d, dset, sp)
        np.savez_compressed(p, **c)
        res[f"{dset}_{sp}"] = dict(n=int(len(c["rows"])), path=str(p))
        note(f"{dset} {sp}: {len(c['rows'])} examples cached in {p}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n-d2", type=int, default=300)
    ap.add_argument("--n-d1", type=int, default=300)
    ap.add_argument("--d2-splits", nargs="+", default=["val", "test"])
    ap.add_argument("--d1-split", default="test")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--k-cal", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--out")
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--allow-unfinished", nargs="*", default=[])
    ap.add_argument("--students", nargs="+", default=["A", "B"],
                    help="students to sample (2026-11-30: B alone for B2; none: no student, 2026-12-07)")
    ap.add_argument("--set", action="append", default=[], help="config override key=value (e.g. deblend.runs.B=dbl3_b2)")
    ap.add_argument("--rows-from", help="cache directory whose galaxies are reused exactly (same splits)")
    a = ap.parse_args()
    r = run(MLConfig.load(a.config, a.set), a.n_d2, a.n_d1, tuple(a.d2_splits), a.d1_split, a.k, a.k_cal, a.chunk, 0, a.out,
            a.count, a.allow_unfinished, tuple(s for s in a.students if s != "none"), a.rows_from)
    print(r)


if __name__ == "__main__":
    main()
