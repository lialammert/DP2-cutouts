# geometry.py
# Anna Preto
# AstroDeep Project
# Blend geometry measured in Euclid, for B-Oracle (2026-12-01, Anna): p(z_c, g | X) = p(g | X) p(z_c | X, g); before
# learning p(g | X), the CFM is given the true g, to measure what knowing it is worth (an oracle: Euclid information
# at inference, not a Rubin-only model).
#
# Per example, 7 raw values (GEO_NAMES), positions in Rubin pixels of the input stamp relative to its exact centre
# ((n - 1) / 2; x = column, y = row, the frame of the images and of data.offset_features):
#   xc, yc      the central (target): D2 rubin_subpixel - rc_offset (Rubin-centred input, d2_centering rubin),
#               D1 rubin_subpixel;
#   xp, yp      the companion: the central + its sky offset from the target (catalogue RA / Dec, west -> +x,
#               north -> +y, as ab_common.positions_d2) / 0.2";
#   log_fr      log10 of the VIS flux ratio companion / central (catalogue VIS magnitudes);
#   log_size    log10 of the companion's catalogue semi-major axis convolved with the VIS PSF (VIS pixels, the ellipse
#               of the D2 overlap test, dataset2.euclid_ellipses);
#   present     1 where the companion is known (a group of two Euclid objects with its catalogue entry), else 0.
# D1 (isolated galaxies): the central's position, present = 0, the companion's values 0.
# The companion of a D2 target is often not a D2 target itself (its position is then not in the D2 metadata) and its
# size is never there: build_partner_table writes them once from the copaings Euclid catalogue of each patch
# (<D2>/partner_geometry.parquet, keyed by group_id + euclid_object_id).
# D4: positions are displacements about the exact centre (odd stamps), turned with the images (data.offset_features);
# the scalars are invariant.

import numpy as np

GEO_NAMES = ("xc", "yc", "xp", "yp", "log_fr", "log_size", "present")
N_GEO = len(GEO_NAMES)
PARTNER_FILE = "partner_geometry.parquet"
D2_COLUMNS = ("group_id", "euclid_object_id", "euclid_ra", "euclid_dec", "euclid_vis_mag", "partner_vis_mag",
              "rubin_subpixel_dx", "rubin_subpixel_dy", "rc_offset_x_px", "rc_offset_y_px")
D1_COLUMNS = ("rubin_subpixel_dx", "rubin_subpixel_dy")


def partner_path(cfg):
    return cfg.dataset_dir("d2") / PARTNER_FILE


def load_partner_table(cfg):
    import pandas as pd
    p = partner_path(cfg)
    if not p.exists():
        raise RuntimeError(f"no {p}: build it first (python scripts/build/partner_geometry.py <ML config>)")
    return pd.read_parquet(p)


def raw_d2(meta, partner, centering="rubin"):
    # (N, 7) float32 for the rows of meta; partner: the partner table (any row order).
    from ..pairs.common import RUBIN_SCALE, sky_offset_arcsec
    n = len(meta)
    g = lambda k: meta[k].to_numpy(float) if k in meta else np.zeros(n)  # noqa: E731
    xc, yc = g("rubin_subpixel_dx"), g("rubin_subpixel_dy")
    if centering == "rubin":
        xc, yc = xc - g("rc_offset_x_px"), yc - g("rc_offset_y_px")
    key = partner.set_index(["group_id", "euclid_object_id"])
    p = key.reindex(list(zip(meta["group_id"].astype(str), meta["euclid_object_id"].astype(np.int64))))
    w, nn = sky_offset_arcsec(g("euclid_ra"), g("euclid_dec"), p["partner_ra"].to_numpy(float),
                              p["partner_dec"].to_numpy(float))
    xp, yp = xc + np.asarray(w) / RUBIN_SCALE, yc + np.asarray(nn) / RUBIN_SCALE
    fr = -0.4 * (g("partner_vis_mag") - g("euclid_vis_mag"))
    with np.errstate(divide="ignore", invalid="ignore"):
        size = np.log10(p["partner_a_e"].to_numpy(float))
    present = np.isfinite(xp) & np.isfinite(yp) & np.isfinite(fr) & np.isfinite(size)
    out = np.stack([xc, yc, xp, yp, fr, size, present.astype(float)], 1)
    out[:, 2:6] = np.where(present[:, None], out[:, 2:6], 0.0)
    out[:, :2] = np.nan_to_num(out[:, :2])
    return out.astype(np.float32)


def raw_d1(meta):
    n = len(meta)
    g = lambda k: meta[k].to_numpy(float) if k in meta else np.zeros(n)  # noqa: E731
    out = np.zeros((n, N_GEO), np.float32)
    out[:, 0], out[:, 1] = np.nan_to_num(g("rubin_subpixel_dx")), np.nan_to_num(g("rubin_subpixel_dy"))
    return out


def augment(raw, ks, flips):
    # the two positions turned with the images (displacements about the centre); scalars unchanged
    from .data import offset_features
    out = np.array(raw, np.float32, copy=True)
    out[:, 0:2] = offset_features(raw[:, 0:2], ks, flips)
    out[:, 2:4] = offset_features(raw[:, 2:4], ks, flips)
    return out


def stats(raw_d2_train, raw_d1_train):
    # Standardisation from the training rows only. Positions: one isotropic scale (the RMS of every central and
    # companion coordinate), no centring, so that a D4 element stays a rotation / reflection of the standardised
    # values; log_fr, log_size: mean and std over the present companions.
    r2, r1 = np.asarray(raw_d2_train, float), np.asarray(raw_d1_train, float)
    pres = r2[:, 6] > 0
    pos = np.concatenate([r2[:, 0:2].ravel(), r1[:, 0:2].ravel(), r2[pres, 2:4].ravel()])
    sc = float(np.sqrt(np.mean(pos ** 2))) if len(pos) else 1.0
    m = [float(np.mean(r2[pres, j])) if pres.any() else 0.0 for j in (4, 5)]
    s = [float(np.std(r2[pres, j])) if pres.sum() > 1 else 1.0 for j in (4, 5)]
    return dict(pos_scale=max(sc, 1e-3), mean=m, std=[max(v, 1e-3) for v in s], n_d2=int(len(r2)),
                n_d2_present=int(pres.sum()), n_d1=int(len(r1)), names=list(GEO_NAMES))


def feature_centres(n, levels):
    # Centres (input pixels, relative to the stamp centre) of the outputs of `levels` 3x3 stride-2 'same' convolutions
    # on an n-pixel side (the ConvBlocks of FlatEmbedder): output j of a level on n pixels reads the inputs centred
    # at 2 j - pad_before + 1, pad_before = max((ceil(n / 2) - 1) 2 + 3 - n, 0) // 2.
    # Returns (centres (m,), m). The positions are affine in the index: off + step j.
    n0, off, step = int(n), 0.0, 1.0
    for _ in range(int(levels)):
        out = (n + 1) // 2
        pb = max((out - 1) * 2 + 3 - n, 0) // 2
        off, step = off + step * (1 - pb), 2.0 * step
        n = out
    return off + step * np.arange(n) - (n0 - 1) / 2.0, n


def build_partner_table(cfg, log=print):
    # <D2>/partner_geometry.parquet: for every D2 target of a group of two Euclid objects, its companion's catalogue
    # RA / Dec, VIS magnitude and VIS-PSF-convolved semi-major axis (VIS pixels), from the copaings Euclid catalogue
    # of the patch (the same catalogue and ellipses as the D2 build, dataset2.candidate_targets). Checks against the
    # D2 metadata: the companion magnitude and separation must agree.
    import pandas as pd

    from ..pairs import dataset2
    from ..pairs.common import RUBIN_SCALE, sky_offset_arcsec
    from ..pairs.store import Store
    from ..pipeline.patches import load_patches, patch_case
    from ..stages.catalog_table import copaings_dir
    st = Store(cfg.dataset_dir("d2"), ("group_id", "euclid_object_id", "euclid_row", "group_euclid_rows", "euclid_ra",
                                       "euclid_dec", "partner_vis_mag", "partner_sep_arcsec"))
    m = st.meta.reset_index(drop=True)
    pname = m["group_id"].astype(str).str.split(":").str[0]
    pcfg = cfg.pipeline()
    k = dataset2.rubin_to_euclid_px(cfg)
    rows = []
    missing = []
    for name, idx in m.groupby(pname).groups.items():
        p = load_patches(pcfg, [name])[0]
        f = copaings_dir(patch_case(pcfg, p)) / "catalogs" / "euclid.parquet"
        if not f.exists():
            missing.append(name)
            continue
        e = pd.read_parquet(f)
        a_r, _, _ = dataset2.euclid_ellipses(e, cfg, RUBIN_SCALE)
        e = e.assign(a_e=np.asarray(a_r) * k)
        for i in idx:
            r = m.loc[i]
            grp = [int(x) for x in str(r["group_euclid_rows"]).split(",") if x != ""]
            others = [x for x in grp if x != int(r["euclid_row"])]
            if len(others) != 1 or others[0] not in e.index:
                continue
            q = e.loc[others[0]]
            rows.append(dict(group_id=str(r["group_id"]), euclid_object_id=int(r["euclid_object_id"]),
                             partner_ra=float(q["ra"]), partner_dec=float(q["dec"]), partner_a_e=float(q["a_e"]),
                             partner_vis_mag_cat=float(q["vis_mag"])))
    t = pd.DataFrame(rows)
    if missing:
        log(f"partner table: no copaings Euclid catalogue for {len(missing)} patches: {missing[:10]}")
    if not len(t):
        raise RuntimeError("partner table: no companion found")
    chk = m.merge(t, on=["group_id", "euclid_object_id"], how="inner")
    w, n = sky_offset_arcsec(chk["euclid_ra"].to_numpy(float), chk["euclid_dec"].to_numpy(float),
                             chk["partner_ra"].to_numpy(float), chk["partner_dec"].to_numpy(float))
    dsep = np.abs(np.hypot(w, n) - chk["partner_sep_arcsec"].to_numpy(float))
    dmag = np.abs(chk["partner_vis_mag_cat"].to_numpy(float) - chk["partner_vis_mag"].to_numpy(float))
    info = dict(n_d2=int(len(m)), n_with_partner=int(len(t)), n_patches=int(pname.nunique()),
                n_patches_missing=len(missing), sep_abs_diff_arcsec_max=float(np.nanmax(dsep)),
                sep_abs_diff_arcsec_median=float(np.nanmedian(dsep)), mag_abs_diff_max=float(np.nanmax(dmag)),
                a_e_median_vis_px=float(np.median(t["partner_a_e"])))
    log(f"partner table: {info}")
    if info["sep_abs_diff_arcsec_max"] > 0.05 or info["mag_abs_diff_max"] > 1e-3:
        raise RuntimeError(f"partner table disagrees with the D2 metadata: {info}")
    out = partner_path(cfg)
    t.to_parquet(out, index=False)
    (out.with_suffix(".json")).write_text(__import__("json").dumps(info, indent=1))
    log(f"-> {out}")
    return info
