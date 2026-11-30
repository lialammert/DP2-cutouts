# mask_bias.py
# Anna Preto
# AstroDeep Project
# Do the masking and the selection of D2 bias the morphology of the K1 teacher targets? (2026-11-30, Anna.) The
# frugal audit found the D2 Euclid centrals anti-aligned with the central-companion axis (<cos 2(phi - theta)> =
# -0.16 at separations < 1"), and the teacher with them (-0.20). Control on isolated D1 galaxies, no companion light:
#   patterns   real D2 neighbour masks (euclid_fill) of D2 targets of one split (one Rubin object, a single located
#              partner; before the D2 selection), kept at their place relative to the target (D1 and D2 VIS stamps
#              are both centred on the Euclid target, euclid_subpixel = -0.5), with their companion axis theta.
#   matching   each pattern is laid on one D1 galaxy (without replacement) of similar VIS adaptive-moment size, VIS
#              magnitude and VIS S/N; the D1 orientations are independent of the fictitious axis (checked).
#   masking    exactly as D2: masked pixels filled with sky (dataset2.fill_with_sky, sky pool as mask_damage.py),
#              euclid_fill = the pattern; the K1 input through the loaders' path (compact.euclid_fw + Prepare.euclid_w:
#              weight 0, noise draw, validity channel 0).
#   configs    O   VIS original (REGAUSS, D1's own neighbour masks excluded)
#              M   VIS masked (pattern pixels excluded from the weight: the convention of the audit on D2)
#              KO  K1 reconstruction (posterior mean) of the original
#              KM  K1 reconstruction of the masked input
#   selection  the deblend.d2_selection cuts that transpose: before / after (adaptive moments of the target on the
#              original vs the sky-filled stamp: |de| < 0.02, centroid < 0.05", size and flux < 5 %), lost flux
#              (pairs/mask_loss.lost_light with the pattern as fill: <= 3 % or <= 3 sigma), VIS magnitude limit. Not
#              transposed: euclid_cut1 (D1 passes its own cut 1), the D2 build's mask_quality test (aperture S/N,
#              halo ring: no companion light here). Limit: on real D2 the "before" stamp holds the companion's light,
#              so the real before / after test also rejects targets the companion pulls; here it sees the mask only.
#   decomposition (additive, same galaxies) of the control's e_parallel (+ elongated along the axis):
#              e_par[KM | sel] = e_par[O | all] + (e_par[O | sel] - e_par[O | all])     selection
#                                               + (e_par[M | sel] - e_par[O | sel])     masking
#                                               + (e_par[KM | sel] - e_par[M | sel])    K1
#              compared with real D2 (the same patterns' own targets): masked VIS (analogue of M) and K1 (of KM),
#              kept vs rejected by d2_keep, same projection conventions (x column, y row, theta from the target to the
#              partner in the VIS stamp).
# Metrics: R2, rho2, m, c of e1 / e2 against O; size, flux, centroid errors; e_parallel / e_cross; the audit's
# <cos 2(phi - theta)>; selection rate by initial orientation; by separation, S/N_i and masked light fraction, with
# paired 95 % bootstrap intervals. Outputs <out>/mask_bias.json and a printed summary. GPU: K1 only, a few seconds.
# Usage: python scripts/inspect/mask_bias.py <ML config> [--n 1000] [--pool 6000] [--split test] [--out DIR]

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
SEP_EDGES = (0, 1.0, 2.0, 1e9)
SNR_EDGES = (0, 20, 50, 1e9)
LOST_EDGES = (0, 0.01, 0.03, 0.10, 1e9)
ORI_EDGES = (0, 30, 60, 90.01)
CONFIGS = ("O", "M", "KO", "KM")
SMOOTH_PX = 1.0
NOISE_GAIN = 1.0 / (2.0 * np.sqrt(np.pi) * SMOOTH_PX)
DETECT_SIGMA = 2.0
BA = dict(de=0.02, dc=0.05, ds=0.05, df=0.05)


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def noise_sigma(f, iv):
    ok = (iv > 0) & np.isfinite(f)
    return float(np.median(1.0 / np.sqrt(iv[ok]))) if ok.any() else 1.0


def bins_of(v, edges):
    return {(f"{lo:g}-{hi:g}" if hi < 1e9 else f">={lo:g}"): (v >= lo) & (v < hi) for lo, hi in zip(edges[:-1], edges[1:])}


def boot_mean(v, rng, n_boot):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return dict(mean=np.nan, ci=[np.nan, np.nan], n=int(len(v)))
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return dict(mean=float(v.mean()), ci=[float(x) for x in np.percentile(b, [2.5, 97.5])], n=int(len(v)))


def boot_groups(v, sel, rng, n_boot):
    # mean(v[sel]) - mean(v[~sel]), each group resampled
    v = np.asarray(v, float)
    a, b = v[sel & np.isfinite(v)], v[~sel & np.isfinite(v)]
    if len(a) < 5 or len(b) < 5:
        return dict(mean=np.nan, ci=[np.nan, np.nan], n=[int(len(a)), int(len(b))])
    bs = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1) - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1)
    return dict(mean=float(a.mean() - b.mean()), ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])],
                n=[int(len(a)), int(len(b))])


def frac(k, n):
    p, lo, hi = ac.wilson(int(k), int(n))
    return dict(frac=float(p) if n else np.nan, ci=[float(lo), float(hi)], k=int(k), n=int(n))


def proj(e1, e2, theta):
    # e_parallel (+: elongated along the axis), e_cross, and the audit's cos 2(phi - theta)
    c, s = np.cos(2 * theta), np.sin(2 * theta)
    ok = np.isfinite(e1) & np.isfinite(e2) & (np.hypot(e1, e2) > 0)
    cos2 = np.where(ok, (e1 * c + e2 * s) / np.where(ok, np.hypot(e1, e2), 1.0), np.nan)
    return e1 * c + e2 * s, -e1 * s + e2 * c, cos2


# ----------------------------------------------------------------------------- D2 patterns and their own targets
def d2_patterns(cfg, n, split, rng):
    import ab_predict as ap
    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs.store import Store
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d2")) + list(ap.META_D2) + [
        "partner_kept", "partner_dx_px", "partner_dy_px", "sigma_vis_px", "snr_vis"]))
    st = Store(cfg.dataset_dir("d2"), cols, shared=True)
    meta = st.meta
    keep, sel_info = data.d2_keep(cfg, meta)
    rows = data.d2_rows(meta, split, cfg["deblend"]["d2_centering"], None)       # targets before the selection
    m = meta.iloc[rows].reset_index(drop=True)
    ok = np.ones(len(rows), bool)
    if "n_rubin_in_group" in m:
        ok &= m["n_rubin_in_group"].to_numpy(int) == 1
    if "partner_euclid_object_id" in m:
        ok &= m["partner_euclid_object_id"].to_numpy(np.int64) != -1
    part = ap.partner_table(meta, m)
    exact = np.isfinite(part["euclid_ra"].to_numpy(float))
    ok &= exact | (m["partner_kept"].to_numpy(bool) if "partner_kept" in m else False)
    rows = rows[ok]
    rows = np.sort(rng.choice(rows, min(int(n), len(rows)), replace=False))
    m = meta.iloc[rows].reset_index(drop=True)
    part = ap.partner_table(meta, m)
    n_r, n_e = int(cfg["rubin"]["stamp_px"]), int(cfg["euclid"]["stamp_px"])
    vs = float(cfg["euclid"]["pixel_scale"])
    pos = ac.positions_d2(m, part, n_r, n_e, vs)
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    g = lambda k: m[k].to_numpy(float) if k in m else np.full(len(m), np.nan)  # noqa: E731
    lost = np.full(len(m), np.nan)
    try:
        from dp2_cutouts.pairs import mask_loss
        t = mask_loss.read(cfg, "d2").set_index("euclid_object_id")
        lost = t["lost_flux_frac"].reindex(m["euclid_object_id"].astype("int64").to_numpy()).to_numpy(float)
    except Exception as ex:                          # noqa: BLE001 (recorded: the bins by lost light use the control)
        note(f"D2 mask_loss not read ({ex!r})")
    dv = pos["p_e"] - pos["t_e"]
    out = dict(rows=rows, keep=keep[rows], t_e=pos["t_e"], p_e=pos["p_e"], sep=pos["sep_arcsec"],
               theta=np.arctan2(dv[:, 1], dv[:, 0]), exact=pos["exact"],
               fill=st.take("euclid_fill", rows).astype(bool), f=st.take("euclid_flux", rows)[..., vis],
               iv=st.take("euclid_ivar", rows)[..., vis], mk=st.take("euclid_mask", rows)[..., vis],
               snr_i=g("snr_i"), snr_vis=g("snr_vis"), mag=g("euclid_vis_mag"), sigma=g("sigma_vis_px"), lost=lost,
               ids=m["euclid_object_id"].to_numpy(np.int64))
    return out, sel_info


# ----------------------------------------------------------------------------- D1 pool and matching
def d1_pool(cfg, n_pool, split, rng):
    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs.common import moments
    from dp2_cutouts.pairs.store import Store
    cols = list(dict.fromkeys(list(data.train_columns(cfg, "d1")) + [
        "object_id", "euclid_object_id", "snr_i", "snr_vis_aper", "euclid_vis_mag", "euclid_subpixel_dx",
        "euclid_subpixel_dy"]))
    st = Store(cfg.dataset_dir("d1"), cols, shared=True)
    keep, _ = data.d1_keep(cfg, st.meta)
    rows = np.flatnonzero((st.meta["split"] == split).to_numpy() & keep)
    rows = np.sort(rng.choice(rows, min(int(n_pool), len(rows)), replace=False))
    m = st.meta.iloc[rows].reset_index(drop=True)
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    f, iv, mk = (st.take(k, rows)[..., vis] for k in ("euclid_flux", "euclid_ivar", "euclid_mask"))
    own = st.take("euclid_fill", rows).astype(bool) if "euclid_fill" in st.names() else np.zeros(f.shape, bool)
    n_e = f.shape[1]
    g = lambda k, d=np.nan: m[k].to_numpy(float) if k in m else np.full(len(m), d)  # noqa: E731
    te = np.stack([(n_e - 1) / 2 + g("euclid_subpixel_dx", -0.5), (n_e - 1) / 2 + g("euclid_subpixel_dy", -0.5)], 1)
    sig = np.full(len(rows), np.nan)
    for j in range(len(rows)):
        valid = (~mk[j]) & (iv[j] > 0) & np.isfinite(f[j])
        r = moments(np.nan_to_num(f[j]), (valid & ~own[j]).astype(np.int32), (float(te[j, 0]), float(te[j, 1])))
        sig[j] = r["sigma"] if r["ok"] else np.nan
    return dict(rows=rows, f=f, iv=iv, mk=mk, own=own, te=te, sigma=sig, mag=g("euclid_vis_mag"),
                snr_vis=g("snr_vis_aper"), snr_i=g("snr_i"))


def match(d2, pool, rng):
    # greedy nearest neighbour without replacement in (log size / 0.2, magnitude / 0.5, log VIS S/N / 0.3), the
    # features finite on both sides only
    lg = lambda v: np.log(np.where(np.asarray(v, float) > 0, v, np.nan))  # noqa: E731
    A = np.stack([lg(d2["sigma"]) / 0.2, np.asarray(d2["mag"], float) / 0.5, lg(d2["snr_vis"]) / 0.3], 1)
    B = np.stack([lg(pool["sigma"]) / 0.2, np.asarray(pool["mag"], float) / 0.5, lg(pool["snr_vis"]) / 0.3], 1)
    use = np.isfinite(A).mean(0) > 0.5
    use &= np.isfinite(B).mean(0) > 0.5
    okp = np.isfinite(pool["sigma"])
    used = ~okp
    pairs = []
    for i in rng.permutation(len(A)):
        if use.any():
            d = np.nansum((B[:, use] - A[i, use]) ** 2, 1)
            d[~np.all(np.isfinite(B[:, use]), 1)] = np.inf
        else:
            d = rng.random(len(B))
        d[used] = np.inf
        j = int(np.argmin(d))
        if not np.isfinite(d[j]):
            continue
        used[j] = True
        pairs.append((i, j))
    pairs.sort()
    return np.array(pairs, int).reshape(-1, 2), [k for k, u in zip(("size", "vis_mag", "snr_vis"), use) if u]


# ----------------------------------------------------------------------------- control: masking, selection, K1 inputs
def fill_with_sky(flux, ivar, need, sky, rng):
    # pairs/dataset2.fill_with_sky verbatim (importing dataset2 pulls the network clients): pixels `need` replaced
    # by values drawn from the sky pixels of the same band; ivar of the filled pixels = the median sky ivar
    f, iv = flux.copy(), ivar.copy()
    for k in range(f.shape[-1]):
        pool = np.flatnonzero(sky[..., k].ravel())
        if not need.any() or pool.size < 50:
            continue
        pick = rng.choice(pool, size=int(need.sum()), replace=True)
        f[..., k][need] = f[..., k].ravel()[pick]
        iv[..., k][need] = np.median(iv[..., k].ravel()[pool])
    return f, iv


def inject(cfg, d2, pool, pairs, vs, rng):
    from scipy import ndimage

    from dp2_cutouts.pairs import mask_loss
    from dp2_cutouts.pairs.common import moments
    N = len(pairs)
    n_e = pool["f"].shape[1]
    out = dict(f_o=np.zeros((N, n_e, n_e), np.float32), w_o=np.zeros((N, n_e, n_e), np.float32),
               f_m=np.zeros((N, n_e, n_e), np.float32), w_m=np.zeros((N, n_e, n_e), np.float32),
               valid_o=np.zeros((N, n_e, n_e), bool), need=np.zeros((N, n_e, n_e), bool),
               de=np.full(N, np.nan), dc=np.full(N, np.nan), ds=np.full(N, np.nan), df=np.full(N, np.nan),
               lost=np.full(N, np.nan), lost_sig=np.full(N, np.nan), masked_frac=np.zeros(N))
    for k, (i, j) in enumerate(pairs):
        f0 = np.nan_to_num(pool["f"][j]).astype(np.float64)
        iv0, mk0, own = pool["iv"][j], pool["mk"][j], pool["own"][j]
        te = pool["te"][j]
        valid = (~mk0) & (iv0 > 0) & np.isfinite(pool["f"][j])
        need = d2["fill"][i] & valid & ~own
        sig = noise_sigma(f0, iv0 * valid)
        sm = ndimage.gaussian_filter(np.where(valid, f0, 0.0), SMOOTH_PX)
        src = ndimage.binary_dilation(sm > DETECT_SIGMA * NOISE_GAIN * sig, iterations=2)
        sky = valid & ~src & ~own
        ff, ivf = fill_with_sky(f0[..., None], iv0[..., None].astype(np.float64), need, sky[..., None], rng)
        ff, ivf = ff[..., 0], ivf[..., 0]
        w = (valid & ~own).astype(np.int32)
        b, a = moments(f0, w, (float(te[0]), float(te[1]))), moments(ff, w, (float(te[0]), float(te[1])))
        if b["ok"] and a["ok"]:
            out["de"][k] = np.hypot(a["e1"] - b["e1"], a["e2"] - b["e2"])
            out["dc"][k] = np.hypot(a["x"] - b["x"], a["y"] - b["y"]) * vs
            out["ds"][k] = abs(a["sigma"] / b["sigma"] - 1.0)
            out["df"][k] = abs(a["flux"] / b["flux"] - 1.0) if b["flux"] else np.nan
        lf, _, ls = mask_loss.lost_light(f0, valid, need, sig)
        out["lost"][k], out["lost_sig"][k] = lf, ls
        out["masked_frac"][k] = float(need.mean())
        # K1 inputs as the loaders build them (compact.euclid_fw): original with D1's own masks, masked as D2
        bad_o = ~valid | own
        out["f_o"][k], out["w_o"][k] = f0, np.where(bad_o, 0.0, iv0)
        out["f_m"][k], out["w_m"][k] = ff, np.where(bad_o | need, 0.0, ivf)
        out["valid_o"][k], out["need"][k] = valid & ~own, need
    return out


def selection(cfg, pool, pairs, inj):
    # the transposable deblend.d2_selection cuts on the control (True = kept)
    from dp2_cutouts.deblend import data
    from dp2_cutouts.pairs import mask_loss
    sel = (cfg["deblend"].get("d2_selection") or {})
    ba = sel.get("before_after") or {}
    crit = {}
    lim = dict(de=ba.get("max_delta_e"), dc=ba.get("max_centroid_shift_arcsec"), ds=ba.get("max_rel_size_change"),
               df=ba.get("max_rel_flux_change"))
    for k, v in lim.items():
        if v is not None:
            crit[f"before_after_{k}"] = np.nan_to_num(inj[k], nan=np.inf) < float(v)
    if sel.get("max_lost_flux_frac") is not None:
        crit["lost_flux"] = mask_loss.cut_pass(inj["lost"], inj["lost_sig"], sel["max_lost_flux_frac"],
                                               sel.get("lost_sigma", 3.0))
    if sel.get("vis_mag_max") is not None:
        lim_m = sel["vis_mag_max"]
        if lim_m == "auto":
            lim_m = data.d1_vis_mag_limit(cfg, sel.get("vis_mag_quantile", 0.95))
        crit["vis_mag"] = np.asarray(pool["mag"], float)[pairs[:, 1]] <= float(lim_m)
    keep = np.ones(len(pairs), bool)
    for v in crit.values():
        keep &= v
    return keep, crit


def k1_pass(cfg, camp, f, w, rng, batch=64):
    # posterior mean of K1 for VIS stamps (N, n, n) with likelihood weights w, through Prepare.euclid_w (masked
    # pixels: noise draw, validity 0), decoded by K1 -> (mu, decoded VIS images)
    from dp2_cutouts.deblend import data
    prep = data.Prepare(cfg, data.load_norm_stats(cfg))
    k1e, k1d = camp.parts["k1"]
    mus, decs = [], []
    for s in range(0, len(f), batch):
        e_in, _, _ = prep.euclid_w(f[s:s + batch, ..., None].astype(np.float32),
                                   w[s:s + batch, ..., None].astype(np.float32), rng, filled=False)
        mu, _ = camp.post(k1e, e_in)
        mus.append(np.asarray(mu))
        decs.append(np.asarray(camp.decode(k1d, mu, camp.se))[..., 0])
    return np.concatenate(mus), np.concatenate(decs)


def shapes(items):
    res = ac.shapes_at_many(items)
    out = {q: np.array([r[q] if r[q] is not None else np.nan for r in res], float)
           for q in ("e1_rg", "e2_rg", "sigma", "x", "y", "flux")}
    bad = ~(np.hypot(out["e1_rg"], out["e2_rg"]) < 1)
    out["e1_rg"][bad] = np.nan
    out["e2_rg"][bad] = np.nan
    return out


# ----------------------------------------------------------------------------- analysis
def config_table(S, theta, subset, rng, n_boot):
    # per configuration: e_par, e_cross, cos2 (means, CI), metrics against O, size / flux / centroid errors
    o = {}
    for c in S:
        ep, ex, c2 = proj(S[c]["e1_rg"], S[c]["e2_rg"], theta)
        r = dict(e_par=boot_mean(ep[subset], rng, n_boot), e_cross=boot_mean(ex[subset], rng, n_boot),
                 cos2=boot_mean(c2[subset], rng, n_boot))
        if c != "O" and "O" in S:
            r["vs_O"] = {q: cs.metrics(S[c][f"{q}_rg"][subset], S["O"][f"{q}_rg"][subset]) for q in ("e1", "e2")}
            with np.errstate(all="ignore"):
                r["d_size"] = boot_mean((S[c]["sigma"] / S["O"]["sigma"] - 1)[subset], rng, n_boot)
                r["d_flux"] = boot_mean((S[c]["flux"] / S["O"]["flux"] - 1)[subset], rng, n_boot)
                r["d_centroid_px"] = boot_mean(np.hypot(S[c]["x"] - S["O"]["x"], S[c]["y"] - S["O"]["y"])[subset],
                                               rng, n_boot)
        o[c] = r
    return o


def paired_par(S, a, b, theta, subset, rng, n_boot):
    # paired change of e_par and cos2, config a - config b, same galaxies
    pa, _, ca = proj(S[a]["e1_rg"], S[a]["e2_rg"], theta)
    pb, _, cb = proj(S[b]["e1_rg"], S[b]["e2_rg"], theta)
    return dict(e_par=boot_mean((pa - pb)[subset], rng, n_boot), cos2=boot_mean((ca - cb)[subset], rng, n_boot))


def decomposition(S, theta, keep, subset, rng, n_boot):
    # e_par[KM | sel] = e_par[O | all] + selection + masking + K1 (all on galaxies with the four shapes valid)
    P = {c: proj(S[c]["e1_rg"], S[c]["e2_rg"], theta)[0] for c in S}
    C = {c: proj(S[c]["e1_rg"], S[c]["e2_rg"], theta)[2] for c in S}
    ok = subset & np.all([np.isfinite(P[c]) for c in S], 0)
    sk = ok & keep
    out = {}
    for name, V in (("e_par", P), ("cos2", C)):
        out[name] = dict(
            intrinsic_all=boot_mean(V["O"][ok], rng, n_boot),
            selection=_sel_shift(V["O"], ok, keep, rng, n_boot),
            masking=boot_mean((V["M"] - V["O"])[sk], rng, n_boot),
            k1=boot_mean((V["KM"] - V["M"])[sk], rng, n_boot),
            total_selected_KM=boot_mean(V["KM"][sk], rng, n_boot),
            masked_selected_M=boot_mean(V["M"][sk], rng, n_boot),
            k1_alone_KO_minus_O=boot_mean((V["KO"] - V["O"])[ok], rng, n_boot))
    out["n"] = dict(valid=int(ok.sum()), selected=int(sk.sum()))
    return out


def _sel_shift(v, ok, keep, rng, n_boot):
    # mean(v | ok & keep) - mean(v | ok), resampling the galaxies (the selected ones are a subset)
    idx = np.flatnonzero(ok)
    if len(idx) < 10 or not keep[idx].any():
        return dict(mean=np.nan, ci=[np.nan, np.nan], n=int(len(idx)))
    vv, kk = v[idx], keep[idx]
    pt = vv[kk].mean() - vv.mean()
    bs = []
    for _ in range(int(n_boot)):
        i = rng.integers(0, len(vv), len(vv))
        if kk[i].any():
            bs.append(vv[i][kk[i]].mean() - vv[i].mean())
    return dict(mean=float(pt), ci=[float(x) for x in np.percentile(bs, [2.5, 97.5])], n=int(len(idx)))


def orientation_selection(S, theta, keep, crit, sep, rng):
    # selection rate by the initial (original) orientation of the galaxy relative to the axis
    e1, e2 = S["O"]["e1_rg"], S["O"]["e2_rg"]
    phi = 0.5 * np.arctan2(e2, e1)
    d = np.degrees(np.abs((phi - theta + np.pi / 2) % np.pi - np.pi / 2))          # 0: along the axis, 90: across
    okp = np.isfinite(d) & (np.hypot(e1, e2) >= 0.1)
    out = {}
    for sname, s in (("all", np.ones(len(d), bool)), ("sep<1\"", sep < 1.0)):
        r = {}
        for k, b in bins_of(d, ORI_EDGES).items():
            m = okp & s & b
            r[k] = dict(selected=frac((keep & m).sum(), m.sum()),
                        **{c: frac((v & m).sum(), m.sum()) for c, v in crit.items()})
        out[sname] = r
    return out


def run(cfg, n=1000, n_pool=6000, split="test", out=None, n_boot=500, seed=0):
    from dp2_cutouts.deblend import data, evaluate
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    rng = np.random.default_rng(seed)
    outd = Path(out or data.deblend_dir(cfg) / "diagnostics" / "mask_bias")
    outd.mkdir(parents=True, exist_ok=True)
    vs = float(cfg["euclid"]["pixel_scale"])
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / vs
    d2, sel_info = d2_patterns(cfg, n, split, rng)
    note(f"D2 {split}: {len(d2['rows'])} patterns (kept by d2_keep: {int(d2['keep'].sum())})")
    pool = d1_pool(cfg, n_pool, split, rng)
    note(f"D1 {split}: pool of {len(pool['rows'])} isolated galaxies")
    pairs, feats = match(d2, pool, rng)
    note(f"{len(pairs)} D1 galaxies matched on {feats}")
    inj = inject(cfg, d2, pool, pairs, vs, rng)
    keep, crit = selection(cfg, pool, pairs, inj)
    note(f"control masked; selection keeps {int(keep.sum())}/{len(keep)}")
    camp = evaluate.Campaign(cfg, students=False)
    if "k1" in camp.missing:
        raise SystemExit("K1 not trained")
    t = time.time()
    _, dec_o = k1_pass(cfg, camp, inj["f_o"], inj["w_o"], rng)
    _, dec_m = k1_pass(cfg, camp, inj["f_m"], inj["w_m"], rng)
    w2 = np.where((~d2["mk"]) & (d2["iv"] > 0) & np.isfinite(d2["f"]) & ~d2["fill"], d2["iv"], 0.0)
    _, dec_2 = k1_pass(cfg, camp, np.nan_to_num(d2["f"]), w2, rng)
    note(f"K1 passes: {time.time() - t:.1f} s")
    I, J = pairs[:, 0], pairs[:, 1]
    te = pool["te"][J]
    ones = np.ones(dec_o.shape[1:], bool)
    items = []
    for k in range(len(pairs)):
        items += [(inj["f_o"][k].astype(np.float64), inj["valid_o"][k], te[k], vpsf),
                  (inj["f_o"][k].astype(np.float64), inj["valid_o"][k] & ~inj["need"][k], te[k], vpsf),
                  (dec_o[k].astype(np.float64), ones, te[k], vpsf), (dec_m[k].astype(np.float64), ones, te[k], vpsf)]
    sh = shapes(items)
    S = {c: {q: v[i::4] for q, v in sh.items()} for i, c in enumerate(CONFIGS)}
    items2 = []
    for i in range(len(d2["rows"])):
        items2 += [(np.nan_to_num(d2["f"][i]).astype(np.float64), w2[i] > 0, d2["t_e"][i], vpsf),
                   (dec_2[i].astype(np.float64), ones, d2["t_e"][i], vpsf)]
    sh2 = shapes(items2)
    S2 = {c: {q: v[i::2] for q, v in sh2.items()} for i, c in enumerate(("obs", "K1"))}
    note("shapes measured")
    theta, sep = d2["theta"][I], d2["sep"][I]
    snr, lost = pool["snr_i"][J], inj["lost"]
    res = dict(n_patterns=int(len(d2["rows"])), n_control=int(len(pairs)), matched_on=feats, split=split,
               d2_selection_info=sel_info, control_selected=int(keep.sum()),
               criteria_pass={c: float(v.mean()) for c, v in crit.items()},
               matching=dict(d2_median=dict(sigma=float(np.nanmedian(d2["sigma"][I])), mag=float(np.nanmedian(d2["mag"][I])),
                                            snr_vis=float(np.nanmedian(d2["snr_vis"][I]))),
                             d1_median=dict(sigma=float(np.nanmedian(pool["sigma"][J])), mag=float(np.nanmedian(pool["mag"][J])),
                                            snr_vis=float(np.nanmedian(pool["snr_vis"][J])))),
               orientation_independence=boot_mean(proj(S["O"]["e1_rg"], S["O"]["e2_rg"], theta)[2], rng, n_boot))
    allm = np.ones(len(pairs), bool)
    groups = {"all": dict(all=allm)}
    groups["separation"] = bins_of(sep, SEP_EDGES)
    groups["snr_i"] = bins_of(snr, SNR_EDGES)
    groups["lost_flux_frac"] = bins_of(np.nan_to_num(lost, nan=-1), LOST_EDGES)
    ctl = {}
    for gname, bins in groups.items():
        ctl[gname] = {}
        for bname, s in bins.items():
            ctl[gname][bname] = dict(
                n=int(s.sum()), n_selected=int((s & keep).sum()),
                decomposition=decomposition(S, theta, keep, s, rng, n_boot),
                configs_all=config_table(S, theta, s, rng, n_boot),
                configs_selected=config_table(S, theta, s & keep, rng, n_boot),
                paired={f"{a}-{b}": paired_par(S, a, b, theta, s, rng, n_boot)
                        for a, b in (("M", "O"), ("KO", "O"), ("KM", "M"), ("KM", "O"))})
    res["control"] = ctl
    res["selection_by_orientation"] = orientation_selection(S, theta, keep, crit, sep, rng)
    res["selection_shift_original_shape"] = {
        k: dict(e_par_selected_minus_rejected=boot_groups(proj(S["O"]["e1_rg"], S["O"]["e2_rg"], theta)[0] * np.where(s, 1, np.nan),
                                                          keep, rng, n_boot),
                cos2_selected_minus_rejected=boot_groups(proj(S["O"]["e1_rg"], S["O"]["e2_rg"], theta)[2] * np.where(s, 1, np.nan),
                                                         keep, rng, n_boot))
        for k, s in (("all", allm), ("sep<1\"", sep < 1.0))}
    # real D2, same patterns' own targets
    th2, sep2, kp2 = d2["theta"], d2["sep"], d2["keep"]
    real = {}
    for sname, s in (("all", np.ones(len(th2), bool)), *bins_of(sep2, SEP_EDGES).items()):
        r = {}
        for kname, kk in (("kept", kp2), ("rejected", ~kp2), ("all", np.ones(len(kp2), bool))):
            m = s & kk
            o = {}
            for c in ("obs", "K1"):
                ep, ex, c2 = proj(S2[c]["e1_rg"], S2[c]["e2_rg"], th2)
                o[c] = dict(e_par=boot_mean(ep[m], rng, n_boot), e_cross=boot_mean(ex[m], rng, n_boot),
                            cos2=boot_mean(c2[m], rng, n_boot))
            pk, _, ck = proj(S2["K1"]["e1_rg"], S2["K1"]["e2_rg"], th2)
            po, _, co = proj(S2["obs"]["e1_rg"], S2["obs"]["e2_rg"], th2)
            o["K1_minus_obs"] = dict(e_par=boot_mean((pk - po)[m], rng, n_boot), cos2=boot_mean((ck - co)[m], rng, n_boot))
            o["n"] = int(m.sum())
            r[kname] = o
        real[sname if sname == "all" else f"sep {sname}"] = r
    res["d2_real"] = real
    (outd / "mask_bias.json").write_text(json.dumps(res, indent=1, default=float))
    print_res(res)
    note(f"written to {outd / 'mask_bias.json'}")
    return res


def _ci(o, fm="{:+.3f}"):
    if not o or not np.isfinite(o.get("mean", np.nan)):
        return "-"
    return (fm + " [" + fm + "," + fm + "]").format(o["mean"], *o["ci"])


def _fr(o):
    return "-" if not o or not o.get("n") else f"{o['frac']:.2f} [{o['ci'][0]:.2f},{o['ci'][1]:.2f}] ({o['k']}/{o['n']})"


def print_res(res):
    print(f"\n========== mask_bias: {res['n_control']} D1 galaxies under real D2 masks ({res['n_patterns']} D2 patterns, "
          f"{res['split']}), matched on {res['matched_on']} ==========")
    print(f"  matching medians D2 {res['matching']['d2_median']} | D1 {res['matching']['d1_median']}")
    print(f"  orientation independence: <cos 2(phi_O - theta)> = {_ci(res['orientation_independence'])}")
    print(f"  control selection keeps {res['control_selected']}/{res['n_control']}; pass rates {json.dumps({k: round(v, 3) for k, v in res['criteria_pass'].items()})}")
    print("\n  decomposition of the control (e_par, + = along the axis; cos2 = the audit's statistic):")
    for gname, bins in res["control"].items():
        for bname, x in bins.items():
            d = x["decomposition"]
            for q in ("cos2", "e_par"):
                v = d[q]
                print(f"    {gname:15s} {bname:9s} {q:5s} n {d['n']['valid']}/{d['n']['selected']} sel: O|all {_ci(v['intrinsic_all'])} "
                      f"+ selection {_ci(v['selection'])} + masking {_ci(v['masking'])} + K1 {_ci(v['k1'])} "
                      f"= KM|sel {_ci(v['total_selected_KM'])} (M|sel {_ci(v['masked_selected_M'])}; K1 alone KO-O {_ci(v['k1_alone_KO_minus_O'])})")
    print("\n  shape fidelity against the original (all control galaxies): R2 / rho2 / m / c of e1 | e2; size, flux, centroid")
    for bname, x in res["control"]["all"].items():
        for c, r in x["configs_all"].items():
            if c == "O":
                continue
            a, b = r["vs_O"]["e1"], r["vs_O"]["e2"]
            print(f"    {c:3s} R2 {a.get('R2', np.nan):+.3f}/{b.get('R2', np.nan):+.3f} rho2 {a.get('rho2', np.nan):.3f}/{b.get('rho2', np.nan):.3f} "
                  f"m {a.get('m', np.nan):+.3f}/{b.get('m', np.nan):+.3f} c {a.get('c', np.nan):+.4f}/{b.get('c', np.nan):+.4f}; "
                  f"d_size {_ci(r['d_size'])} d_flux {_ci(r['d_flux'])} d_centroid {_ci(r['d_centroid_px'], '{:.3f}')} px")
    print("\n  selection rate by the original orientation (0 deg: along the axis, |e_O| >= 0.1):")
    for sname, r in res["selection_by_orientation"].items():
        for k, v in r.items():
            print(f"    {sname:7s} {k:8s} selected {_fr(v['selected'])}; " + "; ".join(
                f"{c} {_fr(w)}" for c, w in v.items() if c != "selected"))
    for k, v in res["selection_shift_original_shape"].items():
        print(f"  original shape, selected - rejected ({k}): e_par {_ci(v['e_par_selected_minus_rejected'])}, "
              f"cos2 {_ci(v['cos2_selected_minus_rejected'])}")
    print("\n  real D2, the patterns' own targets (obs = masked VIS, the audit's convention; K1 = teacher reconstruction):")
    for sname, r in res["d2_real"].items():
        for kname, o in r.items():
            print(f"    {sname:10s} {kname:8s} n {o['n']:4d}: obs e_par {_ci(o['obs']['e_par'])} cos2 {_ci(o['obs']['cos2'])} | "
                  f"K1 e_par {_ci(o['K1']['e_par'])} cos2 {_ci(o['K1']['cos2'])} | K1 - obs e_par {_ci(o['K1_minus_obs']['e_par'])}")


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--pool", type=int, default=6000)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out")
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.n, a.pool, a.split, a.out, a.n_boot)


if __name__ == "__main__":
    main()
