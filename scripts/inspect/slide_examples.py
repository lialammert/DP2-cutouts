# slide_examples.py
# Anna Preto
# AstroDeep Project
# Slide-quality pages of a few bright, clean galaxies through the whole chain (2026-11-30, preliminary results):
#   Euclid VIS input (unmasked; the target's REGAUSS shape) -> K1 VIS reconstruction -> K2 o K1 Rubin (the teacher,
#   privileged information); Rubin input (gri, i) -> A and B deblends (means of K draws, Rubin only) and the residual
#   input - A. Shapes (REGAUSS, Gaussian PSF from the catalogue moments) printed on every panel and drawn as the
#   2-sigma adaptive-moment ellipse: Euclid in, Rubin out. D1 (isolated: the Rubin input is the truth) and D2
#   (unrecognized blends: the Rubin input is the blend, never the truth of the target; the partner is marked).
# Candidates: --n random galaxies of the split above --min-snr (S/N_i for D1, VIS S/N for D2) with the cleanest VIS
# stamps (smallest neighbour fraction); one page per galaxy, PNG (300 dpi) and PDF, and a JSON of the measurements.
# CPU is enough (a few galaxies; K2 may be the best checkpoint of a run still training: --allow-unfinished k2).
# Usage: python scripts/inspect/slide_examples.py <ML config> [--dataset d1 d2] [--n 6] [--min-snr 150] [--k 32]

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402


def candidates(cfg, dset, split, n, min_snr, seed, max_sep=2.5):
    import ab_predict as ap
    from dp2_cutouts.deblend import data
    cls = data.D2Batches if dset == "d2" else data.D1Batches
    ds = cls(cfg, split, 1, False, meta_columns=ap.columns(cfg, dset))
    rows = np.asarray(ds.rows_all, int)
    m = ds.st.meta.iloc[rows]
    if dset == "d2":
        rows, _, _ = ap.d2_candidates(cfg, split)
        m = ds.st.meta.iloc[rows]
        snr = m["snr_vis"].to_numpy(float) if "snr_vis" in m else m["snr_i"].to_numpy(float)
        sep = m["partner_sep_arcsec"].to_numpy(float) if "partner_sep_arcsec" in m else np.zeros(len(m))
        ok = (snr >= min_snr) & (sep <= max_sep)
    else:
        snr = m["snr_i"].to_numpy(float)
        ok = snr >= min_snr
    pool = rows[ok]
    rng = np.random.default_rng(seed)
    pick = rng.choice(pool, size=min(len(pool), 4 * int(n)), replace=False) if len(pool) else pool
    if len(pick) and "euclid_fill" in ds.st.names():           # the cleanest VIS stamps among them
        fill = ds.st.take("euclid_fill", np.sort(pick))
        frac = fill.reshape(len(fill), -1).mean(1)
        pick = np.sort(pick)[np.argsort(frac)][: int(n)]
    return np.sort(pick), int(len(pool)), ds


ID_COLUMNS = dict(d1=("object_id", "euclid_object_id"), d2=("euclid_object_id", "rubin_object_id", "object_id"))


def find_ids(cfg, ids):
    # the D1 / D2 rows of the given identifiers (any of ID_COLUMNS, as the Hugging Face viewer shows them)
    from dp2_cutouts.deblend import data
    ids = {int(v) for v in ids}
    out, found = {}, set()
    for dset in ("d1", "d2"):
        cols = list(ID_COLUMNS[dset])
        st = data.Store(cfg.dataset_dir(dset), cols, shared=False)
        for c in cols:
            if c not in st.meta:
                continue
            v = st.meta[c].to_numpy(np.int64)
            hit = np.flatnonzero(np.isin(v, list(ids)))
            if len(hit):
                out.setdefault(dset, set()).update(hit.tolist())
                found.update(v[hit].tolist())
    missing = ids - found
    if missing:
        print(f"ids not found in D1 / D2: {sorted(missing)}")
    return out


def ident(row, dset):
    for c in ID_COLUMNS[dset]:
        if c in row and np.isfinite(float(row[c])):
            return str(int(row[c]))
    return "row"


def ellipse(ax, m, xy, color, scale=1.0):
    from matplotlib.patches import Ellipse
    e = np.hypot(m["e1"], m["e2"])
    if not (np.isfinite(e) and np.isfinite(m["sigma"]) and e < 1):
        return
    a = m["sigma"] * ((1 + e) / (1 - e)) ** 0.25
    b = m["sigma"] * ((1 - e) / (1 + e)) ** 0.25
    th = np.degrees(ac.orientation(m["e1"], m["e2"]))
    ax.add_patch(Ellipse((m["x"], m["y"]), 4 * a * scale, 4 * b * scale, angle=th, fill=False, ec=color, lw=1.0))


def shape_text(m):
    if not np.isfinite(m.get("e1_rg", np.nan)):
        return "REGAUSS failed"
    e = np.hypot(m["e1_rg"], m["e2_rg"])
    th = np.degrees(ac.orientation(m["e1_rg"], m["e2_rg"]))
    return f"$e_1={m['e1_rg']:+.2f}$  $e_2={m['e2_rg']:+.2f}$\n$|e|={e:.2f}$  $\\theta={th:+.0f}^\\circ$"


def run(cfg, datasets=("d1", "d2"), split="test", n=6, min_snr=150.0, k=32, seed=0, out=None,
        allow_unfinished=(), usetex=False, ids=None):
    from dp2_cutouts.deblend import data, evaluate
    from dp2_cutouts.deblend.evaluate import psf_sigma_arcsec_from_fwhm
    plt = ac.style(usetex)
    outd = (ac.cache_dir(cfg, out) / ".." / "slides").resolve()
    outd.mkdir(parents=True, exist_ok=True)
    camp = evaluate.Campaign(cfg, allow_unfinished=tuple(allow_unfinished))
    k1e, k1d = camp.parts["k1"]
    k2d = camp.parts["k2"]
    vs = float(cfg["euclid"]["pixel_scale"])
    vpsf = psf_sigma_arcsec_from_fwhm(cfg["euclid"].get("vis_psf_fwhm", 0.16)) / vs
    vis = list(cfg["euclid"]["bands"]).index(cfg["deblend"]["euclid_band"])
    n_r, n_e = int(cfg["rubin"]["stamp_px"]), int(cfg["euclid"]["stamp_px"])
    note = f"K2 from the best checkpoint of a run still training ({', '.join(camp.unfinished)})" \
        if camp.unfinished else ""
    summary = {}
    import ab_predict as ap
    wanted = find_ids(cfg, ids) if ids else None
    for dset in (sorted(wanted) if wanted else datasets):
        if wanted:
            rows = np.asarray(sorted(wanted[dset]), int)
            ds_all = (data.D2Batches if dset == "d2" else data.D1Batches)(cfg, split, 1, False, indices=rows[:1],
                                                                       meta_columns=ap.columns(cfg, dset))
            print(f"{dset}: {len(rows)} pages for the requested ids")
        else:
            rows, npool, ds_all = candidates(cfg, dset, split, n, min_snr, seed)
            print(f"{dset} {split}: {npool} galaxies above S/N {min_snr:g}; {len(rows)} pages")
        if not len(rows):
            continue
        cls = data.D2Batches if dset == "d2" else data.D1Batches
        ds = cls(cfg, split, len(rows), False, indices=rows, meta_columns=ap.columns(cfg, dset))
        x, _ = ds[0]
        br = np.asarray(ds.rows(0), int)
        meta = ds_all.st.meta.iloc[br].reset_index(drop=True)
        p_in, p_flux, p_w, p_psf = ("x_in", "x_flux", "x_w", "x_psf") if dset == "d2" else \
            ("r_in", "r_flux", "r_w", "r_psf")
        cond = x.get(p_psf)
        mu, _ = camp.post(k1e, x["e_in"])
        r_t = camp.decode(k2d, mu, camp.sr, cond)
        v_t = camp.decode(k1d, mu, camp.se)[..., 0]
        means = {r: np.asarray(camp.samplers[r](x[p_in], int(k), cond=cond)[1]).mean(1) for r in ("A", "B")}
        if dset == "d2" and "rc_offset_x_px" in meta:        # K2 draws at the Euclid-centred stamp centre
            rcx, rcy = meta["rc_offset_x_px"].to_numpy(float), meta["rc_offset_y_px"].to_numpy(float)
            r_t = ac.to_rc_frame(np.asarray(r_t), rcx, rcy)
            means = {r: ac.to_rc_frame(v, rcx, rcy) for r, v in means.items()}
        # D2: the VIS stamp before masking (euclid_flux is the masked E_c, the neighbours replaced by sky)
        raw = "euclid_flux_unmasked" if dset == "d2" and "euclid_flux_unmasked" in ds_all.st.names() else "euclid_flux"
        vraw = ds_all.st.take(raw, br)[..., vis]
        vivar = ds_all.st.take("euclid_ivar", br)[..., vis]
        if dset == "d2":
            part = ap.partner_table(ds_all.st.meta, meta)
            pos = ac.positions_d2(meta, part, n_r, n_e, vs)
            t_r, t_e, p_r, p_e = pos["t_r"], pos["t_e"], pos["p_r"], pos["p_e"]
        else:
            cr, ce = (n_r - 1) / 2.0, (n_e - 1) / 2.0
            t_r = np.stack([cr + meta["rubin_subpixel_dx"].to_numpy(float), cr + meta["rubin_subpixel_dy"].to_numpy(float)], 1)
            t_e = np.stack([ce + meta["euclid_subpixel_dx"].to_numpy(float), ce + meta["euclid_subpixel_dy"].to_numpy(float)], 1)
            p_r = p_e = None
        sig = meta["psf_sigma_i"].to_numpy(float) / ac.RS
        pe1, pe2 = meta["psf_e1_i"].to_numpy(float), meta["psf_e2_i"].to_numpy(float)
        for i in range(len(br)):
            obs = np.asarray(x[p_flux][i])
            w = np.asarray(x[p_w][i])
            we = np.asarray(x["e_w"][i, ..., 0]) > 0
            rpsf = (float(sig[i]), float(pe1[i]), float(pe2[i]))
            ones_r = np.ones(obs.shape[:2], bool)
            ones_e = np.ones(vraw.shape[1:], bool)
            M = {"Euclid VIS (input)": ac.shape_at(vraw[i].astype(float), we & (vivar[i] > 0), t_e[i], vpsf),
                 "K1 VIS reconstruction": ac.shape_at(v_t[i].astype(float), ones_e, t_e[i], vpsf),
                 "Rubin input": ac.shape_at(obs[..., ac.IB].astype(float), w[..., ac.IB] > 0, t_r[i], *rpsf),
                 "K2 o K1 (teacher)": ac.shape_at(r_t[i, ..., ac.IB].astype(float), ones_r, t_r[i], *rpsf),
                 "A deblend": ac.shape_at(means["A"][i, ..., ac.IB].astype(float), ones_r, t_r[i], *rpsf),
                 "B deblend": ac.shape_at(means["B"][i, ..., ac.IB].astype(float), ones_r, t_r[i], *rpsf)}
            s = float(np.median(1 / np.sqrt(w[..., ac.IB][w[..., ac.IB] > 0])))
            top = max(float(np.nanmax(r_t[i, ..., ac.IB])), 5 * s)
            es = float(np.median(1 / np.sqrt(vivar[i][vivar[i] > 0])))
            etop = max(float(np.nanmax(v_t[i])), 5 * es)
            fig, axs = plt.subplots(2, 5, figsize=(15, 6.6))
            rgb = np.dstack([ac.asinh_stretch(obs[..., b], top, max(top / 10, s)) for b in (3, 2, 1)])
            panels = [
                (0, 0, "Euclid VIS (input)", "e", vraw[i], t_e[i], p_e[i] if p_e is not None else None),
                (0, 1, "K1 VIS reconstruction", "e", v_t[i], t_e[i], None),
                (0, 2, "K2 o K1 (teacher)", "r", r_t[i, ..., ac.IB], t_r[i], None),
                (0, 3, "A deblend", "r", means["A"][i, ..., ac.IB], t_r[i], None),
                (0, 4, "B deblend", "r", means["B"][i, ..., ac.IB], t_r[i], None),
                (1, 0, "Rubin input ($gri$)", "rgb", rgb, t_r[i], p_r[i] if p_r is not None else None),
                (1, 1, "Rubin input", "r", obs[..., ac.IB], t_r[i], p_r[i] if p_r is not None else None),
                (1, 2, "input $-$ teacher", "d", obs[..., ac.IB] - r_t[i, ..., ac.IB], t_r[i], None),
                (1, 3, "input $-$ A", "d", obs[..., ac.IB] - means["A"][i, ..., ac.IB], t_r[i], None),
                (1, 4, "input $-$ B", "d", obs[..., ac.IB] - means["B"][i, ..., ac.IB], t_r[i], None)]
            for r_, c_, title, kind, img, t, p in panels:
                ax = axs[r_, c_]
                if kind == "e":
                    ax.imshow(ac.asinh_stretch(img, etop, max(etop / 10, es)), origin="lower", cmap="gray_r", vmin=0,
                              vmax=1)
                elif kind == "r":
                    ax.imshow(ac.asinh_stretch(img, top, max(top / 10, s)), origin="lower", cmap="gray_r", vmin=0,
                              vmax=1)
                elif kind == "rgb":
                    ax.imshow(np.clip(rgb, 0, 1), origin="lower")
                else:
                    ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-5 * s, vmax=5 * s)
                key = "Rubin input" if title.startswith("Rubin input") else title
                if key in M and kind != "rgb":
                    ellipse(ax, M[key], t, "tab:orange")
                    ax.text(0.03, 0.03, shape_text(M[key]), transform=ax.transAxes, fontsize=9, va="bottom",
                            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
                if p is not None:
                    ax.plot(*p, "x", c="tab:cyan", ms=8, mew=1.2)
                ax.set_title(title, fontsize=11)
                ax.set_xticks([])
                ax.set_yticks([])
            m = meta.iloc[i]
            head = (f"{'D1 isolated (Rubin input = truth)' if dset == 'd1' else 'D2 unrecognized blend (Rubin input = blend)'}"
                    f" | S/N$_i$ {m.get('snr_i', np.nan):.0f}" + (f" | VIS S/N {m.get('snr_vis', np.nan):.0f} | partner "
                                                                   f"{m.get('partner_sep_arcsec', np.nan):.2f}\" (x)"
                                                                   if dset == "d2" else "")
                    + " | shapes: REGAUSS, Gaussian PSF; ellipse: 2$\\sigma$ adaptive moments" + (f" | {note}" if note else ""))
            fig.suptitle(head, fontsize=10)
            fig.tight_layout()
            name = f"slide_{dset}_{split}_{i}" if not wanted else f"slide_{dset}_{ident(meta.iloc[i], dset)}"
            for ext in ("png", "pdf"):
                fig.savefig(outd / f"{name}.{ext}", dpi=300)
            plt.close(fig)
            summary[name] = {kk: {q: (None if not np.isfinite(v) else float(v)) for q, v in vv.items()
                                  if q in ("e1_rg", "e2_rg", "sigma")} for kk, vv in M.items()}
            summary[name]["meta"] = dict(row=int(br[i]), snr_i=float(m.get("snr_i", np.nan)))
            print(f"  {name}: " + "; ".join(f"{kk} e=({vv['e1_rg']:+.2f}, {vv['e2_rg']:+.2f})" for kk, vv in M.items()
                                             if np.isfinite(vv["e1_rg"])))
    (outd / "slides.json").write_text(json.dumps(summary, indent=1))
    print(f"-> {outd}")
    return summary


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dataset", nargs="+", default=["d1", "d2"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--min-snr", type=float, default=150.0)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--allow-unfinished", nargs="*", default=[])
    ap.add_argument("--usetex", action="store_true")
    ap.add_argument("--ids", nargs="+", type=int, help="object ids from the Hugging Face viewer (D1 object_id / "
                                                         "euclid_object_id, D2 euclid_object_id / rubin_object_id)")
    a = ap.parse_args()
    run(MLConfig.load(a.config), tuple(a.dataset), a.split, a.n, a.min_snr, a.k, a.seed, a.out,
        a.allow_unfinished, a.usetex, a.ids)


if __name__ == "__main__":
    main()
