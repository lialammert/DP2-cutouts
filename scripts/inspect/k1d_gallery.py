# k1d_gallery.py
# Anna Preto
# AstroDeep Project
# Gallery of K1''s Euclid "deblending" (2026-12-02, Anna: see what K1' does with a whole VIS blend). On D2 val
# galaxies, per row (VIS, zoomed on the central 49 px, one arcsinh stretch per row from the scene's noise):
#   scene          the whole VIS blend as K1' sees it (weight-0 pixels, i.e. the foreign sources, blank), the companion
#                  region in orange (hrdata mask: a weight only, never an input), the chi2 aperture dashed;
#   central        the masked central target (observation inside the central mask, sky blocks elsewhere, blank);
#   K1'(scene)     K1''s VIS decoding of the scene latent (posterior mean): chi2 per pixel against the central target
#                  inside the aperture, and the companion flux it puts back (decoded flux in the companion region /
#                  central flux);
#   central resid. (central - K1'(scene)) x sqrt(weight), inside the central mask only;
#   scene - K1'    (scene - K1'(scene)) x sqrt(weight): what K1' leaves = the companion if it deblends;
#   K1'(masked)    K1''s decoding of the masked central (its D1-like input);
#   K1(scene)      the original K1 (D1 only, not trained on blends) on the same scene: the control.
# Galaxies (v2: the first gallery showed tiny faint pairs on the whole stamp and a chi2 diluted by the sky): centrals
# with S/N >= --min-snr in a 10 px aperture; half with the brightest companions (companion / central flux in the
# hrdata masks) inside the zoom, half at random, from a random pool of the val split. Light: a few hundred
# encodings, runs on the CPU of a login node (reading the pool from Lustre dominates: ~1 s per galaxy).
# Writes <deblend>/diagnostics/k1d_gallery/k1d_gallery_p<k>.png (6 rows per page) and gallery.json (rows, metrics).
# Usage: JAX_PLATFORMS=cpu python scripts/inspect/k1d_gallery.py <ML config> [--k1d dbl4_k1d] [--n 12] [--pool 200]
#        [--min-snr 30]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

T0 = time.time()
PER_PAGE = 6
CROP = 24          # zoom: the central 2 CROP + 1 px of the stamp (4.9" at 0.1")
APER = 10          # aperture radius (px) of the central S/N and of the chi2


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def _n(v):
    from keras import ops
    return np.asarray(ops.convert_to_numpy(v))


def load_items(cfg, rows, chunk=64):
    # scene / central / companion arrays (hrdata) and the two encoder inputs (scene, masked central) of the rows
    from dp2_cutouts.deblend import data
    a = data.D2Batches(cfg, "val", chunk, False, indices=rows, fields=("euclid",), hr=True)
    b = data.D2Batches(cfg, "val", chunk, False, indices=rows, fields=("euclid",))
    keys = ("scene", "scene_w", "c", "c_w", "r", "r_w", "in_s", "in_m")
    out, got = {k: [] for k in keys}, []
    for i in range(len(a)):
        xa, _ = a[i]
        xb, _ = b[i]
        assert np.array_equal(a.rows(i), b.rows(i))
        got.append(np.asarray(a.rows(i)))
        for k in ("scene", "scene_w", "c", "c_w", "r", "r_w"):
            out[k].append(np.asarray(xa[f"e_{k}"])[..., 0])
        out["in_s"].append(np.asarray(xa["e_in"]))
        out["in_m"].append(np.asarray(xb["e_in"]))
    out = {k: np.concatenate(v) for k, v in out.items()}
    out["rows"] = np.concatenate(got)
    return out


def radius(shape):
    n = shape[-1]
    y, x = np.mgrid[:n, :n]
    return np.hypot(x - (n - 1) / 2, y - (n - 1) / 2)


def central_snr(it):
    # S/N of the central in the aperture (target pixels with weight)
    m = (it["c_w"] > 0) & (radius(it["c"].shape) <= APER)
    f = (it["c"] * m).sum((1, 2))
    v = np.where(m, 1 / np.where(it["c_w"] > 0, it["c_w"], 1.0), 0.0).sum((1, 2))
    return f / np.sqrt(np.maximum(v, 1e-30))


def pick(it, n, seed=0, min_snr=30.0):
    # among the centrals with S/N >= min_snr: half the brightest companions inside the zoom, half at random
    fc = (it["c"] * (it["c_w"] > 0)).sum((1, 2))
    fr = (it["r"] * (it["r_w"] > 0)).sum((1, 2))
    ratio = fr / np.maximum(np.abs(fc), 1e-12)
    snr = central_snr(it)
    rad = radius(it["c"].shape)
    near = np.array([bool((rad[m] <= CROP - 2).any()) for m in it["r_w"] > 0])
    ok = np.isfinite(ratio) & ((it["c_w"] > 0).sum((1, 2)) > 0) & (snr >= min_snr)
    good = np.flatnonzero(ok & near)
    top = good[np.argsort(-ratio[good])][:n // 2]
    rest = np.setdiff1d(np.flatnonzero(ok), top)
    rnd = np.random.default_rng(seed).choice(rest, min(n - len(top), len(rest)), replace=False)
    note(f"{int(ok.sum())} centrals with S/N >= {min_snr:g} ({int((ok & near).sum())} with the companion in the zoom)")
    return np.concatenate([top, np.sort(rnd)]).astype(int), ratio, snr


def decode(cfg, run_dir, it, dl, se, n_e):
    from dp2_cutouts.deblend import infer, train
    enc = train.load_k1_encoder(cfg, run_dir, dl)
    dec = train.load_decoder(run_dir / "decoder_best.weights.h5", n_e, 1, dl)
    out = {}
    for tag in ("s", "m"):
        mu = np.concatenate([_n(enc(it[f"in_{tag}"][i:i + 64], training=False)[0])
                             for i in range(0, len(it[f"in_{tag}"]), 64)])
        out[tag] = infer.decode_flat(dec, mu, se)[..., 0]
    return out


def metrics(it, v):
    # chi2 per pixel inside the aperture (over the whole stamp, mostly sky, it is ~0.43 everywhere) and the companion
    # flux put back
    w, cw, rw = it["c_w"], it["c_w"] > 0, it["r_w"] > 0
    ap = cw & (radius(it["c"].shape) <= APER)
    npx = np.maximum(ap.sum((1, 2)), 1)
    chi2 = (w * ap * (it["c"] - v) ** 2).sum((1, 2)) / npx
    comp = (v * rw).sum((1, 2)) / np.maximum(np.abs((it["c"] * cw).sum((1, 2))), 1e-12)
    return chi2, comp


def figure(it, dec, ratio, snr, sel, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    cols = ["scene as K1' sees it", "central target", "K1'(scene)", "central - K1'(scene) [σ]",
            "scene - K1'(scene) [σ]", "K1'(masked central)", "K1(scene), control"]
    fig, axs = plt.subplots(len(sel), len(cols), figsize=(2.3 * len(cols), 2.5 * len(sel)), squeeze=False)
    for r, i in enumerate(sel):
        sw = it["scene_w"][i]
        n = sw.shape[-1]
        c0 = (n - 1) // 2
        z = slice(max(c0 - CROP, 0), c0 + CROP + 1)
        sig = float(np.median(1 / np.sqrt(sw[sw > 0]))) if (sw > 0).any() else 1.0
        st = lambda im: np.arcsinh(im / (3 * sig))[z, z]  # noqa: E731
        zw = sw[z, z] > 0
        vmax = float(np.percentile(st(it["scene"][i])[zw], 99.9)) if zw.any() else 1.0
        img = dict(vmin=-0.5, vmax=max(vmax, 1.0), cmap="gray_r", origin="lower")
        res = dict(vmin=-5, vmax=5, cmap="RdBu_r", origin="lower")
        cen = np.where(it["c_w"][i] > 0, it["c"][i], np.nan)
        rc = np.where(it["c_w"][i] > 0, (it["c"][i] - dec["K1'"]["s"][i]) * np.sqrt(it["c_w"][i]), np.nan)[z, z]
        rs = np.where(sw > 0, (it["scene"][i] - dec["K1'"]["s"][i]) * np.sqrt(sw), np.nan)[z, z]
        panels = [(st(np.where(sw > 0, it["scene"][i], np.nan)), img), (st(cen), img), (st(dec["K1'"]["s"][i]), img),
                  (rc, res), (rs, res), (st(dec["K1'"]["m"][i]), img)]
        panels.append((st(dec["K1"]["s"][i]), img) if "K1" in dec else (np.full_like(rc, np.nan), img))
        for c, (im, kw) in enumerate(panels):
            ax = axs[r, c]
            ax.imshow(im, **kw)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=8)
        ax0 = axs[r, 0]
        if (it["r_w"][i][z, z] > 0).any():
            ax0.contour(it["r_w"][i][z, z] > 0, levels=[0.5], colors="orange", linewidths=0.9)
        ax0.add_patch(Circle(((n - 1) / 2 - z.start,) * 2, APER, fill=False, ec="C0", lw=0.7, ls="--"))
        ax0.set_ylabel(f"row {int(it['rows'][i])}, S/N {snr[i]:.0f}\ncompanion/central {ratio[i]:.2f}", fontsize=7)
        for c, (name, tag) in ((2, ("K1'", "s")), (5, ("K1'", "m")), (6, ("K1", "s"))):
            if name in dec:
                chi2, comp = dec[name]["metrics_" + tag]
                axs[r, c].text(0.03, 0.03, f"χ² {chi2[i]:.2f}\ncomp. {comp[i]:+.2f}", transform=axs[r, c].transAxes,
                               fontsize=7, color="C3", va="bottom")
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(cfg, k1d="dbl4_k1d", n=12, pool=200, out=None, seed=0, min_snr=30.0):
    from dp2_cutouts.deblend import data, train
    d = Path(out or data.deblend_dir(cfg) / "diagnostics" / "k1d_gallery")
    d.mkdir(parents=True, exist_ok=True)
    note("D2 val rows")
    rows = np.asarray(data.D2Batches(cfg, "val", 64, False, fields=("euclid",)).rows_all, np.int64)
    rows = np.sort(np.random.default_rng(seed).choice(rows, min(int(pool), len(rows)), replace=False))
    note(f"reading {len(rows)} scenes")
    it = load_items(cfg, rows)
    note(f"{len(it['rows'])} D2 val galaxies read")
    sel, ratio, snr = pick(it, int(n), seed, min_snr)
    if not len(sel):
        raise SystemExit(f"no central with S/N >= {min_snr:g} in the pool: lower --min-snr or raise --pool")
    it = {k: v[sel] for k, v in it.items()}
    ratio, snr = ratio[sel], snr[sel]
    n_r, b_r, n_e = train.sizes(cfg)
    dl = int(cfg["deblend"]["latent_dim"])
    se = np.asarray(data.load_norm_stats(cfg)["euclid"]["scale"], np.float32)
    root = train.run_dir(cfg, "k1").parent
    dec = {}
    for name, rd in (("K1'", root / k1d), ("K1", root / cfg["deblend"]["runs"]["k1"])):
        if not (rd / "decoder_best.weights.h5").exists():
            note(f"{name}: no weights in {rd}, skipped")
            continue
        note(f"{name}: encoding / decoding ({rd.name})")
        dec[name] = decode(cfg, rd, it, dl, se, n_e)
        dec[name]["metrics_s"] = metrics(it, dec[name]["s"])
        dec[name]["metrics_m"] = metrics(it, dec[name]["m"])
        note(f"{name}: chi2 (aperture) median scene / masked {np.median(dec[name]['metrics_s'][0]):.3f} / "
             f"{np.median(dec[name]['metrics_m'][0]):.3f}, companion flux {np.median(dec[name]['metrics_s'][1]):+.3f}"
             f" / {np.median(dec[name]['metrics_m'][1]):+.3f}")
    if "K1'" not in dec:
        raise SystemExit(f"no K1' weights in {root / k1d}")
    pages = []
    for p in range(0, len(sel), PER_PAGE):
        path = d / f"k1d_gallery_p{p // PER_PAGE + 1}.png"
        figure(it, dec, ratio, snr, np.arange(p, min(p + PER_PAGE, len(sel))), path,
               f"K1' ({k1d}) on whole VIS blends, D2 val, central S/N >= {min_snr:g} (first {n // 2}: brightest "
               f"companions of {len(rows)}, then random); zoom {2 * CROP + 1} px; orange: companion region, dashed: "
               f"chi2 aperture; blank: pixels K1' does not see")
        pages.append(str(path))
        note(f"-> {path}")
    summary = dict(k1d=k1d, rows=[int(r) for r in it["rows"]], companion_over_central=[float(x) for x in ratio],
                   central_snr=[float(x) for x in snr], pages=pages)
    for name, v in dec.items():
        for tag in ("s", "m"):
            chi2, comp = v[f"metrics_{tag}"]
            summary[f"{name} {'scene' if tag == 's' else 'masked'}"] = dict(chi2=[float(x) for x in chi2],
                                                                            companion_flux=[float(x) for x in comp])
    (d / "gallery.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    note("start (imports)")
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--k1d", default="dbl4_k1d")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--pool", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-snr", type=float, default=30.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.k1d, a.n, a.pool, a.out, a.seed, a.min_snr)


if __name__ == "__main__":
    main()
