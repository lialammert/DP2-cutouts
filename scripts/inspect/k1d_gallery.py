# k1d_gallery.py
# Anna Preto
# AstroDeep Project
# Gallery of K1''s Euclid "deblending" (2026-12-02, Anna: see what K1' does with a whole VIS blend). On D2 val
# galaxies, per row (VIS, one arcsinh stretch per row from the scene's noise):
#   scene          the whole VIS blend, K1''s input (foreign sources sky-filled), contours: central mask (white) and
#                  companion region (orange), the hrdata masks (weights only, never an input);
#   central        the masked central target (observation inside the central mask, sky blocks elsewhere);
#   K1'(scene)     K1''s VIS decoding of the scene latent (posterior mean): chi2 per valid pixel against the central
#                  target, and the companion flux it puts back (decoded flux in the companion region / central flux);
#   central resid. (central - K1'(scene)) x sqrt(weight), inside the central mask only;
#   scene - K1'    (scene - K1'(scene)) x sqrt(weight) over the whole stamp: what K1' leaves = the companion if it
#                  deblends;
#   K1'(masked)    K1''s decoding of the masked central (its D1-like input);
#   K1(scene)      the original K1 (D1 only, not trained on blends) on the same scene: the control.
# Galaxies: half with the brightest companions (companion / central flux in the hrdata masks), half at random, from a
# random pool of the val split. Light: a few hundred encodings, runs on the CPU of a login node.
# Writes <deblend>/diagnostics/k1d_gallery/k1d_gallery_p<k>.png (6 rows per page) and gallery.json (rows, metrics).
# Usage: JAX_PLATFORMS=cpu python scripts/inspect/k1d_gallery.py <ML config> [--k1d dbl4_k1d] [--n 12] [--pool 200]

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


def pick(it, n, seed=0):
    # half the brightest companions, half at random among the others
    fc = (it["c"] * (it["c_w"] > 0)).sum((1, 2))
    fr = (it["r"] * (it["r_w"] > 0)).sum((1, 2))
    ratio = fr / np.maximum(np.abs(fc), 1e-12)
    ok = np.flatnonzero(np.isfinite(ratio) & ((it["c_w"] > 0).sum((1, 2)) > 0))
    top = ok[np.argsort(-ratio[ok])][:n // 2]
    rest = np.setdiff1d(ok, top)
    rnd = np.random.default_rng(seed).choice(rest, min(n - len(top), len(rest)), replace=False)
    return np.concatenate([top, np.sort(rnd)]), ratio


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
    w, cw, rw = it["c_w"], it["c_w"] > 0, it["r_w"] > 0
    npx = np.maximum(cw.sum((1, 2)), 1)
    chi2 = (w * (it["c"] - v) ** 2).sum((1, 2)) / npx
    comp = (v * rw).sum((1, 2)) / np.maximum(np.abs((it["c"] * cw).sum((1, 2))), 1e-12)
    return chi2, comp


def figure(it, dec, ratio, sel, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["scene (K1' input)", "central target", "K1'(scene)", "central - K1'(scene) [σ]", "scene - K1'(scene) [σ]",
            "K1'(masked central)", "K1(scene), control"]
    fig, axs = plt.subplots(len(sel), len(cols), figsize=(2.3 * len(cols), 2.4 * len(sel)), squeeze=False)
    for r, i in enumerate(sel):
        sw = it["scene_w"][i]
        sig = float(np.median(1 / np.sqrt(sw[sw > 0]))) if (sw > 0).any() else 1.0
        st = lambda im: np.arcsinh(im / (3 * sig))  # noqa: E731
        vmax = float(np.percentile(st(it["scene"][i])[sw > 0], 99.7)) if (sw > 0).any() else 1.0
        img = dict(vmin=-0.5, vmax=max(vmax, 1.0), cmap="gray_r", origin="lower")
        res = dict(vmin=-5, vmax=5, cmap="RdBu_r", origin="lower")
        cen = np.where(it["c_w"][i] > 0, it["c"][i], np.nan)
        rc = np.where(it["c_w"][i] > 0, (it["c"][i] - dec["K1'"]["s"][i]) * np.sqrt(it["c_w"][i]), np.nan)
        rs = np.where(sw > 0, (it["scene"][i] - dec["K1'"]["s"][i]) * np.sqrt(sw), np.nan)
        panels = [(st(it["scene"][i]), img), (st(cen), img), (st(dec["K1'"]["s"][i]), img), (rc, res), (rs, res),
                  (st(dec["K1'"]["m"][i]), img)]
        panels.append((st(dec["K1"]["s"][i]), img) if "K1" in dec else (np.full_like(rc, np.nan), img))
        for c, (im, kw) in enumerate(panels):
            ax = axs[r, c]
            ax.imshow(im, **kw)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=8)
        ax0 = axs[r, 0]
        ax0.contour(it["c_w"][i] > 0, levels=[0.5], colors="w", linewidths=0.6)
        ax0.contour(it["r_w"][i] > 0, levels=[0.5], colors="orange", linewidths=0.6)
        ax0.set_ylabel(f"row {int(it['rows'][i])}\ncompanion/central {ratio[i]:.2f}", fontsize=7)
        for c, (name, tag) in ((2, ("K1'", "s")), (5, ("K1'", "m")), (6, ("K1", "s"))):
            if name in dec:
                chi2, comp = dec[name]["metrics_" + tag]
                axs[r, c].text(0.02, 0.02, f"χ² {chi2[i]:.2f}\ncomp. {comp[i]:+.2f}", transform=axs[r, c].transAxes,
                               fontsize=7, color="C3", va="bottom")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(cfg, k1d="dbl4_k1d", n=12, pool=200, out=None, seed=0):
    from dp2_cutouts.deblend import data, train
    d = Path(out or data.deblend_dir(cfg) / "diagnostics" / "k1d_gallery")
    d.mkdir(parents=True, exist_ok=True)
    note("D2 val rows")
    rows = np.asarray(data.D2Batches(cfg, "val", 64, False, fields=("euclid",)).rows_all, np.int64)
    rows = np.sort(np.random.default_rng(seed).choice(rows, min(int(pool), len(rows)), replace=False))
    note(f"reading {len(rows)} scenes")
    it = load_items(cfg, rows)
    note(f"{len(it['rows'])} D2 val galaxies read")
    sel, ratio = pick(it, int(n), seed)
    it = {k: v[sel] for k, v in it.items()}
    ratio = ratio[sel]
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
        note(f"{name}: chi2 median scene / masked {np.median(dec[name]['metrics_s'][0]):.3f} / "
             f"{np.median(dec[name]['metrics_m'][0]):.3f}, companion flux {np.median(dec[name]['metrics_s'][1]):+.3f}"
             f" / {np.median(dec[name]['metrics_m'][1]):+.3f}")
    if "K1'" not in dec:
        raise SystemExit(f"no K1' weights in {root / k1d}")
    pages = []
    for p in range(0, len(sel), PER_PAGE):
        path = d / f"k1d_gallery_p{p // PER_PAGE + 1}.png"
        figure(it, dec, ratio, np.arange(p, min(p + PER_PAGE, len(sel))), path,
               f"K1' ({k1d}) on whole VIS blends, D2 val (rows 1-{n // 2}: brightest companions of {len(rows)}, "
               f"then random)")
        pages.append(str(path))
        note(f"-> {path}")
    summary = dict(k1d=k1d, rows=[int(r) for r in it["rows"]], companion_over_central=[float(x) for x in ratio],
                   pages=pages)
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
    ap.add_argument("--out")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.k1d, a.n, a.pool, a.out, a.seed)


if __name__ == "__main__":
    main()
