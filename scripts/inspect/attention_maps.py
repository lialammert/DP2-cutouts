# attention_maps.py
# Anna Preto
# AstroDeep Project
# Attention of B-Attention / B-Attention-CLIP (2026-12-03, Anna): where does the central query look in the Rubin blend?
# On the D2 val galaxies of an evaluation cache (positions of the target and of its companion in the Rubin stamp,
# ab_predict's pos_t_r / pos_p_r):
#   numbers  for every galaxy and model: the attention weight (64 tokens of the 8 x 8 map, each 59 / 8 ~ 7.4 Rubin px)
#            on the 3 x 3 tokens around the target and around the companion, the entropy (over log 64), the share of
#            galaxies whose companion region gets more weight than the target's; medians overall, for bright
#            companions (contrast >= 0.6, from the shapes file when there) and for tight pairs (separation < 1");
#   figures  the Rubin i image (arcsinh), each model's attention map (bilinear, 59 x 59) over it, the target (+) and
#            the companion (x): n_random galaxies drawn at random and n_hard drawn at random among the bright or
#            tight pairs (never chosen on the result), one row per galaxy.
# Writes <out>/attention_maps.json and attention_maps_p<k>.png.
# Usage: python scripts/inspect/attention_maps.py <ML config> --runs NAME=RUN,NAME=RUN --cache DIR_AB_PREDICT
#        [--n-random 12] [--n-hard 12] [--out DIR] [--set KEY=VALUE]

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402

T0 = time.time()


def note(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def region_mass(a, xy, n_px, r=1):
    # a (B, side*side), xy (B, 2) Rubin px -> attention weight on the (2r+1)^2 tokens around each position
    side = int(round(np.sqrt(a.shape[1])))
    A = a.reshape(len(a), side, side)
    out = np.full(len(a), np.nan)
    for i, (x, y) in enumerate(xy):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        tx = int(np.clip(np.floor(x / n_px * side), 0, side - 1))
        ty = int(np.clip(np.floor(y / n_px * side), 0, side - 1))
        out[i] = A[i, max(0, ty - r):ty + r + 1, max(0, tx - r):tx + r + 1].sum()
    return out


def run(cfg, runs, cache, n_random=12, n_hard=12, out=None, seed=0, chunk=64):
    from keras import ops

    from dp2_cutouts.deblend import data, train
    od = Path(out or Path(data.deblend_dir(cfg)) / "diagnostics" / "attention_maps")
    od.mkdir(parents=True, exist_ok=True)
    c = np.load(ac.cache_path(cache, "d2", "val"))
    rows = c["rows"].astype(np.int64)
    pt, pp = c["pos_t_r"].astype(float), c["pos_p_r"].astype(float)
    n_r, b_r, _ = train.sizes(cfg)
    sep = np.hypot(*(pp - pt).T) * 0.2
    contrast = np.full(len(rows), np.nan)
    sh = Path(data.deblend_dir(cfg)) / "diagnostics" / "psf_bench" / "eval" / "shapes_eval_B16F.npz"
    if sh.exists():
        z = np.load(sh)
        if "d2_val__contrast" in z.files and np.array_equal(z["d2_val__rows"], rows):
            contrast = z["d2_val__contrast"].astype(float)
    ds = data.D2Batches(cfg, "val", chunk, False, indices=rows, fields=("blend",))
    X, C, F, R = [], [], [], []
    for i in range(len(ds)):
        x, _ = ds[i]
        X.append(np.asarray(x["x_in"], np.float32))
        C.append(None if x.get("x_psf") is None else np.asarray(x["x_psf"], np.float32))
        F.append(np.asarray(x["x_flux"], np.float32)[..., ac.IB])
        R.append(np.asarray(ds.rows(i), np.int64))
    assert np.array_equal(np.concatenate(R), rows)
    img = np.concatenate(F)
    root = train.run_dir(cfg, "B").parent
    d = int(cfg["deblend"]["latent_dim"])
    res = dict(n=int(len(rows)), models={})
    att = {}
    for name, rn in runs.items():
        rd = root / rn
        s = json.loads((rd / "run.json").read_text())["settings"]
        st = train.load_student(cfg, "B", rd, d, s)
        if not hasattr(st, "embed"):
            note(f"{name}: no attention in {rd}, skipped")
            continue
        a = np.concatenate([np.asarray(ops.convert_to_numpy(st.embed(X[i], None if C[i] is None else C[i])[2]))
                            for i in range(len(X))])
        att[name] = a
        mt, mc = region_mass(a, pt, n_r), region_mass(a, pp, n_r)
        ent = -np.sum(a * np.log(a + 1e-12), 1) / np.log(a.shape[1])
        bright, tight = contrast >= 0.6, sep < 1.0
        summ = lambda s_: dict(n=int(s_.sum()), target_mass_median=float(np.nanmedian(mt[s_])),  # noqa: E731
                               companion_mass_median=float(np.nanmedian(mc[s_])),
                               companion_over_target_share=float(np.nanmean((mc > mt)[s_])),
                               entropy_median=float(np.median(ent[s_]))) if s_.any() else dict(n=0)
        res["models"][name] = dict(all=summ(np.ones(len(rows), bool)), bright=summ(bright), tight=summ(tight))
        note(f"{name}: " + json.dumps(res["models"][name]["all"]))
    if not att:
        (od / "attention_maps.json").write_text(json.dumps(res, indent=1))
        return res
    rng = np.random.default_rng(seed)
    pick_r = rng.choice(len(rows), min(int(n_random), len(rows)), replace=False)
    hard = np.flatnonzero((contrast >= 0.6) | (sep < 1.0))
    hard = np.setdiff1d(hard, pick_r)
    pick_h = rng.choice(hard, min(int(n_hard), len(hard)), replace=False) if len(hard) else np.array([], int)
    picks = [(int(i), "random") for i in pick_r] + [(int(i), "hard") for i in pick_h]
    res["figure_rows"] = [dict(row=int(rows[i]), kind=k, sep_arcsec=float(sep[i]),
                               contrast=float(contrast[i])) for i, k in picks]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import zoom
    names = list(att)
    per = 6
    for pg in range(0, len(picks), per):
        sub = picks[pg:pg + per]
        fig, axes = plt.subplots(len(sub), 1 + len(names), figsize=(2.6 * (1 + len(names)), 2.6 * len(sub)),
                                 squeeze=False)
        for r_, (i, kind) in enumerate(sub):
            im = img[i]
            s99 = float(np.percentile(np.abs(im), 99)) or 1.0
            show = np.arcsinh(im / (0.1 * s99))
            for c_, nm in enumerate([None] + names):
                ax = axes[r_, c_]
                ax.imshow(show, origin="lower", cmap="gray")
                if nm is not None:
                    sd = int(round(np.sqrt(att[nm].shape[1])))
                    A = att[nm][i].reshape(sd, sd)
                    ax.imshow(zoom(A, n_r / float(sd), order=1), origin="lower", cmap="magma", alpha=0.55,
                              extent=(-0.5, n_r - 0.5, -0.5, n_r - 0.5))
                ax.plot(*pt[i], "+", color="cyan", ms=9)
                ax.plot(*pp[i], "x", color="lime", ms=8)
                ax.set_xticks([])
                ax.set_yticks([])
                if r_ == 0:
                    ax.set_title("Rubin i" if nm is None else nm, fontsize=9)
                if c_ == 0:
                    ax.set_ylabel(f"{kind} row {int(rows[i])}\nsep {sep[i]:.2f}\" c {contrast[i]:.2f}", fontsize=7)
        fig.tight_layout()
        fig.savefig(od / f"attention_maps_p{pg // per + 1}.png", dpi=110)
        plt.close(fig)
    (od / "attention_maps.json").write_text(json.dumps(res, indent=1, default=float))
    note(f"-> {od / 'attention_maps.json'}")
    return res


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--runs", required=True, help="NAME=RUN,NAME=RUN")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n-random", type=int, default=12)
    ap.add_argument("--n-hard", type=int, default=12)
    ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    run(MLConfig.load(a.config, a.set), dict(p.split("=", 1) for p in a.runs.split(",")), a.cache, a.n_random,
        a.n_hard, a.out)


if __name__ == "__main__":
    main()
