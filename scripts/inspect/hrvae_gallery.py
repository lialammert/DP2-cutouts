# hrvae_gallery.py
# Anna Preto
# AstroDeep Project
# HR-VAE Stage 1A (2026-12-01): reconstructions of the best checkpoint of a run (hr_1a by default; it may still be
# training: the *_best weights of the last improving epoch), posterior means (z_c = mu_c, then z_r = mu_r given z_c),
# on D2 val blends (the closest separations, then around the median) and D1 val galaxies. Per example: the scene E (as
# the training reads it: foreign sources replaced by sky), E_c^ + E_r^, the normalised residual (E - E_c^ - E_r^)
# sqrt(W), the central target (M_c) and E_c^, the residual target (M_r) and E_r^. CPU, a few minutes.
# Usage: python scripts/inspect/hrvae_gallery.py <ML config> [--n-d2 8] [--n-d1 4] [--run hr_1a]

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ab_common as ac  # noqa: E402


def main():
    from keras import ops

    from dp2_cutouts.deblend import data, geometry, hrdata, train
    from dp2_cutouts.deblend.models import HRVAE1AModel, hr1a_options
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--n-d2", type=int, default=8)
    ap.add_argument("--n-d1", type=int, default=4)
    ap.add_argument("--run")
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, [f"deblend.runs.hr1a={a.run}"] if a.run else [])
    rd = train.run_dir(cfg, "hr1a")
    s = json.loads((rd / "run.json").read_text())["settings"]
    m = s["model"]
    n_e = int(cfg["euclid"]["stamp_px"])
    se = data.load_norm_stats(cfg)["euclid"]["scale"]
    model = HRVAE1AModel(n_e, se, s["d"], int(m.get("d_r", 32)), proj=int(m.get("embed_proj", 128)),
                         tau=float(m.get("tau", 1.0)), positive=bool(m.get("positive_output", False)), **hr1a_options(m))
    cols = tuple(dict.fromkeys(data.train_columns(cfg, "d2") + geometry.D2_COLUMNS +
                               ("euclid_subpixel_dx", "euclid_subpixel_dy")))
    d2 = data.D2Batches(cfg, "val", 4, False, fields=(), meta_columns=cols, hr=True)
    meta = d2.st.meta
    rows = np.asarray(d2.rows_all, int)
    comp = d2.comp_xy[rows]
    c = (n_e - 1) / 2
    sep = np.hypot(comp[:, 0] - c, comp[:, 1] - c) * float(cfg["euclid"]["pixel_scale"])
    o = np.argsort(sep)
    k = a.n_d2 // 2
    pick = np.concatenate([o[:k], o[len(o) // 2:len(o) // 2 + a.n_d2 - k]])
    d2b = data.D2Batches(cfg, "val", len(pick), False, fields=(), meta_columns=cols, hr=True,
                         indices=np.sort(rows[pick]))
    x2, _ = d2b[0]
    d1 = data.D1Batches(cfg, "val", a.n_d1, False, fields=("euclid",), meta_columns=data.train_columns(cfg, "d1"),
                        hr=True)
    x1, _ = d1[0]
    x = {f"d2_{k_}": v for k_, v in x2.items()}
    x.update({f"d1_{k_}": v for k_, v in x1.items()})
    for h, n in (("d2", len(pick)), ("d1", a.n_d1)):
        x[f"{h}_eps_c"] = np.zeros((n, s["d"]), np.float32)
        x[f"{h}_eps_r"] = np.zeros((n, int(m.get("d_r", 32))), np.float32)
    model(x)
    for name in ("enc_c", "enc_r", "dec_c", "dec_r"):
        getattr(model, name).load_weights(str(rd / f"{name}_best.weights.h5"))
    out = model(x, training=False)
    best = json.loads((rd / "best.json").read_text()) if (rd / "best.json").exists() else {}
    plt = ac.style(False)
    cols_t = ["encoder input", "E_c^ + E_r^", "(E - model) / sigma", "central target", "E_c^", "residual target", "E_r^"]
    ex = [("d2", i) for i in range(len(pick))] + [("d1", i) for i in range(a.n_d1)]
    fig, axs = plt.subplots(len(ex), 7, figsize=(11.5, 1.7 * len(ex)), squeeze=False)
    for r_, (h, i) in enumerate(ex):
        g = lambda k_: np.asarray(ops.convert_to_numpy(out[f"{k_}_{h}"]))[i, ..., 0]  # noqa: E731
        E, W = x[f"{h}_e_scene"][i, ..., 0], x[f"{h}_e_scene_w"][i, ..., 0]
        ec, er = g("ec"), g("er")
        sig = float(np.median(1 / np.sqrt(W[W > 0]))) if (W > 0).any() else 1.0
        top = max(float(np.percentile(E, 99.9)), 5 * sig)
        stv = lambda img: ac.asinh_stretch(img, top, max(top / 30, sig))  # noqa: E731
        res = np.where(W > 0, (E - ec - er) * np.sqrt(np.maximum(W, 0)), 0)
        # the encoders' input (foreign sources replaced by sky; GPU normalisation on Jean Zay: channel 0 = flux)
        imgs = [(stv(x[f"{h}_e_in"][i, ..., 0]), "gray_r", None), (stv(ec + er), "gray_r", None), (res, "RdBu_r", (-5, 5)),
                (stv(np.where(x[f"{h}_e_c_w"][i, ..., 0] > 0, x[f"{h}_e_c"][i, ..., 0], np.nan)), "gray_r", None),
                (stv(ec), "gray_r", None),
                (stv(np.where(x[f"{h}_e_r_w"][i, ..., 0] > 0, x[f"{h}_e_r"][i, ..., 0], np.nan)), "gray_r", None),
                (stv(er), "gray_r", None)]
        for j, (img, cm, lim) in enumerate(imgs):
            ax = axs[r_, j]
            ax.imshow(img, origin="lower", cmap=cm, vmin=None if lim is None else lim[0],
                      vmax=None if lim is None else lim[1])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_ == 0:
                ax.set_title(cols_t[j], fontsize=7)
        lab = f"D2 sep {sep[pick[i]]:.2f}\"" if h == "d2" else "D1"
        axs[r_, 0].set_ylabel(lab, fontsize=6)
    fig.text(0.01, 0.002, f"run {rd.name}, best checkpoint {best.get('epoch', '?')} ({best.get('monitor', '')} "
             f"{best.get('value', float('nan')):.4g}); posterior means; residual on +-5 sigma; masked target pixels blank",
             fontsize=6)
    fig.tight_layout()
    f = data.deblend_dir(cfg) / "diagnostics" / "hrvae_masks" / "figures" / f"hrvae_gallery_{rd.name}.png"
    fig.savefig(f, dpi=120)
    print(f"-> {f}")


if __name__ == "__main__":
    main()
