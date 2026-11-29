# arch_cost.py
# Anna Preto
# AstroDeep Project
# Parameters and multiply-accumulates per galaxy of every network of the deblending campaign, in the dbl2
# architecture (conv: ConvEmbedder) and the dbl3 one (flat8 backbones, 2026-11-29), at the real stamp sizes of the
# config (Rubin 59 x 59 x 6 + 18 PSF scalars, Euclid VIS 119 x 119 x 2). No data, no weights, no GPU.
# MACs: every Conv2D (out_h x out_w x k_h x k_w x c_in x c_out), Conv2DTranspose (in_h x in_w x k_h x k_w x c_in x
# c_out) and Dense (in x out) met in one forward pass of one example, recorded by wrapping their call (activations,
# biases, the input normalisation and the crops left out). CFM: one evaluation of the velocity field (a sample costs
# nfe of them); Run A: one dropout draw of the head (the backbone runs once per galaxy).
# Usage: python scripts/inspect/arch_cost.py config/ml_jeanzay.yaml [--out cost.json]

import argparse
import json

import numpy as np


def count(fn):
    # (MACs per example, per layer kind) of fn() run on a batch of one.
    from keras import layers
    rec = []
    classes = (layers.Conv2D, layers.Conv2DTranspose, layers.Dense)
    orig = {c: c.call for c in classes}

    def wrap(c):
        def call(self, x, *a, **k):
            y = orig[c](self, x, *a, **k)
            rec.append((c, tuple(x.shape), tuple(y.shape), self))
            return y
        return call

    for c in classes:
        c.call = wrap(c)
    try:
        fn()
    finally:
        for c in classes:
            c.call = orig[c]
    macs = 0
    for c, xs, ys, lay in rec:
        if c is layers.Dense:
            macs += int(np.prod(xs[1:])) * int(lay.units)
        else:
            kh, kw, ci, co = (int(v) for v in lay.kernel.shape) if c is layers.Conv2D else \
                (int(lay.kernel.shape[0]), int(lay.kernel.shape[1]), int(lay.kernel.shape[3]), int(lay.kernel.shape[2]))
            sp = ys[1] * ys[2] if c is layers.Conv2D else xs[1] * xs[2]
            macs += int(sp) * kh * kw * ci * co
    return macs


class StudentPart:
    # The parameters of C2's student alone: the shared Rubin backbone and the student head.
    def __init__(self, br):
        self.br = br

    def count_params(self):
        return int(self.br.r_embed.count_params() + self.br.s_head.count_params())


def networks(cfg, arch):
    # {name: (keras model, forward on one example)} in the given embedder architecture.
    from keras import ops

    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.cfm import VelocityField
    from dp2_cutouts.deblend.layers import ConvDecoder
    from dp2_cutouts.deblend.models import C2Branches, CFMStudent, ImageEncoder, JointEncoder, RubinBlendRegressor
    n_r, b_r, n_e = train.sizes(cfg)
    d = int(cfg["deblend"]["latent_dim"])
    nc = data.n_cond(cfg)
    dm = cfg["deblend"]
    r = ops.zeros((1, n_r, n_r, b_r))
    e = ops.zeros((1, n_e, n_e, 2))
    c = ops.zeros((1, nc)) if nc else None
    out = {}
    flat = arch == "flat8"
    k1 = ImageEncoder(d, arch=arch, side="euclid", proj=128 if flat else 0, name="encoder")
    out["K1 encoder"] = (k1, lambda: k1(e))
    rv = ImageEncoder(d, arch=arch, side="rubin", name="encoder")
    out["Rubin VAE encoder (linear head)"] = (rv, lambda: rv(r, cond=c))
    a = RubinBlendRegressor(d, int(dm["A"].get("embed", 128)), float(dm["A"].get("dropout", 0.1)), arch)
    out["A student (one draw)"] = (a, lambda: a(r, cond=c))
    b = CFMStudent(d, int(dm["B"].get("context", 128)), tuple(dm["B"].get("hidden", [128, 128])), None,
                   int(dm["B"].get("time_dim", 0)), arch)
    out["B / C3 context"] = (b.context, lambda: b.context(r, cond=c))
    j = JointEncoder(d, int(dm["c1"].get("embed", 128)), tuple(dm["c1"].get("fusion", [256])), 0, arch)
    out["C1 encoder"] = (j, lambda: j(r, e, cond=c))
    br = C2Branches(d, int(dm["c2"].get("embed", 128)), tuple(dm["c2"].get("fusion", [256])), arch)
    out["C2 branches (student + teacher)"] = (br, lambda: br(r, e, cond=c))
    out["C2 student s(z|X)"] = (StudentPart(br), lambda: br.student(r, cond=c))
    if arch == "conv":          # unchanged by dbl3: counted once
        f = VelocityField(d, tuple(dm["B"].get("hidden", [128, 128])), int(dm["B"].get("time_dim", 0)))
        ctx = int(dm["B"].get("context", 128)) + (nc or 0)
        out["CFM velocity field (one evaluation)"] = (f, lambda: f(ops.zeros((1, d)), ops.zeros((1, 1)),
                                                                   ops.zeros((1, ctx))))
        dr = ConvDecoder(n_r, b_r)
        out["Rubin decoder (Rubin VAE, K2, C1 dec_r)"] = (dr, lambda: dr(ops.zeros((1, d)), cond=c))
        de = ConvDecoder(n_e, 1)
        out["VIS decoder (K1, C1 dec_e)"] = (de, lambda: de(ops.zeros((1, d))))
    return out


def run(cfg):
    res = {}
    for arch in ("conv", "flat8"):
        for name, (m, fn) in networks(cfg, arch).items():
            fn()                                         # builds
            macs = count(fn)
            res.setdefault(name, {})[arch] = dict(params=int(m.count_params()), macs=int(macs))
    return res


def print_table(res):
    print(f"{'network':42s} {'params dbl2':>12s} {'params dbl3':>12s} {'ratio':>6s} {'MMACs dbl2':>11s} "
          f"{'MMACs dbl3':>11s} {'ratio':>6s}")
    for name, r in res.items():
        a, b = r.get("conv"), r.get("flat8")
        if b is None:
            print(f"{name:42s} {a['params']:12,d} {'(same)':>12s} {'':6s} {a['macs'] / 1e6:11.2f} {'(same)':>11s}")
            continue
        print(f"{name:42s} {a['params']:12,d} {b['params']:12,d} {b['params'] / a['params']:6.2f} "
              f"{a['macs'] / 1e6:11.2f} {b['macs'] / 1e6:11.2f} {b['macs'] / a['macs']:6.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out")
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    res = run(MLConfig.load(a.config, []))
    print_table(res)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
