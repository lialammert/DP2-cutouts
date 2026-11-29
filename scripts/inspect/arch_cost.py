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


# ----------------------------------------------------------------------------- the eight models of dbl3
# campaign (2026-11-29, definitive dbl3): per stage, the exact parameters (count_params) trainable and frozen, the
# multiply-accumulates of one training example (forward: T of the trained parts, F of the frozen parts run without
# gradient, P of the frozen parts the gradient goes through: C2's VIS decoder), and a cost estimate:
#   time per example = (3 T + F + 2 P) / R per GPU (backward ~ 2 x forward for trained layers, ~1 x for frozen ones
#   the gradient crosses), R = --rate MACs/s per V100 at autotuning level 0, calibrated on two measured runs:
#   dbl2_rubin_vae_flat8 (1 V100, ~96 ms per update of 128) and dbl2_c1 (4 V100, ~905 s per epoch of 936 704):
#   both give ~1.2e12. Plus one validation pass of val_max_examples (forward only) per epoch.
# Epochs: D1 stages one pass over D1 train (--d1-train); D2 stages one pass over D2 train plus as many D1 replay
# examples (2 x --d2-train). A rough estimate (data loading, compilation, checkpoints not counted): the pilots and
# the first epochs measure it.
DBL3_STAGES = ("rubin_vae", "k1", "k2", "A", "B", "c1", "c2", "c3")
TEACHERS, DEBLENDERS = ("k1", "k2", "c1", "c2"), ("A", "B", "c3")


def campaign(cfg, d1_train=936_704, d2_train=70_000, rate=1.2e12):
    from keras import ops

    from dp2_cutouts.deblend import data, train
    from dp2_cutouts.deblend.layers import ConvDecoder
    from dp2_cutouts.deblend.models import C2Branches, CFMStudent, ImageEncoder, JointEncoder, RubinBlendRegressor
    n_r, b_r, n_e = train.sizes(cfg)
    d = int(cfg["deblend"]["latent_dim"])
    nc = data.n_cond(cfg)
    dm = cfg["deblend"]
    arch = "flat8"
    r = ops.zeros((1, n_r, n_r, b_r))
    e = ops.zeros((1, n_e, n_e, 2))
    c = ops.zeros((1, nc)) if nc else None
    z = ops.zeros((1, d))
    P = {}                                               # component: (params, forward MACs per example)

    def add(name, model, fn):
        fn()
        P[name] = (int(model.count_params()), int(count(fn)))

    rv = ImageEncoder(d, arch=arch, side="rubin", head_hidden=int(dm["rubin_vae"].get("head_hidden") or 0))
    add("rubin_vae encoder", rv, lambda: rv(r, cond=c))
    dr = ConvDecoder(n_r, b_r)
    add("Rubin decoder", dr, lambda: dr(z, cond=c))
    de = ConvDecoder(n_e, 1)
    add("VIS decoder", de, lambda: de(z))
    k1 = ImageEncoder(d, arch=arch, side="euclid", proj=int(dm["k1"].get("embed_proj", 128)))
    add("K1 encoder", k1, lambda: k1(e))
    a = RubinBlendRegressor(d, int(dm["A"].get("embed", 128)), float(dm["A"].get("dropout", 0.1)), arch)
    add("A student", a, lambda: a(r, cond=c))
    add("A backbone", a.embed, lambda: a.embed(r))
    hb = CFMStudent(d, int(dm["B"].get("context", 128)), tuple(dm["B"].get("hidden", [128, 128])), None,
                    int(dm["B"].get("time_dim", 0)), arch)
    add("B student", hb, lambda: hb(r, cond=c))
    h = hb.context(r, cond=c)
    add("B context", hb.context, lambda: hb.context(r, cond=c))
    add("velocity field (1 evaluation)", hb.field, lambda: hb.field(z, ops.zeros((1, 1)), h))
    h3 = CFMStudent(d, int(dm["c3"].get("context", 128)), tuple(dm["c3"].get("hidden", [128, 128])), None,
                    int(dm["c3"].get("time_dim", 0)), arch)
    add("C3 student", h3, lambda: h3(r, cond=c))
    j = JointEncoder(d, int(dm["c1"].get("embed", 128)), tuple(dm["c1"].get("fusion", [256])), 0, arch)
    add("C1 encoder", j, lambda: j(r, e, cond=c))
    br = C2Branches(d, int(dm["c2"].get("embed", 128)), tuple(dm["c2"].get("fusion", [256])), arch)
    add("C2 branches (one pass, both heads)", br, lambda: br(r, e, cond=c))
    add("C2 teacher r(z|X,E)", br, lambda: br.teacher(r, e, cond=c))
    draws = int(dm["A"].get("draws", 8))
    head_a = (int(a.embed_dim) + (nc or 0)) * d          # the Dense(32) of one dropout draw
    p = {k: v[0] for k, v in P.items()}
    m = {k: v[1] for k, v in P.items()}
    m_c3_student = m["C3 student"]       # MACs of its context (the field is counted apart, as for B)
    st = {}
    st["rubin_vae"] = dict(trainable=0, frozen=p["rubin_vae encoder"] + p["Rubin decoder"],
                           T=0, F=0, Pt=0, data="done", note="reference dbl2_rubin_vae_flat8_mlphead, not trained")
    st["k1"] = dict(trainable=p["K1 encoder"] + p["VIS decoder"], frozen=0,
                    T=m["K1 encoder"] + m["VIS decoder"], F=0, Pt=0, data="d1")
    st["k2"] = dict(trainable=p["Rubin decoder"], frozen=p["K1 encoder"],
                    T=m["Rubin decoder"], F=m["K1 encoder"], Pt=0, data="d1")
    st["A"] = dict(trainable=p["A student"], frozen=p["K1 encoder"],
                   T=m["A backbone"] + draws * head_a, F=m["K1 encoder"], Pt=0, data="d2")
    st["B"] = dict(trainable=p["B student"], frozen=p["K1 encoder"],
                   T=m["B context"] + m["velocity field (1 evaluation)"], F=m["K1 encoder"], Pt=0, data="d2")
    st["c1"] = dict(trainable=p["C1 encoder"] + p["Rubin decoder"] + p["VIS decoder"], frozen=0,
                    T=m["C1 encoder"] + m["Rubin decoder"] + m["VIS decoder"], F=0, Pt=0, data="d1")
    # C2, per example averaged over the D2 half (branches + the frozen VIS decoder the gradient crosses) and the D1
    # half (frozen C1 encoder + branches)
    st["c2"] = dict(trainable=p["C2 branches (one pass, both heads)"], frozen=p["C1 encoder"] + p["VIS decoder"],
                    T=m["C2 branches (one pass, both heads)"], F=0.5 * m["C1 encoder"], Pt=0.5 * m["VIS decoder"],
                    data="d2")
    # C3: D2 half with the frozen C2 teacher, D1 half with the frozen C1 encoder
    st["c3"] = dict(trainable=p["C3 student"], frozen=p["C2 branches (one pass, both heads)"] + p["C1 encoder"],
                    T=m_c3_student + m["velocity field (1 evaluation)"],
                    F=0.5 * (m["C2 teacher r(z|X,E)"] + m["C1 encoder"]), Pt=0, data="d2")
    val_n = int(dm["train"].get("val_max_examples") or 20000)
    for k, s in st.items():
        g = int(((dm.get(k) or {}).get("train") or {}).get("gpus") or dm["train"].get("gpus") or 1)
        ep = int(dm.get(k, {}).get("train", {}).get("epochs") or dm["train"]["epochs"]) if s["data"] != "done" else 0
        n = d1_train if s["data"] == "d1" else 2 * d2_train
        per_ex = (3 * s["T"] + s["F"] + 2 * s["Pt"]) / rate
        val = val_n * (s["T"] + s["F"] + s["Pt"]) / rate
        s.update(gpus=g, epochs=ep, examples_per_epoch=n if s["data"] != "done" else 0,
                 macs_train_example=float(s["T"] + s["F"] + s["Pt"]),
                 epoch_wall_min=(n * per_ex / g + val / g) / 60 if ep else 0.0)
        s["gpu_hours"] = s["epoch_wall_min"] * ep * g / 60
        s["wall_hours"] = s["epoch_wall_min"] * ep / 60
    # inference of the three deblenders, per galaxy: fixed part + per posterior sample (decoder included; CFM: nfe
    # evaluations of the field per sample)
    nfe = int(dm["eval"].get("nfe", 40))
    inf = {"A": dict(fixed=m["A backbone"], per_sample=head_a + m["Rubin decoder"], decoder="K2"),
           "B": dict(fixed=m["B context"], per_sample=nfe * m["velocity field (1 evaluation)"] + m["Rubin decoder"],
                     decoder="K2"),
           "c3": dict(fixed=m_c3_student, per_sample=nfe * m["velocity field (1 evaluation)"] + m["Rubin decoder"],
                      decoder="C1 Rubin")}
    return dict(components={k: dict(params=p[k], macs=m[k]) for k in p}, stages=st, inference=inf,
                assumptions=dict(d1_train=d1_train, d2_train=d2_train, rate_macs_per_s_per_gpu=rate,
                                 val_examples=val_n, nfe=nfe))


def print_campaign(res):
    print(f"\n{'component':38s} {'params':>12s} {'MMACs/example':>14s}")
    for k, v in res["components"].items():
        print(f"{k:38s} {v['params']:12,d} {v['macs'] / 1e6:14.1f}")
    print(f"\n{'stage':10s} {'trainable':>12s} {'frozen':>12s} {'total':>12s} {'MMACs/ex':>9s} {'GPUs':>4s} "
          f"{'epochs':>6s} {'min/epoch':>9s} {'wall h':>7s} {'GPU h':>7s}")
    tot = dict(teachers=0.0, deblenders=0.0)
    for k, s in res["stages"].items():
        print(f"{k:10s} {s['trainable']:12,d} {s['frozen']:12,d} {s['trainable'] + s['frozen']:12,d} "
              f"{s['macs_train_example'] / 1e6:9.0f} {s['gpus']:4d} {s['epochs']:6d} {s['epoch_wall_min']:9.1f} "
              f"{s['wall_hours']:7.1f} {s['gpu_hours']:7.1f}" + (f"   ({s['note']})" if s.get("note") else ""))
        if k in TEACHERS:
            tot["teachers"] += s["gpu_hours"]
        elif k in DEBLENDERS:
            tot["deblenders"] += s["gpu_hours"]
    print(f"\n  GPU hours: teachers (K1, K2, C1, C2) {tot['teachers']:.1f}, deblenders (A, B, C3) "
          f"{tot['deblenders']:.1f}, total {tot['teachers'] + tot['deblenders']:.1f}")
    print("\n  inference per galaxy (MMACs): fixed + per posterior sample (decoder included)")
    for k, v in res["inference"].items():
        print(f"    {k:4s} {v['fixed'] / 1e6:8.1f} + {v['per_sample'] / 1e6:8.1f} per sample (decoder {v['decoder']})")
    a = res["assumptions"]
    print(f"\n  assumptions: D1 train {a['d1_train']:,}, D2 train {a['d2_train']:,} (+ as many D1 replay), "
          f"{a['rate_macs_per_s_per_gpu']:.2g} MAC/s per V100, validation {a['val_examples']:,} per epoch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out")
    ap.add_argument("--campaign", action="store_true", help="the eight dbl3 models: parameters, MACs, cost")
    ap.add_argument("--d1-train", type=int, default=936_704)
    ap.add_argument("--d2-train", type=int, default=70_000)
    ap.add_argument("--rate", type=float, default=1.2e12)
    a = ap.parse_args()
    from dp2_cutouts.mlconfig import MLConfig
    cfg = MLConfig.load(a.config, [])
    if a.campaign:
        res = campaign(cfg, a.d1_train, a.d2_train, a.rate)
        print_campaign(res)
    else:
        res = run(cfg)
        print_table(res)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
