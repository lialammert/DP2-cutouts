# pseudo_targets.py
# Anna Preto
# AstroDeep Project
# DebVAder-Real (2026-12-01): writes the K1 -> K2 pseudo-targets of the D2 train and val splits (deblend/pseudo.py:
# mean of the K2 images decoded from M draws of K1's posterior of the masked VIS central, Rubin PSF of the object, K2
# frame, float16) under <deblend>/pseudo/. GPU. The K1 / K2 runs are those of the configuration (deblend.runs).
# Usage: python scripts/inspect/pseudo_targets.py <ML config> [--draws 32] [--chunk 128] [--splits train val]

import argparse


def main():
    from dp2_cutouts.deblend import pseudo, train
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--draws", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, a.set)
    k1, k2 = train.run_dir(cfg, "k1"), train.run_dir(cfg, "k2")
    for d in (k1, k2):
        if not (d / "DONE").exists():
            raise SystemExit(f"{d} is not a finished run")
    pseudo.build(cfg, k1, k2, M=a.draws, chunk=a.chunk, splits=tuple(a.splits))


if __name__ == "__main__":
    main()
