# pseudo_gt.py
# Anna Preto
# AstroDeep Project
# Generation of the K2 pseudo ground truths of the real D2 blends (2026-12-06; deblend/pseudo_gt.py,
# docs/pseudo_gt_debvader.md section 4): N K1 posterior draws of every D2 central's masked VIS stamp, decoded by the
# frozen K2 (Option K) or re-projected into the frozen Rubin VAE by a MAP fit (Option R). GPU. The K1 / K2 / Rubin VAE
# runs are those of the configuration (deblend.runs). Resumable (blocks of --block galaxies); --shard k/n splits each
# split into n contiguous parts written by n jobs (part_<k>of<n>). Nothing existing is overwritten.
# Usage: python scripts/inspect/pseudo_gt.py <ML config> --option K|R [--draws 16] [--splits train val]
#            [--images all|val|none] [--map-steps 200] [--map-lr 0.05] [--shard 1/1] [--seed 0] [--tag TAG]
#            [--chunk 128] [--block 1024] [--time-budget-h H] [--max-n N] [--set key=value]

import argparse


def main():
    from dp2_cutouts.deblend import pseudo_gt, train
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--option", choices=["K", "R"], required=True)
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--images", choices=["all", "val", "none"], default="all")
    ap.add_argument("--map-steps", type=int, default=200)
    ap.add_argument("--map-lr", type=float, default=0.05)
    ap.add_argument("--map-chunk", type=int, default=512)
    ap.add_argument("--shard", default="1/1", help="k/n, 1-based")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--time-budget-h", type=float, default=None)
    ap.add_argument("--max-n", type=int, default=None, help="first N rows of each split (tests)")
    ap.add_argument("--subpixel", choices=["none", "rubin", "frame"], default="none",
                    help="sub-pixel translation of the K2 images (subpixel_check.py decides which model)")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    if "holdout" in a.splits or "test" in a.splits:
        print("note: test / holdout pseudo-GT are for the final evaluation only, never for training or choices")
    cfg = MLConfig.load(a.config, a.set)
    runs = {k: train.run_dir(cfg, k) for k in ("k1", "k2") + (("rubin_vae",) if a.option == "R" else ())}
    for d in runs.values():
        if not (d / "DONE").exists():
            raise SystemExit(f"{d} is not a finished run")
    k, n = (int(v) for v in a.shard.split("/"))
    out = pseudo_gt.generate(cfg, runs["k1"], runs["k2"], runs.get("rubin_vae"), option=a.option, N=a.draws,
                             splits=tuple(a.splits), seed=a.seed, images=a.images, chunk=a.chunk, block=a.block,
                             map_steps=a.map_steps, map_lr=a.map_lr, map_chunk=a.map_chunk, shard=(k - 1, n),
                             tag=a.tag, max_n=a.max_n, subpixel=a.subpixel,
                             time_budget_s=a.time_budget_h * 3600 if a.time_budget_h else None)
    for sp, info in out.items():
        print(f"{sp}: complete={info.get('complete')} n={info.get('n')} checks={info.get('checks')}")


if __name__ == "__main__":
    main()
