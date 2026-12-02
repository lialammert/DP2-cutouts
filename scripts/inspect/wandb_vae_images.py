# wandb_vae_images.py
# Anna Preto
# AstroDeep Project
# Images of finished VAE stages (Rubin VAE, K1, K2, C1) from their best weights, added to their W&B runs (id in
# <run>/wandb_id) under images/: for the first 4 validation examples, observed | model | residual, Rubin i band
# and / or VIS, as the live tracking draws them. 2026-11-28: K1's images failed during training (cuDNN autotuning)
# and the Rubin VAE and C1 had lost their tracking. Computed on the CPU (no GPU needed) and uploaded online: run on a
# login node (internet), with wandb from DP2_WANDB_LIB and the account of `wandb login`. DP2 pixels go to the W&B
# project, as with DP2_WANDB_IMAGES=1.
# Usage (from the repository, environment as for the campaign):
#   JAX_PLATFORMS=cpu PYTHONPATH=$DP2_WANDB_LIB python scripts/inspect/wandb_vae_images.py config/ml_jeanzay.yaml \
#       rubin_vae k1 c1
#   ... wandb_vae_images.py config/ml_jeanzay.yaml rubin_vae --run dbl2_rubin_vae   (a run other than the config's:
#       deblend.runs.<stage> replaced for this call; one stage only)
#   ... wandb_vae_images.py config/ml_jeanzay.yaml k2 --run dbl4_k2d --upstream k1=dbl4_k1d   (2026-12-02, K2':
#       its latents come from K1', not from the config's K1: the upstream runs replaced too)

import argparse
import json
import os

from dp2_cutouts.deblend import tracking
from dp2_cutouts.deblend.campaign import run_dir
from dp2_cutouts.mlconfig import MLConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("stages", nargs="+", choices=["rubin_vae", "k1", "k2", "c1"])
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--run", help="run name to use instead of deblend.runs.<stage> (one stage only)")
    ap.add_argument("--upstream", nargs="+", default=[], metavar="STAGE=RUN",
                    help="runs of the stages the drawn stage depends on (e.g. k1=dbl4_k1d for K2')")
    a = ap.parse_args()
    cfg = MLConfig.load(a.config, [])
    over = dict(u.split("=", 1) for u in a.upstream)
    if a.run:
        if len(a.stages) != 1:
            ap.error("--run needs exactly one stage")
        over[a.stages[0]] = a.run
    if over:
        raw = json.loads(json.dumps(cfg.raw))
        raw["deblend"]["runs"].update(over)
        cfg = MLConfig(raw=raw, path=cfg.path)
    import wandb
    for stage in a.stages:
        rd = run_dir(cfg, stage)
        if not (rd / "DONE").exists() or not (rd / "wandb_id").exists():
            print(f"{stage}: not finished or no wandb_id in {rd}: skipped")
            continue
        imgs = tracking.finished_vae_panels(cfg, stage, a.n)
        if not imgs:
            print(f"{stage}: no image")
            continue
        sched = json.loads((rd / "run.json").read_text())["settings"].get("schedule", {})
        best = json.loads((rd / "best.json").read_text()) if (rd / "best.json").exists() else {}
        d = {}
        for title, img in imgs:
            d.setdefault(f"images/{title.split(' #')[0]}", []).append(
                wandb.Image(img, caption=f"{title}: observed | model | residual (best weights, epoch "
                                         f"{best.get('epoch', '?')})"))
        d["epoch"] = int(sched.get("epochs", 0) or 0)
        rid = (rd / "wandb_id").read_text().strip()
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "dp2-deblend"),
                         entity=os.environ.get("WANDB_ENTITY") or None, id=rid, resume="allow", name=rd.name,
                         mode="online")
        tracking.define_axes(run)
        run.log(d)
        run.finish()
        print(f"{stage}: {len(imgs)} images added to W&B run {rid} ({rd.name})")


if __name__ == "__main__":
    main()
