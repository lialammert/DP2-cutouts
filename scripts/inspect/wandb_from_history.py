# wandb_from_history.py
# Anna Preto
# AstroDeep Project
# A W&B run written after the fact from the files of a finished (or running) deblend run, for trainings launched
# without DP2_WANDB=1 (2026-12-02: the K1' pilots and dbl4_k1d): one point per epoch of <run>/history.csv (step =
# (epoch + 1) x updates per epoch, from run.json), the settings of run.json as the config, and in the summary the
# best checkpoint (best.json), the step times (step_time.json) and the encoder gradient split (grad_split_*.json)
# when present. Scalars only, no image. Written offline under WANDB_DIR, then uploaded by `wandb sync` from a node
# with internet (the login node or wandb_sync.slurm). A second call for the same run makes a new W&B run (name
# suffixed with the number of epochs), so call it once the training is over, or accept one run per call.
# Usage: DP2_WANDB=1 python scripts/inspect/wandb_from_history.py <ML config> RUN [RUN ...] [--project dp2-deblend]

import argparse
import json
import os
import sys
from pathlib import Path


def run(cfg, names, project="dp2-deblend"):
    import pandas as pd

    from dp2_cutouts.deblend import data
    lib = os.environ.get("DP2_WANDB_LIB")
    if lib and lib not in sys.path:
        sys.path.append(lib)
    import wandb
    root = Path(data.deblend_dir(cfg)) / "runs"
    os.environ.setdefault("WANDB_MODE", "offline")
    out = []
    for name in names:
        rd = root / name
        h = pd.read_csv(rd / "history.csv")
        info = json.loads((rd / "run.json").read_text()) if (rd / "run.json").exists() else {}
        s = info.get("settings", {})
        upe = int((s.get("schedule") or {}).get("updates_per_epoch") or info.get("n_train_batches") or 1)
        r = wandb.init(project=os.environ.get("WANDB_PROJECT", project), name=f"{name} (history, {len(h)} ep.)",
                       group=str(s.get("stage", "deblend")), job_type="history", dir=os.environ.get("WANDB_DIR"),
                       config=dict(stage=s.get("stage"), model=s.get("model"), train=s.get("train"),
                                   schedule=s.get("schedule")), reinit=True)
        for _, row in h.iterrows():
            ep = int(row["epoch"])
            r.log({k: float(v) for k, v in row.items() if k != "epoch" and pd.notna(v)} | {"epoch": ep},
                  step=(ep + 1) * upe)
        for f in ("best.json", "step_time.json", "grad_split_start.json", "grad_split_end.json"):
            p = rd / f
            if p.exists():
                v = json.loads(p.read_text())
                if f.startswith("grad_split"):
                    v = v.get("mean", v)
                if isinstance(v, list):
                    v = v[-1] if v else {}
                for k, x in v.items():
                    if isinstance(x, (int, float)):
                        r.summary[f"{f.split('.')[0]}/{k}"] = x
        r.finish()
        out.append(name)
        print(f"{name}: {len(h)} epochs -> W&B (offline, {os.environ.get('WANDB_DIR', '')})", flush=True)
    return out


def main():
    from dp2_cutouts.mlconfig import MLConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--project", default="dp2-deblend")
    a = ap.parse_args()
    run(MLConfig.load(a.config), a.runs, a.project)


if __name__ == "__main__":
    main()
