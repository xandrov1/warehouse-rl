"""Step 9: evaluate trained models on unseen layouts of each stage.

    python evaluate.py                     # all runs in results/
    python evaluate.py --runs "*_p3_s*"    # only phase 3 runs
    python evaluate.py --checkpoints       # also the models saved when a stage was passed

Reads results/<run>/model.zip (and model_passed_stage*.zip with --checkpoints) and
writes results/eval.csv. Each run is evaluated with its own curriculum (from run.json;
older runs without it are phase2, or phase2_v2 if the name contains "_v2"), on every
stage from 2 up to its final stage (the real task).
Layouts use seeds from EVAL_SEED_OFFSET + 1000, which training never sees.
"""
import argparse
import csv
import glob
import json
import os

from sb3_contrib import MaskablePPO

import config
from train import run_episodes

N = 100  # episodes per stage (EVAL_EPISODES for the final stage)


def curriculum_of(run_dir):
    meta = os.path.join(run_dir, "run.json")
    if os.path.exists(meta):
        with open(meta) as f:
            return json.load(f)["curriculum"]
    return "phase2_v2" if "_v2" in run_dir else "phase2"


p = argparse.ArgumentParser()
p.add_argument("--runs", default="*", help="glob for run folders inside results/")
p.add_argument("--checkpoints", action="store_true")
p.add_argument("--out", default=os.path.join(config.RESULTS_DIR, "eval.csv"))
args = p.parse_args()

names = ["model.zip"] + (["model_passed_stage*.zip"] if args.checkpoints else [])
paths = sorted({path for n in names
                for path in glob.glob(os.path.join(config.RESULTS_DIR, "**", args.runs, n),
                                      recursive=True)})
rows = []
for path in paths:
    run_dir = os.path.dirname(path)
    run = os.path.relpath(run_dir, config.RESULTS_DIR)
    agent, seed = run.rsplit("_s", 1)
    checkpoint = os.path.basename(path)[:-4]
    label = agent if checkpoint == "model" else f"{agent} ({checkpoint[6:]})"
    curriculum = curriculum_of(run_dir)
    final = config.final_stage(curriculum)
    model = MaskablePPO.load(path)
    for stage in range(2, final + 1):
        n = config.EVAL_EPISODES if stage == final else N
        r = run_episodes(model, config.stage_settings(curriculum, stage), n,
                         seed_offset=config.EVAL_SEED_OFFSET + 1000)
        rows.append(dict(agent=label, curriculum=curriculum, seed=int(seed), stage=stage,
                         final_stage=stage == final, episodes=n, **r))
        print(f"{label:40s} seed {seed} stage {stage}: success {r['success']:6.1%}  "
              f"picked {r['picked']:6.1%}  wrong drop {r['wrong_drop']:6.1%}  "
              f"reward {r['reward']:+7.2f}  collisions {r['collisions']:5.1f}", flush=True)

if rows:
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"saved {args.out}")
else:
    print("no models found")
