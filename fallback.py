"""Proposal fallback: PICK and DROP are scripted and the policy only drives.

    python fallback.py

Uses the Phase 2 checkpoints saved after the navigation stages
(results/retrained/curriculum_s*/model_passed_stage2.zip), which never trained on PICK or DROP.
Each is tested twice on the same unseen layouts: the policy choosing PICK and DROP
itself, and with PICK/DROP done by script (PICK in the pickup zone, DROP only at the
goal). Writes results/eval_fallback.csv.
"""
import csv
import glob
import os

import numpy as np
import torch
from sb3_contrib import MaskablePPO

import config
from env.warehouse_env import DROP, PICK, WarehouseEnv

TASKS = {  # name: (Phase 2 stage, episodes)
    "full task, 10% clutter": (3, 100),
    "real task": (4, config.EVAL_EPISODES),
}


def run(model, settings, n, scripted):
    env = WarehouseEnv(**settings)
    wins = picked = wrong = 0
    for i in range(n):
        obs, _ = env.reset(seed=config.EVAL_SEED_OFFSET + 1000 + i)
        done = False
        while not done:
            mask = env.action_masks()
            if scripted and mask[PICK]:
                action = PICK
            elif scripted and env.carrying and env.robot == env.goal:
                action = DROP
            else:
                if scripted:
                    mask[PICK] = mask[DROP] = False
                action, _ = model.predict(obs, action_masks=mask,
                                          deterministic=config.EVAL_DETERMINISTIC)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        wins += info["is_success"]
        picked += env.picked_at_step is not None
        wrong += info["wrong_drop"]
    return dict(success=wins / n, picked=picked / n, wrong_drop=wrong / n)


rows = []
pattern = os.path.join(config.RESULTS_DIR, "retrained", "curriculum_s[0-9]", "model_passed_stage2.zip")
for path in sorted(glob.glob(pattern)):
    seed = int(os.path.basename(os.path.dirname(path)).rsplit("_s", 1)[1])
    model = MaskablePPO.load(path)
    for task, (stage, n) in TASKS.items():
        for scripted in (False, True):
            torch.manual_seed(seed)
            r = run(model, config.stage_settings("phase2", stage), n, scripted)
            rows.append(dict(pick_drop="scripted" if scripted else "policy",
                             seed=seed, task=task, episodes=n, **r))

out = os.path.join(config.RESULTS_DIR, "eval_fallback.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)

print(f"{'':34s}{'policy':>10s}{'scripted':>10s}   (mean of {len(rows) // 4} seeds)")
for task in TASKS:
    for metric in ("success", "picked", "wrong_drop"):
        means = [np.mean([r[metric] for r in rows if r["task"] == task and r["pick_drop"] == m])
                 for m in ("policy", "scripted")]
        print(f"{task + ', ' + metric:34s}{means[0]:10.1%}{means[1]:10.1%}")
print(f"saved {out}")
