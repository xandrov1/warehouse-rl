"""Which part of the last curriculum step is hard: more clutter, or starting far away?

    python diagnose.py

Tests the trained Phase 4 curriculum models on the step between Stage 5 and the
real task, split into its two changes, on 100 unseen layouts each.
"""
import glob

from sb3_contrib import MaskablePPO

import config
from train import run_episodes

SETTINGS = {
    "Stage 5 (10% clutter, start near)": dict(clutter_density=0.10, max_goal_dist=6),
    "more clutter only (20%, start near)": dict(clutter_density=0.20, max_goal_dist=6),
    "far start only (10%, start anywhere)": dict(clutter_density=0.10, max_goal_dist=None),
    "real task (20%, start anywhere)": dict(clutter_density=0.20, max_goal_dist=None),
}

for path in sorted(glob.glob("results/curriculum_p4_s*/model.zip")):
    model = MaskablePPO.load(path)
    print(path)
    for name, extra in SETTINGS.items():
        settings = {**config.STAGE_DEFAULTS, "task": "full", **extra}
        r = run_episodes(model, settings, 100, seed_offset=config.EVAL_SEED_OFFSET + 1000)
        print(f"  {name:38s} success {r['success']:5.0%}  picked {r['picked']:5.0%}  "
              f"wrong drop {r['wrong_drop']:5.0%}")