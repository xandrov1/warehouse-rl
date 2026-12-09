"""Step 10: plot training progress, curriculum vs. baseline.

    python plot.py                          # phase 4 runs -> figures/learning_curves_phase4.png
    python plot.py --curriculum phase3      # phase 3 runs -> figures/learning_curves_phase3.png
    python plot.py --curriculum phase2      # first runs   -> figures/learning_curves.png

Left: success rate over the last 100 training episodes of the current stage.
Right: which stage each run is on.
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

import config

p = argparse.ArgumentParser()
p.add_argument("--curriculum", choices=list(config.CURRICULA), default=config.DEFAULT_CURRICULUM)
args = p.parse_args()
suffix = config.CURRICULA[args.curriculum]["suffix"]
final = config.final_stage(args.curriculum)
out = "learning_curves.png" if args.curriculum == "phase2" else f"learning_curves_{args.curriculum}.png"

COLORS = {"baseline": "#e8a33d", "curriculum": "#2f6fdb"}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

for agent, color in COLORS.items():
    # setups that share the final stage and entropy bonus share a baseline (see config.py)
    run_suffix = config.CURRICULA[args.curriculum]["baseline_suffix"] if agent == "baseline" else suffix
    runs = [pd.read_csv(f) for f in sorted(glob.glob(
        os.path.join(config.RESULTS_DIR, f"{agent}{run_suffix}_s[0-9]*", "eval_curve.csv")))]
    for i, df in enumerate(runs):
        label = f"{agent} ({len(runs)} seeds)" if i == 0 else None
        ax1.plot(df.timesteps, df.train_success, color=color, lw=1.5, alpha=0.8, label=label)
        ax2.plot(df.timesteps, df.stage + (i - 1) * 0.03, color=color, lw=1.5, alpha=0.8, label=label)

ax1.axhline(config.ADVANCE_THRESHOLD, color="gray", ls="--", lw=1)
ax1.text(0, config.ADVANCE_THRESHOLD + 0.02, "advance threshold (80%)", color="gray", fontsize=9)
ax1.set(title="Training success rate (last 100 episodes, current stage)",
        xlabel="training steps", ylabel="success rate", ylim=(-0.02, 1.02))
ax1.legend(loc="center right")
ax1.grid(alpha=0.3)
ax2.set(title="Curriculum stage", xlabel="training steps", ylabel="stage",
        yticks=list(range(1, final + 1)))
ax2.legend(loc="center right")
ax2.grid(alpha=0.3)
fig.tight_layout()
os.makedirs(config.FIGURES_DIR, exist_ok=True)
fig.savefig(os.path.join(config.FIGURES_DIR, out), dpi=150)
print(f"saved figures/{out}")
