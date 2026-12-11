"""Summary figures for the report, made from the committed result files (no models needed).

    python plot_results.py

figures/results_success.png   success on unseen layouts per setup (bar = mean, dots = seeds),
                              on the full task at 10% clutter and on the real task
figures/results_stages.png    which curriculum stage each seed was on during training, per phase
"""
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

import config

os.makedirs(config.FIGURES_DIR, exist_ok=True)
R = config.RESULTS_DIR

# ---- Figure 1: success on unseen layouts -------------------------------------------
# (label, eval csv, agent column value, stage for "full task, 10% clutter", real-task stage)
SETUPS = [
    ("Baseline",           "eval_phase4.csv", "baseline_p3",   4, 5),
    ("Phase 2 curriculum", "eval.csv",        "curriculum",    3, 4),
    ("Phase 3 curriculum", "eval_phase4.csv", "curriculum_p3", 4, 5),
    ("Phase 4 curriculum", "eval_phase4.csv", "curriculum_p4", 5, 6),
]
COLORS = ["#e8a33d", "#9a9a9a", "#3a9a5b", "#2f6fdb"]
GROUPS = ["Full task, 10% clutter\n(no guidance, start near pickup)",
          "Real task\n(20% clutter, start anywhere)"]

fig, ax = plt.subplots(figsize=(9, 4.5))
width = 0.2
for i, ((label, csv, agent, full_stage, real_stage), color) in enumerate(zip(SETUPS, COLORS)):
    df = pd.read_csv(os.path.join(R, csv))
    df = df[df.agent == agent]
    for g, stage in enumerate([full_stage, real_stage]):
        vals = df[df.stage == stage].sort_values("seed").success.values
        x = g + (i - 1.5) * width
        ax.bar(x, vals.mean(), width * 0.9, color=color, label=label if g == 0 else None)
        ax.scatter([x] * len(vals), vals, color="black", s=14, zorder=3)
        ax.text(x, vals.mean() + 0.03, f"{vals.mean():.1%}", ha="center", fontsize=9)
ax.set_xticks(range(len(GROUPS)), GROUPS)
ax.set(ylabel="success rate", ylim=(0, 1),
       title="Success on unseen layouts (bar = mean, dots = 3 seeds)")
ax.legend(loc="upper right", fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(config.FIGURES_DIR, "results_success.png"), dpi=150)
print("saved figures/results_success.png")

# ---- Figure 2: curriculum stage per seed during training ---------------------------
PHASES = [("Phase 2", "curriculum_s[0-9]*", "phase2"),
          ("Phase 3", "curriculum_p3_s[0-9]*", "phase3"),
          ("Phase 4", "curriculum_p4_s[0-9]*", "phase4"),
          ("Phase 5", "curriculum_p5_s[0-9]*", "phase5")]

fig, axes = plt.subplots(1, len(PHASES), figsize=(14, 3.4))
for ax, (title, pattern, curriculum) in zip(axes, PHASES):
    final = config.final_stage(curriculum)
    for run in sorted(glob.glob(os.path.join(R, pattern, "stages.csv"))):
        df = pd.read_csv(run)
        seed = os.path.basename(os.path.dirname(run)).rsplit("_s", 1)[1]
        x = list(df.timesteps) + [config.TOTAL_TIMESTEPS]
        y = list(df.stage) + [df.stage.iloc[-1]]
        ax.step(x, y, where="post", lw=1.8, label=f"seed {seed}")
    ax.axhline(final, color="gray", ls="--", lw=1)
    ax.set(title=f"{title} (real task = stage {final})", xlabel="training steps",
           yticks=list(range(1, final + 1)), xlim=(0, config.TOTAL_TIMESTEPS))
    ax.grid(alpha=0.3)
axes[0].set_ylabel("stage")
axes[0].legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(config.FIGURES_DIR, "results_stages.png"), dpi=150)
print("saved figures/results_stages.png")
