# config.py: shared settings for all experiments

SEEDS = [0, 1, 2]                # 3 seeds per agent -> 6 training runs per phase
AGENTS = ["curriculum", "baseline"]

TOTAL_TIMESTEPS = 1_500_000      # same budget for both agents

# Curriculum advancement
SUCCESS_WINDOW = 100             # episodes used to measure success rate
ADVANCE_THRESHOLD = 0.80         # move to next stage above this

# Rewards
R_DELIVER = 10.0
R_WRONG_DROP = -5.0
R_COLLISION = -1.0
R_STEP = -0.01

# Evaluation
EVAL_EPISODES = 200              # unseen final-stage layouts per seed
EVAL_SEED_OFFSET = 10_000        # keeps eval layouts separate from training layouts

RESULTS_DIR = "results"
FIGURES_DIR = "figures"

# Curriculum stages (Step 6). Each stage is a set of WarehouseEnv settings;
# anything a stage leaves out takes its default from STAGE_DEFAULTS.
# max_goal_dist limits how far the robot starts from its first target.
STAGE_DEFAULTS = dict(task="full", clutter_density=0.20, max_goal_dist=None,
                      max_order_dist=None, drop_only_at_goal=False, drop_mask_prob=0.0)

# Phase 2 (first runs, Nov 26). Stalled at Stage 3. Kept so those runs can be reproduced.
STAGES_PHASE2 = {
    1: dict(task="navigate", clutter_density=0.05, max_goal_dist=6),
    2: dict(task="navigate", clutter_density=0.10),
    3: dict(task="full", clutter_density=0.10, max_goal_dist=6),
    4: dict(task="full", clutter_density=0.20),  # the real task
}
# Phase 2, version 2: Stage 3 keeps the order close to the pickup zone. Also stalled.
STAGES_PHASE2_V2 = dict(STAGES_PHASE2)
STAGES_PHASE2_V2[3] = dict(task="full", clutter_density=0.10, max_goal_dist=4, max_order_dist=6)

# Phase 3. New Stage 3 ("guided delivery"): the full task, but DROP is only allowed
# on the goal cell, so the robot learns PICK -> carry -> DROP without wrong drops.
# Stage 4 then allows DROP on every delivery cell again (the old Stage 3).
STAGES_PHASE3 = {
    1: dict(task="navigate", clutter_density=0.05, max_goal_dist=6),
    2: dict(task="navigate", clutter_density=0.10),
    3: dict(task="full", clutter_density=0.10, max_goal_dist=6, drop_only_at_goal=True),
    4: dict(task="full", clutter_density=0.10, max_goal_dist=6),
    5: dict(task="full", clutter_density=0.20),  # the real task
}

# Phase 4. Phase 3 got every seed through the guided stage, but 2 of 3 collapsed when
# the guidance was removed all at once: the mask had done the work of deciding where to
# drop, so the robot learned "drop whenever DROP is available" instead of "drop when
# the arrow (dx, dy) says I have arrived". Phase 4 removes the guidance gradually:
# in Stage 4 only half the episodes are guided, so wrong drops start to cost -5 while
# the guided half keeps producing successful deliveries.
STAGES_PHASE4 = {
    1: dict(task="navigate", clutter_density=0.05, max_goal_dist=6),
    2: dict(task="navigate", clutter_density=0.10),
    3: dict(task="full", clutter_density=0.10, max_goal_dist=6, drop_mask_prob=1.0),
    4: dict(task="full", clutter_density=0.10, max_goal_dist=6, drop_mask_prob=0.5),
    5: dict(task="full", clutter_density=0.10, max_goal_dist=6),
    6: dict(task="full", clutter_density=0.20),  # the real task
}

# Phase 5. Phase 4 got every seed through the full task, but success on the real task
# stayed near 25%. diagnose.py showed the jump from Stage 5 to the real task is hard
# because clutter doubles (10% -> 20%), not because the start is farther away.
# New Stage 6 raises clutter to 20% while keeping the start near.
STAGES_PHASE5 = dict(STAGES_PHASE4)
STAGES_PHASE5[6] = dict(task="full", clutter_density=0.20, max_goal_dist=6)
STAGES_PHASE5[7] = dict(task="full", clutter_density=0.20)  # the real task

# Everything that defines a training setup. The baseline uses the same setup but
# trains only on the final stage (the real task), which is identical in all setups.
#   ent_coef   entropy bonus: keeps the policy exploring (0 = SB3 default)
#   mix_prob   share of curriculum episodes replayed from a random earlier stage
#   suffix     results folder suffix: results/<agent><suffix>_s<seed>
#   baseline_suffix  which baseline runs to compare against. The baseline only depends on
#   the final stage and ent_coef, so setups that share them share a baseline.
CURRICULA = {
    "phase2":    dict(stages=STAGES_PHASE2, ent_coef=0.0, mix_prob=0.0,
                      suffix="", baseline_suffix=""),
    "phase2_v2": dict(stages=STAGES_PHASE2_V2, ent_coef=0.0, mix_prob=0.0,
                      suffix="_v2", baseline_suffix=""),
    "phase3":    dict(stages=STAGES_PHASE3, ent_coef=0.01, mix_prob=0.2,
                      suffix="_p3", baseline_suffix="_p3"),
    "phase4":    dict(stages=STAGES_PHASE4, ent_coef=0.01, mix_prob=0.2,
                      suffix="_p4", baseline_suffix="_p3"),
    "phase5":    dict(stages=STAGES_PHASE5, ent_coef=0.01, mix_prob=0.2,
                      suffix="_p5", baseline_suffix="_p3"),
}
DEFAULT_CURRICULUM = "phase4"   # the reported results; use --curriculum phase5 for Phase 5


def stage_settings(curriculum, stage):
    """Full WarehouseEnv settings for one stage (defaults filled in)."""
    return {**STAGE_DEFAULTS, **CURRICULA[curriculum]["stages"][stage]}


def final_stage(curriculum):
    return max(CURRICULA[curriculum]["stages"])


N_ENVS = 4                       # parallel environments per training run
EVAL_EVERY = 50_000              # steps between final-stage checks during training
EVAL_DURING_TRAINING = 50        # final-stage episodes per check
# Trained robots sample their actions (deterministic=False) in every evaluation:
# with no memory, the greedy policy tends to loop back and forth between two cells.
EVAL_DETERMINISTIC = False
