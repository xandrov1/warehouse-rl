# Warehouse RL: Curriculum Learning under Sparse Rewards
 
MSML642 · Group 12
 
A single robot in a 2D grid warehouse picks up an object at the pickup zone and delivers it to an assigned spot on a shelf. The robot is trained with MaskablePPO under two conditions, with a curriculum and without one, to compare learning under sparse rewards. Each condition is trained with 3 random seeds.
 
## Status
 
The environment is complete and tested. The first training runs (Phase 2: 3 seeds per agent, 1.5M steps) stalled at the pick-and-drop stage, and the baseline never delivered; see [Phase 2 results](#phase-2-results). Phase 3 added a guided delivery stage, replay of earlier stages, and an entropy bonus: every seed got through pick and drop and one reached the real task, but two collapsed when the guidance was removed; see [Phase 3](#phase-3-fixing-the-stage-3-stall). Phase 4 removes the guidance gradually: all three seeds learned the full task, with 24–25% success on the real task (baseline 0%); see [Phase 4](#phase-4-gradual-unmasking). A further clutter stage (Phase 5) did not improve this; the remaining limit is the robot's lack of memory in dense clutter.
 
| Step | What | Status |
|---|---|---|
| 1 | Project setup and shared config | Done |
| 2 | Warehouse map generator | Done |
| 3 | Gymnasium environment (`reset`, `step`, observations, rewards, action masks) | Done |
| 4 | Pygame rendering | Done |
| 5 | Sanity checks (random agent, `check_env`) | Done |
| 6 | Define curriculum stages | Done; Phase 3 adds a guided delivery stage |
| 7 | Curriculum logic (advance at >80% success over last 100 episodes) | Done |
| 8 | Training: curriculum vs. baseline, 3 seeds each | Done (Phases 2–5) |
| 9 | Evaluation on unseen final-stage layouts | Done (Phases 2–4; Phase 5 see below) |
| 10 | Plots, results, rollout videos | Done |
 
## Setup
 
Requires Python 3.12.
 
```bash
git clone https://github.com/xandrov1/warehouse-rl.git
cd warehouse-rl
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python check_setup.py
```
 
`check_setup.py` prints the installed package versions and runs a short MaskablePPO training run. A successful install ends with `Setup OK`. All training runs on CPU; no GPU is required.
 
`requirements.txt` pins exact versions (Python 3.12):

```
gymnasium 1.4.0 · pygame 2.6.1 · stable-baselines3 2.9.2 · sb3-contrib 2.9.2 · torch 2.15.0 (CPU) · matplotlib 3.11.2 · numpy 2.5.5 · pandas 3.1.2 · tensorboard 2.22.0
```

No dataset is needed: every layout is generated from its seed.

## Reproducing the results

Seeds `0, 1, 2`; evaluation layouts are offset by 10,000, so they are never seen in training. All settings are in `config.py`; each run saves its setup to `results/<run>/run.json`.

```bash
# 0. checks
python test_map.py
python test_env.py
python sanity_check.py                  # random vs scripted expert, check_env

# 1. train (repeat for --seed 1 and --seed 2)
python train.py --agent curriculum --seed 0 --curriculum phase2   # results/curriculum_s0
python train.py --agent baseline   --seed 0 --curriculum phase2   # results/baseline_s0
python train.py --agent curriculum --seed 0 --curriculum phase3   # results/curriculum_p3_s0
python train.py --agent baseline   --seed 0 --curriculum phase3   # results/baseline_p3_s0 (baseline for Phases 3-5)
python train.py --agent curriculum --seed 0 --curriculum phase4   # results/curriculum_p4_s0 (main result)
python train.py --agent curriculum --seed 0 --curriculum phase5   # results/curriculum_p5_s0

# 2. evaluate on unseen layouts
python evaluate.py --runs "*_s[0-9]" --checkpoints                # results/eval.csv (Phase 2)
python evaluate.py --runs "*_p3_s*" --out results/eval_phase3.csv
python evaluate.py --runs "*_p[34]_s*" --out results/eval_phase4.csv
python diagnose.py                                                # Phase 5 diagnosis (clutter vs start distance)
python fallback.py                                                # results/eval_fallback.csv (see Fallback)

# 3. figures
python plot.py --curriculum phase2      # figures/learning_curves.png
python plot.py --curriculum phase3      # figures/learning_curves_phase3.png
python plot.py                          # figures/learning_curves_phase4.png
python plot_results.py                  # figures/results_success.png, figures/results_stages.png
python record_video.py --seed 1         # figures/phase2_demo.mp4
```

### Trained models

`results/retrained/` holds trained models for Phase 4, Phase 3, the baseline, and the Phase 2 checkpoints used by `fallback.py`, with their training logs. They were retrained with the same code and seeds; training is not bit-exact across machines, so they score slightly differently from the original runs (`results/eval_retrained.csv`; Phase 4 real task 26%, 21.5%, 25.5% vs 24%, 24.5%, 25%).

```bash
python train.py --agent curriculum --seed 0 --name retrained/curriculum_p4             # and so on per run
python evaluate.py --runs "retrained/*_p[34]_s*" --out results/eval_retrained.csv
```

`plot_results.py` reads only the committed CSVs, so no retraining is needed:

![success on unseen layouts](figures/results_success.png)

![curriculum stage per seed](figures/results_stages.png)
 
## Project structure
 
```
warehouse-rl/
├── requirements.txt
├── config.py            # all shared settings in one place
├── check_setup.py       # verifies the install
├── test_map.py          # tests for the map generator
├── test_env.py          # tests for the environment rules
├── sanity_check.py      # random vs scripted expert, check_env
├── train.py             # training (curriculum or baseline)
├── evaluate.py          # evaluation on unseen layouts
├── diagnose.py          # Phase 5 diagnosis
├── fallback.py          # scripted PICK/DROP fallback test
├── plot.py              # learning curves
├── plot_results.py      # summary figures from the result CSVs
├── record_video.py      # rollout video of a trained robot
├── watch.py             # watch the robot live or save a GIF
├── env/
│   ├── __init__.py
│   ├── warehouse_map.py # warehouse layout generator
│   ├── warehouse_env.py # Gymnasium environment
│   ├── renderer.py      # Pygame drawing
│   └── scripted.py      # scripted expert and random agents (testing and demos only)
├── results/             # per-run logs, eval CSVs, and trained models (retrained/)
├── figures/             # plots, GIFs, and videos
└── Deliverables/        # final presentation
```
 
## config.py
 
All shared settings are defined in `config.py`, so the curriculum agent and the baseline always use identical values. Settings should be changed here rather than in individual files.
 
- **Seeds:** `[0, 1, 2]` (2 agents × 3 seeds = 6 training runs per phase)
- **Training budget:** 1.5M steps per run
- **Curriculum:** advance to the next stage when the success rate over the last 100 episodes is above 80%
- **Rewards:** +10 correct delivery, −5 wrong drop, −1 collision, −0.01 per step
- **Evaluation:** 200 unseen final-stage layouts per seed; trained robots sample their actions in every evaluation
- **Curricula:** `CURRICULA` holds each training setup (stages, entropy bonus, mixing). `phase2` and `phase2_v2` reproduce the first runs; `phase4` is the default
## The map (`env/warehouse_map.py`)
 
`python test_map.py` prints example maps and runs the generator checks.
 
```
P P x . . . . . . . . . . . .
P P D D D D . D D D D . . . .
. . # # # # . # # # # . . . .
. . D D D D x D D D D . . . .
. . D D D D . D D D D . . . .
. . # # # # x # # # # . . . .
x x x D D x . D D D D . . . .
. . D D D D . D D D D . . . .
. . # # # # . # # # # . . . .
. . D D D D . D D D D . . . .
. . D D x D . D D D D . . . .
. . # # # # . # # # # . . . .
. . D D D D . D D D D . . . x
. . . . . . . . . . . . . . .
. . . . . . . . . . . . . . .
```
 
`P` pickup zone · `#` shelf · `x` clutter · `D` possible delivery cell · `.` open floor
 
- **Layout:** The grid is 15×15. The pickup zone is a 2×2 square in the top-left corner. There are 4 rows of shelves with 2-cell aisles between them. Each row is split into two 4-cell shelves, and the gaps between shelves work as cross-aisles. The right side is left open as a main aisle.
- **Clutter:** Boxes and pallets cover a set fraction of the open floor: 5% (light), 10% (medium), and 20% (heavy). Final values are set in Step 6. Clutter is never placed where it would split the floor into disconnected regions, so every task is solvable and no episode is impossible by construction.
- **Shortest paths:** `bfs()` returns the shortest-path distance from a cell to every other cell. It is used for the path-length metric, for limiting goal distance in early stages, and for optional reward shaping.
- **Reproducible:** The same seed always gives the same map.
- **Speed:** About 12 ms per map at heavy clutter, fast enough to generate a new map every episode.
### Delivery rule
 
Each order specifies **one delivery cell**:
 
- Each side of a shelf cell is a separate storage spot, similar to a bin location in a real warehouse. Its delivery cell is the open cell directly in front of it (the `D` cells above and below each shelf).
- At the start of each episode, one `D` is chosen at random as the order. It is the only correct drop location.
- Dropping there gives +10. Dropping on any other `D` gives −5 and ends the episode, including other spots on the same shelf.
- DROP is masked out unless the robot is carrying something and standing on a `D`.
- The cells at the ends of shelves (in the cross-aisles) are not delivery cells, so a cell can never belong to two shelves.
- The robot never sees which cells are `D`s. It only gets the (dx, dy) direction to its goal.
A map has 64 possible delivery cells with no clutter, and 42–59 under heavy clutter, since clutter can cover some of them.
 
## The environment (`env/warehouse_env.py`)
 
`python test_env.py` runs 12 scripted checks covering every rule below.
 
**Episode.** `reset()` builds a new map, chooses one delivery cell as the goal, and places the robot on a random open cell. Same seed, same episode.
 
**Actions.** `0` up, `1` down, `2` left, `3` right, `4` PICK, `5` DROP.
 
**Observation.** 11 values, each in [−1, 1]:
 
| Index | Meaning |
|---|---|
| 0–7 | Distance to the nearest obstacle (shelf, clutter, or wall) in 8 directions: N, NE, E, SE, S, SW, W, NW; divided by the grid size |
| 8–9 | (dx, dy) to the current target, divided by the grid size. The target is the nearest pickup cell while empty-handed, and the goal delivery cell while carrying |
| 10 | 1 if carrying an object, else 0 |
 
The robot never sees the full map.
 
**Rewards.**
 
| Event | Reward | Effect |
|---|---|---|
| Any step | −0.01 | |
| Move into shelf, clutter, or wall | −1 | Robot stays in place |
| DROP on the goal cell | +10 | Episode ends (success) |
| DROP on any other delivery cell | −5 | Episode ends (wrong drop) |
| 200 steps reached | | Episode ends (truncated) |
 
PICK has no reward; it only sets the carrying flag. No distance-based shaping is used.
 
**Action masks.** `action_masks()` is read by MaskablePPO. Moves are always allowed (collisions are penalized, not masked). PICK is allowed only when empty-handed in the pickup zone. DROP is allowed only when carrying and standing on a delivery cell.
 
**End-of-episode info.** `is_success`, `wrong_drop`, `episode_steps`, `shortest_path` (minimum number of moves for that episode, used for the path-length metric), and `collisions`.
 
**Curriculum support.**
 
- `task="navigate"`: the robot only has to reach the goal cell; PICK and DROP are always masked. Used by the early stages.
- `max_goal_dist`: limits how far the robot starts from its target, for short-distance stages.
- `set_settings(...)`: changes any setting; takes effect at the next `reset()`, so the curriculum can change stages without creating a new environment.
## Rendering (`watch.py`)
 
```bash
python watch.py                            # scripted expert, live Pygame window
python watch.py --agent random             # random (untrained) robot
python watch.py --fps 4 --clutter 0.05     # slower playback, lighter clutter
python watch.py --gif figures/expert.gif   # save a GIF instead of opening a window
```
 
Colors: blue circle = robot (orange box on it = carrying), dark green = goal cell, light green = other delivery cells, gray = shelf, orange = pickup zone, brown = clutter. The bar under the grid shows step count, episode reward, carrying status, and collisions.
 
The environment supports three render modes: `human` (live window, drawn automatically every step), `rgb_array` (image arrays for GIFs and videos), and `ansi` (text map). Rendering is off by default, so it does not slow down training.
 
The scripted agents in `env/scripted.py` are references, not learning agents. The expert uses BFS on the full map and always takes the shortest route (about +9.4 reward per episode); the random agent picks any valid action (typically runs out of steps with around −60 reward).
 
## Phase 2 results

```bash
python sanity_check.py                                   # Step 5
python train.py --agent curriculum --seed 0 --curriculum phase2
python train.py --agent baseline --seed 0 --curriculum phase2
python evaluate.py --runs "*_s[0-9]" --checkpoints        # results/eval.csv
python plot.py --curriculum phase2                       # figures/learning_curves.png
python record_video.py --seed 1                          # figures/phase2_demo.mp4
```

**Stages** (in `config.py`): 1 navigate, 5% clutter, start at most 6 cells from the goal · 2 navigate, 10% clutter, any start · 3 full task, 10% clutter, start at most 6 cells from the pickup zone · 4 full task, 20% clutter (the real task).

**Sanity checks:** `check_env` passes (Gymnasium and SB3). Over 800 episodes the scripted expert delivered 800/800 in the shortest path; a random agent delivered 1/800.

![learning curves](figures/learning_curves.png)

| | Result (3 seeds) |
|---|---|
| Curriculum, Stages 1–2 | Passed Stage 1 at 44k–63k steps and Stage 2 at 335k–357k steps |
| Curriculum, checkpoint after Stage 2 | Reaches the goal on 71–75% of 100 unseen Stage 2 layouts |
| Same checkpoint on Stage 3 | Picks up 94–99% of the time, but 72–82% of episodes end in a wrong drop; 11–12% success |
| Curriculum, end of training | 0% on Stage 3 for the last 1.1M steps; it learns to stand still and forgets navigation (8–14% on Stage 2) |
| Baseline (Stage 4 only) | 0% on 200 unseen Stage 4 layouts; also learns to stand still |

**Why Stage 3 stalls:** after the navigation stages the robot drops the object on the first delivery cell it reaches. Most of those drops are wrong (−5), and standing still for 200 steps only costs −2, so PPO settles on standing still. An easier Stage 3 (`--v2`, order within 6 cells of the pickup zone) briefly reached 16–22% training success and then collapsed the same way.

## Phase 3: fixing the Stage 3 stall

Three changes, applied to both agents where they apply. Frame stacking is held back and will be tested separately, since it changes the observation.

1. **Guided delivery stage (curriculum).** A new Stage 3: the full task, but DROP is masked everywhere except the goal cell, so wrong drops are impossible. The robot learns PICK → carry → DROP at the goal without the −5 pushing it away from dropping. The next stage allows DROP on every delivery cell again. Rewards are unchanged.
2. **Mixing earlier stages (curriculum).** From Stage 2 on, 20% of training episodes replay a random earlier stage, so navigation is not forgotten. Replayed episodes report `replay=True` and do not count toward the 80% threshold.
3. **Entropy bonus (both agents).** `ent_coef=0.01` (SB3 default is 0), so the policy keeps exploring instead of settling on wandering until the step limit.

**Stages** (`STAGES_PHASE3` in `config.py`):

| Stage | Task | Clutter | Other |
|---|---|---|---|
| 1 | Navigate | 5% | Start at most 6 cells from the goal |
| 2 | Navigate | 10% | Any start |
| 3 | Full task, guided | 10% | Start at most 6 cells from the pickup zone; DROP only at the goal |
| 4 | Full task | 10% | Start at most 6 cells from the pickup zone (Phase 2's Stage 3) |
| 5 | Full task | 20% | The real task; the baseline trains only on this stage |

```bash
python test_env.py                                       # 11 checks, including guided delivery and mixing
python train.py --agent curriculum --seed 0 --curriculum phase3
python train.py --agent baseline --seed 0 --curriculum phase3
python evaluate.py --runs "*_p3_s*" --out results/eval_phase3.csv
python plot.py --curriculum phase3
```

Each run writes `run.json` with its setup, so `evaluate.py` evaluates every run on its own curriculum's stages.

Other changes in this phase:

- The curriculum no longer resets all environments when it advances; the new stage starts as each environment begins its next episode, and episodes still running from the previous stage are not counted.
- Evaluation during training now also samples actions, matching `evaluate.py`, so the two sets of numbers are comparable. The final-stage columns in `eval_curve.csv` are named `final_*` (they were `stage4_*`).

### Phase 3 results

3 seeds per agent, 1.5M steps. Real-task numbers below are from `evaluate.py` (200 unseen layouts per seed).

| Run | Stages passed | Real task (Stage 5) |
|---|---|---|
| Curriculum, seed 0 | 1 at 63k, 2 at 309k, 3 at 387k, 4 at 840k | 25% |
| Curriculum, seed 1 | 1 at 52k, 2 at 298k, 3 at 334k | 0% (collapsed at Stage 4) |
| Curriculum, seed 2 | 1 at 60k, 2 at 95k, 3 at 347k | 0% (collapsed at Stage 4) |
| Baseline, seeds 0–2 | (trains on Stage 5 only) | 0% |

The guided stage fixed the Phase 2 stall: every seed learned PICK → carry → DROP at the goal (Phase 2: no seed passed pick and drop). Seed 0 is the first agent to complete deliveries on the real task. The baseline never completed one, even with the entropy bonus.

**Why seeds 1 and 2 collapsed:** the policy never sees the mask. In the guided stage the mask decided where DROP worked, so a policy that wants to drop everywhere was never penalized; it learned "drop whenever DROP is available", not "drop when (dx, dy) is (0, 0)". When Stage 4 removed the mask, those policies dropped on the first delivery cell they reached, took −5 on most episodes, and settled on wandering until the step limit, as in Phase 2.

## Phase 4: gradual unmasking

The guidance is removed in steps instead of all at once. New setting `drop_mask_prob`: the chance that an episode is guided (DROP only at the goal). Each episode reports `guided` in its final info.

| Stage | Task | Clutter | Guided episodes |
|---|---|---|---|
| 1 | Navigate, start at most 6 cells from the goal | 5% | |
| 2 | Navigate, any start | 10% | |
| 3 | Full task, start at most 6 cells from the pickup zone | 10% | 100% |
| 4 | Full task, start at most 6 cells from the pickup zone | 10% | **50% (new)** |
| 5 | Full task, start at most 6 cells from the pickup zone | 10% | 0% |
| 6 | Full task (the real task) | 20% | 0% |

In Stage 4, unguided episodes make wrong drops cost −5, so the robot has to use (dx, dy) to decide where to drop, while the guided half keeps producing successful deliveries so it does not give up on dropping. All other settings match Phase 3 (entropy bonus 0.01, 20% replay of earlier stages, 3 seeds, 1.5M steps).

**Baseline:** the real task and the entropy bonus are the same as in Phase 3, so the Phase 3 baseline runs (`results/baseline_p3_s*`) are the comparison; `plot.py` uses them automatically. Only the curriculum needs new runs.

```bash
python test_env.py                                       # 12 checks, including gradual unmasking
python train.py --agent curriculum --seed 0              # results/curriculum_p4_s0/ (also seeds 1, 2)
python evaluate.py --runs "*_p[34]_s*" --out results/eval_phase4.csv
python plot.py                                           # figures/learning_curves_phase4.png
```

Phase 3 runs can be reproduced with `--curriculum phase3` (and `python plot.py --curriculum phase3`).

### Phase 4 results

Real-task numbers from `evaluate.py` (`results/eval_phase4.csv`, 200 unseen layouts per seed). Baseline: the Phase 3 runs.

| Run | Stage 5 (full task, no guidance) | Real task (Stage 6) |
|---|---|---|
| Curriculum, seed 0 | 74% | 24% |
| Curriculum, seed 1 | 76% | 24.5% |
| Curriculum, seed 2 | 70% | 25% |
| Baseline, seeds 0–2 | 0% | 0% |

All three seeds learned the full task (Phase 3: one of three). Wrong drops stay low (7–9% on Stage 5, 3–5% on the real task), so the robot drops based on (dx, dy), not because DROP is available. On the real task it picks up the object in only about 50% of episodes: the remaining gap is navigating heavy clutter from far starts, where Stage 5 → 6 raises clutter from 10% to 20% and removes the start-distance limit at the same time.

![Phase 4 learning curves](figures/learning_curves_phase4.png)
 
## Phase 5: separate clutter stage (no improvement)

Phase 4 plateaued at about 25% on the real task. `diagnose.py` tested the Phase 4 models on the two changes between Stage 5 and the real task separately (100 unseen layouts each):

| Setting | Success (3 seeds) |
|---|---|
| Stage 5 (10% clutter, start near) | 63–78% |
| Start anywhere, 10% clutter | 61–67% |
| 20% clutter, start near | 36–40% |
| Real task (20% clutter, start anywhere) | 16–21% |

Most of the drop is cause by the extra clutter, not the start distance. Phase 5 therefore added a stage between them: 20% clutter with the start near (Stage 6), before the real task (Stage 7). Everything else matches Phase 4.

**Result:** no seed passed the new stage. Training success on it stayed flat at 32–51% for 500–750k steps, so no seed reached Stage 7, and real-task success stayed at about 20–28%, the same as Phase 4.

**Why:** with plenty of training time at 20% clutter and a near start, the robot still plateaus, so the limit is not the size of the curriculum step. The robot has no memory of where it has been; in dense clutter it moves back and forth in front of obstacles (its successful routes are already about twice the shortest path). More stages cannot fix that. Frame stacking, which gives the policy its last few observations, is the next step (see below).

Results: `results/curriculum_p5_s*/` (training logs only; no separate evaluation, since the training checks show no change from Phase 4).

## Fallback: scripted PICK and DROP

The proposal's fallback: PICK and DROP are scripted and the policy only drives. `fallback.py` tests the Phase 2 checkpoints from after the navigation stages, which never trained on PICK or DROP, both ways on the same unseen layouts (mean of 3 seeds, `results/eval_fallback.csv`):

| | Policy does PICK/DROP | Scripted PICK/DROP |
|---|---|---|
| Full task, 10% clutter: success | 15.3% | 66.7% |
| Real task: success | 5.0% | 21.8% |
| Real task: wrong drops | 32.3% | 0% |
| Real task: picked up | 46.5% | 49.3% |

Driving alone handles light clutter; the drop decision is what broke Phase 2. Phase 4 learns PICK and DROP itself and still does better on the real task (24.5%). Both pick up only about half the time, so the remaining limit is driving in heavy clutter.

```bash
python train.py --agent curriculum --curriculum phase2 --seed 0 --steps 400000 --name retrained/curriculum
python fallback.py
```

## Possible extensions
 
- A third agent with potential-based reward shaping (using BFS distance), to compare curriculum learning against reward shaping
- Frame stacking, to give the policy short-term memory: Phase 5 suggests this is what limits performance in heavy clutter. It changes the observation, so the baseline would need to be retrained too