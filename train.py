"""Train one MaskablePPO agent (Steps 7-8).

    python train.py --agent curriculum --seed 0
    python train.py --agent baseline --seed 0
    python train.py --agent curriculum --seed 0 --curriculum phase3   # reproduce earlier runs

curriculum  starts at Stage 1 and moves up a stage when the success rate over the
            last 100 episodes of the current stage is above 80%. After Stage 1, a
            share of episodes (mix_prob) replays a random earlier stage; those
            episodes do not count toward the 80%.
baseline    trains on the final stage (the real task) the whole time.

Both agents use the same setup (entropy bonus, step budget) and are checked on the
same final-stage layouts every EVAL_EVERY steps, so their curves compare directly.
Writes results/<agent><suffix>_s<seed>/ (suffix "_p4" for phase4, "_p3" for phase3, "" for phase2).
"""
import argparse
import csv
import json
import os
import time
from collections import deque

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

import config
from env.warehouse_env import WarehouseEnv


def env_settings(curriculum, stage, agent):
    """Settings for the training envs at a given stage, including replay of earlier stages."""
    setup = config.CURRICULA[curriculum]
    earlier = [config.stage_settings(curriculum, s) | {"tag": s} for s in range(1, stage)]
    mix = setup["mix_prob"] if agent == "curriculum" and earlier else 0.0
    return config.stage_settings(curriculum, stage) | dict(
        tag=stage, mix_settings=earlier or None, mix_prob=mix)


def run_episodes(model, settings, n, seed_offset, deterministic=config.EVAL_DETERMINISTIC):
    """Rollouts on fixed layouts. Returns success rate, pickup rate, wrong-drop rate,
    mean reward, mean collisions and mean (steps / shortest path) over successes."""
    env = WarehouseEnv(**settings)
    wins, picked, wrong, rewards, collisions, ratios = 0, 0, 0, [], [], []
    for i in range(n):
        obs, _ = env.reset(seed=seed_offset + i)
        done = False
        while not done:
            action, _ = model.predict(obs, action_masks=env.action_masks(),
                                      deterministic=deterministic)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        wins += info["is_success"]
        picked += env.picked_at_step is not None
        wrong += info["wrong_drop"]
        rewards.append(env.episode_reward)
        collisions.append(info["collisions"])
        if info["is_success"]:
            extra = 0 if settings["task"] == "navigate" else 2  # PICK + DROP
            ratios.append(info["episode_steps"] / (info["shortest_path"] + extra))
    return dict(success=wins / n, picked=picked / n, wrong_drop=wrong / n,
                reward=float(np.mean(rewards)), collisions=float(np.mean(collisions)),
                path_ratio=float(np.mean(ratios)) if ratios else float("nan"))


class TrainingLog(BaseCallback):
    def __init__(self, agent, curriculum, out_dir):
        super().__init__()
        self.agent, self.curriculum, self.out_dir = agent, curriculum, out_dir
        self.final = config.final_stage(curriculum)
        self.stage = 1 if agent == "curriculum" else self.final
        self.window = deque(maxlen=config.SUCCESS_WINDOW)
        self.next_eval = 0
        self.stage_log = open(os.path.join(out_dir, "stages.csv"), "w", newline="")
        self.eval_log = open(os.path.join(out_dir, "eval_curve.csv"), "w", newline="")
        csv.writer(self.stage_log).writerow(["timesteps", "stage"])
        csv.writer(self.stage_log).writerow([0, self.stage])
        self.stage_log.flush()
        csv.writer(self.eval_log).writerow(["timesteps", "stage", "train_success",
                                            "final_success", "final_reward",
                                            "final_collisions", "final_path_ratio"])

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            # count only episodes of the current stage: not replays, and not episodes
            # that started before the last stage change
            if done and info.get("tag") == self.stage and not info.get("replay"):
                self.window.append(bool(info.get("is_success", False)))

        if (self.agent == "curriculum" and self.stage < self.final
                and len(self.window) == config.SUCCESS_WINDOW
                and np.mean(self.window) > config.ADVANCE_THRESHOLD):
            self.model.save(os.path.join(self.out_dir, f"model_passed_stage{self.stage}"))
            self.stage += 1
            # takes effect as each env starts its next episode; no forced reset
            self.training_env.env_method("set_settings",
                                         **env_settings(self.curriculum, self.stage, self.agent))
            self.window.clear()
            csv.writer(self.stage_log).writerow([self.num_timesteps, self.stage])
            self.stage_log.flush()
            print(f"[{self.agent}] step {self.num_timesteps}: advanced to stage {self.stage}", flush=True)

        if self.num_timesteps >= self.next_eval:
            self.next_eval += config.EVAL_EVERY
            r = run_episodes(self.model, config.stage_settings(self.curriculum, self.final),
                             config.EVAL_DURING_TRAINING, seed_offset=config.EVAL_SEED_OFFSET)
            train_success = np.mean(self.window) if self.window else 0.0
            csv.writer(self.eval_log).writerow([self.num_timesteps, self.stage, train_success,
                                                r["success"], r["reward"], r["collisions"],
                                                r["path_ratio"]])
            self.eval_log.flush()
            print(f"[{self.agent}] step {self.num_timesteps} stage {self.stage} "
                  f"train {train_success:.2f} | final-stage success {r['success']:.2f}", flush=True)
        return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=config.AGENTS, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=config.TOTAL_TIMESTEPS)
    p.add_argument("--curriculum", choices=list(config.CURRICULA), default=config.DEFAULT_CURRICULUM)
    p.add_argument("--name", default=None, help="results folder name (default: <agent><suffix>)")
    args = p.parse_args()

    setup = config.CURRICULA[args.curriculum]
    if args.agent == "baseline" and setup["baseline_suffix"] != setup["suffix"]:
        print(f"note: {args.curriculum} shares its baseline with results/baseline"
              f"{setup['baseline_suffix']}_s*; this run is not needed for the comparison", flush=True)
    torch.set_num_threads(1)
    name = args.name or f"{args.agent}{setup['suffix']}"
    out_dir = os.path.join(config.RESULTS_DIR, f"{name}_s{args.seed}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "run.json"), "w") as f:
        json.dump(dict(agent=args.agent, seed=args.seed, steps=args.steps,
                       curriculum=args.curriculum, ent_coef=setup["ent_coef"],
                       mix_prob=setup["mix_prob"]), f, indent=2)

    start_stage = 1 if args.agent == "curriculum" else config.final_stage(args.curriculum)
    start = env_settings(args.curriculum, start_stage, args.agent)
    venv = DummyVecEnv([lambda: WarehouseEnv(**start) for _ in range(config.N_ENVS)])
    venv.seed(args.seed)
    model = MaskablePPO("MlpPolicy", venv, seed=args.seed, ent_coef=setup["ent_coef"], verbose=0)

    t0 = time.time()
    model.learn(args.steps, callback=TrainingLog(args.agent, args.curriculum, out_dir))
    model.save(os.path.join(out_dir, "model"))
    print(f"[{args.agent} s{args.seed}] done in {time.time() - t0:.0f}s", flush=True)
