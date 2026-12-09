"""
train_ppo.py - train PPO on FruitNinjaEnv, log to TensorBoard, and append one row per run
to results.csv so you can compare runs side by side.

    pip install gymnasium stable-baselines3 tensorboard

Examples:
    python train_ppo.py --name smoke --steps 200000
    python train_ppo.py --name base
    python train_ppo.py --name hard --spacing 0            # bombs may overlap fruit
    python train_ppo.py --name miss0p1 --miss -0.1
    python train_ppo.py --name bomb20 --bomb -20

Compare runs:
    tensorboard --logdir runs          # then open http://localhost:6006
    python -c "import pandas as pd; print(pd.read_csv('results.csv').to_string())"
"""
import argparse
import os
import dataclasses
import json

import pandas as pd
import tensorboard
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecNormalize

from fruit_ninja_env_edited import FruitNinjaEnv, GreedySingleFruitBaseline, SimConfig, RewardConfig, evaluate

ACTION_MODE = "discrete"
EVAL_EPISODES = 50
EVAL_SEED = 1000          # same eval episodes for every run, so comparisons are paired
RESULTS = "results.csv"


class GameStatsCallback(BaseCallback):
    """Logs game metrics (score, combos, bombs, ...) of finished episodes to TensorBoard."""

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            s = info.get("episode_stats")
            if s:
                for k in ("score", "fruits", "combos", "bombs", "misses", "steps"):
                    self.logger.record_mean(f"game/{k}", s[k])
        return True


def eval_row(label, env, policy, extra=None):
    stats = evaluate(env, policy, n_episodes=EVAL_EPISODES, seed=EVAL_SEED)
    stats["ep_steps"] = stats.pop("steps")
    return {"name": label, **(extra or {}), **{k: round(v, 2) for k, v in stats.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run", help="label for this run (TensorBoard + results.csv)")
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bomb", type=float, default=-10.0)
    ap.add_argument("--miss", type=float, default=-0.5)
    ap.add_argument("--k2", type=float, default=1.0, help="shaping bonus for a 2-fruit swipe")
    ap.add_argument("--combo-scale", type=float, default=1.0, help="bonus = scale * k for k >= 3")
    # extra args to test diff environments
    ap.add_argument("--spacing", type=float, default=0.06, help="bomb_spacing; 0 = bombs may overlap fruit")
    ap.add_argument("--max-misses", type=int, default=3, help="strikes before the episode ends; 0 = never")
    ap.add_argument("--latency", type=int, nargs=2, default=[1, 3], help="swipe latency range, in steps")
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--results", default="results_v3.csv",
                    help="results file (separate from the old results.csv: different env rules)")
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--both-modes", action="store_true",
                    help="Trains argmax and stochastic modes and stores in two separate rows")
    args = ap.parse_args()

    reward = RewardConfig(bomb=args.bomb, miss=args.miss,
                          combo_bonus_k2=args.k2, combo_bonus_scale=args.combo_scale)

    lat = tuple(args.latency)
    sim = SimConfig(bomb_spacing=args.spacing, latency_steps=lat,
                    max_misses=args.max_misses or None,
                    lookahead=0.05 * (lat[0] + lat[1]) / 2.0)   # lookahead = mean latency
    env_kw = {"reward": reward, "sim": sim, "action_mode": ACTION_MODE}

    venv = make_vec_env(FruitNinjaEnv, n_envs=8, seed=args.seed, env_kwargs=env_kw)
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True)   # obs are already scaled
    model = PPO("MlpPolicy", venv, n_steps=512, batch_size=512, n_epochs=10, gamma=0.99,
                ent_coef=args.ent_coef, learning_rate=3e-4, seed=args.seed,
                tensorboard_log="runs", verbose=1)
    model.learn(total_timesteps=args.steps, callback=GameStatsCallback(), tb_log_name=args.name)
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{args.name}")

    # ---- evaluate and append to results.csv ----
    env = FruitNinjaEnv(**env_kw)

    ppo = lambda obs: model.predict(obs, deterministic=True)[0]
    meta = {"algo": "ppo", "action_mode": "discrete", "seed": args.seed,
        "train_steps": model.num_timesteps, "n_envs": 8, "n_steps": 512,
        "batch_size": 512, "n_epochs": 10, "max_misses": env.sim.max_misses,
        "bomb": args.bomb, "miss": args.miss, "k2": args.k2, "combo_scale": args.combo_scale}
    
    modes = ["argmax", "sampled"] if args.both_modes else (["sampled"] if args.stochastic else ["argmax"])
    rows = []
    for mode in modes:
        set_random_seed(EVAL_SEED)          # makes sampled evaluation reproducible
        det = (mode == "argmax")
        ppo = lambda obs, det=det: model.predict(obs, deterministic=det)[0]
        rows.append(eval_row(args.name, env, ppo, {**meta, "eval": mode}))

    df = pd.read_csv(args.results) if os.path.exists(args.results) else pd.DataFrame()
    have = set(df["name"]) if "name" in df else set()
    if "greedy" not in have:      # baselines don't depend on reward values: record them once
        rows.append(eval_row("greedy", env, GreedySingleFruitBaseline(env.sim)))
    if "random" not in have:
        rows.append(eval_row("random", env, lambda obs: env.action_space.sample()))
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(args.results, index=False)

    cols = ["name", "train_steps", "bomb", "miss", "k2", "score", "combos", "multi",
            "bombs", "misses", "empty_swipe", "ep_steps"]
    print("\nResults (mean over %d eval episodes; compare on score/combos/bombs, "
          "not return):" % EVAL_EPISODES)
    print(df[cols].sort_values("score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()