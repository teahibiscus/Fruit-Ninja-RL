"""
train_sac.py - train SAC on FruitNinjaEnv in CONTINUOUS action mode, log to TensorBoard, and
append one row per run to results.csv (same fixed eval seeds / metrics as train_ppo.py).

Action (continuous, each in [-1, 1]):  [cx, cy, angle, length, gate]
    cx, cy  -> swipe center anywhere in the unit square (not snapped to a grid)
    angle   -> direction in [0, pi)
    length  -> swipe length in [0.05, 0.7]  (same max as the discrete grid)
    gate    -> swipe fires only if gate > 0; this is the "WHEN" decision (no-op otherwise)
Observation, physics, rewards, score, latency and cooldown are identical to the PPO setup.

Examples:
    python train_sac.py --name sac_smoke --steps 100000
    python train_sac.py --name sac_base
    python train_sac.py --name sac_miss0p1 --miss -0.1
"""
import argparse
import os

import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env

from fruit_ninja_env import FruitNinjaEnv, GreedySingleFruitBaseline, RewardConfig
from train_ppo import EVAL_EPISODES, RESULTS, GameStatsCallback, eval_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sac_run", help="label for this run")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bomb", type=float, default=-10.0)
    ap.add_argument("--miss", type=float, default=-0.5)
    ap.add_argument("--k2", type=float, default=1.0, help="shaping bonus for a 2-fruit swipe")
    ap.add_argument("--combo-scale", type=float, default=1.0, help="bonus = scale * k for k >= 3")
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=500_000)
    ap.add_argument("--learning-starts", type=int, default=10_000)
    ap.add_argument("--gradient-steps", type=int, default=4,
                    help="updates per env step across all envs (1 = ~1 update per transition "
                         "per env; higher = more sample-efficient, slower)")
    args = ap.parse_args()

    reward = RewardConfig(bomb=args.bomb, miss=args.miss,
                          combo_bonus_k2=args.k2, combo_bonus_scale=args.combo_scale)
    try:
        import tensorboard  # noqa: F401
        tb_log = "runs"
    except ImportError:
        tb_log = None
        print("tensorboard not installed; no learning curves. Run: pip install tensorboard")

    venv = make_vec_env(FruitNinjaEnv, n_envs=args.n_envs, seed=args.seed,
                        env_kwargs={"reward": reward, "action_mode": "continuous"})
    # No VecNormalize on rewards: SAC's automatic entropy coefficient already adapts to
    # reward scale, and normalizing a replay-buffer algorithm's rewards with running stats
    # makes old transitions inconsistent.
    model = SAC("MlpPolicy", venv, learning_rate=args.lr, buffer_size=args.buffer,
                learning_starts=args.learning_starts, batch_size=args.batch, tau=0.005,
                gamma=0.99, train_freq=1, gradient_steps=args.gradient_steps,
                ent_coef="auto", seed=args.seed, tensorboard_log=tb_log, verbose=1)
    model.learn(total_timesteps=args.steps, callback=GameStatsCallback(), tb_log_name=args.name)
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{args.name}")

    # ---- evaluate on the SAME fixed seeds as PPO/greedy/random ----
    env = FruitNinjaEnv(reward=reward, action_mode="continuous")
    sac = lambda obs: model.predict(obs, deterministic=True)[0]
    meta = {"algo": "sac", "seed": args.seed, "train_steps": args.steps, "bomb": args.bomb,
            "miss": args.miss, "k2": args.k2, "combo_scale": args.combo_scale}
    rows = [eval_row(args.name, env, sac, meta)]

    df = pd.read_csv(RESULTS) if os.path.exists(RESULTS) else pd.DataFrame()
    have = set(df["name"]) if "name" in df else set()
    if "greedy" not in have:      # baselines live on the discrete env (same physics/seeds)
        denv = FruitNinjaEnv(reward=reward)
        rows.append(eval_row("greedy", denv, GreedySingleFruitBaseline(denv.sim)))
        denv.action_space.seed(0)
        rows.append(eval_row("random", denv, lambda obs: denv.action_space.sample()))
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(RESULTS, index=False)

    cols = [c for c in ["name", "algo", "train_steps", "bomb", "miss", "k2", "score", "combos",
                        "multi", "bombs", "misses", "ep_steps"] if c in df]
    print("\nResults (mean over %d eval episodes; compare on score/combos/bombs, not return):"
          % EVAL_EPISODES)
    print(df[cols].sort_values("score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
