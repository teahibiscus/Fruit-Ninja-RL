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

For Speed / robustness (make it run a little faster):
    python train_sac.py --name sac_fast --threads 2 --device cpu
    python train_sac.py --name sac_long --steps 1000000 --checkpoint-every 100000 --save-buffer
Resume an interrupted run (--steps = ADDITIONAL steps to train):
    python train_sac.py --name sac_long --steps 600000 \
        --resume models/checkpoints/sac_long_400000_steps.zip \
        --resume-buffer models/checkpoints/sac_long_replay_buffer_400000_steps.pkl

SAC knobs worth smoke-testing (one change per run, each with its own --name):
    python train_sac.py --name s_e01 --steps 200000 --ent-coef auto_0.1   # lower starting alpha
    python train_sac.py --name s_g97 --steps 200000 --gamma 0.97          # shorter horizon
  --ent-coef: "auto" (learned, starts at 1.0), "auto_0.1" (learned, starts at 0.1), or a
              fixed number like 0.05 (NOT learned - departs from the automatic-alpha SAC).
"""
import argparse
import os

import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback

from fruit_ninja_env_edited import FruitNinjaEnv, GreedySingleFruitBaseline, SimConfig, RewardConfig
from train_ppo import EVAL_EPISODES, GameStatsCallback, eval_row


def parse_ent_coef(s: str):
    """'auto' / 'auto_0.1' stay strings (SB3 learns alpha); anything numeric is a fixed alpha."""
    try:
        return float(s)
    except ValueError:
        if not s.startswith("auto"):
            raise argparse.ArgumentTypeError(f"--ent-coef must be 'auto', 'auto_<init>' or a number, got {s!r}")
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sac_run", help="label for this run")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bomb", type=float, default=-10.0)
    ap.add_argument("--miss", type=float, default=-0.5)
    ap.add_argument("--empty-swipe", type=float, default=-0.05,
                    help="penalty for an executed swipe that hits no fruit or bomb")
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
    ap.add_argument("--gamma", type=float, default=0.99, help="discount factor")
    ap.add_argument("--ent-coef", type=parse_ent_coef, default="auto",
                    help="'auto' (learned, init 1.0), 'auto_0.1' (learned, init 0.1), or a fixed "
                         "number")

    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads; 0 = PyTorch default. Try 1-2 for small MLPs.")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--checkpoint-every", type=int, default=100_000,
                    help="save a checkpoint every N env steps (0 = off)")
    ap.add_argument("--save-buffer", action="store_true",
                    help="also save the replay buffer in checkpoints/at the end (big file, "
                         "but needed for a faithful resume)")
    ap.add_argument("--resume", default=None, help="path to a saved SAC .zip to continue from")
    ap.add_argument("--resume-buffer", default=None, help="path to the matching replay buffer .pkl")
    # extra args to test diff environments
    ap.add_argument("--spacing", type=float, default=0.06, help="bomb_spacing; 0 = bombs may overlap fruit")
    ap.add_argument("--max-misses", type=int, default=3, help="strikes before the episode ends; 0 = never")
    ap.add_argument("--latency", type=int, nargs=2, default=[1, 3], help="swipe latency range, in steps")
    ap.add_argument("--results", default="results_v3.csv",
                    help="results file (separate from the old results.csv: different env rules)")

    args = ap.parse_args()

    if args.threads > 0:
        import torch
        torch.set_num_threads(args.threads)

    reward = RewardConfig(bomb=args.bomb, miss=args.miss,
                          combo_bonus_k2=args.k2, combo_bonus_scale=args.combo_scale,
                          empty_swipe=args.empty_swipe)

    lat = tuple(args.latency)
    sim = SimConfig(bomb_spacing=args.spacing, latency_steps=lat,
                    max_misses=args.max_misses or None,
                    lookahead=0.05 * (lat[0] + lat[1]) / 2.0)

    env_kw = {"reward": reward, "sim": sim, "action_mode": "continuous"}
    try:
        import tensorboard  # noqa: F401
        tb_log = "runs"
    except ImportError:
        tb_log = None
        print("tensorboard not installed; no learning curves. Run: pip install tensorboard")

    venv = make_vec_env(FruitNinjaEnv, n_envs=args.n_envs, seed=args.seed,
                        env_kwargs=env_kw)
    # No VecNormalize on rewards: SAC's automatic entropy coefficient already adapts to
    # reward scale, and normalizing a replay-buffer algorithm's rewards with running stats
    # makes old transitions inconsistent.
    if args.resume:
        model = SAC.load(args.resume, env=venv, device=args.device, tensorboard_log=tb_log)
        # gamma / ent_coef / lr / batch are stored in the checkpoint; changing gamma mid-run
        # would make the learned Q-values inconsistent, so the flags are NOT applied on resume.
        if model.gamma != args.gamma or model.ent_coef != args.ent_coef:
            print(f"WARNING: resumed model keeps its saved gamma={model.gamma} and "
                  f"ent_coef={model.ent_coef!r}; --gamma/--ent-coef are ignored on --resume.")
        if args.resume_buffer:
            model.load_replay_buffer(args.resume_buffer)
        else:
            # empty buffer: re-run the warm-up so we don't train on nothing
            print("No replay buffer given: re-warming the buffer before updates resume.")
            model.learning_starts = model.num_timesteps + args.learning_starts
    else:
        model = SAC("MlpPolicy", venv, learning_rate=args.lr, buffer_size=args.buffer,
                    learning_starts=args.learning_starts, batch_size=args.batch, tau=0.005,
                    gamma=args.gamma, train_freq=1, gradient_steps=args.gradient_steps,
                    ent_coef=args.ent_coef, seed=args.seed, tensorboard_log=tb_log,
                    device=args.device, verbose=1)
    callbacks = [GameStatsCallback()]
    if args.checkpoint_every > 0:
        # callback fires once per vec-env step (= n_envs transitions)
        callbacks.append(CheckpointCallback(
            save_freq=max(1, args.checkpoint_every // args.n_envs),
            save_path=f"models/checkpoints/", name_prefix=args.name,
            save_replay_buffer=args.save_buffer))
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name=args.name,
                reset_num_timesteps=not args.resume)
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{args.name}")
    if args.save_buffer:
        model.save_replay_buffer(f"models/{args.name}_replay_buffer.pkl")
    if getattr(model, "log_ent_coef", None) is not None:   # only exists when alpha is learned
        print(f"final alpha (entropy coefficient): {float(model.log_ent_coef.detach().exp()):.4f}")

    # ---- evaluate on the SAME fixed seeds as PPO/greedy/random ----
    env = FruitNinjaEnv(**env_kw)
    sac = lambda obs: model.predict(obs, deterministic=True)[0]
    meta = {"algo": "sac", "action_mode": "continuous", "seed": args.seed,
            "train_steps": model.num_timesteps, "n_envs": args.n_envs,
            "gradient_steps": args.gradient_steps, "gamma": model.gamma,
            "ent_coef": str(model.ent_coef), "max_misses": env.sim.max_misses,
            "bomb": args.bomb, "miss": args.miss, "empty_swipe": args.empty_swipe,
            "k2": args.k2, "combo_scale": args.combo_scale}
    rows = [eval_row(args.name, env, sac, meta)]

    df = pd.read_csv(args.results) if os.path.exists(args.results) else pd.DataFrame()
    have = set(df["name"]) if "name" in df else set()
    if "greedy" not in have:      # baselines live on the discrete env (same physics/seeds)
        denv = FruitNinjaEnv(reward=reward, sim=sim, action_mode="discrete")
        rows.append(eval_row("greedy", denv, GreedySingleFruitBaseline(denv.sim)))
        denv.action_space.seed(0)
        rows.append(eval_row("random", denv, lambda obs: denv.action_space.sample()))
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(args.results, index=False)

    cols = [c for c in ["name", "algo", "train_steps", "gamma", "ent_coef", "bomb", "miss", "empty_swipe", "k2",
                        "score", "combos", "multi", "bombs", "misses", "ep_steps"] if c in df]
    print("\nResults (mean over %d eval episodes; compare on score/combos/bombs, not return):"
          % EVAL_EPISODES)
    print(df[cols].sort_values("score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()