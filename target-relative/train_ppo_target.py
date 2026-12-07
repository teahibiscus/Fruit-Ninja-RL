"""
train_ppo_target.py - train PPO with the TARGET-RELATIVE action space (6 continuous numbers).
(SAC with the same action space lives in train_sac_target.py; the absolute-action versions are
train_ppo.py (discrete grid) / train_sac.py (continuous).)

Action (each in [-1, 1]):  [target, dx, dy, angle, length, gate]
    target  which visible FRUIT to aim at, in urgency order (-1 = most urgent, +1 = least).
            Bombs are never targets.
    dx, dy  shift the swipe center from that fruit's PREDICTED position by up to +-0.2.
    angle   swipe direction in [0, pi)        length  swipe length in [0.05, 0.7]
    gate    swipe fires only if gate > 0 (the "when" decision); a swipe with no fruit on
            screen is ignored.

Examples:
    python train_ppo_target.py --name tgt_ppo --steps 500000
    python train_ppo_target.py --name tgt_ppo_1M --steps 1000000 --threads 2 --device cpu
    python train_ppo_target.py --name p_g97 --steps 500000 --gamma 0.97               # smoke test
    python train_ppo_target.py --name p_ent --steps 500000 --ent-coef 0.003           # smoke test
    python train_ppo_target.py --name p_std --steps 500000 --log-std-init -1          # less initial noise

Resume an interrupted run (--steps = ADDITIONAL steps). PPO also needs its VecNormalize reward
statistics, which are saved next to every checkpoint:
    python train_ppo_target.py --name tgt_ppo_1M --steps 600000 \
        --resume models/checkpoints/tgt_ppo_1M_400000_steps.zip \
        --resume-vecnorm models/checkpoints/tgt_ppo_1M_vecnormalize_400000_steps.pkl

Then:   python diagnose.py greedy models/tgt_ppo
        python record_gif.py --model models/tgt_ppo --out tgt_ppo.gif
"""
import argparse
import os

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from fruit_ninja_env_target import FruitNinjaEnv, GreedySingleFruitBaseline, RewardConfig
from train_ppo import EVAL_EPISODES, RESULTS, GameStatsCallback, eval_row

CKPT_DIR = "models/checkpoints"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="tgt_ppo", help="label for this run")
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bomb", type=float, default=-10.0)
    ap.add_argument("--miss", type=float, default=-0.5)
    ap.add_argument("--k2", type=float, default=1.0, help="shaping bonus for a 2-fruit swipe")
    ap.add_argument("--combo-scale", type=float, default=1.0, help="bonus = scale * k for k >= 3")
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--gamma", type=float, default=0.99, help="discount factor")
    ap.add_argument("--ent-coef", type=float, default=0.01, help="PPO entropy bonus weight")
    ap.add_argument("--log-std-init", type=float, default=0.0,
                    help="initial action std = exp(this). SB3 default 0 (std 1) is noisy for "
                         "bounded actions; try -1 if PPO learns slowly.")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--checkpoint-every", type=int, default=100_000, help="0 = off")
    ap.add_argument("--resume", default=None, help="path to a saved PPO .zip to continue from")
    ap.add_argument("--resume-vecnorm", default=None,
                    help="path to the matching *_vecnormalize_*_steps.pkl (reward statistics)")
    args = ap.parse_args()

    if args.threads > 0:
        import torch
        torch.set_num_threads(args.threads)
    reward = RewardConfig(bomb=args.bomb, miss=args.miss,
                          combo_bonus_k2=args.k2, combo_bonus_scale=args.combo_scale)
    try:
        import tensorboard  # noqa: F401
        tb_log = "runs"
    except ImportError:
        tb_log = None
        print("tensorboard not installed; no learning curves. Run: pip install tensorboard")

    venv = make_vec_env(FruitNinjaEnv, n_envs=args.n_envs, seed=args.seed,
                        env_kwargs={"reward": reward, "action_mode": "target"})
    if args.resume and args.resume_vecnorm:
        venv = VecNormalize.load(args.resume_vecnorm, venv)          # keep reward statistics
    else:
        if args.resume:
            print("No --resume-vecnorm given: reward-normalization statistics restart from "
                  "scratch (harmless but the first updates see differently scaled rewards).")
        venv = VecNormalize(venv, norm_obs=False, norm_reward=True)  # obs are already scaled

    if args.resume:
        model = PPO.load(args.resume, env=venv, device=args.device, tensorboard_log=tb_log)
        # hyperparameters live in the checkpoint; the flags are NOT applied on resume.
        if model.gamma != args.gamma or model.ent_coef != args.ent_coef:
            print(f"WARNING: resumed model keeps its saved gamma={model.gamma} and "
                  f"ent_coef={model.ent_coef}; --gamma/--ent-coef/--log-std-init are ignored "
                  "on --resume.")
    else:
        model = PPO("MlpPolicy", venv, n_steps=512, batch_size=512, n_epochs=10,
                    gamma=args.gamma, ent_coef=args.ent_coef, learning_rate=3e-4,
                    seed=args.seed, device=args.device,
                    policy_kwargs=dict(log_std_init=args.log_std_init),
                    tensorboard_log=tb_log, verbose=1)

    callbacks = [GameStatsCallback()]
    if args.checkpoint_every > 0:
        callbacks.append(CheckpointCallback(
            save_freq=max(1, args.checkpoint_every // args.n_envs), save_path=CKPT_DIR,
            name_prefix=args.name, save_vecnormalize=True))
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name=args.name,
                reset_num_timesteps=not args.resume)
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{args.name}")
    venv.save(f"models/{args.name}_vecnormalize.pkl")

    # ---- evaluate on the SAME fixed seeds as every other run ----
    env = FruitNinjaEnv(reward=reward, action_mode="target")
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    meta = {"algo": "ppo", "action_mode": "target", "seed": args.seed,
            "train_steps": model.num_timesteps, "n_envs": args.n_envs, "n_steps": 512,
            "batch_size": 512, "n_epochs": 10, "gamma": model.gamma,
            "ent_coef": str(model.ent_coef), "log_std_init": args.log_std_init,
            "max_misses": env.sim.max_misses, "bomb": args.bomb, "miss": args.miss,
            "k2": args.k2, "combo_scale": args.combo_scale}
    rows = [eval_row(args.name, env, policy, meta)]

    df = pd.read_csv(RESULTS) if os.path.exists(RESULTS) else pd.DataFrame()
    have = set(df["name"]) if "name" in df else set()
    if "greedy" not in have or "random" not in have:      # baselines use the discrete env
        denv = FruitNinjaEnv(reward=reward)
        if "greedy" not in have:
            rows.append(eval_row("greedy", denv, GreedySingleFruitBaseline(denv.sim)))
        if "random" not in have:
            denv.action_space.seed(0)
            rows.append(eval_row("random", denv, lambda obs: denv.action_space.sample()))
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(RESULTS, index=False)

    cols = [c for c in ["name", "algo", "action_mode", "train_steps", "gamma", "ent_coef", "bomb",
                        "miss", "k2", "score", "combos", "multi", "bombs", "misses", "ep_steps"]
            if c in df]
    print("\nResults (mean over %d eval episodes; compare on score/combos/bombs, not return):"
          % EVAL_EPISODES)
    print(df[cols].sort_values("score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()