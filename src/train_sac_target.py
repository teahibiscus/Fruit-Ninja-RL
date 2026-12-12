"""
train_sac_target.py - train SAC with the TARGET-RELATIVE action space (6 continuous numbers).
(PPO with the same action space lives in train_ppo_target.py; the absolute-action versions are
train_sac.py / train_ppo.py.)

Action (each in [-1, 1]):  [target, dx, dy, angle, length, gate]
    target  which visible FRUIT to aim at, in urgency order (-1 = most urgent, +1 = least).
            Bombs are never targets.
    dx, dy  shift the swipe center from that fruit's PREDICTED position (the same pred_x /
            pred_y the observation contains) by up to +-0.3.
    angle   swipe direction in [0, pi)        length  swipe length in [0.05, 0.7]
    gate    swipe fires only if gate > 0 (the "when" decision); a swipe with no fruit on
            screen is ignored.

Examples:
    python train_sac_target.py --name tgt_sac --steps 200000
    python train_sac_target.py --name tgt_sac_1M --steps 1000000 --threads 2 --device cpu --save-buffer
    python train_sac_target.py --name s_e01 --steps 200000 --ent-coef auto_0.1     # smoke test
    python train_sac_target.py --name s_g97 --steps 200000 --gamma 0.97            # smoke test
  --ent-coef: "auto" (learned, starts at 1.0), "auto_0.1" (learned, starts at 0.1), or a fixed
              number like 0.05 (NOT learned - departs from the automatic-alpha SAC).

Resume an interrupted run (--steps = ADDITIONAL steps; use a matching zip + buffer pair):
    python train_sac_target.py --name tgt_sac_1M --steps 350000 --threads 2 --device cpu --save-buffer \
        --resume models/checkpoints/tgt_sac_1M_650000_steps.zip \
        --resume-buffer models/checkpoints/tgt_sac_1M_replay_buffer_650000_steps.pkl

DISK: each replay-buffer file is ~276 MB. With --save-buffer only the newest --keep-buffers
(default 2) checkpoint buffers are kept; older ones are deleted automatically.

Then:   python diagnose.py greedy models/tgt_sac
        python record_gif.py --model models/tgt_sac --out tgt_sac.gif
"""
import argparse
import glob
import os
import re

import pandas as pd
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from fruit_ninja_env_edited import FruitNinjaEnv, GreedySingleFruitBaseline, SimConfig, RewardConfig
from train_ppo import EVAL_EPISODES, GameStatsCallback, eval_row

CKPT_DIR = "models/checkpoints"


class PruningCheckpoint(CheckpointCallback):
    """CheckpointCallback that also deletes old replay-buffer files, keeping the newest N.
    The new buffer is fully written before any old one is removed."""

    def __init__(self, *args, keep_buffers: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_buffers = keep_buffers

    def _on_step(self) -> bool:
        ok = super()._on_step()
        if self.save_replay_buffer and self.keep_buffers > 0 and self.n_calls % self.save_freq == 0:
            pat = os.path.join(self.save_path, f"{self.name_prefix}_replay_buffer_*_steps.pkl")
            files = sorted(glob.glob(pat),
                           key=lambda p: int(re.search(r"_(\d+)_steps\.pkl$", p).group(1)))
            for old in files[:-self.keep_buffers]:
                os.remove(old)
        return ok


def parse_ent_coef(s: str):
    """'auto' / 'auto_0.1' stay strings (SB3 learns alpha); anything numeric is a fixed alpha."""
    try:
        return float(s)
    except ValueError:
        if not s.startswith("auto"):
            raise argparse.ArgumentTypeError(
                f"--ent-coef must be 'auto', 'auto_<init>' or a number, got {s!r}")
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="tgt_sac", help="label for this run")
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
                    help="updates per vec-env step (1 = ~1 update per transition per env; "
                         "higher = more sample-efficient, slower)")
    ap.add_argument("--gamma", type=float, default=0.99, help="discount factor")
    ap.add_argument("--ent-coef", type=parse_ent_coef, default="auto",
                    help="'auto' (learned, init 1.0), 'auto_0.1' (learned, init 0.1), or a number")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    ap.add_argument("--checkpoint-every", type=int, default=100_000, help="0 = off")
    ap.add_argument("--save-buffer", action="store_true",
                    help="also save the replay buffer with each checkpoint and at the end")
    ap.add_argument("--keep-buffers", type=int, default=2,
                    help="with --save-buffer, keep only the newest N checkpoint buffers (0 = keep all)")
    ap.add_argument("--resume", default=None, help="path to a saved SAC .zip to continue from")
    ap.add_argument("--resume-buffer", default=None, help="path to the matching replay buffer .pkl")
    # environment args
    ap.add_argument("--spacing", type=float, default=0.06)
    ap.add_argument("--max-misses", type=int, default=3)
    ap.add_argument("--latency", type=int, nargs=2, default=[1, 3])
    ap.add_argument("--results", default="results_v3.csv")
    args = ap.parse_args()


    if args.threads > 0:
        import torch
        torch.set_num_threads(args.threads)
    reward = RewardConfig(bomb=args.bomb, miss=args.miss,
                          combo_bonus_k2=args.k2, combo_bonus_scale=args.combo_scale)

    lat = tuple(args.latency)
    sim = SimConfig(bomb_spacing=args.spacing, latency_steps=lat,
                    max_misses=args.max_misses or None,
                    lookahead=0.05 * (lat[0] + lat[1]) / 2.0)

    env_kw = {"reward": reward, "sim": sim, "action_mode": "target"}

    try:
        import tensorboard  # noqa: F401
        tb_log = "runs"
    except ImportError:
        tb_log = None
        print("tensorboard not installed; no learning curves. Run: pip install tensorboard")

    venv = make_vec_env(FruitNinjaEnv, n_envs=args.n_envs, seed=args.seed,
                        env_kwargs=env_kw)
    # No VecNormalize for SAC: its automatic entropy coefficient adapts to reward scale, and
    # running-stat normalization would make old replay-buffer transitions inconsistent.
    if args.resume:
        model = SAC.load(args.resume, env=venv, device=args.device, tensorboard_log=tb_log)
        # gamma / ent_coef / lr / batch live in the checkpoint; changing gamma mid-run would
        # make the learned Q-values inconsistent, so those flags are NOT applied on resume.
        if model.gamma != args.gamma or model.ent_coef != args.ent_coef:
            print(f"WARNING: resumed model keeps its saved gamma={model.gamma} and "
                  f"ent_coef={model.ent_coef!r}; --gamma/--ent-coef are ignored on --resume.")
        if args.resume_buffer:
            model.load_replay_buffer(args.resume_buffer)
        else:
            print("No replay buffer given: re-warming the buffer before updates resume.")
            model.learning_starts = model.num_timesteps + args.learning_starts
    else:
        model = SAC("MlpPolicy", venv, learning_rate=args.lr, buffer_size=args.buffer,
                    learning_starts=args.learning_starts, batch_size=args.batch, tau=0.005,
                    gamma=args.gamma, train_freq=1, gradient_steps=args.gradient_steps,
                    ent_coef=args.ent_coef, seed=args.seed, device=args.device,
                    tensorboard_log=tb_log, verbose=1)

    callbacks = [GameStatsCallback()]
    if args.checkpoint_every > 0:
        callbacks.append(PruningCheckpoint(          # fires once per vec step (= n_envs transitions)
            save_freq=max(1, args.checkpoint_every // args.n_envs), save_path=CKPT_DIR,
            name_prefix=args.name, save_replay_buffer=args.save_buffer,
            keep_buffers=args.keep_buffers))
    model.learn(total_timesteps=args.steps, callback=callbacks, tb_log_name=args.name,
                reset_num_timesteps=not args.resume)
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{args.name}")
    if args.save_buffer:
        model.save_replay_buffer(f"models/{args.name}_replay_buffer.pkl")
    if getattr(model, "log_ent_coef", None) is not None:      # only exists when alpha is learned
        print(f"final alpha (entropy coefficient): {float(model.log_ent_coef.detach().exp()):.4f}")

    # ---- evaluate on the SAME fixed seeds as every other run ----
    env = FruitNinjaEnv(**env_kw)
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    meta = {"algo": "sac", "action_mode": "target", "seed": args.seed,
            "train_steps": model.num_timesteps, "n_envs": args.n_envs,
            "gradient_steps": args.gradient_steps, "gamma": model.gamma,
            "ent_coef": str(model.ent_coef), "max_misses": env.sim.max_misses,
            "bomb": args.bomb, "miss": args.miss, "k2": args.k2, "combo_scale": args.combo_scale}
    rows = [eval_row(args.name, env, policy, meta)]

    df = pd.read_csv(args.results) if os.path.exists(args.results) else pd.DataFrame()
    have = set(df["name"]) if "name" in df else set()
    if "greedy" not in have or "random" not in have:      # baselines use the discrete env
        denv = FruitNinjaEnv(reward=reward, sim=sim, action_mode='discrete')
        if "greedy" not in have:
            rows.append(eval_row("greedy", denv, GreedySingleFruitBaseline(denv.sim)))
        if "random" not in have:
            denv.action_space.seed(0)
            rows.append(eval_row("random", denv, lambda obs: denv.action_space.sample()))
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df.to_csv(args.results, index=False)

    cols = [c for c in ["name", "algo", "action_mode", "train_steps", "gamma", "ent_coef", "bomb",
                        "miss", "k2", "score", "combos", "multi", "bombs", "misses", "ep_steps"]
            if c in df]
    print("\nResults (mean over %d eval episodes; compare on score/combos/bombs, not return):"
          % EVAL_EPISODES)
    print(df[cols].sort_values("score", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()