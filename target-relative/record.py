"""record_gif.py - record one episode of a policy playing to a GIF.

    pip install pillow      (already installed with stable-baselines3)
    python record_gif.py                                         # greedy baseline -> play.gif
    python record_gif.py --model models/base                     # PPO or SAC, auto-detected
    python record_gif.py --model models/sac_base --out sac.gif --seed 1000
    python record_gif.py --model models/checkpoints/sac_base_100000_steps.zip

The algorithm (PPO vs SAC) is read from the saved file, and the env's action mode is chosen
to match what the model was trained on (discrete grid, continuous, or target-relative).
Use --algo to override the PPO/SAC auto-detection.
Seeds >= 1000 are the evaluation episodes (EVAL_SEED in train_ppo.py); --seed 1000 replays
the first one.
"""
import argparse
import json
import zipfile

from PIL import Image
from fruit_ninja_env_target import FruitNinjaEnv, GreedySingleFruitBaseline, action_mode_from_space


def detect_algo(path: str) -> str:
    """Read the saved model's metadata: PPO stores n_epochs, SAC stores tau/target_entropy."""
    zpath = path if path.endswith(".zip") else path + ".zip"
    with zipfile.ZipFile(zpath) as z:
        data = json.loads(z.read("data"))
    if "n_epochs" in data:
        return "ppo"
    if "tau" in data or "target_entropy" in data:
        return "sac"
    raise ValueError(f"Can't tell whether {zpath} is PPO or SAC; pass --algo ppo|sac")


ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None,
                help="path to a saved model, with or without .zip (default: greedy baseline)")
ap.add_argument("--algo", choices=["auto", "ppo", "sac"], default="auto",
                help="override algorithm detection")
ap.add_argument("--seed", type=int, default=0, help="episode seed passed to env.reset")
ap.add_argument("--max-steps", type=int, default=400, help="frames to record (20 steps = 1 s)")
ap.add_argument("--out", default="play.gif")
args = ap.parse_args()

if args.model:
    from stable_baselines3 import PPO, SAC   # imported here so the greedy path needs no SB3
    algo = detect_algo(args.model) if args.algo == "auto" else args.algo
    # SAC was trained on the continuous action space, PPO on the discrete grid
    model = (SAC if algo == "sac" else PPO).load(args.model)
    mode = action_mode_from_space(model.action_space)   # discrete grid / continuous / target
    env = FruitNinjaEnv(render_mode="rgb_array", action_mode=mode)
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    label = f"{algo.upper()}/{mode} {args.model} (deterministic)"
else:
    env = FruitNinjaEnv(render_mode="rgb_array")
    policy = GreedySingleFruitBaseline(env.sim)
    label = "greedy baseline"

obs, _ = env.reset(seed=args.seed)
frames = []
for _ in range(args.max_steps):
    obs, r, term, trunc, info = env.step(policy(obs))
    frames.append(Image.fromarray(env.render()))
    if term or trunc:
        break
frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=50, loop=0)
s = env.stats
print(f"{label}, seed {args.seed}: {len(frames)} frames -> {args.out}")
print(f"  score {s['score']:.0f}, fruits {s['fruits']}, combos {s['combos']}, "
      f"bombs {s['bombs']}, misses {s['misses']}, swipes {s['swipes']}")