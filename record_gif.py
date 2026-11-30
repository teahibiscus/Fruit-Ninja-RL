"""record_gif.py - record one episode of a policy playing to play.gif.

    pip install pillow      (already installed with stable-baselines3)
    python record_gif.py                                                  # greedy baseline -> play.gif
    python record_gif.py --model models/smoke                             # trained model (loads models/smoke.zip)
    python record_gif.py --model models/smoke --out play1.gif             # trained model (loads models/smoke.zip) and outputs as play1.gif
"""
import argparse
import json
import zipfile
from PIL import Image
from fruit_ninja_env import FruitNinjaEnv, GreedySingleFruitBaseline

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
ap.add_argument("--seed", type=int, default=0, help="episode seed passed to env.reset")
ap.add_argument("--out", default="play.gif")
ap.add_argument("--algo", choices=["auto", "ppo", "sac"], default="auto",
                help="override algorithm detection")

args = ap.parse_args()


if args.model:
    from stable_baselines3 import PPO, SAC   # imported here so the greedy path needs no SB3
    algo = detect_algo(args.model) if args.algo == "auto" else args.algo
    env = FruitNinjaEnv(render_mode="rgb_array",
                        action_mode="continuous" if algo == "sac" else "discrete")

    model = (SAC if algo == "sac" else PPO).load(args.model)
    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    label = f"{algo.upper()} {args.model} (deterministic)"
else:
    env = FruitNinjaEnv(render_mode="rgb_array")
    policy = GreedySingleFruitBaseline(env.sim)
    label = "greedy baseline"

# policy = GreedySingleFruitBaseline(env.sim)   # or: lambda obs: model.predict(obs, deterministic=True)[0]
obs, _ = env.reset(seed=args.seed)
frames = []
for _ in range(400):
    obs, r, term, trunc, info = env.step(policy(obs))
    frames.append(Image.fromarray(env.render()))
    if term or trunc:
        break
frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=50, loop=0)
s = env.stats
print(f"{label}, seed {args.seed}: {len(frames)} frames -> {args.out}")
print(f"  score {s['score']:.0f}, fruits {s['fruits']}, combos {s['combos']}, "
      f"bombs {s['bombs']}, misses {s['misses']}, swipes {s['swipes']}")
