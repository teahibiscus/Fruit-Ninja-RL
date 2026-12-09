"""record_gif.py - record one episode of a policy playing to play.gif.

    pip install pillow      (already installed with stable-baselines3)
    python record_gif.py --seed 1000                                    # greedy baseline -> play.gif
    python record_gif.py --model models/sm_sac_tgt --seed 1000 --out sac_tgt.gif
    python record_gif.py --model models/sac_abs_s0 --seed 1000 --out sac_abs.gif

The action mode (discrete / continuous / target) is read from the saved model, so any of
the four cells loads correctly. Use --seed 1000 (an evaluation episode) so every policy
plays the same world as the greedy baseline: the world random stream does not depend on
the policy or the action mode.
"""
import argparse
import json
import zipfile
from PIL import Image
from fruit_ninja_env_edited import FruitNinjaEnv, GreedySingleFruitBaseline, make_sim, action_mode_from_space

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
ap.add_argument("--max-frames", type=int, default=0,
                help="0 = play the whole episode (up to the time limit)")
args = ap.parse_args()

sim = make_sim("main")

if args.model:
    from stable_baselines3 import PPO, SAC   # imported here so the greedy path needs no SB3
    algo = detect_algo(args.model) if args.algo == "auto" else args.algo
    model = (SAC if algo == "sac" else PPO).load(args.model, device="cpu")
    mode = action_mode_from_space(model.action_space)
    env = FruitNinjaEnv(sim=sim, render_mode="rgb_array", action_mode=mode)

    policy = lambda obs: model.predict(obs, deterministic=True)[0]
    label = f"{algo.upper()} {args.model} ({mode})"
else:
    env = FruitNinjaEnv(sim=sim, render_mode="rgb_array")
    policy = GreedySingleFruitBaseline(env.sim)
    label = "greedy baseline"

# policy = GreedySingleFruitBaseline(env.sim)   # or: lambda obs: model.predict(obs, deterministic=True)[0]
obs, _ = env.reset(seed=args.seed)
frames = []
term = trunc = False
info = {}
for _ in range(args.max_frames or env.max_steps):
    obs, r, term, trunc, info = env.step(policy(obs))
    frames.append(Image.fromarray(env.render()))
    if info.get("bomb"):
        print(f"  step {env.t}: bomb sliced (fruits sliced in the same step: {info['sliced']})")
    if term or trunc:
        break
frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=50, loop=0)
s = env.stats
ended = ("bomb" if term and info.get("bomb") else "3 misses" if term
         else "time limit" if trunc else "frame limit")
print(f"{label}, seed {args.seed}: {len(frames)} frames -> {args.out}  (ended by: {ended})")
print(f"  score {s['score']:.0f}, fruits {s['fruits']}, combos {s['combos']}, "
      f"bombs {s['bombs']}, misses {s['misses']}, swipes {s['swipes']}")
