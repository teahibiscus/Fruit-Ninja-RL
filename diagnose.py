"""
diagnose.py - WHY does a policy score what it scores? Measures behavior on the fixed eval
seeds (same 1000+ episodes as train_ppo.py) for greedy, PPO and SAC models.

    python diagnose.py greedy
    python diagnose.py greedy models/base models/sac_base
    python diagnose.py models/checkpoints/sac_long_200000_steps.zip --episodes 100 --csv diag.csv

Each argument is "greedy" or a saved model path (PPO/SAC auto-detected, with or without .zip).
Uses the DEFAULT SimConfig/RewardConfig, so keep those equal to what the models trained on.

What the columns mean (pooled over all episodes):
  fruits/swipe   fruits sliced per swipe that actually executed
  empty%         executed swipes that hit nothing (aim/timing problem)
  on_target%     swipes whose segment, AT THE MOMENT IT WAS CHOSEN, passed within one hit
                 radius of some visible fruit's predicted position. Low = poor aim. This is a
                 proxy: latency (50-150 ms) can still move the fruit before the swipe lands.
  no_target%     swipes issued while no fruit was visible (pure waste)
  wait%          steps where a fruit was visible and the cooldown was off but NO swipe was
                 issued. High = the policy is waiting (for combos or from caution).
  cd_waste%      steps where the policy asked to swipe during cooldown (ignored by the env)
  end: bomb/miss/time   how episodes ended, % of episodes
"""
import argparse
import csv
import json
import zipfile

import numpy as np

from fruit_ninja_env import (FruitNinjaEnv, GreedySingleFruitBaseline, N_FEAT,
                             segment_from_action, segment_from_continuous, seg_point_dist)


def detect_algo(path):
    zpath = path if path.endswith(".zip") else path + ".zip"
    with zipfile.ZipFile(zpath) as z:
        data = json.loads(z.read("data"))
    if "n_epochs" in data:
        return "ppo"
    if "tau" in data or "target_entropy" in data:
        return "sac"
    raise ValueError(f"Can't tell if {zpath} is PPO or SAC")


def build_policy(spec):
    """Return (label, env, policy). The env's action mode matches the policy."""
    if spec == "greedy":
        env = FruitNinjaEnv()
        return "greedy", env, GreedySingleFruitBaseline(env.sim)
    from stable_baselines3 import PPO, SAC      # lazy: greedy needs no SB3
    algo = detect_algo(spec)
    env = FruitNinjaEnv(action_mode="continuous" if algo == "sac" else "discrete")
    model = (SAC if algo == "sac" else PPO).load(spec, device="cpu")
    label = f"{algo}:{spec.replace(chr(92), '/').split('/')[-1].removesuffix('.zip')}"
    return label, env, (lambda obs: model.predict(obs, deterministic=True)[0])


def run_episode(env, policy, seed):
    n_slots = env.sim.n_slots
    obs, _ = env.reset(seed=seed)
    log = []                                       # executed swipes: (n_fruit, hit_bomb)
    orig = env._execute_swipe

    def wrapped(p0, p1):                           # record outcomes without touching the env
        r, nf, b = orig(p0, p1)
        log.append((nf, b))
        return r, nf, b
    env._execute_swipe = wrapped

    m = dict(opp=0, waited=0, wants=0, cd_waste=0, issued=0, no_target=0, on_target=0,
             aim=[])
    done = False
    while not done:
        slots = obs[:-1].reshape(n_slots, N_FEAT)
        fruit_pred = np.array([[s[6], s[7]] for s in slots if s[0] > 0.5 and s[1] < 0.5]
                              ).reshape(-1, 2)
        cd_off = obs[-1] == 0
        action = policy(obs)
        if env.action_mode == "continuous":
            wants = bool(action[4] > 0.0)
            seg = segment_from_continuous(np.asarray(action, dtype=np.float64)) if wants else None
        else:
            wants = int(action[3]) > 0
            seg = segment_from_action(*(int(a) for a in action)) if wants else None
        if cd_off and len(fruit_pred):
            m["opp"] += 1
        before = env.stats["swipes"]
        obs, _, term, trunc, _ = env.step(action)
        issued = env.stats["swipes"] > before
        m["wants"] += wants
        m["cd_waste"] += wants and not cd_off
        if cd_off and len(fruit_pred) and not issued:
            m["waited"] += 1
        if issued:
            m["issued"] += 1
            if len(fruit_pred) == 0:
                m["no_target"] += 1
            else:
                d = float(seg_point_dist(seg[0], seg[1], fruit_pred).min())
                m["aim"].append(d)
                m["on_target"] += d <= env.sim.radius
        done = term or trunc

    s = env.stats
    executed = len(log)
    end = ("bomb" if (s["bombs"] > 0 and env.sim.bomb_terminates) else
           "miss" if (env.sim.max_misses is not None and s["misses"] >= env.sim.max_misses)
           else "time")
    return dict(
        score=s["score"], fruits=s["fruits"], combos=s["combos"], bombs=s["bombs"],
        misses=s["misses"], steps=s["steps"], executed=executed,
        empty=sum(1 for nf, b in log if nf == 0 and not b), end=end, **m)


def summarize(label, rows):
    tot = lambda k: sum(r[k] for r in rows)
    pct = lambda a, b: 100.0 * a / b if b else float("nan")
    sc = np.array([r["score"] for r in rows])
    aims = [d for r in rows for d in r["aim"]]
    n = len(rows)
    return {
        "policy": label,
        "score": f"{sc.mean():.1f}±{sc.std(ddof=1) / np.sqrt(n):.1f}" if n > 1 else f"{sc.mean():.1f}",
        "swipes": round(tot("issued") / n, 1),
        "fruits/swipe": round(tot("fruits") / max(1, tot("executed")), 2),
        "empty%": round(pct(tot("empty"), tot("executed")), 0),
        "on_target%": round(pct(tot("on_target"), len(aims)), 0),
        "aim_med": round(float(np.median(aims)), 3) if aims else float("nan"),
        "no_target%": round(pct(tot("no_target"), tot("issued")), 0),
        "wait%": round(pct(tot("waited"), tot("opp")), 0),
        "cd_waste%": round(pct(tot("cd_waste"), tot("wants")), 0),
        "bombs": round(tot("bombs") / n, 2),
        "misses": round(tot("misses") / n, 1),
        "ep_steps": round(tot("steps") / n, 0),
        "end b/m/t%": "/".join(str(round(pct(sum(r["end"] == e for r in rows), n)))
                               for e in ("bomb", "miss", "time")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policies", nargs="+", help='"greedy" and/or saved model paths')
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000, help="first eval seed (train_ppo uses 1000)")
    ap.add_argument("--csv", default=None, help="write per-episode rows to this CSV")
    args = ap.parse_args()

    summary, per_ep = [], []
    for spec in args.policies:
        label, env, policy = build_policy(spec)
        rows = [run_episode(env, policy, args.seed + i) for i in range(args.episodes)]
        summary.append(summarize(label, rows))
        per_ep += [{"policy": label, "seed": args.seed + i,
                    **{k: v for k, v in r.items() if k != "aim"}} for i, r in enumerate(rows)]

    keys = list(summary[0])
    widths = {k: max(len(k), *(len(str(s[k])) for s in summary)) for k in keys}
    print("  ".join(k.ljust(widths[k]) for k in keys))
    for s in summary:
        print("  ".join(str(s[k]).ljust(widths[k]) for k in keys))
    print(f"\n{args.episodes} episodes, seeds {args.seed}-{args.seed + args.episodes - 1}; "
          "score is mean±SE. on_target% is a proxy (see file docstring).")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_ep[0]))
            w.writeheader()
            w.writerows(per_ep)
        print("per-episode rows ->", args.csv)


if __name__ == "__main__":
    main()