"""
diagnose.py - WHY does a policy score what it scores? Measures behavior on the fixed eval
seeds (same 1000+ episodes as train_ppo.py) for greedy, PPO and SAC models.

    python diagnose.py greedy
    python diagnose.py greedy models/base models/sac_base
    python diagnose.py models/checkpoints/sac_long_200000_steps.zip --episodes 100 --csv diag.csv

Each argument is "greedy", "random", or a saved model path (PPO/SAC auto-detected).
--csv exports one averaged row per policy in training-results format.
--per-episode-csv preserves the original detailed export.
Reward/simulation settings are evaluation settings: match them to your training run.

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

from fruit_ninja_env_edited import (
    FruitNinjaEnv, GreedySingleFruitBaseline, N_FEAT, N_GLOBAL,
    RewardConfig, SimConfig, action_mode_from_space, seg_point_dist
)

CSV_FIELDS = "name,algo,action_mode,seed,train_steps,n_envs,gradient_steps,gamma,ent_coef,max_misses,bomb,miss,k2,combo_scale,score,fruits,combos,multi,bombs,misses,swipes,return,ep_steps".split(",")
GAME_FIELDS = "score,fruits,combos,multi,bombs,misses,swipes,return".split(",")


def detect_algo(path):
    zpath = path if path.endswith(".zip") else path + ".zip"
    with zipfile.ZipFile(zpath) as z:
        data = json.loads(z.read("data"))
    if "n_epochs" in data:
        return "ppo"
    if "tau" in data or "target_entropy" in data:
        return "sac"
    raise ValueError(f"Can't tell if {zpath} is PPO or SAC")


def build_policy(spec, sim, reward):
    """Return (label, env, policy, CSV metadata)."""
    if spec in ("greedy", "random"):
        env = FruitNinjaEnv(sim=sim, reward=reward)
        env.action_space.seed(0)
        policy = (GreedySingleFruitBaseline(env.sim) if spec == "greedy"
                  else lambda obs: env.action_space.sample())
        return spec, env, policy, {"name": spec}

    from stable_baselines3 import PPO, SAC
    algo = detect_algo(spec)
    model = (SAC if algo == "sac" else PPO).load(spec, device="cpu")
    mode = action_mode_from_space(model.action_space)
    env = FruitNinjaEnv(sim=sim, reward=reward, action_mode=mode)
    if model.observation_space.shape != env.observation_space.shape:
        raise ValueError(f"{spec}: model observation shape {model.observation_space.shape} "
                         f"does not match environment {env.observation_space.shape}")
    name = spec.replace(chr(92), '/').split('/')[-1].removesuffix('.zip')
    meta = dict(name=name, algo=algo, action_mode=mode,
                seed=getattr(model, "seed", None), train_steps=model.num_timesteps,
                n_envs=getattr(model, "n_envs", None),
                gradient_steps=getattr(model, "gradient_steps", None),
                gamma=model.gamma, ent_coef=model.ent_coef,
                max_misses=sim.max_misses, bomb=reward.bomb, miss=reward.miss,
                k2=reward.combo_bonus_k2, combo_scale=reward.combo_bonus_scale)
    return name, env, lambda obs: model.predict(obs, deterministic=True)[0], meta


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
    try:
        done = False
        while not done:
            slots = obs[:-N_GLOBAL].reshape(n_slots, N_FEAT)
            fruit_pred = np.array([[s[6], s[7]] for s in slots if s[0] > 0.5 and s[1] < 0.5]
                                  ).reshape(-1, 2)
            cd_off = obs[-N_GLOBAL] == 0
            action = policy(obs)
            wants, p0, p1 = env.parse_action(action)
            seg = (p0, p1) if wants else None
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

    finally:
        env._execute_swipe = orig

    s = env.stats
    executed = len(log)
    end = ("bomb" if (s["bombs"] > 0 and env.sim.bomb_terminates) else
           "miss" if (env.sim.max_misses is not None and s["misses"] >= env.sim.max_misses)
           else "time")
    return dict(
        **{k: s[k] for k in GAME_FIELDS}, steps=s["steps"], executed=executed,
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
    ap.add_argument("policies", nargs="+", help='"greedy", "random", and/or saved model paths')
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000, help="first eval seed (train_ppo uses 1000)")
    ap.add_argument("--csv", default=None, help="write averaged training-format CSV")
    ap.add_argument("--per-episode-csv", default=None, help="write detailed episode rows")
    ap.add_argument("--miss", type=float, default=-3.0)
    ap.add_argument("--bomb", type=float, default=-10.0)
    ap.add_argument("--k2", type=float, default=1.0)
    ap.add_argument("--combo-scale", type=float, default=1.0)
    ap.add_argument("--empty-swipe", type=float, default=-0.05)
    ap.add_argument("--spacing", type=float, default=0.06)
    ap.add_argument("--max-misses", type=int, default=3)
    ap.add_argument("--latency", type=int, nargs=2, default=[1, 3])
    args = ap.parse_args()

    if args.episodes < 1:
        ap.error("--episodes must be positive")
    if args.latency[0] < 0 or args.latency[1] < args.latency[0]:
        ap.error("--latency must be a nonnegative ordered range")
    reward = RewardConfig(miss=args.miss, bomb=args.bomb, combo_bonus_k2=args.k2,
                          combo_bonus_scale=args.combo_scale, empty_swipe=args.empty_swipe)
    sim = SimConfig(bomb_spacing=args.spacing, max_misses=args.max_misses or None,
                    latency_steps=tuple(args.latency), lookahead=0.05 * sum(args.latency) / 2)
    summary, per_ep, results = [], [], []
    for spec in args.policies:
        label, env, policy, meta = build_policy(spec, sim, reward)
        print("Evaluating:", label, flush=True)
        rows = [run_episode(env, policy, args.seed + i) for i in range(args.episodes)]
        summary.append(summarize(label, rows))
        means = {k: round(float(np.mean([r[k] for r in rows])), 2) for k in GAME_FIELDS}
        means["ep_steps"] = round(float(np.mean([r["steps"] for r in rows])), 2)
        results.append({**meta, **means})
        env.close()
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
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
            w.writerows(results)
        print("averaged results ->", args.csv)
    if args.per_episode_csv:
        with open(args.per_episode_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_ep[0]))
            w.writeheader()
            w.writerows(per_ep)
        print("per-episode rows ->", args.per_episode_csv)


if __name__ == "__main__":
    main()