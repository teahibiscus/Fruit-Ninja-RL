import numpy as np
from fruit_ninja_env import FruitNinjaEnv, SimConfig, GreedySingleFruitBaseline
from eval_baselines import ApexComboBaseline, run

KEYS = ("score", "fruits", "combos", "bombs", "misses", "swipes", "steps")

def summarize(rows):
    return {k: f"{np.mean([r[k] for r in rows]):.2f}±{np.std([r[k] for r in rows]):.2f}"
            for k in KEYS}

sim = SimConfig(max_misses=3)     # classic mode
env = FruitNinjaEnv(sim=sim)

print(f"{'greedy':22s}", summarize(run(env, GreedySingleFruitBaseline(sim))))
for min_k in (2, 3):
    for shrink in (0.6, 0.8, 1.0):
        pol = ApexComboBaseline(sim, min_k=min_k, shrink=shrink)
        print(f"{f'apex k={min_k} shrink={shrink}':22s}", summarize(run(env, pol)))