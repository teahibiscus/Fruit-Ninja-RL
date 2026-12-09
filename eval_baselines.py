import numpy as np
from fruit_ninja_env import (
    FruitNinjaEnv, SimConfig, GreedySingleFruitBaseline, segment_from_action,
    seg_point_dist, N_CX, N_CY, N_FEAT, CX, CY, ANG_HORIZONTAL, ANG_VERTICAL,
)


class ApexComboBaseline(GreedySingleFruitBaseline):
    """Ceiling check: horizontal multi-fruit swipe if one exists, else slice singles on the way down."""
    def __init__(self, sim=None, bomb_margin=0.10, min_k=3, shrink=0.8):
        super().__init__(sim, bomb_margin)
        self.min_k = min_k
        self.shrink = shrink
        self.cands = [(cx, cy, ANG_HORIZONTAL, ln)
                      for cx in range(N_CX) for cy in range(N_CY) for ln in (2, 3)]
        self.segs = [segment_from_action(*a) for a in self.cands]

    def __call__(self, obs):
        noop = np.array([0, 0, 0, 0])
        if obs[-1] > 0:
            return noop
        slots = obs[:-1].reshape(self.sim.n_slots, N_FEAT)
        slots = slots[slots[:, 0] > 0.5]
        fruit = slots[slots[:, 1] < 0.5][:, 6:8]
        bombs = slots[slots[:, 1] > 0.5][:, 6:8]
        r = self.sim.radius

        def bomb_near(p0, p1):
            return len(bombs) > 0 and (seg_point_dist(p0, p1, bombs) < r + self.margin).any()

        if len(fruit) >= self.min_k:
            best, best_k = None, self.min_k - 1
            for a, (p0, p1) in zip(self.cands, self.segs):
                k = int((seg_point_dist(p0, p1, fruit) <= self.shrink * r).sum())
                if k > best_k and not bomb_near(p0, p1):
                    best, best_k = np.array(a), k
            if best is not None:
                return best

        for s in slots:                      # fallback: only fruit already past apex
            if s[1] > 0.5 or s[5] >= 0:
                continue
            px, py = float(s[6]), float(s[7])
            if not (0.02 < py < 0.98):
                continue
            a = np.array([np.abs(CX - px).argmin(), np.abs(CY - py).argmin(), ANG_VERTICAL, 1])
            if not bomb_near(*segment_from_action(*a)):
                return a
        return noop


def run(env, policy, n_episodes=50, seed=1000):
    rows = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(policy(obs))
            done = term or trunc
        rows.append(info["episode_stats"])
    return rows


if __name__ == "__main__":
    for label, max_misses in [("3 strikes", 3), ("no max_misses", None)]:
        sim = SimConfig(max_misses=max_misses)
        env = FruitNinjaEnv(sim=sim)
        print(f"\n=== {label} ===")
        for name, pol in [("greedy", GreedySingleFruitBaseline(sim)),
                          ("apex_combo", ApexComboBaseline(sim))]:
            rows = run(env, pol)
            out = {}
            for k in ("score", "fruits", "combos", "multi", "bombs", "misses", "swipes", "whiffs", "steps"):
                v = np.array([r[k] for r in rows], dtype=float)
                out[k] = f"{v.mean():.2f}±{v.std():.2f}"
            print(f"{name:11s}", out)