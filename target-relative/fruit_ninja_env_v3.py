"""Expanded observations for V2; original action modes and physics unchanged."""
from dataclasses import dataclass
import numpy as np
from gymnasium import spaces
from fruit_ninja_env_v2 import (FruitNinjaEnv as V2Env, SimConfig as V2Config,
    RewardConfig, GreedySingleFruitBaseline as V2Greedy, action_mode_from_space)

N_FEAT = 9
N_GLOBAL = 3

@dataclass
class SimConfig(V2Config):
    n_slots: int = 16
    offset_max: float = .03
    separate_rng: bool = True
    bomb_spacing: float = .06
    latency_steps: tuple = (2, 2)
    lookahead: float = .10

class FruitNinjaEnv(V2Env):
    def __init__(self, sim=None, **kwargs):
        super().__init__(sim=sim or SimConfig(), **kwargs)
        self.observation_space = spaces.Box(-2., 2., shape=(self.sim.n_slots*N_FEAT+N_GLOBAL,), dtype=np.float32)

    def _obs(self):
        # Parent populates the exact target slot cache used by parse_action.
        old = super()._obs()
        slots = old[:-1].reshape(self.sim.n_slots, 8)
        out = np.zeros((self.sim.n_slots, N_FEAT), dtype=np.float32)
        out[:, :8] = slots
        present = slots[:, 0] > .5
        y = slots[present, 3]
        vy = slots[present, 5]*2.0
        g = self.sim.gravity
        # Normalize seconds by a conservative 3-second reference.
        out[present, 8] = np.clip((vy+np.sqrt(vy**2+2*g*np.maximum(y,0)))/g/3., 0., 1.)
        limit = self.sim.max_misses
        lives = 1. if limit is None else np.clip((limit-self.stats['misses'])/max(1,limit),0.,1.)
        remaining = np.clip(1.-self.t/max(1,self.max_steps),0.,1.)
        return np.concatenate((out.ravel(), np.array([old[-1],lives,remaining],dtype=np.float32)))

class GreedySingleFruitBaseline(V2Greedy):
    def __call__(self, obs):
        slots = obs[:-N_GLOBAL].reshape(self.sim.n_slots,N_FEAT)
        old = np.concatenate((slots[:,:8].ravel(),obs[-N_GLOBAL:-N_GLOBAL+1]))
        return super().__call__(old)
