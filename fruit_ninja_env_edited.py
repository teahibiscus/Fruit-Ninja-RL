"""Shared Fruit Ninja simulator (V3 observations, unrestricted defaults).
Supports discrete, continuous absolute, and target-relative actions.
Observation: 16 urgency-sorted slots x 9 features + cooldown, lives, time left.
Requires numpy and gymnasium. Old 65-feature checkpoints are incompatible.
"""
from __future__ import annotations

import math
import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np
import gymnasium as gym
from gymnasium import spaces

# --------------------------------------------------------------------------------------
# Action grid (edit these to change the action space)
# --------------------------------------------------------------------------------------
N_CX, N_CY, N_ANG, N_LEN = 12, 10, 8, 4
CX = (np.arange(N_CX) + 0.5) / N_CX                 # swipe-center x positions
CY = (np.arange(N_CY) + 0.5) / N_CY                 # swipe-center y positions
ANGLES = np.arange(N_ANG) * (math.pi / N_ANG)       # 0 .. 157.5 deg (0 = horizontal)
LENGTHS = np.array([0.0, 0.2, 0.4, 0.7])            # index 0 = no swipe
ANG_HORIZONTAL = 0
ANG_VERTICAL = N_ANG // 2                           # 90 deg when N_ANG = 8

N_FEAT = 9   # present, is_bomb, x, y, vx, vy, pred_x, pred_y, time_until_fall
N_GLOBAL = 3  # cooldown, remaining lives, remaining time
V_SCALE = 2.0

# Continuous action mode (for SAC). Action = Box(-1, 1, shape=(5,)):
#   [cx, cy, angle, length, gate]  -> all rescaled below; swipe fires only if gate > 0.
# Same swipe geometry as the discrete grid (centered segment), just not snapped to cells.
N_CONT = 5
MAX_LEN = float(LENGTHS[-1])    # longest swipe, same as the discrete grid
MIN_LEN = 0.05                  # shortest continuous swipe (gate handles "no swipe")

# Target-relative action mode (PPO and SAC share it). Action = Box(-1, 1, shape=(6,)):
#   [target, dx, dy, angle, length, gate]
#   target : -1..1 sweeps the visible FRUITS in urgency order (-1 = most urgent fruit,
#            +1 = least urgent). Bombs are never targets.
#   dx, dy : shift the swipe center away from the target's PREDICTED position (the same
#            pred_x/pred_y the observation shows), by up to OFFSET_MAX in each axis.
#   angle, length, gate: as in the continuous mode.
# Zero geometry coordinates with gate open select a middle fruit and vertical swipe.
# A swipe with no fruit on screen is ignored (no-op, no cost): a swipe needs a target.
N_TGT = 6
OFFSET_MAX = 0.03  # default; configurable via SimConfig.offset_max


def action_mode_from_space(space) -> str:
    """Infer the env action_mode a saved model was trained with from its action space."""
    if isinstance(space, spaces.MultiDiscrete):
        return "discrete"
    dims = {N_CONT: "continuous", N_TGT: "target"}
    return dims[int(space.shape[0])]


@dataclass
class RewardConfig:
    fruit: float = 1.0              # per fruit sliced
    combo_bonus_k2: float = 1.0     # SHAPING bonus for a 2-fruit swipe (anneal to 0 later)
    combo_bonus_scale: float = 1.0  # bonus = scale * k for a swipe that slices k >= 3 fruits
    bomb: float = -10.0             # slicing a bomb
    miss: float = -0.5              # a fruit falls off the bottom unsliced
    swipe_cost: float = -0.02       # every swipe issued (stops swipe-spamming)
    empty_swipe: float = -0.05      # executed swipe hits neither fruit nor bomb


@dataclass
class SimConfig:
    dt: float = 0.05                # seconds per env step (20 decisions / second)
    max_seconds: float = 60.0       # episode length (truncation)
    gravity: float = 1.6
    radius: float = 0.06            # fruit and bomb radius
    n_slots: int = 16                # objects visible to the policy
    swipe_cooldown_steps: int = 3   # minimum spacing between swipes (3 steps = 0.15 s)
    latency_steps: tuple = (1, 3)   # inclusive range sampled per swipe; (0, 0) disables
    p_bomb: float = 0.15            # chance an object is a bomb
    wave_gap: tuple = (0.7, 1.5)    # seconds between waves
    wave_size_probs: tuple = (0.15, 0.25, 0.30, 0.20, 0.10)   # wave sizes 1..5
    stagger: float = 0.12           # objects in a wave launch within this many seconds
    lookahead: float = 0.10         # seconds ahead for the predicted-position features
    bomb_terminates: bool = True    # classic mode: a bomb ends the episode
    max_misses: Optional[int] = 3  # e.g. 3 for "three strikes"; None = never ends the episode


    offset_max: float = OFFSET_MAX  # target mode only
    separate_rng: bool = True
    bomb_spacing: float = 0.06  
    spacing_attempts: int = 40

PRESETS = {
    "main":   dict(),
    "hard":   dict(bomb_spacing=0.0),
    "legacy": dict(bomb_spacing=0.0, max_misses=None),
}

def make_sim(preset: str = "main", **overrides) -> SimConfig:
    sim = SimConfig(**{**PRESETS[preset], **overrides})
    if "lookahead" not in overrides:
        sim.lookahead = sim.dt * (sim.latency_steps[0] + sim.latency_steps[1]) / 2.0
    return sim


def segment_from_action(cx_i: int, cy_i: int, ang_i: int, len_i: int):
    """Return the swipe segment endpoints (p0, p1) for a grid action."""
    c = np.array([CX[cx_i], CY[cy_i]])
    d = np.array([math.cos(ANGLES[ang_i]), math.sin(ANGLES[ang_i])])
    half = 0.5 * LENGTHS[len_i]
    return c - d * half, c + d * half


def segment_from_continuous(a: np.ndarray):
    """Map a continuous action in [-1, 1]^4 (cx, cy, angle, length) to a swipe segment.
    Mirrors segment_from_action: centered at (cx, cy), direction in [0, pi), length in
    [MIN_LEN, MAX_LEN]."""
    u = (np.clip(a[:4], -1.0, 1.0) + 1.0) / 2.0          # -> [0, 1]
    c = np.array([u[0], u[1]])
    ang = u[2] * math.pi
    d = np.array([math.cos(ang), math.sin(ang)])
    half = 0.5 * (MIN_LEN + u[3] * (MAX_LEN - MIN_LEN))
    return c - d * half, c + d * half


def seg_point_dist(p0: np.ndarray, p1: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Distance from each point in pts (n, 2) to the segment p0-p1."""
    d = p1 - p0
    denom = float(d @ d)
    if denom < 1e-12:
        t = np.zeros(len(pts))
    else:
        t = np.clip(((pts - p0) @ d) / denom, 0.0, 1.0)
    proj = p0 + t[:, None] * d
    return np.linalg.norm(pts - proj, axis=1)


class FruitNinjaEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, sim: Optional[SimConfig] = None, reward: Optional[RewardConfig] = None,
                 render_mode: Optional[str] = None, action_mode: str = "discrete"):
        super().__init__()
        assert action_mode in ("discrete", "continuous", "target"), action_mode
        self.action_mode = action_mode
        self.sim = sim or SimConfig()
        if not 0 <= self.sim.offset_max <= .20 or self.sim.bomb_spacing < 0 or self.sim.spacing_attempts < 1:
            raise ValueError("Invalid offset or spacing configuration")
        self.rw = reward or RewardConfig()
        self.render_mode = render_mode
        if action_mode == "discrete":     # default: PPO / greedy baseline (unchanged)
            self.action_space = spaces.MultiDiscrete([N_CX, N_CY, N_ANG, N_LEN])
        elif action_mode == "continuous": # SAC: [cx, cy, angle, length, gate] in [-1, 1]
            self.action_space = spaces.Box(-1.0, 1.0, shape=(N_CONT,), dtype=np.float32)
        else:                             # target-relative: [target, dx, dy, angle, length, gate]
            self.action_space = spaces.Box(-1.0, 1.0, shape=(N_TGT,), dtype=np.float32)
        # per-slot info from the LAST observation, so target actions refer to exactly what
        # the agent saw (filled by _obs)
        self._slot_pred = np.zeros((self.sim.n_slots, 2))
        self._slot_ok = np.zeros(self.sim.n_slots, dtype=bool)   # slot holds a fruit
        self.observation_space = spaces.Box(
            -2.0, 2.0, shape=(self.sim.n_slots * N_FEAT + N_GLOBAL,), dtype=np.float32)
        self.max_steps = int(round(self.sim.max_seconds / self.sim.dt))

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.pos = np.zeros((0, 2))
        self.vel = np.zeros((0, 2))
        self.is_bomb = np.zeros(0, dtype=bool)
        self.seen = np.zeros(0, dtype=bool)      # has the object ever been on screen?
        self.spawn_queue = []                    # (time_s, x0, vx, vy, is_bomb)
        self.pending = []                        # (due_step, p0, p1): swipes in flight
        self.cooldown = 0
        self.next_wave_t = float(self.np_random.uniform(0.2, 0.6))
        self.last_swipe = None                   # (p0, p1, step) for rendering
        self._flash = None   # snapshot at the last hit test (rendering only)
        self.stats = dict(score=0.0, fruits=0, combos=0, multi=0, bombs=0, misses=0,
                          swipes=0, steps=0, empty_swipe=0, **{"return": 0.0})
        # Preserve the world stream exactly as in V2/V3; latency consumes a separate stream.
        rng_copy = copy.deepcopy(self.np_random)
        self.latency_rng = np.random.default_rng(int(rng_copy.integers(0, 2**63)))
        self.trajectory_history = []
        self.spacing_fallbacks = 0
        self.generated = 0
        self.generated_bombs = 0
        return self._obs(), {}

    def step(self, action):
        cfg, rw = self.sim, self.rw
        reward, terminated = 0.0, False
        info = {"sliced": 0, "bomb": False, "missed": 0}

        # 1) issue a swipe (ignored during cooldown or when the length index is 0)
        want_swipe, p0, p1 = self.parse_action(action)
        if want_swipe and self.cooldown == 0:
            lo, hi = cfg.latency_steps
            rng = self.latency_rng if cfg.separate_rng else self.np_random
            delay = int(rng.integers(lo, hi + 1))
            self.pending.append((self.t + delay, p0, p1))
            self.cooldown = cfg.swipe_cooldown_steps
            reward += rw.swipe_cost
            self.stats["swipes"] += 1

        # 2) execute swipes that are due, against the world the agent just observed
        due = [s for s in self.pending if s[0] <= self.t]
        self.pending = [s for s in self.pending if s[0] > self.t]
        for _, p0, p1 in due:
            r, n_fruit, bomb = self._execute_swipe(p0, p1)
            if n_fruit == 0 and not bomb:
                self.stats["empty_swipe"] = self.stats.get("empty_swipe", 0) + 1
                r += rw.empty_swipe
            reward += r
            info["sliced"] += n_fruit
            info["bomb"] = info["bomb"] or bomb
            terminated = terminated or (bomb and cfg.bomb_terminates)

        # 3) advance the world
        n_miss = self._advance_world()
        reward += rw.miss * n_miss
        info["missed"] = n_miss
        self.stats["misses"] += n_miss
        if cfg.max_misses is not None and self.stats["misses"] >= cfg.max_misses:
            terminated = True

        # 4) bookkeeping
        self.t += 1
        self.cooldown = max(0, self.cooldown - 1)
        self.stats["steps"] = self.t
        self.stats["return"] += reward
        truncated = self.t >= self.max_steps
        if terminated or truncated:
            info["episode_stats"] = dict(self.stats)
        return self._obs(), float(reward), bool(terminated), bool(truncated), info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        S = 256
        img = np.full((S, S, 3), 20, dtype=np.uint8)
        yy, xx = np.mgrid[0:S, 0:S]
        X, Y = (xx + 0.5) / S, 1.0 - (yy + 0.5) / S
        age = None if self._flash is None else self.t - self._flash[0]
        if age == 1:     # frame right after a hit test: draw the world as the test saw it
            pos, bomb, hit = self._flash[1], self._flash[2], self._flash[3]
        else:
            pos, bomb, hit = self.pos, self.is_bomb, np.zeros(len(self.pos), dtype=bool)
        for (x, y), b, h in zip(pos, bomb, hit):
            if y < 0:
                continue
            mask = (X - x) ** 2 + (Y - y) ** 2 <= self.sim.radius ** 2
            img[mask] = ((255, 120, 0) if b else (255, 220, 0)) if h else \
                        ((220, 50, 50) if b else (60, 200, 80))      # yellow = sliced fruit
        if self.last_swipe is not None and self.t - self.last_swipe[2] <= 2:
            p0, p1, _ = self.last_swipe
            pts = p0 + np.linspace(0, 1, 120)[:, None] * (p1 - p0)
            px = np.clip((pts[:, 0] * S).astype(int), 0, S - 1)
            py = np.clip(((1.0 - pts[:, 1]) * S).astype(int), 0, S - 1)
            img[py, px] = (255, 255, 255) if self.t - self.last_swipe[2] == 1 else (120, 120, 120)
        return img

    def parse_action(self, action):
        """Turn an action into (wants_swipe, p0, p1). Does NOT check cooldown. Must be called
        with the observation the agent just saw (target mode reads that observation's slots)."""
        if self.action_mode == "discrete":
            cx_i, cy_i, ang_i, len_i = (int(a) for a in action)
            if len_i <= 0:
                return False, None, None
            p0, p1 = segment_from_action(cx_i, cy_i, ang_i, len_i)
            return True, p0, p1
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.action_mode == "continuous":
            if a[4] <= 0.0:                               # gate closed
                return False, None, None
            p0, p1 = segment_from_continuous(a)
            return True, p0, p1
        # ---- target-relative ----
        if a[5] <= 0.0:                                   # gate closed
            return False, None, None
        fruit_slots = np.flatnonzero(self._slot_ok)       # urgency order, bombs excluded
        if len(fruit_slots) == 0:                         # nothing to target -> no-op
            return False, None, None
        k = fruit_slots[min(len(fruit_slots) - 1, int((a[0] + 1.0) / 2.0 * len(fruit_slots)))]
        center = self._slot_pred[k] + a[1:3] * self.sim.offset_max
        u = (a[3:5] + 1.0) / 2.0
        ang = u[0] * math.pi
        half = 0.5 * (MIN_LEN + u[1] * (MAX_LEN - MIN_LEN))
        d = np.array([math.cos(ang), math.sin(ang)])
        return True, center - d * half, center + d * half

    # ------------------------------------------------------------------ rewards
    def _game_bonus(self, k: int) -> float:
        """Fixed 'game score' bonus used ONLY for the score metric. It ignores RewardConfig,
        so `score` stays comparable between runs that use different reward values."""
        return float(k) if k >= 3 else 0.0

    def _combo_bonus(self, k: int) -> float:
        """Training-reward bonus: scale * k for k >= 3, plus optional shaping for k == 2."""
        if k >= 3:
            return self.rw.combo_bonus_scale * k
        return self.rw.combo_bonus_k2 if k == 2 else 0.0

    # ------------------------------------------------------------------ internals
    def _execute_swipe(self, p0, p1):
        """Slice everything the segment touches. Returns (reward, n_fruit, bomb_hit)."""
        self.last_swipe = (p0, p1, self.t)
        visible = self.pos[:, 1] >= 0.0
        if len(self.pos) == 0 or not visible.any():
            return 0.0, 0, False
        hit = visible & (seg_point_dist(p0, p1, self.pos) <= self.sim.radius)
        self._flash = (self.t, self.pos.copy(), self.is_bomb.copy(), hit.copy())
        n_bomb = int((hit & self.is_bomb).sum())
        n_fruit = int((hit & ~self.is_bomb).sum())
        r = n_fruit * self.rw.fruit
        if n_bomb > 0:
            r += self.rw.bomb                 # no combo bonus on a swipe that hits a bomb
            self.stats["bombs"] += 1
        else:
            r += self._combo_bonus(n_fruit)
        if n_fruit > 0:
            self.stats["fruits"] += n_fruit
            self.stats["score"] += n_fruit + (self._game_bonus(n_fruit) if n_bomb == 0 else 0.0)
            if n_fruit >= 2:
                self.stats["multi"] += 1
            if n_fruit >= 3 and n_bomb == 0:
                self.stats["combos"] += 1
        keep = ~hit
        self.pos, self.vel = self.pos[keep], self.vel[keep]
        self.is_bomb, self.seen = self.is_bomb[keep], self.seen[keep]
        return r, n_fruit, n_bomb > 0

    def _spawn_wave_original(self):
        cfg, rng = self.sim, self.np_random
        n = 1 + int(rng.choice(len(cfg.wave_size_probs), p=cfg.wave_size_probs))
        h_wave = rng.uniform(0.55, 0.90)       # shared apex height -> objects form a row
        cx = rng.uniform(0.2, 0.8)
        dx = rng.uniform(-0.3, 0.3)            # shared horizontal drift
        now = self.t * cfg.dt
        for _ in range(n):
            h = float(np.clip(h_wave + rng.uniform(-0.05, 0.05), 0.4, 0.95))
            vy = math.sqrt(2.0 * cfg.gravity * h)
            flight = 2.0 * vy / cfg.gravity
            x0 = float(np.clip(cx + rng.uniform(-0.18, 0.18), 0.05, 0.95))
            x1 = float(np.clip(x0 + dx + rng.uniform(-0.05, 0.05), 0.05, 0.95))
            vx = (x1 - x0) / flight
            launch = now + float(rng.uniform(0.0, cfg.stagger))
            bomb = bool(rng.random() < cfg.p_bomb)
            self.spawn_queue.append((launch, x0, vx, vy, bomb))

    def _path(self, obj):
        launch, x, vx, vy, bomb = obj
        dt = self.sim.dt
        # Match queued launch test and first physics update in parent.
        k = int(math.ceil(launch / dt))
        while k * dt < launch:
            k += 1
        while (k-1)*dt >= launch:
            k -= 1
        t = np.arange(1, int(math.ceil(2*vy/self.sim.gravity/dt))+3)*dt
        p = np.column_stack((x+vx*t, -.03+vy*t-.5*self.sim.gravity*t*t))
        valid = (p[:,1]>=0) & (p[:,0]>=-.15) & (p[:,0]<=1.15)
        return k + np.flatnonzero(valid) + 1, p[valid], bomb

    def _clearance(self, path):
        ts, ps, bomb = path
        best = float('inf')
        for ot, op, ob in self.trajectory_history:
            if ob == bomb:
                continue
            _, i, j = np.intersect1d(ts, ot, return_indices=True)
            if len(i):
                best = min(best, float(np.linalg.norm(ps[i]-op[j], axis=1).min()))
        return best

    def _spawn_wave(self):
        if self.sim.bomb_spacing == 0:
            before=len(self.spawn_queue)
            self._spawn_wave_original()
            new=self.spawn_queue[before:]
            self.generated+=len(new)
            self.generated_bombs+=sum(int(x[4]) for x in new)
            return
        cfg, rng = self.sim, self.np_random
        n = 1 + int(rng.choice(len(cfg.wave_size_probs), p=cfg.wave_size_probs))
        h_wave = rng.uniform(.55,.90)
        cx = rng.uniform(.2,.8)
        drift = rng.uniform(-.3,.3)
        now = self.t*cfg.dt
        self.trajectory_history = [p for p in self.trajectory_history if len(p[0]) and p[0][-1]>=self.t]
        # Preserve wave size and sampled object types; never delete a bomb or fruit.
        for _ in range(n):
            bomb = bool(rng.random()<cfg.p_bomb)
            best, best_path, clearance = None, None, -1.
            for attempt in range(cfg.spacing_attempts):
                h = float(np.clip(h_wave+rng.uniform(-.05,.05),.4,.95))
                vy = math.sqrt(2*cfg.gravity*h)
                # First try original distribution; broaden horizontal placement on retries.
                spread = .18 if attempt == 0 else .45
                x0 = float(np.clip(cx+rng.uniform(-spread,spread),.05,.95))
                x1 = float(np.clip(x0+drift+rng.uniform(-.05,.05),.05,.95))
                obj = (now+float(rng.uniform(0,cfg.stagger)),x0,(x1-x0)/(2*vy/cfg.gravity),vy,bomb)
                path = self._path(obj)
                d = self._clearance(path)
                if d > clearance:
                    best, best_path, clearance = obj, path, d
                if d >= cfg.bomb_spacing:
                    break
            self.spacing_fallbacks += int(clearance < cfg.bomb_spacing)
            self.generated += 1
            self.generated_bombs += int(bomb)
            self.spawn_queue.append(best)
            self.trajectory_history.append(best_path)

    def _advance_world(self) -> int:
        cfg = self.sim
        now = self.t * cfg.dt
        while now >= self.next_wave_t:
            self._spawn_wave()
            self.next_wave_t += float(self.np_random.uniform(*cfg.wave_gap))
        ready = [s for s in self.spawn_queue if s[0] <= now]
        if ready:
            self.spawn_queue = [s for s in self.spawn_queue if s[0] > now]
            new_pos = np.array([[s[1], -0.03] for s in ready])
            new_vel = np.array([[s[2], s[3]] for s in ready])
            self.pos = np.vstack([self.pos, new_pos])
            self.vel = np.vstack([self.vel, new_vel])
            self.is_bomb = np.concatenate([self.is_bomb, [s[4] for s in ready]])
            self.seen = np.concatenate([self.seen, np.zeros(len(ready), dtype=bool)])
        if len(self.pos) == 0:
            return 0
        g, dt = cfg.gravity, cfg.dt
        self.pos[:, 0] += self.vel[:, 0] * dt
        self.pos[:, 1] += self.vel[:, 1] * dt - 0.5 * g * dt * dt
        self.vel[:, 1] -= g * dt
        self.seen |= self.pos[:, 1] >= 0.0
        gone = (self.seen & (self.pos[:, 1] < 0.0)) | (self.pos[:, 0] < -0.15) | (self.pos[:, 0] > 1.15)
        n_miss = int((gone & self.seen & ~self.is_bomb).sum())   # a falling bomb is not a miss
        keep = ~gone
        self.pos, self.vel = self.pos[keep], self.vel[keep]
        self.is_bomb, self.seen = self.is_bomb[keep], self.seen[keep]
        return n_miss

    def _obs(self) -> np.ndarray:
        cfg = self.sim
        N, g, tau = cfg.n_slots, cfg.gravity, cfg.lookahead
        obs = np.zeros(N * N_FEAT + N_GLOBAL, dtype=np.float32)
        self._slot_pred = np.zeros((N, 2))
        self._slot_ok = np.zeros(N, dtype=bool)
        vis = np.flatnonzero(self.pos[:, 1] >= 0.0) if len(self.pos) else np.array([], dtype=int)
        if len(vis):
            y, vy = self.pos[vis, 1], self.vel[vis, 1]
            t_fall = (vy + np.sqrt(vy ** 2 + 2.0 * g * np.maximum(y, 0.0))) / g
            order = vis[np.argsort(t_fall)][:N]          # slot 0 = soonest to leave the screen
            for slot, i in enumerate(order):
                x, y = self.pos[i]
                vx, vy = self.vel[i]
                px = x + vx * tau
                py = y + vy * tau - 0.5 * g * tau ** 2
                self._slot_pred[slot] = (px, py)
                self._slot_ok[slot] = not self.is_bomb[i]
                obs[slot * N_FEAT:(slot + 1) * N_FEAT] = [
                    1.0, float(self.is_bomb[i]), x, y, vx / V_SCALE, vy / V_SCALE, px, py, 0.0]
        # Match V3's float32 calculation and normalization for checkpoint compatibility.
        obs = np.clip(obs, -2.0, 2.0)
        slots = obs[:-N_GLOBAL].reshape(N, N_FEAT)
        present = slots[:, 0] > .5
        y = slots[present, 3]
        vy = slots[present, 5] * V_SCALE
        slots[present, 8] = np.clip((vy + np.sqrt(vy**2 + 2*g*np.maximum(y, 0)))/g/3., 0., 1.)
        limit = cfg.max_misses
        lives = 1. if limit is None else np.clip((limit-self.stats['misses'])/max(1,limit),0.,1.)
        remaining = np.clip(1.-self.t/max(1,self.max_steps),0.,1.)
        obs[-N_GLOBAL:] = [self.cooldown / max(1, cfg.swipe_cooldown_steps), lives, remaining]
        return obs


# ======================================================================================
# Baseline (stands in for the prior-work heuristic) and an evaluation helper
# ======================================================================================
class GreedySingleFruitBaseline:
    """Most urgent fruit -> short vertical swipe through its predicted position,
    skipping targets whose swipe passes near a bomb. One fruit per swipe, no combo logic."""

    def __init__(self, sim: Optional[SimConfig] = None, bomb_margin: float = 0.10):
        self.sim = sim or SimConfig()
        self.margin = bomb_margin

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        noop = np.array([0, 0, 0, 0])
        if obs[-N_GLOBAL] > 0:
            return noop
        slots = obs[:-N_GLOBAL].reshape(self.sim.n_slots, N_FEAT)
        bombs = np.array([s[6:8] for s in slots if s[0] > 0.5 and s[1] > 0.5]).reshape(-1, 2)
        for s in slots:                                   # already sorted by urgency
            if s[0] < 0.5 or s[1] > 0.5:
                continue
            px, py = float(s[6]), float(s[7])
            if not (0.02 < py < 0.98):
                continue
            a = np.array([np.abs(CX - px).argmin(), np.abs(CY - py).argmin(), ANG_VERTICAL, 1])
            p0, p1 = segment_from_action(*a)
            if len(bombs) and (seg_point_dist(p0, p1, bombs) < self.sim.radius + self.margin).any():
                continue
            return a
        return noop


def evaluate(env: FruitNinjaEnv, policy, n_episodes: int = 20, seed: int = 0) -> dict:
    """Run `policy(obs) -> action` and return mean episode stats (score, combos, bombs...)."""
    rows = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(policy(obs))
            done = term or trunc
        rows.append(info["episode_stats"])
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


if __name__ == "__main__":
    env = FruitNinjaEnv()
    rand = lambda obs: env.action_space.sample()
    greedy = GreedySingleFruitBaseline(env.sim)
    for name, pol in [("random", rand), ("greedy single-fruit", greedy)]:
        stats = evaluate(env, pol, n_episodes=20)
        print(f"{name:22s}", {k: round(v, 2) for k, v in stats.items()})