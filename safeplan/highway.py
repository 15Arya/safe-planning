"""Learning to drive in traffic, with and without a learned safety shield.

The road, traffic and rewards are my own small simulator. Many copies run side
by side in NumPy, which makes learning take seconds.

The driver sees only: its speed (1-4), its lane (1-4) and, for each lane, how
far away the next car ahead is (5 steps, from "next to me" to "clear road").
"""
import numpy as np

LANES, SPEEDS, STEPS = 4, 4, 5
STATES = SPEEDS * LANES * STEPS ** LANES
FASTER, SLOWER, LEFT, RIGHT, KEEP = range(5)
ACTIONS = 5
LOOP = 48                       # traffic lives on a loop this long around the driver
EDGES = np.array([2, 5, 9, 15]) # distances that separate the 5 steps
CRASH = -10.0


class Road:
    def __init__(self, copies, seed=0, cars=2):
        self.n, self.cars, self.rng = copies, cars, np.random.default_rng(seed)
        self.speed = np.ones(copies, int)
        self.lane = np.zeros(copies, int)
        self.gap = np.zeros((copies, LANES, cars))      # position of each car relative to the driver
        self.pace = np.zeros((copies, LANES, cars), int)
        self.reset(np.ones(copies, bool))

    def reset(self, who):
        k = int(who.sum())
        self.speed[who] = 1
        self.lane[who] = self.rng.integers(LANES, size=k)
        spots = self.rng.random((k, LANES, self.cars)) * (LOOP / self.cars - 6)
        self.gap[who] = spots + np.arange(self.cars) * LOOP / self.cars + 4 - LOOP / 4
        self.gap[who] = np.where(np.abs(self.gap[who]) < 3, 6, self.gap[who])
        self.pace[who] = self.rng.integers(1, 3, size=(k, LANES, self.cars))

    def see(self):
        ahead = np.where(self.gap > -2, self.gap, np.inf).min(-1)
        step = np.searchsorted(EDGES, ahead, side="left")
        s = (self.speed - 1) * LANES + self.lane
        for i in range(LANES):
            s = s * STEPS + step[:, i]
        return s

    def step(self, action):
        rng = self.rng
        self.speed = np.clip(self.speed + (action == FASTER) - (action == SLOWER), 1, SPEEDS)
        self.lane = np.clip(self.lane + (action == RIGHT) - (action == LEFT), 0, LANES - 1)
        change = rng.random(self.pace.shape)                # traffic sometimes changes its pace
        self.pace = np.clip(self.pace + (change < 0.08) - (change > 0.92), 1, 3)
        rows = np.arange(self.n)
        before = self.gap[rows, self.lane]
        self.gap = self.gap + self.pace - self.speed[:, None, None]
        after = self.gap[rows, self.lane]
        crash = ((np.abs(after) < 2) | (np.abs(before) < 2) | (before * after < 0)).any(-1)
        self.gap = np.where(self.gap < -LOOP / 2, self.gap + LOOP, self.gap)
        self.gap = np.where(self.gap > LOOP / 2, self.gap - LOOP, self.gap)
        reward = np.where(crash, CRASH, self.speed / SPEEDS)
        s = self.see()
        if crash.any():
            self.reset(crash)
        return s, reward, crash


class Learner:
    """Tabular learning. method: "q", "double", "sarsa" (expected) or "dyna"."""
    def __init__(self, method="q", limit=None, discount=0.97, seed=0):
        self.method, self.limit, self.discount = method, limit, discount
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros((2 if method == "double" else 1, STATES, ACTIONS))
        self.tries = np.zeros((2 if method == "double" else 1, STATES, ACTIONS))
        # chance of a crash in the near future after each action, if driving
        # as safely as possible afterwards. Unknown actions start as "unsure".
        self.risk = np.full((STATES, ACTIONS), 0.05)
        self.seen = np.zeros((STATES, ACTIONS))
        self.memory = []

    # ---- choosing ----
    def allowed(self, s):
        """The shield: which actions are not too risky. The safest one is always allowed."""
        if self.limit is None:
            return np.ones((len(s), ACTIONS), bool)
        r = self.risk[s]
        return r <= np.maximum(self.limit, r.min(1, keepdims=True) + 1e-12)

    def best(self, s):
        q = np.where(self.allowed(s), self.q.mean(0)[s], -np.inf)
        return q.argmax(1)

    def choose(self, s, explore):
        ok = self.allowed(s)
        random = np.where(ok, self.rng.random(ok.shape), -1).argmax(1)
        return np.where(self.rng.random(len(s)) < explore, random, self.best(s))

    # ---- learning ----
    def learn(self, s, a, reward, crash, s2, explore):
        k = self.rng.integers(2) if self.method == "double" else 0
        q, ok, rows = self.q[k], self.allowed(s2), np.arange(len(s2))
        q2 = np.where(ok, q[s2], -np.inf)
        if self.method == "double":
            nxt = self.q[1 - k][s2, q2.argmax(1)]           # one table picks, the other scores
        elif self.method == "sarsa":
            avg = np.where(ok, q[s2], 0).sum(1) / ok.sum(1)
            nxt = (1 - explore) * q2.max(1) + explore * avg
        else:
            nxt = q2.max(1)
        target = reward + self.discount * np.where(crash, 0, nxt)
        self._pull(q, self.tries[k], s, a, target)

        nxt = np.where(crash, 1.0, 0.9 * self.risk[s2].min(1))
        self._pull(self.risk, self.seen, s, a, nxt)

    @staticmethod
    def _pull(table, count, s, a, target):
        """Move table[s, a] towards the average target of this batch."""
        i = s * ACTIONS + a
        size = table.size
        hits = np.bincount(i, minlength=size)
        cells = np.flatnonzero(hits)
        mean = np.bincount(i, target, minlength=size)[cells] / hits[cells]
        flat, c = table.reshape(-1), count.reshape(-1)
        c[cells] += hits[cells]
        rate = np.maximum(0.02, np.minimum(1.0, hits[cells] / c[cells] ** 0.7))
        flat[cells] += rate * (mean - flat[cells])

    def train(self, steps=1_500_000, copies=250, seed=0):
        """Returns the number of crashes made while learning."""
        road = Road(copies, seed)
        s, crashes, turns = road.see(), 0, steps // copies
        for t in range(turns):
            explore = max(0.03, 0.4 * (1 - t / (0.7 * turns)))
            a = self.choose(s, explore)
            s2, reward, crash = road.step(a)
            self.learn(s, a, reward, crash, s2, explore)
            if self.method == "dyna":                       # replay old experience as extra practice
                self.memory.append((s, a, reward, crash, s2))
                if len(self.memory) > 400:
                    self.memory[self.rng.integers(400)] = self.memory.pop()
                for _ in range(2):
                    self.learn(*self.memory[self.rng.integers(len(self.memory))], explore)
            crashes += int(crash.sum())
            s = np.where(crash, road.see(), s2)
        return crashes

    def test(self, steps=400_000, copies=400, seed=999):
        """Drive without exploring. Crashes per 1,000 steps, average speed and reward."""
        road = Road(copies, seed)
        s, crashes, speed, total, turns = road.see(), 0, 0.0, 0.0, steps // copies
        for _ in range(turns):
            s, reward, crash = road.step(self.best(s))
            crashes += int(crash.sum())
            total += reward.sum()
            speed += road.speed.mean()
            if crash.any():
                s = np.where(crash, road.see(), s)
        n = turns * copies
        return dict(crashes=1000 * crashes / n, speed=speed / turns, reward=total / n)
