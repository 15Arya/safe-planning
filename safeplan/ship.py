"""A ship must reach a fort, collect treasure and avoid two moving pirates.

Three questions are studied here:
  solve()        what is the best plan when the pirates can always be seen?
  careful()      what is the best plan if the chance of being caught must stay low?
  sail()         what if pirates are only visible when they are close (fog)?

Map symbols:  S ship   F fort   T treasure   L land   1 2 pirates   ! pirate waters
Each turn both pirates move, then the ship. Wind sometimes pushes the ship in
another direction. The trip ends at the fort or in a cell with a pirate.
"""
from dataclasses import dataclass

import numpy as np

MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])     # up, down, left, right
NAMES = ("up", "down", "left", "right")


@dataclass
class Rules:
    steady: float = 0.9             # chance that the ship goes where it is steered
    pirate_moves: tuple = ((0.25, 0.25, 0.25, 0.25), (0.25, 0.25, 0.25, 0.25))
    step: float = -0.05
    treasure: float = 3.0
    fort: float = 5.0
    caught: float = -1.0
    discount: float = 0.99


class Sea:
    def __init__(self, text, rules=None):
        self.rules = r = rules or Rules()
        self.grid = g = [list(line.strip()) for line in text.strip().splitlines()]
        if len({len(row) for row in g}) != 1:
            raise ValueError("every line of the map must have the same length")
        cells = {(i, j): c for i, row in enumerate(g) for j, c in enumerate(row)}
        if set(cells.values()) - set("SFTL12!."):
            raise ValueError("unknown symbol in the map")
        find = lambda c: [p for p, x in cells.items() if x == c]
        for c in "SF12":
            if len(find(c)) != 1:
                raise ValueError(f"the map needs exactly one {c}")
        self.water = [p for p in cells if cells[p] != "L"]
        self.index = {p: i for i, p in enumerate(self.water)}
        self.start, self.fort = self.index[find("S")[0]], self.index[find("F")[0]]
        self.treasures = [self.index[p] for p in find("T")]
        self.waters = [self._waters(cells, find(c)[0]) for c in "12"]
        if set(self.waters[0]) & set(self.waters[1]):
            raise ValueError("the two pirates must have separate waters")

        self.go = np.array([[self.index.get((i + a, j + b), self.index[i, j]) for a, b in MOVES]
                            for i, j in self.water])
        slip = (1 - r.steady) / 3
        self.wind = np.full((4, 4), slip) + np.eye(4) * (r.steady - slip)   # wind[steered, moved]
        self.drift = [self._drift(w, p) for w, p in zip(self.waters, r.pirate_moves)]
        self.hit = [np.array([[c == w for w in ws] for c in range(len(self.water))]) for ws in self.waters]
        self.masks = 1 << len(self.treasures)
        # take[c, m] = treasures left after arriving in cell c with m left
        self.take = np.array([[m & ~sum(1 << k for k, t in enumerate(self.treasures) if t == c)
                               for m in range(self.masks)] for c in range(len(self.water))])

    def _waters(self, cells, home):
        seen, todo = {home}, [home]
        while todo:
            i, j = todo.pop()
            for a, b in MOVES:
                q = (i + int(a), j + int(b))
                if cells.get(q) in ("!", "1", "2") and q not in seen:
                    seen.add(q)
                    todo.append(q)
        return sorted(self.index[p] for p in seen)

    def _drift(self, waters, probs):
        at, P = {c: k for k, c in enumerate(waters)}, np.zeros((len(waters),) * 2)
        for c, k in at.items():
            for p, to in zip(probs, self.go[c]):
                P[k, at.get(int(to), k)] += p       # a pirate stays if it would leave its waters
        return P


class Plan:
    """value[m, ship, p1, p2] and worth[m, ship, p1, p2, action]."""
    def __init__(self, sea, fear=0.0, tol=1e-5):
        self.sea, self.fear = sea, fear
        r, C = sea.rules, len(sea.water)
        n1, n2 = map(len, sea.waters)
        self.value = np.zeros((sea.masks, C, n1, n2))
        self.worth = np.zeros((sea.masks, C, n1, n2, 4))
        meet = sea.hit[0][:, :, None] | sea.hit[1][:, None, :]
        for m in range(sea.masks):              # fewer treasures left comes first
            left = sea.take[:, m]
            got = left != m
            for _ in range(5000):
                # value of arriving in each cell, with the pirates already moved
                future = self.value[left, np.arange(C)]
                arrive = r.step + got[:, None, None] * r.treasure + r.discount * future
                arrive[sea.fort] = r.step + r.fort
                arrive = np.where(meet, r.step + r.caught - fear, arrive)
                worth = self._turn(arrive)
                new = worth.max(-1)
                gap = np.abs(new - self.value[m]).max()
                self.value[m] = new
                if gap < tol:
                    break
            self.worth[m] = worth
        self.act = self.worth.argmax(-1)

    def _turn(self, arrive):
        """Average over pirate moves and wind; one column per steering choice."""
        a, b = self.sea.drift
        soon = np.einsum("ij,cjl,kl->cik", a, arrive, b, optimize=True)
        return np.einsum("cmij,sm->cijs", soon[self.sea.go], self.sea.wind, optimize=True)

    def outcome(self):
        """Exact results of following this plan: chance of being caught, chance of
        reaching the fort, and average treasures. Pirates start in a random cell."""
        sea, C = self.sea, len(self.sea.water)
        meet = sea.hit[0][:, :, None] | sea.hit[1][:, None, :]
        out = np.zeros((3,) + self.value.shape)
        for m in range(sea.masks):
            left = sea.take[:, m]
            got = (np.array([bin(m).count("1") for _ in left])
                   - np.array([bin(x).count("1") for x in left]))
            for _ in range(5000):
                biggest = 0
                for k in range(3):
                    arrive = out[k][left, np.arange(C)] + (got[:, None, None] if k == 2 else 0)
                    arrive[sea.fort] = k == 1
                    arrive = np.where(meet, float(k == 0), arrive)
                    new = np.take_along_axis(self._turn(arrive), self.act[m][..., None], -1)[..., 0]
                    biggest = max(biggest, np.abs(new - out[k][m]).max())
                    out[k][m] = new
                if biggest < 1e-6:
                    break
        mean = out[:, sea.masks - 1, sea.start].mean((1, 2))
        return dict(zip(("caught", "arrived", "treasures"), map(float, mean)))


def careful(sea, limit, must_arrive=0.9, rounds=14):
    """Best plan found whose chance of being caught is at most `limit`, or None.

    A price ("fear") is added to being caught. Raising it makes the plan safer,
    so a halving search finds the lowest price that respects the limit.

    Too much fear has a loophole: a ship that hides forever is never caught. So
    a plan only counts if it also reaches the fort often enough.
    """
    low, high, best = 0.0, None, None
    fear = 0.0
    for _ in range(rounds + 8):
        plan = Plan(sea, fear)
        o = plan.outcome()
        if o["caught"] <= limit:
            high = fear
            if o["arrived"] >= must_arrive:
                best = plan
            if fear == 0:
                break
        else:
            low = fear
        if high is None:
            if fear > 1e4:
                break
            fear = max(1.0, 4 * fear)
        else:
            if high - low < 0.02 * high:
                break
            fear = (low + high) / 2
    return best


def sail(plan, captain="belief", sight=2, trips=2000, seed=0, max_turns=300):
    """Simulate many trips at once. `captain` decides how unseen pirates are handled:

    sees all   always knows where both pirates are
    belief     keeps the chance of each pirate being in each cell, and averages over it
    best guess acts as if each pirate is in its single most likely cell
    ignores    pays attention to a pirate only while it can see it

    Pirates start in a random cell of their waters, unknown to the captain.
    """
    sea, rng, n = plan.sea, np.random.default_rng(seed), trips
    r = sea.rules
    ship = np.full(n, sea.start)
    left = np.full(n, sea.masks - 1)
    real = [rng.integers(len(w), size=n) for w in sea.waters]
    belief = [np.full((n, len(w)), 1 / len(w)) for w in sea.waters]
    place = np.array(sea.water)
    near = [np.abs(place[:, None] - place[w][None]).max(-1) <= sight for w in sea.waters]
    calm = None
    if captain == "ignores":                    # what the ship would do with no pirates about
        calm = _no_pirates(sea).worth[:, :, 0, 0]
    alive, reward, scale = np.ones(n, bool), np.zeros(n), 1.0
    caught, arrived, loot = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, int)
    turns = np.zeros(n, int)
    visits = np.zeros(len(sea.water))
    rows = np.arange(n)
    for _ in range(max_turns):
        if not alive.any():
            break
        seen = [near[k][ship, real[k]] for k in (0, 1)]
        for k in (0, 1):                        # look around
            b = np.where(near[k][ship], 0.0, belief[k])     # not where I can see and it is absent
            total = b.sum(1, keepdims=True)
            b = np.divide(b, total, out=np.full_like(b, 1 / b.shape[1]), where=total > 0)
            exact = np.eye(b.shape[1])[real[k]]
            belief[k] = np.where(seen[k][:, None], exact, b)
        table = plan.worth[left, ship]          # trips, p1, p2, actions
        if captain == "sees all":
            q = table[rows, real[0], real[1]]
        elif captain == "belief":
            q = np.einsum("ni,nj,nija->na", belief[0], belief[1], table, optimize=True)
        elif captain == "best guess":
            q = table[rows, belief[0].argmax(1), belief[1].argmax(1)]
        elif captain == "ignores":
            known = table[rows, belief[0].argmax(1), belief[1].argmax(1)]
            q = np.where((seen[0] | seen[1])[:, None], known, calm[left, ship])
        else:
            raise ValueError("unknown captain")
        steer = q.argmax(1)

        for k in (0, 1):                        # pirates move, and the belief follows
            pick = (rng.random(n)[:, None] > sea.drift[k][real[k]].cumsum(1)).sum(1)
            real[k] = np.where(alive, np.minimum(pick, len(sea.waters[k]) - 1), real[k])
            belief[k] = np.einsum("ni,ij->nj", belief[k], sea.drift[k])
        moved = (rng.random(n)[:, None] > sea.wind[steer].cumsum(1)).sum(1).clip(max=3)
        ship = np.where(alive, sea.go[ship, moved], ship)
        hit = alive & (sea.hit[0][ship, real[0]] | sea.hit[1][ship, real[1]])
        home = alive & ~hit & (ship == sea.fort)
        after = sea.take[ship, left]
        got = np.where(alive & ~hit, after != left, False)
        left = np.where(got, after, left)
        gain = r.step + hit * r.caught + home * r.fort + got * r.treasure
        reward += np.where(alive, scale * gain, 0)
        turns += alive
        visits += np.bincount(ship[alive], minlength=len(visits))
        scale *= r.discount
        caught |= hit
        arrived |= home
        loot += got
        alive &= ~(hit | home)
    return dict(reward=reward.mean(), error=reward.std() / n ** 0.5, caught=caught.mean(),
                arrived=arrived.mean(), treasures=loot.mean(), turns=turns.mean(), visits=visits / n)


def _no_pirates(sea):
    """The same sea with one harmless pirate cell each, used by the careless captain."""
    calm = object.__new__(Sea)
    calm.__dict__.update(sea.__dict__)
    calm.waters = [w[:1] for w in sea.waters]
    calm.drift = [np.ones((1, 1))] * 2
    calm.hit = [np.zeros((len(sea.water), 1), bool)] * 2
    return Plan(calm)
