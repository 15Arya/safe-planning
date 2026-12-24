import itertools
import unittest
from pathlib import Path

import numpy as np

from safeplan.highway import ACTIONS, CRASH, STATES, Learner, Road
from safeplan.ship import Plan, Rules, Sea, careful, sail

MAPS = Path(__file__).parent.parent / "maps"
TINY = "S.!1\n....\n2!TF"


class Ship(unittest.TestCase):
    def test_chances_add_up(self):
        sea = Sea((MAPS / "bay.txt").read_text())
        for d in sea.drift:
            np.testing.assert_allclose(d.sum(1), 1)
        np.testing.assert_allclose(sea.wind.sum(1), 1)

    def test_value_matches_simulation(self):
        for name in ("bay", "strait", "channel"):
            plan = Plan(Sea((MAPS / f"{name}.txt").read_text()))
            r = sail(plan, "sees all", trips=8000, seed=3)
            v = plan.value[-1, plan.sea.start].mean()
            self.assertLess(abs(v - r["reward"]), 4 * r["error"])
            o = plan.outcome()
            for k in ("caught", "arrived"):
                self.assertLess(abs(o[k] - r[k]), 4 * (o[k] * (1 - o[k]) / 8000) ** 0.5 + 1e-3)

    def test_plan_is_the_best_one(self):
        """Policy checked against a slow, separate calculation, one state at a time."""
        sea = Sea(TINY, Rules(steady=0.8))
        plan, r = Plan(sea, tol=1e-10), sea.rules
        rng = np.random.default_rng(0)
        for _ in range(60):
            m, c = rng.integers(sea.masks), rng.integers(len(sea.water))
            i, j = (rng.integers(len(w)) for w in sea.waters)
            best = -np.inf
            for steer in range(4):
                total = 0
                for mv, i2, j2 in itertools.product(range(4), range(len(sea.waters[0])), range(len(sea.waters[1]))):
                    p = (0.8 if mv == steer else 0.2 / 3) * sea.drift[0][i, i2] * sea.drift[1][j, j2]
                    c2 = sea.go[c, mv]
                    if c2 in (sea.waters[0][i2], sea.waters[1][j2]):
                        x = r.step + r.caught
                    elif c2 == sea.fort:
                        x = r.step + r.fort
                    else:
                        m2 = sea.take[c2, m]
                        x = r.step + (m2 != m) * r.treasure + r.discount * plan.value[m2, c2, i2, j2]
                    total += p * x
                best = max(best, total)
            self.assertAlmostEqual(best, plan.value[m, c, i, j], places=6)

    def test_risk_limit_is_kept(self):
        sea = Sea((MAPS / "strait.txt").read_text())
        free = Plan(sea).outcome()
        for limit in (0.02, 0.005):
            o = careful(sea, limit).outcome()
            self.assertLessEqual(o["caught"], limit)
            self.assertLessEqual(o["treasures"], free["treasures"] + 1e-6)

    def test_hiding_does_not_count_as_safe(self):
        sea = Sea((MAPS / "channel.txt").read_text())
        self.assertIsNone(careful(sea, 0.005))

    def test_tracking_pirates_helps_in_fog(self):
        plan = Plan(Sea((MAPS / "strait.txt").read_text()))
        r = {c: sail(plan, c, sight=1, trips=5000)["caught"] for c in ("sees all", "belief", "ignores")}
        self.assertLess(r["sees all"], r["belief"])
        self.assertLess(r["belief"], r["ignores"] - 0.05)

    def test_bad_maps(self):
        for text in ("S.F", "SF12\n...", "S?F1.2", "SF1!2."):
            with self.assertRaises(ValueError):
                Sea(text)


class Highway(unittest.TestCase):
    def test_road(self):
        road = Road(200, 1)
        rng = np.random.default_rng(1)
        for _ in range(400):
            s, reward, crash = road.step(rng.integers(ACTIONS, size=200))
            self.assertTrue(((0 <= s) & (s < STATES)).all())
            self.assertTrue((reward[crash] == CRASH).all() and (reward[~crash] > 0).all())

    def test_shield_always_leaves_an_action(self):
        d = Learner("q", 0.0)
        d.risk = np.random.default_rng(0).random(d.risk.shape)
        s = np.arange(STATES)
        ok = d.allowed(s)
        self.assertTrue(ok.any(1).all())
        self.assertTrue(ok[s, d.risk.argmin(1)].all())
        self.assertTrue(ok[s, d.choose(s, 1.0)].all())

    def test_learning_helps_and_shield_helps(self):
        untrained = Learner("q").test(100_000)
        plain, safe = Learner("q"), Learner("q", 0.05)
        a, b = plain.train(500_000), safe.train(500_000)
        self.assertGreater(plain.test(100_000)["reward"], untrained["reward"])
        self.assertLess(b, a)


if __name__ == "__main__":
    unittest.main()
