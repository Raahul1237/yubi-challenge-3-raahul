"""Out-of-sample behaviour on held-out scenarios and seeds (disjoint from the dev bank)."""
import statistics as st
import unittest

from mmagent import bench
from mmagent.scenarios import DEV, HELDOUT, HELDOUT_SEEDS

SEEDS = HELDOUT_SEEDS[:6]
N = 5000
assert not ({s.name for s in DEV} & {s.name for s in HELDOUT})
assert not (set(SEEDS) & set(range(1, 13)))


def by(name):
    return next(s for s in HELDOUT if s.name == name)


class OutOfSample(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scs = [by("stress_fast"), by("toxic_severe_h"), by("squeeze"), by("calm_wide")]
        cls.g = bench.run_grid(cls.scs, ["adaptive", "as_only", "fixed"], SEEDS, N, workers=1)

    def mean(self, sc, agent, key):
        return st.mean(r[key] for r in self.g[(sc, agent)])

    def test_beats_naive_baseline_under_toxic_flow(self):
        for sc in ("stress_fast", "toxic_severe_h", "squeeze"):
            self.assertGreater(self.mean(sc, "adaptive", "pnl"), self.mean(sc, "fixed", "pnl"), sc)

    def test_toxicity_defences_beat_plain_AS_when_flow_is_toxic(self):
        for sc in ("stress_fast", "toxic_severe_h"):
            self.assertGreater(self.mean(sc, "adaptive", "pnl"), self.mean(sc, "as_only", "pnl"), sc)

    def test_losses_are_bounded_even_in_the_worst_scenario(self):
        worst = min(r["pnl"] for r in self.g[("squeeze", "adaptive")])
        self.assertGreater(worst, -5000)                      # fixed-spread loses ~45,000 here
        self.assertLess(max(r["max_dd"] for r in self.g[("squeeze", "adaptive")]), 3000)

    def test_inventory_limit_in_every_episode(self):
        for key, rs in self.g.items():
            self.assertTrue(all(r["max_inv"] <= 40 for r in rs), key)

    def test_profitable_in_benign_market_the_price_of_safety_is_visible(self):
        self.assertGreater(self.mean("calm_wide", "adaptive", "pnl"), 0)
        # honest trade-off: the naive quoter earns more when nothing bad happens
        self.assertGreater(self.mean("calm_wide", "fixed", "pnl"), self.mean("calm_wide", "adaptive", "pnl"))


if __name__ == "__main__":
    unittest.main()
