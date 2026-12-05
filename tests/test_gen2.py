import unittest

from mmagent import agents as ag
from mmagent.exchange import Quote
from mmagent.multi import run as multi_run
from mmagent.scenarios import DEV2, HELDOUT2
from mmagent.sim import Episode, Scenario, run_episode
from mmagent.tune import candidate, SPACE
import random


class Fixed:
    """Quotes a different bid each tick so we can see when it reaches the book."""
    def __init__(self):
        self.n = 0

    def quote(self, o):
        self.n += 1
        return Quote(9000 + self.n, 1, 11000, 1)


class QueueAndDelay(unittest.TestCase):
    def test_fifo_rank_improves_with_age_and_resets_on_change(self):
        ep = Episode(Fixed(), Scenario("x", fifo=True), 1)
        q1, q2 = Quote(99, 1, 101, 1), Quote(98, 1, 102, 1)
        ranks = [ep._prio("a", q1) for _ in range(4)]
        self.assertEqual(ranks, sorted(ranks, reverse=True))
        self.assertGreater(ep._prio("a", q2), ranks[-1])           # moved: back of the queue

    def test_random_queue_does_not_use_age(self):
        ep = Episode(Fixed(), Scenario("x"), 1)
        q = Quote(99, 1, 101, 1)
        self.assertEqual(len({ep._prio("a", q) for _ in range(5)}), 5)

    def test_delay_applies_the_old_quote(self):
        for d in (1, 3):
            ep = Episode(Fixed(), Scenario("x", delay=d, lam_noise=0.0, arb_prob=0.0), 1)
            seen = []
            for _ in range(8):
                ep.step()
                seen.append(ep.q.bid)
            self.assertEqual(seen[:d], [0] * d)                      # nothing live until the pipe fills
            self.assertEqual(seen[d], 9001)                          # first quote arrives d ticks late

    def test_delay_cannot_breach_inventory_limit(self):
        for sc in HELDOUT2 + DEV2:
            r = run_episode(ag.MarketMaker(ag.ADAPTIVE2), sc, 7, 2500)
            self.assertLessEqual(r.max_abs_inv, 40, sc.name)
            self.assertEqual(r.errors, 0, sc.name)


class Greedy:
    """Always bids 40 lots just under the mid, so every sell order hits it."""
    def quote(self, o):
        m = int(round(o.mid))
        return Quote(m - 1, 40, m + 5, 0)


class StaleQuoteRisk(unittest.TestCase):
    def test_stale_quote_is_clamped_to_todays_inventory(self):
        sc = Scenario("x", delay=3, lam_noise=1.5, noise_size=6.0, arb_prob=0.0, comp=())
        r = run_episode(Greedy(), sc, 5, 600)
        self.assertGreaterEqual(r.max_abs_inv, 30)      # the limit is really being pressed
        self.assertLessEqual(r.max_abs_inv, 40)


class Agents(unittest.TestCase):
    def test_v2_and_searched_are_deterministic_and_safe(self):
        for name in ("adaptive2", "searched"):
            a = run_episode(ag.AGENTS[name](), HELDOUT2[5], 3, 3000)
            b = run_episode(ag.AGENTS[name](), HELDOUT2[5], 3, 3000)
            self.assertEqual(a.pnl, b.pnl)
            self.assertLessEqual(a.max_abs_inv, 40)

    def test_frozen_agent_unchanged(self):
        self.assertEqual(ag.ADAPTIVE.stick, 0)
        self.assertEqual(ag.ADAPTIVE.c_tox, 1.0)

    def test_stick_keeps_quote_when_calm_and_moves_when_not(self):
        from mmagent.sim import Obs
        m = ag.MarketMaker(ag.replace(ag.ADAPTIVE, stick=1))
        o = lambda t, mid: Obs(t, mid, [], [], 0, 0, 0, 0, 40, 100)
        q1 = m.quote(o(0, 10000.0))
        q2 = m.quote(o(1, 10001.0))
        self.assertEqual((q1.bid, q1.ask), (q2.bid, q2.ask))
        q3 = m.quote(o(2, 10006.0))
        self.assertNotEqual(q3.bid, q1.bid)


class Tuner(unittest.TestCase):
    def test_candidates_are_bounded_and_valid(self):
        rng = random.Random(1)
        for _ in range(50):
            c = candidate(rng, ag.ADAPTIVE)
            for n in SPACE:
                b = getattr(ag.ADAPTIVE, n)
                self.assertTrue(b * 0.66 <= getattr(c, n) <= b * 1.5 or n in ("soft", "tox_floor"), n)
            self.assertLessEqual(c.soft, 0.95)
            self.assertLessEqual(c.tox_floor, 0.9)


class Gen2Table(unittest.TestCase):
    def test_gen2_covers_every_agent_and_scenario(self):
        from mmagent.robust import GEN2_AGENTS, gen2
        res = gen2(ticks=300, seeds=[1], workers=1)
        self.assertEqual(len(res), len(HELDOUT2) * len(GEN2_AGENTS))
        self.assertTrue(all(v == v for v in res.values()))


class Portfolio(unittest.TestCase):
    def test_deterministic_and_limits(self):
        a, b = multi_run(4, 800), multi_run(4, 800)
        self.assertEqual(a["pnl"], b["pnl"])
        self.assertLessEqual(a["max_inv_single"], 40)
        self.assertEqual(a["errors"], 0)

    def test_portfolio_kill_switch_trips(self):
        r = multi_run(4, 1500, dd_limit=1.0)
        self.assertGreater(r["halts"], 0)
        self.assertLessEqual(r["max_inv_single"], 40)


if __name__ == "__main__":
    unittest.main()
