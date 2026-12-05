"""System invariants of the simulator + agent, including adversarial agents."""
import math
import random
import unittest
from dataclasses import replace

from mmagent import bench
from mmagent.agents import ADAPTIVE, AGENTS, FixedSpread, MarketMaker
from mmagent.exchange import NO_QUOTE, Quote
from mmagent.scenarios import DEV, HELDOUT
from mmagent.sim import Obs, Scenario, run_episode

N = 3000
MAXV = 40


class Greedy:
    """Adversarial: always quotes enormous size at the touch on both sides."""
    def quote(self, o):
        m = int(o.mid)
        return Quote(m - 1, 10_000, m + 1, 10_000)


class OneSidedBidder:
    """Adversarial: only ever bids, hugely, and tight."""
    def quote(self, o):
        return Quote(int(o.mid) - 1, 500, 0, 0)


class Garbage:
    """Adversarial: returns malformed / hostile quotes."""
    def __init__(self):
        self.rng = random.Random(1)

    def quote(self, o):
        r = self.rng.random()
        if r < 0.2:
            return Quote(float("nan"), 5, 3, 5)
        if r < 0.4:
            return None
        if r < 0.6:
            return Quote(int(o.mid) + 5, 5, int(o.mid) - 5, 5)       # crossed
        if r < 0.8:
            raise RuntimeError("boom")
        return Quote(int(o.mid) - 2, -4, int(o.mid) + 2, 4)


STRESS = next(s for s in DEV if s.name == "stress_severe")


class HardLimits(unittest.TestCase):
    def test_inventory_limit_holds_for_adversarial_agents(self):
        for make in (Greedy, OneSidedBidder, FixedSpread, lambda: MarketMaker(ADAPTIVE)):
            for sc in (STRESS, DEV[0], HELDOUT[5]):
                r = run_episode(make(), sc, 11, N, max_inv=MAXV)
                self.assertLessEqual(r.max_abs_inv, MAXV, (make, sc.name))

    def test_garbage_quotes_fail_safe(self):
        r = run_episode(Garbage(), STRESS, 3, 1000, max_inv=MAXV)
        self.assertLessEqual(r.max_abs_inv, MAXV)
        self.assertGreater(r.errors, 0)

    def test_agent_that_raises_never_trades_and_is_counted(self):
        class Boom:
            def quote(self, o):
                raise ValueError("x")
        r = run_episode(Boom(), STRESS, 3, 500)
        self.assertEqual((r.pnl, r.n_fills, r.errors), (0.0, 0, 500))

    def test_no_quote_agent_has_zero_pnl(self):
        class Silent:
            def quote(self, o):
                return NO_QUOTE
        r = run_episode(Silent(), STRESS, 3, 500)
        self.assertEqual((r.pnl, r.n_fills, r.max_abs_inv, r.quote_frac), (0.0, 0, 0, 0.0))

    def test_adaptive_never_adds_on_the_heavy_side_past_soft_limit(self):
        mm = MarketMaker(ADAPTIVE)
        for inv in (24, 30, 39):
            o = Obs(10, 10000.0, [], [], inv, -inv * 10000, 9998, 10002, 40, 100)
            q = mm.quote(o)
            self.assertEqual(q.bid_size, 0, inv)
        for inv in (-24, -30, -39):
            o = Obs(10, 10000.0, [], [], inv, -inv * 10000, 9998, 10002, 40, 100)
            self.assertEqual(MarketMaker(ADAPTIVE).quote(o).ask_size, 0, inv)


class Accounting(unittest.TestCase):
    def test_cash_inventory_and_pnl_reconcile_from_fills(self):
        for make in AGENTS.values():
            r = run_episode(make(), DEV[3], 21, N)
            inv = sum(s * q for (_, s, _, q) in r.fills)
            cash = -sum(s * px * q for (_, s, px, q) in r.fills)
            self.assertEqual(inv, r.final_inv)
            self.assertAlmostEqual(r.pnl, cash + inv * r.v_final, places=6)
            self.assertEqual(r.n_fills, len(r.fills))

    def test_every_fill_is_at_a_sane_price_and_size(self):
        r = run_episode(MarketMaker(ADAPTIVE), DEV[3], 22, N)
        for (t, s, px, q) in r.fills:
            self.assertIn(s, (-1, 1))
            self.assertGreater(q, 0)
            self.assertIsInstance(px, int)
            self.assertTrue(9000 < px < 11000)


class Determinism(unittest.TestCase):
    def test_same_seed_same_result(self):
        a = run_episode(MarketMaker(ADAPTIVE), DEV[3], 5, N)
        b = run_episode(MarketMaker(ADAPTIVE), DEV[3], 5, N)
        self.assertEqual((a.pnl, a.fills, a.curve), (b.pnl, b.fills, b.curve))

    def test_market_is_identical_for_every_agent(self):
        """Paired design: the strategy must not influence the random market."""
        vs = {name: run_episode(make(), DEV[3], 6, N).v_final for name, make in AGENTS.items()}
        self.assertEqual(len(set(vs.values())), 1, vs)

    def test_grid_exactly_once_in_order_and_worker_independent(self):
        scs, seeds = [DEV[1], DEV[3]], [1, 2, 3]
        g1 = bench.run_grid(scs, ["adaptive", "fixed"], seeds, 1500, workers=1)
        g2 = bench.run_grid(scs, ["adaptive", "fixed"], seeds, 1500, workers=2)
        self.assertEqual(bench.digest(g1), bench.digest(g2))
        for key, rs in g1.items():
            self.assertEqual(len(rs), len(seeds))
            for seed, r in zip(seeds, rs):               # seed order preserved
                sc = next(s for s in scs if s.name == key[0])
                self.assertEqual(r["pnl"], run_episode(AGENTS[key[1]](), sc, seed, 1500).pnl)


class QuoteHygiene(unittest.TestCase):
    def test_adaptive_quotes_are_always_valid(self):
        from mmagent.exchange import is_valid

        class Spy:
            def __init__(self):
                self.inner, self.seen = MarketMaker(ADAPTIVE), 0

            def quote(self, o):
                q = self.inner.quote(o)
                assert is_valid(q), q
                if q.bid_size and q.ask_size:
                    assert q.bid < q.ask
                if o.ref_ask and q.bid_size:
                    assert q.bid < o.ref_ask
                if o.ref_bid and q.ask_size:
                    assert q.ask > o.ref_bid
                self.seen += 1
                return q
        for sc in (DEV[2], STRESS, HELDOUT[5]):
            spy = Spy()
            r = run_episode(spy, sc, 9, 4000)
            self.assertEqual(r.errors, 0)
            self.assertEqual(spy.seen, 4000)


class KillSwitch(unittest.TestCase):
    def test_after_drawdown_only_inventory_reducing_quotes(self):
        mm = MarketMaker(replace(ADAPTIVE, max_dd=10.0))
        mm.quote(Obs(0, 10000.0, [], [], 0, 0, 0, 0, 40, 100))
        # 5 lots bought at 10020 and now worth 10000: equity -100, far below the 0 peak
        q = mm.quote(Obs(1, 10000.0, [], [], 5, -50_100, 0, 0, 40, 99))
        self.assertTrue(mm.halted)
        self.assertEqual(q.bid_size, 0)
        self.assertGreater(q.ask_size, 0)
        q = mm.quote(Obs(2, 10000.0, [], [], 0, -100, 0, 0, 40, 98))
        self.assertEqual(q, NO_QUOTE)

    def test_bad_prices_are_not_quoted(self):
        for m in (float("nan"), float("inf"), 0.0, -5.0):
            self.assertEqual(MarketMaker(ADAPTIVE).quote(Obs(0, m, [], [], 0, 0, 0, 0, 40, 10)), NO_QUOTE)


if __name__ == "__main__":
    unittest.main()
