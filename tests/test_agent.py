import unittest
from dataclasses import replace

from mmagent.agents import ADAPTIVE, AS_ONLY, MarketMaker
from mmagent.exchange import Trade
from mmagent.sim import Obs


def obs(t, mid, tape=(), inv=0):
    return Obs(t, float(mid), list(tape), [], inv, -inv * 10000, 0, 0, 40, 1000)   # cash consistent with inventory at 10000


def warm(mm, n=60, mid=10000, tape_fn=None, inv=0):
    q = None
    for t in range(n):
        q = mm.quote(obs(t, mid, tape_fn(t) if tape_fn else [Trade(1 if t % 2 else -1, mid, 2)], inv))
    return q


class Behaviour(unittest.TestCase):
    def test_flat_book_is_symmetric_around_mid(self):
        q = warm(MarketMaker(ADAPTIVE))
        self.assertEqual(10000 - q.bid, q.ask - 10000)
        self.assertGreaterEqual(q.ask - q.bid, 3)

    def test_inventory_skews_quotes_against_the_position(self):
        def path(inv):                       # a market that actually moves, so the vol estimate is realistic
            mm, q = MarketMaker(ADAPTIVE), None
            for t in range(120):
                q = mm.quote(obs(t, 10000 + (1 if t % 2 else -1) * (t != 119), [Trade(1 if t % 2 else -1, 10000, 2)], inv))
            return q
        flat, long_, short = path(0), path(10), path(-10)
        self.assertLess(long_.bid, flat.bid)
        self.assertLessEqual(long_.ask, flat.ask)
        self.assertGreater(short.ask, flat.ask)
        self.assertGreaterEqual(short.bid, flat.bid)

    def test_one_sided_aggressive_buying_moves_centre_up_and_widens(self):
        buys = lambda t: [Trade(1, 10000, 4)]
        q = warm(MarketMaker(ADAPTIVE), tape_fn=buys)
        base = warm(MarketMaker(ADAPTIVE))
        self.assertGreater(q.ask, base.ask)                       # protected on the side being lifted
        self.assertGreater(q.ask - q.bid, base.ask - base.bid)   # wider overall
        self.assertLess(q.bid_size + q.ask_size, base.bid_size + base.ask_size)
        sells = warm(MarketMaker(ADAPTIVE), tape_fn=lambda t: [Trade(-1, 10000, 4)])
        self.assertLess(sells.bid, base.bid)

    def test_as_only_ignores_flow(self):
        buys = lambda t: [Trade(1, 10000, 4)]
        q = warm(MarketMaker(AS_ONLY), tape_fn=buys)
        base = warm(MarketMaker(AS_ONLY))
        self.assertEqual((q.bid, q.ask, q.bid_size, q.ask_size), (base.bid, base.ask, base.bid_size, base.ask_size))

    def test_volume_spike_triggers_cooldown(self):
        mm = MarketMaker(ADAPTIVE)
        before = warm(mm)
        q = mm.quote(obs(100, 10000, [Trade(1, 10000, 20)]))
        self.assertGreater(mm.cool, 0)
        self.assertGreater(q.ask - q.bid, before.ask - before.bid)
        self.assertLess(q.bid_size, before.bid_size)

    def test_spread_scales_with_estimated_volatility(self):
        calm = MarketMaker(ADAPTIVE)
        wild = MarketMaker(ADAPTIVE)
        for t in range(200):
            calm.quote(obs(t, 10000))
            wild.quote(obs(t, 10000 + (6 if t % 2 else -6)))
        qc, qw = calm.quote(obs(200, 10000)), wild.quote(obs(200, 10000))
        self.assertGreater(qw.ask - qw.bid, qc.ask - qc.bid)

    def test_never_quotes_through_competitors(self):
        mm = MarketMaker(replace(ADAPTIVE, min_half=1.0))
        for t in range(50):
            q = mm.quote(Obs(t, 10000.0, [], [], 0, 0, 9999, 10001, 40, 100))
            self.assertLess(q.bid, 10001)
            self.assertGreater(q.ask, 9999)


if __name__ == "__main__":
    unittest.main()
