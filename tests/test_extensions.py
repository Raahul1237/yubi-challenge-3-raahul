import io
import json
import unittest

from mmagent import agents as ag
from mmagent.scenarios import ADVERSARIAL, random_scenario
from mmagent.sim import Scenario, run_episode
from mmagent.stdio import handle, serve
from mmagent.exchange import sanitize, Quote


class NewScenarioFeatures(unittest.TestCase):
    def run_(self, sc, seed=3, n=3000):
        return run_episode(ag.MarketMaker(ag.ADAPTIVE), sc, seed, n)

    def test_defaults_do_not_change_old_markets(self):
        a = self.run_(Scenario("x", toxic_start=0.004, toxic_len=100, toxic_drift=0.2, toxic_size=6, toxic_rate=0.5))
        b = self.run_(Scenario("x", toxic_start=0.004, toxic_len=100, toxic_drift=0.2, toxic_size=6, toxic_rate=0.5,
                               toxic_acc=1.0, undercut=0, react=()))
        self.assertEqual((a.pnl, a.n_fills), (b.pnl, b.n_fills))

    def test_each_feature_changes_the_market(self):
        base = dict(toxic_start=0.004, toxic_len=100, toxic_drift=0.2, toxic_size=6, toxic_rate=0.8)
        ref = self.run_(Scenario("x", **base)).pnl
        for extra in ({"toxic_acc": 0.6}, {"undercut": 4}, {"react": ((2, 5, 3.0),)}):
            self.assertNotEqual(self.run_(Scenario("x", **base, **extra)).pnl, ref, extra)

    def test_adversarial_bank_is_deterministic_and_respects_limits(self):
        for sc in ADVERSARIAL:
            r1, r2 = self.run_(sc), self.run_(sc)
            self.assertEqual(r1.pnl, r2.pnl)
            self.assertLessEqual(r1.max_abs_inv, 40)
            self.assertEqual(r1.errors, 0)

    def test_agent_never_breaks_invariants_in_random_markets(self):
        for i in range(1, 16):
            r = self.run_(random_scenario(i), seed=i, n=2000)
            self.assertLessEqual(r.max_abs_inv, 40)

    def test_random_scenario_is_seeded(self):
        self.assertEqual(random_scenario(5), random_scenario(5))
        self.assertNotEqual(random_scenario(5), random_scenario(6))


class StdioAdapter(unittest.TestCase):
    OBS = {"t": 1, "mid": 10000.4, "tape": [[1, 10002, 3]], "fills": [], "inv": 0, "cash": 0,
           "ref_bid": 9998, "ref_ask": 10003, "max_inv": 40, "ticks_left": 900}

    def test_matches_direct_quote(self):
        from mmagent.exchange import Trade
        from mmagent.sim import Obs
        a, b = ag.MarketMaker(ag.ADAPTIVE), ag.MarketMaker(ag.ADAPTIVE)
        d = self.OBS
        want = sanitize(a.quote(Obs(1, 10000.4, [Trade(1, 10002, 3)], [], 0, 0, 9998, 10003, 40, 900)), 0, 40)
        got = handle(b, json.dumps(d))
        self.assertEqual(got, {"bid": want.bid, "bid_size": want.bid_size, "ask": want.ask, "ask_size": want.ask_size})

    def test_bad_lines_are_reported_not_fatal(self):
        out = io.StringIO()
        serve("adaptive", io.StringIO("not json\n{}\n" + json.dumps(self.OBS) + "\n"), out)
        lines = [json.loads(x) for x in out.getvalue().splitlines()]
        self.assertIn("error", lines[0]); self.assertIn("error", lines[1]); self.assertIn("bid", lines[2])

    def test_output_obeys_inventory_limit(self):
        d = dict(self.OBS, inv=39)
        out = handle(ag.MarketMaker(ag.ADAPTIVE), json.dumps(d))
        self.assertLessEqual(out["bid_size"], 1)


if __name__ == "__main__":
    unittest.main()
