"""Live dashboard: the numbers on screen are the engine's, and the HTTP surface is hardened."""
import http.client
import json
import threading
import time
import unittest
import urllib.error
import urllib.request

from mmagent.agents import AGENTS
from mmagent.app import AGENT_ORDER, PRESETS, SEED, Hub, make_server
from mmagent.sim import run_episode


def fresh(preset="stress"):
    return Hub(autostart=False, preset=preset)


class HubTests(unittest.TestCase):
    def test_live_ticks_equal_the_batch_benchmark_exactly(self):
        hub = fresh()
        hub.step_n(1500)
        for n in AGENT_ORDER:
            r = run_episode(AGENTS[n](), PRESETS["stress"], SEED, 1500)
            ep = hub.eps[n]
            self.assertEqual((ep.eq, ep.n_fills, ep.max_dd, ep.inv), (r.pnl, r.n_fills, r.max_drawdown, r.final_inv), n)

    def test_points_are_contiguous_ordered_and_incremental(self):
        hub = fresh()
        hub.step_n(700)
        pts = hub.points_since(0, 600)
        self.assertEqual([p[0] for p in pts], list(range(101, 701)))
        hub.step_n(5)
        self.assertEqual([p[0] for p in hub.points_since(700)], [701, 702, 703, 704, 705])
        self.assertEqual(hub.points_since(705), [])

    def test_invariants_hold_under_hostile_controls(self):
        hub = fresh("squeeze")
        hub.control({"params": {"toxic_start": 0.02, "toxic_rate": 1.0, "toxic_size": 20, "toxic_drift": 1.0,
                                "jump_prob": 0.02, "jump_size": 20.0, "sigma": 1.5}})
        for k in range(12):
            hub.control({"jump": 30 if k % 2 else -30, "toxic": {"dir": 1 if k % 3 else -1, "ticks": 400}})
            hub.step_n(300)
        snap = hub.snapshot()
        self.assertEqual(snap["violations"], 0, hub.violations)
        self.assertTrue(all(snap["invariants"].values()))
        self.assertTrue(all(ep.max_inv_seen <= 40 for ep in hub.eps.values()))

    def test_bad_controls_are_rejected_atomically(self):
        hub = fresh()
        before = hub.snapshot()
        bad = [{"rate": True}, {"rate": "50"}, {"rate": 0}, {"rate": 10 ** 9}, {"scenario": "nope"}, {"scenario": 5},
               {"params": {"sigma": 99}}, {"params": {"sigma": float("nan")}}, {"params": {"bogus": 1}}, {"params": {}},
               {"params": "x"}, {"jump": 1000}, {"jump": "5"}, {"toxic": {"dir": 2, "ticks": 5}},
               {"toxic": {"dir": True, "ticks": 5}}, {"toxic": {"dir": 1, "ticks": 0}}, {"toxic": 3}, {"mystery": 1},
               {"rate": 50, "scenario": "nope"}, {"rate": 50, "running": False, "params": {"sigma": -1}}]
        for body in bad:
            with self.assertRaises(ValueError, msg=body):
                hub.control(body)
        after = hub.snapshot()
        for k in ("rate", "running", "scenario", "params", "epoch"):
            self.assertEqual(before[k], after[k], k)

    def test_parameter_change_reaches_every_agent_at_the_same_tick(self):
        hub = fresh()
        hub.step_n(10)
        hub.control({"params": {"sigma": 0.9, "toxic_size": 11}})
        scs = [ep.sc for ep in hub.eps.values()]
        self.assertTrue(all(s is scs[0] for s in scs))
        self.assertEqual((scs[0].sigma, scs[0].toxic_size), (0.9, 11))
        self.assertEqual(hub.snapshot()["scenario"], "custom")
        hub.step_n(50)
        self.assertEqual(hub.snapshot()["violations"], 0)

    def test_injected_jump_moves_every_agents_market_by_the_same_amount(self):
        a, b = fresh(), fresh()
        a.step_n(40); b.step_n(40)
        a.control({"jump": 10})
        a.step_n(30); b.step_n(30)
        for n in AGENT_ORDER:
            self.assertAlmostEqual(a.eps[n].v - b.eps[n].v, 10.0, places=9)
        self.assertEqual(a.snapshot()["violations"], 0)

    def test_toxic_burst_is_flagged_and_logged(self):
        hub = fresh("calm")
        hub.step_n(50)
        hub.control({"toxic": {"dir": 1, "ticks": 60}})
        hub.step_n(5)
        self.assertTrue(hub.points_since(50)[-1][7] & 2)
        self.assertTrue(any(e["kind"] == "toxic" for e in hub.log_since(0)))

    def test_reset_restarts_deterministically(self):
        hub = fresh()
        hub.step_n(300)
        e0 = hub.snapshot()["epoch"]
        hub.control({"reset": True})
        self.assertEqual(hub.snapshot()["t"], 0)
        self.assertEqual(hub.snapshot()["epoch"], e0 + 1)
        hub.step_n(300)
        other = fresh()
        other.step_n(300)
        self.assertEqual([ep.eq for ep in hub.eps.values()], [ep.eq for ep in other.eps.values()])

    def test_ring_buffers_are_bounded(self):
        hub = fresh()
        hub.step_n(3500)
        self.assertLessEqual(len(hub.pts), 3000)
        self.assertLessEqual(len(hub.log), 60)
        self.assertLess(len(hub.eps["adaptive"].vhist), 100)          # no unbounded history in live mode


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server, cls.hub = make_server("127.0.0.1", 0, rate=50, autostart=False)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.hub.step_n(300)

    @classmethod
    def tearDownClass(cls):
        cls.hub.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def url(self, p):
        return f"http://127.0.0.1:{self.port}{p}"

    def post(self, path, obj, ctype="application/json", raw=None):
        data = raw if raw is not None else json.dumps(obj).encode()
        req = urllib.request.Request(self.url(path), data=data, headers={"Content-Type": ctype}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_page_health_and_favicon(self):
        with urllib.request.urlopen(self.url("/"), timeout=5) as r:
            html = r.read().decode()
            self.assertIn("mmagent Live", html)
            self.assertIn("default-src 'self'", r.headers["Content-Security-Policy"])
        with urllib.request.urlopen(self.url("/healthz"), timeout=5) as r:
            self.assertEqual(json.loads(r.read()), {"ok": True})
        with urllib.request.urlopen(self.url("/favicon.ico"), timeout=5) as r:
            self.assertEqual(r.status, 204)

    def test_state_and_presets(self):
        with urllib.request.urlopen(self.url("/api/state"), timeout=5) as r:
            d = json.loads(r.read())
        self.assertEqual(set(d["snapshot"]["agents"]), set(AGENT_ORDER))
        self.assertTrue(all(d["snapshot"]["invariants"].values()))
        with urllib.request.urlopen(self.url("/api/presets"), timeout=5) as r:
            self.assertEqual({p["name"] for p in json.loads(r.read())}, set(PRESETS))

    def test_control_roundtrip_and_errors(self):
        code, body = self.post("/api/control", {"rate": 77})
        self.assertEqual((code, body["rate"]), (200, 77))
        code, body = self.post("/api/control", {"rate": "fast"})
        self.assertEqual(code, 400)
        self.assertIn("error", body)

    def test_post_hardening(self):
        self.assertEqual(self.post("/api/control", None, ctype="text/plain", raw=b"{}")[0], 415)
        self.assertEqual(self.post("/api/control", None, raw=b"not json")[0], 400)
        self.assertEqual(self.post("/api/control", None, raw=b"[1,2]")[0], 400)
        self.assertEqual(self.post("/api/nothing", {})[0], 404)
        self.assertEqual(self.post("/api/control", None, raw=b'{"pad":"' + b"x" * 40_000 + b'"}')[0], 413)

    def test_foreign_host_header_is_rejected(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", "/api/state", headers={"Host": "evil.example.com"})
        self.assertEqual(c.getresponse().status, 403)
        c.close()

    def test_event_stream_delivers_snapshot_points_and_log(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", "/api/stream")
        r = c.getresponse()
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        line = r.fp.readline().decode()
        c.close()
        msg = json.loads(line[len("data: "):])
        self.assertEqual(set(msg), {"snapshot", "points", "log"})
        self.assertEqual([p[0] for p in msg["points"]], sorted(p[0] for p in msg["points"]))


class RunLoop(unittest.TestCase):
    def test_pause_stops_the_clock_and_run_resumes(self):
        hub = Hub(rate=1000, autostart=True)
        hub.start()
        try:
            time.sleep(0.6)
            self.assertGreater(hub.snapshot()["t"], 50)
            hub.control({"running": False})
            t0 = hub.snapshot()["t"]
            time.sleep(0.4)
            self.assertEqual(hub.snapshot()["t"], t0)
            hub.control({"running": True})
            time.sleep(0.4)
            self.assertGreater(hub.snapshot()["t"], t0)
            self.assertEqual(hub.snapshot()["violations"], 0)
        finally:
            hub.stop()


if __name__ == "__main__":
    unittest.main()
