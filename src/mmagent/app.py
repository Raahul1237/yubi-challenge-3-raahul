"""Live dashboard: watch the three agents trade the same simulated market in real time.

Standard library only (``http.server`` + server-sent events). The dashboard drives the very same
``sim.Episode`` and agents as the batch benchmark, one tick at a time and in lockstep, so every
number on screen is the engine's real output. With no controls touched, N ticks here give exactly
the same results as ``run_episode`` for the same scenario and seed (a test checks this).

Nothing here is connected to a venue: ``Hub._step`` is the seam where a real market-data feed would
call ``agent.quote``.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .agents import AGENTS
from .scenarios import DEV, HELDOUT
from .sim import Episode

SEED = 2026
MAX_BODY = 20_000
MAX_DRAIN = 4_000_000
MAX_POINTS = 3000
MAX_LOG = 60
MAX_INV = 40
MAX_RATE = 1000
LOOPBACK = {"localhost", "127.0.0.1", "[::1]", "::1"}
PRESETS = {s.name: s for s in DEV + HELDOUT}
DEFAULT_PRESET = "stress"
AGENT_ORDER = ("adaptive", "as_only", "fixed")
# editable market parameters: name -> (low, high, is_int)
PARAM_RANGES = {
    "sigma": (0.05, 1.5, False), "jump_prob": (0.0, 0.02, False), "jump_size": (0.0, 20.0, False),
    "lam_noise": (0.05, 3.0, False), "toxic_start": (0.0, 0.02, False), "toxic_len": (10, 400, True),
    "toxic_drift": (0.0, 1.0, False), "toxic_size": (1, 20, True), "toxic_rate": (0.0, 1.0, False),
    "arb_prob": (0.0, 1.0, False), "pub_lag": (0, 12, True),
}


def _num(name, x, lo, hi, integer=False):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number")
    if not lo <= x <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return int(round(x)) if integer else float(x)


class Hub:
    """Owns the three lockstep episodes, the chart history and the live invariant monitor."""

    def __init__(self, rate: int = 30, autostart: bool = True, seed: int = SEED, preset: str = DEFAULT_PRESET):
        self.lock = threading.RLock()
        self.seed = seed
        self.rate = int(max(1, min(MAX_RATE, rate)))
        self.running = autostart
        self.scenario_name = preset
        self.sc = PRESETS[preset]
        self.epoch = 0
        self._new_run()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="sim", daemon=True)

    # ---- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _new_run(self) -> None:
        self.epoch += 1
        self.eps = {n: Episode(AGENTS[n](), self.sc, self.seed, max_inv=MAX_INV, record=False)
                    for n in AGENT_ORDER}
        self.pts: deque = deque(maxlen=MAX_POINTS)
        self.log: deque = deque(maxlen=MAX_LOG)
        self.violations: Counter = Counter()
        self.prev_inv = {n: 0 for n in AGENT_ORDER}
        self.prev = {"toxic": False, "halted": False, "cool": False}
        self.log_id = 1
        self.t = 0

    def _loop(self) -> None:
        last = time.perf_counter()
        budget = 0.0
        while not self._stop.is_set():
            time.sleep(0.05)
            now = time.perf_counter()
            dt, last = now - last, now
            with self.lock:
                if self.running:
                    budget += self.rate * dt
                    n = min(int(budget), 200)
                    budget = 0.0 if int(budget) > 200 else budget - n
                    self.step_n(n)
                else:
                    budget = 0.0

    # ---- simulation ------------------------------------------------------
    def step_n(self, n: int) -> None:
        with self.lock:
            for _ in range(n):
                self._step()

    def _note(self, kind: str, text: str) -> None:
        self.log.append({"id": self.log_id, "t": self.t, "kind": kind, "text": text})
        self.log_id += 1

    def _step(self) -> None:
        eps = self.eps
        for n in AGENT_ORDER:
            eps[n].step()
        self.t = eps["adaptive"].t
        # ---- live invariant monitor (any violation is counted, never hidden) ----
        if len({ep.v for ep in eps.values()}) != 1:
            self.violations["same_market"] += 1
        for n, ep in eps.items():
            if abs(ep.inv) > MAX_INV:
                self.violations["inventory_limit"] += 1
            if ep.inv - self.prev_inv[n] != sum(s * q for s, _, q in ep.tick_fills):
                self.violations["conservation"] += 1
            self.prev_inv[n] = ep.inv
        if eps["adaptive"].errors:
            self.violations["adaptive_quote"] = eps["adaptive"].errors
        # ---- chart point for the adaptive agent ----
        ad = eps["adaptive"]
        ag = ad.agent
        q = ad.q
        cool = ag.cool > 0
        flags = (1 if ad.jumped else 0) | (2 if ad.toxic_now else 0) | (4 if ag.halted else 0) | (8 if cool else 0)
        self.pts.append([self.t, round(ad.v, 2), ad.mid_pub, q.bid if q.bid_size else None,
                         q.ask if q.ask_size else None, q.bid_size, q.ask_size, flags]
                        + [round(eps[n].eq, 1) for n in AGENT_ORDER] + [eps[n].inv for n in AGENT_ORDER]
                        + [round(ag.tox, 3)])
        # ---- event log (transitions only) ----
        if ad.jumped:
            self._note("jump", "price jump")
        if ad.toxic_now != self.prev["toxic"]:
            self._note("toxic", "informed (toxic) flow episode started" if ad.toxic_now else "informed flow episode ended")
            self.prev["toxic"] = ad.toxic_now
        if cool != self.prev["cool"]:
            if cool:
                self._note("cool", "volume spike: adaptive agent cools down (wide, small quotes)")
            self.prev["cool"] = cool
        if ag.halted != self.prev["halted"]:
            if ag.halted:
                self._note("halt", "drawdown kill-switch tripped: adaptive agent only reduces inventory")
            self.prev["halted"] = ag.halted

    # ---- queries ---------------------------------------------------------
    def snapshot(self) -> dict:
        with self.lock:
            agents = {}
            for n, ep in self.eps.items():
                agents[n] = {"pnl": round(ep.eq, 1), "inv": ep.inv, "max_inv": ep.max_inv_seen,
                             "fills": ep.n_fills, "max_dd": round(ep.max_dd, 1),
                             "quoting": round(100.0 * ep.live_ticks / max(1, ep.t), 1)}
            ag = self.eps["adaptive"].agent
            v = self.violations
            return {
                "epoch": self.epoch, "t": self.t, "running": self.running, "rate": self.rate,
                "scenario": self.scenario_name, "max_inv": MAX_INV,
                "params": {k: getattr(self.sc, k) for k in PARAM_RANGES},
                "agents": agents,
                "diag": {"tox": round(ag.tox, 3), "half": round(ag.half, 2), "sigma": round(ag.sigma, 3),
                         "cool": ag.cool, "halted": ag.halted, "markout": round(ag.mk, 3)},
                "invariants": {"inventory_limit": v["inventory_limit"] == 0, "conservation": v["conservation"] == 0,
                               "same_market": v["same_market"] == 0, "adaptive_quote": v["adaptive_quote"] == 0},
                "violations": sum(v.values()),
            }

    def points_since(self, last_t: int, limit: int = 600) -> list:
        with self.lock:
            out = []
            for p in reversed(self.pts):
                if p[0] <= last_t or len(out) >= limit:
                    break
                out.append(p)
            out.reverse()
            return out

    def log_since(self, last_id: int) -> list:
        with self.lock:
            return [e for e in self.log if e["id"] > last_id]

    def presets(self) -> list:
        return [{"name": n, "params": {k: getattr(s, k) for k in PARAM_RANGES}} for n, s in PRESETS.items()]

    # ---- commands --------------------------------------------------------
    def control(self, body: dict) -> None:
        allowed = {"rate", "running", "reset", "scenario", "params", "jump", "toxic"}
        extra = set(body) - allowed
        if extra:
            raise ValueError("unknown field(s): " + ", ".join(sorted(extra)))
        with self.lock:
            sc, name = self.sc, self.scenario_name
            if "rate" in body:
                rate = _num("rate", body["rate"], 1, MAX_RATE)
            else:
                rate = self.rate
            if "scenario" in body:
                if not isinstance(body["scenario"], str) or body["scenario"] not in PRESETS:
                    raise ValueError("unknown scenario")
                sc, name = PRESETS[body["scenario"]], body["scenario"]
            if "params" in body:
                if not isinstance(body["params"], dict) or not body["params"]:
                    raise ValueError("params must be a non-empty object")
                vals = {}
                for k, x in body["params"].items():
                    if k not in PARAM_RANGES:
                        raise ValueError(f"unknown parameter {k!r}")
                    lo, hi, integer = PARAM_RANGES[k]
                    vals[k] = _num(k, x, lo, hi, integer)
                sc, name = replace(sc, **vals), "custom"
            jump = _num("jump", body["jump"], -30, 30) if "jump" in body else None
            toxic = None
            if "toxic" in body:
                t = body["toxic"]
                if not isinstance(t, dict) or t.get("dir") not in (1, -1) or isinstance(t.get("dir"), bool):
                    raise ValueError("toxic needs dir 1 or -1 and ticks")
                toxic = (t["dir"], _num("ticks", t.get("ticks"), 1, 400, True))
            # ---- all inputs valid: apply ----
            self.rate = int(rate)
            if "running" in body:
                self.running = bool(body["running"])
            if sc is not self.sc:
                self.sc, self.scenario_name = sc, name
                for ep in self.eps.values():
                    ep.sc = sc            # same parameters for every agent at the same tick
            if body.get("reset"):
                self._new_run()
            if jump is not None:
                for ep in self.eps.values():
                    ep.push_jump(jump)
            if toxic is not None:
                for ep in self.eps.values():
                    ep.push_toxic(*toxic)


class Handler(BaseHTTPRequestHandler):
    server_version = "MMAgentLive"
    timeout = 120
    hub: Hub
    page: bytes = b""
    loopback_only = True

    def log_message(self, *a) -> None:
        pass

    def _headers(self, status: int, ctype: str, length: int | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "connect-src 'self'; img-src 'self' data:")

    def _json(self, obj, status: int = 200) -> None:
        data = json.dumps(obj, separators=(",", ":")).encode()
        self._headers(status, "application/json", len(data))
        self.end_headers()
        self.wfile.write(data)

    def _err(self, status: int, msg: str) -> None:
        self._json({"error": msg}, status)

    def _host_ok(self) -> bool:
        """Reject foreign Host headers when bound to loopback (DNS-rebinding guard)."""
        if not self.loopback_only:
            return True
        host = self.headers.get("Host") or ""
        name = host.split("]")[0] + "]" if host.startswith("[") else host.rsplit(":", 1)[0] if ":" in host else host
        return name in LOOPBACK

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._err(HTTPStatus.FORBIDDEN, "bad host header")
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                self._headers(200, "text/html; charset=utf-8", len(self.page))
                self.end_headers()
                self.wfile.write(self.page)
            elif u.path == "/healthz":
                self._json({"ok": True})
            elif u.path == "/favicon.ico":
                self._headers(204, "image/x-icon", 0)
                self.end_headers()
            elif u.path == "/api/state":
                self._json({"snapshot": self.hub.snapshot(), "points": self.hub.points_since(0, 600),
                            "log": self.hub.log_since(0)})
            elif u.path == "/api/presets":
                self._json(self.hub.presets())
            elif u.path == "/api/stream":
                self._stream()
            else:
                self._err(404, "not found")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _stream(self) -> None:
        self._headers(200, "text/event-stream")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        epoch, last_t, last_log = -1, 0, 0
        try:
            while not self.hub._stop.is_set():
                snap = self.hub.snapshot()
                if snap["epoch"] != epoch:                 # a reset: start the window again
                    epoch, last_t, last_log = snap["epoch"], 0, 0
                pts = self.hub.points_since(last_t, 600)
                if pts:
                    last_t = pts[-1][0]
                log = self.hub.log_since(last_log)
                if log:
                    last_log = log[-1]["id"]
                payload = json.dumps({"snapshot": snap, "points": pts, "log": log}, separators=(",", ":"))
                self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.2)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._err(HTTPStatus.FORBIDDEN, "bad host header")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            return self._err(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send application/json")
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._err(400, "bad content-length")
        if n > MAX_BODY:
            self.close_connection = True
            remaining = min(n, MAX_DRAIN)          # read (and discard) a bounded amount so the client sees the 413
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
            return self._err(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("body must be an object")
            if self.path == "/api/control":
                self.hub.control(body)
                self._json(self.hub.snapshot())
            else:
                self._err(404, "not found")
        except (ValueError, json.JSONDecodeError) as exc:
            self._err(400, str(exc))
        except (BrokenPipeError, ConnectionResetError):
            pass


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return                       # browser closed the tab / reset the socket: expected
        super().handle_error(request, client_address)


def make_server(host: str = "127.0.0.1", port: int = 8000, rate: int = 30, autostart: bool = True):
    hub = Hub(rate=rate, autostart=autostart)
    handler = type("BoundHandler", (Handler,), {
        "hub": hub,
        "page": (Path(__file__).parent / "web" / "index.html").read_bytes(),
        "loopback_only": host in ("127.0.0.1", "localhost", "::1"),
    })
    return QuietServer((host, port), handler), hub


def serve(host: str = "127.0.0.1", port: int = 8000, rate: int = 30, open_browser: bool = False) -> int:
    try:
        server, hub = make_server(host, port, rate)
    except OSError as exc:
        print(f"[mmagent] cannot listen on {host}:{port} ({exc.strerror}). Try --port {port + 1}.")
        return 1
    hub.start()
    url = f"http://{'localhost' if host in ('127.0.0.1', '0.0.0.0') else host}:{server.server_address[1]}"
    print(f"[mmagent] live dashboard running at {url}   (Ctrl+C to stop)", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[mmagent] stopped")
    finally:
        hub.stop()
        server.server_close()
    return 0
