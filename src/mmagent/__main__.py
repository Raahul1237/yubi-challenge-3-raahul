import argparse
import os
import platform
import sys
import time

from . import bench, report
from .scenarios import HELDOUT, HELDOUT_SEEDS


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mmagent")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("demo", help="held-out benchmark: adaptive vs AS-only vs fixed-spread")
    d.add_argument("--ticks", type=int, default=10000)
    d.add_argument("--seeds", type=int, default=len(HELDOUT_SEEDS))
    d.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    d.add_argument("--out", default="out")
    g = sub.add_parser("app", help="live dashboard in the browser (local, standard library only)")
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--port", type=int, default=8000)
    g.add_argument("--rate", type=int, default=30, help="simulated ticks per second (1-1000)")
    g.add_argument("--open", action="store_true", help="open the browser")
    for name, h in (("random", "benchmark on 120 randomly drawn markets"),
                    ("sweep", "parameter-sensitivity sweep (+-30%% per tuned parameter)"),
                    ("tune", "random-search tuner, evaluated on held-out bank 2"),
                    ("gen2", "all agents on held-out bank 2 (FIFO, quote delay, adversaries)"),
                    ("multi", "10-instrument portfolio run: throughput and shared risk")):
        sub.add_parser(name, help=h)
    st_ = sub.add_parser("serve-stdio", help="JSON-lines agent adapter on stdin/stdout")
    st_.add_argument("--agent", default="adaptive", choices=["adaptive", "as_only", "fixed"])
    a = ap.parse_args(argv)
    if a.cmd == "tune":
        from .tune import main as tmain
        return tmain()
    if a.cmd == "multi":
        from .multi import main as mmain
        return mmain()
    if a.cmd in ("random", "sweep", "gen2"):
        from .robust import main as rmain
        return rmain(a.cmd)
    if a.cmd == "serve-stdio":
        from .stdio import serve as sserve
        return sserve(a.agent)
    if a.cmd == "app":
        from .app import serve
        return serve(a.host, a.port, a.rate, a.open)
    if a.cmd not in (None, "demo"):
        ap.print_help()
        return 2
    if a.cmd is None:
        a = ap.parse_args(["demo"])
    seeds = list(range(1001, 1001 + a.seeds))
    agents = ["adaptive", "as_only", "fixed"]
    t0 = time.time()
    print("[mmagent] %d held-out scenarios x %d agents x %d seeds x %d ticks, %d worker(s)" % (
        len(HELDOUT), len(agents), len(seeds), a.ticks, a.workers))
    grid = bench.run_grid(HELDOUT, agents, seeds, a.ticks, a.workers)
    rows, cmp = bench.summarize(grid, HELDOUT, agents)
    lat = bench.latency(HELDOUT[3])
    dig = bench.digest(grid)
    meta = "%s, CPython %s, %d workers, seeds %d-%d, %d ticks/episode" % (
        platform.platform(terse=True), platform.python_version(), a.workers, seeds[0], seeds[-1], a.ticks)
    report.write_all(a.out, grid, rows, cmp, HELDOUT, agents, meta, lat, dig, a.ticks)
    print(report.table(rows, cmp, HELDOUT, agents))
    print("\n[mmagent] quote latency p50 %.1f us, p99 %.1f us; simulator %.0f ticks/s" % (
        lat["p50_us"], lat["p99_us"], lat["sim_ticks_per_s"]))
    print("[mmagent] digest %s" % dig[:16])
    print("[mmagent] wrote %s/report.md, metrics.json, equity_*.svg  (%.0f s)" % (a.out, time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
