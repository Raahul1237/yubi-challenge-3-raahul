"""Benchmark harness: paired comparison of agents over scenarios x seeds, with bootstrap CIs.

Every (scenario, seed) market is identical for every agent (see sim.py), so per-seed PnL
differences are paired. Episodes are independent, run in a spawn process pool, and results are
returned in submission order, so output does not depend on the number of workers.
"""
import hashlib
import json
import math
import random
import statistics as st
import time
from concurrent.futures import ProcessPoolExecutor

from .agents import AGENTS
from .sim import run_episode


def _task(args):
    agent_name, sc, seed, n_ticks = args
    r = run_episode(AGENTS[agent_name](), sc, seed, n_ticks)
    return {
        "pnl": r.pnl, "sharpe": r.sharpe, "max_dd": r.max_drawdown, "max_inv": r.max_abs_inv,
        "final_inv": r.final_inv, "fills": r.n_fills, "volume": r.volume, "markout": r.markout,
        "quote_frac": r.quote_frac, "errors": r.errors, "curve": r.curve,
    }


def run_grid(scenarios, agent_names, seeds, n_ticks, workers=1):
    jobs = [(a, sc, s, n_ticks) for sc in scenarios for a in agent_names for s in seeds]
    if workers <= 1:
        out = [_task(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(_task, jobs, chunksize=4))
    grid, i = {}, 0
    for sc in scenarios:
        for a in agent_names:
            grid[(sc.name, a)] = out[i:i + len(seeds)]
            i += len(seeds)
    return grid


def digest(grid):
    """SHA-256 over every number in the grid (used to prove run-to-run / worker-count determinism)."""
    h = hashlib.sha256()
    for key in sorted(grid):
        for r in grid[key]:
            h.update(repr((key, r["pnl"], r["fills"], r["max_inv"], r["max_dd"], r["markout"])).encode())
    return h.hexdigest()


def paired_bootstrap(diffs, n=4000, seed=7):
    """95% bootstrap CI for the mean of paired differences (resampling seeds)."""
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def summarize(grid, scenarios, agent_names, ref="fixed", focus="adaptive"):
    rows = {}
    for sc in scenarios:
        for a in agent_names:
            rs = grid[(sc.name, a)]
            pn = sorted(r["pnl"] for r in rs)
            rows[(sc.name, a)] = {
                "pnl_mean": st.mean(pn), "pnl_median": st.median(pn), "pnl_p05": pn[max(0, int(0.05 * len(pn)))],
                "pnl_worst": pn[0], "win_rate": sum(1 for x in pn if x > 0) / len(pn),
                "sharpe": st.mean(r["sharpe"] for r in rs), "max_dd_mean": st.mean(r["max_dd"] for r in rs),
                "max_dd_worst": max(r["max_dd"] for r in rs), "max_inv": max(r["max_inv"] for r in rs),
                "fills": st.mean(r["fills"] for r in rs), "markout": st.mean(r["markout"] for r in rs),
                "quote_frac": st.mean(r["quote_frac"] for r in rs), "errors": sum(r["errors"] for r in rs),
            }
    cmp = {}
    for sc in scenarios:
        for base in agent_names:
            if base == focus:
                continue
            d = [x["pnl"] - y["pnl"] for x, y in zip(grid[(sc.name, focus)], grid[(sc.name, base)])]
            lo, hi = paired_bootstrap(d)
            cmp[(sc.name, base)] = {"mean_diff": st.mean(d), "ci_lo": lo, "ci_hi": hi}
    return rows, cmp


class _Timed:
    def __init__(self, inner):
        self.inner, self.ns = inner, []

    def quote(self, o):
        t0 = time.perf_counter_ns()
        q = self.inner.quote(o)
        self.ns.append(time.perf_counter_ns() - t0)
        return q


def latency(scenario, n_ticks=20000, seed=4242):
    ag = _Timed(AGENTS["adaptive"]())
    t0 = time.perf_counter()
    run_episode(ag, scenario, seed, n_ticks)
    wall = time.perf_counter() - t0
    ns = sorted(ag.ns)
    return {"p50_us": ns[len(ns) // 2] / 1e3, "p99_us": ns[int(0.99 * len(ns))] / 1e3,
            "decisions": len(ns), "sim_ticks_per_s": n_ticks / wall}
