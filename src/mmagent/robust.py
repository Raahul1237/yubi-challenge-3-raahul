"""Robustness evidence beyond the fixed held-out bank (separate commands; `make run` is unchanged).

random  : N randomly drawn markets (scenarios.random_scenario), adaptive vs the two baselines.
sweep   : move each tuned parameter by +-30% and re-run the held-out bank; shows how fragile the tuning is.
"""
import os
import statistics as st
from dataclasses import replace

from . import agents as ag
from .bench import _task
from .scenarios import HELDOUT, HELDOUT2, HELDOUT2_SEEDS, HELDOUT_SEEDS, random_scenario
from .sim import run_episode

TUNED = ["gamma", "k", "horizon", "min_half", "soft", "tox_floor", "c_tox", "beta", "spike_k", "cool_mult"]


def random_markets(n=120, ticks=6000, seed0=1):
    wins = {"as_only": 0, "fixed": 0}
    pnl = {"adaptive": [], "as_only": [], "fixed": []}
    inv = {"adaptive": 0, "as_only": 0, "fixed": 0}
    for i in range(n):
        sc = random_scenario(seed0 + i)
        res = {a: run_episode(ag.AGENTS[a](), sc, 5000 + i, ticks) for a in pnl}
        for a, r in res.items():
            pnl[a].append(r.pnl)
            inv[a] = max(inv[a], r.max_abs_inv)
        for b in wins:
            wins[b] += res["adaptive"].pnl > res[b].pnl
    out = {"n": n, "ticks": ticks, "win_vs": {b: wins[b] / n for b in wins}, "stats": {}}
    for a, v in pnl.items():
        v = sorted(v)
        out["stats"][a] = {"median": st.median(v), "p05": v[int(0.05 * n)], "worst": v[0],
                           "mean": st.mean(v), "loss_frac": sum(x < 0 for x in v) / n, "max_inv": inv[a]}
    return out


def sweep(ticks=6000, seeds=None, factors=(0.7, 1.3)):
    seeds = seeds or HELDOUT_SEEDS[:6]
    base = ag.ADAPTIVE

    def total(p):
        t = 0.0
        for sc in HELDOUT:
            for s in seeds:
                t += run_episode(ag.MarketMaker(p), sc, s, ticks).pnl
        return t / (len(HELDOUT) * len(seeds))
    ref = total(base)
    rows = [("baseline", 1.0, ref)]
    for name in TUNED:
        for f in factors:
            v = getattr(base, name) * f
            if isinstance(getattr(base, name), int):
                v = max(1, round(v))
            rows.append((name, f, total(replace(base, **{name: v}))))
    return ref, rows


GEN2_AGENTS = ["adaptive", "adaptive2", "searched", "as_only", "fixed"]


def gen2(ticks=10000, seeds=None, workers=None):
    """Mean PnL of every agent on the second held-out bank (FIFO queue, quote delay, noisy/reactive rivals)."""
    from .bench import run_grid
    seeds = seeds or HELDOUT2_SEEDS
    grid = run_grid(HELDOUT2, GEN2_AGENTS, seeds, ticks, workers or min(4, os.cpu_count() or 1))
    return {(sc.name, a): st.mean(r["pnl"] for r in grid[(sc.name, a)]) for sc in HELDOUT2 for a in GEN2_AGENTS}


def main(kind):
    if kind == "gen2":
        res = gen2()
        print("mean PnL, HELDOUT2 (seeds 2001-2012, 10,000 ticks)")
        print("  %-16s" % "" + "".join("%11s" % a for a in GEN2_AGENTS))
        for sc in HELDOUT2:
            print("  %-16s" % sc.name + "".join("%+11.0f" % res[(sc.name, a)] for a in GEN2_AGENTS))
        return 0
    if kind == "random":
        o = random_markets()
        print("random markets: %d, %d ticks each" % (o["n"], o["ticks"]))
        print("adaptive beats as_only in %.0f%% and fixed in %.0f%% of markets" % (
            100 * o["win_vs"]["as_only"], 100 * o["win_vs"]["fixed"]))
        for a, s in o["stats"].items():
            print("  %-8s median %+8.0f  p05 %+8.0f  worst %+8.0f  loss-making %4.1f%%  max|inv| %d" % (
                a, s["median"], s["p05"], s["worst"], 100 * s["loss_frac"], s["max_inv"]))
    else:
        ref, rows = sweep()
        print("mean held-out PnL, one parameter moved by +-30%% (baseline %+.0f)" % ref)
        worst = 0
        for n, f, v in rows[1:]:
            ch = (v - ref) / abs(ref) * 100
            worst = min(worst, ch)
            print("  %-10s x%.1f  %+9.0f  (%+5.1f%%)" % (n, f, v, ch))
        print("worst single change: %+.1f%%" % worst)
    return 0
