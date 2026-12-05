"""Automated parameter search: does a machine-tuned agent beat my hand-tuned one out of sample?

Random search (seeded) over log-scaled multipliers of the hand-tuned parameters. The score is mean PnL
over DEV + DEV2 scenarios and DEV seeds only; the winner is then evaluated once on HELDOUT2 (seeds 2001+)
against the hand-tuned agent, with a paired bootstrap CI.
"""
import math
import random
import statistics as st
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from . import agents as ag
from .bench import paired_bootstrap
from .scenarios import DEV, DEV2, DEV_SEEDS, HELDOUT2, HELDOUT2_SEEDS
from .sim import run_episode

SPACE = ["gamma", "k", "horizon", "min_half", "tox_floor", "c_tox", "beta", "spike_k", "cool_mult", "soft"]


def _job(a):
    p, sc, seed, ticks = a
    return run_episode(ag.MarketMaker(p), sc, seed, ticks).pnl


def _mean(ex, p, bank, seeds, ticks):
    jobs = [(p, sc, s, ticks) for sc in bank for s in seeds]
    return st.mean(ex.map(_job, jobs, chunksize=4))


def candidate(rng, base, spread=0.4):
    kw = {}
    for n in SPACE:
        kw[n] = getattr(base, n) * math.exp(rng.uniform(-spread, spread))
    kw["soft"] = min(0.95, kw["soft"])
    kw["tox_floor"] = min(0.9, kw["tox_floor"])
    return replace(base, **kw)


def search(n=40, ticks=4000, seeds=DEV_SEEDS[:3], workers=4, seed=11, base=ag.ADAPTIVE):
    rng = random.Random(seed)
    bank = DEV + DEV2
    with ProcessPoolExecutor(workers) as ex:
        best, best_s = base, _mean(ex, base, bank, seeds, ticks)
        ref = best_s
        for _ in range(n):
            c = candidate(rng, base)
            sc = _mean(ex, c, bank, seeds, ticks)
            if sc > best_s:
                best, best_s = c, sc
    return best, ref, best_s


def evaluate(p, base=ag.ADAPTIVE, ticks=10000, workers=4):
    with ProcessPoolExecutor(workers) as ex:
        out = {}
        for sc in HELDOUT2:
            jobs = [(q, sc, s, ticks) for q in (p, base) for s in HELDOUT2_SEEDS]
            r = list(ex.map(_job, jobs, chunksize=4))
            k = len(HELDOUT2_SEEDS)
            out[sc.name] = (r[:k], r[k:])
    return out


def main():
    best, ref, bs = search()
    print("tuning score (mean PnL, dev banks, 3 seeds): hand-tuned %+.0f -> searched %+.0f" % (ref, bs))
    print("changed parameters:", ", ".join("%s %.3g->%.3g" % (n, getattr(ag.ADAPTIVE, n), getattr(best, n))
                                           for n in SPACE))
    res = evaluate(best)
    allm, allb = [], []
    for name, (m, b) in res.items():
        d = [x - y for x, y in zip(m, b)]
        lo, hi = paired_bootstrap(d)
        allm.append(st.mean(m)); allb.append(st.mean(b))
        print("  %-16s searched %+8.0f  hand-tuned %+8.0f  diff CI [%+.0f, %+.0f]" % (name, st.mean(m), st.mean(b), lo, hi))
    print("held-out mean over scenarios: searched %+.0f vs hand-tuned %+.0f" % (st.mean(allm), st.mean(allb)))
    return 0
