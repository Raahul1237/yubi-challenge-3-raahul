"""10-instrument portfolio, stepped in lockstep in ONE process, with a shared drawdown kill-switch.

Each instrument has its own market (a held-out scenario, its own seed) and its own agent.  The portfolio
layer adds one rule the single-instrument agent does not have: if combined equity falls more than
`PORTFOLIO_DD` below its peak, every agent is switched to inventory-reducing quotes only.
This measures what the scalability claim is really about: decisions per second including the simulator.
"""
import time

from . import agents as ag
from .scenarios import HELDOUT, HELDOUT2
from .sim import Episode

PORTFOLIO_DD = 1500.0


def run(n_inst=10, ticks=5000, agent="adaptive", seed0=3001, dd_limit=PORTFOLIO_DD):
    bank = HELDOUT + HELDOUT2
    eps = [Episode(ag.AGENTS[agent](), bank[i % len(bank)], seed0 + i, n_ticks=ticks, record=False)
           for i in range(n_inst)]
    peak = worst_gross = 0.0
    trips = 0
    t0 = time.perf_counter()
    for _ in range(ticks):
        for e in eps:
            e.step()
        eq = sum(e.eq for e in eps)
        peak = max(peak, eq)
        if peak - eq > dd_limit:
            for e in eps:
                if hasattr(e.agent, "halted") and not e.agent.halted:
                    e.agent.halted = True
                    trips += 1
        worst_gross = max(worst_gross, sum(abs(e.inv) for e in eps))
    dt = time.perf_counter() - t0
    return {"instruments": n_inst, "ticks": ticks, "decisions": n_inst * ticks, "seconds": dt,
            "decisions_per_s": n_inst * ticks / dt, "pnl": sum(e.eq for e in eps),
            "max_gross_inv": worst_gross, "max_inv_single": max(e.max_inv_seen for e in eps),
            "halts": trips, "errors": sum(e.errors for e in eps)}


def main():
    for name in ("adaptive", "adaptive2"):
        r = run(agent=name)
        print("%-8s %d instruments x %d ticks: %.1f s = %.0f decisions/s (agent + simulator, 1 process)" % (
            name, r["instruments"], r["ticks"], r["seconds"], r["decisions_per_s"]))
        print("         portfolio PnL %+.0f, max gross inventory %d (limit 10 x 40), max single %d, "
              "portfolio halts %d, errors %d" % (r["pnl"], r["max_gross_inv"], r["max_inv_single"], r["halts"], r["errors"]))
    return 0
