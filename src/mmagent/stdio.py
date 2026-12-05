"""JSON-lines adapter: one observation per input line, one quote per output line.

  in : {"t":1,"mid":10000.4,"tape":[[1,10002,3]],"fills":[[1,10001,2]],"inv":0,"cash":0,
        "ref_bid":9998,"ref_ask":10003,"max_inv":40,"ticks_left":9000}
  out: {"bid":9997,"bid_size":5,"ask":10003,"ask_size":5}
A malformed line yields {"error": "..."} and the agent state is untouched. Output is passed
through exchange.sanitize, so a harness never receives a quote that breaches the inventory limit.
"""
import json
import sys

from .agents import AGENTS
from .exchange import Trade, sanitize
from .sim import Obs


def handle(agent, line, max_inv_default=40):
    try:
        d = json.loads(line)
        o = Obs(t=int(d["t"]), mid=float(d["mid"]),
                tape=[Trade(int(a), int(p), int(s)) for a, p, s in d.get("tape", [])],
                fills=[(int(a), int(p), int(s)) for a, p, s in d.get("fills", [])],
                inv=int(d["inv"]), cash=int(d["cash"]), ref_bid=int(d.get("ref_bid", 0)),
                ref_ask=int(d.get("ref_ask", 0)), max_inv=int(d.get("max_inv", max_inv_default)),
                ticks_left=int(d.get("ticks_left", 0)))
    except (ValueError, KeyError, TypeError) as e:
        return {"error": "bad observation: %s" % e}
    q = sanitize(agent.quote(o), o.inv, o.max_inv)
    return {"bid": q.bid, "bid_size": q.bid_size, "ask": q.ask, "ask_size": q.ask_size}


def serve(name="adaptive", fin=None, fout=None):
    fin, fout = fin or sys.stdin, fout or sys.stdout
    agent = AGENTS[name]()
    for line in fin:
        if line.strip():
            fout.write(json.dumps(handle(agent, line)) + "\n")
            fout.flush()
    return 0
