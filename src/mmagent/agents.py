"""Quoting strategies.

Agent interface (one method):  quote(obs: sim.Obs) -> exchange.Quote
Agents see only public information: the public mid, the tape, their own fills/inventory and the
competitors' best quotes.  They never see the fundamental value.

MarketMaker is an Avellaneda-Stoikov quoter (inventory-skewed reservation price, volatility-scaled
spread) plus three defences against informed ("toxic") flow, all driven by online estimates rather
than constants tied to a scenario:
  1. flow toxicity  = signed-volume imbalance / total volume (EWMA)  -> widen, shift, shrink;
  2. realised markout of our own fills (are we being picked off?)    -> widen;
  3. volume-spike detector (a sweep means someone knows something)    -> cool-down, wide and small.
Risk: soft inventory band (stop adding on the heavy side), exchange-enforced hard limit, and a
drawdown kill-switch that leaves only inventory-reducing quotes.
"""
import math
from dataclasses import dataclass, replace

from .exchange import NO_QUOTE, Quote


@dataclass(frozen=True)
class Params:
    # Avellaneda-Stoikov
    gamma: float = 0.02        # risk aversion
    k: float = 1.5             # order-arrival decay
    horizon: float = 40.0      # ticks over which inventory risk is priced
    min_half: float = 1.5      # never quote tighter than this half-spread (ticks)
    base_size: int = 5
    soft: float = 0.6          # fraction of max_inv after which we stop adding on that side
    # estimators
    a_vol: float = 0.02
    a_flow: float = 0.05
    a_mark: float = 0.05
    markout_h: int = 8
    min_var: float = 0.02
    # toxic-flow defences (set all c_* / beta to 0 and spike_k huge to switch off)
    tox_floor: float = 0.30
    c_tox: float = 1.0         # spread multiplier slope on toxicity
    beta: float = 5.0          # ticks to shift the centre with the flow direction at tox=1
    c_size: float = 0.5        # size shrink slope on toxicity
    c_adv: float = 1.0         # extra half-spread per tick of adverse markout
    spike_k: float = 3.0       # volume spike = this multiple of average volume
    spike_min: int = 8         # and at least this many lots in one tick
    cool_ticks: int = 8
    cool_mult: float = 2.5
    cool_size: float = 0.3
    # v2 options (0 = off; the frozen `adaptive` agent leaves them off)
    stick: int = 0             # keep last tick's price on a side if the new one is within this many ticks
    # risk
    max_dd: float = 400.0      # ticks*lots of drawdown (public mark) before the kill-switch


ADAPTIVE = Params()
# v2: keep quotes still when calm (preserves FIFO time priority) and react less hard to flow imbalance.
# Chosen on DEV2 only; it is a trade-off, not a free win (see SUBMISSION).
ADAPTIVE2 = replace(ADAPTIVE, stick=1, c_tox=0.5, c_size=0.3)
# Output of `python -m mmagent tune` (random search on DEV+DEV2, 3 seeds); better than hand-tuned on HELDOUT2.
SEARCHED = replace(ADAPTIVE, gamma=0.0145, k=1.28, horizon=28.8, min_half=1.92, tox_floor=0.35, c_tox=0.693,
                   beta=7.35, spike_k=4.35, cool_mult=2.83, soft=0.658)
AS_ONLY = replace(ADAPTIVE, c_tox=0.0, beta=0.0, c_size=0.0, c_adv=0.0, spike_k=1e9)


class MarketMaker:
    def __init__(self, params=ADAPTIVE):
        self.p = params
        self.prev_mid = None
        self.var = 0.09
        self.imb = 0.0
        self.tv = 1.0
        self.mk = 0.0
        self.cool = 0
        self.pending = []      # own fills awaiting a markout reading: (t, side, price)
        self.peak = 0.0
        self.halted = False
        self.last = None       # last quoted (bid, ask), for queue-preserving hysteresis
        self.tox = 0.0         # last-tick diagnostics (read by the dashboard)
        self.half = 0.0
        self.sigma = 0.0

    # -- helpers -------------------------------------------------------------------------
    def _update(self, o):
        p = self.p
        if self.prev_mid is not None:
            d = o.mid - self.prev_mid
            self.var = (1 - p.a_vol) * self.var + p.a_vol * d * d
        self.prev_mid = o.mid
        signed = vol = 0
        for tr in o.tape:
            signed += tr.aggressor * tr.size
            vol += tr.size
        if vol >= p.spike_min and vol > p.spike_k * self.tv:
            self.cool = p.cool_ticks
        elif self.cool > 0:
            self.cool -= 1
        self.imb = (1 - p.a_flow) * self.imb + p.a_flow * signed
        self.tv = (1 - p.a_flow) * self.tv + p.a_flow * vol
        for (s, px, qty) in o.fills:
            self.pending.append((o.t - 1, s, px))
        while self.pending and self.pending[0][0] <= o.t - p.markout_h:
            _, s, px = self.pending.pop(0)
            self.mk = (1 - p.a_mark) * self.mk + p.a_mark * s * (o.mid - px)

    # -- main --------------------------------------------------------------------------------
    def quote(self, o):
        p = self.p
        if not (isinstance(o.mid, float) and math.isfinite(o.mid)) or o.mid <= 0:
            return NO_QUOTE                      # fail-safe: no price, no quote
        self._update(o)
        eq = o.cash + o.inv * o.mid
        if eq > self.peak:
            self.peak = eq
        if self.peak - eq > p.max_dd:
            self.halted = True

        sig2 = max(self.var, p.min_var)
        tox = abs(self.imb) / (self.tv + 1.0)
        tox = min(1.0, max(0.0, (tox - p.tox_floor) / (1.0 - p.tox_floor)))
        adverse = max(0.0, -self.mk)

        half = 0.5 * p.gamma * sig2 * p.horizon + math.log(1.0 + p.gamma / p.k) / p.gamma
        half = max(p.min_half, half) * (1.0 + p.c_tox * tox) + p.c_adv * adverse
        size = p.base_size * max(0.0, 1.0 - p.c_size * tox)
        if self.cool > 0:
            half *= p.cool_mult
            size *= p.cool_size
        if self.halted:
            half *= 3.0
        self.tox, self.half, self.sigma = tox, half, math.sqrt(sig2)

        flow_dir = (self.imb > 0) - (self.imb < 0)
        centre = o.mid + p.beta * flow_dir * tox
        r = centre - p.gamma * sig2 * p.horizon * o.inv
        bid = math.floor(r - half)
        ask = math.ceil(r + half)
        if o.ref_ask and bid >= o.ref_ask:
            bid = o.ref_ask - 1
        if o.ref_bid and ask <= o.ref_bid:
            ask = o.ref_bid + 1
        if ask <= bid:
            ask = bid + 1
        if p.stick and self.last and tox == 0.0 and self.cool == 0 and not self.halted:
            lb, la = self.last                       # keep time priority when the move is small and flow is calm
            if abs(bid - lb) <= p.stick and abs(ask - la) <= p.stick and la > lb \
                    and not (o.ref_ask and lb >= o.ref_ask) and not (o.ref_bid and la <= o.ref_bid):
                bid, ask = lb, la

        f = o.inv / o.max_inv
        bid_scale = 1.0 if f <= 0 else max(0.0, 1.0 - f / p.soft)
        ask_scale = 1.0 if f >= 0 else max(0.0, 1.0 + f / p.soft)
        if self.halted:                          # only reduce inventory
            bid_scale = bid_scale if o.inv < 0 else 0.0
            ask_scale = ask_scale if o.inv > 0 else 0.0
        bs = int(round(size * bid_scale))
        asz = int(round(size * ask_scale))
        if bs <= 0 and asz <= 0:
            return NO_QUOTE
        self.last = (bid, ask)
        return Quote(bid if bs > 0 else 0, max(bs, 0), ask if asz > 0 else 0, max(asz, 0))


class FixedSpread:
    """Naive baseline: constant half-spread around the public mid, constant size, no skew."""

    def __init__(self, half=2, size=5):
        self.half, self.size = half, size

    def quote(self, o):
        if not (isinstance(o.mid, float) and math.isfinite(o.mid)):
            return NO_QUOTE
        m = int(round(o.mid))
        return Quote(m - self.half, self.size, m + self.half, self.size)


AGENTS = {
    "adaptive": lambda: MarketMaker(ADAPTIVE),
    "adaptive2": lambda: MarketMaker(ADAPTIVE2),
    "searched": lambda: MarketMaker(SEARCHED),
    "as_only": lambda: MarketMaker(AS_ONLY),
    "fixed": lambda: FixedSpread(),
}
