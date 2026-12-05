"""Market simulator and episode runner.

Market model (all in ticks / lots):
  * latent fundamental v follows a random walk with rare jumps, plus a directional drift
    during "toxic" episodes in which an informed trader sends same-side market orders;
  * the *public* mid is v lagged by `pub_lag` ticks (price discovery is not instant);
  * two competing market makers quote around the public mid with fixed spreads;
  * noise traders send random market orders (Poisson arrivals);
  * an arbitrageur who knows v sweeps any quote that is mispriced by more than `fee`.

The three random streams (fundamental path, order flow, queue ranks) are separate and are
drawn a fixed number of times per tick, so the market a strategy faces is identical no matter
what it does. That makes agent-vs-agent comparisons paired (same seed = same market).
"""
import math
import random
from dataclasses import dataclass

from .exchange import BUY, SELL, NO_QUOTE, Book, Quote, Trade, is_valid, match, sanitize


@dataclass(frozen=True)
class Scenario:
    name: str
    sigma: float = 0.30          # diffusion, ticks per step
    jump_prob: float = 0.0       # per tick
    jump_size: float = 0.0       # std of a jump, ticks
    lam_noise: float = 0.6       # noise orders per tick
    noise_size: float = 2.0      # mean noise order size (lots)
    arb_prob: float = 0.7        # chance the arbitrageur acts in a tick
    arb_fee: float = 0.5         # ticks of edge the arbitrageur needs
    arb_cap: int = 40            # max lots swept per side per tick
    toxic_start: float = 0.0     # per-tick chance an informed episode starts
    toxic_len: int = 120         # mean episode length (ticks)
    toxic_drift: float = 0.10    # ticks per step in the informed direction
    toxic_size: int = 6          # lots per informed order
    toxic_rate: float = 0.5      # chance of an informed order per tick during an episode
    pub_lag: int = 3             # public mid lags fundamental by this many ticks
    toxic_acc: float = 1.0       # chance an informed order points the way the price will move
    undercut: int = 0            # lots of a rival that quotes 1 tick inside the agent's previous quote (0 = none)
    fifo: bool = False           # time priority at equal price: a quote that has not moved keeps its place
    delay: int = 0               # the agent's quote reaches the book this many ticks after it was computed
    react: tuple = ()            # reactive rivals: (half_spread, lots, gain); widen by gain x flow toxicity
    comp: tuple = ((2, 4), (4, 8))   # competitors: (half-spread ticks, lots)
    start_price: int = 10000


@dataclass
class Obs:
    """Everything the agent may see when quoting at tick t (never the true value)."""
    t: int
    mid: float            # public mid (ticks)
    tape: list            # Trade entries from the previous tick
    fills: list           # own fills from the previous tick: (side, price, size)
    inv: int
    cash: int
    ref_bid: int          # best competitor bid/ask now (0 = none)
    ref_ask: int
    max_inv: int
    ticks_left: int


@dataclass
class EpisodeResult:
    pnl: float
    sharpe: float
    max_drawdown: float
    max_abs_inv: int
    final_inv: int
    n_fills: int
    volume: int
    markout: float         # avg ticks/lot gained vs fundamental 10 ticks after fill (>0 good)
    quote_frac: float      # share of ticks with a live quote
    errors: int            # agent exceptions / rejected quotes (all fail-safe: no quote)
    curve: list            # equity every `curve_every` ticks
    fills: list            # (tick, side, price, size)
    v_final: float         # final fundamental (for audits: pnl == cash(fills) + inv*v_final)


def _poisson(rng, lam):
    L = math.exp(-lam)
    k, p = 0, 1.0
    while True:
        p *= rng.random()
        if p <= L:
            return k
        k += 1


def _geom(rng, mean):
    # integer >= 1 with the given mean
    p = 1.0 / max(1.0, mean)
    return 1 + int(math.log(1.0 - rng.random()) / math.log(1.0 - p)) if p < 1 else 1


class Episode:
    """One market plus one agent, advanced a tick at a time.

    run_episode() drives it for batch benchmarks; the live dashboard drives three of them in lockstep.
    Set record=False for open-ended runs (no per-tick history is kept).
    """

    def __init__(self, agent, sc, seed, max_inv=40, block=500, curve_every=100, markout_h=10,
                 record=True, n_ticks=None):
        self.agent, self.sc, self.max_inv = agent, sc, max_inv
        self.block, self.curve_every, self.markout_h = block, curve_every, markout_h
        self.record, self.n_ticks = record, n_ticks
        self.env = random.Random(seed * 3 + 1)    # fundamental path and regimes
        self.flow = random.Random(seed * 3 + 2)   # order arrivals
        self.rank = random.Random(seed * 3 + 3)   # queue priority at equal price
        self.v = float(sc.start_price)
        self.vhist = [self.v] * (sc.pub_lag + 1)
        self.toxic_left, self.toxic_dir = 0, 1
        self.cash = self.inv = 0
        self.tape_prev, self.fills_prev = [], []
        self.all_fills, self.equity_curve, self.blocks, self.vpath = [], [], [], []
        self.peak = self.max_dd = 0.0
        self.max_inv_seen = 0
        self.volume = self.errors = self.live_ticks = self.n_fills = 0
        self.last_block_eq = 0.0
        self.t = 0
        self._push_jump = 0.0
        self._push_toxic = None
        self.prev_q = NO_QUOTE
        self.qpipe = [NO_QUOTE] * sc.delay
        self.age = {}                           # owner -> (last quote, ticks unchanged), for FIFO priority
        self.rx_imb, self.rx_tv = 0.0, 1.0      # reactive rivals' running view of the public tape
        # last-tick view (read by the dashboard)
        self.eq = 0.0
        self.mid_pub = int(round(self.v))
        self.q = NO_QUOTE
        self.jumped = self.toxic_now = False
        self.tick_fills = []

    # -- live controls (applied at the start of the next tick) ------------------------------
    def push_jump(self, size):
        self._push_jump += float(size)

    def push_toxic(self, direction, ticks):
        self._push_toxic = (1 if direction >= 0 else -1, max(1, int(ticks)))

    def _prio(self, owner, q, rk=None):
        """Queue rank (lower fills first). Random by default; with sc.fifo, older unchanged quotes win ties.
        The random draw is always made so that the RNG stream does not depend on the queue model."""
        if rk is None:
            rk = self.rank.random()
        if not self.sc.fifo:
            return rk
        last, n = self.age.get(owner, (None, 0))
        n = n + 1 if last == q else 0
        self.age[owner] = (q, n)
        return 1.0 / (1.0 + n)

    def step(self):
        sc, t, env, flow, rank = self.sc, self.t, self.env, self.flow, self.rank
        # ---- fundamental ----------------------------------------------------------
        if self._push_toxic is not None:
            self.toxic_dir, self.toxic_left = self._push_toxic
            self._push_toxic = None
        elif self.toxic_left <= 0 and env.random() < sc.toxic_start:
            self.toxic_left = _geom(env, sc.toxic_len)
            self.toxic_dir = 1 if env.random() < 0.5 else -1
        step = env.gauss(0.0, sc.sigma)
        self.jumped = env.random() < sc.jump_prob
        if self.jumped:
            step += env.gauss(0.0, sc.jump_size)
        if self._push_jump:
            step += self._push_jump
            self.jumped = True
            self._push_jump = 0.0
        toxic_now = self.toxic_now = self.toxic_left > 0
        if toxic_now:
            step += sc.toxic_drift * self.toxic_dir
            self.toxic_left -= 1
        self.v += step
        v = self.v
        self.vhist.append(v)
        if self.record:
            self.vpath.append(v)
        elif len(self.vhist) > 64:
            del self.vhist[:32]
        lag = min(sc.pub_lag, len(self.vhist) - 1)
        mid_pub = self.mid_pub = round(self.vhist[-1 - lag])

        # ---- resting liquidity: competitors, then the agent ------------------------
        book = Book()
        for k, (h, sz) in enumerate(sc.comp):
            cq = Quote(mid_pub - h, sz, mid_pub + h, sz)
            book.add("c%d" % k, self._prio("c%d" % k, cq), cq)
        if sc.react:                       # reactive rivals widen when the public tape turns one-sided
            sg = vl = 0
            for tr in self.tape_prev:
                sg += tr.aggressor * tr.size
                vl += tr.size
            self.rx_imb = 0.9 * self.rx_imb + 0.1 * sg
            self.rx_tv = 0.9 * self.rx_tv + 0.1 * vl
            rtox = min(1.0, abs(self.rx_imb) / (self.rx_tv + 1.0))
            for k, (h, sz, gain) in enumerate(sc.react):
                hh = h + int(round(gain * rtox))
                rq = Quote(mid_pub - hh, sz, mid_pub + hh, sz)
                book.add("r%d" % k, self._prio("r%d" % k, rq), rq)
        if sc.undercut > 0:                # adversarial rival hugging the agent's last quote from inside
            rk, pq = rank.random(), self.prev_q
            ub = pq.bid + 1 if pq.bid_size else 0
            ua = pq.ask - 1 if pq.ask_size else 0
            if ub > 0 and ua > 0 and ub >= ua:
                ub = ua = 0
            if ub > 0 or ua > 0:
                uq = Quote(ub, sc.undercut if ub else 0, ua, sc.undercut if ua else 0)
                book.add("u", self._prio("u", uq, rk), uq)
        ref_b, ref_a = book.best()
        left = (self.n_ticks - t) if self.n_ticks is not None else 10 ** 9
        obs = Obs(t, float(mid_pub), self.tape_prev, self.fills_prev, self.inv, self.cash, ref_b, ref_a,
                  self.max_inv, left)
        try:
            raw = self.agent.quote(obs)
        except Exception:
            raw = NO_QUOTE
            self.errors += 1
        if raw is not NO_QUOTE and not is_valid(raw):
            self.errors += 1
        q = sanitize(raw, self.inv, self.max_inv)
        if sc.delay:                         # stale quote: computed `delay` ticks ago, re-checked against today's inventory
            self.qpipe.append(q)
            q = sanitize(self.qpipe.pop(0), self.inv, self.max_inv)
        self.q = q
        if q.bid_size or q.ask_size:
            self.live_ticks += 1
        book.add("me", self._prio("me", q), q)
        book.finalize()
        self.prev_q = q

        # ---- incoming orders ---------------------------------------------------------
        events = []
        for _ in range(_poisson(flow, sc.lam_noise)):
            events.append(("n", BUY if flow.random() < 0.5 else SELL, _geom(flow, sc.noise_size)))
        if flow.random() < sc.toxic_rate and toxic_now:
            tside = self.toxic_dir
            if sc.toxic_acc < 1.0 and flow.random() >= sc.toxic_acc:
                tside = -tside             # the informed trader is sometimes wrong
            events.append(("t", tside, sc.toxic_size))
        if flow.random() < sc.arb_prob:
            events.append(("a", 0, sc.arb_cap))
        flow.shuffle(events)

        tape, my_fills = [], []
        for kind, side, size in events:
            if kind == "a":
                lim_buy = math.ceil(v - sc.arb_fee) - 1      # buy only asks priced <= this
                lim_sell = math.floor(v + sc.arb_fee) + 1    # sell only into bids >= this
                parts = [(BUY, match(book, BUY, size, lim_buy)), (SELL, match(book, SELL, size, lim_sell))]
            else:
                parts = [(side, match(book, side, size))]
            for aggr, fl in parts:
                for owner, px, qty in fl:
                    tape.append(Trade(aggr, px, qty))
                    self.volume += qty
                    if owner == "me":
                        s = 1 if aggr == SELL else -1    # aggressor sells => my bid was hit => I bought
                        self.inv += s * qty
                        self.cash -= s * px * qty
                        my_fills.append((s, px, qty))
                        self.n_fills += 1
                        if self.record:
                            self.all_fills.append((t, s, px, qty))
        self.tape_prev, self.fills_prev, self.tick_fills = tape, my_fills, my_fills

        # ---- accounting ----------------------------------------------------------------
        a = abs(self.inv)
        if a > self.max_inv_seen:
            self.max_inv_seen = a
        eq = self.eq = self.cash + self.inv * v
        if eq > self.peak:
            self.peak = eq
        dd = self.peak - eq
        if dd > self.max_dd:
            self.max_dd = dd
        if (t + 1) % self.curve_every == 0:
            self.equity_curve.append(eq)
        if (t + 1) % self.block == 0:
            self.blocks.append(eq - self.last_block_eq)
            self.last_block_eq = eq
        self.t = t + 1

    def result(self):
        n_ticks, blocks = self.t, self.blocks
        eq_final = self.cash + self.inv * self.v
        # Sharpe over blocks of `block` ticks (unitless: mean/std * sqrt(#blocks))
        if len(blocks) > 1:
            mu = sum(blocks) / len(blocks)
            var = sum((b - mu) ** 2 for b in blocks) / (len(blocks) - 1)
            sd = math.sqrt(var)
            sharpe = (mu / sd) * math.sqrt(len(blocks)) if sd > 1e-12 else (0.0 if abs(mu) < 1e-12 else math.copysign(99.0, mu))
        else:
            sharpe = 0.0
        # markout: per lot, ticks gained relative to the fundamental `markout_h` ticks later
        num = den = 0.0
        for (tf, s, px, qty) in self.all_fills:
            j = min(tf + self.markout_h, n_ticks - 1)
            num += s * (self.vpath[j] - px) * qty
            den += qty
        return EpisodeResult(
            pnl=eq_final, sharpe=sharpe, max_drawdown=self.max_dd, max_abs_inv=self.max_inv_seen,
            final_inv=self.inv, n_fills=len(self.all_fills), volume=int(den), markout=(num / den if den else 0.0),
            quote_frac=self.live_ticks / n_ticks, errors=self.errors, curve=self.equity_curve,
            fills=self.all_fills, v_final=self.v,
        )


def run_episode(agent, sc, seed, n_ticks, max_inv=40, block=500, curve_every=100, markout_h=10):
    ep = Episode(agent, sc, seed, max_inv, block, curve_every, markout_h, record=True, n_ticks=n_ticks)
    for _ in range(n_ticks):
        ep.step()
    return ep.result()
