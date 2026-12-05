"""A tiny one-instrument exchange.

Prices are integer ticks and sizes are integer lots, so all accounting is exact.
The book is rebuilt every tick from the quotes of every participant.  Matching is
price priority; participants resting at the same price are ordered by a random rank
drawn once per tick (random time priority).  Nothing here knows about any strategy.
"""
from dataclasses import dataclass

BUY, SELL = 1, -1


@dataclass(frozen=True)
class Quote:
    """Two-sided quote. A side with size 0 is absent (its price is ignored)."""
    bid: int = 0
    bid_size: int = 0
    ask: int = 0
    ask_size: int = 0


NO_QUOTE = Quote()


@dataclass(frozen=True)
class Trade:
    """Public tape entry. aggressor=+1 means a buyer lifted a resting ask."""
    aggressor: int
    price: int
    size: int


def is_valid(q):
    """True iff q is a well-formed quote: exact ints, sizes >= 0, prices > 0 where used, not crossed."""
    try:
        bid, bs, ask, asz = q.bid, q.bid_size, q.ask, q.ask_size
    except AttributeError:
        return False
    for x in (bid, bs, ask, asz):
        if type(x) is not int:
            return False
    if bs < 0 or asz < 0:
        return False
    if bs > 0 and bid <= 0:
        return False
    if asz > 0 and ask <= 0:
        return False
    if bs > 0 and asz > 0 and bid >= ask:
        return False
    return True


def sanitize(q, inv, max_inv):
    """Exchange-side validation and risk clamp; always returns a safe Quote.

    Anything malformed (floats, NaN, bool, None, negative sizes, crossed quotes) becomes NO_QUOTE.
    Sizes are clamped so that even if every lot were filled, |inventory| could not exceed
    max_inv (the pre-trade risk limit).
    """
    if not is_valid(q):
        return NO_QUOTE
    bs = min(q.bid_size, max(0, max_inv - inv))
    asz = min(q.ask_size, max(0, max_inv + inv))
    return Quote(q.bid if bs else 0, bs, q.ask if asz else 0, asz)


class Book:
    """Resting liquidity for one tick. Entries are [price, rank, owner, size]."""
    __slots__ = ("bids", "asks")

    def __init__(self):
        self.bids = []
        self.asks = []

    def add(self, owner, rank, q):
        if q.bid_size > 0:
            self.bids.append([q.bid, rank, owner, q.bid_size])
        if q.ask_size > 0:
            self.asks.append([q.ask, rank, owner, q.ask_size])

    def finalize(self):
        self.bids.sort(key=lambda e: (-e[0], e[1]))
        self.asks.sort(key=lambda e: (e[0], e[1]))

    def best(self, exclude=None):
        """(best bid, best ask) over everyone but `exclude`; 0 means that side is empty."""
        b = next((e[0] for e in self.bids if e[2] != exclude and e[3] > 0), 0)
        a = next((e[0] for e in self.asks if e[2] != exclude and e[3] > 0), 0)
        return b, a


def match(book, aggressor, size, limit=None):
    """Execute a market (or marketable-limit) order; returns [(owner, price, qty), ...].

    A BUY consumes asks from the lowest price; a SELL consumes bids from the highest.
    `limit` stops the sweep (BUY: do not pay more than limit; SELL: do not sell below).
    Total quantity never exceeds `size`, and no resting entry fills beyond its size.
    """
    side = book.asks if aggressor == BUY else book.bids
    out = []
    remaining = size
    i = 0
    n = len(side)
    while remaining > 0 and i < n:
        e = side[i]
        p = e[0]
        if limit is not None and ((aggressor == BUY and p > limit) or (aggressor == SELL and p < limit)):
            break
        take = e[3] if e[3] < remaining else remaining
        e[3] -= take
        remaining -= take
        out.append((e[2], p, take))
        if e[3] == 0:
            i += 1
    if i:
        del side[:i]
    return out
