import math
import random
import unittest

from mmagent.exchange import BUY, SELL, NO_QUOTE, Book, Quote, is_valid, match, sanitize


def book_with(*entries):
    """entries: (owner, rank, Quote)"""
    b = Book()
    for owner, rank, q in entries:
        b.add(owner, rank, q)
    b.finalize()
    return b


class Sanitize(unittest.TestCase):
    def test_malformed_quotes_become_no_quote(self):
        bad = [Quote(10.5, 1, 12, 1), Quote(10, 1.0, 12, 1), Quote(float("nan"), 1, 12, 1), Quote(True, 1, 12, 1),
               Quote(10, -1, 12, 1), Quote(10, 1, 12, -5), Quote(12, 1, 12, 1), Quote(13, 1, 12, 1), Quote(0, 1, 12, 1),
               Quote(10, 1, 0, 1), Quote(None, 1, 12, 1), None, "quote", 42]
        for q in bad:
            self.assertEqual(sanitize(q, 0, 40), NO_QUOTE, q)

    def test_risk_clamp_makes_breach_impossible(self):
        q = sanitize(Quote(100, 1000, 102, 1000), 38, 40)
        self.assertEqual((q.bid_size, q.ask_size), (2, 78))
        q = sanitize(Quote(100, 1000, 102, 1000), -40, 40)
        self.assertEqual((q.bid_size, q.ask_size), (80, 0))
        q = sanitize(Quote(100, 5, 102, 5), 40, 40)
        self.assertEqual(q.bid_size, 0)

    def test_one_sided_quotes_are_valid(self):
        self.assertTrue(is_valid(Quote(100, 3, 0, 0)))
        self.assertTrue(is_valid(Quote(0, 0, 105, 3)))
        self.assertTrue(is_valid(NO_QUOTE))


class Matching(unittest.TestCase):
    def test_price_priority_and_prices(self):
        b = book_with(("a", 0.1, Quote(98, 5, 103, 5)), ("b", 0.2, Quote(99, 5, 102, 5)))
        fills = match(b, BUY, 7)
        self.assertEqual(fills, [("b", 102, 5), ("a", 103, 2)])
        fills = match(b, SELL, 8)
        self.assertEqual(fills, [("b", 99, 5), ("a", 98, 3)])

    def test_rank_decides_ties(self):
        b = book_with(("a", 0.9, Quote(0, 0, 100, 5)), ("b", 0.1, Quote(0, 0, 100, 5)))
        self.assertEqual(match(b, BUY, 3), [("b", 100, 3)])

    def test_limit_stops_sweep(self):
        b = book_with(("a", 0.1, Quote(0, 0, 101, 5)), ("b", 0.2, Quote(0, 0, 105, 5)))
        self.assertEqual(match(b, BUY, 50, limit=104), [("a", 101, 5)])
        b = book_with(("a", 0.1, Quote(99, 5, 0, 0)), ("b", 0.2, Quote(95, 5, 0, 0)))
        self.assertEqual(match(b, SELL, 50, limit=97), [("a", 99, 5)])

    def test_never_fills_more_than_order_or_resting_size(self):
        rng = random.Random(5)
        for _ in range(500):
            b = Book()
            total_ask = total_bid = 0
            for k in range(rng.randint(1, 4)):
                bs, asz = rng.randint(0, 6), rng.randint(0, 6)
                px = rng.randint(90, 110)
                b.add("o%d" % k, rng.random(), Quote(px - 2, bs, px + 2, asz))
                total_ask += asz
                total_bid += bs
            b.finalize()
            size = rng.randint(1, 20)
            side = rng.choice((BUY, SELL))
            fills = match(b, side, size)
            filled = sum(q for _, _, q in fills)
            self.assertLessEqual(filled, size)
            self.assertEqual(filled, min(size, total_ask if side == BUY else total_bid))
            self.assertTrue(all(q > 0 for _, _, q in fills))

    def test_double_fill_is_impossible(self):
        b = book_with(("a", 0.1, Quote(0, 0, 100, 4)))
        self.assertEqual(sum(q for *_, q in match(b, BUY, 3)), 3)
        self.assertEqual(sum(q for *_, q in match(b, BUY, 3)), 1)   # only the remaining lot
        self.assertEqual(match(b, BUY, 3), [])

    def test_best_excludes_owner(self):
        b = book_with(("me", 0.1, Quote(99, 5, 101, 5)), ("c", 0.2, Quote(98, 5, 102, 5)))
        self.assertEqual(b.best(exclude="me"), (98, 102))
        self.assertEqual(b.best(), (99, 101))


if __name__ == "__main__":
    unittest.main()
