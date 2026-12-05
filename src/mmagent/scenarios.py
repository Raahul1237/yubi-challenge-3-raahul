"""Scenario banks.

DEV scenarios are used to design and tune the agent.  HELDOUT scenarios use different
parameters (volatility, jump size, flow intensity, lag, competitor spreads) and are only used
for the reported benchmark and the out-of-sample tests.  Seeds are disjoint as well.
"""
from .sim import Scenario

DEV = [
    Scenario("calm"),
    Scenario("jumpy", jump_prob=0.003, jump_size=6.0),
    Scenario("toxic", toxic_start=0.004, toxic_len=120, toxic_drift=0.10, toxic_size=6, toxic_rate=0.5),
    Scenario("stress", jump_prob=0.003, jump_size=6.0, toxic_start=0.004, toxic_len=120,
             toxic_drift=0.10, toxic_size=6, toxic_rate=0.5),
    Scenario("toxic_severe", toxic_start=0.004, toxic_len=100, toxic_drift=0.35, toxic_size=10, toxic_rate=0.9),
    Scenario("stress_severe", jump_prob=0.003, jump_size=8.0, toxic_start=0.004, toxic_len=100,
             toxic_drift=0.35, toxic_size=10, toxic_rate=0.9),
]

HELDOUT = [
    Scenario("calm_wide", sigma=0.45, lam_noise=0.4, noise_size=3.0, comp=((3, 6), (5, 10))),
    Scenario("jumpy_big", sigma=0.35, jump_prob=0.002, jump_size=10.0, pub_lag=5),
    Scenario("toxic_heavy", sigma=0.25, toxic_start=0.006, toxic_len=90, toxic_drift=0.15,
             toxic_size=8, toxic_rate=0.7, lam_noise=0.5),
    Scenario("stress_fast", sigma=0.40, jump_prob=0.004, jump_size=8.0, toxic_start=0.005, toxic_len=150,
             toxic_drift=0.12, toxic_size=7, toxic_rate=0.6, pub_lag=4, arb_prob=0.85),
    Scenario("toxic_severe_h", sigma=0.35, toxic_start=0.005, toxic_len=80, toxic_drift=0.30, toxic_size=9,
             toxic_rate=0.85, pub_lag=4, lam_noise=0.5),
    Scenario("squeeze", sigma=0.30, jump_prob=0.002, jump_size=7.0, toxic_start=0.004, toxic_len=110,
             toxic_drift=0.50, toxic_size=12, toxic_rate=1.0, comp=((2, 5), (3, 5)), pub_lag=4),
    Scenario("quiet_informed", sigma=0.20, lam_noise=0.3, toxic_start=0.003, toxic_len=200,
             toxic_drift=0.06, toxic_size=4, toxic_rate=0.4, comp=((2, 5), (3, 5))),
]

# Harder, adversarial held-out markets (added after the agent was frozen; parameters never retuned).
ADVERSARIAL = [
    Scenario("noisy_informed", sigma=0.30, toxic_start=0.005, toxic_len=130, toxic_drift=0.12,
             toxic_size=7, toxic_rate=0.6, toxic_acc=0.65),
    Scenario("undercut", sigma=0.30, lam_noise=0.5, undercut=4),
    Scenario("reactive_rivals", sigma=0.30, toxic_start=0.005, toxic_len=120, toxic_drift=0.15,
             toxic_size=7, toxic_rate=0.7, react=((2, 5, 3.0), (3, 6, 3.0))),
    Scenario("adversarial_mix", sigma=0.35, jump_prob=0.003, jump_size=8.0, toxic_start=0.005,
             toxic_len=120, toxic_drift=0.18, toxic_size=8, toxic_rate=0.7, toxic_acc=0.75,
             undercut=4, react=((2, 5, 3.0),), pub_lag=4),
]

DEV_SEEDS = list(range(1, 13))
HELDOUT_SEEDS = list(range(1001, 1013))


def random_scenario(seed):
    """A random market drawn from wide parameter ranges (seeded; independent of every bank above)."""
    import random as _r
    from .sim import Scenario as S
    r = _r.Random(seed * 7919 + 13)
    informed = r.random() < 0.7
    kw = dict(
        sigma=r.uniform(0.15, 0.5), lam_noise=r.uniform(0.25, 0.7), noise_size=r.uniform(2.0, 4.0),
        jump_prob=r.choice([0.0, 0.001, 0.003]), jump_size=r.uniform(4.0, 10.0),
        pub_lag=r.randint(2, 6),
        comp=((r.randint(2, 3), r.randint(4, 6)), (r.randint(3, 5), r.randint(5, 9))),
    )
    if informed:
        kw.update(toxic_start=r.uniform(0.002, 0.006), toxic_len=r.randint(60, 200),
                  toxic_drift=r.uniform(0.05, 0.4), toxic_size=r.randint(4, 12),
                  toxic_rate=r.uniform(0.3, 1.0), toxic_acc=r.choice([1.0, 0.8, 0.65]))
    if r.random() < 0.3:
        kw["undercut"] = r.randint(3, 5)
    if r.random() < 0.3:
        kw["react"] = ((2, 5, r.uniform(1.0, 4.0)),)
    return S("rnd%d" % seed, **kw)


# ---- second generation: queue priority (fifo), stale quotes (delay), noisy/adaptive adversaries ----
# DEV2 was used to design the v2 agent (`adaptive2`); HELDOUT2 and seeds 2001-2012 were only run afterwards.
_T = dict(toxic_start=0.005, toxic_len=120, toxic_drift=0.15, toxic_size=7, toxic_rate=0.7)
DEV2 = ADVERSARIAL + [
    Scenario("fifo_calm", sigma=0.30, fifo=True),
    Scenario("fifo_toxic", sigma=0.30, fifo=True, **_T),
    Scenario("delay2_toxic", sigma=0.30, delay=2, **_T),
]

HELDOUT2 = [
    Scenario("noisy_h", sigma=0.40, toxic_start=0.006, toxic_len=100, toxic_drift=0.2, toxic_size=8,
             toxic_rate=0.8, toxic_acc=0.6, pub_lag=4),
    Scenario("noisy_jumpy_h", sigma=0.30, jump_prob=0.003, jump_size=7.0, toxic_start=0.005, toxic_len=130,
             toxic_drift=0.12, toxic_size=6, toxic_rate=0.6, toxic_acc=0.7),
    Scenario("undercut_h", sigma=0.35, lam_noise=0.6, undercut=6, comp=((2, 5), (4, 7))),
    Scenario("reactive_h", sigma=0.35, toxic_start=0.005, toxic_len=110, toxic_drift=0.2, toxic_size=8,
             toxic_rate=0.8, react=((3, 6, 2.0), (2, 4, 4.0))),
    Scenario("fifo_calm_h", sigma=0.35, lam_noise=0.5, fifo=True, comp=((2, 5), (3, 6))),
    Scenario("fifo_toxic_h", sigma=0.35, fifo=True, toxic_start=0.005, toxic_len=100, toxic_drift=0.3,
             toxic_size=9, toxic_rate=0.85, pub_lag=4),
    Scenario("delay1_h", sigma=0.35, delay=1, toxic_start=0.005, toxic_len=110, toxic_drift=0.2,
             toxic_size=8, toxic_rate=0.8),
    Scenario("delay3_stress_h", sigma=0.40, delay=3, jump_prob=0.003, jump_size=8.0, toxic_start=0.005,
             toxic_len=120, toxic_drift=0.15, toxic_size=7, toxic_rate=0.7, pub_lag=4),
    Scenario("everything_h", sigma=0.35, fifo=True, delay=2, undercut=4, react=((2, 5, 3.0),), toxic_acc=0.7,
             jump_prob=0.003, jump_size=8.0, toxic_start=0.005, toxic_len=120, toxic_drift=0.18,
             toxic_size=8, toxic_rate=0.7),
]
HELDOUT2_SEEDS = list(range(2001, 2013))
