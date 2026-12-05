# mmagent: an adversarially robust market-making agent (Yubi Problem 3)

A market-making agent that earns the spread from uninformed flow while defending against adverse
selection, plus the exchange simulator and benchmark it is tested on. Python standard library only.

## Run (one command, about 20 s)

```
make run
```

Needs Python 3 and nothing else (no installs; tested on CPython 3.11, 3.12 and 3.13; Docker image uses 3.12.8). Or in Docker (pinned base image):

```
docker build -t mmagent . && docker run --rm -v "$PWD/out:/app/out" mmagent
```

`make run` simulates 7 **held-out** market scenarios x 3 agents x 12 seeds x 10,000 ticks, prints a
results table with paired bootstrap confidence intervals, and writes `out/report.md`,
`out/metrics.json` and an equity-curve SVG.

```
make app       # live dashboard in the browser (http://localhost:8000), Ctrl+C to stop
make test      # 74 unit, edge-case, invariant, live-app and out-of-sample tests (unittest, no pytest needed)
make mutate    # injects 17 bugs one at a time; the suite must fail each time (about 5 minutes)
```

## Live dashboard

`make app` opens a local web app (standard library only). The adaptive, AS-only and fixed-spread agents trade
the *same* simulated market tick by tick: price and quotes, equity, inventory, a flow-toxicity gauge, an event log
and live invariant checks (inventory limit, fills reconcile with inventory, identical market for all agents, valid
quotes). Sliders and buttons (price jumps, toxic buying/selling bursts, volatility, informed order size) make the
market worse while it runs, so you can watch the naive quoter hit its inventory limit and bleed while the
defended agent protects itself. With no controls touched, the live numbers equal the batch benchmark exactly
(a test checks this). It binds to localhost only; POST bodies are JSON-only and size-limited; foreign `Host`
headers are rejected. In Docker: `docker run --rm -p 8000:8000 mmagent python -m mmagent app --host 0.0.0.0`.

## How it works

```
 market (sim.py)                 exchange (exchange.py)                agent (agents.py)
 fundamental v: random walk ---> book rebuilt every tick: competitors   obs: public mid, tape, own
   + jumps + informed drift      + agent quotes; price priority,        fills, inventory, rivals
 public mid = v lagged L ticks   random queue rank at equal price  <--- quote(obs) -> Quote
 noise traders (Poisson)         sanitize(): malformed -> no quote;
 arbitrageur (sweeps stale       sizes clamped so |inventory| <= limit
   quotes), informed trader      fills -> cash / inventory / PnL
```

**Agent** (`agents.MarketMaker`): Avellaneda-Stoikov quoting (inventory-skewed reservation price,
volatility-scaled spread, volatility estimated online) plus three defences against toxic flow: a
flow-toxicity score (signed-volume imbalance) that widens, shrinks and shifts the quotes; a markout
monitor on its own fills; and a volume-spike cool-down. Risk controls: soft inventory band, hard limit
enforced by the exchange, drawdown kill-switch. Baselines: `as_only` (same agent, defences off) and
`fixed` (constant spread, no skew).

**Interface** for a tournament harness: implement `quote(obs) -> Quote(bid, bid_size, ask, ask_size)` in
integer ticks and lots (`exchange.Quote`, `sim.Obs`). The exact interface of any external tournament is
not specified in the brief, so adapting `Obs`/`Quote` to it is a thin wrapper.

## Layout

```
src/mmagent/exchange.py   Quote, validation + risk clamp, order book, matching
src/mmagent/sim.py        scenarios, market model, episode runner, accounting, metrics
src/mmagent/agents.py     MarketMaker (adaptive / AS-only) and FixedSpread baseline
src/mmagent/scenarios.py  dev scenarios (tuning) and held-out scenarios (reporting), disjoint seeds
src/mmagent/bench.py      paired grid runner, bootstrap CIs, latency, determinism digest
src/mmagent/report.py     tables, markdown, SVG
src/mmagent/robust.py     random-market benchmark and parameter sweep
src/mmagent/tune.py       random-search tuner, evaluated on held-out bank 2
src/mmagent/multi.py      10-instrument portfolio run with shared kill-switch
src/mmagent/stdio.py      JSON-lines adapter (stdin/stdout)
src/mmagent/app.py        live dashboard server (server-sent events) + web/index.html
tests/                    exchange, agent, invariants (incl. adversarial agents), out-of-sample, write-up
```

## Honest limits

The simulator is the author's own; its informed flow is perfectly directional, which rewards a
flow-following defence by construction. Parameters were tuned on the dev scenarios only; the held-out
scenarios were evaluated after the parameters were fixed. The default competitors are static; reactive and
undercutting rivals, quote delay and a simple FIFO queue exist only in the extra scenario banks. In calm markets the naive fixed-spread quoter earns more (it takes unbounded
inventory risk); the benchmark reports that trade-off instead of hiding it. See `SUBMISSION.md`.

## Robustness extras

```
make random    # 120 randomly drawn markets (about 30 s)
make sweep     # each tuned parameter moved by +-30% (about 80 s)
make gen2      # every agent on held-out bank 2: FIFO queue, quote delay, adversaries (about 40 s)
make tune      # random-search tuner, scored on dev banks, evaluated on HELDOUT2 (about 80 s)
make multi     # 10 instruments in lockstep with a portfolio kill-switch: decisions/s, shared risk
python -m mmagent serve-stdio   # JSON lines in, quote JSON lines out (see src/mmagent/stdio.py)
```

Agents: `adaptive` (frozen, hand-tuned), `adaptive2` (keeps quotes still when calm, to hold FIFO priority;
less reactive to flow imbalance), `searched` (output of `make tune`), `as_only` and `fixed` baselines.

Scenario banks: `ADVERSARIAL` (noisy informed traders, undercutter, reactive rivals) was added after `adaptive` was
frozen. `DEV2` (adds FIFO queue priority and quote delay) was used to design `adaptive2` and the tuner.
`HELDOUT2` with seeds 2001-2012 was only run afterwards. Results, including where the new agents lose, are in SUBMISSION.md.


## Submission note

The "Target Commit Hash" in SUBMISSION.md is the last code commit (a file cannot contain its own hash). Later commits change only documentation and that header line. The frozen commit sent to the coordinator is the final HEAD.
