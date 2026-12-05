# Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** Raahul S R
**Institution & Roll Identifier:** VIT Chennai | 23BAI1454
**GitHub Repository Link:** https://github.com/Raahul1237/yubi-challenge-3-raahul
**Target Commit Hash:** 4b2afc1 (code commit)

## 1. Problem Definition
Quote a bid and ask continuously, earn the spread from uninformed traders, and avoid being bled by informed traders (toxic flow) or piling-up inventory.

## 2. Solution Approach with usecase
1. Each tick the venue calls `agent.quote(obs)` with public data only: mid, last tape, own fills, inventory, rivals' best quotes.
2. The agent returns a two-sided `Quote` in integer ticks and lots.
3. The exchange rejects malformed quotes and clamps sizes to the inventory limit.
4. Orders match by price priority; fills update cash and inventory.
5. A benchmark scores PnL, drawdown and markout against baselines.

**Trade-off:** explainable online estimators over a learned policy: testable invariants, no training data, microsecond latency. Cost: lower PnL in benign markets.

## 3. User Interface Design wherever applicable
`make app` opens a local live dashboard: three agents trade one simulated market side by side (quotes, equity, inventory, toxicity gauge, live invariant checks); sliders worsen the market mid-run. `make run` writes `out/report.md` and an equity SVG.

## 4. System Architecture & Technical Approach
**Market.** Fundamental value: random walk, rare jumps, drift during informed episodes; the public mid lags it. Rivals (static, reactive or undercutting), noise traders, an arbitrageur, an informed trader.

**Agent (Avellaneda–Stoikov).** Reservation price r = mid − γσ²T·q; half-spread = ½γσ²T + (1/γ)ln(1+γ/k); σ is an EWMA. Three online defences: (1) flow toxicity, |EWMA signed volume| / EWMA volume above a noise floor, widens the spread, shrinks size and shifts the centre; (2) markout of own fills 8 ticks later widens when we are picked off; (3) a volume-spike detector triggers a cool-down of wide, small quotes. Risk: soft inventory band, hard exchange limit, drawdown kill-switch.

**Engineering.** Integer ticks and lots; stdlib only; separate RNG streams give every agent the same market.

## 5. Invariants, Concurrency & Edge Conditions
- **I1** |inventory| ≤ limit every tick, even for adversarial agents (huge, one-sided, garbage quotes).
- **I2** fail-safe: exception, NaN, negative or crossed quotes mean no quote.
- **I3** cash, inventory and PnL reconcile exactly from fills; no fill exceeds order size.
- **I4** determinism: same seed, same result, any worker count.
- **I5** identical market for every agent.

Edges: NaN mid, empty tape, ties, partial fills, crashes. 73 tests; a mutation check injects 17 bugs and the suite catches each.

## 6. Empirical Benchmarks & Performance Metrics
Environment: CPython 3.13, 2 vCPU Linux; 7 held-out scenarios disjoint from the 6 tuning ones; seeds 1001–1012; 10,000 ticks; `make run` 15 s. Mean PnL, adaptive / AS-only / fixed (max inventory adaptive vs fixed):
- stress_fast: +11,301 / +6,740 / −6,533 (14 vs 40)
- toxic_severe_h: +11,072 / +3,276 / −18,875 (14 vs 40)
- squeeze: −429 / −762 / −45,116 (22 vs 40)
- calm_wide: +10,340 / +12,257 / +19,225 (15 vs 40)

stress_fast, adaptive minus fixed: +17,834 (95% CI +15,893 to +19,888). Worst squeeze episode: −1,206 against −57,206. Quote p50 3.4 µs.

Added after freezing: adversarial and 120 random markets. Adaptive wins reactive_rivals (+12,235 vs −7,815 fixed) but **loses** to AS-only when informed flow is only 65% accurate (+19,457 vs +22,022). Over random markets it loses money in 0.8% (AS-only 11.7%).

Second generation: FIFO priority, quotes arriving 1–3 ticks late. `adaptive2`, built on dev markets, then run once on 9 fresh ones: fifo_toxic_h +12,274 vs +8,710, but 1–2k worse in noisy markets. Stale quotes hurt everyone: delay3_stress_h −188 (fixed −13,245). A random-search tuner beat my hand tuning out of sample (+10,625 vs +8,072 mean).

**Limits:** my own simulator; simple FIFO model; `serve-stdio` is not a venue protocol.

## 7. Trade-Off Analysis & Scalability Limits
Trade-off: safety over calm-market PnL (naive quoting earns 86% more in calm_wide, with far larger drawdown).

At 10× instruments, run in lockstep with a shared kill-switch: 56k decisions/s with the simulator, 290k agent-only (shard by instrument); parameters need per-instrument calibration.

## 8. AI Assistance Audit Log (Mandatory)
Tool: Claude. Flaws caught:
1. **Inventory skew 30× too strong.** γ=0.1, horizon 100 moved quotes 3 ticks per lot; the kill-switch tripped (PnL about −400). Fix: γ=0.02, horizon 40.
2. **Flattering scenarios.** With mild toxic flow, plain AS beat my defences. I added severe scenarios and report the cost.
3. **Test passing for the wrong reason.** A soft-limit test gave inventory with zero cash, tripping the kill-switch. Fixed.

Tuning used only dev scenarios; nothing changed after seeing held-out results.
