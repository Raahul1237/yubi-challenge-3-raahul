# Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** Raahul S R
**Institution & Roll Identifier:** VIT Chennai | 23BAI1454
**GitHub Repository Link:** https://github.com/Raahul1237/yubi-challenge-3-raahul
**Target Commit Hash:** 91df423 (code commit)

## 1. Problem Definition
Quote a bid and ask continuously, earn the spread from uninformed traders, and avoid being bled by informed traders (adverse selection, toxic flow) or piling-up inventory. The hard part is bounding losses when quotes go stale or flow turns one-sided.

## 2. Solution Approach with usecase
1. Each tick the venue calls `agent.quote(obs)` with public data only: reference mid, last tape, own fills, inventory, competitors' best quotes.
2. The agent returns a two-sided `Quote` (integer ticks and lots).
3. The exchange rejects malformed quotes and clamps sizes so the inventory limit cannot be breached.
4. Orders match by price priority; fills update cash and inventory.
5. A benchmark scores PnL, Sharpe, drawdown and markout against baselines.

**Trade-off:** an explainable quoting model with online estimators over a learned policy: testable invariants, no training data, microsecond latency. Cost: lower PnL in benign markets (§6).

## 3. User Interface Design wherever applicable
`make app` opens a local live dashboard (stdlib only): the three agents trade one simulated market side by side, with price and quotes, equity, inventory, a toxicity gauge and live invariant checks. Sliders and buttons (jumps, toxic bursts) worsen the market mid-run. `make run` writes `out/report.md`, `metrics.json` and an equity SVG.

## 4. System Architecture & Technical Approach
**Market.** Fundamental value: random walk, rare jumps, drift during informed episodes; the public mid lags it, so quotes go stale. Static competitors, noise traders, an arbitrageur and an informed trader.

**Agent (Avellaneda–Stoikov).** Reservation price r = mid − γσ²T·q; half-spread = ½γσ²T + (1/γ)ln(1+γ/k); σ is an online EWMA. Three defences, all estimated online: (1) flow toxicity, |EWMA signed volume| / EWMA volume above a noise floor, widens the spread, shrinks size and shifts the centre; (2) markout of own fills 8 ticks later widens when we are picked off; (3) a volume-spike detector triggers a cool-down of wide, small quotes. Risk: soft inventory band, exchange-enforced hard limit, drawdown kill-switch.

**Engineering.** Integer ticks and lots (exact accounting); stdlib only; independent RNG streams give every agent the same market.

## 5. Invariants, Concurrency & Edge Conditions
- **I1** |inventory| ≤ limit every tick, even for adversarial agents (huge, one-sided, garbage quotes).
- **I2** fail-safe: exception, NaN, negative or crossed quotes mean no quote.
- **I3** cash, inventory and PnL reconcile exactly from fills; no fill exceeds order or resting size.
- **I4** determinism: same seed, same result; identical digest for 1 vs 2 workers.
- **I5** identical market for every agent.

Edges: NaN/zero mid, empty tape, ties, partial fills, crashes. 54 tests; a mutation check injects 13 bugs and the suite catches all 13.

## 6. Empirical Benchmarks & Performance Metrics
Environment: simulation, CPython 3.13, 2 vCPU Linux; 7 held-out scenarios disjoint from the 6 tuning ones; seeds 1001–1012; 10,000 ticks; `make run` about 15 s. Mean PnL, adaptive / AS-only / fixed-spread (max inventory adaptive vs fixed):
- stress_fast: +11,301 / +6,740 / −6,533 (14 vs 40)
- toxic_severe_h: +11,072 / +3,276 / −18,875 (14 vs 40)
- squeeze: −429 / −762 / −45,116 (22 vs 40)
- calm_wide: +10,340 / +12,257 / +19,225 (15 vs 40)

stress_fast, adaptive minus fixed-spread: +17,834 (95% bootstrap CI +15,893 to +19,888). Worst adaptive episode in squeeze: −1,206, against −57,206. Quote latency p50 3.4 µs, p99 6.1 µs.

**Limits:** my own simulator; perfectly directional informed flow rewards flow-following; static competitors; no queue model.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: safety over calm-market PnL (naive quoting earns about 86% more in calm_wide, with far larger drawdown); online estimators over a learned policy.

At 10× instruments: one Python process caps near 290k decisions/s (shard by instrument); unmodelled latency and queue position would dominate PnL; γ, β and the toxicity floor need per-instrument calibration.

## 8. AI Assistance Audit Log (Mandatory)
Tool: Claude (claude.ai, with code execution). Flaws I caught:
1. **Inventory skew 30× too strong.** γ=0.1 with a 100-tick horizon moved quotes 3 ticks per lot; fills were adverse and the kill-switch tripped (PnL about −400). Fix: γ=0.02, horizon 40.
2. **Flattering scenarios.** With mild toxic flow, plain AS beat my defences: too benign. I added severe scenarios and report the benign-market cost.
3. **Test passing for the wrong reason.** A soft-limit test gave inventory with zero cash, tripping the kill-switch. Fixed with consistent cash.

Tuning used only dev scenarios and seeds 1–12; nothing changed after seeing held-out results.
