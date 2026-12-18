# ADR-002: Add the 24-hour horizon; keep hourly origins; 5-minute origins only as a Phase 6 ablation
- Date: 2026-10-21
- Status: **accepted 2026-10-21** at the Phase 0 gate (Akshat accepted the Phase 0 defaults; reversible by a superseding ADR)

## Context
With stride $s$ bars between origins and horizon $H$ bars, the number of forecasts still pending at an
origin is $K = \lceil H/s \rceil - 1$ (Lemma A in `docs/proofs/lemma1.md`). Early feedback can only act
through pending forecasts, and its two channels scale with $K$:
- integrator lead: at issue events — the only events at which a bound is set — `when_known` is at most
  $K\eta(1-\alpha)$ log units above `delayed` on the same outcome path (Corollary 2; the any-event bound
  $(K+1)\eta(1-\alpha)$ is reached only between origins and never enters an issued bound);
- the window correction sees at most $K$ unresolved forecasts among its $N \le W$, and its *tightening*
  branch $(M+P)/N < \alpha - \tau$ is feasible in a calm window ($P = K$, $M = 0$) only if $W > K/(\alpha-\tau)$.

| origins | $H$ | $K$ | max lead on issued bounds $K\eta(1-\alpha)$, $\eta=0.01$ | $\eta=0.05$ | $W$ needed for tightening, $\alpha=0.10$ | $\alpha=0.05$ |
|---|---|---|---|---|---|---|
| hourly | 1h | 0 | 0 | 0 | any | any |
| hourly | 6h | 5 | 0.045 | 0.225 | $> 50$ | $> 100$ |
| hourly | 24h | 23 | 0.21 | 1.04 | $> 230$ | $> 460$ |
| 5-min | 6h | 71 | 0.64 | 3.2 | $> 710$ | $> 1420$ |
| 5-min | 24h | 287 | 2.6 | 12.9 | $> 2870$ | $> 5740$ |

(The any-event bound is $(K+1)\eta(1-\alpha)$, e.g. 0.054 / 0.27 at $K = 5$.)

(A doubling of realized variance, i.e. volatility $\times 1.41$, is $0.69$ log units; a volatility
doubling is $2\log 2 = 1.39$.) At the proposal's primary setting (hourly, 6h) and the likely selected
$\eta \le 0.02$, the early-feedback effect on the *integrator* is $\le 0.09$ log units on issued bounds
(under $10\%$ wider), each early confirmation acting for at most 5 issues; the pilot
(`docs/phase0_review.md` §2) measured $\le 0.008$ log-width difference between `when_known` and
`delayed`. The window-correction channel is larger ($+0.30$ at $W = 24$ after one burst) but is also the
over-widening candidate, and it scales with $K$ exactly like the lead (M2+M4 in the review).

## Options considered
A. Keep $H \in \{1h, 6h\}$ only. Cheapest; risk that the effect is too small to measure.
B. Add $H = 24h$ at hourly origins ($K = 23$). Same pipeline; one more label column; lead-time
   distribution up to 23 hours; $\approx 730$ non-overlapping 24h windows per asset in the 2-year test set.
C. Add 5-minute origins at $H = 6h$ ($K = 71$). Twelve-fold more forecasts, but consecutive targets share
   71/72 of their bars, so the effective number of independent outcomes barely grows while every
   metric's serial dependence (HAC lag, block length) explodes; the base model also sees the burst one
   bar later, so the calibrator's advantage is confounded with base-model adaptivity.
D. Both B and C.

## Decision
**B.** `configs/base.yaml` gets `horizons_bars: [12, 72, 288]`. **H1, H2 and H3 are all pre-registered
at both 6h and 24h** (both levels, TCN base; Holm over the full set). 24h is added because it is the
setting where early feedback has room to act (H1) — and for the same reason it is the setting where the
over-widening mechanisms are largest (one burst fills a $W = 24$ window, combined jump $\approx +0.9$ log
units), so H2/H3 must be tested there too; assigning each hypothesis its most favourable horizon would
be deck-stacking. 5-minute origins are a Phase 6 ablation on simulation and validation only.

The table also shows that the **window grid must depend on $K$ for every window rule**: with
$W \in \{24, 72\}$ (current `configs/calibration_grid.yaml`) the gate's tightening branch is infeasible
at $\alpha = 0.05$ for every horizon with $K \ge 5$, and at $K = 23$ a $W = 24$ window contains a single
resolved forecast, which makes `resolved`, `naive`, `expected` and `gated-v2` degenerate as well. This is
mechanism M1 in `docs/phase0_review.md`; the grid change is in ADR-004.

## Consequences
- Phase 1 builds labels for 1h/6h/24h and purges 288-bar boundary crossings for the 24h label.
- Phase 3: TCN gets one quantile head per (horizon, level) or a shared trunk with horizon-specific
  heads (decide in Phase 3); training cost $\times 1.5$.
- Evaluation: HAC lag $\ge 23$ and the block bootstrap's expected block of 168 origins are already
  adequate for 24h; Holm correction spans H1–H3 $\times \{6h, 24h\} \times \{0.90, 0.95\}$ for the
  primary claims (protocol edit before freeze). Windows $W \in \{K + 24, K + 72\}$ per horizon.
- Effective test sample for 24h is small ($\sim 730$ independent windows per asset): report CIs honestly.
