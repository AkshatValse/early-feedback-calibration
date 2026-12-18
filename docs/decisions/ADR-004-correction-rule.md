# ADR-004: The window correction — what is structural, what the pilot showed, and what Phase 2 must decide
- Date: 2026-10-21 (revised the same day after the adversarial review and the gate pilot)
- Status: **deferral accepted 2026-10-21** (Phase 0 gate): the headline-rule decision is taken at the Phase 2
  gate on the bake-off below; the H3 rewording is applied to `research_plan.md`. Pilot evidence: `scripts/phase0_gate_pilot.py`, `results/phase0_gate_pilot/`
  seeds 0–1 (git `c03aa2d`, summaries in `docs/pilot/`): $K = 5$, constant misspecified base, one DGP
  (×4 bursts of 1–3 days, spikes, one plateau step-down, a 600-day calm stretch), $\kappa = 2$, $\tau = 0$,
  $C = 0.5$, $\eta \in \{0.01, 0.05\}$, $\alpha \in \{0.10, 0.05\}$, $W \in \{24, 72\}$.

## Context (structural facts, verified against `calibration.py`)
At an issue with hourly origins and no voids the window holds $N = W$ forecasts: $R = W - K$ resolved
(with $rm$ misses) and $P + j = \min(K, W)$ pending, $j$ of them early-confirmed. Hence $M = rm + j$ and
$$U = \frac{M + P}{N} = \frac{rm + K}{N}\quad\text{is invariant to early confirmation.}$$
- **Tightening feasibility.** `gated` tightens iff $(rm + K)/N < \alpha - \tau$, so in calm ($rm = 0$)
  it needs $N > K/(\alpha - \tau)$:

  | $K$ (setting) | $\alpha = 0.10$, $\tau = 0$ | $\alpha = 0.05$, $\tau = 0$ |
  |---|---|---|
  | 5 (6h, hourly) | $W > 50$; at $W = 72$: iff $\le 2$ resolved misses among the 67 resolved | $W > 100$: **infeasible** at $W \in \{24, 72\}$ |
  | 23 (24h, hourly) | $W > 230$ | $W > 460$ |
  | 71 (6h, 5-min) | $W > 710$ | $W > 1420$ |

  With the current grid, three of the four 6h cells and every 24h cell are **widen-only by construction**
  (pilot: $P(c<0) = 0.000$ exactly). The (72, 90%) cell tightens in 15–30% of origins (not "rarely":
  miss autocorrelation makes $rm \le 2$ common), capped at $c \ge -0.031\kappa$, and early feedback never
  enters that decision.
- **Degenerate windows.** At $K = 23$, $W = 24$ the window has $R = 1$ resolved forecast: `resolved`
  gives $c = -\alpha\kappa$ in $\approx 90\%$ of calm windows and $+C$ after any single miss; `gated-v2`'s
  tightening branch would act on one Bernoulli outcome. **The window grid must be $K$-dependent for every
  window rule**, not only `gated` (e.g. $W \in \{K + 24, K + 72\}$ or $W \ge K + 50$), and D2 must print $R$.
- **`expected` with $\hat p = \alpha$ is `naive` plus an offset.**
  $\mathrm{rate}_{\mathrm{expected}} = \mathrm{rate}_{\mathrm{naive}} + \alpha P/N$, so
  $\mathrm{dev}_{\mathrm{expected}} = \mathrm{dev}_{\mathrm{naive}} + \alpha(K - j)/N \in [0, \alpha K/W]$:
  $0.021$ / $0.007$ at $K = 5$, $W = 24$ / $72$ ($0.042$ / $0.014$ after $\kappa = 2$); $0.096$ / $0.032$ at
  $K = 23$. Each early confirmation moves it by $(1-\alpha)/N$ instead of $1/N$. It is two-sided and smooth,
  but its "pending accounting" is nearly a constant; the information would live in a model-based
  $\hat p$. It is also not exactly unbiased: a pending forecast that has *survived* $k$ bars unconfirmed
  has $\Pr(\text{miss} \mid \text{unconfirmed}) = (\alpha - q_k)/(1 - q_k) < \alpha$, so $\hat p = \alpha$
  leans toward widening (second order; a model-based $\hat p$ fixes it).
- **Every pending-accounting rule dominates the `naive` correction pointwise at $\tau = 0$**: expected by
  the identity above; gated in all three branches (widen: equal; hold: $0 \ge M/N - \alpha$; tighten:
  $(M+P)/N - \alpha \ge M/N - \alpha$). Consequence for H3 below.
- **Rectified noise under the null (M0).** Where tightening is infeasible, $c = \kappa(M/N - \alpha)^+$
  has $\mathbb E[c] \approx +0.05$ at $\kappa = 2$, $W = 24$ from sampling noise alone (closed-loop null run:
  $+0.05$–$0.07$; mean log width $+0.043$ over `delayed/none`). The dead-band $\tau$ is the remedy; the
  grid fixes $\tau = 0$, and the hard gate is discontinuous at $\tau > 0$.
- **Ambiguous zone.** `c` is recomputed from the window at every issue, so "hold" means $c = 0$
  (stateless). Decision: keep it stateless and fix the spec wording.

## What the pilot showed (seeds 0–1; direction identical in both)
- M1 structural zeros: confirmed exactly. $\theta$ shift: gated $-0.04$ to $-0.17$ below `resolved` in
  calm, 16/16 settings.
- The first draft's predicted consequences **did not appear**: calm exceedance for gated $\le$ resolved in
  16/16; stationary stretch pinned at $\alpha \pm 0.0007$ for all methods; **at matched overall coverage
  gated is tighter than `resolved` in 15/16 settings (0.002–0.060 log units) and tighter than `expected`
  in 15/16**; smallest long-calm oracle gap among window rules. Costs are localised: $+0.02$–$0.14$ width
  after downward shifts at $W = 24$, post-burst exceedance $+0.03$–$0.07$ (gated enters bursts from a
  lower $\theta$).
- At 90% the tightest method at matched coverage was `delayed/none` (no correction at all); at 95% the
  $W = 72$ corrections beat none by $\approx 0.05$.
- `when_known` vs `delayed` with the same correction: $\le 0.008$ log width, $\le 0.011$ post-burst
  exceedance.
- The raw "false-widening rate" (protocol item 5 / first-draft D5) is 0.53–0.70 for every correction —
  non-discriminating by construction.

## Null study D9 — full run (`results/null_study_20261021T202313Z_seed0`, 8,580 cells, 5 seeds, oracle base, no shifts)
Headline cell $\eta = 0.02$, $\kappa = 2$, $\tau = 0$, hard dead-band; width differences are mean log width
minus `delayed/none` (seed means; CI range = min/max of the per-seed block-bootstrap bounds):

| $K$, level | window | `gated` | `gated_resolved` | `expected` | `resolved` | `naive` |
|---|---|---|---|---|---|---|
| 5, 90% | $K{+}24$ | **+0.030** [0.008, 0.052] | +0.049 | +0.050 | +0.060 | +0.049 |
| 5, 90% | $K{+}72$ | +0.016 [−0.003, 0.034] | +0.023 | +0.022 | +0.024 | +0.023 |
| 5, 95% | $K{+}24$ | +0.018 | +0.031 | +0.032 | +0.039 | +0.029 |
| 23, 90% | $K{+}24$ | +0.033 [−0.018, 0.070] | +0.056 | +0.054 | +0.071 | +0.059 |
| 23, 90% | $K{+}72$ | +0.035 | +0.074 | +0.070 | +0.112 | +0.072 |

- Every integrator arm holds exceedance at $\alpha$ (0.101 / 0.051 / 0.102) — Lemma 1 in action.
- **Every window correction widens under the null** (M0), and the effect is *not* gated-specific: the
  two-sided rules pay about twice as much as `gated` at $K = 5$ because their $c$ is symmetric noise
  ($P(c<0) \approx 0.57$) that the integrator absorbs but width still pays for; `gated` has $P(c<0) = 0$
  exactly and $\mathbb E[c] = +0.07$ (M0's prediction of $+0.05$ was the right order). The gated penalty
  is positive in all five seeds at $K = 5$, $W = K{+}24$, 90%; at $K = 23$ the per-seed CIs include 0.
- The early-feedback channel is irrelevant under the null: `when_known/X` vs `when_known/X[off]` differ by
  $\le 0.01$ log width everywhere.
- The integrator itself costs $\approx 0.03$ log width against the oracle ($K = 5$) and $0.06$ ($K = 23$).
- **Reading for the bake-off:** on a shift-free series the best rule is *no correction*; corrections must
  earn their width on the shift DGPs (quick sim: window rules cut excess misses after bursts by 4–10 per
  event vs `delayed/none`). The selection criterion across DGPs decides; the null penalty is the H3 cost.

## Options
1. **$K$-dependent windows** for the existing rules ($W \ge 1.5 K/(\alpha - \tau)$ makes the gate two-sided;
   at 24h/95% that is $\approx 690$ origins — no longer "fast").
2. **`gated-v2`**: widen on $M/N > \alpha + \tau$ (early information), tighten on the resolved-only rate
   $rm/R < \alpha - \tau$ (feasible whenever `resolved` is); asymmetry only in timing, not feasibility.
3. **`expected`** with $\hat p = \alpha$ (identity above) or with a model-based $\hat p$ (Phase 6).
4. **Integrator only** (`when_known` + `none`): the minimal early-feedback method; in the pilot
   `delayed/none` was the tightest method at 90%.
5. Soft dead-band $(|L - \alpha| - \tau)^+$ with $\tau$ in the grid (addresses M0 and the discontinuity).

## Decision (proposed)
Defer the headline-rule choice to the Phase 2 gate, and make Phase 2 decide it on evidence:
- Run `gated`, `gated-v2`, `expected`, `when_known+none` and `delayed/none` through (i) a **null DGP with
  a calibrated base** (D9: $\mathbb E[c]$, $P(c>0)$, width vs $c \equiv 0$), (ii) the shift DGPs with an
  **adaptive HAR-type base**, (iii) $K \in \{0, 5, 23\}$, with $K$-dependent windows and $\tau$ in the grid.
- Selection criterion: the protocol's validation rule (min mean log quantile score s.t. $|\text{exc} -
  \alpha| \le 0.01$), applied to simulation first.
- Keep `gated` in the main table unless (i)–(ii) show it loses at matched coverage; the first draft's
  "switch to `expected`" is withdrawn.

## Bake-off decision procedure (coded, after the Phase 2 methods review of 2026-10-21)
- **Equal budgets.** The arms entered in the bake-off get the same number of configurations under the rule
  written in `configs/sim_study.yaml` (`bakeoff` key); `evf.sim_runner.family_sizes` reports the per-arm
  count and a test asserts equality. A best-of-60 versus best-of-3 comparison is a winner's-curse
  comparison and is not allowed.
- **Criterion.** `scripts/select_rule.py` applies the pre-registered validation criterion to a
  `summary.csv`: minimise mean log quantile score subject to $|\text{exceedance} - \alpha| \le 0.01$, ties
  broken by excess misses after upward (ex-post) events — per family, per seed, per (DGP, base, $K$,
  level), with the **oracle base excluded**. The winner must hold in every seed (protocol rule); the
  outcome is written to `selection.csv` and recorded here at the Phase 2 gate.
- **Inference.** H1 confidence intervals resample *events*, not origins (block resampling over pooled
  post-event origins straddles unrelated events and is invalid); the block bootstrap is kept for
  origin-level statistics only.

## Consequences
- `configs/calibration_grid.yaml`: windows become $K$-dependent for every window rule; $\tau \in \{0, 0.01,
  0.02\}$; equal grid sizes per family (currently 8 vs 4 — a violation of rule 4).
- **H3 must be rewritten before Phase 2** (`phase_plan.md` Q6): name the comparator explicitly
  (`when_known+none`, the integrator-only early updater — *not* the `naive` correction, which every
  pending-accounting rule dominates pointwise), state the direction per regime, and add the null
  statistic D9 as the primary test.
- `method_spec.md`: add the `expected` identity; say "reset" for the ambiguous zone.
- The paper must disclose that the correction rule was revisited after the proposal (whatever Phase 2
  decides) — a protocol-change line in the reproducibility checklist.
- ADR-002's 24h horizon inherits the $K$-scaling caveat (M2+M4): at 24h one burst fills a $W = 24$
  window and the combined jump is $\approx +0.9$ log units; D8 is mandatory there.
