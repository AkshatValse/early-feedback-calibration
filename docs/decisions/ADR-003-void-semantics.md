# ADR-003: A confirmed miss is never voided (missing-bar semantics for the calibrator)
- Date: 2026-10-21
- Status: **accepted 2026-10-21** for the calibrator (bug fix, implemented + tested) and for the metric-side
  wording in `docs/evaluation_protocol.md` (Phase 0 gate; Akshat accepted the defaults).

## Context
The scaffold voided every pending forecast that covered a missing bar, with no credit. Under the
`when_known` integrator a forecast can be early-confirmed as a miss *and then* hit a missing bar; the
scaffold kept its $+\eta(1-\alpha)$ credit while marking it void. This violates the accounting invariant
("void $\Rightarrow$ no credit") and breaks Lemma 1 (i) and (ii): under repeated gaps $\theta$ is
unbounded (reproduced; see `docs/proofs/lemma1.md`, R2). The adversarial proof check also showed that the
obvious repair — *reverse the credit when the forecast is voided* — is not enough: the lemma needs "no
credit at any event" for void forecasts, not zero net credit, because between detection and voiding
$\theta$ would carry a transient credit that the bounded-score assumption does not control (explicit
counterexample in R2).

## Options considered
A. **Reverse the credit at voiding.** Keeps "void $\Leftrightarrow$ zero net credit $\Leftrightarrow$
   excluded from all metrics". Rejected: Lemma 1 fails (R2 counterexample), and it is a retroactive edit
   of $\theta$.
B. **A confirmed miss stays a miss.** If $S_i(k) > u_i$ at an observed bar $k$ before the first missing
   bar, then $Y_i \ge S_i(k) > u_i$ whatever the missing increments are ($x \ge 0$), so $\mathrm{err}_i = 1$
   is certain. The forecast resolves as a miss at the first missing bar, is credited once
   (`delayed`: at that bar; `when_known`: already at detection), and is flagged `y_known = False` because
   $Y_i$ itself is unknown. A forecast that hits a gap *before* confirmation is void and never credited.
   With this rule a void forecast is never detected, so (A4′) holds for both integrators.
C. **Credit `when_known` misses only at resolution.** Removes the early-credit mechanism entirely;
   defeats the purpose of the method. Rejected.

## Decision
**B.** Implemented in `src/evf/calibration.py` (`observe_bar`, missing-bar branch; new `Forecast.y_known`
field) with regression tests `test_confirmed_miss_then_gap_resolves_as_miss_not_void`,
`test_gap_before_confirmation_voids_without_credit`, `test_telescoping_invariant_with_missing_bars`.
Lemma 1's assumptions were restated accordingly ((A1′) bounds observed partial sums; (A4′) no credit at
any event for void forecasts).

## Consequences
- **Metrics (draft protocol edit, needs Akshat's OK):** confirmed-miss-with-gap forecasts count in
  exceedance-rate, shift-recovery and lead-time metrics (their outcome is known), and are excluded only
  from metrics that need $Y_i$ (quantile score, raw-scale tightness). Both counts are reported. Gaps are
  rare on Binance spot (see `docs/data_notes.md`), so the practical effect is small; the point is
  consistency between the theory and the code.
- **Window counts:** such forecasts are resolved with `err = 1` and `miss_known = True`, so the
  correction sees them as known misses — correct, since they are.
- The `issue()` guard was tightened to `k == _last_bar` (event order assumed by Lemma A); test
  `test_issue_before_observe_is_rejected`.
