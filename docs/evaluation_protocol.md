# Evaluation protocol (DRAFT — frozen at Phase 4 gate; edits after freeze require an ADR)

## Data use
- Train 2020–2022, validation 2023, test 2024-01-01 → 2025-12-31 (UTC). Purge targets crossing boundaries.
- Base models fixed after training (main). Refit-yearly variant is a robustness check.
- Calibrators run online through validation and then test; calibrator state at the start of test is the
  state at the end of validation (warm start). Report a cold-start variant as robustness.
- A forecast whose horizon contains a missing bar is **void** — excluded from all metrics, credits
  nothing — *unless* its miss was confirmed before the first missing bar (then Y_i ≥ S_i > u_i is certain):
  it resolves as a miss, is credited once, counts in exceedance-rate and shift-recovery metrics, and is
  excluded only from metrics that need Y_i (quantile score). Record both counts. (ADR-003)

## Metrics (per asset × horizon × level × base × calibrator × seed)
1. **Exceedance rate** and |rate − α|.
2. **Quantile score** on log scale: S(u, y) = (1{y ≤ u} − (1−α))(log u − log y), consistent for the
   (1−α)-quantile because log is increasing (GPL scoring). Also report on raw scale.
3. **Tightness**: mean log upper bound; **width–coverage frontier** by sweeping the calibrator step size.
4. **Shift recovery** (primary for H1). **Primary event label (ADR-005, accepted 2026-10-22):** origin k
   is an upward shift event iff RV(k, k+288] / med_30d(RV_24h) > 4 — the forward 24-hour realized variance
   over the median of the trailing-24h RV series over the 30 days ending one day before k — and the
   trailing-24h ratio at k is ≤ 4 (the burst has not started); same-kind events at least 864 bars apart,
   earliest kept. This is an **evaluation-only label with look-ahead**, applied identically to every
   method and never seen by any calibrator (implemented as `evf.metrics.forward_shift_events`). Events of
   either asset within 864 bars of each other form one **cluster**, which is the unit of the paired
   bootstrap. Excess misses = misses − α·L over the next L = 72 origins. Because the label selects windows
   with large realized variance, it mechanically induces misses for every method: only paired differences
   are interpretable. **Sensitivities, always reported:** the originally drafted ex-post detector
   (`evf.metrics.shift_events`: ρ_k = trailing-24h RV / 30-day median, event at the first crossing above
   k_mult = 2; in simulation its precision is 0.25 and its detection lag ≈ 10 h, so its post-window opens
   after the early-feedback mechanism has acted), the forward label at k = 3, and DGP-truth events in
   simulation (suffix `_dgp`). Downward events use the same construction with ratio < 1/4.
   Time-to-recover is **one-sided**: origins until the trailing-24-origin exceedance returns to ≤ α + tol
   with tol = 1/24. H1 is **directional** (ours has fewer excess misses), so its test and minimum
   detectable difference are one-sided; two-sided values are reported alongside.
5. **Over-widening diagnostics (H3)**: exceedance rate in calm regimes (bottom RV tercile) and after
   downward shifts; in simulation, mean log(bound/oracle bound); **paired conditional miss rate**: miss
   rate over the next L origins given c > 0 minus the same given c = 0, with a block-bootstrap CI and the
   counterfactual miss rate of the θ-only bound (the raw "c > 0 followed by few misses" fraction has a null
   value ≈ 0.56 and is not reported); conditional mean log width by regime with `delayed/none` as reference.
   **Null statistic (D9, primary for H3):** on a shift-free simulation with a calibrated base, E[c], P(c > 0)
   and mean log width relative to c ≡ 0 and to `delayed/none`.
6. **Early-detection lead time**: for each confirmed-early miss, horizon bars remaining at detection.
7. **Runtime**: calibrator update cost per origin; training cost.

## Uncertainty and tests
- **Event-level statistics (H1):** the independent unit is the shift event; paired differences are
  resampled by drawing events with replacement (2,000 resamples), the **same resampled events for every
  method**; the CI is suppressed when fewer than 5 events exist. The event count is printed next to every CI.
- **Origin-level statistics** (coverage, width, D5, D9): stationary block bootstrap over origins (expected
  block 168 origins; sensitivity 48, 336), resampling the **same blocks** across methods for paired
  differences. 2,000 resamples. Report 95% CIs.
- **H2 (matched-coverage width):** for each arm, interpolate mean log width at exceedance = α along the
  η sweep; compare to `delayed/none` and to the oracle gap in simulation.
- Diebold–Mariano on quantile-score differences with Newey–West HAC, lag ≥ H/stride − 1 (sensitivity ×2).
- Seeds: report mean ± sd across 3 seeds and the bootstrap within seed; claims must hold for each seed.
- Do NOT use Christoffersen independence tests on overlapping horizons without adjustment.
- Multiple comparisons: primary claims = H1–H3 on {6h, 24h} × {0.90, 0.95} × TCN → Holm correction over
  the full set (ADR-002); everything else descriptive.
- Report $\hat B = \max_i |\log Y_i - b_i|$ on train and validation per horizon and the implied Lemma 1
  constant (ADR-001).

## Validation selection criterion (for tuning)
Minimize mean log quantile score subject to |exceedance − α| ≤ 0.01 on validation; ties broken by excess
misses after validation shift events. Equal grid size per calibrator family.
