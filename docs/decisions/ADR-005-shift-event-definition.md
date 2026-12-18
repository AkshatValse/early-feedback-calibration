# ADR-005: Shift-event definition for H1 — forward-24h ratio at k = 4, evaluation-only label, cluster-level inference
- Date: 2026-10-22
- Status: **accepted 2026-10-22** (Akshat approved: forward-24h ratio at k = 4 as the primary H1 label with
  cluster-level inference; the ex-post k = 2 rule kept as a sensitivity). Supersedes the event clause of
  `evaluation_protocol.md` item 4 as first drafted. Evidence: `scripts/event_definition_sweep.py`,
  run `event_sweep_20261022T183802Z_seed0` (27 definitions × 5 DGPs × 5 seeds, plus counts on the real 2023
  bars), tables in `docs/event_definition_sweep.md`.

## Context
H1 ("faster recovery after upward volatility shifts") is scored per event: excess misses in the 72 origins
after the event. The protocol's ex-post detector (trailing-24h RV > k × 30-day median, k = 2) has three
measured defects:
1. **Precision 0.25** on the step-up DGP (0.53 at k = 3, 0.75 at k = 4): most declared events are
   heavy-tail noise, which dilutes the per-event effect (the measured effect sits almost entirely in
   events near a true shift: mean difference −4.7 misses/event near vs −0.7 calm, quick power run).
2. **Detection lag** 10 h (k = 2) to 21 h (k = 4) after the burst starts, because a trailing-24h average
   needs hours to react: the post-event window opens *after* the early-feedback mechanism has acted at
   the 6h horizon (K = 5 pending ⇒ the early credits land within 5 h). Hit rate of the post-window on a
   scheduled burst: 0.00–0.06.
3. **Cross-asset dependence**: 12 of 14 BTC events have an ETH event within 24 h; the pooled count
   overstates the independent sample roughly two-fold.
Persistence requirements change nothing (ratios move slowly); a 6-hour RV numerator is dominated at
every k (precision 0.11–0.29, 26–81 false triggers per year on the shift-free DGP). Look-ahead labels
remove the lag but cannot raise precision above the ex-post value at the same window and k.

## Decision (accepted)
- **Primary event label for H1 (real data and simulation alike):** `fwd24h`, k = 4. Origin k is an upward
  shift event iff $\mathrm{RV}(k, k{+}288] / \mathrm{med}_{30\mathrm{d}}(\mathrm{RV}_{24\mathrm{h}}) > 4$ (median of
  the trailing-24h RV series over the 30 days ending one day before k) **and** the trailing-24h ratio at k
  is ≤ 4 (the burst has not started); same-kind events at least 864 bars apart, earliest kept. This is an
  **evaluation-only label with look-ahead**: it is applied identically to every method and never seen by
  any calibrator, so it is admissible for conditional metrics. Measured: precision 0.77 (seed range
  0.50–1.00; Wilson [0.62, 0.88]), recall 0.78, lag median −1.5 h (p10 −13 h, p90 +7 h), window hit rate
  0.45 (vs 0.00 ex post), 2.6 false triggers/year on the shift-free DGP; on the 2023 validation bars 30
  pooled events = **16 cross-asset clusters** per year.
- **Inference unit = cluster:** events of either asset within 864 bars of each other form one cluster; the
  paired bootstrap resamples clusters (same resampled clusters for every method); CI suppressed below 5
  clusters.
- **Sensitivities, always reported:** the original ex-post k = 2 rule (pre-registered; lagged, diluted),
  `fwd24h` k = 3 (precision 0.54, 24 clusters/year), and DGP-truth events in simulation.
- **Expected power:** two test years ≈ 32 clusters; one-sided MDD at 80% power under Holm/12
  ≈ 0.58 σ_d — about 2.3 misses/event at 6h (σ_d ≈ 4 pooled; the near-shift σ_d is what matters and is
  larger, ≈ 3.3 at K = 5 in the quick run). The mechanism has room at 24h (K = 23), where the label's
  forward window matches the horizon; at 6h the attributable effect is expected to be small.

## Consequences
- `evaluation_protocol.md` item 4 gains the `fwd24h`/k = 4 definition and the cluster unit (draft edit,
  marked "proposed, ADR-005"); the ex-post rule stays as the stated sensitivity.
- Code: `evf.metrics.forward_shift_events` + cluster helper; `scripts/sim_study.py` and the real-data
  runner report `_fwd24h_k4` as the primary H1 set and resample clusters (after the current main run).
- Honesty clause for the paper: the label uses future realized variance; any method could not have known
  the event at the time; the label selects windows with large realized variance, which mechanically
  induces misses for every method — only *paired* differences are interpretable.
- Risk: real-data precision is probably below the simulated 0.77 (39% of real k = 4 events are driven by
  a single 5-minute bar); report the share of single-bar-driven events and run the sensitivity without them.
