# ADR-001: Calibrate in score space (quantile tracking on the log scale), not in alpha space
- Date: 2026-10-21
- Status: **accepted 2026-10-21** at the Phase 0 gate (Akshat accepted the Phase 0 defaults; reversible by a superseding ADR)

## Context
`docs/method_spec.md` leaves open whether the calibrator state lives in **score space** — an additive
offset $\theta + c$ on the base log bound, updated by $\theta \leftarrow \theta + \eta(\mathrm{err} - \alpha)$
(online quantile tracking; the "P-control" update of the conformal-PID line of work, see
`docs/literature.md`) — or in **alpha space** — a nominal miss level $\alpha_t$ updated by
$\alpha_t \leftarrow \alpha_t + \gamma(\alpha - \mathrm{err})$ as in Gibbs–Candès ACI, with the bound
produced as the empirical $(1-\alpha_t)$-quantile of past scores. The long-run coverage guarantee
(Lemma 1, `docs/proofs/lemma1.md`) needs a bounded-score assumption in score space and no such
assumption in alpha space.

## Options considered
1. **Score space** (as implemented in `src/evf/calibration.py`).
   - Pro: the method's two mechanisms are additive in log-bound units, so early credits, the window
     correction, and the cap $C$ all have a direct, interpretable meaning (log-width); the issued bound is
     continuous in the state; the base forecaster only has to output one quantile per level; the
     calibration layer is model-agnostic exactly as the paper frames it.
   - Con: Lemma 1 needs $s_i = \log Y_i - b_i \in [-B, B]$. $B$ enters only the constant
     $2(B+C)/(\eta T)$, but it must be finite and should be reported.
2. **Alpha space** (Gibbs–Candès).
   - Pro: coverage guarantee with no bounded-score assumption (the level saturates at 0 and 1).
   - Con: needs a map $\alpha_t \mapsto$ bound. Either the base model must output a whole conditional
     quantile function (changes the TCN/HAR design and the "model-agnostic layer" story), or we use the
     empirical quantile of a window of past scores, which (a) adds a second window parameter and (b)
     makes the base model's own quantile level irrelevant — the method degenerates into "rolling
     empirical quantile with an ACI-tuned level". The correction $c$ would become an offset on
     $\alpha_t$ whose effect on width is nonlinear and data-dependent, so a cap $C_\alpha$ no longer bounds
     the log-width impact. Early-miss detection still works (it only needs the issued bound).
3. **Hybrid**: score space with scores clipped to $[-B, B]$ inside the update. Does not remove the
   assumption (clipping the score does not change whether the bound covered); rejected.

## Decision
Option 1, score space, for the main method and for the `delayed`, `when_known`, `resolved`, `naive`,
`gated`, `expected` variants. Specifically:
- The bounded-score assumption is made explicit in the paper and operationalised: the base model's log
  bound $b_i$ is clipped to a fixed sane range (set in Phase 3 from training data, e.g.
  $[\log 10^{-9}, \log 10]$ for 5-min cumulative variance of BTC/ETH), and $\log Y_i$ is finite whenever
  the horizon has at least one non-zero return. We report $\hat B = \max_i |s_i|$ on train and validation
  and quote Lemma 1's constant with that $\hat B$.
- AcMCP and the delayed-ACI baseline are run in whatever space their reference formulation uses, with
  identical information timing; "delayed-ACI" in our tables means *our* integrator with early feedback
  switched off (same code path), so that the early-feedback factor is isolated.
- An alpha-space variant (empirical-quantile map with window $W_q$) is optional Phase 6 robustness,
  not a main-table method.

## Consequences
- No change to the frozen protocol (nothing is frozen yet). `evaluation_protocol.md` gains one line:
  report $\hat B$ and the implied Lemma 1 constant for each horizon.
- Lemma 1 is quoted in the paper as a *no-permanent-miscalibration* result (Remark R3 of the proof),
  not as a finite-sample calibration guarantee.
- Phase 3 must implement the $b_i$ clipping and a unit test that the clip is never active on validation
  (if it is, $B$ is set by the clip and must be reported as such).
