# Numerical check of Lemma 1 (ported from the Phase 0 adversarial review, 2026-10-21)

Scripts written by the `math-checker` numerical lens of workflow `wf_ff8fdadc-c74`; they drive the real
`src/evf/calibration.py` over adversarial and random inputs, compute $B = \max|s_i|$ post hoc, and check
Lemma 1 (i)–(ii) (`docs/proofs/lemma1.md`) at every credit event, every issue event and the end.

- `harness.py` — DGPs, base bounds, one `run_config(cfg)` returning theta extremes, violation flags and
  the ratios actual/bound for (i) and (ii).
- `sweep.py full OUT.jsonl` — full factorial (6 DGP × base × alpha × seed cells, seeds 11–16; 12,960 runs).
- `sweep.py sample OUT.jsonl N` — N random configurations (`random.Random(2026)`; 6,000 used).
- `analyze.py OUT.jsonl` — violation counts and max ratios.
- `sharpness.py` — the construction that attains bound (i) to within 2.5e-7 for K in {2, 5, 23}.
- `corollary3.py` — K = 0 negative control over 288 settings (Corollary 3).

Recorded outcome (2026-10-21, git `7405a0a` tree + the ADR-003 fix): 18,960 runs, 0 violations of (i) or
(ii); max ratio (i) 0.9923 (random) / 1 − 2.5e-7 (constructed); max ratio (ii) 0.73. Run from anywhere:

    .venv/bin/python scripts/lemma1_numerical_check/sweep.py sample /tmp/lemma1_sample.jsonl 200
    .venv/bin/python scripts/lemma1_numerical_check/analyze.py /tmp/lemma1_sample.jsonl
    .venv/bin/python scripts/lemma1_numerical_check/sharpness.py
    .venv/bin/python scripts/lemma1_numerical_check/corollary3.py
