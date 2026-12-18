# Early-Feedback Calibration for Neural Volatility Forecasts (COMS 6730 Course Project, Fall 2026)

Completed Fall 2026 graduate course project for COMS 6730 (Advanced Topics in Machine Learning, Iowa State University), advised by Prof. Hongyang Gao.

Project write-up and interactive schematic: [akshatvalse.com/research/online-calibration](https://akshatvalse.com/research/online-calibration)

## Summary of findings

When forecasting a cumulative non-negative quantity such as realized variance over a 6-hour or 24-hour horizon, standard online conformal calibrators wait until the horizon closes before updating. Because cumulative squared returns are non-negative, crossing the issued upper bound early makes a miss certain immediately, whereas coverage is only confirmed at horizon end.

This project built a model-agnostic calibration layer that credits certain early misses while accounting for pending forecasts:

- **Theory (`docs/proofs/lemma1.md`):** Crediting a miss the moment it becomes certain preserves the long-run coverage bound of delayed-feedback online calibration.
- **Simulation (90% target level, 5 seeds):** Against a matched twin without early information, early feedback removed **0.48 excess misses per upward volatility shift** at 6 hours (interval: -0.68 to -0.28) and **1.66 excess misses** at 24 hours (interval: -2.74 to -0.58), for roughly 3% wider bounds. At a 1-hour horizon, early feedback is impossible and the two methods are identical (0.00 difference).
- **Real data (Bitcoin and Ether, 2023 development year):** The early signal occurs frequently (98% of 6-hour misses were known before horizon end). Misses after upward shifts were no worse than the matched twin in every 24-hour cell, but **no effect passed the Holm multiple-test correction across 12 tests**, and overall quantile score changed by ~0.2% on average.
- **Scope limits:** The held-out 2024-2025 test split was never evaluated; with 18 event clusters in 2023, the 6-hour test was underpowered. The project reports this honestly as a null empirical result on real crypto data rather than claiming superiority over existing delayed-feedback calibrators.

## Repository layout

| Path | Description |
| --- | --- |
| `src/evf/` | Core package: early-feedback calibrators (`calibration.py`), volatility baselines (`bases.py`, `tcn.py`), data/feature/label pipeline (`data.py`, `features.py`, `labels.py`, `splits.py`), sealed-test guard (`sealed.py`), and simulation/real runners (`sim.py`, `sim_runner.py`, `real_runner.py`). |
| `scripts/` | Data download (`download_binance.py`), dataset builder (`build_dataset.py`), simulation study (`sim_study.py`), baseline fitting (`fit_bases.py`, `train_tcn.py`), calibrator sweeps (`run_calibrators.py`), and Lemma 1 numerical checks (`lemma1_numerical_check/`). |
| `configs/` | YAML configs for dataset builds, TCN models, simulation studies, and calibration grids. |
| `docs/` | Method specification (`method_spec.md`), evaluation protocol (`evaluation_protocol.md`), Lemma 1 proof draft (`proofs/lemma1.md`), data QA notes, and architectural decision records (`decisions/ADR-*.md`). |
| `tests/` | Full automated unit and leakage-audit test suite (runs cleanly with no external data download required). |

## Setup and tests

Requires Python 3.12.

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
```

To regenerate the Binance BTCUSDT/ETHUSDT dataset locally (data files are excluded from git):

```bash
python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --start 2019-12-01 --end 2025-12-31 --kind daily --out data/raw
python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --start 2019-12-01 --end 2025-12-31 --kind monthly --out data/raw
python scripts/build_dataset.py --config configs/base.yaml --raw data/raw --out data/processed --seed 0
```

## Licence

MIT License ([LICENSE](LICENSE)).
