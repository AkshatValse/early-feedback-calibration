"""Tests for src/evf/tcn.py and scripts/train_tcn.py (Phase 3, task 3.2).

All tests run on CPU with synthetic processed-schema frames; only the config tests read the repo's YAMLs and one
optional test (skipped when data/processed is absent) reads the real train/validation files (never the sealed
test set). Covered: shapes and monotone heads, causality / receptive field of the convolutions, the sequence
builder (alignment, drop causes, anti-leakage with perturbed future rows), pinball loss, early-stopping logic,
seed reproducibility of a forward pass and of a short fit, clipping, the base-prediction table contract,
B_hat / exceedance summaries, the checkpoint round trip and the script end to end (incl. the sealed guard).
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from evf import tcn as T
from evf.sealed import SealedDataError

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")
S0 = 10_000                      # first hourly slot of the synthetic data
SYMS = ("AAA", "BBB")
STEP_COLS = ("log_rv_1h", "ret_1h", "absret_1h", "logvol_1h")
STATIC_COLS = ("rv_6h", "rv_24h", "rv_7d", "har_d", "har_w", "har_m")


def small_cfg(**kw) -> T.TCNConfig:
    base = {"horizons": (12, 72), "levels": (0.90, 0.95), "lookback_bars": 12 * 24, "channels": (4, 4),
            "dilations": (1, 3), "kernel_size": 3, "dropout": 0.1, "head_hidden": 8, "input_clip": None,
            "batch_size": 64, "eval_batch_size": 128, "max_epochs": 3, "patience": 5}
    base.update(kw)
    return T.TCNConfig(**base)


def make_frames(n_train: int = 500, n_val: int = 200, purge: int = 24, seed: int = 0, holes: bool = True):
    """Synthetic train/val frames in the processed schema (two symbols, hourly origins, planted gaps).

    Origin slot s has bar_id = 12 s - 1. Train covers slots S0..S0+n_train-1 minus the last ``purge`` slots
    (the boundary purge), validation the next ``n_val`` slots. With ``holes`` one row is removed and one row has a
    NaN step feature in the train period of every symbol.
    """
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2020-01-01", tz="UTC")
    parts = []
    for si, sym in enumerate(SYMS):
        slots = np.arange(S0, S0 + n_train + n_val)
        n = len(slots)
        lat = np.zeros(n)
        for i in range(1, n):
            lat[i] = 0.95 * lat[i - 1] + 0.3 * rng.normal()
        ret = np.exp(0.5 * (lat - 6.0)) * rng.normal(size=n)
        df = pd.DataFrame({
            "symbol": sym, "bar_id": 12 * slots - 1,
            "close_time": t0 + pd.to_timedelta(slots, unit="h") - pd.Timedelta(milliseconds=1),
            "log_rv_1h": lat - 6.0 + 0.2 * rng.normal(size=n),
            "ret_1h": ret, "absret_1h": np.abs(ret), "logvol_1h": 5.0 + 0.3 * lat + 0.1 * rng.normal(size=n),
            "hour_of_day": slots % 24, "day_of_week": (slots // 24) % 7,
        })
        for c, k in zip(STATIC_COLS, (6, 24, 168, 24, 120, 528)):
            df[c] = np.exp(lat - 6.0 + 0.1 * rng.normal(size=n)) * k / 12.0
        for h in (12, 72, 288):
            df[f"log_y_{h}"] = math.log(h) + lat - 6.0 + 0.3 * rng.normal(size=n)
            df[f"void_{h}"] = False
        df["split"] = np.where(slots < S0 + n_train, "train", "val")
        keep = ~((slots >= S0 + n_train - purge) & (slots < S0 + n_train))
        df = df[keep]
        if holes:
            slot_col = (df["bar_id"] + 1) // 12
            df = df[slot_col != S0 + 100 + 7 * si]                   # an absent row
            df.loc[slot_col == S0 + 300 + 11 * si, "ret_1h"] = np.nan  # a non-finite step
        df.loc[df.index[40], "void_72"] = True                         # a void label (kept, masked in the loss)
        df.loc[df.index[40], "log_y_72"] = np.nan
        parts.append(df)
    full = pd.concat(parts, ignore_index=True).sort_values(["symbol", "bar_id"]).reset_index(drop=True)
    return (full[full["split"] == "train"].reset_index(drop=True), full[full["split"] == "val"].reset_index(drop=True))


def make_scaler(train: pd.DataFrame, cols=STEP_COLS) -> dict:
    return {"mean": {c: float(train[c].mean()) for c in cols}, "std": {c: float(train[c].std(ddof=0)) for c in cols},
            "fitted_on": "train"}


@pytest.fixture(scope="module")
def frames():
    return make_frames()


@pytest.fixture(scope="module")
def data(frames):
    train, val = frames
    return T.build_tcn_data(train, val, make_scaler(train), small_cfg())


# ------------------------------------------------------------------------------------------ config
def test_repo_config_parses_and_matches_spec():
    m = yaml.safe_load((ROOT / "configs" / "model_tcn.yaml").read_text())
    b = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    cfg = T.TCNConfig.from_mappings(m, b)
    assert cfg.horizons == (12, 72, 288) and cfg.levels == (0.90, 0.95)
    assert cfg.seq_len == 168 and cfg.channels == (32, 32, 32, 32) and cfg.kernel_size == 3 and cfg.dropout == 0.1
    assert (cfg.lr, cfg.weight_decay, cfg.batch_size, cfg.max_epochs, cfg.patience) == (1e-3, 1e-4, 256, 50, 5)
    assert m["seeds"] == [0, 1, 2]
    assert T.receptive_field(cfg.kernel_size, cfg.dilations) <= cfg.seq_len     # the whole receptive field is real data
    assert T.receptive_field(cfg.kernel_size, cfg.dilations) >= cfg.seq_len - 10


def test_config_validation():
    with pytest.raises(ValueError):
        small_cfg(dilations=(1,))                     # one dilation per channel block
    with pytest.raises(ValueError):
        small_cfg(levels=(0.95, 0.90))                # strictly increasing levels
    with pytest.raises(ValueError):
        small_cfg(lookback_bars=100)                  # not a multiple of the stride
    with pytest.raises(ValueError):
        T.TCNConfig.from_mappings({"monotone_quantiles": False}, {"horizons_bars": [12]})
    with pytest.raises(ValueError):
        T.TCNConfig.from_mappings({"optimizer": {"name": "sgd"}}, {"horizons_bars": [12]})


# -------------------------------------------------------------------------- shapes / monotone heads
def test_forward_shapes_and_monotone_heads():
    cfg = small_cfg(levels=(0.5, 0.9, 0.95, 0.99))
    gen = torch.Generator().manual_seed(0)
    model = T.QuantileTCN(4, 12, cfg)
    T.init_weights(model, gen)
    x = torch.randn(7, 4, cfg.seq_len, generator=gen)
    s = torch.randn(7, 12, generator=gen)
    q = model(x, s)
    assert q.shape == (7, 2, 4)
    assert bool((q[..., 1:] > q[..., :-1]).all())                       # strictly ascending in the level axis
    # adversarial read-out bias: softplus(gap) underflows float32 next to |b| ~ 30, so the order is weak (>=), never reversed
    with torch.no_grad():
        model.out.bias.fill_(-30.0)
    q2 = model(x, s)
    assert bool((q2[..., 1:] >= q2[..., :-1]).all())
    # a single level has no gap
    one = T.QuantileTCN(4, 12, small_cfg(levels=(0.9,)))
    assert one(x, s).shape == (7, 2, 1)


def test_causal_conv_and_receptive_field():
    conv = T.CausalConv1d(3, 5, 3, dilation=4)
    x = torch.randn(2, 3, 40)
    y = conv(x)
    assert y.shape == (2, 5, 40)
    x2 = x.clone()
    x2[:, :, 25:] += 10.0                                              # perturb the future of step 24
    assert torch.equal(conv(x2)[:, :, :25], y[:, :, :25])              # outputs at t <= 24 unchanged
    # receptive field of the full model: input steps older than RF - 1 do not reach the last output
    cfg = small_cfg()
    rf = T.receptive_field(cfg.kernel_size, cfg.dilations)
    assert rf == 1 + 2 * 2 * (1 + 3)
    gen = torch.Generator().manual_seed(1)
    model = T.QuantileTCN(4, 12, cfg)
    T.init_weights(model, gen)
    model.eval()
    xs = torch.randn(3, 4, cfg.seq_len, generator=gen)
    s = torch.randn(3, 12, generator=gen)
    base = model(xs, s)
    far = xs.clone()
    far[:, :, : cfg.seq_len - rf] += 50.0                              # strictly older than the receptive field
    assert torch.allclose(model(far, s), base, atol=1e-5)
    near = xs.clone()
    near[:, :, cfg.seq_len - rf] += 50.0                               # the oldest step inside the receptive field
    assert not torch.allclose(model(near, s), base, atol=1e-5)


# ----------------------------------------------------------------------------------- pinball loss
def test_pinball_matches_numpy_and_mask():
    rng = np.random.default_rng(0)
    q = np.sort(rng.normal(size=(9, 2, 2)), axis=-1).astype(np.float32)
    y = rng.normal(size=(9, 2)).astype(np.float32)
    mask = rng.random((9, 2)) > 0.3
    levels = np.array([0.9, 0.95], dtype=np.float32)
    sums, counts = T.pinball_sums(torch.tensor(q), torch.tensor(y), torch.tensor(mask), torch.tensor(levels))
    ref = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            d = y[:, i] - q[:, i, j]
            loss = np.where(d >= 0, levels[j] * d, (levels[j] - 1) * d)
            ref[i, j] = loss[mask[:, i]].sum()
    assert np.allclose(sums.numpy(), ref, atol=1e-5)
    assert np.array_equal(counts.numpy(), mask.sum(0))
    obj = T.pinball_objective(sums, counts).item()
    assert obj == pytest.approx(float((ref / np.maximum(mask.sum(0), 1)[:, None]).sum()), rel=1e-5)
    # hand-computed: y=1, q=0, tau=0.9 -> 0.9 ; y=-1, q=0 -> 0.1 ; masked row ignored
    s2, c2 = T.pinball_sums(torch.zeros(3, 1, 1), torch.tensor([[1.0], [-1.0], [7.0]]),
                            torch.tensor([[True], [True], [False]]), torch.tensor([0.9]))
    assert s2.item() == pytest.approx(1.0) and c2.item() == 2.0
    # a head with no usable rows contributes zero, not NaN
    s3, c3 = T.pinball_sums(torch.zeros(2, 1, 1), torch.zeros(2, 1), torch.zeros(2, 1, dtype=torch.bool),
                            torch.tensor([0.9]))
    assert T.pinball_objective(s3, c3).item() == 0.0


# ---------------------------------------------------------------------------------- early stopping
def test_early_stopper_logic():
    es = T.EarlyStopper(patience=3)
    out = [es.update(v) for v in [1.0, 0.9, 0.95, 0.92, 0.91]]
    assert [o[0] for o in out] == [True, True, False, False, False]            # improvements only at epochs 0 and 1
    assert [o[1] for o in out] == [False, False, False, False, True]           # stop at the 3rd consecutive non-improvement
    assert es.best == 0.9 and es.best_epoch == 1 and es.bad_epochs == 3
    es = T.EarlyStopper(patience=3)
    flags = [es.update(v) for v in [1.0, 0.9, 0.95, 0.92, 0.5]]                 # an improvement resets the counter
    assert flags[-1] == (True, False) and es.best == 0.5 and es.best_epoch == 4 and es.bad_epochs == 0
    es = T.EarlyStopper(patience=2, min_delta=0.1)
    assert es.update(1.0)[0] and not es.update(0.95)[0] and es.update(0.8)[0]    # a gain below min_delta is not progress
    es = T.EarlyStopper(patience=2)
    assert es.update(float("nan")) == (False, False) and es.update(float("nan")) == (False, True)
    assert math.isinf(es.best)


# --------------------------------------------------------------------------- sequence builder
def _id_frame(slots, sym="AAA", value_of=lambda s: float(s)):
    slots = np.asarray(slots, dtype=np.int64)
    return pd.DataFrame({"symbol": sym, "bar_id": 12 * slots - 1, "f": [value_of(s) for s in slots]})


def test_hourly_grid_alignment_and_gather():
    slots_a = np.arange(S0, S0 + 60)
    fa, fb = _id_frame(slots_a, "AAA"), _id_frame(slots_a, "BBB", lambda s: -float(s))
    grid = T.build_hourly_grid(pd.concat([fa, fb]), ["f"], ("AAA", "BBB"), 12)
    assert grid.g0 == S0 and grid.values.shape == (2, 60, 1) and grid.present.all()
    L = 10
    sym, g = np.array([0, 1, 0]), np.array([30, 45, 59])
    seq = T.gather_sequences(grid.values, sym, g, L)
    assert seq.shape == (3, L, 1)
    for n, (s, gi) in enumerate(zip(sym, g)):
        sign = 1.0 if s == 0 else -1.0
        expect = sign * (S0 + gi - np.arange(L - 1, -1, -1))        # oldest first, origin last, same symbol
        assert np.array_equal(seq[n, :, 0], expect)
    with pytest.raises(ValueError):
        T.build_hourly_grid(pd.concat([fa, fa]), ["f"], ("AAA",), 12)      # duplicate (symbol, bar_id)
    bad = fa.copy()
    bad["bar_id"] += 1
    with pytest.raises(ValueError):
        T.build_hourly_grid(bad, ["f"], ("AAA",), 12)                       # not an hourly origin


def test_sequence_status_causes():
    slots = np.arange(S0, S0 + 100)
    f = _id_frame(slots)
    f = f[(f["bar_id"] + 1) // 12 != S0 + 50]                              # absent row at slot S0+50
    f.loc[(f["bar_id"] + 1) // 12 == S0 + 70, "f"] = np.nan                # non-finite step at slot S0+70
    grid = T.build_hourly_grid(f, ["f"], ("AAA",), 12)
    L = 8
    g = np.arange(0, 100)
    g = g[(grid.present[0, g])]
    st = T.sequence_status(grid, np.zeros(len(g), dtype=np.int64), g, L)
    by = dict(zip(g, st))
    assert by[3] == T.SEQ_BEFORE_START and by[6] == T.SEQ_BEFORE_START      # < L steps of history
    assert by[7] == T.SEQ_OK                                                # exactly L steps, all present
    assert 50 not in by                                                     # the absent row is not an origin at all
    assert all(by[k] == T.SEQ_ABSENT for k in range(51, 58))                # windows containing the hole (50..57)
    assert by[58] == T.SEQ_OK and by[49] == T.SEQ_OK
    assert all(by[k] == T.SEQ_NAN_STEP for k in range(70, 78))
    assert by[78] == T.SEQ_OK


def _row_view(data: T.TCNData, rows: T.RowSet, bar_id: int, symbol: str):
    i = int(np.flatnonzero((rows.meta["bar_id"].to_numpy() == bar_id) & (rows.meta["symbol"].to_numpy() == symbol))[0])
    L = data.cfg.seq_len
    seq = T.gather_sequences(data.grid.values, rows.sym[i:i + 1], rows.g[i:i + 1], L)[0]
    return rows.seq_status[i], seq, rows.static[i].copy()


def _perturb_after(df: pd.DataFrame, bar_id: int, columns, value) -> pd.DataFrame:
    out = df.copy()
    late = out["bar_id"] > bar_id
    for c in columns:
        out.loc[late, c] = value
    return out


def test_sequence_builder_uses_only_rows_at_or_before_origin(frames):
    """Anti-leakage: garbage in every row strictly after the origin (both symbols) changes nothing the model sees."""
    train, val = frames
    cfg = small_cfg()
    scaler = make_scaler(train)
    ref = T.build_tcn_data(train, val, scaler, cfg)
    garbage_cols = [*STEP_COLS, *STATIC_COLS, "log_y_12", "log_y_72", "log_y_288"]

    # (a) validation-period origin: perturb all later validation rows
    k_bar = int(val[val["symbol"] == "AAA"]["bar_id"].iloc[120])
    for value in (1e6, np.nan, -1e6):
        pert = T.build_tcn_data(train, _perturb_after(val, k_bar, garbage_cols, value), scaler, cfg)
        for sym in SYMS:
            a, b = _row_view(ref, ref.val, k_bar, sym), _row_view(pert, pert.val, k_bar, sym)
            assert a[0] == b[0] == T.SEQ_OK
            assert np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    # sensitivity check: perturbing a row 5 steps BEFORE the origin does change the sequence
    past = val.copy()
    past.loc[(past["bar_id"] == k_bar - 12 * 5) & (past["symbol"] == "AAA"), "log_rv_1h"] = 123.0
    p = T.build_tcn_data(train, past, scaler, cfg)
    assert not np.array_equal(_row_view(ref, ref.val, k_bar, "AAA")[1], _row_view(p, p.val, k_bar, "AAA")[1])
    assert np.array_equal(_row_view(ref, ref.val, k_bar, "BBB")[1], _row_view(p, p.val, k_bar, "BBB")[1])  # other symbol

    # (b) train-period origin: perturb every later row of both splits (the train-only scalers are fixed
    # constants here, so only the sequence and the status are compared)
    k_bar = int(train[train["symbol"] == "BBB"]["bar_id"].iloc[250])
    t2 = _perturb_after(train, k_bar, garbage_cols, 1e6)
    v2 = _perturb_after(val, k_bar, garbage_cols, np.nan)
    pert = T.build_tcn_data(t2, v2, scaler, cfg)
    a, b = _row_view(ref, ref.train, k_bar, "BBB"), _row_view(pert, pert.train, k_bar, "BBB")
    assert a[0] == b[0] == T.SEQ_OK and np.array_equal(a[1], b[1])


def test_grid_level_future_independence():
    """The pure grid functions: wrecking all rows after slot g leaves status and window of g identical."""
    rng = np.random.default_rng(3)
    slots = np.arange(S0, S0 + 200)
    f = pd.DataFrame({"symbol": "AAA", "bar_id": 12 * slots - 1, "a": rng.normal(size=200), "b": rng.normal(size=200)})
    f = f[(f["bar_id"] + 1) // 12 != S0 + 90]
    L, k = 24, S0 + 150
    g0 = T.build_hourly_grid(f, ["a", "b"], ("AAA",), 12)
    f2 = f.copy()
    f2.loc[(f2["bar_id"] + 1) // 12 > k, ["a", "b"]] = np.nan
    g1 = T.build_hourly_grid(f2, ["a", "b"], ("AAA",), 12)
    gi = np.array([k - S0])
    s = np.zeros(1, dtype=np.int64)
    assert T.sequence_status(g0, s, gi, L)[0] == T.sequence_status(g1, s, gi, L)[0] == T.SEQ_OK
    assert np.array_equal(T.gather_sequences(g0.values, s, gi, L), T.gather_sequences(g1.values, s, gi, L))


def test_device_batch_matches_numpy_gather(data):
    rows = data.train
    idx_np = np.flatnonzero(rows.ok)[::37][:20]
    dr = T.DeviceRows.build(data, rows, CPU)
    x, st, y, m = T.make_batch(dr, torch.as_tensor(idx_np))
    ref = T.gather_sequences(data.grid.values, rows.sym[idx_np], rows.g[idx_np], data.cfg.seq_len)
    assert x.shape == (len(idx_np), len(data.cfg.step_features), data.cfg.seq_len)
    assert np.allclose(x.numpy().transpose(0, 2, 1), ref.astype(np.float32), atol=1e-6)
    assert np.allclose(st.numpy(), rows.static[idx_np]) and y.shape == m.shape == (len(idx_np), 2)


def test_data_assembly_counts_and_scaling(frames, data):
    train, val = frames
    rep = T.data_report(data)
    # every counted row of the train frame is accounted for, and the dropped sequences are explained by a cause
    for split, frame in (("train", train), ("val", val)):
        for sym in SYMS:
            r = rep[split][sym]
            assert r["n_rows"] == int((frame["symbol"] == sym).sum())
            assert r["n_sequence_dropped"] == sum(r["sequence_dropped_by_cause"].values())
    first = rep["train"]["AAA"]["sequence_dropped_by_cause"]
    assert first["history_before_first_row"] == data.cfg.seq_len - 1
    assert first["absent_row_in_history"] > 0 and first["nonfinite_step_in_history"] > 0
    # validation origins right after the purged train tail lose their history (the purge hole), not more
    assert rep["val"]["AAA"]["sequence_dropped_by_cause"]["absent_row_in_history"] > 0
    # standardised step features in the grid use the scaler.json statistics
    sc = make_scaler(train)
    col = list(data.cfg.step_features).index("logvol_1h")
    row = train.iloc[200]
    z = (row["logvol_1h"] - sc["mean"]["logvol_1h"]) / sc["std"]["logvol_1h"]
    s = data.symbols.index(row["symbol"])
    slot = (int(row["bar_id"]) + 1) // 12 - data.grid.g0
    assert data.grid.values[s, slot, col] == pytest.approx(z)
    # static vector: 6 log features, hour/dow sin-cos, one-hot symbol; log-features standardised on train rows
    assert data.static_names[:6] == [f"log_{c}" for c in STATIC_COLS] and len(data.static_names) == 12
    tr_ok = data.train.static_ok
    assert np.allclose(data.train.static[tr_ok][:, :6].mean(0), 0.0, atol=1e-4)
    assert np.allclose(data.train.static[tr_ok][:, :6].std(0), 1.0, atol=1e-3)


def test_input_clip_counts():
    train, val = make_frames(holes=False)
    train.loc[train.index[300], "absret_1h"] = 1e3                          # an extreme step value
    cfg = small_cfg(input_clip=5.0)
    d = T.build_tcn_data(train, val, make_scaler(train), cfg)
    assert d.train.n_clipped_inputs >= 1
    assert np.nanmax(np.abs(d.grid.values)) <= 5.0 + 1e-12


# ---------------------------------------------------------------------------------- reproducibility
def _build(seed: int, cfg: T.TCNConfig) -> T.QuantileTCN:
    m = T.QuantileTCN(4, 12, cfg)
    T.init_weights(m, torch.Generator().manual_seed(seed))
    return m


def test_forward_pass_seed_reproducible_cpu_and_global_rng_free():
    cfg = small_cfg()
    gen = torch.Generator().manual_seed(99)
    x, s = torch.randn(5, 4, cfg.seq_len, generator=gen), torch.randn(5, 12, generator=gen)
    torch.manual_seed(111)
    a = _build(0, cfg)
    torch.manual_seed(222)                          # different global RNG state must not matter
    b = _build(0, cfg)
    c = _build(1, cfg)
    a.eval(), b.eval(), c.eval()
    assert torch.equal(a(x, s), b(x, s))            # bit-identical on CPU
    assert not torch.allclose(a(x, s), c(x, s))     # a different seed gives a different network
    # dropout in train mode is a function of the explicit generator only
    a.train(), b.train()
    T.attach_dropout_generator(a, torch.Generator().manual_seed(5))
    T.attach_dropout_generator(b, torch.Generator().manual_seed(5))
    torch.manual_seed(333)
    ya = a(x, s)
    torch.manual_seed(444)
    yb = b(x, s)
    assert torch.equal(ya, yb)
    T.attach_dropout_generator(b, torch.Generator().manual_seed(6))
    assert not torch.equal(ya, b(x, s))


def test_fit_end_to_end_reproducible_and_restores_best(data):
    cfg = data.cfg
    r1 = T.fit_tcn(data, data.train, data.val, cfg, seed=0, device=CPU)
    r2 = T.fit_tcn(data, data.train, data.val, cfg, seed=0, device=CPU)
    r3 = T.fit_tcn(data, data.train, data.val, cfg, seed=1, device=CPU)
    c1, c2, c3 = (pd.DataFrame(r.curve) for r in (r1, r2, r3))
    assert len(c1) == r1.epochs_run <= cfg.max_epochs
    assert np.allclose(c1["val_pinball"], c2["val_pinball"], atol=1e-6, rtol=0)           # same seed, same curve
    assert not np.allclose(c1["val_pinball"], c3["val_pinball"], atol=1e-6, rtol=0)       # other seed differs
    assert c1["best"].sum() >= 1 and r1.best_epoch == int(c1["val_pinball"].idxmin())
    assert r1.best_val_pinball == pytest.approx(float(c1["val_pinball"].min()))
    # the returned model carries the best epoch's weights: re-evaluating reproduces best_val_pinball
    dr = T.DeviceRows.build(data, data.val, CPU)
    idx = torch.as_tensor(np.flatnonzero(data.val.trainable))
    val, _ = T._evaluate(r1.model, dr, idx, cfg.eval_batch_size, torch.tensor(cfg.levels, dtype=torch.float32))
    assert val == pytest.approx(r1.best_val_pinball, rel=1e-5)
    assert not r1.model.training
    assert c1["train_pinball"].iloc[-1] < c1["train_pinball"].iloc[0] + 1e-9 or r1.epochs_run == 1
    # predictions: finite exactly on scorable rows, ascending in level, identical for the same seed
    b1 = T.predict_log_bounds(r1.model, data, data.val, CPU)
    b2 = T.predict_log_bounds(r2.model, data, data.val, CPU)
    ok = data.val.ok
    assert np.isfinite(b1[ok]).all() and np.isnan(b1[~ok]).all() and (~ok).any()
    assert np.allclose(b1[ok], b2[ok], atol=1e-5)
    assert (b1[ok][..., 1] > b1[ok][..., 0]).all()


def test_fit_stops_early_with_patience_one(data):
    cfg = small_cfg(max_epochs=40, patience=1, lr=0.5)       # an absurd lr makes validation worsen quickly
    d = T.build_tcn_data(*make_frames(), make_scaler(make_frames()[0]), cfg)
    r = T.fit_tcn(d, d.train, d.val, cfg, seed=0, device=CPU)
    assert r.stopped_early and r.epochs_run < 40
    assert r.epochs_run == r.best_epoch + 2                  # patience 1: one non-improving epoch, then stop


def test_subsample_rows_is_seeded_and_scorable(data):
    a = T.subsample_rows(data.train, 100, np.random.default_rng([0, 2]))
    b = T.subsample_rows(data.train, 100, np.random.default_rng([0, 2]))
    c = T.subsample_rows(data.train, 100, np.random.default_rng([1, 2]))
    assert len(a) == 100 and a.trainable.all()
    assert a.meta.equals(b.meta) and not a.meta.equals(c.meta)
    assert T.subsample_rows(data.train, None, np.random.default_rng(0)) is data.train


# ------------------------------------------------------------------------------ clip / contract
def test_clip_bounds_and_apply_clip(frames):
    train, _ = frames
    cb = T.clip_bounds(train, (12, 72), 1e-4, 1 - 1e-4, 1.0)
    for h in (12, 72):
        y = train[f"log_y_{h}"].to_numpy()
        y = y[np.isfinite(y) & ~train[f"void_{h}"].to_numpy()]
        lo, hi = np.quantile(y, [1e-4, 1 - 1e-4])
        assert cb[h] == (pytest.approx(lo - 1.0), pytest.approx(hi + 1.0))
    b = np.array([[[0.0, 5.0], [np.nan, 100.0]], [[-100.0, 1.0], [2.0, 3.0]]])        # [N=2, nH=2, nL=2]
    bounds = {12: (-1.0, 4.0), 72: (-2.0, 50.0)}
    out, active = T.apply_clip(b, bounds, (12, 72))
    assert out[0, 0, 1] == 4.0 and out[1, 0, 0] == -1.0 and out[0, 1, 1] == 50.0
    assert np.isnan(out[0, 1, 0]) and not active[0, 1, 0]                             # NaN passes through
    assert active.sum() == 3 and not active[0, 0, 0] and not active[1, 1].any()
    assert b[0, 0, 1] == 5.0                                                           # input untouched


def test_clip_never_changes_in_range_values():
    b = np.random.default_rng(0).uniform(-3, 3, size=(50, 2, 2))
    out, active = T.apply_clip(b, {12: (-4.0, 4.0), 72: (-4.0, 4.0)}, (12, 72))
    assert np.array_equal(out, b) and not active.any()


def test_predictions_table_contract(data):
    fit = T.fit_tcn(data, data.train, data.val, data.cfg, seed=2, device=CPU)
    rows = T.RowSet(pd.concat([data.train.meta, data.val.meta], ignore_index=True),
                    *[np.concatenate([getattr(data.train, f), getattr(data.val, f)])
                      for f in ("sym", "g", "static", "static_ok", "seq_status", "y", "label_ok")])
    b_raw = T.predict_log_bounds(fit.model, data, rows, CPU)
    b, _ = T.apply_clip(b_raw, data.clip_bounds, data.cfg.horizons)
    tab = T.predictions_table(rows.meta, b, data.cfg.horizons, data.cfg.levels, "tcn", 2)
    assert list(tab.columns) == ["symbol", "bar_id", "close_time", "horizon", "level", "model", "seed", "b", "split"]
    assert len(tab) == len(rows) * 2 * 2                                  # every origin x horizon x level
    assert tab["bar_id"].dtype == np.int64 and tab["horizon"].dtype == np.int64 and tab["seed"].dtype == np.int64
    assert tab["b"].dtype == np.float64 and tab["level"].dtype == np.float64
    assert set(tab["model"]) == {"tcn"} and set(tab["seed"]) == {2} and set(tab["split"]) == {"train", "val"}
    assert set(tab["horizon"]) == {12, 72} and set(tab["level"]) == {0.90, 0.95}
    assert str(tab["close_time"].dtype).startswith("datetime64") and tab["close_time"].dt.tz is not None
    # exactly the origins of the processed files, no extras, none missing
    assert set(zip(tab["symbol"], tab["bar_id"])) == set(zip(rows.meta["symbol"], rows.meta["bar_id"]))
    # b is NaN exactly where the origin is not scorable; finite b respects the clip and the level ordering
    ok_keys = set(zip(rows.meta["symbol"][rows.ok], rows.meta["bar_id"][rows.ok]))
    is_ok = np.array([k in ok_keys for k in zip(tab["symbol"], tab["bar_id"])])
    assert np.isfinite(tab["b"].to_numpy()[is_ok]).all() and np.isnan(tab["b"].to_numpy()[~is_ok]).all()
    piv = tab[is_ok].pivot_table(index=["symbol", "horizon", "bar_id"], columns="level", values="b")
    assert (piv[0.95] > piv[0.90]).all()
    for h, (lo, hi) in data.clip_bounds.items():
        bb = tab.loc[(tab["horizon"] == h) & is_ok, "b"]
        assert bb.min() >= lo - 1e-9 and bb.max() <= hi + 1e-9
    assert tab.groupby(["symbol", "horizon", "level"])["bar_id"].apply(lambda s: s.is_monotonic_increasing).all()


def test_summarize_base_hand_example():
    meta = pd.DataFrame({"symbol": ["AAA"] * 4 + ["BBB"] * 2, "split": ["val"] * 4 + ["val", "train"]})
    b = np.full((6, 1, 1), np.nan)
    b[:, 0, 0] = [1.0, 2.0, 3.0, np.nan, 0.0, 5.0]
    y = np.array([[0.0], [4.0], [3.5], [1.0], [-1.0], [9.0]])
    lab = np.array([[True], [True], [True], [True], [True], [False]])
    active = np.zeros((6, 1, 1), dtype=bool)
    active[1, 0, 0] = True
    rows = T.summarize_base(meta, b, active, y, lab, (12,), (0.9,))
    r = next(x for x in rows if x["split"] == "val" and x["symbol"] == "ALL")
    # scored rows: (1,0), (2,4), (3,3.5), (0,-1)  ->  |y-b| = 1, 2, 0.5, 1 ; y > b: no, yes, yes, no
    assert r["n_scored"] == 4 and r["b_hat"] == pytest.approx(2.0) and r["exceedance"] == pytest.approx(0.5)
    assert r["n_b_nan_with_label"] == 1 and r["n_clip_active"] == 1
    rb = next(x for x in rows if x["split"] == "val" and x["symbol"] == "BBB")
    assert rb["n_scored"] == 1 and rb["exceedance"] == 0.0
    rt = next(x for x in rows if x["split"] == "train" and x["symbol"] == "ALL")
    assert rt["n_scored"] == 0 and rt["b_hat"] is None and rt["exceedance"] is None     # label not usable


def test_checkpoint_round_trip(tmp_path, data):
    fit = T.fit_tcn(data, data.train, data.val, data.cfg, seed=0, device=CPU)
    path = tmp_path / "m.pt"
    T.save_checkpoint(path, fit, data, seed=0, extra={"git_sha": "abc"})
    model, payload = T.load_checkpoint(path)
    assert payload["seed"] == 0 and payload["symbols"] == list(data.symbols) and payload["extra"]["git_sha"] == "abc"
    assert model.cfg == data.cfg
    b1 = T.predict_log_bounds(fit.model, data, data.val, CPU)
    b2 = T.predict_log_bounds(model, data, data.val, CPU)
    assert np.allclose(b1[data.val.ok], b2[data.val.ok], atol=1e-6)


# --------------------------------------------------------------------------- inputs and the seal
def _write_processed(root: Path, train: pd.DataFrame, val: pd.DataFrame) -> Path:
    d = root / "processed"
    d.mkdir(parents=True)
    train.to_parquet(d / "train.parquet", index=False)
    val.to_parquet(d / "val.parquet", index=False)
    (d / "scaler.json").write_text(json.dumps(make_scaler(train)))
    return d


def test_load_inputs_refuses_sealed_paths_and_rows(tmp_path, frames):
    train, val = frames
    base_cfg = {"splits": {"test": ["2024-01-01", "2025-12-31"]}}
    d = _write_processed(tmp_path, train, val)
    t, v, sc = T.load_inputs(d, base_cfg)
    assert len(t) == len(train) and len(v) == len(val) and sc["fitted_on"] == "train"
    with pytest.raises(PermissionError):                       # the sealed directory itself
        T.load_inputs(tmp_path / "processed" / "test", base_cfg)
    late = val.copy()
    late["close_time"] = pd.Timestamp("2024-02-01", tz="UTC") + pd.to_timedelta(np.arange(len(late)), unit="h")
    d2 = _write_processed(tmp_path / "b", train, late)
    with pytest.raises(SealedDataError):                       # rows reaching the sealed period
        T.load_inputs(d2, base_cfg)
    mixed = val.copy()
    mixed["split"] = "train"
    d3 = _write_processed(tmp_path / "c", train, mixed)
    with pytest.raises(ValueError):                            # a split file must hold its own split only
        T.load_inputs(d3, base_cfg)


def test_labels_outside_clip_diagnostic(data):
    wide = {12: (-100.0, 100.0), 72: (-100.0, 100.0)}
    narrow = {12: (-100.0, 100.0), 72: (-1.0, 0.0)}
    rep = T.labels_outside_clip(data.val, wide, data.cfg.horizons)
    assert all(r["n_below_lo"] == 0 and r["n_above_hi"] == 0 for r in rep.values())
    rep = T.labels_outside_clip(data.val, narrow, data.cfg.horizons)
    n72 = int(data.val.label_ok[:, 1].sum())
    assert rep["72"]["n_labels"] == n72 and rep["72"]["n_below_lo"] + rep["72"]["n_above_hi"] > 0
    assert rep["12"]["n_below_lo"] == 0


# ------------------------------------------------------------------------------------------ script
def _load_script():
    spec = importlib.util.spec_from_file_location("train_tcn_script", ROOT / "scripts" / "train_tcn.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_tcn_script"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_script_end_to_end_synthetic(tmp_path, frames):
    train, val = frames
    d = _write_processed(tmp_path, train, val)
    cfg = {"lookback_bars": 288, "channels": [4, 4], "dilations": [1, 3], "kernel_size": 3, "dropout": 0.1,
           "head_hidden": 8, "quantiles": [0.9, 0.95], "batch_size": 64, "max_epochs": 3,
           "early_stopping": {"metric": "val_pinball", "patience": 5},
           "quick": {"epochs": 2, "max_train_rows": 150, "max_val_rows": 60, "channels": [4], "dilations": [1]}}
    cfg_path = tmp_path / "model.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump({"horizons_bars": [12, 72], "splits": {"test": ["2024-01-01", "2025-12-31"]}}))
    script = _load_script()
    out = tmp_path / "results"
    common = ["--config", str(cfg_path), "--base-config", str(base_path), "--data", str(d), "--out", str(out),
              "--device", "cpu", "--threads", "1"]
    assert script.main([*common, "--seed", "0"]) == 0
    assert script.main([*common, "--seed", "1", "--quick"]) == 0
    runs = sorted(p.name for p in out.iterdir())
    assert len(runs) == 2 and sum(r.endswith("_quick") for r in runs) == 1
    full = out / next(r for r in runs if not r.endswith("_quick"))
    quick = out / next(r for r in runs if r.endswith("_quick"))
    assert {p.name for p in full.iterdir()} == {"base_predictions.parquet", "tcn_seed0.pt", "training_curve.csv",
                                                "train.log", "meta.json"}
    meta = json.loads((full / "meta.json").read_text())
    for key in ("git_sha", "config", "seed", "versions", "device", "wall_seconds", "data", "data_report", "clip",
                "base_summary", "timing", "training", "model_info", "status"):
        assert key in meta, key
    assert meta["status"] == "ok" and meta["seed"] == 0 and meta["device"]["used"] == "cpu"
    assert set(meta["clip"]["bounds"]) == {"12", "72"} and "n_active_val_total" in meta["clip"]
    assert {(r["horizon"], r["level"], r["split"]) for r in meta["base_summary"]} == \
        {(h, q, s) for h in (12, 72) for q in (0.9, 0.95) for s in ("train", "val")}
    for r in meta["base_summary"]:
        assert r["b_hat"] is None or r["b_hat"] >= 0.0
        assert r["exceedance"] is None or 0.0 <= r["exceedance"] <= 1.0
    tab = pd.read_parquet(full / "base_predictions.parquet")
    assert len(tab) == (len(train) + len(val)) * 4 and set(tab["split"]) == {"train", "val"}
    curve = pd.read_csv(full / "training_curve.csv")
    assert {"epoch", "train_pinball", "val_pinball", "train_seconds"} <= set(curve.columns)
    # quick run: row caps respected, tiny model, two epochs at most
    qm = json.loads((quick / "meta.json").read_text())
    assert qm["quick"] and qm["training"]["epochs_run"] <= 2 and qm["config"]["effective"]["channels"] == [4]
    assert len(pd.read_parquet(quick / "base_predictions.parquet")) == (150 + 60) * 4
    # a checkpoint written by the script reloads
    model, payload = T.load_checkpoint(full / "tcn_seed0.pt")
    assert payload["seed"] == 0 and model.cfg.horizons == (12, 72)


def test_script_refuses_sealed_data_dir(tmp_path):
    script = _load_script()
    sealed = tmp_path / "processed" / "test"
    sealed.mkdir(parents=True)
    with pytest.raises(PermissionError):
        script.main(["--data", str(sealed), "--out", str(tmp_path / "r"), "--device", "cpu"])
    assert not (tmp_path / "r").exists()                       # refused before any output was created
