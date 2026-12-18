# Binance public data — SPOT 5-minute klines (verified 2026-10-21)

Method: three `lit-scout` agents (format; timestamp units; gaps) fetched the `binance/binance-public-data`
README and downloader code, GitHub issues, the Spot API docs/changelog, the S3 XML listings of the
bucket, two `.CHECKSUM` files, and news reports of exchange halts; a fourth agent then re-fetched every
primary source and confirmed or corrected each claim. **No zip file was downloaded** (kickoff
constraint), so everything about the *contents* of a 5m CSV is marked **[to verify on first download]**.
Workflow run `wf_4fe84a62-dc3`.

## 1. URL scheme (confirmed from `python/enums.py`, `python/utility.py`, `python/download-kline.py`, S3 listings)
- Base: `https://data.binance.vision/`
- Monthly: `data/spot/monthly/klines/{SYMBOL}/5m/{SYMBOL}-5m-YYYY-MM.zip`
  (e.g. `…/BTCUSDT/5m/BTCUSDT-5m-2024-01.zip`)
- Daily: `data/spot/daily/klines/{SYMBOL}/5m/{SYMBOL}-5m-YYYY-MM-DD.zip`
- Checksum: same path + `.CHECKSUM` (sibling of every zip).
- Symbols upper-case; interval strings `1s … 1d, 3d, 1w, 1mo` (`1mo`, not `1M`); daily files exist only
  for intervals up to `1d`.
- Programmatic listing: `https://s3-ap-northeast-1.amazonaws.com/data.binance.vision?delimiter=/&prefix=<path>/`
  returns a standard S3 `ListBucketResult` (`MaxKeys=1000`); paginate with `marker=<last key>` (marker is
  **exclusive**) until `IsTruncated=false`. Record each object's `LastModified` and `ETag` with the download.
- The official downloader does **not** verify checksums; we do.

## 2. CHECKSUM files (confirmed by fetching two of them)
SHA-256, `sha256sum -c` format: `<64 lowercase hex>␣␣<bare filename>` with **no trailing newline**
(88 bytes for monthly names, 91 for daily; inferred from byte counts, consistent across the listing).
Served with `Content-Type: application/zip`; treat as text. Checksums have been *regenerated* in the past
(issue #405, April 2025: ~160 1s/12h/1d mismatches fixed by updating the CHECKSUM files), so a mismatch
means "re-fetch both files and re-check", not necessarily a corrupt download.

## 3. CSV layout (README table = `GET /api/v3/klines`)
12 columns, no index, in this order:
`open_time, open, high, low, close, volume, close_time, quote_asset_volume, number_of_trades,
taker_buy_base_volume, taker_buy_quote_volume, ignore`.
Prices as decimal strings (8 dp), volume in base asset (BTC), quote volume in USDT, `ignore` = `0`.
**Header row: spot files have none** (issue #283: a 2023 spot file starts with data; the maintainer said
spot and futures differ; futures files gained headers in 2022). Not confirmed for every generation batch
**[to verify on first download]** — parse with `header=None` and skip a first line whose first field is
non-numeric.
Bars are UTC-aligned (`timeZone` default 0; `startTime/endTime` always UTC). `close_time = open_time +
300 000 − 1` in the file's unit (ends in `…999` for ms, `…999999` for µs). "Klines are uniquely identified
by their open time."

## 4. Timestamp units — **the 2025 change is real**
- README (SPOT section only): "The timestamp for SPOT Data from January 1st 2025 onwards will be in
  microseconds." Added in commit `de6bdec7` ("Microsecond update", 2025-01-09); it replaced the SPOT
  sample row with a 16-digit one (`1735689600000000 … 1735693199999999`). Issues #386 (1s, DOGEUSDT
  2025-01-01), #387, #413 (1m, 2025-04-22: `1745307360000000`) show 16-digit values; #474 is a user who
  parsed them as ns, got 1970 dates and a phantom "2750× volume drop".
- Pre-2025 files: 13-digit **milliseconds** (README's old sample row; futures samples unchanged).
- **The REST API did not change its default**: still ms unless `X-MBX-TIME-UNIT: MICROSECOND` is sent
  (Spot changelog 2024-12-17). Never mix API pulls and archive files without normalising.
- Caution: monthly `BTCUSDT-5m-2024-12.zip` was generated on 2025-01-08, *after* the pipeline switch;
  daily files around the boundary show no regeneration. So **detect the unit per file from the data, not
  from the file date**.
- Parser rule: `unit = "us" if open_time >= 1e14 else "ms"` (ms for 2017–2100 lies in [1.48e12, 4.1e12];
  µs in [1.48e15, 4.1e15]); reject values outside both ranges; assert every row in a file has the same
  unit; assert `close_time − open_time == 299_999` (ms) or `299_999_999` (µs); normalise immediately to
  `datetime64[ns, UTC]` (a 2025 µs stamp is ≈ 1.7e18 ns, no int64 overflow).
- Direct 16-digit evidence covers 1s, 1m and 1h files; the 5m case rests on the blanket README statement
  **[to verify on first download: `BTCUSDT-5m-2024-12-31`, `2025-01-01` daily and the 2024-12 / 2025-01
  monthly files]**.

## 5. Availability and size
- Monthly 5m, both symbols: 2017-08 … 2026-09, 110 months, **no missing month** (listings complete,
  `IsTruncated=false`); 2026-10 not yet published. Monthly files are ~445–475 KB (BTCUSDT 5m 2024-01:
  465,498 B). **2020-01 … 2025-12 = 72 months × 2 symbols ≈ 65 MB.**
- Daily 5m: from 2017-08-17 (first trading day of both pairs) to the day before yesterday; ~15–16.5 KB
  per file; 2020–2025 ≈ 2,192 days × 2 symbols ≈ 70 MB, 4,384 zips + 4,384 CHECKSUMs. No missing calendar
  day was found in any of ~17 spot-checked listing windows; late uploads get backfilled.
- Monthly files for 2017–early 2021 were generated 2021-06-22; daily files before 2021-03 were back-filled
  2023-07-20 — different generation runs for the same data, hence §7.
- The test window 2024-01-01 … 2025-12-31 is fully available; 2026 data also exists (Q11 in the plan).

## 6. Exchange-side gaps inside 2020-01-01 … 2025-12-31 (permanent; the archive will not fill them)
Policy (issue #169, maintainer): "when trading is suspended, the kline will not be generated until the
trading is resumed." Dates below have a halt window from Binance notices / news / the community list in
#169 *and* a visibly smaller daily 5m zip for **both** symbols (sizes in bytes; typical ≈ 15.5–16.8 KB
BTCUSDT, 14–15 KB ETHUSDT). Missing bars are expected to be absent rows, plus an *early-closed* bar at
the halt instant (confirmed for 2023-03-24: row with open 12:35 has `close_time` 12:39:41.646, issue #505;
the zip's sha256 matches, so this is canonical).

| Date (UTC) | Kline gap window | Cause | BTCUSDT | ETHUSDT |
|---|---|---|---|---|
| 2020-02-09 | ~02:00–03:00 | scheduled upgrade (Binance notice 360039215732) | 15,083 | 13,640 |
| 2020-02-19 | ~11:35–17:30 | unscheduled, market-data pusher (press window 11:08–17:52) | 12,066 | 11,193 |
| 2020-03-04 | 09:15–11:30 | unscheduled, message broker; spot only | 14,341 | 13,098 |
| 2020-04-25 | ~02:00–04:30 (notice says until ~06:00) | scheduled upgrade | 13,906 | 12,952 |
| 2020-06-28 | 01:45–05:30 | community list only | 13,328 | 12,208 |
| 2020-11-30 | 05:45–07:00 | community list only | 15,722 | 14,604 |
| 2020-12-21 | ~13:47–18:00 | unscheduled, matching engine / API | 13,702 | 12,528 |
| 2020-12-25 | 01:45–03:00 | community list only | 15,682 | 14,450 |
| 2021-02-11 | 03:30–05:00 | disk issue in a matching-engine cluster | 15,194 | 14,081 |
| 2021-03-06 | 01:45–03:30 | community list only | 15,495 | 14,702 |
| 2021-04-20 | 01:45–04:30 | community list only | 15,070 | 14,320 |
| 2021-04-25 | 04:00–08:45 | community list only | 13,447 | 12,947 |
| 2021-08-13 | 01:45–06:30 | community list only | 13,369 | 12,856 |
| 2021-09-29 | 06:45–09:00 | community list only | 14,475 | 13,858 |
| 2023-03-24 | 12:39:41–~14:00 | trailing-stop bug in the matching engine | 14,337 | 13,405 |

No exchange-wide spot halt was found in 2022, 2024 or 2025 (the 2025-04-15 AWS incident and the
2025-10-10 cascade left normal-sized files). Gaps shorter than ~15 minutes are invisible to the file-size
proxy; the exact missing `open_time`s must be counted after download. Windows marked "community list
only" have no Binance notice URL (**[UNVERIFIED window edges]**). The community list carries no timezone;
UTC is inferred from agreement with news-dated halts.

## 7. Archive-side issues (these *do* change files)
- **Monthly ≠ daily for 2020-12-21 13:00–13:49 UTC and two rows on 2021-09-29** (issue #475, open):
  398 conflicting rows across 10 symbols incl. BTCUSDT/ETHUSDT at 1m/5m/15m/1h; daily files match the
  live API, monthly files do not (e.g. BTCUSDT 5m 2020-12-21 13:15: close 22,646.53 vs 22,637.92,
  trades 7,440 vs 8,818). **Decision for Phase 1: build the 5m series from DAILY files** and assert
  daily == monthly on a sample of months as QA.
- Silent re-uploads: 2022-08-08 "Fixed inconsistent data" re-generated dozens of 2021-04 … 2022-08 daily
  files; 2024-11-19 re-uploaded 2025-05-02 (#404); 2025-04-17 … 04-28 published late (#410/#411);
  2025-04-22 truncated at 07:36 UTC then fixed 2025-05-02 (#412/#413); 2025-07-16 … 07-21 batch-uploaded
  2025-07-22. Consequence: pin `LastModified` + sha256 of every ingested file in the manifest; re-verify
  checksums on each run; never trust a cached copy silently.
- Duplicates: none reported for BTC/ETH spot 5m (only `JUVUSDT-1d-2022-03`, #191). Concatenating daily and
  monthly sources *creates* duplicates by construction — dedupe on `open_time` regardless.
- Zero-volume bars: no documentation; the sparsity of 1s-level holes (#365: 36 holes 2017–2024, all in
  maintenance windows) implies Binance emits klines for no-trade intervals. Count `volume == 0` rows.

## 8. QA assertions for `src/evf/data.py` (Phase 1, task 1.2/1.3)
1. Exactly 288 rows per UTC day except the 15 dates in §6; log every missing `open_time` and check it
   falls inside the stated window.
2. `close_time − open_time` equals one interval minus one unit; flag violations (expect 2023-03-24 12:35
   and possibly one per halt).
3. Per-file unit detection by magnitude; no mixed-unit files; monotone strictly increasing `open_time`
   with steps of exactly one interval, else log a gap.
4. Daily == monthly on overlap for ≥ 3 sampled months; expect failures on 2020-12-21 and 2021-09-29.
5. sha256 matches the CHECKSUM; manifest records URL, size, sha256, `LastModified`, `ETag`, fetch time.
6. First download batch for verification: `BTCUSDT-5m-2024-12-31`, `BTCUSDT-5m-2025-01-01`,
   `BTCUSDT-5m-2023-03-24` (daily) and `BTCUSDT-5m-2024-12`, `BTCUSDT-5m-2025-01` (monthly): header
   presence, digit counts (13/16), the early-closed bar, and the monthly-vs-daily unit question.

## 9. Still unverified (do not state as fact until Phase 1 confirms)
No zip opened ⇒ header absence, 16-digit values in 5m files, exact missing bars per halt, `ignore == 0`
everywhere, and the unit of the 2024-12 monthly file are all inferences from issues, README text and
file sizes. ETHUSDT daily file sizes were re-verified only for four of the fifteen gap dates.


## 10. Pipeline conventions fixed when Phase 1 was built (2026-10-21; `src/evf/data.py`, `features.py`, `labels.py`, `splits.py`, `scripts/build_dataset.py`)
- **Bar id and origins.** `bar_id = open_time_ns // 300e9`; a bar is an hourly origin iff
  `(bar_id + 1) % 12 == 0`, i.e. the last bar of each clock hour (Binance `close_time` ends at :59.999, so
  "close_time on the hour" is defined through the nominal slot end). The issue time of an origin is the
  nominal slot end; `hour_of_day`/`day_of_week` are taken from it.
- **Series built from DAILY files only** (§7); monthly files feed a vectorised cross-check (overlap,
  disagreements, monthly-only bars) recorded in `meta.json` and `docs/data_report.md`. A missing daily zip
  therefore becomes a missing slot, never a silent back-fill.
- **Early-closed bars** (2023-03-24 12:35) are loaded with `allow_short_bars=True` and reported under
  `span_violations`.
- **Returns at gaps.** `x` is NaN at a missing bar *and* at the bar after it (no bridged return); strict
  1h/6h features are NaN at the first origin after a gap; the calibrator voids on NaN (ADR-003).
- **Missing-tolerance policy.** `max_missing_frac` = 0 for 1h/6h windows and 0.02 for 24h/7d and the HAR
  5d/22d windows (skip-NaN sums without rescaling, so ≤ 2% downward bias in those windows). Changing the
  1h tolerance would silently turn `ret_1h` into a partial sum — keep it at 0.
- **Warm-up.** HAR-22d needs 6,336 bars: load raw data from 2019-12-10 for a 2020-01-01 train start; the
  first 22 days of train are warm-up rows (kept, counted as not usable).
- **Purge.** An origin is dropped if its longest-horizon window ends in a different split (24 origins at
  each boundary); the last 24h-window origins of 2025-12-31 are dropped unless 2026 bars are loaded (Q11).
- **Write-once outputs**: `train.parquet`, `val.parquet`, `test/test.parquet` (sha256 in
  `results/test_manifest.json`), `scaler.json` (train rows only), and the per-bar series the calibrator
  consumes, `bars_train.parquet` (raw start through 2022-12-31, warm-up included) and `bars_val.parquet`
  (2023, ending one tick before the sealed cutoff; columns symbol, bar_id, open_time, close_time, x,
  missing, src_unit). No bars file is written for the sealed period. A second run refuses with exit 2.
  `evf.sealed.load_bars_before_sealed` refuses any bars file with rows at or after the cutoff unless
  `EVF_FINAL_EVAL=1`, and `evf.sealed.assert_not_sealed` refuses sealed paths for every reader.
- **Usable** = finite features ∧ non-void label ∧ finite `log_y_H` (zero-variance windows give −∞ and are
  counted separately; audit FIX 2).
- Audit (`tests/test_leakage_audit.py`, 11 tests): no look-ahead or sealed-set contamination found.


## 11. What the real files showed (build `build_dataset/20261022T175618Z_seed0`, report `docs/data_report.md`)
- Raw range 2019-12-01 … 2025-12-31, 640,224 bars per asset; **466 missing bars in 15 gaps per asset, and
  every gap falls on one of the 15 known halt dates of §6 — no unknown gap day** (the longest gaps:
  2020-02-19 70 bars, 2021-04-25 56, 2021-08-13 54, 2020-12-21 50).
- **Units:** 534,638 bars in milliseconds (through 2024-12-31) and exactly 105,120 = 365 × 288 bars in
  microseconds (all of 2025): the 2025-01-01 switch holds for 5-minute daily files, detected per file.
- **Early-closed bars:** 8 per asset (close − open span short), not just the documented 2023-03-24 12:35
  bar — one at the start of most halts, as §6 anticipated. Loaded with `allow_short_bars=True`; they are
  present bars, so the QA "ok" flag is `no` only because of them.
- **Monthly vs daily disagreements:** 33 (BTCUSDT) / 32 (ETHUSDT) bars on ten dates each (2019-12-04,
  2020-10-27, 2020-12-21, 2021-01-11, 2021-04-22, 2021-04-23, 2021-12-24, 2021-12-27, 2022-04-13, plus
  2021-09-23 BTC / 2021-11-01 ETH) — more than issue #475's two dates; several coincide with Binance's
  2022-08-08 re-upload of daily files, so the monthly archive is the stale side. The series is built from
  daily files (§7), so this affects only the cross-check.
- Zero-volume bars: 31 per asset. Duplicates: none.
- **Usable counts (per asset):** train 26,268 hourly origins → 26,244 after the boundary purge (24 dropped),
  25,044 with finite features (22-day HAR warm-up), usable 25,031 / 24,970 / 24,754 for H = 1h / 6h / 24h;
  val 8,758 → 8,734 kept, 8,711 with finite features. Pooled rows: train 52,488, val 17,468, test 35,040
  (count only; sealed, sha256 `80e74fc8…42df4` at git `e4d09fe`). Zero-variance labels: none.
- Per-bar series for the calibrator: `bars_train.parquet` 649,152 bars (both assets, 2019-12-01 … 2022-12-31)
  and `bars_val.parquet` 210,240 bars (2023); no bars file exists for the sealed period.
