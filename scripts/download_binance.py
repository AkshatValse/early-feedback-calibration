#!/usr/bin/env python
"""Download Binance SPOT 5-minute kline zips (+ .CHECKSUM) with sha256 verification and a manifest.

URL scheme, checksum format and archive caveats: docs/data_notes.md sections 1, 2 and 7.

Behaviour
- Enumerates the expected file names for the date range (daily: one zip per calendar day; monthly: one
  per month overlapping the range). ``--use-listing`` enumerates via the paginated S3 XML listing
  instead (exclusive ``marker``); the parser is unit-tested on canned XML and the flag is not needed
  for normal runs.
- Raw files live under <out>/<symbol>/<kind>/ and are immutable: an existing verified file is never
  rewritten; a file that fails verification is moved aside with a timestamp suffix, never deleted.
- Resumable: files recorded as verified in the manifest (and still present with the same size) are
  skipped; ``--reverify`` recomputes their sha256 against the manifest without network access.
- Every download records url, size, sha256, HTTP Last-Modified and ETag, and the fetch time (UTC).
- A checksum mismatch re-fetches both files once (checksums have been regenerated server-side in the
  past, docs/data_notes.md section 2); a second mismatch is recorded and the exit code is 1.
- ``--dry-run`` prints the file list and the expected total size (estimates from docs/data_notes.md
  section 5) without any network call and exits 0.

All network access goes through ``fetch(url, timeout)`` so tests can replace it with a fake.

Usage:
    .venv/bin/python scripts/download_binance.py --symbols BTCUSDT ETHUSDT --start 2020-01-01 \
        --end 2025-12-31 --kind daily --out data/raw --dry-run
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evf.data import INTERVAL, parse_checksum_text, sha256_of_file, verify_checksum

DEFAULT_BASE_URL = "https://data.binance.vision/"
DEFAULT_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DEFAULT_CONFIG = ROOT / "configs" / "base.yaml"
KEY_TEMPLATE = "data/spot/{kind}/klines/{symbol}/{interval}/{name}"
KINDS = ("daily", "monthly")
#: Typical zip sizes from the S3 listings (docs/data_notes.md section 5), used only for --dry-run totals.
EXPECTED_ZIP_BYTES = {"daily": 16_000, "monthly": 465_000}
#: CHECKSUM file size: 64 hex + 2 spaces + file name (25 chars daily / 22 monthly), no newline.
EXPECTED_CHECKSUM_BYTES = {"daily": 91, "monthly": 88}
DEFAULT_TIMEOUT_S = 60.0
DEFAULT_SLEEP_S = 0.05            # polite pause between requests
MAX_FETCH_ATTEMPTS = 2            # first try + one re-fetch after a checksum mismatch
S3_MAX_PAGES = 1_000
MANIFEST_VERSION = 1


# --------------------------------------------------------------------------------------- network
@dataclass
class FetchResult:
    status: int
    content: bytes
    headers: dict[str, str]


FetchFn = Callable[[str, float], FetchResult]


def fetch(url: str, timeout: float = DEFAULT_TIMEOUT_S) -> FetchResult:
    """The only function that touches the network. Tests pass a fake with the same signature."""
    import requests  # imported here so that dry runs and tests never need it

    resp = requests.get(url, timeout=timeout)
    return FetchResult(resp.status_code, resp.content, {k: v for k, v in resp.headers.items()})


# --------------------------------------------------------------------------------------- planning
@dataclass(frozen=True)
class PlannedFile:
    symbol: str
    kind: str
    name: str            # BTCUSDT-5m-2024-01-01.zip
    key: str             # data/spot/daily/klines/BTCUSDT/5m/BTCUSDT-5m-2024-01-01.zip
    url: str
    checksum_url: str
    rel_path: str        # BTCUSDT/daily/BTCUSDT-5m-2024-01-01.zip (under --out)
    expected_bytes: int  # zip + CHECKSUM estimate for --dry-run


def join_url(base: str, key: str) -> str:
    return base.rstrip("/") + "/" + key.lstrip("/")


def expected_names(symbol: str, start: str, end: str, kind: str, interval: str = INTERVAL) -> list[str]:
    """Expected zip names for [start, end] (inclusive dates): one per day or one per overlapping month."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    if e < s:
        raise ValueError(f"end {end} is before start {start}")
    if kind == "daily":
        stamps = pd.date_range(s.normalize(), e.normalize(), freq="D").strftime("%Y-%m-%d")
    else:
        stamps = pd.period_range(s.to_period("M"), e.to_period("M"), freq="M").strftime("%Y-%m")
    return [f"{symbol}-{interval}-{d}.zip" for d in stamps]


def plan_files(symbols: list[str], start: str, end: str, kind: str, base_url: str,
               interval: str = INTERVAL) -> list[PlannedFile]:
    planned = []
    for symbol in symbols:
        for name in expected_names(symbol, start, end, kind, interval):
            key = KEY_TEMPLATE.format(kind=kind, symbol=symbol, interval=interval, name=name)
            planned.append(PlannedFile(
                symbol=symbol, kind=kind, name=name, key=key, url=join_url(base_url, key),
                checksum_url=join_url(base_url, key + ".CHECKSUM"),
                rel_path=f"{symbol}/{kind}/{name}",
                expected_bytes=EXPECTED_ZIP_BYTES[kind] + EXPECTED_CHECKSUM_BYTES[kind]))
    return planned


# --------------------------------------------------------------------------------------- S3 listing
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_s3_listing(xml_text: str) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Parse an S3 ListBucketResult; returns (entries, is_truncated, next_marker).

    Each entry: key, size (int), last_modified, etag (quotes stripped). ``next_marker`` is the
    NextMarker element when present, else the last key (S3 semantics with a delimiter), else None.
    """
    root = ET.fromstring(xml_text)
    entries: list[dict[str, Any]] = []
    truncated = False
    next_marker: str | None = None
    for el in root:
        tag = _local(el.tag)
        if tag == "Contents":
            fields = {_local(c.tag): (c.text or "") for c in el}
            entries.append({"key": fields.get("Key", ""), "size": int(fields.get("Size", "0") or 0),
                            "last_modified": fields.get("LastModified", ""),
                            "etag": fields.get("ETag", "").strip('"')})
        elif tag == "IsTruncated":
            truncated = (el.text or "").strip().lower() == "true"
        elif tag == "NextMarker":
            next_marker = (el.text or "").strip() or None
    if truncated and next_marker is None and entries:
        next_marker = entries[-1]["key"]
    return entries, truncated, next_marker


def list_s3_prefix(list_url: str, prefix: str, fetch_fn: FetchFn, timeout: float = DEFAULT_TIMEOUT_S,
                   max_pages: int = S3_MAX_PAGES) -> list[dict[str, Any]]:
    """All objects under ``prefix`` via paginated listing with an exclusive ``marker``."""
    entries: list[dict[str, Any]] = []
    marker: str | None = None
    for _ in range(max_pages):
        params = {"delimiter": "/", "prefix": prefix}
        if marker:
            params["marker"] = marker
        url = list_url.rstrip("/") + "?" + urlencode(params, quote_via=quote)
        res = fetch_fn(url, timeout)
        if res.status != 200:
            raise RuntimeError(f"listing {url} failed with HTTP {res.status}")
        page, truncated, next_marker = parse_s3_listing(res.content.decode("utf-8"))
        entries.extend(page)
        if not truncated or not next_marker:
            break
        marker = next_marker
    else:
        raise RuntimeError(f"listing {prefix} did not terminate within {max_pages} pages")
    return entries


def plan_from_listing(symbols: list[str], start: str, end: str, kind: str, base_url: str, list_url: str,
                      fetch_fn: FetchFn, interval: str = INTERVAL) -> list[PlannedFile]:
    """Plan from the live listing, restricted to the expected names for the range (sizes from S3)."""
    planned = []
    for symbol in symbols:
        prefix = KEY_TEMPLATE.format(kind=kind, symbol=symbol, interval=interval, name="")
        listed = {e["key"]: e for e in list_s3_prefix(list_url, prefix, fetch_fn)}
        wanted = set(expected_names(symbol, start, end, kind, interval))
        for key, entry in sorted(listed.items()):
            name = key.rsplit("/", 1)[-1]
            if name not in wanted:
                continue
            planned.append(PlannedFile(
                symbol=symbol, kind=kind, name=name, key=key, url=join_url(base_url, key),
                checksum_url=join_url(base_url, key + ".CHECKSUM"), rel_path=f"{symbol}/{kind}/{name}",
                expected_bytes=int(entry["size"]) + EXPECTED_CHECKSUM_BYTES[kind]))
    return planned


# --------------------------------------------------------------------------------------- manifest
def load_manifest(path: Path) -> dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text())
        data.setdefault("files", {})
        data.setdefault("failures", {})
        return data
    return {"version": MANIFEST_VERSION, "created": utc_now(), "files": {}, "failures": {}}


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    manifest["updated"] = utc_now()
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    os.replace(tmp, path)


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _atomic_write(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)


def _move_aside(path: Path) -> Path:
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    target = path.with_name(f"{path.name}.rejected-{stamp}")
    os.replace(path, target)
    return target


def _entry(pf: PlannedFile, size: int, digest: str, headers: dict[str, str] | None, status: str,
           fetched_at: str | None) -> dict[str, Any]:
    h = {k.lower(): v for k, v in (headers or {}).items()}
    return {"url": pf.url, "checksum_url": pf.checksum_url, "key": pf.key, "symbol": pf.symbol,
            "kind": pf.kind, "size": size, "sha256": digest, "last_modified": h.get("last-modified"),
            "etag": h.get("etag"), "fetched_at": fetched_at, "status": status, "verified": True}


# --------------------------------------------------------------------------------------- per file
def _local_pair_verifies(dest: Path, cdest: Path) -> bool:
    """sha256 of ``dest`` matches its local CHECKSUM (a malformed CHECKSUM counts as a failure)."""
    try:
        return verify_checksum(dest, cdest)
    except ValueError:
        return False


def process_file(pf: PlannedFile, out_dir: Path, manifest: dict[str, Any], fetch_fn: FetchFn,
                 timeout: float = DEFAULT_TIMEOUT_S, reverify: bool = False) -> str:
    """Fetch/verify one file; returns 'skipped' | 'adopted' | 'downloaded' | 'not_found' | 'mismatch' | 'error'."""
    dest = out_dir / pf.rel_path
    cdest = dest.with_name(dest.name + ".CHECKSUM")
    entry = manifest["files"].get(pf.rel_path)
    if entry and entry.get("verified") and dest.exists() and dest.stat().st_size == entry.get("size"):
        if not reverify or sha256_of_file(dest) == entry.get("sha256"):
            return "skipped"
        manifest["failures"][pf.rel_path] = {"reason": "local sha256 differs from manifest", "at": utc_now()}
        manifest["files"].pop(pf.rel_path, None)
        _move_aside(dest)
        if cdest.exists():
            _move_aside(cdest)
    if dest.exists():
        # present on disk but not (verifiably) in the manifest: adopt if it checks out, never rewrite
        if cdest.exists() and _local_pair_verifies(dest, cdest):
            manifest["files"][pf.rel_path] = _entry(pf, dest.stat().st_size, sha256_of_file(dest), None,
                                                    "adopted", None)
            manifest["failures"].pop(pf.rel_path, None)
            return "adopted"
        _move_aside(dest)
        if cdest.exists():
            _move_aside(cdest)

    for attempt in range(1, MAX_FETCH_ATTEMPTS + 1):
        try:
            zres = fetch_fn(pf.url, timeout)
            cres = fetch_fn(pf.checksum_url, timeout)
        except (OSError, ValueError) as exc:   # requests errors derive from OSError; recorded, not fatal
            manifest["failures"][pf.rel_path] = {"reason": f"fetch error: {exc!r}", "at": utc_now()}
            return "error"
        if zres.status == 404 or cres.status == 404:
            manifest["failures"][pf.rel_path] = {"reason": "HTTP 404", "at": utc_now()}
            return "not_found"
        if zres.status != 200 or cres.status != 200:
            manifest["failures"][pf.rel_path] = {"reason": f"HTTP {zres.status}/{cres.status}", "at": utc_now()}
            return "error"
        try:
            expected, name = parse_checksum_text(cres.content.decode("utf-8", errors="replace"))
        except ValueError as exc:
            manifest["failures"][pf.rel_path] = {"reason": str(exc), "at": utc_now()}
            return "error"
        digest = hashlib.sha256(zres.content).hexdigest()
        if digest == expected and (name is None or Path(name).name == pf.name):
            fetched_at = utc_now()
            _atomic_write(dest, zres.content)
            _atomic_write(cdest, cres.content)
            manifest["files"][pf.rel_path] = _entry(pf, len(zres.content), digest, zres.headers,
                                                    "downloaded", fetched_at)
            manifest["failures"].pop(pf.rel_path, None)
            return "downloaded"
        if attempt < MAX_FETCH_ATTEMPTS:
            continue
        manifest["failures"][pf.rel_path] = {
            "reason": "sha256 mismatch after re-fetch", "expected": expected, "got": digest,
            "checksum_name": name, "at": utc_now()}
    return "mismatch"


# --------------------------------------------------------------------------------------- CLI
def _config_defaults(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text()) if path.exists() else {}
    splits = cfg.get("splits", {})
    starts = [v[0] for v in splits.values()] or ["2020-01-01"]
    ends = [v[1] for v in splits.values()] or ["2025-12-31"]
    return {"symbols": list(cfg.get("assets", ["BTCUSDT"])), "start": min(starts), "end": max(ends)}


def build_parser(config_path: Path = DEFAULT_CONFIG) -> argparse.ArgumentParser:
    d = _config_defaults(config_path)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbols", nargs="+", default=d["symbols"])
    ap.add_argument("--start", default=d["start"], help="first date, inclusive (YYYY-MM-DD)")
    ap.add_argument("--end", default=d["end"], help="last date, inclusive (YYYY-MM-DD)")
    ap.add_argument("--kind", choices=KINDS, default="daily")
    ap.add_argument("--out", default=str(ROOT / "data" / "raw"))
    ap.add_argument("--manifest", default=None, help="default: <out>/manifest.json")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and expected size; no network")
    ap.add_argument("--limit", type=int, default=None, help="only the first N files of the plan")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--list-url", default=DEFAULT_LIST_URL)
    ap.add_argument("--use-listing", action="store_true", help="enumerate via the S3 XML listing")
    ap.add_argument("--reverify", action="store_true", help="recompute sha256 of files already in the manifest")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--sleep", type=float, default=DEFAULT_SLEEP_S, help="pause between files (seconds)")
    return ap


def run(args: argparse.Namespace, fetch_fn: FetchFn | None = None, out=None) -> int:
    """Execute the CLI plan; returns the process exit code (0 ok, 1 if any mismatch/error)."""
    fetch_fn = fetch_fn or fetch
    out = out or sys.stdout   # resolved at call time so test capture works
    out_dir = Path(args.out)
    manifest_path = Path(args.manifest) if args.manifest else out_dir / "manifest.json"
    if args.use_listing and not args.dry_run:
        planned = plan_from_listing(args.symbols, args.start, args.end, args.kind, args.base_url,
                                    args.list_url, fetch_fn)
    else:
        planned = plan_files(args.symbols, args.start, args.end, args.kind, args.base_url)
    if args.limit is not None:
        planned = planned[: args.limit]

    if args.dry_run:
        total = 0
        for pf in planned:
            print(f"{pf.url} -> {out_dir / pf.rel_path} (~{pf.expected_bytes} B)", file=out)
            total += pf.expected_bytes
        print(f"{len(planned)} files (+ {len(planned)} CHECKSUMs), expected total ~{total / 1e6:.1f} MB "
              "(size estimates from docs/data_notes.md section 5; no network call made)", file=out)
        return 0

    manifest = load_manifest(manifest_path)
    counts: dict[str, int] = {}
    t0 = time.time()
    for i, pf in enumerate(planned, 1):
        status = process_file(pf, out_dir, manifest, fetch_fn, args.timeout, args.reverify)
        counts[status] = counts.get(status, 0) + 1
        if status != "skipped":
            print(f"[{i}/{len(planned)}] {status:10s} {pf.rel_path}", file=out)
            save_manifest(manifest_path, manifest)
            if args.sleep > 0:
                time.sleep(args.sleep)
    save_manifest(manifest_path, manifest)
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"done in {time.time() - t0:.1f}s: {summary}; manifest {manifest_path}", file=out)
    failed = sum(counts.get(k, 0) for k in ("mismatch", "error"))
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
