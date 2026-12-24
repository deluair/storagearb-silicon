#!/usr/bin/env python3
"""Fetch and verify real NYISO 2025 Day-Ahead Market (DAM) Hourly Zonal LBMP data.

Default mode is read-only `--verify`, which fails closed if `data/manifest.json`
is missing, empty, malformed, or has any file size / SHA-256 mismatch.

Pass `--fetch` explicitly to download the 12 official monthly ZIP archives from
`https://mis.nyiso.com/public/csv/damlbmp/`, parse all 11 NYISO internal load
zones across full calendar year 2025 (preserving negative prices and repeated
DST fall-back hours), and write `data/manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"
CSV_OUT = DATA_DIR / "nyiso_2025_lbmp.csv"
NPZ_OUT = DATA_DIR / "nyiso_2025_prices.npz"
SUMMARY_OUT = DATA_DIR / "nyiso_2025_summary.json"

NYISO_BASE_URL = "https://mis.nyiso.com/public/csv/damlbmp"
YEAR = 2025
MONTHS = [f"{YEAR}{m:02d}01damlbmp_zone_csv.zip" for m in range(1, 13)]

# Official 11 NYISO internal load zones (alphabetical canonical order)
NYISO_ZONES = [
    "CAPITL",
    "CENTRL",
    "DUNWOD",
    "GENESE",
    "HUD VL",
    "LONGIL",
    "MHK VL",
    "MILLWD",
    "N.Y.C.",
    "NORTH",
    "WEST",
]
EXPECTED_HOURS = 8760  # Non-leap calendar year 2025 (365 * 24)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: manifest missing: {MANIFEST_PATH}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to parse manifest: {exc}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, list) or len(files) == 0:
        print("ERROR: manifest 'files' list is missing or empty", file=sys.stderr)
        return 1

    expected_min = len(MONTHS) + 3  # 12 raw zips + csv + npz + summary
    if len(files) < expected_min:
        print(
            f"ERROR: manifest has only {len(files)} entries (expected >= {expected_min})",
            file=sys.stderr,
        )
        return 1

    checked = 0
    for entry in files:
        rel = entry.get("path")
        want_sha = entry.get("sha256")
        want_size = entry.get("bytes")
        if not rel or not want_sha or not isinstance(want_size, int) or want_size <= 0:
            print(f"ERROR: malformed manifest entry: {entry}", file=sys.stderr)
            return 1
        full = REPO_ROOT / rel
        if not full.is_file():
            print(f"ERROR: missing pinned file: {rel}", file=sys.stderr)
            return 1
        got_size = full.stat().st_size
        if got_size != want_size:
            print(
                f"ERROR: byte-size mismatch for {rel}: got {got_size}, expected {want_size}",
                file=sys.stderr,
            )
            return 1
        got_sha = sha256_file(full)
        if got_sha != want_sha:
            print(
                f"ERROR: SHA-256 mismatch for {rel}: got {got_sha}, expected {want_sha}",
                file=sys.stderr,
            )
            return 1
        checked += 1

    # Also sanity-check the NPZ matrix dimensions and finiteness
    arr = np.load(NPZ_OUT, allow_pickle=False)
    zones = [str(z) for z in arr["zones"].tolist()]
    prices = arr["prices"]
    if zones != NYISO_ZONES:
        print(f"ERROR: zone list mismatch: {zones}", file=sys.stderr)
        return 1
    if prices.shape != (len(NYISO_ZONES), EXPECTED_HOURS):
        print(f"ERROR: price matrix shape mismatch: {prices.shape}", file=sys.stderr)
        return 1
    if not np.all(np.isfinite(prices)):
        print("ERROR: non-finite price found in NPZ", file=sys.stderr)
        return 1

    print(
        f"OK: verified {checked} pinned files in data/manifest.json "
        f"({len(NYISO_ZONES)} zones x {EXPECTED_HOURS} hours = {prices.size:,} zone-hours)"
    )
    return 0


def download_months(force: bool = False) -> List[Tuple[str, Path, str]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: List[Tuple[str, Path, str]] = []
    for fname in MONTHS:
        url = f"{NYISO_BASE_URL}/{fname}"
        dest = RAW_DIR / fname
        if dest.is_file() and dest.stat().st_size > 0 and not force:
            print(f"  cached {fname} ({dest.stat().st_size:,} B)")
        else:
            print(f"  downloading {url} ...")
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "storagearb-silicon/1.0 (academic energy economics research)"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 1024:
                raise RuntimeError(f"Unexpected tiny response ({len(data)} B) from {url}")
            tmp = dest.with_suffix(".zip.tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            print(f"  saved {fname} ({len(data):,} B)")
        downloaded.append((fname, dest, url))
    return downloaded


def parse_nyiso_zips(zip_entries: List[Tuple[str, Path, str]]) -> Tuple[List[str], np.ndarray, Dict]:
    zone_set = set(NYISO_ZONES)
    # Preserve exact chronological order across daily CSV files and within each daily CSV
    # so repeated DST fall-back hours (e.g. 11/02/2025 01:00 appearing twice) are preserved!
    zone_records: Dict[str, List[Tuple[str, float]]] = {z: [] for z in NYISO_ZONES}
    daily_hour_counts: Counter = Counter()
    total_csv_files = 0

    for fname, zpath, _url in zip_entries:
        with zipfile.ZipFile(zpath, "r") as zf:
            csv_names = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
            for cname in csv_names:
                total_csv_files += 1
                raw_text = zf.read(cname).decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(raw_text))
                # Track per-day timestamps for CAPITL to verify 23h/24h/25h DST days
                for row in reader:
                    zone = (row.get("Name") or "").strip()
                    if zone not in zone_set:
                        continue
                    ts = (row.get("Time Stamp") or "").strip()
                    lbmp_str = (row.get("LBMP ($/MWHr)") or "").strip()
                    val = float(lbmp_str)
                    if not math.isfinite(val):
                        raise ValueError(f"Non-finite LBMP in {fname}/{cname}: {row}")
                    zone_records[zone].append((ts, val))
                    if zone == NYISO_ZONES[0]:
                        day_str = ts.split(" ")[0]
                        daily_hour_counts[day_str] += 1

    # Verify all 11 zones have identical length == 8760 and identical timestamp sequences
    ref_ts = [ts for ts, _ in zone_records[NYISO_ZONES[0]]]
    if len(ref_ts) != EXPECTED_HOURS:
        raise RuntimeError(
            f"Expected {EXPECTED_HOURS} hours for {NYISO_ZONES[0]}, got {len(ref_ts)}"
        )

    prices = np.empty((len(NYISO_ZONES), EXPECTED_HOURS), dtype=np.float64)
    for zi, z in enumerate(NYISO_ZONES):
        recs = zone_records[z]
        if len(recs) != EXPECTED_HOURS:
            raise RuntimeError(f"Zone {z} has {len(recs)} hours, expected {EXPECTED_HOURS}")
        z_ts = [ts for ts, _ in recs]
        if z_ts != ref_ts:
            raise RuntimeError(f"Timestamp sequence mismatch between {NYISO_ZONES[0]} and {z}")
        prices[zi, :] = [v for _, v in recs]

    # Verify DST anomalies explicitly
    dst_23_days = sorted(d for d, c in daily_hour_counts.items() if c == 23)
    dst_25_days = sorted(d for d, c in daily_hour_counts.items() if c == 25)
    other_days = {d: c for d, c in daily_hour_counts.items() if c not in (23, 24, 25)}
    if other_days:
        raise RuntimeError(f"Unexpected daily hour counts: {other_days}")

    # Check repeated timestamp count (fall-back DST hour)
    ts_counts = Counter(ref_ts)
    repeated_ts = sorted(ts for ts, c in ts_counts.items() if c > 1)

    zone_stats: Dict[str, Dict] = {}
    for zi, z in enumerate(NYISO_ZONES):
        p = prices[zi]
        neg_mask = p < 0.0
        zone_stats[z] = {
            "hours": int(p.size),
            "mean_usd_mwh": round(float(np.mean(p)), 4),
            "std_usd_mwh": round(float(np.std(p, ddof=0)), 4),
            "min_usd_mwh": round(float(np.min(p)), 4),
            "p05_usd_mwh": round(float(np.percentile(p, 5)), 4),
            "median_usd_mwh": round(float(np.median(p)), 4),
            "p95_usd_mwh": round(float(np.percentile(p, 95)), 4),
            "max_usd_mwh": round(float(np.max(p)), 4),
            "neg_price_hours": int(np.sum(neg_mask)),
            "neg_price_share_pct": round(100.0 * float(np.mean(neg_mask)), 4),
            "sub_neg10_hours": int(np.sum(p < -10.0)),
            "zero_or_neg_hours": int(np.sum(p <= 0.0)),
        }

    summary = {
        "source": "New York Independent System Operator (NYISO) Day-Ahead Market (DAM) Zonal LBMP",
        "source_index_url": "https://mis.nyiso.com/public/P-2Alist.htm",
        "source_base_url": NYISO_BASE_URL,
        "calendar_year": YEAR,
        "daily_csv_files_parsed": total_csv_files,
        "num_zones": len(NYISO_ZONES),
        "hours_per_zone": EXPECTED_HOURS,
        "total_zone_hours": int(prices.size),
        "dst_spring_forward_23h_days": dst_23_days,
        "dst_fall_back_25h_days": dst_25_days,
        "repeated_dst_timestamps": repeated_ts,
        "total_negative_zone_hours": int(np.sum(prices < 0.0)),
        "global_min_lbmp_usd_mwh": round(float(np.min(prices)), 4),
        "global_max_lbmp_usd_mwh": round(float(np.max(prices)), 4),
        "zones": zone_stats,
    }
    return ref_ts, prices, summary


def fetch_and_pin(force: bool = False) -> int:
    zip_entries = download_months(force=force)
    timestamps, prices, summary = parse_nyiso_zips(zip_entries)

    # Write normalized CSV (deterministic LF line endings)
    with CSV_OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["hour_idx", "timestamp", "zone", "lbmp_usd_mwh"])
        for zi, z in enumerate(NYISO_ZONES):
            row_prices = prices[zi]
            for h in range(EXPECTED_HOURS):
                writer.writerow([h, timestamps[h], z, f"{row_prices[h]:.6f}"])

    # Write NPZ archive (deterministic uncompressed npz)
    np.savez(
        NPZ_OUT,
        zones=np.array(NYISO_ZONES, dtype="<U8"),
        timestamps=np.array(timestamps, dtype="<U20"),
        prices=prices,
    )

    # Write summary JSON
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Build immutable manifest
    manifest_files = []
    for fname, zpath, url in zip_entries:
        rel = zpath.relative_to(REPO_ROOT).as_posix()
        manifest_files.append(
            {
                "path": rel,
                "role": "raw_nyiso_zip",
                "url": url,
                "bytes": zpath.stat().st_size,
                "sha256": sha256_file(zpath),
            }
        )
    for out_path, role in [
        (CSV_OUT, "derived_normalized_csv"),
        (NPZ_OUT, "derived_price_matrix_npz"),
        (SUMMARY_OUT, "derived_summary_json"),
    ]:
        rel = out_path.relative_to(REPO_ROOT).as_posix()
        manifest_files.append(
            {
                "path": rel,
                "role": role,
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
            }
        )

    manifest = {
        "schema_version": 1,
        "dataset": "NYISO 2025 Day-Ahead Market (DAM) Hourly Zonal LBMP",
        "source_index_url": "https://mis.nyiso.com/public/P-2Alist.htm",
        "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zones": NYISO_ZONES,
        "hours_per_zone": EXPECTED_HOURS,
        "total_zone_hours": int(prices.size),
        "files": manifest_files,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote manifest with {len(manifest_files)} pinned files to {MANIFEST_PATH}")
    return verify_manifest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify pinned NYISO 2025 DAM LBMP data.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify",
        action="store_true",
        default=True,
        help="Read-only SHA-256 verification against data/manifest.json (default).",
    )
    group.add_argument(
        "--fetch",
        action="store_true",
        help="Download NYISO 2025 monthly ZIPs, parse, and regenerate data/manifest.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --fetch, re-download existing raw ZIPs.",
    )
    args = parser.parse_args()
    if args.fetch:
        return fetch_and_pin(force=args.force)
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
