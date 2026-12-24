#!/usr/bin/env python3
"""Fetch and verify real NYISO 2025 Day-Ahead Market (DAM) Hourly Zonal LBMP data.

Default mode is read-only `--verify`, which fails closed if `data/manifest.json`
is missing, empty, malformed, contains duplicate/missing/unexpected paths, has
any byte-size or SHA-256 mismatch, or if `data/nyiso_2025_prices.npz` disagrees
with the raw NYISO monthly ZIP archives.

Pass `--fetch` explicitly to download the 12 official monthly ZIP archives from
`https://mis.nyiso.com/public/csv/damlbmp/` and derive CSV/NPZ/summary files.
Existing `data/manifest.json` pins are NEVER silently overwritten unless
`--update-manifest` is explicitly passed.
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


def expected_manifest_paths() -> set[str]:
    paths = {f"data/raw/{fname}" for fname in MONTHS}
    paths.update(
        {
            "data/nyiso_2025_lbmp.csv",
            "data/nyiso_2025_prices.npz",
            "data/nyiso_2025_summary.json",
        }
    )
    return paths


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path: Path = MANIFEST_PATH, reparse_zips: bool = True) -> int:
    if not manifest_path.is_file():
        print(f"ERROR: manifest missing: {manifest_path}", file=sys.stderr)
        return 1
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: failed to parse manifest: {exc}", file=sys.stderr)
        return 1

    files = manifest.get("files")
    if not isinstance(files, list) or len(files) == 0:
        print("ERROR: manifest 'files' list is missing or empty", file=sys.stderr)
        return 1

    expected = expected_manifest_paths()
    seen_paths: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            print(f"ERROR: malformed manifest entry: {entry}", file=sys.stderr)
            return 1
        rel = entry.get("path")
        want_sha = entry.get("sha256")
        want_size = entry.get("bytes")
        if not isinstance(rel, str) or not rel or not isinstance(want_sha, str) or not want_sha:
            print(f"ERROR: malformed manifest entry: {entry}", file=sys.stderr)
            return 1
        if not isinstance(want_size, int) or want_size <= 0:
            print(f"ERROR: invalid byte size in manifest entry: {entry}", file=sys.stderr)
            return 1
        if rel in seen_paths:
            print(f"ERROR: duplicate path in manifest: {rel}", file=sys.stderr)
            return 1
        seen_paths.add(rel)

    if seen_paths != expected:
        missing = sorted(expected - seen_paths)
        extra = sorted(seen_paths - expected)
        print(
            f"ERROR: manifest path set mismatch (missing={missing}, unexpected={extra})",
            file=sys.stderr,
        )
        return 1

    checked = 0
    for entry in files:
        rel = entry["path"]
        want_sha = entry["sha256"]
        want_size = entry["bytes"]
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

    # Verify NPZ matrix dimensions, finiteness, and exact match to raw NYISO ZIPs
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

    if reparse_zips:
        zip_entries = [(fname, RAW_DIR / fname, f"{NYISO_BASE_URL}/{fname}") for fname in MONTHS]
        ref_ts, reparsed_prices, _ = parse_nyiso_zips(zip_entries)
        if not np.array_equal(prices, reparsed_prices):
            print("ERROR: NPZ prices do not match re-parsed raw NYISO ZIPs", file=sys.stderr)
            return 1
        npz_ts = [str(t) for t in arr["timestamps"].tolist()]
        if npz_ts != ref_ts:
            print("ERROR: NPZ timestamps do not match re-parsed raw NYISO ZIPs", file=sys.stderr)
            return 1

    print(
        f"OK: verified exact {checked} unique pinned files in data/manifest.json "
        f"({len(NYISO_ZONES)} zones x {EXPECTED_HOURS} hours = {prices.size:,} zone-hours; "
        f"raw-ZIP-to-NPZ bit-exact)"
    )
    return 0


def download_months(force: bool = False) -> list[tuple[str, Path, str]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: list[tuple[str, Path, str]] = []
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


def parse_nyiso_zips(zip_entries: list[tuple[str, Path, str]]) -> tuple[list[str], np.ndarray, dict]:
    zone_set = set(NYISO_ZONES)
    zone_records: dict[str, list[tuple[str, float]]] = {z: [] for z in NYISO_ZONES}
    daily_hour_counts: Counter = Counter()
    total_csv_files = 0

    for fname, zpath, _url in zip_entries:
        with zipfile.ZipFile(zpath, "r") as zf:
            csv_names = sorted(n for n in zf.namelist() if n.lower().endswith(".csv"))
            for cname in csv_names:
                total_csv_files += 1
                raw_text = zf.read(cname).decode("utf-8-sig")
                reader = csv.DictReader(io.StringIO(raw_text))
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

    dst_23_days = sorted(d for d, c in daily_hour_counts.items() if c == 23)
    dst_25_days = sorted(d for d, c in daily_hour_counts.items() if c == 25)
    other_days = {d: c for d, c in daily_hour_counts.items() if c not in (23, 24, 25)}
    if other_days:
        raise RuntimeError(f"Unexpected daily hour counts: {other_days}")

    ts_counts = Counter(ref_ts)
    repeated_ts = sorted(ts for ts, c in ts_counts.items() if c > 1)

    zone_stats: dict[str, dict] = {}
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


def fetch_and_pin(force: bool = False, update_manifest: bool = False) -> int:
    zip_entries = download_months(force=force)
    timestamps, prices, summary = parse_nyiso_zips(zip_entries)

    with CSV_OUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["hour_idx", "timestamp", "zone", "lbmp_usd_mwh"])
        for zi, z in enumerate(NYISO_ZONES):
            row_prices = prices[zi]
            for h in range(EXPECTED_HOURS):
                writer.writerow([h, timestamps[h], z, f"{row_prices[h]:.6f}"])

    np.savez(
        NPZ_OUT,
        zones=np.array(NYISO_ZONES, dtype="<U8"),
        timestamps=np.array(timestamps, dtype="<U20"),
        prices=prices,
    )

    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if MANIFEST_PATH.is_file() and not update_manifest:
        print("Existing data/manifest.json preserved (pass --update-manifest to re-pin).")
        return verify_manifest()

    manifest_files = []
    for _fname, zpath, url in zip_entries:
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
        "fetched_utc": datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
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
        help="Read-only SHA-256 and raw-ZIP-to-NPZ verification against data/manifest.json (default).",
    )
    group.add_argument(
        "--fetch",
        action="store_true",
        help="Download NYISO 2025 monthly ZIPs and derive CSV/NPZ/summary.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="With --fetch, re-download existing raw ZIPs.",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="With --fetch, explicitly overwrite data/manifest.json with new SHA-256 pins.",
    )
    args = parser.parse_args()
    if args.fetch:
        return fetch_and_pin(force=args.force, update_manifest=args.update_manifest)
    return verify_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
