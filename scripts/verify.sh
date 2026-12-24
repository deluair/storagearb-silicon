#!/usr/bin/env bash
# Hardened zero-rework verification gate suite for storagearb-silicon.
# Self-contained: zero external dotfile dependencies, fail-closed on every gate.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [Gate 1/6] Data Manifest Read-Only Verification ==="
python3 scripts/fetch_data.py --verify

echo "=== [Gate 2/6] Emit & Inspect Raw ARM64+NEON Mach-O Binary ==="
python3 src/emit_storagearb_arm64.py

BIN="dist/storagearb_arm64"
SIZE="$(stat -f%z "$BIN")"
echo "Binary size: ${SIZE} bytes (limit: 65536)"
if [ "$SIZE" -gt 65536 ]; then
    echo "FAIL: $BIN exceeds 65,536 bytes ($SIZE)" >&2
    exit 1
fi

NM_OUT="$(nm -u "$BIN" 2>&1)"
if [ -n "$NM_OUT" ]; then
    echo "FAIL: nm -u is non-empty:" >&2
    echo "$NM_OUT" >&2
    exit 1
fi
echo "PASS: nm -u empty (rc=0)"

OTOOL_L="$(otool -L "$BIN" | tail -n +2 | tr -d '[:space:]')"
if [ -n "$OTOOL_L" ]; then
    echo "FAIL: unexpected dylib dependency:" >&2
    otool -L "$BIN" >&2
    exit 1
fi
echo "PASS: otool -L zero dylibs"

codesign -vvv "$BIN"

python3 - <<'PY'
import re, subprocess, sys

dis = subprocess.run(
    ["otool", "-tvj", "dist/storagearb_arm64"],
    capture_output=True, text=True, check=True,
).stdout
lines = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
if len(lines) < 100:
    sys.exit(f"FAIL: suspiciously short disassembly ({len(lines)} instructions)")
bad_undef = [ln for ln in lines if ".long" in ln or "udf" in ln or "unknown" in ln.lower()]
bad_x18 = [ln for ln in lines if re.search(r"\b[xw]18\b", ln)]
bad_sp = [
    ln for ln in lines
    if re.search(r"\bsp\b", ln)
    and not re.search(r"\b(sub|add|ldr|str|mov)\b.*\bsp\b", ln)
]
neon_2d = [ln for ln in lines if ".2d" in ln]
neon_16b = [ln for ln in lines if ".16b" in ln]
if bad_undef:
    sys.exit(f"FAIL: invalid/undefined opcodes: {bad_undef[:5]}")
if bad_x18:
    sys.exit(f"FAIL: forbidden x18/w18 register usage: {bad_x18[:5]}")
if bad_sp:
    sys.exit(f"FAIL: suspicious SP usage: {bad_sp[:5]}")
if len(neon_2d) < 20:
    sys.exit(f"FAIL: insufficient genuine NEON .2d opcodes ({len(neon_2d)})")
print(
    f"PASS: otool -tvj scan clean ({len(lines)} instructions, "
    f"{len(neon_2d)} .2d NEON opcodes, {len(neon_16b)} .16b vector opcodes, "
    f"0 invalid, 0 x18, 0 SP misuse)"
)
PY

echo "=== [Gate 3/6] Compile Matched Scalar-C and NEON-C Baselines ==="
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    baselines/c/storagearb_c.c -o baselines/c/storagearb_c -lm
clang -O3 -Wall -Wextra -Werror \
    baselines/c/storagearb_c_simd.c -o baselines/c/storagearb_c_simd -lm
echo "PASS: compiled Scalar-C and NEON-C cleanly with -Wall -Wextra -Werror"

echo "=== [Gate 4/6] Deterministic Exit Codes, Security Guards & Oracle Verification ==="
python3 tests/test_suite.py

echo "=== [Gate 5/6] Privacy, Hygiene & Repo Policy Checks ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows directory must not exist" >&2
    exit 1
fi
python3 - <<'PY'
import pathlib, re, sys

root = pathlib.Path(".")
forbidden_patterns = [
    (r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "non-noreply email"),
    (r"/Users/", "private /Users/ path"),
    (r"\$HOME/dotfiles|~/dotfiles", "dotfiles reference"),
    (r"\b(dulalm4|dulalm5|agentbox|agentbox2|agentbox3|macmini)\b", "private machine name"),
]
skip_dirs = {".git", "__pycache__", "assets"}
skip_exts = {".zip", ".npz", ".png", ".jpg", ".bin", ".pyc"}
errors = []
for p in sorted(root.rglob("*")):
    if any(part in skip_dirs for part in p.parts):
        continue
    if not p.is_file() or p.suffix in skip_exts or p.as_posix() in (
        "dist/storagearb_arm64",
        "baselines/c/storagearb_c",
        "baselines/c/storagearb_c_simd",
    ):
        continue
    raw = p.read_bytes()
    if b"\r\n" in raw:
        errors.append(f"CRLF line endings in {p}")
    text = raw.decode("utf-8", errors="ignore")
    # Do not flag regex definitions inside verify.sh itself
    if p.as_posix() == "scripts/verify.sh":
        continue
    for pat, label in forbidden_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            errors.append(f"{label} ({m.group(0)!r}) in {p}")
if errors:
    for e in errors:
        print("FAIL:", e, file=sys.stderr)
    sys.exit(1)
print("PASS: zero personal emails, zero private paths/hosts, zero dotfiles refs, zero CRLF, zero .github/workflows")
PY

echo "=== [Gate 6/6] Benchmark Receipt & Chart Consistency Check ==="
python3 - <<'PY'
import hashlib, json, pathlib, sys

bench_path = pathlib.Path("data/benchmark_results.json")
if not bench_path.is_file():
    sys.exit("FAIL: data/benchmark_results.json missing (run scripts/benchmark.py)")
data = json.loads(bench_path.read_text(encoding="utf-8"))
bin_path = pathlib.Path("dist/storagearb_arm64")
live_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
rec_sha = data["binaries"]["arm64_neon"]["sha256"]
if live_sha != rec_sha:
    sys.exit(f"FAIL: binary SHA-256 mismatch (live={live_sha[:12]} != receipt={rec_sha[:12]})")
for asset in ("assets/storagearb_benchmark.png", "assets/header.jpg"):
    ap = pathlib.Path(asset)
    if not ap.is_file() or ap.stat().st_size < 10_000:
        sys.exit(f"FAIL: missing or invalid chart asset {asset}")
print(f"PASS: benchmark receipt matches live binary SHA-256 ({live_sha[:16]}...) and charts verified")
PY

echo "=== ALL 6 VERIFICATION GATES PASSED 100% ==="
