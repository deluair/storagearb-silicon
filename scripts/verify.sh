#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
# Hardened zero-rework verification gate suite for storagearb-silicon.
# Self-contained: zero external dotfile dependencies, fail-closed on every gate.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [ -z "${PYTHON:-}" ]; then
    PYTHON="python3"
    if ! "$PYTHON" -c "import numpy, scipy" >/dev/null 2>&1; then
        for cand in /usr/local/bin/python3 /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.14 /usr/bin/python3; do
            if [ -x "$cand" ] && "$cand" -c "import numpy, scipy" >/dev/null 2>&1; then
                PYTHON="$cand"
                break
            fi
        done
    fi
fi

echo "=== [Gate 1/6] Data Manifest Read-Only & Raw-ZIP-to-NPZ Verification ==="
"$PYTHON" scripts/fetch_data.py --verify

echo "=== [Gate 2/6] Emit & Inspect Raw ARM64+NEON Mach-O Binary ==="
"$PYTHON" src/emit_storagearb_arm64.py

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

"$PYTHON" - <<'PY'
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
bad_x29 = [ln for ln in lines if re.search(r"\b[xw]29\b|\bfp\b", ln)]
# Strict SP check: only allow SP in stack adjust (sub/add sp, sp, #imm),
# stack address calc (add xN, sp, #imm / mov xN, sp), or stack load/store ([sp, #imm] / [sp]).
allowed_sp = re.compile(
    r"\t(?:sub|add)\tsp,\s*sp,\s*#0x[0-9a-f]+$"
    r"|\tadd\tx[0-9]+,\s*sp,\s*#0x[0-9a-f]+$"
    r"|\tmov\tx[0-9]+,\s*sp$"
    r"|\t(?:ldr|str|ldrh|strh)\t(?:[xw][0-9]+|[xw]zr),\s*\[sp(?:,\s*#0x[0-9a-f]+)?\]$"
)
bad_sp = [ln for ln in lines if re.search(r"\bsp\b", ln) and not allowed_sp.search(ln)]
neon_2d = [ln for ln in lines if ".2d" in ln]
neon_16b = [ln for ln in lines if ".16b" in ln]
if bad_undef:
    sys.exit(f"FAIL: invalid/undefined opcodes: {bad_undef[:5]}")
if bad_x18:
    sys.exit(f"FAIL: forbidden x18/w18 register usage: {bad_x18[:5]}")
if bad_x29:
    sys.exit(f"FAIL: forbidden x29/w29/fp register clobber: {bad_x29[:5]}")
if bad_sp:
    sys.exit(f"FAIL: suspicious SP usage: {bad_sp[:5]}")
if len(neon_2d) < 20:
    sys.exit(f"FAIL: insufficient genuine NEON .2d opcodes ({len(neon_2d)})")
print(
    f"PASS: otool -tvj scan clean ({len(lines)} instructions, "
    f"{len(neon_2d)} .2d NEON opcodes, {len(neon_16b)} .16b vector opcodes, "
    f"0 invalid, 0 x18, 0 x29, 0 SP misuse)"
)
PY

echo "=== [Gate 3/6] Compile Matched Scalar-C and NEON-C Baselines ==="
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
    baselines/c/storagearb_c.c -o baselines/c/storagearb_c -lm
clang -O3 -mcpu=native -Wall -Wextra -Werror \
    baselines/c/storagearb_c_simd.c -o baselines/c/storagearb_c_simd -lm
echo "PASS: compiled Scalar-C and NEON-C cleanly with -O3 -mcpu=native -Wall -Wextra -Werror"

echo "=== [Gate 4/6] Deterministic Exit Codes (0..13), Security Guards & Oracle Verification ==="
"$PYTHON" tests/test_suite.py

echo "=== [Gate 5/6] Privacy, Hygiene & Repo Policy Checks (All Files Including verify.sh) ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows directory must not exist" >&2
    exit 1
fi
"$PYTHON" - <<'PY'
import os, pathlib, re, sys

root = pathlib.Path(".")
# Construct patterns programmatically so this script itself can be scanned with zero exemptions.
email_pat = r"[A-Za-z0-9._%+-]+" + chr(64) + r"(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
users_pat = chr(47) + "Users" + chr(47)
home_pat = chr(47) + "home" + chr(47) + r"[a-zA-Z0-9._-]+" + chr(47)
dotf_pat = r"(?:\$HOME|~)" + chr(47) + "dot" + "files"
forbidden_patterns = [
    (email_pat, "non-noreply email"),
    (users_pat, "private macOS home path"),
    (home_pat, "private Linux home path"),
    (dotf_pat, "external dotfiles reference"),
]
extra_hosts = os.environ.get("PRIVATE_HOST_REGEX", "").strip()
if extra_hosts:
    forbidden_patterns.append((extra_hosts, "private host name"))

skip_dirs = {".git", "__pycache__", "assets"}
skip_exts = {".zip", ".npz", ".png", ".jpg", ".bin", ".pyc"}
errors = []
scanned = 0
for p in sorted(root.rglob("*")):
    if any(part in skip_dirs for part in p.parts):
        continue
    if not p.is_file() or p.suffix in skip_exts or p.as_posix() in (
        "dist/storagearb_arm64",
        "baselines/c/storagearb_c",
        "baselines/c/storagearb_c_simd",
    ):
        continue
    scanned += 1
    raw = p.read_bytes()
    if b"\r\n" in raw:
        errors.append(f"CRLF line endings in {p}")
    text = raw.decode("utf-8", errors="ignore")
    for pat, label in forbidden_patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            errors.append(f"{label} ({m.group(0)!r}) in {p}")
if errors:
    for e in errors:
        print("FAIL:", e, file=sys.stderr)
    sys.exit(1)
print(
    f"PASS: scanned {scanned} text files (including scripts/verify.sh): "
    f"zero personal emails, zero private paths, zero dotfiles refs, zero CRLF, zero .github/workflows"
)
PY

echo "=== [Gate 6/6] Benchmark Receipt, README & Chart Integrity Check ==="
"$PYTHON" - <<'PY'
import hashlib, json, pathlib, struct, sys

bench_path = pathlib.Path("data/benchmark_results.json")
readme_path = pathlib.Path("README.md")
if not bench_path.is_file():
    sys.exit("FAIL: data/benchmark_results.json missing (run scripts/benchmark.py)")
data = json.loads(bench_path.read_text(encoding="utf-8"))
readme = readme_path.read_text(encoding="utf-8")

# 1. Verify ALL 3 live binary SHA-256 hashes match the benchmark receipt
for key in ("arm64_neon", "neon_c_o3", "scalar_c_o3_novec"):
    bmeta = data["binaries"][key]
    bp = pathlib.Path(bmeta["path"])
    if not bp.is_file():
        sys.exit(f"FAIL: missing binary {bp}")
    live_sha = hashlib.sha256(bp.read_bytes()).hexdigest()
    if live_sha != bmeta["sha256"]:
        sys.exit(f"FAIL: {key} SHA-256 mismatch (live={live_sha[:12]} != receipt={bmeta['sha256'][:12]})")
    if bp.stat().st_size != bmeta["bytes"]:
        sys.exit(f"FAIL: {key} byte-size mismatch")

# 2. Verify PNG and JPEG headers & decoded pixel dimensions
png_p = pathlib.Path("assets/storagearb_benchmark.png")
png_raw = png_p.read_bytes()
if not png_raw.startswith(b"\x89PNG\r\n\x1a\n") or png_raw[12:16] != b"IHDR":
    sys.exit("FAIL: assets/storagearb_benchmark.png is not a valid PNG")
pw, ph = struct.unpack(">II", png_raw[16:24])
if pw < 2000 or ph < 1400:
    sys.exit(f"FAIL: benchmark PNG dimensions too small: {pw}x{ph}")

jpg_p = pathlib.Path("assets/header.jpg")
jpg_raw = jpg_p.read_bytes()
if not (jpg_raw.startswith(b"\xff\xd8") and jpg_raw.endswith(b"\xff\xd9")):
    sys.exit("FAIL: assets/header.jpg is not a valid JPEG")
# Parse JPEG SOF0/SOF2 marker for dimensions
jw = jh = 0
pos = 2
while pos + 4 < len(jpg_raw):
    if jpg_raw[pos] != 0xFF:
        break
    marker = jpg_raw[pos + 1]
    if marker in (0xC0, 0xC2):
        jh, jw = struct.unpack(">HH", jpg_raw[pos + 5 : pos + 9])
        break
    if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
        pos += 2
    else:
        seg_len = struct.unpack(">H", jpg_raw[pos + 2 : pos + 4])[0]
        pos += 2 + seg_len
if jw < 1600 or jh < 500:
    sys.exit(f"FAIL: header JPEG dimensions too small: {jw}x{jh}")

# 3. Verify key headline receipts from data/benchmark_results.json appear verbatim in README.md
sweep = data["sweep_benchmark_1100"]
arm = sweep["arm64_neon"]
neonc = sweep["neon_c_o3"]
scalarc = sweep["scalar_c_o3_novec"]
spd = sweep["speedups_vs_arm64_kernel"]
longil_z = next(r for r in data["nyiso_2025_zones_4h_85rte_k5"] if r["zone"] == "LONGIL")
longil_8h = next(p for p in data["duration_curves_85rte_k5"]["LONGIL"] if p["duration_h"] == 8.0)
centrl_k0 = next(c for c in data["negative_price_lp_pathology"]["cases"] if c["kappa_usd_mwh"] == 0.0)

required_readme_tokens = [
    f"{data['binaries']['arm64_neon']['bytes']:,} B",
    data["binaries"]["arm64_neon"]["sha256"],
    f"{arm['kernel']['median_ms']:.2f} ms",
    f"{neonc['kernel']['median_ms']:.2f} ms",
    f"{scalarc['kernel']['median_ms']:.2f} ms",
    f"{spd['vs_neon_c_o3']:.2f}x",
    f"{spd['vs_scalar_c_o3_novec']:.2f}x",
    f"${longil_z['dp_s101_rev_kw_yr']:.2f}",
    f"${longil_8h['rev_kw_yr']:.2f}",
    f"{centrl_k0['lp_sim_cd_excess_import_mwh']:.5f} MWh",
]
missing = [tok for tok in required_readme_tokens if tok not in readme]
if missing:
    sys.exit(f"FAIL: README.md out of sync with data/benchmark_results.json; missing tokens: {missing}")

print(
    f"PASS: all 3 binary SHA-256s verified, charts decoded "
    f"(PNG {pw}x{ph}, JPG {jw}x{jh}), and README matches JSON receipt"
)
PY

echo "=== ALL 6 VERIFICATION GATES PASSED 100% ==="
