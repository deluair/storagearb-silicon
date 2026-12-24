#!/usr/bin/env python3
"""Raw Python-emitted Apple Silicon AArch64+NEON Mach-O binary generator.

Emits `dist/storagearb_arm64`: a standalone, zero-dylib, zero-libc/libm
Apple Silicon Mach-O executable that solves exact Bellman backward-induction
Dynamic Programming for grid-scale battery energy storage arbitrage using a
2-wide NEON `.2d` separable Van Herk / Gil-Werman O(T*S) sliding-window kernel.

Hardened invariants:
- ZERO libc/libm/libSystem imports (`nm -u` empty with rc=0, `otool -L` empty).
- NEVER uses platform-reserved `x18` or frame-pointer `x29`; strict SP vs XZR/WZR separation.
- Copies regular-file input into private anonymous memory before validation (no live file mmap).
- Validates header zero-padding bytes (`40..64`), IEEE-754 finiteness (0x7FF mask) on inputs and
  post-compute outputs, overflow-safe step-limit clamping, and terminal SoC reachability.
- TOCTOU-free `(st_dev, st_ino)` aliasing guard: opens output WITHOUT `O_TRUNC`, `fstat64`s the
  opened fd (fail-closed), compares `(st_dev, st_ino)` against input fd, then `ftruncate(fd, 0)`.
- Live `CNTFRQ_EL0` and `CNTVCT_EL0` (with `isb`) hardware cycle timing matching C boundaries.
- Deterministic exit codes 0..13 matching `scripts/io_format.py`.
"""
from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DIST_BIN = REPO_ROOT / "dist" / "storagearb_arm64"

# General-purpose register validator: NEVER allow x18 (Darwin platform reg), x29 (FP), or reg 31
def _gp(r: int) -> int:
    if not (0 <= r <= 30) or r in (18, 29):
        raise ValueError(f"Invalid GP register x{r} (x18, x29, and reg 31 forbidden)")
    return r


def _gp_or_zr(r: int) -> int:
    if not (0 <= r <= 31) or r in (18, 29):
        raise ValueError(f"Invalid GP/ZR register {r}")
    return r


def _vec(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid NEON/FP register v{v}")
    return v


XZR = 31
SP = 31

COND = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "lt": 0xB,
    "gt": 0xC,
    "le": 0xD,
    "al": 0xE,
}


class AArch64Assembler:
    """Minimal, strict, type-checked AArch64 + NEON `.2d` instruction emitter."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self.fixups: list[tuple[int, str, str, int]] = []  # (idx, kind, label, extra)

    def pc(self) -> int:
        return len(self.words)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = len(self.words)

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    # --- Data processing (register / immediate) ---
    def mov_reg(self, rd: int, rm: int) -> None:
        # orr xd, xzr, xm
        self.emit(0xAA0003E0 | (_gp(rm) << 16) | _gp(rd))

    def mov_sp_to(self, rd: int) -> None:
        # add xd, sp, #0
        self.emit(0x910003E0 | _gp(rd))

    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        if shift not in (0, 16, 32, 48):
            raise ValueError(f"Invalid movz shift {shift}")
        hw = shift // 16
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gp(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        if shift not in (0, 16, 32, 48):
            raise ValueError(f"Invalid movk shift {shift}")
        hw = shift // 16
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gp(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        if shift not in (0, 16, 32, 48):
            raise ValueError(f"Invalid movn shift {shift}")
        hw = shift // 16
        self.emit(0x92800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gp(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        u = val & 0xFFFFFFFFFFFFFFFF
        if u == 0xFFFFFFFFFFFFFFFF:
            self.movn(rd, 0, 0)
            return
        chunks = [(u >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for i, c in enumerate(chunks):
            if c != 0 or (i == 0 and all(x == 0 for x in chunks)):
                if first:
                    self.movz(rd, c, i * 16)
                    first = False
                else:
                    self.movk(rd, c, i * 16)

    def mov_f64_const(self, vd: int, xtmp: int, val: float) -> None:
        bits = struct.unpack("<Q", struct.pack("<d", val))[0]
        if bits == 0:
            self.fmov_d_xzr(vd)
        else:
            self.mov_imm64(xtmp, bits)
            self.fmov_d_x(vd, xtmp)

    def add_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF
        self.emit(0x91000000 | (imm12 << 10) | (_gp(rn) << 5) | _gp(rd))

    def sub_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xD1000000 | (imm12 << 10) | (_gp(rn) << 5) | _gp(rd))

    def add_sp_imm(self, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF and imm12 % 16 == 0
        self.emit(0x910003FF | (imm12 << 10))

    def sub_sp_imm(self, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF and imm12 % 16 == 0
        self.emit(0xD10003FF | (imm12 << 10))

    def add_from_sp(self, rd: int, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF
        self.emit(0x910003E0 | (imm12 << 10) | _gp(rd))

    def add_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (_gp(rm) << 16) | (lsl << 10) | (_gp(rn) << 5) | _gp(rd))

    def sub_reg(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl <= 63
        self.emit(0xCB000000 | (_gp(rm) << 16) | (lsl << 10) | (_gp(rn) << 5) | _gp(rd))

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def orr_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0xAA000000 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        immr = (-shift) % 64
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_gp(rn) << 5) | _gp(rd))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(0xD340FC00 | (shift << 16) | (_gp(rn) << 5) | _gp(rd))

    def mul(self, rd: int, rn: int, rm: int) -> None:
        # madd rd, rn, rm, xzr
        self.emit(0x9B007C00 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B000000 | (_gp(rm) << 16) | (_gp(ra) << 10) | (_gp(rn) << 5) | _gp(rd))

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B008000 | (_gp(rm) << 16) | (_gp(ra) << 10) | (_gp(rn) << 5) | _gp(rd))

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rd))

    def cmp_reg(self, rn: int, rm: int) -> None:
        self.emit(0xEB00001F | (_gp(rm) << 16) | (_gp(rn) << 5))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF100001F | (imm12 << 10) | (_gp(rn) << 5))

    def cmp_w_reg(self, rn: int, rm: int) -> None:
        self.emit(0x6B00001F | (_gp(rm) << 16) | (_gp(rn) << 5))

    def cmp_w_imm(self, rn: int, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF
        self.emit(0x7100001F | (imm12 << 10) | (_gp(rn) << 5))

    def tst_imm_bit0(self, rn: int) -> None:
        # ands xzr, rn, #1  (N=1, immr=0, imms=0)
        self.emit(0xF240001F | (_gp(rn) << 5))

    def csel(self, rd: int, rn: int, rm: int, cond: str) -> None:
        self.emit(
            0x9A800000 | (_gp_or_zr(rm) << 16) | (COND[cond] << 12) | (_gp_or_zr(rn) << 5) | _gp(rd)
        )

    # --- Branches ---
    def b(self, label: str) -> None:
        self.fixups.append((len(self.words), "b26", label, 0))
        self.emit(0x14000000)

    def bl(self, label: str) -> None:
        self.fixups.append((len(self.words), "bl26", label, 0))
        self.emit(0x94000000)

    def b_cond(self, cond: str, label: str) -> None:
        self.fixups.append((len(self.words), "b19", label, COND[cond]))
        self.emit(0x54000000 | COND[cond])

    def cbz(self, rt: int, label: str) -> None:
        self.fixups.append((len(self.words), "cb19", label, _gp(rt)))
        self.emit(0xB4000000 | _gp(rt))

    def cbnz(self, rt: int, label: str) -> None:
        self.fixups.append((len(self.words), "cb19", label, _gp(rt)))
        self.emit(0xB5000000 | _gp(rt))

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    # --- Loads & Stores (GP) ---
    def ldr_x_uoff(self, rt: int, rn: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xF9400000 | ((byte_off // 8) << 10) | (_gp(rn) << 5) | _gp(rt))

    def str_x_uoff(self, rt: int, rn: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xF9000000 | ((byte_off // 8) << 10) | (_gp(rn) << 5) | _gp_or_zr(rt))

    def ldr_x_sp(self, rt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xF94003E0 | ((byte_off // 8) << 10) | _gp(rt))

    def str_x_sp(self, rt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xF90003E0 | ((byte_off // 8) << 10) | _gp_or_zr(rt))

    def ldr_w_uoff(self, rt: int, rn: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 4 == 0 and (byte_off // 4) <= 0xFFF
        self.emit(0xB9400000 | ((byte_off // 4) << 10) | (_gp(rn) << 5) | _gp(rt))

    def str_w_uoff(self, rt: int, rn: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 4 == 0 and (byte_off // 4) <= 0xFFF
        self.emit(0xB9000000 | ((byte_off // 4) << 10) | (_gp(rn) << 5) | _gp_or_zr(rt))

    def ldr_w_sp(self, rt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 4 == 0 and (byte_off // 4) <= 0xFFF
        self.emit(0xB94003E0 | ((byte_off // 4) << 10) | _gp(rt))

    def ldrh_w_sp(self, rt: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 2 == 0 and (byte_off // 2) <= 0xFFF
        self.emit(0x794003E0 | ((byte_off // 2) << 10) | _gp(rt))

    def ldr_x_idx_lsl3(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xF8607800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rt))

    def strh_idx_lsl1(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0x78207800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rt))

    def ldrsh_x_idx_lsl1(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0x78A07800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _gp(rt))

    # --- Loads & Stores (Scalar D & 128-bit NEON Q) ---
    def ldr_d_uoff(self, vt: int, rn: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xFD400000 | ((byte_off // 8) << 10) | (_gp(rn) << 5) | _vec(vt))

    def str_d_uoff(self, vt: int, rn: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 8 == 0 and (byte_off // 8) <= 0xFFF
        self.emit(0xFD000000 | ((byte_off // 8) << 10) | (_gp(rn) << 5) | _vec(vt))

    def ldr_d_idx_lsl3(self, vt: int, rn: int, rm: int) -> None:
        self.emit(0xFC607800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _vec(vt))

    def str_d_idx_lsl3(self, vt: int, rn: int, rm: int) -> None:
        self.emit(0xFC207800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _vec(vt))

    def ldr_q_idx_lsl4(self, vt: int, rn: int, rm: int) -> None:
        self.emit(0x3CE07800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _vec(vt))

    def str_q_idx_lsl4(self, vt: int, rn: int, rm: int) -> None:
        self.emit(0x3CA07800 | (_gp(rm) << 16) | (_gp(rn) << 5) | _vec(vt))

    def ldr_q_uoff(self, vt: int, rn: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 16 == 0 and (byte_off // 16) <= 0xFFF
        self.emit(0x3DC00000 | ((byte_off // 16) << 10) | (_gp(rn) << 5) | _vec(vt))

    def str_q_uoff(self, vt: int, rn: int, byte_off: int) -> None:
        assert byte_off >= 0 and byte_off % 16 == 0 and (byte_off // 16) <= 0xFFF
        self.emit(0x3D800000 | ((byte_off // 16) << 10) | (_gp(rn) << 5) | _vec(vt))

    # --- Scalar FP (double) ---
    def fmov_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_gp(rn) << 5) | _vec(vd))

    def fmov_d_xzr(self, vd: int) -> None:
        self.emit(0x9E6703E0 | _vec(vd))

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (_vec(vn) << 5) | _gp(rd))

    def fmov_d_one(self, vd: int) -> None:
        self.emit(0x1E6E1000 | _vec(vd))

    def scvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E620000 | (_gp(rn) << 5) | _vec(vd))

    def fcvtms_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E700000 | (_vec(vn) << 5) | _gp(rd))

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fneg_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E614000 | (_vec(vn) << 5) | _vec(vd))

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (_vec(vm) << 16) | (_vec(vn) << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (_vec(vn) << 5))

    # --- NEON 128-bit `.2d` & `.16b` Vector Operations ---
    def dup_2d_x(self, vd: int, rn: int) -> None:
        self.emit(0x4E080C00 | (_gp(rn) << 5) | _vec(vd))

    def dup_2d_lane0(self, vd: int, vn: int) -> None:
        self.emit(0x4E080400 | (_vec(vn) << 5) | _vec(vd))

    def ins_d1_from_d0(self, vd: int, vn: int) -> None:
        self.emit(0x6E180400 | (_vec(vn) << 5) | _vec(vd))

    def ins_d0_from_x(self, vd: int, rn: int) -> None:
        self.emit(0x4E081C00 | (_gp(rn) << 5) | _vec(vd))

    def ins_d1_from_x(self, vd: int, rn: int) -> None:
        self.emit(0x4E181C00 | (_gp(rn) << 5) | _vec(vd))

    def umov_x_d0(self, rd: int, vn: int) -> None:
        self.emit(0x4E083C00 | (_vec(vn) << 5) | _gp(rd))

    def umov_x_d1(self, rd: int, vn: int) -> None:
        self.emit(0x4E183C00 | (_vec(vn) << 5) | _gp(rd))

    def mov_16b(self, vd: int, vn: int) -> None:
        self.emit(0x4EA01C00 | (_vec(vn) << 16) | (_vec(vn) << 5) | _vec(vd))

    def eor_16b_zero(self, vd: int) -> None:
        self.emit(0x6E201C00 | (_vec(vd) << 16) | (_vec(vd) << 5) | _vec(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE08400 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0CC00 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6EE0E400 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def fcmge_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60E400 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E601C00 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    def bit_16b(self, vd: int, vn: int, vm: int) -> None:
        # vd = (vm & vn) | (~vm & vd) — updates vd in-place, preserves mask vm!
        self.emit(0x6EA01C00 | (_vec(vm) << 16) | (_vec(vn) << 5) | _vec(vd))

    # --- System instructions ---
    def svc80(self) -> None:
        self.emit(0xD4001001)

    def mrs_cntfrq(self, rd: int) -> None:
        self.emit(0xD53BE000 | _gp(rd))

    def mrs_cntvct(self, rd: int) -> None:
        self.emit(0xD53BE040 | _gp(rd))

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def finalize(self) -> bytes:
        for idx, kind, label, extra in self.fixups:
            if label not in self.labels:
                raise KeyError(f"Unresolved label: {label}")
            rel = self.labels[label] - idx
            if kind in ("b26", "bl26"):
                if not (-(1 << 25) <= rel < (1 << 25)):
                    raise ValueError(f"Branch out of range for {label}: {rel}")
                base = 0x14000000 if kind == "b26" else 0x94000000
                self.words[idx] = base | (rel & 0x03FFFFFF)
            elif kind == "b19":
                if not (-(1 << 18) <= rel < (1 << 18)):
                    raise ValueError(f"Cond branch out of range for {label}: {rel}")
                self.words[idx] = 0x54000000 | ((rel & 0x7FFFF) << 5) | extra
            elif kind == "cb19":
                if not (-(1 << 18) <= rel < (1 << 18)):
                    raise ValueError(f"CBZ/CBNZ out of range for {label}: {rel}")
                op = self.words[idx] & 0xFF000000
                self.words[idx] = op | ((rel & 0x7FFFF) << 5) | extra
            else:
                raise ValueError(f"Unknown fixup kind {kind}")
        return struct.pack(f"<{len(self.words)}I", *self.words)


# Stack frame slot offsets (total frame = 512 bytes, 16-byte aligned)
OFF_ST_IN = 0          # 144 bytes
OFF_ST_OUT = 144       # 144 bytes
OFF_ARGV1 = 288
OFF_ARGV2 = 296
OFF_IN_FD = 304
OFF_IN_SIZE = 312
OFF_IN_PTR = 320
OFF_NUM_SERIES = 328
OFF_T = 336
OFF_NUM_SCEN = 344
OFF_MAX_S = 352
OFF_NUM_TRAJ = 360
OFF_PRICES_PTR = 368
OFF_SCEN_PTR = 376
OFF_SCRATCH_PTR = 384
OFF_SCRATCH_SIZE = 392
OFF_OUT_PTR = 400
OFF_OUT_SIZE = 408
OFF_CNTFRQ = 416
OFF_TOTAL_T0 = 424
OFF_KERNEL_T0 = 432
OFF_KERNEL_T1 = 440
OFF_PAIRED_BATCHES = 448
OFF_TRAJ_IDX = 456
OFF_POLICY0_PTR = 464
OFF_POLICY1_PTR = 472
OFF_CUR_SCEN_I = 480
OFF_CUR_IS_PAIR = 488
OFF_STRIDE_VEC = 496
OFF_OUT_FD = 504

# Darwin ARM64 syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MUNMAP = 73
SYS_MMAP = 197
SYS_FTRUNCATE = 201
SYS_FSTAT64 = 339

# Exit codes (matching scripts/io_format.py)
EXIT_OK = 0
EXIT_USAGE = 1
EXIT_OPEN_IN = 2
EXIT_STAT_IN = 3
EXIT_BAD_MAGIC = 4
EXIT_BAD_HEADER = 5
EXIT_SIZE_MISMATCH = 6
EXIT_NONFINITE = 7
EXIT_BAD_SCENARIO = 8
EXIT_ALIAS_IO = 9
EXIT_OPEN_OUT = 10
EXIT_MMAP_FAIL = 11
EXIT_WRITE_FAIL = 12
EXIT_INFEASIBLE = 13


def emit_program() -> bytes:
    a = AArch64Assembler()

    def exit_with(code: int) -> None:
        a.movz(0, code)
        a.b("do_exit")

    # =========================================================================
    # _main(argc=x0, argv=x1)
    # =========================================================================
    a.label("main")
    a.sub_sp_imm(512)

    # Check argc == 3
    a.cmp_imm(0, 3)
    a.b_cond("ne", "fail_usage")

    # Save argv[1] (input) and argv[2] (output)
    a.ldr_x_uoff(2, 1, 8)
    a.ldr_x_uoff(3, 1, 16)
    a.str_x_sp(2, OFF_ARGV1)
    a.str_x_sp(3, OFF_ARGV2)

    # Record live CNTFRQ_EL0 and total_t0
    a.mrs_cntfrq(4)
    a.str_x_sp(4, OFF_CNTFRQ)
    a.isb()
    a.mrs_cntvct(5)
    a.str_x_sp(5, OFF_TOTAL_T0)

    # Zero counters
    a.str_x_sp(XZR, OFF_PAIRED_BATCHES)
    a.str_x_sp(XZR, OFF_TRAJ_IDX)

    # open(argv[1], O_RDONLY=0, 0)
    a.ldr_x_sp(0, OFF_ARGV1)
    a.movz(1, 0)
    a.movz(2, 0)
    a.movz(16, SYS_OPEN)
    a.svc80()
    a.b_cond("cs", "fail_open_in")
    a.str_x_sp(0, OFF_IN_FD)

    # fstat64(in_fd, &st_in) and require regular file: (st_mode & S_IFMT) == S_IFREG
    a.add_from_sp(1, OFF_ST_IN)
    a.movz(16, SYS_FSTAT64)
    a.svc80()
    a.b_cond("cs", "fail_stat_in")

    a.ldrh_w_sp(2, OFF_ST_IN + 4)
    a.movz(3, 0xF000)
    a.and_reg(2, 2, 3)
    a.movz(3, 0x8000)
    a.cmp_reg(2, 3)
    a.b_cond("ne", "fail_stat_in")

    # Check input size: 64 <= st_in.st_size <= 0x40000000 (1 GiB)
    a.ldr_x_sp(2, OFF_ST_IN + 96)
    a.str_x_sp(2, OFF_IN_SIZE)
    a.cmp_imm(2, 64)
    a.b_cond("lt", "fail_size_mismatch")
    a.mov_imm64(3, 0x40000000)
    a.cmp_reg(2, 3)
    a.b_cond("gt", "fail_size_mismatch")

    # Copy input into private anonymous memory (MAP_PRIVATE | MAP_ANON) so external
    # concurrent modification or truncation cannot bypass validation or cause SIGBUS.
    # Keep in_fd open until after fd-based output aliasing check so inode cannot recycle.
    a.movz(0, 0)
    a.ldr_x_sp(1, OFF_IN_SIZE)
    a.movz(2, 3)               # PROT_READ | PROT_WRITE
    a.movz(3, 0x1002)          # MAP_PRIVATE | MAP_ANON
    a.movn(4, 0)               # fd = -1
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc80()
    a.b_cond("cs", "fail_mmap")
    a.str_x_sp(0, OFF_IN_PTR)
    a.mov_reg(19, 0)           # x19 = in_ptr

    a.mov_reg(20, 19)          # dst ptr
    a.ldr_x_sp(21, OFF_IN_SIZE)  # remaining bytes
    a.label("read_in_loop")
    a.cbz(21, "read_in_done")
    a.ldr_x_sp(0, OFF_IN_FD)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.movz(16, SYS_READ)
    a.svc80()
    a.b_cond("cs", "fail_stat_in")
    a.cbz(0, "fail_size_mismatch")
    a.add_reg(20, 20, 0)
    a.sub_reg(21, 21, 0)
    a.b("read_in_loop")
    a.label("read_in_done")

    # =========================================================================
    # Header Validation
    # =========================================================================
    # Magic == b"SARB0001" -> 0x3130303042524153
    a.ldr_x_uoff(1, 19, 0)
    a.mov_imm64(2, 0x3130303042524153)
    a.cmp_reg(1, 2)
    a.b_cond("ne", "fail_bad_magic")

    # version == 1, flags == 0, reserved == 0, pad[24] (bytes 40..64) == 0
    a.ldr_w_uoff(1, 19, 8)
    a.cmp_w_imm(1, 1)
    a.b_cond("ne", "fail_bad_header")
    a.ldr_w_uoff(1, 19, 12)
    a.cbnz(1, "fail_bad_header")
    a.ldr_w_uoff(1, 19, 36)
    a.cbnz(1, "fail_bad_header")
    a.ldr_x_uoff(1, 19, 40)
    a.ldr_x_uoff(2, 19, 48)
    a.orr_reg(1, 1, 2)
    a.ldr_x_uoff(2, 19, 56)
    a.orr_reg(1, 1, 2)
    a.cbnz(1, "fail_bad_header")

    # Load header fields (zero-extended 32-bit loads into 64-bit regs)
    a.ldr_w_uoff(20, 19, 16)  # num_series
    a.ldr_w_uoff(21, 19, 20)  # T
    a.ldr_w_uoff(22, 19, 24)  # num_scenarios
    a.ldr_w_uoff(23, 19, 28)  # max_S
    a.ldr_w_uoff(24, 19, 32)  # num_traj

    # Bounds:
    # 1 <= num_series <= 10000
    a.cbz(20, "fail_bad_header")
    a.movz(1, 10000)
    a.cmp_reg(20, 1)
    a.b_cond("hi", "fail_bad_header")
    # 1 <= T <= 100000
    a.cbz(21, "fail_bad_header")
    a.mov_imm64(1, 100000)
    a.cmp_reg(21, 1)
    a.b_cond("hi", "fail_bad_header")
    # 1 <= num_scenarios <= 100000
    a.cbz(22, "fail_bad_header")
    a.cmp_reg(22, 1)
    a.b_cond("hi", "fail_bad_header")
    # 2 <= max_S <= 4096
    a.cmp_imm(23, 2)
    a.b_cond("lo", "fail_bad_header")
    a.movz(1, 4096)
    a.cmp_reg(23, 1)
    a.b_cond("hi", "fail_bad_header")
    # num_traj <= num_scenarios
    a.cmp_reg(24, 22)
    a.b_cond("hi", "fail_bad_header")

    a.str_x_sp(20, OFF_NUM_SERIES)
    a.str_x_sp(21, OFF_T)
    a.str_x_sp(22, OFF_NUM_SCEN)
    a.str_x_sp(23, OFF_MAX_S)
    a.str_x_sp(24, OFF_NUM_TRAJ)

    # Overflow-checked input file size:
    # prices_count = num_series * T  (<= 10^9)
    # expected = 64 + prices_count * 8 + num_scenarios * 64
    a.mul(25, 20, 21)          # prices_count
    a.lsl_imm(2, 25, 3)        # prices_bytes
    a.lsl_imm(3, 22, 6)        # scenarios_bytes = num_scenarios * 64
    a.add_imm(4, 2, 64)
    a.add_reg(4, 4, 3)         # expected_in_size
    a.ldr_x_sp(5, OFF_IN_SIZE)
    a.cmp_reg(4, 5)
    a.b_cond("ne", "fail_size_mismatch")

    # Compute prices_ptr and scenarios_ptr
    a.add_imm(26, 19, 64)      # prices_ptr
    a.add_reg(27, 26, 2)       # scenarios_ptr = prices_ptr + prices_bytes
    a.str_x_sp(26, OFF_PRICES_PTR)
    a.str_x_sp(27, OFF_SCEN_PTR)

    # =========================================================================
    # Strict Finiteness Scan on ALL Prices (rejects NaN and +/-Inf via 0x7FF)
    # Also tracks exact max_abs_p via sign-cleared IEEE-754 unsigned ordering.
    # =========================================================================
    a.movz(6, 0x7FF0, 48)      # x6 = 0x7FF0000000000000
    a.movz(7, 0)               # idx = 0
    a.movz(10, 0)              # max_abs_p_bits = 0
    a.label("scan_prices_loop")
    a.cmp_reg(7, 25)
    a.b_cond("ge", "scan_prices_done")
    a.ldr_x_idx_lsl3(8, 26, 7)
    a.and_reg(9, 8, 6)
    a.cmp_reg(9, 6)
    a.b_cond("eq", "fail_nonfinite")
    a.lsl_imm(9, 8, 1)
    a.lsr_imm(9, 9, 1)
    a.cmp_reg(9, 10)
    a.csel(10, 9, 10, "hi")
    a.add_imm(7, 7, 1)
    a.b("scan_prices_loop")
    a.label("scan_prices_done")
    a.fmov_d_x(20, 10)         # d20 = max(|p_t|) across all prices

    # =========================================================================
    # Validate ALL Scenarios (Finiteness + Domain + Safe K_c/K_d + Reachability)
    # =========================================================================
    a.mov_f64_const(16, 10, 1.0)     # d16 = 1.0
    a.mov_f64_const(17, 10, 1e-12)   # d17 = 1e-12
    a.mov_f64_const(19, 10, 1000.0)  # d19 = 1000.0
    a.movz(28, 0)                    # actual_traj_count = 0
    a.movz(7, 0)                     # scen_idx = 0
    a.mov_reg(8, 27)                 # cur_spec_ptr = scenarios_ptr

    a.label("scan_scen_loop")
    a.cmp_reg(7, 22)
    a.b_cond("ge", "scan_scen_done")

    # Check all 5 doubles at offsets 16, 24, 32, 40, 48 for finiteness (0x7FF mask in x6)
    for off in (16, 24, 32, 40, 48):
        a.ldr_x_uoff(9, 8, off)
        a.and_reg(10, 9, 6)
        a.cmp_reg(10, 6)
        a.b_cond("eq", "fail_nonfinite")

    # Integer field checks (keep x15=s_init, x16=s_term_min for reachability check)
    a.ldr_w_uoff(9, 8, 0)    # price_series_idx
    a.cmp_reg(9, 20)
    a.b_cond("hs", "fail_bad_scenario")

    a.ldr_w_uoff(10, 8, 4)   # S
    a.cmp_imm(10, 2)
    a.b_cond("lo", "fail_bad_scenario")
    a.cmp_reg(10, 23)        # S <= max_S
    a.b_cond("hi", "fail_bad_scenario")

    a.ldr_w_uoff(15, 8, 8)   # s_init < S
    a.cmp_reg(15, 10)
    a.b_cond("hs", "fail_bad_scenario")

    a.ldr_w_uoff(16, 8, 12)  # s_term_min < S
    a.cmp_reg(16, 10)
    a.b_cond("hs", "fail_bad_scenario")

    a.ldr_w_uoff(13, 8, 56)  # flags <= 1
    a.cmp_imm(13, 1)
    a.b_cond("hi", "fail_bad_scenario")
    a.ldr_w_uoff(14, 8, 60)  # pad == 0
    a.cbnz(14, "fail_bad_scenario")
    a.add_reg(28, 28, 13)    # actual_traj_count += flags

    # Domain checks on doubles: E_max > 0, P_max > 0, 0 < eta_c <= 1, 0 < eta_d <= 1, kappa >= 0
    a.ldr_d_uoff(0, 8, 16)   # E_max
    a.fcmp_d_zero(0)
    a.b_cond("le", "fail_bad_scenario")

    a.ldr_d_uoff(1, 8, 24)   # P_max
    a.fcmp_d_zero(1)
    a.b_cond("le", "fail_bad_scenario")
    # Guard 1000.0 * P_max finiteness (prevents +Inf denominator in rev_per_kw_yr)
    a.fmul_d(8, 1, 19)
    a.fmov_x_d(9, 8)
    a.and_reg(9, 9, 6)
    a.cmp_reg(9, 6)
    a.b_cond("eq", "fail_nonfinite")

    a.ldr_d_uoff(2, 8, 32)   # eta_c
    a.fcmp_d_zero(2)
    a.b_cond("le", "fail_bad_scenario")
    a.fcmp_d(2, 16)
    a.b_cond("gt", "fail_bad_scenario")

    a.ldr_d_uoff(3, 8, 40)   # eta_d
    a.fcmp_d_zero(3)
    a.b_cond("le", "fail_bad_scenario")
    a.fcmp_d(3, 16)
    a.b_cond("gt", "fail_bad_scenario")

    a.ldr_d_uoff(4, 8, 48)   # kappa
    a.fcmp_d_zero(4)
    a.b_cond("lt", "fail_bad_scenario")

    # Compute delta_e, chg_scale, dis_scale and guard underflow/overflow
    a.sub_imm(11, 10, 1)     # x11 = S - 1
    a.scvtf_d_x(18, 11)      # d18 = (double)(S - 1)
    a.fdiv_d(5, 0, 18)       # d5 = delta_e = E_max / (S - 1)
    a.fcmp_d_zero(5)
    a.b_cond("le", "fail_bad_scenario")
    a.fmov_x_d(9, 5)
    a.and_reg(9, 9, 6)
    a.cmp_reg(9, 6)
    a.b_cond("eq", "fail_bad_scenario")

    a.fdiv_d(8, 5, 2)        # d8 = chg_scale = delta_e / eta_c
    a.fcmp_d_zero(8)
    a.b_cond("le", "fail_bad_scenario")
    a.fmov_x_d(9, 8)
    a.and_reg(9, 9, 6)
    a.cmp_reg(9, 6)
    a.b_cond("eq", "fail_bad_scenario")

    a.fmul_d(9, 3, 5)        # d9 = dis_scale = eta_d * delta_e
    a.fcmp_d_zero(9)
    a.b_cond("le", "fail_bad_scenario")
    a.fmov_x_d(14, 9)
    a.and_reg(14, 14, 6)
    a.cmp_reg(14, 6)
    a.b_cond("eq", "fail_bad_scenario")

    # Guard against single-step c_chg*(S-1) or c_dis*(S-1) overflowing to +/-Inf
    # (which would produce 0*Inf = NaN in A[0]/B[0] during backward induction)
    a.fadd_d(10, 20, 4)      # max_abs_p + kappa
    a.fmul_d(11, 10, 8)      # (max_abs_p + kappa) * chg_scale
    a.fmul_d(11, 11, 18)     # * (S - 1)
    a.fmov_x_d(14, 11)
    a.and_reg(14, 14, 6)
    a.cmp_reg(14, 6)
    a.b_cond("eq", "fail_nonfinite")
    a.fmul_d(11, 10, 9)      # (max_abs_p + kappa) * dis_scale
    a.fmul_d(11, 11, 18)     # * (S - 1)
    a.fmov_x_d(14, 11)
    a.and_reg(14, 14, 6)
    a.cmp_reg(14, 6)
    a.b_cond("eq", "fail_nonfinite")

    # Overflow-safe K_c: reject raw_c < 1.0 (or NaN); clamp >= (S-1) BEFORE fcvtms
    a.fmul_d(6, 2, 1)        # eta_c * P_max
    a.fdiv_d(6, 6, 5)        # (eta_c * P_max) / delta_e
    a.fadd_d(6, 6, 17)       # + 1e-12
    a.fcmp_d(6, 16)          # >= 1.0? (lt catches < 1.0 and NaN)
    a.b_cond("lt", "fail_bad_scenario")
    a.fcmp_d(6, 18)          # >= (double)(S - 1)?
    a.b_cond("ge", "sc_kc_clamp")
    a.fcvtms_x_d(12, 6)
    a.b("sc_kc_ready")
    a.label("sc_kc_clamp")
    a.mov_reg(12, 11)        # K_c = S - 1
    a.label("sc_kc_ready")
    a.cmp_imm(12, 1)
    a.b_cond("lt", "fail_bad_scenario")

    # Overflow-safe K_d: reject raw_d < 1.0 (or NaN); clamp >= (S-1) BEFORE fcvtms
    a.fdiv_d(7, 1, 9)        # P_max / (eta_d * delta_e)
    a.fadd_d(7, 7, 17)       # + 1e-12
    a.fcmp_d(7, 16)
    a.b_cond("lt", "fail_bad_scenario")
    a.fcmp_d(7, 18)
    a.b_cond("ge", "sc_kd_clamp")
    a.fcvtms_x_d(13, 7)
    a.b("sc_kd_ready")
    a.label("sc_kd_clamp")
    a.mov_reg(13, 11)        # K_d = S - 1
    a.label("sc_kd_ready")
    a.cmp_imm(13, 1)
    a.b_cond("lt", "fail_bad_scenario")

    # Terminal SoC reachability check: if s_term_min > s_init, require T * K_c >= s_term_min - s_init
    a.cmp_reg(16, 15)
    a.b_cond("ls", "sc_feas_ok")
    a.sub_reg(14, 16, 15)    # needed = s_term_min - s_init
    a.mul(9, 21, 12)         # max_gain = T * K_c (<= 100000 * 4095)
    a.cmp_reg(9, 14)
    a.b_cond("lo", "fail_infeasible")
    a.label("sc_feas_ok")

    a.add_imm(8, 8, 64)
    a.add_imm(7, 7, 1)
    a.b("scan_scen_loop")
    a.label("scan_scen_done")

    # Verify actual_traj_count == num_traj
    a.cmp_reg(28, 24)
    a.b_cond("ne", "fail_bad_header")

    # =========================================================================
    # Overflow-Checked Output & Scratch Allocations (unified 1 GiB limit -> EXIT_MMAP_FAIL)
    # =========================================================================
    # out_size = 64 + num_scenarios * 96 + num_traj * T * 24
    a.movz(1, 96)
    a.mul(2, 22, 1)          # num_scenarios * 96
    a.movz(3, 24)
    a.mul(4, 24, 21)         # num_traj * T
    a.mul(4, 4, 3)           # num_traj * T * 24
    a.add_imm(5, 2, 64)
    a.add_reg(5, 5, 4)       # out_size
    a.mov_imm64(6, 0x40000000)
    a.cmp_reg(5, 6)
    a.b_cond("hi", "fail_mmap")
    a.str_x_sp(5, OFF_OUT_SIZE)

    # mmap out_buf
    a.movz(0, 0)
    a.mov_reg(1, 5)
    a.movz(2, 3)            # PROT_READ | PROT_WRITE
    a.movz(3, 0x1002)       # MAP_PRIVATE | MAP_ANON
    a.movn(4, 0)            # fd = -1
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc80()
    a.b_cond("cs", "fail_mmap")
    a.str_x_sp(0, OFF_OUT_PTR)

    # scratch_size = 12 * (max_S * 16) + 2 * (T * max_S * 2)
    # Note: 12 * max_S * 16 is always 16-byte aligned.
    a.lsl_imm(1, 23, 4)     # stride_vec = max_S * 16
    a.str_x_sp(1, OFF_STRIDE_VEC)
    a.movz(2, 12)
    a.mul(3, 1, 2)          # vec_total_bytes = 12 * stride_vec
    a.mul(4, 21, 23)        # T * max_S
    a.lsl_imm(4, 4, 1)      # policy_one_bytes = T * max_S * 2
    # Round policy_one_bytes up to 16-byte boundary for alignment
    a.add_imm(4, 4, 15)
    a.lsr_imm(4, 4, 4)
    a.lsl_imm(4, 4, 4)
    a.add_reg(5, 3, 4)      # offset of policy1
    a.add_reg(6, 5, 4)      # total scratch_size
    a.mov_imm64(7, 0x40000000)
    a.cmp_reg(6, 7)
    a.b_cond("hi", "fail_mmap")
    a.str_x_sp(6, OFF_SCRATCH_SIZE)

    # Save policy0_off in x26, policy1_off in x27 across mmap
    a.mov_reg(26, 3)
    a.mov_reg(27, 5)

    # mmap scratch_buf
    a.movz(0, 0)
    a.mov_reg(1, 6)
    a.movz(2, 3)
    a.movz(3, 0x1002)
    a.movn(4, 0)
    a.movz(5, 0)
    a.movz(16, SYS_MMAP)
    a.svc80()
    a.b_cond("cs", "fail_mmap")
    a.str_x_sp(0, OFF_SCRATCH_PTR)
    a.add_reg(1, 0, 26)
    a.add_reg(2, 0, 27)
    a.str_x_sp(1, OFF_POLICY0_PTR)
    a.str_x_sp(2, OFF_POLICY1_PTR)

    # =========================================================================
    # Start Kernel Timer (CNTVCT_EL0) & Main Scenario Batch Loop
    # =========================================================================
    a.isb()
    a.mrs_cntvct(0)
    a.str_x_sp(0, OFF_KERNEL_T0)

    a.str_x_sp(XZR, OFF_CUR_SCEN_I)

    a.label("batch_loop")
    a.ldr_x_sp(19, OFF_CUR_SCEN_I)
    a.ldr_x_sp(20, OFF_NUM_SCEN)
    a.cmp_reg(19, 20)
    a.b_cond("ge", "batch_done")

    # Increment paired_batches counter
    a.ldr_x_sp(1, OFF_PAIRED_BATCHES)
    a.add_imm(1, 1, 1)
    a.str_x_sp(1, OFF_PAIRED_BATCHES)

    # spec0_ptr = scenarios_ptr + i * 64
    a.ldr_x_sp(21, OFF_SCEN_PTR)
    a.lsl_imm(2, 19, 6)
    a.add_reg(21, 21, 2)    # x21 = spec0_ptr

    # Compute (S0, K_c0, K_d0, delta_e0, neg_chg_scale0, dis_scale0) for spec0
    # Keep d16 = 1e-12
    a.mov_f64_const(16, 10, 1e-12)
    a.ldr_w_uoff(12, 21, 4)   # x12 = S0
    a.sub_imm(27, 12, 1)      # x27 = S0 - 1
    a.scvtf_d_x(0, 27)        # (double)(S0 - 1)
    a.ldr_d_uoff(1, 21, 16)   # E_max0
    a.ldr_d_uoff(2, 21, 24)   # P_max0
    a.ldr_d_uoff(3, 21, 32)   # eta_c0
    a.ldr_d_uoff(4, 21, 40)   # eta_d0
    a.ldr_d_uoff(5, 21, 48)   # kappa0

    a.fdiv_d(6, 1, 0)         # d6 = delta_e0 = E_max0 / (S0 - 1)
    # Overflow-safe K_c0: clamp >= (S0 - 1) BEFORE fcvtms
    a.fmul_d(7, 3, 2)
    a.fdiv_d(7, 7, 6)
    a.fadd_d(7, 7, 16)
    a.fcmp_d(7, 0)
    a.b_cond("ge", "b0_kc_clamp")
    a.fcvtms_x_d(13, 7)       # x13 = K_c0
    a.b("b0_kc_ready")
    a.label("b0_kc_clamp")
    a.mov_reg(13, 27)
    a.label("b0_kc_ready")

    # Overflow-safe K_d0: clamp >= (S0 - 1) BEFORE fcvtms
    a.fmul_d(8, 4, 6)
    a.fdiv_d(8, 2, 8)
    a.fadd_d(8, 8, 16)
    a.fcmp_d(8, 0)
    a.b_cond("ge", "b0_kd_clamp")
    a.fcvtms_x_d(14, 8)       # x14 = K_d0
    a.b("b0_kd_ready")
    a.label("b0_kd_clamp")
    a.mov_reg(14, 27)
    a.label("b0_kd_ready")

    # Lane 0 parameter vectors:
    # v24.d[0] = kappa0
    # v25.d[0] = -delta_e0 / eta_c0  (neg_chg_scale0)
    # v26.d[0] = eta_d0 * delta_e0   (dis_scale0)
    a.fdiv_d(9, 6, 3)         # delta_e0 / eta_c0
    a.fneg_d(9, 9)            # -delta_e0 / eta_c0
    a.fmul_d(10, 4, 6)        # eta_d0 * delta_e0
    a.dup_2d_lane0(24, 5)
    a.dup_2d_lane0(25, 9)
    a.dup_2d_lane0(26, 10)

    # Default to solo (spec1 = spec0, cur_is_pair = 0)
    a.mov_reg(22, 21)         # x22 = spec1_ptr = spec0_ptr
    a.str_x_sp(XZR, OFF_CUR_IS_PAIR)

    # Check if i + 1 < num_scenarios and spec1 has identical (S, K_c, K_d)
    a.add_imm(1, 19, 1)
    a.cmp_reg(1, 20)
    a.b_cond("ge", "pair_check_done")

    a.add_imm(23, 21, 64)     # candidate spec1_ptr
    a.ldr_w_uoff(2, 23, 4)    # S1
    a.cmp_reg(2, 12)
    a.b_cond("ne", "pair_check_done")

    # Compute K_c1, K_d1 for candidate spec1
    a.ldr_d_uoff(1, 23, 16)   # E_max1
    a.ldr_d_uoff(2, 23, 24)   # P_max1
    a.ldr_d_uoff(3, 23, 32)   # eta_c1
    a.ldr_d_uoff(4, 23, 40)   # eta_d1
    a.ldr_d_uoff(5, 23, 48)   # kappa1
    a.fdiv_d(6, 1, 0)         # delta_e1 (d0 still holds (double)(S0 - 1)!)

    a.fmul_d(7, 3, 2)
    a.fdiv_d(7, 7, 6)
    a.fadd_d(7, 7, 16)
    a.fcmp_d(7, 0)
    a.b_cond("ge", "b1_kc_clamp")
    a.fcvtms_x_d(3, 7)        # K_c1
    a.b("b1_kc_ready")
    a.label("b1_kc_clamp")
    a.mov_reg(3, 27)
    a.label("b1_kc_ready")
    a.cmp_reg(3, 13)
    a.b_cond("ne", "pair_check_done")

    a.fmul_d(8, 4, 6)
    a.fdiv_d(8, 2, 8)
    a.fadd_d(8, 8, 16)
    a.fcmp_d(8, 0)
    a.b_cond("ge", "b1_kd_clamp")
    a.fcvtms_x_d(4, 8)        # K_d1
    a.b("b1_kd_ready")
    a.label("b1_kd_clamp")
    a.mov_reg(4, 27)
    a.label("b1_kd_ready")
    a.cmp_reg(4, 14)
    a.b_cond("ne", "pair_check_done")

    # Pairing succeeded! Insert lane 1 parameters into v24, v25, v26
    a.mov_reg(22, 23)         # spec1_ptr = candidate
    a.movz(1, 1)
    a.str_x_sp(1, OFF_CUR_IS_PAIR)
    a.fdiv_d(9, 6, 3)         # delta_e1 / eta_c1
    a.fneg_d(9, 9)
    a.fmul_d(10, 4, 6)        # eta_d1 * delta_e1
    a.ins_d1_from_d0(24, 5)   # v24.d[1] = kappa1
    a.ins_d1_from_d0(25, 9)   # v25.d[1] = -delta_e1 / eta_c1
    a.ins_d1_from_d0(26, 10)  # v26.d[1] = eta_d1 * delta_e1

    a.label("pair_check_done")

    # =========================================================================
    # Prepare 2-Wide NEON `.2d` Backward Induction
    # =========================================================================
    # Now: x12 = S, x27 = S-1, x13 = K_c, x14 = K_d, x21 = spec0_ptr, x22 = spec1_ptr
    # Convert K_c -> W_c = K_c + 1 (x13), K_d -> W_d = K_d + 1 (x14)
    # Keep x29 untouched (Apple frame pointer convention); derive K_d = W_d - 1 from x14.
    a.mov_reg(28, 13)         # x28 = K_c = W_c - 1
    a.add_imm(13, 13, 1)      # x13 = W_c
    a.add_imm(14, 14, 1)      # x14 = W_d

    # L_c = ((S - 1) / W_c) * W_c -> x15
    a.udiv(1, 27, 13)
    a.mul(15, 1, 13)          # x15 = L_c
    # rem_c_init = (S - 1) - L_c -> x25
    a.sub_reg(25, 27, 15)     # x25 = (S - 1) % W_c
    # rem_d_init = (S - 1) % W_d -> x26
    a.udiv(1, 27, 14)
    a.msub(26, 1, 14, 27)     # x26 = (S - 1) % W_d

    # Resolve price series pointers:
    # price_ptr0 = prices_ptr + spec0.series_idx * T * 8 -> x20
    # price_ptr1 = prices_ptr + spec1.series_idx * T * 8 -> x21 (wait: load s_term_min first!)
    a.ldr_w_uoff(16, 21, 12)  # s_term_min0
    a.ldr_w_uoff(17, 22, 12)  # s_term_min1

    a.ldr_x_sp(1, OFF_PRICES_PTR)
    a.ldr_x_sp(2, OFF_T)
    a.ldr_w_uoff(3, 21, 0)    # series_idx0
    a.ldr_w_uoff(4, 22, 0)    # series_idx1
    a.mul(3, 3, 2)
    a.lsl_imm(3, 3, 3)
    a.add_reg(20, 1, 3)       # x20 = price_ptr0
    a.mul(4, 4, 2)
    a.lsl_imm(4, 4, 3)
    a.add_reg(21, 1, 4)       # x21 = price_ptr1

    # Set up all 12 vector array base pointers in x0..x11 (use x19 for stride_vec!)
    a.ldr_x_sp(0, OFF_SCRATCH_PTR)
    a.ldr_x_sp(19, OFF_STRIDE_VEC)
    for k in range(1, 12):
        a.add_reg(k, k - 1, 19)

    # Initialize V_next[s] (at x0): lane0 = (s < s_term_min0 ? -1e300 : 0.0), same for lane1
    a.mov_f64_const(2, 24, -1e300)  # d2 = -1e300
    a.fmov_d_xzr(3)                 # d3 = 0.0
    a.movz(24, 0)                   # s = 0
    a.label("init_v_loop")
    a.cmp_reg(24, 12)
    a.b_cond("ge", "init_v_done")
    # lane 0
    a.fmov_x_d(19, 3)
    a.fmov_x_d(22, 2)
    a.cmp_reg(24, 16)
    a.csel(19, 22, 19, "lt")
    a.ins_d0_from_x(0, 19)
    # lane 1
    a.fmov_x_d(19, 3)
    a.cmp_reg(24, 17)
    a.csel(19, 22, 19, "lt")
    a.ins_d1_from_x(0, 19)
    a.str_q_idx_lsl4(0, 0, 24)
    a.add_imm(24, 24, 1)
    a.b("init_v_loop")
    a.label("init_v_done")

    # Constants v27 = {1.0, 1.0}, v28 = {1, 1}
    a.fmov_d_one(27)
    a.dup_2d_lane0(27, 27)
    a.movz(24, 1)
    a.dup_2d_x(28, 24)

    # Outer time loop setup: t = T - 1 down to 0 in x19
    # policy0_row = policy0_ptr + (T - 1) * S * 2 -> x22
    # policy1_row = policy1_ptr + (T - 1) * S * 2 -> x23
    a.ldr_x_sp(19, OFF_T)
    a.sub_imm(19, 19, 1)      # x19 = T - 1
    a.mul(24, 19, 12)         # (T - 1) * S
    a.lsl_imm(24, 24, 1)      # (T - 1) * S * 2
    a.ldr_x_sp(22, OFF_POLICY0_PTR)
    a.ldr_x_sp(23, OFF_POLICY1_PTR)
    a.add_reg(22, 22, 24)
    a.add_reg(23, 23, 24)

    # =========================================================================
    # HOT BACKWARD-INDUCTION LOOP: t = T - 1 down to 0
    # =========================================================================
    a.label("time_loop")

    # Load prices p0[t] and p1[t] into v0.2d = {p0[t], p1[t]}
    a.ldr_d_idx_lsl3(0, 20, 19)
    a.ldr_d_idx_lsl3(1, 21, 19)
    a.ins_d1_from_d0(0, 1)

    # v29 = v_c_chg = (p + kappa) * (-delta_e / eta_c)
    a.fadd_2d(29, 0, 24)
    a.fmul_2d(29, 29, 25)
    # v30 = v_c_dis = (p - kappa) * (eta_d * delta_e)
    a.fsub_2d(30, 0, 24)
    a.fmul_2d(30, 30, 26)

    # -------------------------------------------------------------------------
    # PASS 1 (Forward, s = 0..S-1): Compute A[s], B[s], P_A[s], idxP_A[s], P_B[s], idxP_B[s]
    # -------------------------------------------------------------------------
    # v16 = v_sf = {0.0, 0.0}, v17 = v_si = {0, 0}
    # v18 = cur_PA, v19 = cur_idxPA, v20 = cur_PB, v21 = cur_idxPB
    a.eor_16b_zero(16)
    a.eor_16b_zero(17)
    a.movz(16, 0)             # s = 0
    a.movz(17, 0)             # cnt_c = 0
    a.movz(24, 0)             # cnt_d = 0

    a.label("pass1_loop")
    a.ldr_q_idx_lsl4(0, 0, 16)       # v0 = V_next[s]
    a.mov_16b(1, 0)
    a.fmla_2d(1, 29, 16)             # v1 = A[s] = V_next[s] + c_chg * s
    a.mov_16b(2, 0)
    a.fmls_2d(2, 30, 16)             # v2 = B[s] = V_next[s] - c_dis * s
    a.str_q_idx_lsl4(1, 2, 16)       # store A[s]
    a.str_q_idx_lsl4(2, 3, 16)       # store B[s]

    # Charge prefix P_A[s]
    a.cbnz(17, "p1_pa_cmp")
    a.mov_16b(18, 1)                 # cur_PA = A[s]
    a.mov_16b(19, 17)                # cur_idxPA = s
    a.b("p1_pa_store")
    a.label("p1_pa_cmp")
    a.fcmgt_2d(3, 1, 18)             # mask = (A[s] > cur_PA)
    a.bit_16b(18, 1, 3)              # cur_PA = max(A[s], cur_PA)
    a.bit_16b(19, 17, 3)             # cur_idxPA = argmax
    a.label("p1_pa_store")
    a.str_q_idx_lsl4(18, 4, 16)      # store P_A[s]
    a.str_q_idx_lsl4(19, 8, 16)      # store idxP_A[s]

    # Discharge prefix P_B[s]
    a.cbnz(24, "p1_pb_cmp")
    a.mov_16b(20, 2)                 # cur_PB = B[s]
    a.mov_16b(21, 17)                # cur_idxPB = s
    a.b("p1_pb_store")
    a.label("p1_pb_cmp")
    a.fcmgt_2d(5, 2, 20)             # mask = (B[s] > cur_PB)
    a.bit_16b(20, 2, 5)
    a.bit_16b(21, 17, 5)
    a.label("p1_pb_store")
    a.str_q_idx_lsl4(20, 6, 16)      # store P_B[s]
    a.str_q_idx_lsl4(21, 10, 16)     # store idxP_B[s]

    # Advance counters: cnt_c = (cnt_c + 1 == W_c ? 0 : cnt_c + 1), same for cnt_d
    a.add_imm(17, 17, 1)
    a.cmp_reg(17, 13)
    a.csel(17, XZR, 17, "eq")

    a.add_imm(24, 24, 1)
    a.cmp_reg(24, 14)
    a.csel(24, XZR, 24, "eq")

    # Advance s, v_sf, v_si
    a.fadd_2d(16, 16, 27)
    a.add_2d(17, 17, 28)
    a.add_imm(16, 16, 1)
    a.cmp_reg(16, 12)
    a.b_cond("lt", "pass1_loop")

    # -------------------------------------------------------------------------
    # PASS 2 (Backward, s = S-1 down to 0): Compute Q_A[s], idxQ_A[s], Q_B[s], idxQ_B[s]
    # -------------------------------------------------------------------------
    # Start at s = S - 1 (always block end for both Q_A and Q_B!)
    a.mov_reg(16, 27)                # s = S - 1
    a.dup_2d_x(17, 27)               # v17 = {S-1, S-1}
    a.ldr_q_idx_lsl4(18, 2, 16)      # cur_QA = A[S-1]
    a.mov_16b(19, 17)                # cur_idxQA = S-1
    a.ldr_q_idx_lsl4(20, 3, 16)      # cur_QB = B[S-1]
    a.mov_16b(21, 17)                # cur_idxQB = S-1
    a.str_q_idx_lsl4(18, 5, 16)      # Q_A[S-1]
    a.str_q_idx_lsl4(19, 9, 16)      # idxQ_A[S-1]
    a.str_q_idx_lsl4(20, 7, 16)      # Q_B[S-1]
    a.str_q_idx_lsl4(21, 11, 16)     # idxQ_B[S-1]

    # rem_c = (S-1) % W_c (x25), rem_d = (S-1) % W_d (x26)
    a.mov_reg(17, 25)                # rem_c
    a.mov_reg(24, 26)                # rem_d

    a.label("pass2_loop")
    a.cbz(16, "pass2_done")
    a.sub_imm(16, 16, 1)             # s -= 1
    a.sub_2d(17, 17, 28)             # v_si -= {1, 1}

    a.ldr_q_idx_lsl4(1, 2, 16)       # v1 = A[s]
    a.ldr_q_idx_lsl4(2, 3, 16)       # v2 = B[s]

    # If rem_c == 0 (previous s+1 was block start, so current s is block end!): reset Q_A
    a.cbnz(17, "p2_qa_cmp")
    a.mov_reg(17, 28)                # rem_c = W_c - 1
    a.mov_16b(18, 1)
    a.mov_16b(19, 17)
    a.b("p2_qa_store")
    a.label("p2_qa_cmp")
    a.sub_imm(17, 17, 1)
    a.fcmge_2d(3, 1, 18)             # mask = (A[s] >= cur_QA), preserves smaller idx on ties!
    a.bit_16b(18, 1, 3)
    a.bit_16b(19, 17, 3)
    a.label("p2_qa_store")
    a.str_q_idx_lsl4(18, 5, 16)      # Q_A[s]
    a.str_q_idx_lsl4(19, 9, 16)      # idxQ_A[s]

    # Same for Q_B
    a.cbnz(24, "p2_qb_cmp")
    a.sub_imm(24, 14, 1)             # rem_d = W_d - 1
    a.mov_16b(20, 2)
    a.mov_16b(21, 17)
    a.b("p2_qb_store")
    a.label("p2_qb_cmp")
    a.sub_imm(24, 24, 1)
    a.fcmge_2d(5, 2, 20)             # mask = (B[s] >= cur_QB)
    a.bit_16b(20, 2, 5)
    a.bit_16b(21, 17, 5)
    a.label("p2_qb_store")
    a.str_q_idx_lsl4(20, 7, 16)      # Q_B[s]
    a.str_q_idx_lsl4(21, 11, 16)     # idxQ_B[s]

    a.b("pass2_loop")
    a.label("pass2_done")

    # -------------------------------------------------------------------------
    # PASS 3 (Combine, s = 0..S-1): V_cur[s] = max(V_next[s], chg_val, dis_val)
    # -------------------------------------------------------------------------
    a.eor_16b_zero(16)               # v_sf = {0.0, 0.0}
    a.eor_16b_zero(17)               # v_si = {0, 0}
    a.movz(16, 0)                    # s = 0

    a.label("pass3_loop")
    # Charge candidate: if s < L_c: max(Q_A[s], P_A[min(S-1, s + W_c - 1)]), else Q_A[s]
    a.ldr_q_idx_lsl4(2, 5, 16)       # v2 = Q_A[s]
    a.ldr_q_idx_lsl4(3, 9, 16)       # v3 = idxQ_A[s]
    a.cmp_reg(16, 15)                # s < L_c ?
    a.b_cond("ge", "p3_chg_ready")
    a.add_reg(17, 16, 28)            # r = s + W_c - 1
    a.cmp_reg(17, 27)
    a.csel(17, 27, 17, "gt")         # r = min(S - 1, r)
    a.ldr_q_idx_lsl4(4, 4, 17)       # v4 = P_A[r]
    a.ldr_q_idx_lsl4(5, 8, 17)       # v5 = idxP_A[r]
    a.fcmgt_2d(6, 4, 2)              # mask = (P_A[r] > Q_A[s])
    a.bit_16b(2, 4, 6)               # best_a
    a.bit_16b(3, 5, 6)               # best_ia
    a.label("p3_chg_ready")
    # chg_val = best_a - c_chg * s
    a.fmls_2d(2, 29, 16)             # v2 = chg_val

    # Discharge candidate: if s >= W_d: max(P_B[s], Q_B[s - W_d + 1]), else P_B[s]
    a.ldr_q_idx_lsl4(8, 6, 16)       # v8 = P_B[s]
    a.ldr_q_idx_lsl4(9, 10, 16)      # v9 = idxP_B[s]
    a.cmp_reg(16, 14)                # s >= W_d ?
    a.b_cond("lt", "p3_dis_ready")
    a.sub_reg(24, 16, 14)            # l = s - W_d
    a.add_imm(24, 24, 1)             # l = s - (W_d - 1)
    a.ldr_q_idx_lsl4(10, 7, 24)      # v10 = Q_B[l]
    a.ldr_q_idx_lsl4(11, 11, 24)     # v11 = idxQ_B[l]
    a.fcmge_2d(12, 10, 8)            # mask = (Q_B[l] >= P_B[s]) (smaller idx Q_B wins ties)
    a.bit_16b(8, 10, 12)             # best_b
    a.bit_16b(9, 11, 12)             # best_ib
    a.label("p3_dis_ready")
    # dis_val = best_b + c_dis * s
    a.fmla_2d(8, 30, 16)             # v8 = dis_val

    # 3-way max: idle (V_next[s], s) -> chg (v2, v3) -> dis (v8, v9)
    a.ldr_q_idx_lsl4(0, 0, 16)       # v0 = V_next[s]
    a.mov_16b(1, 17)                 # v1 = s

    a.fcmgt_2d(4, 2, 0)              # chg_val > best
    a.bit_16b(0, 2, 4)
    a.bit_16b(1, 3, 4)

    a.fcmgt_2d(6, 8, 0)              # dis_val > best
    a.bit_16b(0, 8, 6)
    a.bit_16b(1, 9, 6)

    # Store V_cur[s] and int16 policy0[t*S+s], policy1[t*S+s]
    a.str_q_idx_lsl4(0, 1, 16)       # V_cur[s]
    a.umov_x_d0(17, 1)
    a.umov_x_d1(24, 1)
    a.strh_idx_lsl1(17, 22, 16)      # policy0_row[s]
    a.strh_idx_lsl1(24, 23, 16)      # policy1_row[s]

    a.fadd_2d(16, 16, 27)
    a.add_2d(17, 17, 28)
    a.add_imm(16, 16, 1)
    a.cmp_reg(16, 12)
    a.b_cond("lt", "pass3_loop")

    # Swap V_next (x0) and V_cur (x1)
    a.mov_reg(17, 0)
    a.mov_reg(0, 1)
    a.mov_reg(1, 17)

    # Decrement policy rows by 2 * S, decrement t
    a.lsl_imm(17, 12, 1)
    a.sub_reg(22, 22, 17)
    a.sub_reg(23, 23, 17)
    a.cbz(19, "time_done")
    a.sub_imm(19, 19, 1)
    a.b("time_loop")

    a.label("time_done")
    # x0 now points to V_0[0..S-1][2]! Save it in x28 across forward rollouts!
    a.mov_reg(28, 0)

    # =========================================================================
    # Forward Rollout for Lane 0 (always) and Lane 1 (if cur_is_pair == 1)
    # =========================================================================
    # Rollout lane 0: scen_idx = cur_scen_i, lane = 0, policy_base = policy0_ptr
    a.ldr_x_sp(0, OFF_CUR_SCEN_I)
    a.movz(1, 0)
    a.ldr_x_sp(2, OFF_POLICY0_PTR)
    a.mov_reg(3, 28)          # V0_ptr
    a.bl("rollout_one")

    # If paired, rollout lane 1: scen_idx = cur_scen_i + 1, lane = 1, policy_base = policy1_ptr
    a.ldr_x_sp(4, OFF_CUR_IS_PAIR)
    a.cbz(4, "advance_solo")

    a.ldr_x_sp(0, OFF_CUR_SCEN_I)
    a.add_imm(0, 0, 1)
    a.movz(1, 1)
    a.ldr_x_sp(2, OFF_POLICY1_PTR)
    a.mov_reg(3, 28)          # V0_ptr
    a.bl("rollout_one")

    a.ldr_x_sp(0, OFF_CUR_SCEN_I)
    a.add_imm(0, 0, 2)
    a.str_x_sp(0, OFF_CUR_SCEN_I)
    a.b("batch_loop")

    a.label("advance_solo")
    a.ldr_x_sp(0, OFF_CUR_SCEN_I)
    a.add_imm(0, 0, 1)
    a.str_x_sp(0, OFF_CUR_SCEN_I)
    a.b("batch_loop")

    # =========================================================================
    # All Batches Complete: Stop Timers (matching C boundary), Populate Header,
    # TOCTOU-Free Output Open -> fstat64 -> Alias Check -> ftruncate -> Write
    # =========================================================================
    a.label("batch_done")
    a.isb()
    a.mrs_cntvct(0)
    a.str_x_sp(0, OFF_KERNEL_T1)

    # Populate 64-byte SARO0001 output header at out_ptr
    a.ldr_x_sp(19, OFF_OUT_PTR)
    a.mov_imm64(1, 0x313030304F524153)  # b"SARO0001"
    a.str_x_uoff(1, 19, 0)
    a.movz(1, 1)
    a.str_w_uoff(1, 19, 8)              # version = 1
    a.str_w_uoff(XZR, 19, 12)           # flags = 0
    a.ldr_x_sp(1, OFF_NUM_SCEN)
    a.str_w_uoff(1, 19, 16)             # num_scenarios
    a.ldr_x_sp(1, OFF_T)
    a.str_w_uoff(1, 19, 20)             # T
    a.ldr_x_sp(1, OFF_NUM_TRAJ)
    a.str_w_uoff(1, 19, 24)             # num_traj_scenarios
    a.str_w_uoff(XZR, 19, 28)           # reserved = 0

    a.ldr_x_sp(1, OFF_KERNEL_T1)
    a.ldr_x_sp(2, OFF_KERNEL_T0)
    a.sub_reg(3, 1, 2)
    a.str_x_uoff(3, 19, 32)             # kernel_ticks

    a.ldr_x_sp(4, OFF_CNTFRQ)
    a.str_x_uoff(4, 19, 40)             # cntfrq_hz

    # total_t1 == kernel_t1 (excludes output header & write, matching Scalar-C / NEON-C)
    a.ldr_x_sp(6, OFF_TOTAL_T0)
    a.sub_reg(5, 1, 6)
    a.str_x_uoff(5, 19, 48)             # total_ticks

    a.ldr_x_sp(7, OFF_PAIRED_BATCHES)
    a.str_x_uoff(7, 19, 56)             # paired_batches

    # TOCTOU-free output open: open(argv[2], O_WRONLY|O_CREAT = 0x201, 0644 = 0x1A4) WITHOUT O_TRUNC
    a.ldr_x_sp(0, OFF_ARGV2)
    a.movz(1, 0x0201)
    a.movz(2, 0x01A4)
    a.movz(16, SYS_OPEN)
    a.svc80()
    a.b_cond("cs", "fail_open_out")
    a.str_x_sp(0, OFF_OUT_FD)

    # fstat64(out_fd, &st_out) — fail closed on error!
    a.add_from_sp(1, OFF_ST_OUT)
    a.movz(16, SYS_FSTAT64)
    a.svc80()
    a.b_cond("cs", "fail_open_out_close")

    # Compare (st_in.st_dev, st_in.st_ino) vs (st_out.st_dev, st_out.st_ino) BEFORE ftruncate
    a.ldr_w_sp(2, OFF_ST_IN + 0)
    a.ldr_w_sp(3, OFF_ST_OUT + 0)
    a.cmp_w_reg(2, 3)
    a.b_cond("ne", "out_alias_ok")
    a.ldr_x_sp(4, OFF_ST_IN + 8)
    a.ldr_x_sp(5, OFF_ST_OUT + 8)
    a.cmp_reg(4, 5)
    a.b_cond("eq", "fail_alias_io_close")
    a.label("out_alias_ok")

    # Verified distinct inode -> safe to ftruncate(out_fd, 0)
    a.ldr_x_sp(0, OFF_OUT_FD)
    a.movz(1, 0)
    a.movz(16, SYS_FTRUNCATE)
    a.svc80()
    a.b_cond("cs", "fail_write_close")

    # Loop write(out_fd, ptr, rem) until all out_size bytes written
    a.ldr_x_sp(20, OFF_OUT_PTR)
    a.ldr_x_sp(21, OFF_OUT_SIZE)
    a.label("write_loop")
    a.cbz(21, "write_done")
    a.ldr_x_sp(0, OFF_OUT_FD)
    a.mov_reg(1, 20)
    a.mov_reg(2, 21)
    a.movz(16, SYS_WRITE)
    a.svc80()
    a.b_cond("cs", "fail_write_close")
    a.cbz(0, "fail_write_close")
    a.add_reg(20, 20, 0)
    a.sub_reg(21, 21, 0)
    a.b("write_loop")
    a.label("write_done")

    # Close out_fd and in_fd
    a.ldr_x_sp(0, OFF_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc80()
    a.ldr_x_sp(0, OFF_IN_FD)
    a.movz(16, SYS_CLOSE)
    a.svc80()

    # Exit 0
    exit_with(EXIT_OK)

    # Close out_fd cleanly on post-open error paths
    a.label("fail_open_out_close")
    a.ldr_x_sp(0, OFF_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc80()
    a.b("fail_open_out")

    a.label("fail_alias_io_close")
    a.ldr_x_sp(0, OFF_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc80()
    a.b("fail_alias_io")

    a.label("fail_write_close")
    a.ldr_x_sp(0, OFF_OUT_FD)
    a.movz(16, SYS_CLOSE)
    a.svc80()
    a.b("fail_write")

    # =========================================================================
    # Helper: rollout_one(x0=scen_idx, x1=lane(0|1), x2=policy_base, x3=V0_ptr)
    # Uses caller's stack frame directly (leaf routine, does NOT touch sp or x28).
    # =========================================================================
    a.label("rollout_one")
    # Save x28? We won't touch x28 or x30!
    # spec_ptr = scenarios_ptr + scen_idx * 64 -> x4
    a.ldr_x_sp(4, OFF_SCEN_PTR)
    a.lsl_imm(5, 0, 6)
    a.add_reg(4, 4, 5)        # x4 = spec_ptr

    a.ldr_w_uoff(6, 4, 0)     # series_idx
    a.ldr_w_uoff(7, 4, 4)     # S
    a.ldr_w_uoff(8, 4, 8)     # s_init (running s)
    a.ldr_w_uoff(9, 4, 56)    # flags (bit 0 = WRITE_TRAJECTORY)

    # Load doubles: d0=E_max, d1=P_max, d2=eta_c, d3=eta_d, d4=kappa
    a.ldr_d_uoff(0, 4, 16)
    a.ldr_d_uoff(1, 4, 24)
    a.ldr_d_uoff(2, 4, 32)
    a.ldr_d_uoff(3, 4, 40)
    a.ldr_d_uoff(4, 4, 48)

    # d5 = delta_e = E_max / (S - 1)
    a.sub_imm(10, 7, 1)
    a.scvtf_d_x(5, 10)
    a.fdiv_d(5, 0, 5)
    # d6 = chg_scale = delta_e / eta_c
    a.fdiv_d(6, 5, 2)
    # d7 = dis_scale = eta_d * delta_e
    a.fmul_d(7, 3, 5)

    # Read v0_optimal_usd = *(double *)(V0_ptr + s_init * 16 + lane * 8) -> d8
    a.lsl_imm(10, 8, 4)
    a.lsl_imm(11, 1, 3)
    a.add_reg(10, 10, 11)
    a.add_reg(10, 3, 10)
    a.ldr_d_uoff(8, 10, 0)    # d8 = v0_optimal_usd

    # price_ptr = prices_ptr + series_idx * T * 8 -> x10
    a.ldr_x_sp(10, OFF_PRICES_PTR)
    a.ldr_x_sp(11, OFF_T)     # x11 = T
    a.mul(12, 6, 11)
    a.lsl_imm(12, 12, 3)
    a.add_reg(10, 10, 12)     # x10 = price_ptr

    # If flags & 1: compute traj_ptr -> x12, and increment OFF_TRAJ_IDX
    a.movz(12, 0)
    a.cbz(9, "ro_no_traj_setup")
    a.ldr_x_sp(13, OFF_TRAJ_IDX)
    a.add_imm(14, 13, 1)
    a.str_x_sp(14, OFF_TRAJ_IDX)
    # traj_base = out_ptr + 64 + num_scenarios * 96 + traj_idx * T * 24
    a.ldr_x_sp(14, OFF_OUT_PTR)
    a.ldr_x_sp(15, OFF_NUM_SCEN)
    a.movz(16, 96)
    a.mul(15, 15, 16)
    a.add_imm(14, 14, 64)
    a.add_reg(14, 14, 15)
    a.movz(16, 24)
    a.mul(15, 13, 11)
    a.mul(15, 15, 16)
    a.add_reg(12, 14, 15)     # x12 = traj_ptr
    a.label("ro_no_traj_setup")

    # Zero accumulators:
    # d9=gross_arb, d10=deg_cost, d11=total_chg, d12=total_dis, d13=neg_chg, d14=neg_rev
    for vd in (9, 10, 11, 12, 13, 14):
        a.fmov_d_xzr(vd)

    a.movz(13, 0)             # t = 0
    a.mov_reg(14, 2)          # pol_row = policy_base
    a.lsl_imm(15, 7, 1)       # row_stride_bytes = S * 2

    a.label("ro_loop")
    a.cmp_reg(13, 11)
    a.b_cond("ge", "ro_done")

    a.ldrsh_x_idx_lsl1(16, 14, 8)  # x16 = s_next = pol_row[s]
    a.ldr_d_idx_lsl3(15, 10, 13)   # d15 = pt = price_ptr[t]

    # Compute b (d16) and d (d17)
    a.fmov_d_xzr(16)
    a.fmov_d_xzr(17)
    a.cmp_reg(16, 8)
    a.b_cond("gt", "ro_chg")
    a.b_cond("lt", "ro_dis")
    a.b("ro_step_ready")

    a.label("ro_chg")
    a.sub_reg(17, 16, 8)
    a.scvtf_d_x(16, 17)
    a.fmul_d(16, 16, 6)       # b = (s_next - s) * chg_scale
    a.b("ro_step_ready")

    a.label("ro_dis")
    a.sub_reg(17, 8, 16)
    a.scvtf_d_x(17, 17)
    a.fmul_d(17, 17, 7)       # d = (s - s_next) * dis_scale

    a.label("ro_step_ready")
    # gross_t = pt * (d - b) -> d18
    a.fsub_d(18, 17, 16)
    a.fmul_d(18, 15, 18)
    # deg_t = kappa * (b + d) -> d19
    a.fadd_d(19, 16, 17)
    a.fmul_d(19, 4, 19)

    a.fadd_d(9, 9, 18)        # gross_arb += gross_t
    a.fadd_d(10, 10, 19)      # deg_cost += deg_t
    a.fadd_d(11, 11, 16)      # total_chg += b
    a.fadd_d(12, 12, 17)      # total_dis += d

    # If pt < 0.0: neg_chg += b; neg_rev += gross_t - deg_t
    a.fcmp_d_zero(15)
    a.b_cond("ge", "ro_not_neg")
    a.fadd_d(13, 13, 16)
    a.fsub_d(20, 18, 19)
    a.fadd_d(14, 14, 20)
    a.label("ro_not_neg")

    # s = s_next
    a.mov_reg(8, 16)

    # If flags & 1: write (b, d, s * delta_e) to traj_ptr
    a.cbz(9, "ro_no_traj_wr")
    a.str_d_uoff(16, 12, 0)
    a.str_d_uoff(17, 12, 8)
    a.scvtf_d_x(20, 8)
    a.fmul_d(20, 20, 5)       # soc_after = s * delta_e
    a.str_d_uoff(20, 12, 16)
    a.add_imm(12, 12, 24)
    a.label("ro_no_traj_wr")

    a.add_reg(14, 14, 15)     # pol_row += S * 2
    a.add_imm(13, 13, 1)      # t += 1
    a.b("ro_loop")

    a.label("ro_done")
    # Compute summary metrics and write 12 doubles (96 bytes) to result record:
    # res_ptr = out_ptr + 64 + scen_idx * 96 -> x14
    a.ldr_x_sp(14, OFF_OUT_PTR)
    a.movz(15, 96)
    a.mul(15, 0, 15)
    a.add_imm(14, 14, 64)
    a.add_reg(14, 14, 15)

    # d15 = rollout_net = gross_arb - deg_cost
    a.fsub_d(15, 9, 10)
    # d16 = efc = total_dis / E_max
    a.fdiv_d(16, 12, 0)
    # d17 = neg_share = (rollout_net > 0 ? neg_rev / rollout_net : 0.0)
    a.fmov_d_xzr(17)
    a.fcmp_d_zero(15)
    a.b_cond("le", "ro_neg_share_done")
    a.fdiv_d(17, 14, 15)
    a.label("ro_neg_share_done")
    # d18 = final_soc = s * delta_e
    a.scvtf_d_x(18, 8)
    a.fmul_d(18, 18, 5)
    # d19 = rev_per_kw_yr = rollout_net / (1000.0 * P_max)
    a.mov_f64_const(20, 15, 1000.0)
    a.fmul_d(20, 20, 1)
    a.fdiv_d(19, 15, 20)

    # Store 12 doubles at res_ptr
    a.str_d_uoff(8, 14, 0)    # v0_optimal_usd
    a.str_d_uoff(15, 14, 8)   # rollout_net_usd
    a.str_d_uoff(9, 14, 16)   # gross_arb_usd
    a.str_d_uoff(10, 14, 24)  # deg_cost_usd
    a.str_d_uoff(11, 14, 32)  # total_charge_mwh
    a.str_d_uoff(12, 14, 40)  # total_discharge_mwh
    a.str_d_uoff(16, 14, 48)  # equiv_full_cycles
    a.str_d_uoff(13, 14, 56)  # neg_price_charge_mwh
    a.str_d_uoff(14, 14, 64)  # neg_price_rev_usd
    a.str_d_uoff(17, 14, 72)  # neg_price_share
    a.str_d_uoff(18, 14, 80)  # final_soc_mwh
    a.str_d_uoff(19, 14, 88)  # rev_per_kw_yr

    # Post-compute finiteness check on all 12 result doubles (rejects NaN/±Inf)
    a.movz(15, 0x7FF0, 48)    # 0x7FF0000000000000
    a.movz(16, 0)             # k = 0
    a.label("ro_fin_loop")
    a.cmp_imm(16, 12)
    a.b_cond("ge", "ro_fin_done")
    a.ldr_x_idx_lsl3(17, 14, 16)
    a.and_reg(17, 17, 15)
    a.cmp_reg(17, 15)
    a.b_cond("eq", "fail_nonfinite")
    a.add_imm(16, 16, 1)
    a.b("ro_fin_loop")
    a.label("ro_fin_done")

    # Defense-in-depth terminal feasibility check: final s < s_term_min or v0 <= -1e200
    a.ldr_w_uoff(15, 4, 12)   # s_term_min
    a.cmp_reg(8, 15)
    a.b_cond("lo", "fail_infeasible")
    a.mov_f64_const(20, 15, -1e200)
    a.fcmp_d(8, 20)
    a.b_cond("le", "fail_infeasible")
    a.ret()

    # =========================================================================
    # Deterministic Error Exit Handlers
    # =========================================================================
    for name, code in [
        ("fail_usage", EXIT_USAGE),
        ("fail_open_in", EXIT_OPEN_IN),
        ("fail_stat_in", EXIT_STAT_IN),
        ("fail_bad_magic", EXIT_BAD_MAGIC),
        ("fail_bad_header", EXIT_BAD_HEADER),
        ("fail_size_mismatch", EXIT_SIZE_MISMATCH),
        ("fail_nonfinite", EXIT_NONFINITE),
        ("fail_bad_scenario", EXIT_BAD_SCENARIO),
        ("fail_alias_io", EXIT_ALIAS_IO),
        ("fail_open_out", EXIT_OPEN_OUT),
        ("fail_mmap", EXIT_MMAP_FAIL),
        ("fail_write", EXIT_WRITE_FAIL),
        ("fail_infeasible", EXIT_INFEASIBLE),
    ]:
        a.label(name)
        exit_with(code)

    a.label("do_exit")
    a.movz(16, SYS_EXIT)
    a.svc80()
    # Unreachable fallback
    a.b("do_exit")

    return a.finalize()


def pad8(b: bytes) -> bytes:
    r = len(b) % 8
    return b if r == 0 else b + b"\x00" * (8 - r)


def build_macho(code_bytes: bytes) -> bytes:
    """Wrap raw AArch64 machine code in a minimal zero-dylib ARM64 Mach-O executable."""
    page = 0x4000  # 16 KiB Apple Silicon page
    text_off = 0x1000
    text_vm = 0x100000000 + text_off
    if text_off + len(code_bytes) > page:
        raise RuntimeError(
            f"Code size {len(code_bytes)} exceeds single 16 KiB __TEXT page "
            f"(limit {page - text_off} B)"
        )

    # Single defined symbol "_main" in __LINKEDIT so `nm -u` exits 0 with empty output
    strtab = b"\x00_main\x00\x00\x00"
    sym_off = page
    nlist_main = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, text_vm)
    str_off = sym_off + len(nlist_main)
    linkedit_data = nlist_main + strtab

    lc_pagezero = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__PAGEZERO".ljust(16, b"\x00"),
        0, 0x100000000, 0, 0, 0, 0, 0, 0,
    )
    lc_text_seg = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72 + 80, b"__TEXT".ljust(16, b"\x00"),
        0x100000000, page, 0, page, 5, 5, 1, 0,
    )
    lc_text_sec = struct.pack(
        "<16s16sQQIIIIIIII",
        b"__text".ljust(16, b"\x00"),
        b"__TEXT".ljust(16, b"\x00"),
        text_vm, len(code_bytes), text_off, 2, 0, 0,
        0x80000400, 0, 0, 0,
    )
    lc_linkedit = struct.pack(
        "<II16sQQQQIIII",
        0x19, 72, b"__LINKEDIT".ljust(16, b"\x00"),
        0x100000000 + page, page, page, len(linkedit_data), 1, 1, 0, 0,
    )
    dylinker_raw = pad8(struct.pack("<III", 0xE, 0, 12) + b"/usr/lib/dyld\x00")
    lc_dylinker = struct.pack("<III", 0xE, len(dylinker_raw), 12) + dylinker_raw[12:]
    lc_main = struct.pack("<IIQQ", 0x80000028, 24, text_off, 0)
    lc_build = struct.pack("<IIIIII", 0x32, 24, 1, 0x000E0000, 0x000E0000, 0)
    lc_symtab = struct.pack("<IIIIII", 0x2, 24, sym_off, 1, str_off, len(strtab))
    lc_dysymtab = struct.pack("<II" + "I" * 18, 0xB, 80, 0, 0, 0, 1, 1, 0, *([0] * 12))

    cmd_list = [
        lc_pagezero,
        lc_text_seg + lc_text_sec,
        lc_linkedit,
        lc_dylinker,
        lc_main,
        lc_build,
        lc_symtab,
        lc_dysymtab,
    ]
    cmds = b"".join(cmd_list)
    flags = 0x1 | 0x4 | 0x80 | 0x200000  # MH_NOUNDEFS|MH_DYLDLINK|MH_TWOLEVEL|MH_PIE
    header = struct.pack(
        "<IIIIIIII",
        0xFEEDFACF, 0x0100000C, 0, 2, len(cmd_list), len(cmds), flags, 0,
    )

    buf = bytearray(page + len(linkedit_data))
    buf[0 : len(header)] = header
    buf[len(header) : len(header) + len(cmds)] = cmds
    buf[text_off : text_off + len(code_bytes)] = code_bytes
    buf[page : page + len(linkedit_data)] = linkedit_data
    return bytes(buf)


def main() -> int:
    code = emit_program()
    macho = build_macho(code)
    DIST_BIN.parent.mkdir(parents=True, exist_ok=True)
    DIST_BIN.write_bytes(macho)
    DIST_BIN.chmod(0o755)
    subprocess.run(["codesign", "-s", "-", "-f", str(DIST_BIN)], check=True)
    size = DIST_BIN.stat().st_size
    print(
        f"Emitted {DIST_BIN} ({size:,} bytes; __text = {len(code):,} bytes = {len(code)//4} instructions)"
    )
    if size > 65536:
        print(f"ERROR: binary exceeds 65,536 B limit ({size} B)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
