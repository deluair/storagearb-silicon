#!/usr/bin/env python3
"""Binary input/output wire format for storagearb_arm64, NEON-C, and Scalar-C.

All integers are little-endian unsigned/signed; all floating-point values are
IEEE-754 binary64 (little-endian double).

Input File Format (magic = b"SARB0001"):
  Header (64 bytes):
    0..8   : magic[8]              = b"SARB0001"
    8..12  : version               = 1 (uint32)
    12..16 : flags                 = 0 (uint32)
    16..20 : num_series            (uint32, 1..10000)
    20..24 : T                     (uint32, 1..100000)
    24..28 : num_scenarios         (uint32, 1..100000)
    28..32 : max_S                 (uint32, 2..4096)
    32..36 : num_traj_scenarios    (uint32, 0..num_scenarios)
    36..40 : reserved              = 0 (uint32)
    40..64 : pad[24]               = zeros (strictly validated)

  Price Matrix:
    num_series * T doubles (row-major: series_idx * T + t)

  Scenario Table (num_scenarios * 64 bytes each):
    0..4   : price_series_idx      (uint32, < num_series)
    4..8   : S                     (uint32, 2..max_S)
    8..12  : s_init                (uint32, < S)
    12..16 : s_term_min            (uint32, < S)
    16..24 : E_max                 (double, > 0, MWh)
    24..32 : P_max                 (double, > 0, MW)
    32..40 : eta_c                 (double, (0, 1])
    40..48 : eta_d                 (double, (0, 1])
    48..56 : kappa                 (double, >= 0, $/MWh)
    56..60 : flags                 (uint32, bit 0 = WRITE_TRAJECTORY)
    60..64 : pad                   (uint32, 0)

Output File Format (magic = b"SARO0001"):
  Header (64 bytes):
    0..8   : magic[8]              = b"SARO0001"
    8..12  : version               = 1 (uint32)
    12..16 : flags                 = 0 (uint32)
    16..20 : num_scenarios         (uint32)
    20..24 : T                     (uint32)
    24..28 : num_traj_scenarios    (uint32)
    28..32 : reserved              = 0 (uint32)
    32..40 : kernel_ticks          (uint64, CNTVCT_EL0 delta around DP loop)
    40..48 : cntfrq_hz             (uint64, CNTFRQ_EL0)
    48..56 : total_ticks           (uint64, CNTVCT_EL0 delta whole solve)
    56..64 : paired_batches        (uint64, count of 2-wide NEON batches run)

  Scenario Results (num_scenarios * 96 bytes each, 12 doubles):
    0..8   : v0_optimal_usd        (double, V_0[s_init] from backward induction)
    8..16  : rollout_net_usd       (double, exact forward-rollout net profit)
    16..24 : gross_arb_usd         (double, sum p_t * (d_t - b_t))
    24..32 : deg_cost_usd          (double, sum kappa * (b_t + d_t))
    32..40 : total_charge_mwh      (double, sum b_t)
    40..48 : total_discharge_mwh   (double, sum d_t)
    48..56 : equiv_full_cycles     (double, total_discharge_mwh / E_max)
    56..64 : neg_price_charge_mwh  (double, sum_{p_t<0} b_t)
    64..72 : neg_price_rev_usd     (double, sum_{p_t<0} [p_t*(d_t-b_t) - kappa*(b_t+d_t)])
    72..80 : neg_price_share       (double, neg_price_rev_usd / rollout_net_usd if >0 else 0)
    80..88 : final_soc_mwh         (double, s_T * delta_e)
    88..96 : rev_per_kw_yr         (double, rollout_net_usd / (1000.0 * P_max))

  Optional Trajectories (num_traj_scenarios blocks, in ascending scenario index order):
    Each block has T * 3 doubles = T * 24 bytes:
      for t = 0..T-1: (charge_t_mw, discharge_t_mw, soc_after_t_mwh)
"""
from __future__ import annotations

import dataclasses
import math
import struct
from pathlib import Path

import numpy as np

INPUT_MAGIC = b"SARB0001"
OUTPUT_MAGIC = b"SARO0001"
FORMAT_VERSION = 1

FLAG_WRITE_TRAJECTORY = 1

INPUT_HEADER_FMT = "<8sIIIIIIII24s"
INPUT_HEADER_SIZE = struct.calcsize(INPUT_HEADER_FMT)
assert INPUT_HEADER_SIZE == 64

SCENARIO_SPEC_FMT = "<IIIIdddddII"
SCENARIO_SPEC_SIZE = struct.calcsize(SCENARIO_SPEC_FMT)
assert SCENARIO_SPEC_SIZE == 64

OUTPUT_HEADER_FMT = "<8sIIIIIIQQQQ"
OUTPUT_HEADER_SIZE = struct.calcsize(OUTPUT_HEADER_FMT)
assert OUTPUT_HEADER_SIZE == 64

RESULT_REC_FMT = "<12d"
RESULT_REC_SIZE = struct.calcsize(RESULT_REC_FMT)
assert RESULT_REC_SIZE == 96

# Deterministic exit codes (0..13) shared across ARM64, NEON-C, and Scalar-C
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


@dataclasses.dataclass(frozen=True)
class ScenarioSpec:
    price_series_idx: int
    S: int
    s_init: int
    s_term_min: int
    E_max: float
    P_max: float
    eta_c: float
    eta_d: float
    kappa: float
    write_trajectory: bool = False


@dataclasses.dataclass(frozen=True)
class ScenarioResult:
    v0_optimal_usd: float
    rollout_net_usd: float
    gross_arb_usd: float
    deg_cost_usd: float
    total_charge_mwh: float
    total_discharge_mwh: float
    equiv_full_cycles: float
    neg_price_charge_mwh: float
    neg_price_rev_usd: float
    neg_price_share: float
    final_soc_mwh: float
    rev_per_kw_yr: float


@dataclasses.dataclass(frozen=True)
class ParsedOutput:
    num_scenarios: int
    T: int
    num_traj_scenarios: int
    kernel_ticks: int
    cntfrq_hz: int
    total_ticks: int
    paired_batches: int
    results: list[ScenarioResult]
    trajectories: list[np.ndarray]  # Each shape (T, 3): [charge, discharge, soc_after]

    @property
    def kernel_ns(self) -> int:
        # Overflow-safe (ticks * 1e9) / freq
        if self.cntfrq_hz <= 0:
            return 0
        q, r = divmod(self.kernel_ticks, self.cntfrq_hz)
        return q * 1_000_000_000 + (r * 1_000_000_000) // self.cntfrq_hz

    @property
    def total_ns(self) -> int:
        if self.cntfrq_hz <= 0:
            return 0
        q, r = divmod(self.total_ticks, self.cntfrq_hz)
        return q * 1_000_000_000 + (r * 1_000_000_000) // self.cntfrq_hz


def write_input_file(
    path: Path,
    prices: np.ndarray,
    scenarios: list[ScenarioSpec],
) -> None:
    prices_f64 = np.ascontiguousarray(prices, dtype="<f8")
    if prices_f64.ndim != 2:
        raise ValueError(f"prices must be 2D (num_series, T), got {prices_f64.shape}")
    num_series, T = prices_f64.shape
    num_scenarios = len(scenarios)
    if num_scenarios == 0:
        raise ValueError("scenarios must be non-empty")
    max_S = max(sc.S for sc in scenarios)
    num_traj = sum(1 for sc in scenarios if sc.write_trajectory)

    header = struct.pack(
        INPUT_HEADER_FMT,
        INPUT_MAGIC,
        FORMAT_VERSION,
        0,
        num_series,
        T,
        num_scenarios,
        max_S,
        num_traj,
        0,
        b"\x00" * 24,
    )

    spec_chunks = bytearray(num_scenarios * SCENARIO_SPEC_SIZE)
    for i, sc in enumerate(scenarios):
        flags = FLAG_WRITE_TRAJECTORY if sc.write_trajectory else 0
        struct.pack_into(
            SCENARIO_SPEC_FMT,
            spec_chunks,
            i * SCENARIO_SPEC_SIZE,
            sc.price_series_idx,
            sc.S,
            sc.s_init,
            sc.s_term_min,
            float(sc.E_max),
            float(sc.P_max),
            float(sc.eta_c),
            float(sc.eta_d),
            float(sc.kappa),
            flags,
            0,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(header)
        f.write(prices_f64.tobytes())
        f.write(spec_chunks)


def read_output_file(path: Path) -> ParsedOutput:
    raw = path.read_bytes()
    if len(raw) < OUTPUT_HEADER_SIZE:
        raise ValueError(f"Output file too short: {len(raw)} bytes")
    (
        magic,
        version,
        _flags,
        num_scenarios,
        T,
        num_traj,
        _reserved,
        kernel_ticks,
        cntfrq_hz,
        total_ticks,
        paired_batches,
    ) = struct.unpack_from(OUTPUT_HEADER_FMT, raw, 0)
    if magic != OUTPUT_MAGIC:
        raise ValueError(f"Bad output magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Bad output version: {version}")

    expected_size = (
        OUTPUT_HEADER_SIZE
        + num_scenarios * RESULT_REC_SIZE
        + num_traj * T * 3 * 8
    )
    if len(raw) != expected_size:
        raise ValueError(f"Output size mismatch: got {len(raw)}, expected {expected_size}")

    results: list[ScenarioResult] = []
    off = OUTPUT_HEADER_SIZE
    for _ in range(num_scenarios):
        vals = struct.unpack_from(RESULT_REC_FMT, raw, off)
        results.append(ScenarioResult(*vals))
        off += RESULT_REC_SIZE

    trajectories: list[np.ndarray] = []
    traj_bytes = T * 3 * 8
    for _ in range(num_traj):
        arr = np.frombuffer(raw, dtype="<f8", count=T * 3, offset=off).reshape(T, 3).copy()
        trajectories.append(arr)
        off += traj_bytes

    return ParsedOutput(
        num_scenarios=num_scenarios,
        T=T,
        num_traj_scenarios=num_traj,
        kernel_ticks=kernel_ticks,
        cntfrq_hz=cntfrq_hz,
        total_ticks=total_ticks,
        paired_batches=paired_batches,
        results=results,
        trajectories=trajectories,
    )


def compute_step_limits(
    S: int, E_max: float, P_max: float, eta_c: float, eta_d: float
) -> tuple[float, int, int]:
    """Return (delta_e, K_c, K_d) matching the C and ARM64 kernels exactly.

    Clamps ratios >= (S - 1) before floor/int conversion so extreme finite
    power-to-energy ratios cannot overflow integer conversion.
    """
    sm1 = S - 1
    delta_e = E_max / float(sm1)
    if not (delta_e > 0.0 and math.isfinite(delta_e)):
        raise ValueError(f"Invalid grid spacing delta_e={delta_e}")
    chg_scale = delta_e / eta_c
    dis_scale = eta_d * delta_e
    if not (chg_scale > 0.0 and math.isfinite(chg_scale) and dis_scale > 0.0 and math.isfinite(dis_scale)):
        raise ValueError("Grid scaling underflowed or overflowed")

    raw_c = (eta_c * P_max) / delta_e + 1e-12
    raw_d = P_max / dis_scale + 1e-12
    if not (raw_c >= 1.0):
        kc = 0
    elif raw_c >= float(sm1):
        kc = sm1
    else:
        kc = math.floor(raw_c)

    if not (raw_d >= 1.0):
        kd = 0
    elif raw_d >= float(sm1):
        kd = sm1
    else:
        kd = math.floor(raw_d)
    return delta_e, kc, kd
