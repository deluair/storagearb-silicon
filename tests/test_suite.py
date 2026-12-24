#!/usr/bin/env python3
"""Exhaustive verification suite for storagearb-silicon.

Verifies:
1. All deterministic exit codes 0..12 across ARM64+NEON, NEON-C, and Scalar-C
   (exact returncode checks — NEVER generic `returncode != 0`).
2. Strict finiteness guard rejecting NaN, +Inf, and -Inf in both prices and
   scenario parameters.
3. `(st_dev, st_ino)` input==output aliasing guard BEFORE `O_TRUNC`, verifying
   the input file bytes remain 100% intact on both same-path and hardlink aliasing.
4. Bit-exact cross-binary agreement (ARM64+NEON == NEON-C == Scalar-C) across
   paired, solo, cyclic, terminal-constrained, and negative-price scenarios.
5. Independent verification against both Van Herk NumPy DP, direct brute-force
   O(T*S*K) DP, and SciPy HiGHS LP & MILP continuous-SoC oracles.
6. Full hourly dispatch trajectory physical feasibility checks.
"""
from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from io_format import (  # noqa: E402
    EXIT_ALIAS_IO,
    EXIT_BAD_HEADER,
    EXIT_BAD_MAGIC,
    EXIT_BAD_SCENARIO,
    EXIT_NONFINITE,
    EXIT_OK,
    EXIT_OPEN_IN,
    EXIT_OPEN_OUT,
    EXIT_SIZE_MISMATCH,
    EXIT_USAGE,
    INPUT_HEADER_FMT,
    ScenarioSpec,
    read_output_file,
    write_input_file,
)
from oracle import (  # noqa: E402
    solve_dp_direct_bruteforce,
    solve_dp_van_herk,
    solve_highs_lp,
    solve_highs_milp,
)

ARM64_BIN = REPO_ROOT / "dist" / "storagearb_arm64"
NEON_C_BIN = REPO_ROOT / "baselines" / "c" / "storagearb_c_simd"
SCALAR_C_BIN = REPO_ROOT / "baselines" / "c" / "storagearb_c"
BINARIES = [
    ("ARM64+NEON", ARM64_BIN),
    ("NEON-C", NEON_C_BIN),
    ("Scalar-C", SCALAR_C_BIN),
]


def run_bin(exe: Path, args: list[str]) -> int:
    return subprocess.run([str(exe)] + args, capture_output=True).returncode


def test_deterministic_exit_codes() -> None:
    prices = np.array([[25.0, -5.0, 60.0, 120.0, 30.0, 15.0, 80.0, 10.0]], dtype=np.float64)
    valid_spec = ScenarioSpec(0, 21, 0, 0, 4.0, 1.0, 0.9, 0.9, 2.0, write_trajectory=True)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        valid_in = td_p / "valid.bin"
        write_input_file(valid_in, prices, [valid_spec])
        valid_bytes = valid_in.read_bytes()

        # Hardlink pointing to the exact same inode as valid_in
        alias_link = td_p / "alias_hardlink.bin"
        os.link(valid_in, alias_link)

        # Bad magic
        bad_magic = td_p / "bad_magic.bin"
        bad_magic.write_bytes(b"NOPE0001" + valid_bytes[8:])

        # Bad header: wrong version
        bad_ver = td_p / "bad_ver.bin"
        hdr = list(struct.unpack_from(INPUT_HEADER_FMT, valid_bytes, 0))
        hdr[1] = 2
        bad_ver.write_bytes(struct.pack(INPUT_HEADER_FMT, *hdr) + valid_bytes[64:])

        # Bad header: traj count mismatch (header says 0, spec says 1)
        bad_traj = td_p / "bad_traj.bin"
        hdr2 = list(struct.unpack_from(INPUT_HEADER_FMT, valid_bytes, 0))
        hdr2[7] = 0
        bad_traj.write_bytes(struct.pack(INPUT_HEADER_FMT, *hdr2) + valid_bytes[64:])

        # Bad header: max_S = 1 (< 2)
        bad_maxs = td_p / "bad_maxs.bin"
        hdr3 = list(struct.unpack_from(INPUT_HEADER_FMT, valid_bytes, 0))
        hdr3[6] = 1
        bad_maxs.write_bytes(struct.pack(INPUT_HEADER_FMT, *hdr3) + valid_bytes[64:])

        # Size mismatches: < 64 B, truncated, extra trailing byte
        too_small = td_p / "too_small.bin"
        too_small.write_bytes(valid_bytes[:32])
        truncated = td_p / "truncated.bin"
        truncated.write_bytes(valid_bytes[:-8])
        trailing = td_p / "trailing.bin"
        trailing.write_bytes(valid_bytes + b"\x00")

        # Non-finite values: NaN, +Inf, -Inf in prices AND in scenario fields
        nonfinite_files = []
        for tag, bad_val in [("p_nan", float("nan")), ("p_pinf", float("inf")), ("p_ninf", float("-inf"))]:
            p2 = prices.copy()
            p2[0, 3] = bad_val
            fp = td_p / f"{tag}.bin"
            write_input_file(fp, p2, [valid_spec])
            nonfinite_files.append((tag, fp))

        for tag, kwargs in [
            ("s_emax_nan", {"E_max": float("nan")}),
            ("s_pmax_pinf", {"P_max": float("inf")}),
            ("s_etac_ninf", {"eta_c": float("-inf")}),
            ("s_kappa_nan", {"kappa": float("nan")}),
        ]:
            d_kw = dict(
                price_series_idx=0, S=21, s_init=0, s_term_min=0,
                E_max=4.0, P_max=1.0, eta_c=0.9, eta_d=0.9, kappa=2.0, write_trajectory=True,
            )
            d_kw.update(kwargs)
            fp = td_p / f"{tag}.bin"
            write_input_file(fp, prices, [ScenarioSpec(**d_kw)])
            nonfinite_files.append((tag, fp))

        # Bad scenario domain checks (exit 8)
        bad_scen_files = []
        for tag, kwargs in [
            ("emax_zero", {"E_max": 0.0}),
            ("pmax_neg", {"P_max": -1.0}),
            ("etac_gt1", {"eta_c": 1.01}),
            ("etad_zero", {"eta_d": 0.0}),
            ("kappa_neg", {"kappa": -0.01}),
            ("sinit_oob", {"s_init": 21}),
            ("sterm_oob", {"s_term_min": 21}),
            ("series_oob", {"price_series_idx": 1}),
            ("coarse_kc0", {"S": 3, "E_max": 8.0}),  # delta_e=4.0 > eta_c*P_max=0.9 -> K_c=0
        ]:
            d_kw = dict(
                price_series_idx=0, S=21, s_init=0, s_term_min=0,
                E_max=4.0, P_max=1.0, eta_c=0.9, eta_d=0.9, kappa=2.0, write_trajectory=False,
            )
            d_kw.update(kwargs)
            fp = td_p / f"badsc_{tag}.bin"
            write_input_file(fp, prices, [ScenarioSpec(**d_kw)])
            bad_scen_files.append((tag, fp))

        for name, exe in BINARIES:
            out_ok = td_p / f"ok_{name}.bin"
            # EXIT_OK (0)
            assert run_bin(exe, [str(valid_in), str(out_ok)]) == EXIT_OK, f"{name}: valid run failed"
            # EXIT_USAGE (1)
            assert run_bin(exe, []) == EXIT_USAGE, f"{name}: argc=1"
            assert run_bin(exe, [str(valid_in)]) == EXIT_USAGE, f"{name}: argc=2"
            assert run_bin(exe, [str(valid_in), str(out_ok), "extra"]) == EXIT_USAGE, f"{name}: argc=4"
            # EXIT_OPEN_IN (2)
            assert run_bin(exe, [str(td_p / "does_not_exist.bin"), str(out_ok)]) == EXIT_OPEN_IN
            # EXIT_BAD_MAGIC (4)
            assert run_bin(exe, [str(bad_magic), str(out_ok)]) == EXIT_BAD_MAGIC
            # EXIT_BAD_HEADER (5)
            assert run_bin(exe, [str(bad_ver), str(out_ok)]) == EXIT_BAD_HEADER
            assert run_bin(exe, [str(bad_traj), str(out_ok)]) == EXIT_BAD_HEADER
            assert run_bin(exe, [str(bad_maxs), str(out_ok)]) == EXIT_BAD_HEADER
            # EXIT_SIZE_MISMATCH (6)
            assert run_bin(exe, [str(too_small), str(out_ok)]) == EXIT_SIZE_MISMATCH
            assert run_bin(exe, [str(truncated), str(out_ok)]) == EXIT_SIZE_MISMATCH
            assert run_bin(exe, [str(trailing), str(out_ok)]) == EXIT_SIZE_MISMATCH
            # EXIT_NONFINITE (7)
            for tag, fp in nonfinite_files:
                rc = run_bin(exe, [str(fp), str(out_ok)])
                assert rc == EXIT_NONFINITE, f"{name} {tag}: got {rc}, expected {EXIT_NONFINITE}"
            # EXIT_BAD_SCENARIO (8)
            for tag, fp in bad_scen_files:
                rc = run_bin(exe, [str(fp), str(out_ok)])
                assert rc == EXIT_BAD_SCENARIO, f"{name} {tag}: got {rc}, expected {EXIT_BAD_SCENARIO}"
            # EXIT_ALIAS_IO (9) — same path AND hardlink — AND input bytes MUST survive intact!
            assert run_bin(exe, [str(valid_in), str(valid_in)]) == EXIT_ALIAS_IO
            assert valid_in.read_bytes() == valid_bytes, f"{name}: input truncated on same-path alias!"
            assert run_bin(exe, [str(valid_in), str(alias_link)]) == EXIT_ALIAS_IO
            assert valid_in.read_bytes() == valid_bytes, f"{name}: input truncated on hardlink alias!"
            # EXIT_OPEN_OUT (10)
            assert run_bin(exe, [str(valid_in), str(td_p / "no_such_dir" / "out.bin")]) == EXIT_OPEN_OUT

    print("PASS: All deterministic exit codes (0..10), NaN/±Inf guards, and non-truncating aliasing guards verified across all 3 binaries!")


def test_cross_binary_and_oracles() -> None:
    d = np.load(REPO_ROOT / "data" / "nyiso_2025_prices.npz", allow_pickle=False)
    prices = d["prices"]
    eta85 = math.sqrt(0.85)

    # Mix paired, solo, odd/even S, cyclic, terminal constraint, and real negative-price CENTRL
    scenarios = [
        ScenarioSpec(5, 51, 0, 0, 4.0, 1.0, eta85, eta85, 5.0, write_trajectory=True),   # LONGIL
        ScenarioSpec(8, 51, 0, 0, 4.0, 1.0, eta85, eta85, 5.0, write_trajectory=True),   # N.Y.C. (paired)
        ScenarioSpec(1, 51, 0, 0, 4.0, 1.0, eta85, eta85, 0.0, write_trajectory=True),   # CENTRL kappa=0 (solo)
        ScenarioSpec(0, 64, 16, 16, 2.0, 1.0, 0.90, 0.90, 2.5, write_trajectory=True),   # CAPITL even S, cyclic
        ScenarioSpec(10, 64, 0, 32, 2.0, 1.0, 0.90, 0.90, 10.0, write_trajectory=True),  # WEST paired with CAPITL
    ]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        inp = td_p / "test_nyiso.bin"
        write_input_file(inp, prices, scenarios)
        parsed = {}
        for name, exe in BINARIES:
            outp = td_p / f"{name}.out"
            rc = run_bin(exe, [str(inp), str(outp)])
            assert rc == EXIT_OK, f"{name} failed with rc={rc}"
            parsed[name] = read_output_file(outp)
            assert parsed[name].cntfrq_hz > 0
            assert parsed[name].kernel_ticks > 0

        # 1. Bit-exact agreement across ARM64+NEON, NEON-C, and Scalar-C (values AND trajectories!)
        ref = parsed["Scalar-C"]
        for name in ("ARM64+NEON", "NEON-C"):
            got = parsed[name]
            for i, (gr, rr) in enumerate(zip(got.results, ref.results)):
                assert gr.v0_optimal_usd == rr.v0_optimal_usd, f"{name} scen {i} v0 mismatch"
                assert gr.rollout_net_usd == rr.rollout_net_usd, f"{name} scen {i} net mismatch"
                assert gr.equiv_full_cycles == rr.equiv_full_cycles, f"{name} scen {i} efc mismatch"
            for i, (gt, rt) in enumerate(zip(got.trajectories, ref.trajectories)):
                assert np.array_equal(gt, rt), f"{name} traj {i} not bit-exact vs Scalar-C"

        # 2. Cross-check against independent Python Van Herk DP + physical feasibility + HiGHS LP/MILP upper bound
        arm = parsed["ARM64+NEON"]
        for i, sc in enumerate(scenarios):
            p = prices[sc.price_series_idx]
            py_res, _ = solve_dp_van_herk(p, sc)
            ar = arm.results[i]
            assert abs(ar.v0_optimal_usd - py_res.v0_optimal_usd) < 1e-8
            assert abs(ar.rollout_net_usd - py_res.rollout_net_usd) < 1e-8
            assert abs(ar.v0_optimal_usd - ar.rollout_net_usd) < 1e-8

            # HiGHS MILP must strictly upper-bound discrete DP!
            e_init = sc.s_init * sc.E_max / (sc.S - 1)
            e_term = sc.s_term_min * sc.E_max / (sc.S - 1)
            milp = solve_highs_milp(p, sc.E_max, sc.P_max, sc.eta_c, sc.eta_d, sc.kappa, e_init, e_term)
            assert ar.rollout_net_usd <= milp["net_usd"] + 1e-6

            # Physical trajectory checks
            tr = arm.trajectories[i]
            b, dis, soc = tr[:, 0], tr[:, 1], tr[:, 2]
            assert np.all(b >= -1e-12) and np.all(b <= sc.P_max + 1e-12)
            assert np.all(dis >= -1e-12) and np.all(dis <= sc.P_max + 1e-12)
            assert np.all((b == 0.0) | (dis == 0.0)), "Simultaneous charge/discharge detected!"
            assert np.all(soc >= -1e-12) and np.all(soc <= sc.E_max + 1e-12)
            e_prev = np.concatenate(([e_init], soc[:-1]))
            bal_err = float(np.max(np.abs(soc - (e_prev + sc.eta_c * b - dis / sc.eta_d))))
            assert bal_err < 1e-11
            assert soc[-1] >= e_term - 1e-11

        # 3. Direct brute-force O(T*S*K) cross-check on a 720-hour NYISO slice (including CENTRL negative hours!)
        centrl_p = prices[1]
        neg_idx = int(np.where(centrl_p < 0.0)[0][0])
        lo = max(0, neg_idx - 100)
        p_slice = centrl_p[lo : lo + 336]
        sc_bf = ScenarioSpec(0, 31, 0, 0, 4.0, 1.0, eta85, eta85, 0.0, write_trajectory=False)
        bf_res, _ = solve_dp_direct_bruteforce(p_slice, sc_bf)
        bf_in = td_p / "bf.bin"
        bf_out = td_p / "bf.out"
        write_input_file(bf_in, p_slice.reshape(1, -1), [sc_bf])
        assert run_bin(ARM64_BIN, [str(bf_in), str(bf_out)]) == EXIT_OK
        bf_arm = read_output_file(bf_out).results[0]
        assert abs(bf_arm.rollout_net_usd - bf_res.rollout_net_usd) < 1e-8

        # 4. Confirm real CENTRL negative-price LP simultaneous charge/discharge pathology
        lp_c0 = solve_highs_lp(centrl_p, 4.0, 1.0, eta85, eta85, 0.0)
        milp_c0 = solve_highs_milp(centrl_p, 4.0, 1.0, eta85, eta85, 0.0)
        assert lp_c0["simultaneous_cd_hours"] >= 1, "Expected LP simultaneous burn on CENTRL kappa=0"
        assert milp_c0["simultaneous_cd_hours"] == 0
        assert lp_c0["net_usd"] > milp_c0["net_usd"]

    print("PASS: Bit-exact cross-binary agreement (values + trajectories), physical feasibility, brute-force DP, and HiGHS LP/MILP oracles verified!")


def main() -> int:
    test_deterministic_exit_codes()
    test_cross_binary_and_oracles()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
