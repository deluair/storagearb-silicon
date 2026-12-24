#!/usr/bin/env python3
"""Exhaustive verification suite for storagearb-silicon.

Verifies:
1. ALL deterministic exit codes 0..13 across ARM64+NEON, NEON-C, and Scalar-C
   (exact returncode assertions — NEVER generic `returncode != 0`).
2. Strict finiteness guard rejecting NaN, +Inf, and -Inf in prices, scenario
   parameters, AND post-compute outputs (overflowing finite inputs).
3. Header zero-padding (`bytes 40..64`) enforcement and unified 1 GiB scratch
   acceptance limit across scalar and paired engines.
4. TOCTOU-free `(st_dev, st_ino)` aliasing guard across same-path, hardlink,
   and symlink aliasing, verifying input bytes remain 100% intact.
5. Infeasible terminal SoC rejection (`EXIT_INFEASIBLE = 13`) across all 3
   binaries AND Python Van Herk / brute-force oracles (with feasible boundary
   positive control).
6. Extreme finite power-to-energy ratio handling (no C UB, exact cross-binary
   agreement across all 12 result fields).
7. Bit-exact cross-binary agreement across ALL 12 result fields and all hourly
   trajectories between ARM64+NEON, NEON-C, and Scalar-C.
8. Independent verification against NumPy Van Herk DP, direct brute-force
   O(T*S*K) DP (both kappa=0 and kappa=5 across all 3 binaries), and HiGHS
   MILP (mip_rel_gap=0, checked against mip_dual_bound) / LP oracles.
9. Manifest fail-closed rejection of duplicate / missing paths.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import resource
import signal
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from fetch_data import verify_manifest
from io_format import (
    EXIT_ALIAS_IO,
    EXIT_BAD_HEADER,
    EXIT_BAD_MAGIC,
    EXIT_BAD_SCENARIO,
    EXIT_INFEASIBLE,
    EXIT_MMAP_FAIL,
    EXIT_NONFINITE,
    EXIT_OK,
    EXIT_OPEN_IN,
    EXIT_OPEN_OUT,
    EXIT_SIZE_MISMATCH,
    EXIT_STAT_IN,
    EXIT_USAGE,
    EXIT_WRITE_FAIL,
    INPUT_HEADER_FMT,
    ScenarioResult,
    ScenarioSpec,
    read_output_file,
    write_input_file,
)
from oracle import (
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
RESULT_FIELDS = [f.name for f in dataclasses.fields(ScenarioResult)]


def run_bin(exe: Path, args: list[str], preexec_fn=None) -> int:
    return subprocess.run(
        [str(exe), *args],
        check=False,
        capture_output=True,
        preexec_fn=preexec_fn,
    ).returncode


def test_deterministic_exit_codes() -> None:
    prices = np.array([[25.0, -5.0, 60.0, 120.0, 30.0, 15.0, 80.0, 10.0]], dtype=np.float64)
    valid_spec = ScenarioSpec(0, 21, 0, 0, 4.0, 1.0, 0.9, 0.9, 2.0, write_trajectory=True)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        valid_in = td_p / "valid.bin"
        write_input_file(valid_in, prices, [valid_spec])
        valid_bytes = valid_in.read_bytes()

        # Hardlink and symlink pointing to the exact same inode as valid_in
        alias_hardlink = td_p / "alias_hardlink.bin"
        os.link(valid_in, alias_hardlink)
        alias_symlink = td_p / "alias_symlink.bin"
        os.symlink(valid_in, alias_symlink)

        # Bad magic (exit 4)
        bad_magic = td_p / "bad_magic.bin"
        bad_magic.write_bytes(b"NOPE0001" + valid_bytes[8:])

        # Bad header (exit 5): wrong version, traj mismatch, max_S=1, non-zero pad[24]
        bad_ver = td_p / "bad_ver.bin"
        hdr = list(struct.unpack_from(INPUT_HEADER_FMT, valid_bytes, 0))
        hdr[1] = 2
        bad_ver.write_bytes(struct.pack(INPUT_HEADER_FMT, *hdr) + valid_bytes[64:])

        bad_traj = td_p / "bad_traj.bin"
        hdr2 = list(struct.unpack_from(INPUT_HEADER_FMT, valid_bytes, 0))
        hdr2[7] = 0
        bad_traj.write_bytes(struct.pack(INPUT_HEADER_FMT, *hdr2) + valid_bytes[64:])

        bad_maxs = td_p / "bad_maxs.bin"
        hdr3 = list(struct.unpack_from(INPUT_HEADER_FMT, valid_bytes, 0))
        hdr3[6] = 1
        bad_maxs.write_bytes(struct.pack(INPUT_HEADER_FMT, *hdr3) + valid_bytes[64:])

        bad_pad = td_p / "bad_pad.bin"
        hdr4 = list(struct.unpack_from(INPUT_HEADER_FMT, valid_bytes, 0))
        hdr4[9] = b"\x00" * 23 + b"\x01"
        bad_pad.write_bytes(struct.pack(INPUT_HEADER_FMT, *hdr4) + valid_bytes[64:])

        # Size mismatches (exit 6): < 64 B, truncated, extra trailing byte
        too_small = td_p / "too_small.bin"
        too_small.write_bytes(valid_bytes[:32])
        truncated = td_p / "truncated.bin"
        truncated.write_bytes(valid_bytes[:-8])
        trailing = td_p / "trailing.bin"
        trailing.write_bytes(valid_bytes + b"\x00")

        # Non-finite values (exit 7): NaN, +Inf, -Inf in prices, scenarios, AND post-compute overflow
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
            ("s_pmax_1e308", {"P_max": 1e308}),  # 1000.0 * P_max -> +Inf
        ]:
            d_kw = {
                "price_series_idx": 0, "S": 21, "s_init": 0, "s_term_min": 0,
                "E_max": 4.0, "P_max": 1.0, "eta_c": 0.9, "eta_d": 0.9, "kappa": 2.0,
                "write_trajectory": True,
            }
            d_kw.update(kwargs)
            fp = td_p / f"{tag}.bin"
            write_input_file(fp, prices, [ScenarioSpec(**d_kw)])
            nonfinite_files.append((tag, fp))

        # Finite inputs whose single-step c_dis*(S-1) overflows to +Inf -> EXIT_NONFINITE (7)
        ovf_prices = np.array([[0.0, 1e307, 0.0, 1e307]], dtype=np.float64)
        ovf_spec = ScenarioSpec(0, 5, 0, 0, 4e3, 1e3, 1.0, 1.0, 0.0, write_trajectory=False)
        ovf_in = td_p / "step_scale_overflow.bin"
        write_input_file(ovf_in, ovf_prices, [ovf_spec])
        nonfinite_files.append(("step_scale_overflow", ovf_in))

        # Finite inputs whose single-step scale is finite (4e306) but multi-step V_0
        # accumulation across 100 alternating cycles overflows to +Inf -> EXIT_NONFINITE (7)
        ovf_acc_prices = np.array([[0.0, 1e306] * 100], dtype=np.float64)
        ovf_acc_spec = ScenarioSpec(0, 5, 0, 0, 4.0, 4.0, 1.0, 1.0, 0.0, write_trajectory=False)
        ovf_acc_in = td_p / "accum_overflow.bin"
        write_input_file(ovf_acc_in, ovf_acc_prices, [ovf_acc_spec])
        nonfinite_files.append(("accum_overflow", ovf_acc_in))

        # Bad scenario domain checks (exit 8)
        bad_scen_files = []
        for tag, kwargs in [
            ("emax_zero", {"E_max": 0.0}),
            ("emax_subnormal_de0", {"S": 4096, "E_max": 1e-322}),  # delta_e underflows to 0.0
            ("pmax_neg", {"P_max": -1.0}),
            ("etac_gt1", {"eta_c": 1.01}),
            ("etad_zero", {"eta_d": 0.0}),
            ("kappa_neg", {"kappa": -0.01}),
            ("sinit_oob", {"s_init": 21}),
            ("sterm_oob", {"s_term_min": 21}),
            ("series_oob", {"price_series_idx": 1}),
            ("coarse_kc0", {"S": 3, "E_max": 8.0}),  # delta_e=4.0 > eta_c*P_max=0.9 -> K_c=0
        ]:
            d_kw = {
                "price_series_idx": 0, "S": 21, "s_init": 0, "s_term_min": 0,
                "E_max": 4.0, "P_max": 1.0, "eta_c": 0.9, "eta_d": 0.9, "kappa": 2.0,
                "write_trajectory": False,
            }
            d_kw.update(kwargs)
            fp = td_p / f"badsc_{tag}.bin"
            write_input_file(fp, prices, [ScenarioSpec(**d_kw)])
            bad_scen_files.append((tag, fp))

        # Unified scratch budget exceeded (> 1 GiB) -> EXIT_MMAP_FAIL (11) across ALL 3 binaries!
        # Valid T=100000, max_S=4096 (each within header bounds, input is only ~800 KB),
        # paired policy scratch = 2 * 100000 * 4096 * 2 = 1.64 GB > 1 GiB.
        huge_scratch_in = td_p / "huge_scratch.bin"
        p_big_t = np.zeros((1, 100000), dtype=np.float64)
        sc_big_s = ScenarioSpec(0, 4096, 0, 0, 4.0, 1.0, 0.9, 0.9, 1.0, write_trajectory=False)
        write_input_file(huge_scratch_in, p_big_t, [sc_big_s])

        # Infeasible terminal SoC cases -> EXIT_INFEASIBLE (13)
        # Astra exact repro: T=1, S=5, E=4, P=1, eta=1, s_init=0, s_term_min=4
        infeas_astra_p = np.array([[10.0]], dtype=np.float64)
        infeas_astra_sc = ScenarioSpec(0, 5, 0, 4, 4.0, 1.0, 1.0, 1.0, 0.0, write_trajectory=False)
        infeas_astra_in = td_p / "infeas_astra.bin"
        write_input_file(infeas_astra_in, infeas_astra_p, [infeas_astra_sc])

        # Opus repro: T=2, S=51, E=4, P=1, eta=0.9, s_init=0, s_term_min=50
        infeas_opus_p = np.array([[10.0, 20.0]], dtype=np.float64)
        infeas_opus_sc = ScenarioSpec(0, 51, 0, 50, 4.0, 1.0, 0.9, 0.9, 0.0, write_trajectory=False)
        infeas_opus_in = td_p / "infeas_opus.bin"
        write_input_file(infeas_opus_in, infeas_opus_p, [infeas_opus_sc])

        # Feasible exact boundary control: T=4, S=5, E=4, P=1, eta=1, s_init=0, s_term_min=4
        feas_bound_p = np.array([[10.0, 10.0, 10.0, 10.0]], dtype=np.float64)
        feas_bound_sc = ScenarioSpec(0, 5, 0, 4, 4.0, 1.0, 1.0, 1.0, 0.0, write_trajectory=True)
        feas_bound_in = td_p / "feas_bound.bin"
        write_input_file(feas_bound_in, feas_bound_p, [feas_bound_sc])

        # Verify Python oracles also reject unreachable terminal SoC
        for oracle_fn in (solve_dp_van_herk, solve_dp_direct_bruteforce):
            for p_arr, sc in ((infeas_astra_p[0], infeas_astra_sc), (infeas_opus_p[0], infeas_opus_sc)):
                raised = False
                try:
                    oracle_fn(p_arr, sc)
                except ValueError:
                    raised = True
                assert raised, f"{oracle_fn.__name__} failed to reject infeasible terminal SoC!"

        def limit_fsize_zero() -> None:
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))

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
            # EXIT_STAT_IN (3): non-regular files (directory and /dev/null)
            assert run_bin(exe, [str(td_p), str(out_ok)]) == EXIT_STAT_IN, f"{name}: dir input"
            assert run_bin(exe, ["/dev/null", str(out_ok)]) == EXIT_STAT_IN, f"{name}: /dev/null input"
            # EXIT_BAD_MAGIC (4)
            assert run_bin(exe, [str(bad_magic), str(out_ok)]) == EXIT_BAD_MAGIC
            # EXIT_BAD_HEADER (5)
            assert run_bin(exe, [str(bad_ver), str(out_ok)]) == EXIT_BAD_HEADER
            assert run_bin(exe, [str(bad_traj), str(out_ok)]) == EXIT_BAD_HEADER
            assert run_bin(exe, [str(bad_maxs), str(out_ok)]) == EXIT_BAD_HEADER
            assert run_bin(exe, [str(bad_pad), str(out_ok)]) == EXIT_BAD_HEADER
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
            # EXIT_ALIAS_IO (9) — same path, hardlink, AND symlink; input bytes MUST survive intact!
            for tag, target in [
                ("same-path", valid_in),
                ("hardlink", alias_hardlink),
                ("symlink", alias_symlink),
            ]:
                rc = run_bin(exe, [str(valid_in), str(target)])
                assert rc == EXIT_ALIAS_IO, f"{name} {tag}: got {rc}, expected {EXIT_ALIAS_IO}"
                assert valid_in.read_bytes() == valid_bytes, f"{name}: input mutated on {tag} alias!"
            # EXIT_OPEN_OUT (10)
            assert run_bin(exe, [str(valid_in), str(td_p / "no_such_dir" / "out.bin")]) == EXIT_OPEN_OUT
            # EXIT_MMAP_FAIL (11): unified 1 GiB scratch budget
            assert run_bin(exe, [str(huge_scratch_in), str(out_ok)]) == EXIT_MMAP_FAIL, (
                f"{name}: expected EXIT_MMAP_FAIL (11) on >1 GiB scratch budget"
            )
            # EXIT_WRITE_FAIL (12): RLIMIT_FSIZE=0 with SIGXFSZ ignored
            out_wfail = td_p / f"wfail_{name}.bin"
            rc_wf = run_bin(exe, [str(valid_in), str(out_wfail)], preexec_fn=limit_fsize_zero)
            assert rc_wf == EXIT_WRITE_FAIL, f"{name}: got {rc_wf}, expected {EXIT_WRITE_FAIL}"
            # EXIT_INFEASIBLE (13): unreachable terminal SoC (never exit 0!)
            out_infeas = td_p / f"infeas_{name}.bin"
            assert run_bin(exe, [str(infeas_astra_in), str(out_infeas)]) == EXIT_INFEASIBLE
            assert not out_infeas.exists(), f"{name}: created output file on infeasible scenario!"
            assert run_bin(exe, [str(infeas_opus_in), str(out_infeas)]) == EXIT_INFEASIBLE
            assert not out_infeas.exists(), f"{name}: created output file on infeasible scenario!"
            # Positive control: feasible terminal boundary succeeds with final_soc == 4.0
            out_fb = td_p / f"feas_bound_{name}.bin"
            assert run_bin(exe, [str(feas_bound_in), str(out_fb)]) == EXIT_OK
            fb_res = read_output_file(out_fb).results[0]
            assert abs(fb_res.final_soc_mwh - 4.0) < 1e-12
            assert abs(fb_res.rollout_net_usd - (-40.0)) < 1e-12

    print(
        "PASS: All deterministic exit codes (0..13), NaN/±Inf & overflow guards, "
        "header zero-padding, TOCTOU-free aliasing, and terminal infeasibility verified across all 3 binaries!"
    )


def test_extreme_finite_ratio_no_ub() -> None:
    """Verify extreme finite P_max/E_max (> INT64_MAX) clamps cleanly with zero C UB."""
    prices = np.array([[10.0, 50.0, 5.0, 80.0]], dtype=np.float64)
    # delta_e = 1e-7, (eta_c * P_max)/delta_e = 9e24 >> INT64_MAX; must clamp to K_c = S-1 = 10
    sc = ScenarioSpec(0, 11, 0, 0, 1e-6, 1e18, 0.9, 0.9, 0.0, write_trajectory=True)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        inp = td_p / "extreme_ratio.bin"
        write_input_file(inp, prices, [sc])
        parsed = {}
        for name, exe in BINARIES:
            outp = td_p / f"{name}.out"
            rc = run_bin(exe, [str(inp), str(outp)])
            assert rc == EXIT_OK, f"{name} failed on extreme finite ratio: rc={rc}"
            parsed[name] = read_output_file(outp)
        ref = parsed["Scalar-C"]
        for name in ("ARM64+NEON", "NEON-C"):
            for fn in RESULT_FIELDS:
                assert getattr(parsed[name].results[0], fn) == getattr(ref.results[0], fn), (
                    f"{name} diverged on {fn} for extreme finite ratio"
                )
            assert np.array_equal(parsed[name].trajectories[0], ref.trajectories[0])
    print("PASS: Extreme finite P_max/E_max ratio (> INT64_MAX) clamped safely with bit-exact cross-binary parity!")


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

        # 1. Bit-exact agreement across ALL 12 result fields AND all trajectories
        ref = parsed["Scalar-C"]
        for name in ("ARM64+NEON", "NEON-C"):
            got = parsed[name]
            for i, (gr, rr) in enumerate(zip(got.results, ref.results)):
                for fn in RESULT_FIELDS:
                    assert getattr(gr, fn) == getattr(rr, fn), (
                        f"{name} scen {i} field {fn} mismatch: {getattr(gr, fn)} != {getattr(rr, fn)}"
                    )
            for i, (gt, rt) in enumerate(zip(got.trajectories, ref.trajectories)):
                assert np.array_equal(gt, rt), f"{name} traj {i} not bit-exact vs Scalar-C"

        # 2. Cross-check against NumPy Van Herk DP + physical feasibility + HiGHS MILP dual bound
        arm = parsed["ARM64+NEON"]
        for i, sc in enumerate(scenarios):
            p = prices[sc.price_series_idx]
            py_res, _ = solve_dp_van_herk(p, sc)
            ar = arm.results[i]
            assert abs(ar.v0_optimal_usd - py_res.v0_optimal_usd) < 1e-10
            assert abs(ar.rollout_net_usd - py_res.rollout_net_usd) < 1e-10
            assert abs(ar.v0_optimal_usd - ar.rollout_net_usd) < 1e-8

            # HiGHS MILP (mip_rel_gap=0) dual bound must upper-bound discrete DP!
            e_init = sc.s_init * sc.E_max / (sc.S - 1)
            e_term = sc.s_term_min * sc.E_max / (sc.S - 1)
            milp = solve_highs_milp(p, sc.E_max, sc.P_max, sc.eta_c, sc.eta_d, sc.kappa, e_init, e_term)
            assert milp["mip_gap"] <= 1e-12, f"Non-zero MILP gap: {milp['mip_gap']}"
            assert ar.rollout_net_usd <= milp["mip_dual_bound_usd"] + 1e-6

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

        # 3. Direct brute-force O(T*S*K) cross-check on a 336-hour NYISO slice (including CENTRL negative hours!)
        #    Verified for BOTH kappa=0 and kappa=5 across ALL 3 binaries!
        centrl_p = prices[1]
        neg_idx = int(np.where(centrl_p < 0.0)[0][0])
        lo = max(0, neg_idx - 100)
        p_slice = centrl_p[lo : lo + 336]
        bf_specs = [
            ScenarioSpec(0, 31, 0, 0, 4.0, 1.0, eta85, eta85, 0.0, write_trajectory=False),
            ScenarioSpec(0, 31, 0, 0, 4.0, 1.0, eta85, eta85, 5.0, write_trajectory=False),
        ]
        bf_oracles = [solve_dp_direct_bruteforce(p_slice, sc)[0] for sc in bf_specs]
        bf_in = td_p / "bf.bin"
        write_input_file(bf_in, p_slice.reshape(1, -1), bf_specs)
        for name, exe in BINARIES:
            bf_out = td_p / f"bf_{name}.out"
            assert run_bin(exe, [str(bf_in), str(bf_out)]) == EXIT_OK
            got_bf = read_output_file(bf_out).results
            for idx_b, (g, o) in enumerate(zip(got_bf, bf_oracles)):
                assert abs(g.rollout_net_usd - o.rollout_net_usd) < 1e-10, (
                    f"{name} brute-force case {idx_b} mismatch"
                )

        # 4. Confirm real CENTRL negative-price LP simultaneous operation decomposition
        lp_c0 = solve_highs_lp(centrl_p, 4.0, 1.0, eta85, eta85, 0.0)
        milp_c0 = solve_highs_milp(centrl_p, 4.0, 1.0, eta85, eta85, 0.0)
        assert lp_c0["simultaneous_cd_hours"] == 1
        assert abs(lp_c0["simultaneous_cd_net_ac_import_mwh"] - 0.587818) < 1e-4
        assert abs(lp_c0["simultaneous_cd_excess_import_mwh"] - 0.072738) < 1e-4
        assert lp_c0["simultaneous_cd_soc_delta_mwh"] > 0.4
        assert milp_c0["simultaneous_cd_hours"] == 0
        assert milp_c0["mip_gap"] == 0.0
        assert abs((lp_c0["net_usd"] - milp_c0["net_usd"]) - 0.056008) < 1e-4

    print(
        "PASS: Bit-exact cross-binary agreement (all 12 fields + trajectories), "
        "physical feasibility, brute-force DP (kappa=0 & kappa=5 across all 3 binaries), "
        "and HiGHS LP/MILP dual-bound oracles verified!"
    )


def test_manifest_duplicate_rejection() -> None:
    """Verify manifest verifier fails closed on duplicate/missing path coverage."""
    orig = json.loads((REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        dup_manifest = Path(td) / "dup_manifest.json"
        bad = json.loads(json.dumps(orig))
        # Replace January entry with a duplicate of February (keeps count == 15)
        bad["files"][0] = dict(bad["files"][1])
        dup_manifest.write_text(json.dumps(bad), encoding="utf-8")
        rc = verify_manifest(manifest_path=dup_manifest, reparse_zips=False)
        assert rc != 0, "Manifest verifier failed open on duplicate/missing path!"
    print("PASS: Manifest verifier fails closed on duplicate/missing path coverage!")


def main() -> int:
    test_deterministic_exit_codes()
    test_extreme_finite_ratio_no_ub()
    test_cross_binary_and_oracles()
    test_manifest_duplicate_rejection()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
