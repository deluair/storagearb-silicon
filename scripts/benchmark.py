#!/usr/bin/env python3
"""Interleaved multi-rep benchmark & NYISO 2025 energy-storage valuation runner.

Produces `data/benchmark_results.json` — the single source of truth for every
number in README.md and every panel in `assets/storagearb_benchmark.png`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from io_format import (
    ScenarioResult,
    ScenarioSpec,
    compute_step_limits,
    read_output_file,
    write_input_file,
)
from oracle import (
    solve_dp_van_herk,
    solve_highs_lp,
    solve_highs_milp,
)

ARM64_BIN = REPO_ROOT / "dist" / "storagearb_arm64"
NEON_C_BIN = REPO_ROOT / "baselines" / "c" / "storagearb_c_simd"
SCALAR_C_BIN = REPO_ROOT / "baselines" / "c" / "storagearb_c"
NPZ_PATH = REPO_ROOT / "data" / "nyiso_2025_prices.npz"
OUT_JSON = REPO_ROOT / "data" / "benchmark_results.json"

DURATIONS_H = [1.0, 2.0, 4.0, 6.0, 8.0]
RTES = [0.75, 0.80, 0.85, 0.90]
KAPPAS = [0.0, 2.5, 5.0, 10.0, 20.0]
SWEEP_S = 51
CONST_DE_STATES_PER_HOUR = 50  # delta_e = 0.02 MWh constant across durations (S = 50*D + 1)
BENCH_REPS = 7


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def summarize_ms(vals: list[float]) -> dict[str, float | int | list[float]]:
    s = sorted(vals)
    return {
        "reps": len(vals),
        "min_ms": round(s[0], 3),
        "median_ms": round(statistics.median(s), 3),
        "mean_ms": round(statistics.mean(s), 3),
        "max_ms": round(s[-1], 3),
        "all_ms": [round(v, 3) for v in vals],
    }


def main() -> int:
    data = np.load(NPZ_PATH, allow_pickle=False)
    zones = [str(z) for z in data["zones"].tolist()]
    prices = data["prices"]  # (11, 8760)
    num_zones, T = prices.shape
    assert num_zones == 11 and T == 8760

    # -------------------------------------------------------------------------
    # 1. Build 1,100-scenario full-year NYISO 2025 sweep:
    #    11 zones x 5 durations x 4 efficiencies x 5 degradation costs = 1,100
    #    Ordered by (duration, rte, zone, kappa) so consecutive scenarios share
    #    (S, K_c, K_d) for maximal 2-wide NEON `.2d` pairing.
    # -------------------------------------------------------------------------
    scenarios: list[ScenarioSpec] = []
    meta: list[dict] = []
    for dur in DURATIONS_H:
        for rte in RTES:
            eta = math.sqrt(rte)
            for zi, zname in enumerate(zones):
                for kap in KAPPAS:
                    scenarios.append(
                        ScenarioSpec(
                            price_series_idx=zi,
                            S=SWEEP_S,
                            s_init=0,
                            s_term_min=0,
                            E_max=dur,
                            P_max=1.0,
                            eta_c=eta,
                            eta_d=eta,
                            kappa=kap,
                            write_trajectory=False,
                        )
                    )
                    meta.append(
                        {
                            "zone": zname,
                            "zone_idx": zi,
                            "duration_h": dur,
                            "rte": rte,
                            "kappa_usd_mwh": kap,
                        }
                    )

    assert len(scenarios) == 1100

    binaries = [
        ("arm64_neon", ARM64_BIN),
        ("neon_c_o3", NEON_C_BIN),
        ("scalar_c_o3_novec", SCALAR_C_BIN),
    ]

    kernel_ms: dict[str, list[float]] = {k: [] for k, _ in binaries}
    total_ms: dict[str, list[float]] = {k: [] for k, _ in binaries}
    wall_ms: dict[str, list[float]] = {k: [] for k, _ in binaries}
    cntfrq_seen: dict[str, int] = {}
    paired_batches_seen: dict[str, int] = {}
    final_outputs = {}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        sweep_in = td_path / "sweep_1100.bin"
        write_input_file(sweep_in, prices, scenarios)
        sweep_in_bytes = sweep_in.stat().st_size

        # Warmup (1 untimed run per binary)
        for key, exe in binaries:
            out_p = td_path / f"warm_{key}.bin"
            subprocess.run([str(exe), str(sweep_in), str(out_p)], check=True)

        # Interleaved multi-rep timing (round-robin order rotated per rep)
        for rep in range(BENCH_REPS):
            order = binaries[rep % len(binaries) :] + binaries[: rep % len(binaries)]
            for key, exe in order:
                out_p = td_path / f"rep{rep}_{key}.bin"
                t0 = time.perf_counter()
                subprocess.run([str(exe), str(sweep_in), str(out_p)], check=True)
                w_ms = (time.perf_counter() - t0) * 1000.0
                po = read_output_file(out_p)
                kernel_ms[key].append(po.kernel_ns / 1e6)
                total_ms[key].append(po.total_ns / 1e6)
                wall_ms[key].append(w_ms)
                cntfrq_seen[key] = po.cntfrq_hz
                paired_batches_seen[key] = po.paired_batches
                if rep == BENCH_REPS - 1:
                    final_outputs[key] = po

        # Verify bit-exact agreement across ALL 12 fields and ALL 1,100 scenarios
        ref_res = final_outputs["scalar_c_o3_novec"].results
        field_names = [f.name for f in dataclasses.fields(ScenarioResult)]
        max_diffs: dict[str, dict[str, float]] = {}
        for key in ("arm64_neon", "neon_c_o3"):
            got_res = final_outputs[key].results
            per_field: dict[str, float] = {}
            for fn in field_names:
                md = max(
                    abs(getattr(a, fn) - getattr(b, fn))
                    for a, b in zip(got_res, ref_res)
                )
                per_field[fn] = float(md)
                assert md == 0.0, f"{key} vs Scalar-C diff on {fn}: {md}"
            per_field["max_abs_all_12_fields"] = float(max(per_field.values()))
            max_diffs[key] = per_field

        arm_results = final_outputs["arm64_neon"].results

        # ---------------------------------------------------------------------
        # 2. Directly timed Python NumPy DP and SciPy HiGHS LP on 11 NYISO zones
        #    (D=4h, RTE=85%, kappa=$5/MWh, S=51) + S=101 ARM64 valuation table
        # ---------------------------------------------------------------------
        py_dp_ms: list[float] = []
        lp_ms: list[float] = []
        py_dp_max_abs_diff_v0 = 0.0
        py_dp_max_abs_diff_rollout = 0.0
        zone_ref_table: list[dict] = []
        eta85 = math.sqrt(0.85)

        s101_specs = [
            ScenarioSpec(zi, 101, 0, 0, 4.0, 1.0, eta85, eta85, 5.0, False)
            for zi in range(num_zones)
        ]
        s101_in = td_path / "z11_s101.bin"
        s101_out = td_path / "z11_s101.out"
        write_input_file(s101_in, prices, s101_specs)
        subprocess.run([str(ARM64_BIN), str(s101_in), str(s101_out)], check=True)
        s101_po = read_output_file(s101_out)

        for zi, zname in enumerate(zones):
            spec51 = ScenarioSpec(zi, 51, 0, 0, 4.0, 1.0, eta85, eta85, 5.0, False)
            t0 = time.perf_counter()
            py_res, _ = solve_dp_van_herk(prices[zi], spec51)
            py_dp_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            lp_res = solve_highs_lp(prices[zi], 4.0, 1.0, eta85, eta85, 5.0)
            lp_ms.append((time.perf_counter() - t0) * 1000.0)

            idx_1100 = (
                DURATIONS_H.index(4.0) * len(RTES) * num_zones * len(KAPPAS)
                + RTES.index(0.85) * num_zones * len(KAPPAS)
                + zi * len(KAPPAS)
                + KAPPAS.index(5.0)
            )
            arm51 = arm_results[idx_1100]
            dv0 = abs(arm51.v0_optimal_usd - py_res.v0_optimal_usd)
            drn = abs(arm51.rollout_net_usd - py_res.rollout_net_usd)
            py_dp_max_abs_diff_v0 = max(py_dp_max_abs_diff_v0, dv0)
            py_dp_max_abs_diff_rollout = max(py_dp_max_abs_diff_rollout, drn)
            assert drn < 1e-10, f"NumPy DP diff {drn} >= 1e-10 on {zname}"

            arm101 = s101_po.results[zi]
            zone_ref_table.append(
                {
                    "zone": zname,
                    "dp_s51_rev_kw_yr": round(arm51.rev_per_kw_yr, 4),
                    "dp_s101_rev_kw_yr": round(arm101.rev_per_kw_yr, 4),
                    "highs_lp_rev_kw_yr": round(lp_res["rev_per_kw_yr"], 4),
                    "gap_s51_vs_lp_pct": round(
                        100.0 * (lp_res["rev_per_kw_yr"] - arm51.rev_per_kw_yr) / lp_res["rev_per_kw_yr"],
                        4,
                    ),
                    "gap_s101_vs_lp_pct": round(
                        100.0 * (lp_res["rev_per_kw_yr"] - arm101.rev_per_kw_yr) / lp_res["rev_per_kw_yr"],
                        4,
                    ),
                    "efc_s101": round(arm101.equiv_full_cycles, 2),
                    "neg_price_charge_mwh": round(arm101.neg_price_charge_mwh, 3),
                    "neg_price_rev_usd": round(arm101.neg_price_rev_usd, 3),
                    "neg_price_share_pct": round(100.0 * arm101.neg_price_share, 4),
                }
            )

        # ---------------------------------------------------------------------
        # 3. Grid Convergence Study (S = 21, 51, 101, 201) vs HiGHS LP & MILP
        # ---------------------------------------------------------------------
        conv_grids = [21, 51, 101, 201]
        conv_cases = [
            ("LONGIL", 4.0, 0.85, 5.0),
            ("N.Y.C.", 4.0, 0.85, 5.0),
            ("LONGIL", 4.0, 0.81, 5.0),
            ("CENTRL", 4.0, 0.85, 0.0),
        ]
        conv_specs: list[ScenarioSpec] = []
        for zname, dur, rte, kap in conv_cases:
            zi = zones.index(zname)
            eta = math.sqrt(rte)
            for S in conv_grids:
                conv_specs.append(ScenarioSpec(zi, S, 0, 0, dur, 1.0, eta, eta, kap, False))

        conv_in = td_path / "conv.bin"
        conv_out = td_path / "conv.out"
        write_input_file(conv_in, prices, conv_specs)
        subprocess.run([str(ARM64_BIN), str(conv_in), str(conv_out)], check=True)
        conv_po = read_output_file(conv_out)

        convergence_study: list[dict] = []
        ci = 0
        for zname, dur, rte, kap in conv_cases:
            zi = zones.index(zname)
            eta = math.sqrt(rte)
            lp = solve_highs_lp(prices[zi], dur, 1.0, eta, eta, kap)
            milp = solve_highs_milp(prices[zi], dur, 1.0, eta, eta, kap)
            assert milp["mip_gap"] <= 1e-12
            rows = []
            for S in conv_grids:
                r = conv_po.results[ci]
                ci += 1
                de, kc, kd = compute_step_limits(S, dur, 1.0, eta, eta)
                eff_pc = (kc * de) / eta
                eff_pd = kd * de * eta
                rows.append(
                    {
                        "S": S,
                        "K_c": kc,
                        "K_d": kd,
                        "eff_P_chg_mw": round(eff_pc, 5),
                        "eff_P_dis_mw": round(eff_pd, 5),
                        "dp_rev_kw_yr": round(r.rev_per_kw_yr, 4),
                        "gap_vs_milp_pct": round(
                            100.0 * (milp["rev_per_kw_yr"] - r.rev_per_kw_yr) / milp["rev_per_kw_yr"],
                            4,
                        ),
                        "gap_vs_lp_pct": round(
                            100.0 * (lp["rev_per_kw_yr"] - r.rev_per_kw_yr) / lp["rev_per_kw_yr"],
                            4,
                        ),
                        "efc": round(r.equiv_full_cycles, 2),
                    }
                )
            convergence_study.append(
                {
                    "zone": zname,
                    "duration_h": dur,
                    "rte": rte,
                    "kappa_usd_mwh": kap,
                    "highs_lp_rev_kw_yr": round(lp["rev_per_kw_yr"], 4),
                    "highs_milp_rev_kw_yr": round(milp["rev_per_kw_yr"], 4),
                    "highs_milp_dual_bound_usd": round(milp["mip_dual_bound_usd"], 6),
                    "highs_milp_gap": float(milp["mip_gap"]),
                    "lp_simultaneous_cd_hours": lp["simultaneous_cd_hours"],
                    "lp_simultaneous_cd_net_ac_import_mwh": round(
                        lp["simultaneous_cd_net_ac_import_mwh"], 5
                    ),
                    "lp_simultaneous_cd_excess_import_mwh": round(
                        lp["simultaneous_cd_excess_import_mwh"], 5
                    ),
                    "lp_simultaneous_cd_soc_delta_mwh": round(
                        lp["simultaneous_cd_soc_delta_mwh"], 5
                    ),
                    "lp_simultaneous_cd_profit_usd": round(lp["simultaneous_cd_profit_usd"], 4),
                    "lp_minus_milp_usd": round(lp["net_usd"] - milp["net_usd"], 6),
                    "grids": rows,
                }
            )

        # ---------------------------------------------------------------------
        # 4. Negative-Price Deep-Regime Stress Analysis (real CENTRL prices)
        # ---------------------------------------------------------------------
        centrl_zi = zones.index("CENTRL")
        centrl_p = prices[centrl_zi]
        centrl_neg_hours = int(np.sum(centrl_p < 0.0))
        centrl_min_p = float(np.min(centrl_p))
        neg_price_pathology = []
        for kap in [0.0, 0.25, 0.5, 1.0, 5.0]:
            lp = solve_highs_lp(centrl_p, 4.0, 1.0, eta85, eta85, kap)
            milp = solve_highs_milp(centrl_p, 4.0, 1.0, eta85, eta85, kap)
            thresh_p = -kap * (1.0 + 0.85) / (1.0 - 0.85)
            neg_price_pathology.append(
                {
                    "zone": "CENTRL",
                    "kappa_usd_mwh": kap,
                    "theoretical_lp_burn_price_threshold_usd_mwh": round(thresh_p, 4),
                    "hours_below_threshold": int(np.sum(centrl_p < thresh_p)),
                    "lp_rev_kw_yr": round(lp["rev_per_kw_yr"], 4),
                    "milp_rev_kw_yr": round(milp["rev_per_kw_yr"], 4),
                    "milp_dual_bound_usd": round(milp["mip_dual_bound_usd"], 6),
                    "milp_gap": float(milp["mip_gap"]),
                    "lp_sim_cd_hours": lp["simultaneous_cd_hours"],
                    "lp_sim_cd_net_ac_import_mwh": round(
                        lp["simultaneous_cd_net_ac_import_mwh"], 5
                    ),
                    "lp_sim_cd_excess_import_mwh": round(
                        lp["simultaneous_cd_excess_import_mwh"], 5
                    ),
                    "lp_sim_cd_soc_delta_mwh": round(lp["simultaneous_cd_soc_delta_mwh"], 5),
                    "lp_minus_milp_usd": round(lp["net_usd"] - milp["net_usd"], 6),
                }
            )

        # ---------------------------------------------------------------------
        # 5. Unconfounded Duration Sensitivity (constant delta_e = 0.02 MWh,
        #    S = 50*D + 1) + Continuous HiGHS LP + Fixed-S=51 Quantization Audit
        # ---------------------------------------------------------------------
        rep_zones = ["LONGIL", "CAPITL", "N.Y.C.", "CENTRL", "WEST"]
        const_de_specs: list[ScenarioSpec] = []
        for dur in DURATIONS_H:
            s_prop = round(CONST_DE_STATES_PER_HOUR * dur) + 1
            for zname in rep_zones:
                zi = zones.index(zname)
                const_de_specs.append(
                    ScenarioSpec(zi, s_prop, 0, 0, dur, 1.0, eta85, eta85, 5.0, False)
                )
        cde_in = td_path / "dur_const_de.bin"
        cde_out = td_path / "dur_const_de.out"
        write_input_file(cde_in, prices, const_de_specs)
        subprocess.run([str(ARM64_BIN), str(cde_in), str(cde_out)], check=True)
        cde_po = read_output_file(cde_out)

        duration_curves: dict[str, list[dict]] = {z: [] for z in rep_zones}
        for di, dur in enumerate(DURATIONS_H):
            s_prop = round(CONST_DE_STATES_PER_HOUR * dur) + 1
            de_p, kc_p, kd_p = compute_step_limits(s_prop, dur, 1.0, eta85, eta85)
            pc_p = (kc_p * de_p) / eta85
            pd_p = kd_p * de_p * eta85
            de51, kc51, kd51 = compute_step_limits(SWEEP_S, dur, 1.0, eta85, eta85)
            pc51 = (kc51 * de51) / eta85
            pd51 = kd51 * de51 * eta85
            for rzi, zname in enumerate(rep_zones):
                zi = zones.index(zname)
                r_cde = cde_po.results[di * len(rep_zones) + rzi]
                lp_dur = solve_highs_lp(prices[zi], dur, 1.0, eta85, eta85, 5.0)
                idx_s51 = (
                    DURATIONS_H.index(dur) * len(RTES) * num_zones * len(KAPPAS)
                    + RTES.index(0.85) * num_zones * len(KAPPAS)
                    + zi * len(KAPPAS)
                    + KAPPAS.index(5.0)
                )
                r_s51 = arm_results[idx_s51]
                duration_curves[zname].append(
                    {
                        "duration_h": dur,
                        "S_const_de": s_prop,
                        "delta_e_mwh": round(de_p, 4),
                        "eff_P_chg_mw": round(pc_p, 5),
                        "eff_P_dis_mw": round(pd_p, 5),
                        "rev_kw_yr": round(r_cde.rev_per_kw_yr, 4),
                        "rev_per_kwh_yr": round(r_cde.rev_per_kw_yr / dur, 4),
                        "efc": round(r_cde.equiv_full_cycles, 2),
                        "highs_lp_rev_kw_yr": round(lp_dur["rev_per_kw_yr"], 4),
                        "s51_rev_kw_yr": round(r_s51.rev_per_kw_yr, 4),
                        "s51_eff_P_chg_mw": round(pc51, 5),
                        "s51_eff_P_dis_mw": round(pd51, 5),
                    }
                )

        degradation_curves: dict[str, list[dict]] = {}
        for zname in rep_zones:
            zi = zones.index(zname)
            pts = []
            for kap in KAPPAS:
                idx = (
                    DURATIONS_H.index(4.0) * len(RTES) * num_zones * len(KAPPAS)
                    + RTES.index(0.85) * num_zones * len(KAPPAS)
                    + zi * len(KAPPAS)
                    + KAPPAS.index(kap)
                )
                r = arm_results[idx]
                pts.append(
                    {
                        "kappa_usd_mwh": kap,
                        "rev_kw_yr": round(r.rev_per_kw_yr, 4),
                        "efc": round(r.equiv_full_cycles, 2),
                        "deg_cost_kw_yr": round(r.deg_cost_usd / 1000.0, 4),
                    }
                )
            degradation_curves[zname] = pts

        # Best & worst in 1,100 sweep
        best_i = max(range(len(arm_results)), key=lambda idx: arm_results[idx].rev_per_kw_yr)
        worst_i = min(range(len(arm_results)), key=lambda idx: arm_results[idx].rev_per_kw_yr)

    # Disassembly stats for ARM64 binary
    dis = subprocess.run(
        ["otool", "-tvj", str(ARM64_BIN)], capture_output=True, text=True, check=True
    ).stdout
    dis_lines = [ln for ln in dis.splitlines() if ln and ln[0] in "0123456789abcdef" and "\t" in ln]
    neon_2d_cnt = sum(1 for ln in dis_lines if ".2d" in ln)
    neon_16b_cnt = sum(1 for ln in dis_lines if ".16b" in ln)

    arm_med = statistics.median(kernel_ms["arm64_neon"])
    neonc_med = statistics.median(kernel_ms["neon_c_o3"])
    scalarc_med = statistics.median(kernel_ms["scalar_c_o3_novec"])
    py_dp_med_per_solve = statistics.median(py_dp_ms)
    lp_med_per_solve = statistics.median(lp_ms)
    arm_per_solve = arm_med / 1100.0

    receipt = {
        "schema_version": 2,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "dataset": {
            "name": "NYISO 2025 DAM Hourly Zonal LBMP",
            "num_zones": num_zones,
            "hours_per_zone": T,
            "total_zone_hours": int(num_zones * T),
        },
        "binaries": {
            "arm64_neon": {
                "path": "dist/storagearb_arm64",
                "bytes": ARM64_BIN.stat().st_size,
                "sha256": sha256_file(ARM64_BIN),
                "cntfrq_hz": cntfrq_seen["arm64_neon"],
                "instructions": len(dis_lines),
                "neon_2d_opcodes": neon_2d_cnt,
                "neon_16b_opcodes": neon_16b_cnt,
                "paired_batches_1100": paired_batches_seen["arm64_neon"],
            },
            "neon_c_o3": {
                "path": "baselines/c/storagearb_c_simd",
                "bytes": NEON_C_BIN.stat().st_size,
                "sha256": sha256_file(NEON_C_BIN),
                "cntfrq_hz": cntfrq_seen["neon_c_o3"],
                "paired_batches_1100": paired_batches_seen["neon_c_o3"],
            },
            "scalar_c_o3_novec": {
                "path": "baselines/c/storagearb_c",
                "bytes": SCALAR_C_BIN.stat().st_size,
                "sha256": sha256_file(SCALAR_C_BIN),
                "cntfrq_hz": cntfrq_seen["scalar_c_o3_novec"],
                "paired_batches_1100": paired_batches_seen["scalar_c_o3_novec"],
            },
        },
        "sweep_benchmark_1100": {
            "num_scenarios": 1100,
            "hours_per_scenario": 8760,
            "total_zone_hours": 1100 * 8760,
            "S": SWEEP_S,
            "input_bytes": sweep_in_bytes,
            "durations_h": DURATIONS_H,
            "rtes": RTES,
            "kappas_usd_mwh": KAPPAS,
            "arm64_neon": {
                "kernel": summarize_ms(kernel_ms["arm64_neon"]),
                "total": summarize_ms(total_ms["arm64_neon"]),
                "wall": summarize_ms(wall_ms["arm64_neon"]),
                "ms_per_full_year_solve": round(arm_per_solve, 4),
                "million_zone_hours_per_sec": round((1100 * 8760 / 1e6) / (arm_med / 1000.0), 3),
            },
            "neon_c_o3": {
                "kernel": summarize_ms(kernel_ms["neon_c_o3"]),
                "total": summarize_ms(total_ms["neon_c_o3"]),
                "wall": summarize_ms(wall_ms["neon_c_o3"]),
                "ms_per_full_year_solve": round(neonc_med / 1100.0, 4),
                "million_zone_hours_per_sec": round((1100 * 8760 / 1e6) / (neonc_med / 1000.0), 3),
            },
            "scalar_c_o3_novec": {
                "kernel": summarize_ms(kernel_ms["scalar_c_o3_novec"]),
                "total": summarize_ms(total_ms["scalar_c_o3_novec"]),
                "wall": summarize_ms(wall_ms["scalar_c_o3_novec"]),
                "ms_per_full_year_solve": round(scalarc_med / 1100.0, 4),
                "million_zone_hours_per_sec": round((1100 * 8760 / 1e6) / (scalarc_med / 1000.0), 3),
            },
            "python_oracles_11_zone_ref": {
                "num_solves_timed": 11,
                "numpy_dp_s51_per_solve_ms": summarize_ms(py_dp_ms),
                "numpy_dp_s51_max_abs_diff_v0_usd": float(py_dp_max_abs_diff_v0),
                "numpy_dp_s51_max_abs_diff_rollout_usd": float(py_dp_max_abs_diff_rollout),
                "scipy_highs_lp_per_solve_ms": summarize_ms(lp_ms),
            },
            "speedups_vs_arm64_kernel": {
                "vs_neon_c_o3": round(neonc_med / arm_med, 3),
                "vs_scalar_c_o3_novec": round(scalarc_med / arm_med, 3),
                "vs_python_numpy_dp_per_solve": round(py_dp_med_per_solve / arm_per_solve, 1),
                "vs_scipy_highs_lp_per_solve": round(lp_med_per_solve / arm_per_solve, 1),
            },
            "cross_binary_max_abs_diffs": max_diffs,
            "sweep_extremes": {
                "highest_rev_scenario": {
                    **meta[best_i],
                    "rev_kw_yr": round(arm_results[best_i].rev_per_kw_yr, 4),
                    "efc": round(arm_results[best_i].equiv_full_cycles, 2),
                },
                "lowest_rev_scenario": {
                    **meta[worst_i],
                    "rev_kw_yr": round(arm_results[worst_i].rev_per_kw_yr, 4),
                    "efc": round(arm_results[worst_i].equiv_full_cycles, 2),
                },
            },
        },
        "nyiso_2025_zones_4h_85rte_k5": zone_ref_table,
        "duration_curves_85rte_k5": duration_curves,
        "degradation_curves_4h_85rte": degradation_curves,
        "grid_convergence_study": convergence_study,
        "negative_price_lp_pathology": {
            "zone": "CENTRL",
            "real_negative_hours_2025": centrl_neg_hours,
            "min_lbmp_usd_mwh": round(centrl_min_p, 4),
            "cases": neg_price_pathology,
        },
    }

    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    print(
        f"1,100 full-year solves (S={SWEEP_S}): "
        f"ARM64+NEON={arm_med:.2f} ms ({arm_per_solve:.3f} ms/solve) | "
        f"NEON-C={neonc_med:.2f} ms ({neonc_med/arm_med:.2f}x) | "
        f"Scalar-C={scalarc_med:.2f} ms ({scalarc_med/arm_med:.2f}x) | "
        f"NumPy DP={py_dp_med_per_solve:.1f} ms/solve ({py_dp_med_per_solve/arm_per_solve:.0f}x, "
        f"max diff={py_dp_max_abs_diff_rollout:.2e}) | "
        f"HiGHS LP={lp_med_per_solve:.1f} ms/solve ({lp_med_per_solve/arm_per_solve:.0f}x)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
