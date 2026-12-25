#!/usr/bin/env python3
"""Generate dark-mode publication charts & clean header banner from data/benchmark_results.json.

ZERO hardcoded benchmark values: every single plotted number, tick, binary size,
and label is read directly from `data/benchmark_results.json`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-storagearb-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_JSON = REPO_ROOT / "data" / "benchmark_results.json"
ASSETS_DIR = REPO_ROOT / "assets"
BENCH_PNG = ASSETS_DIR / "storagearb_benchmark.png"
HEADER_JPG = ASSETS_DIR / "header.jpg"

BG = "#0B1020"
PANEL = "#121A2E"
GRID = "#23304D"
TEXT = "#E6EDF7"
MUTED = "#94A3B8"
CYAN = "#22D3EE"
BLUE = "#3B82F6"
AMBER = "#F59E0B"
EMERALD = "#10B981"
ROSE = "#F43F5E"
VIOLET = "#A855F7"


def make_benchmark_figure(data: dict) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "font.family": "DejaVu Sans",
            "grid.color": GRID,
            "grid.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), dpi=180)
    fig.patch.set_facecolor(BG)

    b_info = data["binaries"]["arm64_neon"]
    sweep = data["sweep_benchmark_1100"]
    arm = sweep["arm64_neon"]
    neonc = sweep["neon_c_o3"]
    scalarc = sweep["scalar_c_o3_novec"]
    py_dp = sweep["python_oracles_11_zone_ref"]["numpy_dp_s51_per_solve_ms"]
    highs = sweep["python_oracles_11_zone_ref"]["scipy_highs_lp_per_solve_ms"]
    spd = sweep["speedups_vs_arm64_kernel"]
    bin_kib = b_info["bytes"] / 1024.0
    sweep_s = sweep["S"]
    hours_yr = sweep["hours_per_scenario"]

    # -------------------------------------------------------------------------
    # Panel A: Per-Solve Latency (log scale) across all 5 implementations
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    labels = [
        f"Raw ARM64+NEON\n({bin_kib:.1f} KiB Mach-O)",
        "NEON-C\n(-O3 -mcpu=native)",
        "Scalar-C\n(-O3 -mcpu=native\nno-vec)",
        "SciPy HiGHS\n(Continuous LP)",
        "Python NumPy\n(Van Herk DP)",
    ]
    vals = [
        arm["ms_per_full_year_solve"],
        neonc["ms_per_full_year_solve"],
        scalarc["ms_per_full_year_solve"],
        highs["median_ms"],
        py_dp["median_ms"],
    ]
    colors = [CYAN, BLUE, AMBER, VIOLET, ROSE]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, edgecolor="#0B1020", height=0.58)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel(f"Median Time per Full-Year ({hours_yr:,}h) Solve (ms, log scale)", fontsize=9.5)
    ax.set_title(
        f"A. Full-Year ({hours_yr:,}h, S={sweep_s}) Storage DP Latency",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="x", alpha=0.5)
    # Ample right margin in log-space so the longest annotation stays cleanly inside the frame
    ax.set_xlim(min(vals) * 0.55, max(vals) * 38.0)
    neonc_ratio = spd["vs_neon_c_o3"]
    if neonc_ratio < 0.995:
        neonc_lbl = f"{neonc_ratio:.2f}x (C faster)"
    elif neonc_ratio <= 1.005:
        neonc_lbl = f"{neonc_ratio:.2f}x (parity)"
    else:
        neonc_lbl = f"{neonc_ratio:.2f}x slower"
    ratios = [
        "1.00x (baseline)",
        neonc_lbl,
        f"{spd['vs_scalar_c_o3_novec']:.2f}x slower",
        f"{spd['vs_scipy_highs_lp_per_solve']:.0f}x slower",
        f"{spd['vs_python_numpy_dp_per_solve']:.0f}x slower",
    ]
    for bar, v, r_txt in zip(bars, vals, ratios):
        ax.text(
            v * 1.18,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f} ms  ({r_txt})" if v < 10 else f"{v:.1f} ms  ({r_txt})",
            va="center",
            ha="left",
            fontsize=8.6,
            color=TEXT,
            fontweight="bold" if v == vals[0] else "normal",
        )

    # -------------------------------------------------------------------------
    # Panel B: All 11 NYISO 2025 Zones (4h, 85% RTE, kappa=$5/MWh)
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    zrows = sorted(
        data["nyiso_2025_zones_4h_85rte_k5"],
        key=lambda r: r["dp_s101_rev_kw_yr"],
        reverse=True,
    )
    znames = [r["zone"] for r in zrows]
    dp101 = [r["dp_s101_rev_kw_yr"] for r in zrows]
    lpv = [r["highs_lp_rev_kw_yr"] for r in zrows]
    x = np.arange(len(znames))
    w = 0.38
    ax.bar(x - w / 2, dp101, width=w, color=CYAN, label="Bellman DP (S=101)")
    ax.bar(x + w / 2, lpv, width=w, color=VIOLET, alpha=0.85, label="HiGHS LP Upper Bound")
    ax.set_xticks(x)
    ax.set_xticklabels(znames, rotation=32, ha="right", fontsize=8.8, color=TEXT)
    ax.set_ylabel("Annual Net Arbitrage Revenue ($/kW-yr)", fontsize=9.5)
    ax.set_title(
        "B. NYISO 2025 DAM Arbitrage by Zone (4h, 85% RTE, κ=$5/MWh)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(axis="y", alpha=0.5)
    ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.8, loc="upper right")
    for xi, val in zip(x, dp101):
        ax.text(xi - w / 2, val + 0.7, f"${val:.1f}", ha="center", va="bottom", fontsize=7.5, color=CYAN)
    ax.set_ylim(0, max(lpv) * 1.18)

    # -------------------------------------------------------------------------
    # Panel C: Unconfounded Duration Scaling (constant Δe = 0.02 MWh, S = 50*D+1)
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    dur_curves = data["duration_curves_85rte_k5"]
    z_palette = {"LONGIL": CYAN, "CAPITL": EMERALD, "N.Y.C.": AMBER, "CENTRL": VIOLET, "WEST": ROSE}
    ds_ticks: list[float] = []
    de_val = 0.0
    for zname, col in z_palette.items():
        pts = dur_curves[zname]
        ds = [p["duration_h"] for p in pts]
        revs = [p["rev_kw_yr"] for p in pts]
        if not ds_ticks:
            ds_ticks = ds
            de_val = pts[0]["delta_e_mwh"]
        ax.plot(ds, revs, marker="o", linewidth=2.2, markersize=5.5, color=col, label=zname)
    ax.set_xticks(ds_ticks)
    ax.set_xticklabels([f"{int(d)}h" for d in ds_ticks], color=TEXT)
    ax.set_xlabel("Battery Energy Duration (E_max / P_max)", fontsize=9.5)
    ax.set_ylabel("Annual Net Arbitrage Revenue ($/kW-yr)", fontsize=9.5)
    ax.set_title(
        f"C. Storage Duration Scaling (85% RTE, κ=$5/MWh, Δe={de_val:.2f} MWh)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.8, loc="upper left")

    # -------------------------------------------------------------------------
    # Panel D: Discrete-SoC Grid Convergence vs HiGHS MILP/LP
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    conv_styles = [
        ("LONGIL", 0.85, 5.0, CYAN, "o-", "LONGIL (85% RTE, κ=$5)"),
        ("N.Y.C.", 0.85, 5.0, AMBER, "s-", "N.Y.C. (85% RTE, κ=$5)"),
        ("LONGIL", 0.81, 5.0, EMERALD, "^--", "LONGIL (81% RTE, η=0.90 rational)"),
        ("CENTRL", 0.85, 0.0, ROSE, "D:", "CENTRL (85% RTE, κ=$0, neg-price)"),
    ]
    ss_ticks: list[int] = []
    for zname, rte, kap, col, style, lbl in conv_styles:
        case = next(
            c
            for c in data["grid_convergence_study"]
            if c["zone"] == zname and abs(c["rte"] - rte) < 1e-9 and abs(c["kappa_usd_mwh"] - kap) < 1e-9
        )
        ss = [g["S"] for g in case["grids"]]
        gaps = [g["gap_vs_milp_pct"] for g in case["grids"]]
        if not ss_ticks:
            ss_ticks = ss
        ax.plot(ss, gaps, style, color=col, linewidth=2.1, markersize=6, label=lbl)
    ax.set_xticks(ss_ticks)
    ax.set_xticklabels([str(s) for s in ss_ticks], color=TEXT)
    ax.set_xlabel("Discrete SoC Grid States (S)", fontsize=9.5)
    ax.set_ylabel("Discretization Gap vs Continuous HiGHS MILP (%)", fontsize=9.5)
    ax.set_title(
        "D. Bellman DP Grid Convergence & Floor-Quantization Effect",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.4, loc="upper right")

    total_m = sweep["total_zone_hours"] / 1e6
    fig.suptitle(
        f"storagearb-silicon — NYISO 2025 DAM Battery Storage Arbitrage "
        f"({sweep['num_scenarios']:,} Full-Year Solves = {total_m:.2f}M Zone-Hours)\n"
        f"Raw ARM64+NEON ({b_info['bytes']:,} B = {bin_kib:.1f} KiB, {b_info['neon_2d_opcodes']} .2d opcodes): "
        f"{arm['kernel']['median_ms']:.1f} ms median ({arm['million_zone_hours_per_sec']:.2f}M zone-hr/s)  |  "
        f"{spd['vs_neon_c_o3']:.2f}x vs NEON-C  |  {spd['vs_scalar_c_o3_novec']:.2f}x vs Scalar-C",
        fontsize=12.2,
        fontweight="bold",
        color=TEXT,
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.935])
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(BENCH_PNG, dpi=180, facecolor=BG)
    plt.close(fig)
    print(f"Saved {BENCH_PNG}")


def make_header_banner(data: dict) -> None:
    """Create a clean, crisp dark-mode banner (NO premature 'AUDITED' text)."""
    b_info = data["binaries"]["arm64_neon"]
    ds_info = data["dataset"]
    sweep = data["sweep_benchmark_1100"]
    arm = sweep["arm64_neon"]
    spd = sweep["speedups_vs_arm64_kernel"]

    fig = plt.figure(figsize=(12.8, 4.2), dpi=150)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 33)
    ax.axis("off")

    for gx in range(4, 100, 6):
        ax.axvline(gx, color="#152038", linewidth=0.6, zorder=0)
    for gy in range(3, 33, 5):
        ax.axhline(gy, color="#152038", linewidth=0.6, zorder=0)

    npz = np.load(REPO_ROOT / "data" / "nyiso_2025_prices.npz", allow_pickle=False)
    longil = npz["prices"][5, 4200:4368]
    xs = np.linspace(65, 96, len(longil))
    norm_p = (longil - longil.min()) / (longil.max() - longil.min() + 1e-9)
    ys = 6.0 + norm_p * 18.0
    ax.fill_between(xs, 6.0, ys, color=CYAN, alpha=0.12, zorder=1)
    ax.plot(xs, ys, color=CYAN, linewidth=1.8, alpha=0.85, zorder=2)
    ax.text(
        96,
        4.0,
        "Real NYISO 2025 LONGIL DAM LBMP (168h excerpt)",
        color=MUTED,
        fontsize=8.0,
        ha="right",
        va="center",
    )

    ax.plot([4, 4], [6.0, 27.0], color=CYAN, linewidth=4.0, solid_capstyle="round")

    ax.text(
        6.5,
        24.2,
        "storagearb-silicon",
        color=TEXT,
        fontsize=28,
        fontweight="bold",
        family="DejaVu Sans Mono",
    )
    ax.text(
        6.5,
        19.0,
        "Grid-Scale Battery Storage Arbitrage via Exact Bellman DP\n"
        "Raw Apple Silicon AArch64 + NEON Mach-O  •  Zero libc/libm",
        color="#CBD5E1",
        fontsize=11.5,
        linespacing=1.45,
    )

    ax.text(
        6.5,
        12.4,
        r"$V_t(s) = \max_{s'\in F(s)}\;[\,p_t(d - b) - \kappa(b + d) + V_{t+1}(s')\,]$",
        color=CYAN,
        fontsize=12.5,
    )

    pills = [
        (6.5, f"{b_info['bytes']:,} B Mach-O", f"{b_info['bytes']/1024:.1f} KiB, zero dylibs"),
        (
            20.5,
            f"{arm['kernel']['median_ms']:.0f} ms / {sweep['num_scenarios']:,} yrs",
            f"{arm['ms_per_full_year_solve']:.2f} ms/solve",
        ),
        (36.0, f"{spd['vs_neon_c_o3']:.2f}x vs NEON-C", f"{spd['vs_scalar_c_o3_novec']:.2f}x vs Scalar-C"),
        (50.0, f"{ds_info['total_zone_hours']:,} zone-hrs", "NYISO 2025 DAM"),
    ]
    for px, top, sub in pills:
        ax.text(px, 7.6, top, color=EMERALD if px == 6.5 else TEXT, fontsize=10.2, fontweight="bold")
        ax.text(px, 5.2, sub, color=MUTED, fontsize=8.3)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(HEADER_JPG, dpi=150, facecolor=BG, pil_kwargs={"quality": 94})
    plt.close(fig)
    print(f"Saved {HEADER_JPG}")


def main() -> int:
    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    make_benchmark_figure(data)
    make_header_banner(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
