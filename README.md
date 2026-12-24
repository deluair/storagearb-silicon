![storagearb-silicon header](assets/header.jpg)

# storagearb-silicon

**Grid-scale battery energy storage arbitrage valuation via exact Bellman backward-induction Dynamic Programming, implemented as a raw Python-emitted Apple Silicon AArch64 + NEON Mach-O binary (`16,768 B`, zero libc/libm imports).**

Evaluated on full calendar-year **2025 NYISO Day-Ahead Market (DAM) Hourly Zonal LBMP** prices across all **11 NYISO load zones** (`96,360` real zone-hours), cross-verified bit-for-bit against matched **NEON-C** and **Scalar-C** baselines, an independent **Python NumPy** oracle (both Van Herk $O(T \cdot S)$ and direct brute-force $O(T \cdot S \cdot K)$), and continuous-SoC **SciPy HiGHS LP & MILP** oracles.

---

## Headline Results (All From `data/benchmark_results.json`)

- **Throughput (1,100 full-year 8,760h DP solves = 9,636,000 zone-hours, `S=51`):**
  - **Raw ARM64+NEON (`dist/storagearb_arm64`, `16,768 B`, `791` instructions, `27` `.2d` NEON opcodes):** **`815.55 ms` median** (`0.741 ms/solve`, **`11.815M` zone-hours/sec**)
  - **Matched NEON-C (`clang -O3`):** `932.06 ms` median (`0.847 ms/solve`) — raw ARM64+NEON is **`1.14x` faster**
  - **Matched Scalar-C (`clang -O3 -fno-tree-vectorize -fno-slp-vectorize`):** `1,667.14 ms` median (`1.516 ms/solve`) — raw ARM64+NEON is **`2.04x` faster**
  - **SciPy HiGHS Continuous LP (`method='highs'`):** `66.95 ms/solve` median — **`90.3x` slower** per solve
  - **Python NumPy Van Herk DP:** `461.10 ms/solve` median — **`621.9x` slower** per solve
- **Cross-Binary Numerical Precision:** `0.000e+00` maximum absolute difference across all 1,100 full-year scenarios (`V_0`, forward-rollout net profit, and equivalent full cycles) between `dist/storagearb_arm64`, `NEON-C`, and `Scalar-C`.
- **NYISO 2025 4h / 85% RTE / $\kappa = \$5/\text{MWh}$ Valuation (`S=101`):**
  - Top arbitrage zones: **`LONGIL` (`$45.61/kW-yr`, `344.1` EFC)**, **`CAPITL` (`$44.94/kW-yr`, `348.4` EFC)**, **`N.Y.C.` (`$37.36/kW-yr`, `326.4` EFC)**
  - Lowest arbitrage zone: **`WEST` (`$24.31/kW-yr`, `273.8` EFC)**
  - Discretization gap vs continuous HiGHS LP upper bound at `S=101`: **`0.158%`–`0.187%`** across all 11 zones.
- **Sweep Extremes (`11 zones × 5 durations × 4 RTEs × 5 degradation costs = 1,100` solves, `S=51`):**
  - Highest: `LONGIL`, `8h`, `90%` RTE, $\kappa=\$0/\text{MWh}$ → **`$87.64/kW-yr`** (`328.9` EFC)
  - Lowest: `WEST`, `1h`, `75%` RTE, $\kappa=\$20/\text{MWh}$ → **`$2.05/kW-yr`** (`38.0` EFC)

![storagearb-silicon benchmark and NYISO 2025 valuation](assets/storagearb_benchmark.png)

---

## Mathematical Model & $O(T \cdot S)$ Separable Van Herk DP

### Physical & Economic Formulation

Consider a grid-scale battery rated at AC inverter power $P_{\max}$ (MW), energy capacity $E_{\max} = D \cdot P_{\max}$ (MWh) for duration $D \in \{1, 2, 4, 6, 8\}\text{ h}$, one-way charge/discharge efficiencies $\eta_c, \eta_d \in (0, 1]$ ($\eta_{\text{rt}} = \eta_c \eta_d$), and linear cycling degradation cost $\kappa \ge 0$ (\$/MWh of AC grid throughput).

Discretize the state of charge (SoC) onto $S$ uniform lattice states $e_s = s \cdot \Delta e$, $s \in \{0, \dots, S-1\}$, with $\Delta e = E_{\max} / (S - 1)$. Given hourly Day-Ahead LBMP prices $p_0, \dots, p_{T-1}$ (\$/MWh), the exact Bellman backward-induction recursion is:

$$V_t(s) = \max_{s' \in F(s)} \Big[ p_t (d - b) - \kappa (b + d) + V_{t+1}(s') \Big], \quad t = T-1, \dots, 0$$

with terminal condition $V_T(s) = 0$ for $s \ge s_{\text{term,min}}$ and $V_T(s) = -10^{300}$ (finite infeasible sentinel) for $s < s_{\text{term,min}}$.

Each hourly transition $s \to s'$ enforces **strict physical inverter mutual exclusivity** ($b_t \cdot d_t = 0$):
- **Idle ($s' = s$):** $b = 0$, $d = 0$, reward $= 0$.
- **Charge ($s < s' \le \min(S-1, s + K_c)$):** AC grid draw $b = \frac{(s' - s)\Delta e}{\eta_c} \le P_{\max}$, where $K_c = \min\!\left(S-1, \lfloor \frac{\eta_c P_{\max}}{\Delta e} + 10^{-12} \rfloor\right)$ and $c_t^{\text{chg}} = -(p_t + \kappa)\frac{\Delta e}{\eta_c}$.
- **Discharge ($\max(0, s - K_d) \le s' < s$):** AC grid injection $d = \eta_d (s - s')\Delta e \le P_{\max}$, where $K_d = \min\!\left(S-1, \lfloor \frac{P_{\max}}{\eta_d \Delta e} + 10^{-12} \rfloor\right)$ and $c_t^{\text{dis}} = (p_t - \kappa)\eta_d \Delta e$.

### Exact Separable Reduction to $O(T \cdot S)$ via Van Herk / Gil-Werman

Naive Bellman induction costs $O(T \cdot S \cdot (K_c + K_d))$, which degrades quadratically as $S$ grows or duration $D$ shrinks (at $D=1\text{ h}$, $K_c \approx S$). Because transition rewards are linear in $(s' - s)$, the inner maxima separate cleanly:

$$\max_{s \le s' \le \min(S-1, s+K_c)} \big[ c_t^{\text{chg}}(s' - s) + V_{t+1}(s') \big] = \left( \max_{s \le s' \le \min(S-1, s+K_c)} A_t[s'] \right) - c_t^{\text{chg}} s, \quad A_t[s'] = V_{t+1}(s') + c_t^{\text{chg}} s'$$

$$\max_{\max(0, s-K_d) \le s' \le s} \big[ c_t^{\text{dis}}(s - s') + V_{t+1}(s') \big] = \left( \max_{\max(0, s-K_d) \le s' \le s} B_t[s'] \right) + c_t^{\text{dis}} s, \quad B_t[s'] = V_{t+1}(s') - c_t^{\text{dis}} s'$$

Applying the **Van Herk / Gil-Werman (1992)** block prefix/suffix sliding-window maximum to $A_t$ (window $W_c = K_c + 1$) and $B_t$ (window $W_d = K_d + 1$) reduces every hour to **3 L1-resident linear passes ($O(S)$ independent of $K_c, K_d$)** while tracking exact `int16_t` optimal policies `policy[t][s]` for full hourly trajectory reconstruction (`charge_t`, `discharge_t`, `soc_t`), equivalent full cycles ($\text{EFC} = \sum d_t / E_{\max}$), and negative-price capture share.

---

## Primary-Source Public Dataset (NYISO 2025 DAM LBMP)

- **Source:** New York Independent System Operator (NYISO) Day-Ahead Market (DAM) Zonal LBMP (`https://mis.nyiso.com/public/P-2Alist.htm`, monthly archives `20250101damlbmp_zone_csv.zip`–`20251201damlbmp_zone_csv.zip`).
- **Coverage:** Full calendar year **2025** (`365` daily CSV files, `11` official internal NYISO load zones × `8,760` hours = **`96,360` zone-hours**).
- **DST & Negative Prices Preserved:**
  - Spring-forward 23h day: `03/09/2025`
  - Fall-back 25h day: `11/02/2025` (repeated timestamp `11/02/2025 01:00` preserved as two distinct consecutive hourly observations in chronological file order)
  - Negative-price regime: **`7` real negative-price hours in `CENTRL`** (minimum LBMP **`-$4.37/MWh`**); highest spike **`$550.69/MWh`** in `CAPITL` (`$476.00/MWh` in `LONGIL`, `$425.00/MWh` in `N.Y.C.`).
- **Integrity Pinning:** All 12 raw NYISO ZIP archives and 3 derived files (`data/nyiso_2025_lbmp.csv`, `data/nyiso_2025_prices.npz`, `data/nyiso_2025_summary.json`) are SHA-256 pinned in `data/manifest.json`. `scripts/fetch_data.py` defaults to read-only `--verify` and fails closed on any missing/empty manifest or hash mismatch.

---

## Apple Silicon ARM64 + NEON Kernel Architecture

`src/emit_storagearb_arm64.py` directly emits the raw Mach-O executable `dist/storagearb_arm64` from Python without a C compiler, assembler, linker, or runtime library:

- **Binary Footprint:** `16,768 bytes` (`__text = 3,164 bytes = 791 instructions`), `nm -u` empty (`rc=0`), `otool -L` zero linked dylibs, valid ad-hoc `codesign -vvv`.
- **2-Wide NEON `.2d` Paired Van Herk Engine:** Consecutive scenarios sharing `(S, K_c, K_d)` are paired into 128-bit `float64x2_t` / `uint64x2_t` NEON registers (`557` batches across the `1,100`-scenario sweep). Uses `27` genuine `.2d` vector opcodes (`fmla.2d`, `fmls.2d`, `fadd.2d`, `fsub.2d`, `fmul.2d`, `fcmgt.2d`, `fcmge.2d`, `add.2d`, `sub.2d`, `dup.2d`) and `33` `.16b` vector opcodes including in-place `bit.16b` masked updates.
- **Zero Stack Spills in the 8,760-Hour Inner Loop:** All 12 scratch array base pointers (`x0..x11`), loop invariants (`S`, `W_c`, `W_d`, `L_c`, `S-1`, `K_c`, `K_d`, block remainders, price & policy row pointers), and 5 NEON constant vectors (`v24..v28`) stay register-resident throughout the entire backward-induction time loop. Platform-reserved `x18` is never touched.
- **Hardware Counter Timing (`CNTFRQ_EL0` / `CNTVCT_EL0`):** Each binary records its own live `CNTFRQ_EL0` and `isb`-fenced `CNTVCT_EL0` deltas into the `SARO0001` output header, converted via overflow-safe integer division (`q * 1e9 + (r * 1e9) // freq`). Notably, on modern macOS ARM64, the C baselines linked against the current SDK observe a `1,000,000,000 Hz` `CNTFRQ_EL0`, while the raw Mach-O binary declaring macOS 14 `LC_BUILD_VERSION` observes `24,000,000 Hz` — demonstrating why recording live `CNTFRQ_EL0` per binary is mandatory for wall-clock fidelity.

---

## Interleaved Multi-Rep Benchmark Receipts

Measured on Apple Silicon (`Darwin arm64`), **7 interleaved round-robin repetitions** (after 1 untimed warmup per binary) on the **1,100-scenario NYISO 2025 sweep** (`11 zones × 5 durations × 4 RTEs × 5 degradation costs`, `8,760h`, `S=51`, `841,344 B` input). Python/SciPy oracles were timed directly across all 11 zones at `D=4h, RTE=85%, κ=$5/MWh`.

| Implementation | Binary Size | `CNTFRQ_EL0` | 1,100-Solve Kernel Median (Min–Max) | Per-Solve Median | Throughput (M zone-hr/s) | Ratio vs ARM64+NEON | Max Diff vs Scalar-C |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Raw ARM64+NEON** (`dist/storagearb_arm64`) | **16,768 B** | 24,000,000 Hz | **815.55 ms** (812.92–948.65) | **0.741 ms** | **11.815** | **1.00x** | `0.000e+00` |
| **Matched NEON-C** (`clang -O3`) | 33,792 B | 1,000,000,000 Hz | 932.06 ms (924.70–1,031.25) | 0.847 ms | 10.338 | 1.14x slower | `0.000e+00` |
| **Matched Scalar-C** (`-O3 -fno-tree-vectorize -fno-slp-vectorize`) | 33,632 B | 1,000,000,000 Hz | 1,667.14 ms (1,655.43–1,961.06) | 1.516 ms | 5.780 | 2.04x slower | ref |
| **SciPy HiGHS LP** (`linprog(method='highs')`) | — | — | *(11 zones timed)* | 66.950 ms | 0.131 | 90.3x slower | continuous UB |
| **Python NumPy DP** (Van Herk `S=51`) | — | — | *(11 zones timed)* | 461.096 ms | 0.019 | 621.9x slower | `< 1e-10` |

**Pinned Binary SHA-256 (from `data/benchmark_results.json`):**
- `dist/storagearb_arm64`: `a45f7d6d4315035842a79637fac75fec519c72482e0506cc52f0ee6bcf89ca21`

---

## NYISO 2025 Empirical Storage Arbitrage Results

### All 11 NYISO Load Zones (`D = 4h`, `RTE = 85%`, `κ = $5/MWh`)

| NYISO Zone | DP `S=51` ($/kW-yr) | DP `S=101` ($/kW-yr) | HiGHS LP UB ($/kW-yr) | Gap `S=51` vs LP | Gap `S=101` vs LP | EFC (`S=101`) | Neg-Price Charge (MWh) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LONGIL** | $44.87 | **$45.61** | $45.68 | 1.776% | 0.158% | 344.05 | 0.000 |
| **CAPITL** | $44.10 | **$44.94** | $45.02 | 2.042% | 0.187% | 348.42 | 0.000 |
| **N.Y.C.** | $36.72 | **$37.36** | $37.42 | 1.879% | 0.169% | 326.38 | 0.000 |
| **DUNWOD** | $34.84 | **$35.45** | $35.52 | 1.896% | 0.172% | 327.33 | 0.000 |
| **MILLWD** | $34.17 | **$34.78** | $34.84 | 1.936% | 0.175% | 326.14 | 0.000 |
| **HUD VL** | $32.53 | **$33.12** | $33.18 | 1.967% | 0.178% | 327.16 | 0.000 |
| **MHK VL** | $29.72 | **$30.26** | $30.32 | 1.965% | 0.177% | 309.68 | 0.000 |
| **CENTRL** | $27.51 | **$28.01** | $28.06 | 1.974% | 0.179% | 298.58 | 4.339 |
| **NORTH** | $27.38 | **$27.89** | $27.94 | 2.004% | 0.178% | 298.79 | 0.000 |
| **GENESE** | $25.73 | **$26.20** | $26.24 | 1.950% | 0.177% | 287.76 | 0.000 |
| **WEST** | $23.89 | **$24.31** | $24.35 | 1.896% | 0.172% | 273.79 | 0.000 |

### Duration & Degradation Sensitivity (`S=51`, `RTE=85%`)

- **Diminishing marginal value of duration (`LONGIL`, $\kappa=\$5/\text{MWh}$):** `1h` earns `$15.97/kW-yr` (`$15.97/kWh-yr`, `428.9` EFC), `2h` earns `$28.54/kW-yr` (`$14.27/kWh-yr`), `4h` earns `$44.87/kW-yr` (`$11.22/kWh-yr`), `6h` earns `$54.50/kW-yr` (`$9.08/kWh-yr`), and `8h` reaches `$55.66/kW-yr` (`$6.96/kWh-yr`, `202.9` EFC) — hours 6–8 add only `+$1.16/kW-yr` on daily DAM spreads.
- **Degradation elasticity (`LONGIL`, `4h`):** Raising $\kappa$ from `$0` → `$5` → `$20/MWh` reduces net revenue from `$61.71` → `$44.87` → `$19.79/kW-yr` while cutting annual cycling by **79.2%** (`432.4` → `339.3` → `89.7` EFC).

### Discrete-SoC Grid Convergence (`S = 21, 51, 101, 201`) & Negative-Price LP Pathology

| Case (`D=4h`) | HiGHS LP | HiGHS MILP | `S=21` Gap | `S=51` Gap | `S=101` Gap | `S=201` Gap | LP Sim. Charge+Discharge? |
|---|---:|---:|---:|---:|---:|---:|---|
| `LONGIL`, 85% RTE ($\eta\approx0.922$), $\kappa=\$5$ | $45.6772 | $45.6772 | 3.852% | 1.776% | 0.158% | 0.158% | No (0 hrs) |
| `N.Y.C.`, 85% RTE ($\eta\approx0.922$), $\kappa=\$5$ | $37.4235 | $37.4235 | 4.037% | 1.879% | 0.169% | 0.169% | No (0 hrs) |
| `LONGIL`, 81% RTE ($\eta=0.900$), $\kappa=\$5$ | $40.6440 | $40.6440 | 4.378% | 2.302% | 1.134% | 0.324% | No (0 hrs) |
| `CENTRL`, 85% RTE, $\kappa=\$0$ (7 neg hrs) | **$43.9537** | **$43.9536** | 3.909% | 1.812% | 0.163% | 0.163% | **YES: 1 hr, 0.5878 MWh burned** |

**Two methodological insights verified directly in `data/benchmark_results.json`:**
1. **Lattice Floor-Quantization Effect:** On a uniform SoC grid, $K_c = \lfloor \eta_c P_{\max}/\Delta e \rfloor$ quantizes the effective hourly AC power cap $\hat{P}_c(S) = K_c \Delta e / \eta_c \le P_{\max}$. For irrational $\eta = \sqrt{0.85} \approx 0.921954$, `S=101` (`K_c=23, K_d=27`) and `S=201` (`K_c=46, K_d=54`) hit the exact same effective power caps (`0.99788 MW` charge, `0.99571 MW` discharge), producing an identical `0.1579%` gap; for rational $\eta = 0.90$ (`81%` RTE), doubling `S=101 → 201` unlocks the exact integer multiple `K_c=45` (`1.00000 MW` charge), dropping the gap from `1.1342%` to `0.3242%`.
2. **Negative-Price Simultaneous Charge/Discharge LP Pathology:** An unconstrained continuous LP allows $b_t > 0$ and $d_t > 0$ in the same hour ($e_{t+1} = e_t$) to "burn" energy through round-trip losses and collect negative-price payments whenever:
   $$-p_t > \kappa \cdot \frac{1 + \eta_{\text{rt}}}{1 - \eta_{\text{rt}}}$$
   On real **2025 NYISO `CENTRL` DAM** (`7` negative-price hours down to `-$4.37/MWh`), at $\kappa = \$0/\text{MWh}$ the HiGHS LP triggers simultaneous charge+discharge in **1 hour** (burning `0.5878 MWh` for `+$0.056` unphysical profit above the physical HiGHS MILP). At $\kappa = \$5/\text{MWh}$ and `85%` RTE, the threshold is $p_t < -\$61.67/\text{MWh}$, which does not occur in 2025 NYISO DAM (though it occurs frequently in Real-Time markets, ERCOT West, and CAISO SP15). **Our Bellman DP structurally forbids simultaneous charge/discharge in every regime** because each hour transitions to a single scalar next state $s'$.

---

## Security Guards & Deterministic Exit Codes

All three compiled binaries (`dist/storagearb_arm64`, `NEON-C`, `Scalar-C`) enforce identical fail-closed guards and exit codes (verified exhaustively in `tests/test_suite.py`):

| Exit Code | Constant | Guard Enforced |
|---:|---|---|
| `0` | `EXIT_OK` | Valid solve and output write |
| `1` | `EXIT_USAGE` | `argc != 3` |
| `2` | `EXIT_OPEN_IN` | Input file open failed |
| `3` | `EXIT_STAT_IN` | `fstat64` on input failed |
| `4` | `EXIT_BAD_MAGIC` | Input magic `!= "SARB0001"` |
| `5` | `EXIT_BAD_HEADER` | Invalid version/flags/reserved, bounds overflow, or trajectory count mismatch |
| `6` | `EXIT_SIZE_MISMATCH` | File `< 64 B`, `> 1 GiB`, or `st_size != 64 + 8*num_series*T + 64*num_scenarios` |
| `7` | `EXIT_NONFINITE` | IEEE-754 `NaN`, `+Inf`, or `-Inf` (`(bits & 0x7FF0000000000000) == 0x7FF0000000000000`) in any price or scenario field |
| `8` | `EXIT_BAD_SCENARIO` | Invalid `E_max`, `P_max`, `eta_c`, `eta_d`, `kappa`, state indices, or coarse grid with `K_c < 1` / `K_d < 1` |
| `9` | `EXIT_ALIAS_IO` | Input and output share `(st_dev, st_ino)` (same path or hardlink/symlink) — rejected **before** `O_TRUNC` |
| `10` | `EXIT_OPEN_OUT` | Output file open/create failed |
| `11` | `EXIT_MMAP_FAIL` | `mmap` failed |
| `12` | `EXIT_WRITE_FAIL` | Partial/failed `write` |

---

## Scope, Limitations & Where We Lose

1. **Perfect-Foresight Price-Taker Upper Bound:** Backward-induction DP over realized 2025 DAM LBMPs assumes perfect foresight over the full 8,760-hour horizon and zero price impact (price-taker). Real merchant batteries face day-ahead/real-time forecast uncertainty and typically capture ~75–85% of perfect-foresight arbitrage value.
2. **Energy-Only Arbitrage (No Capacity / Ancillary Services):** Revenues reported here reflect Day-Ahead energy arbitrage only. Real NYISO BESS revenue stacks also include Installed Capacity (ICAP, especially lucrative in `N.Y.C.` Zone J and `LONGIL` Zone K), Real-Time 5-minute volatility, and Regulation/Spinning Reserves.
3. **Discrete-SoC Grid Gap vs Continuous LP/MILP:** Because DP discretizes SoC onto $S$ states, it incurs a small downward floor-quantization gap (`~1.8–2.0%` at `S=51`, `~0.16–0.19%` at `S=101`) relative to continuous-SoC HiGHS MILP/LP. When a single continuous solve with complex multi-asset coupling constraints is needed, HiGHS MILP is strictly more expressive.
4. **Honest Comparison vs NEON-C:** Our raw Python-emitted ARM64+NEON Mach-O (`815.55 ms`) beats `clang -O3` NEON-C (`932.06 ms`) by `1.14x` on this 2-wide Van Herk kernel because hand-allocated registers eliminate inner-loop stack spills and `bit.16b` avoids extra vector copies. However, NEON-C is far easier to maintain, automatically adapts to future ARMv9/SME targets, and handles arbitrary extensions (e.g., piecewise-linear degradation or state-dependent efficiency curves) with minimal engineering cost; the raw Mach-O emitter is Apple Silicon (`Darwin arm64`) only.
5. **Single-Core Execution:** All benchmarks run single-threaded on one Apple Silicon core to isolate ISA/microarchitectural efficiency; multi-core batch dispatch across scenarios is trivially embarrassingly parallel on top of this kernel.

---

## Reproduce & Verify

```bash
# 1. Read-only SHA-256 verification of all 15 pinned NYISO 2025 data files
python3 scripts/fetch_data.py --verify

# 2. Run all 6 hardened verification gates (binary audit, C builds, exit codes 0..12,
#    NaN/Inf & aliasing guards, oracle cross-checks, privacy scan, SHA-256 receipts)
bash scripts/verify.sh

# 3. Re-run the 7-rep interleaved benchmark suite & regenerate charts
python3 scripts/benchmark.py
python3 scripts/make_charts.py
```

### Repository Layout

```text
storagearb-silicon/
├── src/emit_storagearb_arm64.py     # Raw AArch64+NEON Mach-O emitter (zero libc/libm)
├── dist/storagearb_arm64            # Emitted & ad-hoc signed 16,768 B Apple Silicon binary
├── baselines/c/
│   ├── storagearb_c.c               # Matched Scalar-C baseline (-O3 -fno-tree/slp-vectorize)
│   └── storagearb_c_simd.c          # Matched 2-wide NEON-C baseline (-O3)
├── scripts/
│   ├── fetch_data.py                # NYISO 2025 DAM downloader & fail-closed SHA-256 verifier
│   ├── io_format.py                 # SARB0001/SARO0001 binary protocol & exit-code constants
│   ├── oracle.py                    # NumPy Van Herk DP, brute-force DP, HiGHS LP & MILP oracles
│   ├── benchmark.py                 # Interleaved 7-rep benchmark & NYISO empirical analyzer
│   ├── make_charts.py               # Dark-mode 4-panel chart & header banner generator
│   └── verify.sh                    # Self-contained 6-gate verification runner
├── tests/test_suite.py              # Exhaustive exit-code, guard, and oracle test suite
├── data/
│   ├── manifest.json                # Immutable SHA-256 manifest (12 NYISO zips + 3 derived files)
│   ├── raw/                         # 12 official NYISO 2025 monthly DAM LBMP ZIP archives
│   ├── nyiso_2025_lbmp.csv          # Normalized 96,360-row hourly LBMP table
│   ├── nyiso_2025_prices.npz        # Exact (11, 8760) float64 price matrix
│   ├── nyiso_2025_summary.json      # Per-zone descriptive & DST/negative-price statistics
│   └── benchmark_results.json       # Single-source-of-truth benchmark & valuation receipt
└── assets/
    ├── header.jpg                   # Repository header banner
    └── storagearb_benchmark.png     # 4-panel benchmark & NYISO 2025 valuation figure
```
