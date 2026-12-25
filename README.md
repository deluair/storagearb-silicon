![storagearb-silicon header](assets/header.jpg)

# storagearb-silicon

**Grid-scale battery energy storage arbitrage valuation via exact Bellman backward-induction Dynamic Programming, implemented as a raw Python-emitted Apple Silicon AArch64 + NEON Mach-O binary (`34,752 B` / `33.9 KiB` ad-hoc signed, `__text = 3,696 B` / `924` instructions, zero libc/libm imports).**

Evaluated on full calendar-year **2025 NYISO Day-Ahead Market (DAM) Hourly Zonal LBMP** prices across all **11 NYISO load zones** (`96,360` real zone-hours):
- **Bit-identical (`0.000e+00` across all 12 result fields and all hourly trajectories)** between `dist/storagearb_arm64`, matched **NEON-C**, and matched **Scalar-C** across all `1,100` scenarios.
- **Verified to `< 1e-10` (`1.46e-11` max rollout diff, `6.91e-11` max $V_0$ diff)** against an independent **Python NumPy** Van Herk $O(T \cdot S)$ oracle and direct brute-force $O(T \cdot S \cdot K)$ Bellman DP.
- **Bounded above** by continuous-SoC **SciPy HiGHS MILP** (`mip_rel_gap=0.0`, verified against `mip_dual_bound`) and **LP** oracles.

---

## Headline Results (All From `data/benchmark_results.json`)

- **Throughput (1,100 full-year 8,760h DP solves = 9,636,000 zone-hours, `S=51`, Apple M4 live receipt):**
  - **Raw ARM64+NEON (`dist/storagearb_arm64`, `34,752 B` = `33.9 KiB` ad-hoc signed, `924` instructions, `27` `.2d` NEON opcodes):** **`817.73 ms` median** (`0.743 ms/solve`, **`11.784M` zone-hours/sec**)
  - **Matched Fair NEON-C (`clang -O3 -mcpu=native`, `restrict`, dual-ended block-strided Van Herk):** **`776.19 ms` median** (`0.706 ms/solve`, **`12.414M` zone-hours/sec**) — ratio **`0.95x`** (fair NEON-C is `5.1%` lower runtime / `1.05x` faster than hand-emitted ARM64; see fair-C re-audit below for original pre-remediation `1,398.57 ms` vs `1,722.89 ms` = `1.23x` and Track 5 M5 Max `1.044x` `RECLASSIFIED_PARITY` receipts)
  - **Matched Scalar-C (`clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize`):** `1,705.50 ms` (`1705.50 ms`) median (`1.551 ms/solve`) — raw ARM64+NEON is **`2.09x` faster**
  - **SciPy HiGHS Continuous LP (`linprog(method='highs')`):** `93.66 ms/solve` median — **`126.0x` slower** per solve
  - **Python NumPy Van Herk DP (`S=51`):** `401.30 ms/solve` median — **`539.8x` slower** per solve
- **Cross-Binary Numerical Precision:** `0.000e+00` maximum absolute difference across all `12` result fields and all `1,100` full-year scenarios between `dist/storagearb_arm64`, `NEON-C`, and `Scalar-C`; `1.46e-11` max rollout difference vs NumPy Van Herk DP across the 11-zone reference benchmark.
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

with terminal condition $V_T(s) = 0$ for $s \ge s_{\text{term,min}}$ and $V_T(s) = -10^{300}$ (finite infeasible sentinel) for $s < s_{\text{term,min}}$. If $s_{\text{term,min}} > s_{\text{init}} + T \cdot K_c$ (or if post-rollout $s_T < s_{\text{term,min}}$ or $V_0 \le -10^{200}$), all three binaries reject the scenario deterministically with **`EXIT_INFEASIBLE (13)`** (and the Python oracles raise `ValueError`) rather than returning a bogus zero-revenue rollout.

Each hourly transition $s \to s'$ enforces **strict physical inverter mutual exclusivity** ($b_t \cdot d_t = 0$):
- **Idle ($s' = s$):** $b = 0$, $d = 0$, reward $= 0$.
- **Charge ($s < s' \le \min(S-1, s + K_c)$):** AC grid draw $b = \frac{(s' - s)\Delta e}{\eta_c} \le P_{\max}$, where $K_c = \min\!\left(S-1, \lfloor \frac{\eta_c P_{\max}}{\Delta e} + 10^{-12} \rfloor\right)$ and $c_t^{\text{chg}} = -(p_t + \kappa)\frac{\Delta e}{\eta_c}$.
- **Discharge ($\max(0, s - K_d) \le s' < s$):** AC grid injection $d = \eta_d (s - s')\Delta e \le P_{\max}$, where $K_d = \min\!\left(S-1, \lfloor \frac{P_{\max}}{\eta_d \Delta e} + 10^{-12} \rfloor\right)$ and $c_t^{\text{dis}} = (p_t - \kappa)\eta_d \Delta e$.

Ratios $\ge S - 1$ are clamped directly to $S - 1$ **before** integer conversion (`floor`/`fcvtms`), preventing undefined behavior in C and keeping C and ARM64 bit-identical even for extreme finite $P_{\max}/E_{\max}$ ratios exceeding `INT64_MAX`.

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
- **Integrity Pinning:** All 12 raw NYISO ZIP archives and 3 derived files (`data/nyiso_2025_lbmp.csv`, `data/nyiso_2025_prices.npz`, `data/nyiso_2025_summary.json`) are SHA-256 pinned in `data/manifest.json`. `scripts/fetch_data.py` defaults to read-only `--verify`, requiring the exact expected set of `15` unique paths (rejecting duplicates or missing entries), verifying every SHA-256 hash, and confirming raw-ZIP-to-NPZ bit-exactness. Existing pins are never overwritten unless `--update-manifest` is passed explicitly.

---

## Apple Silicon ARM64 + NEON Kernel Architecture

`src/emit_storagearb_arm64.py` directly emits the raw Mach-O executable `dist/storagearb_arm64` from Python without a C compiler, assembler, linker, or runtime library:

- **Binary Footprint:** `34,752 B` (`33.9 KiB` ad-hoc signed on macOS 25.6; `16,416 B` unsigned Mach-O, `__text = 3,696 bytes = 924 instructions`), `nm -u` empty (`rc=0`), `otool -L` zero linked dylibs, valid ad-hoc `codesign -vvv`.
- **2-Wide NEON `.2d` Paired Van Herk Engine:** Consecutive scenarios sharing `(S, K_c, K_d)` are paired into 128-bit `float64x2_t` / `uint64x2_t` NEON registers (`557` batches across the `1,100`-scenario sweep). Uses `27` genuine `.2d` vector opcodes (`fmla.2d`, `fmls.2d`, `fadd.2d`, `fsub.2d`, `fmul.2d`, `fcmgt.2d`, `fcmge.2d`, `add.2d`, `sub.2d`, `dup.2d`) and `33` `.16b` vector opcodes including in-place `bit.16b` masked updates.
- **Zero Stack Spills & Clean Register Hygiene:** All 12 scratch array base pointers (`x0..x11`), loop invariants, and 5 NEON constant vectors (`v24..v28`) stay register-resident throughout the 8,760-hour backward-induction loop. Platform-reserved `x18` and Apple frame-pointer `x29` are never touched.
- **Hardware Counter Timing (`CNTFRQ_EL0` / `CNTVCT_EL0`):** Each binary records its own live `CNTFRQ_EL0` and `isb`-fenced `CNTVCT_EL0` deltas into the `SARO0001` output header with identical `kernel_t0/t1` and `total_t0/t1` boundaries across ARM64, NEON-C, and Scalar-C (total timer stops right at `kernel_t1` before header formatting and output write). On macOS ARM64, C baselines linked against the current SDK observe `1,000,000,000 Hz` `CNTFRQ_EL0`, while the raw Mach-O declaring macOS 14 `LC_BUILD_VERSION` observes `24,000,000 Hz`, showing why per-binary `CNTFRQ_EL0` capture is mandatory.

---

## Interleaved Multi-Rep Benchmark Receipts

Measured on Apple Silicon (`Darwin arm64`, Apple M4, Apple Clang 21.0.0), **7 interleaved round-robin repetitions** (after 1 untimed warmup per binary) on the **1,100-scenario NYISO 2025 sweep** (`11 zones × 5 durations × 4 RTEs × 5 degradation costs`, `8,760h`, `S=51`, `841,344 B` input). Python/SciPy oracles were timed directly across all 11 zones at `D=4h, RTE=85%, κ=$5/MWh`.

| Implementation | Binary Size | `CNTFRQ_EL0` | 1,100-Solve Kernel Median (Min–Max) | Per-Solve Median | Throughput (M zone-hr/s) | Ratio vs ARM64+NEON | Max Diff vs Scalar-C (All 12 Fields) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Raw ARM64+NEON** (`dist/storagearb_arm64`) | **34,752 B** | 24,000,000 Hz | **817.73 ms** (813.02–826.10) | **0.743 ms** | **11.784** | **1.00x** | `0.000e+00` |
| **Matched Fair NEON-C** (`clang -O3 -mcpu=native`) | 33,936 B | 1,000,000,000 Hz | **776.19 ms** (771.11–779.62) | **0.706 ms** | **12.414** | **0.95x** (C faster) | `0.000e+00` |
| **Matched Scalar-C** (`-O3 -mcpu=native -fno-tree/slp-vectorize`) | 33,776 B | 1,000,000,000 Hz | 1705.50 ms (1699.10–1733.20) | 1.551 ms | 5.650 | 2.09x slower | ref |
| **SciPy HiGHS LP** (`linprog(method='highs')`) | — | — | *(11 zones timed)* | 93.660 ms | 0.094 | 126.0x slower | continuous UB |
| **Python NumPy DP** (Van Herk `S=51`) | — | — | *(11 zones timed)* | 401.302 ms | 0.022 | 539.8x slower | `1.46e-11` (rollout) / `6.91e-11` ($V_0$) |

*Historical transparency note:* The original pre-remediation receipt (`scripts/verify.sh` without `-mcpu=native`, monolithic `main()` without `restrict` causing 145 stack spills, and per-element `cnt_c`/`rem_c` resets that Clang if-converted into cross-domain GPR→SIMD `fmov/cmeq/dup/bit` stalls) measured **`1,398.57 ms`** ARM64 vs **`1,722.89 ms`** NEON-C (**`1.23x`**) and `2,738.37 ms` Scalar-C (`1.96x`). See the Track 5 M5 Max & fair-C re-audit table in the final section below for the complete side-by-side record.

**Pinned Binary SHA-256 Hashes (from `data/benchmark_results.json`):**
- `dist/storagearb_arm64`: `48876593b3d5fdcc5520b6d49486ca1e617629ab097fec8a8afdc5a2308ab93d`
- `baselines/c/storagearb_c_simd`: `38da91cac76c8b383b6b76fb49f11cd4032c68cd05f2d9be43a82ce7119ea405`
- `baselines/c/storagearb_c`: `69792e22bda4b8d63ff14367dd0201a6a112d4f58d8126ea8fece11b1998bdc1`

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

### Duration & Degradation Sensitivity (`RTE=85%`, `κ=$5/MWh`)

To measure marginal duration value without grid-quantization distortion, duration scaling is evaluated at **constant SoC energy spacing $\Delta e = 0.02\text{ MWh}$ (`S = 50·D + 1`: `S = 51, 101, 201, 301, 401`)**, holding effective inverter power uniform (`0.9979 MW` charge / `0.9957 MW` discharge for $D \ge 2\text{ h}$), alongside continuous HiGHS LP and the fixed-`S=51` sweep:

| `LONGIL` Duration | Constant-$\Delta e$ DP (`S`) | Continuous HiGHS LP | Fixed `S=51` Sweep | Fixed-`S=51` Eff. Power ($\hat{P}_c / \hat{P}_d$) |
|---|---:|---:|---:|---:|
| **1h** | **$15.97/kW-yr** (`S=51`) | $15.97/kW-yr | $15.97/kW-yr | 0.998 / 0.922 MW |
| **2h** | **$28.54/kW-yr** (`S=101`) | $28.56/kW-yr | $28.54/kW-yr | 0.998 / 0.996 MW |
| **4h** | **$45.61/kW-yr** (`S=201`) | $45.68/kW-yr | $44.87/kW-yr | 0.954 / 0.959 MW |
| **6h** | **$55.27/kW-yr** (`S=301`) | $55.40/kW-yr | $54.50/kW-yr | 0.911 / 0.996 MW |
| **8h** | **$60.84/kW-yr** (`S=401`) | $61.00/kW-yr | $55.66/kW-yr | 0.868 / 0.885 MW |

- **Unconfounded 6h → 8h marginal duration value (`LONGIL`):** Hours 6–8 add **`+$5.56/kW-yr`** on constant-resolution DP (`$55.27 → $60.84/kW-yr`, `$7.60/kWh-yr`, `224.2` EFC), closely tracking continuous HiGHS **`+$5.60/kW-yr`** (`$55.40 → $61.00/kW-yr`). By contrast, holding `S=51` fixed across durations causes $\Delta e = D/50$ to coarsen with duration, shrinking effective inverter power at `8h` to `0.868 MW` charge / `0.885 MW` discharge and artificially depressing the apparent `6h → 8h` increment to `+$1.16/kW-yr` (`$54.50 → $55.66/kW-yr`). Scaling $S$ proportionally to duration (`S = 50·D + 1`) eliminates this quantization confound.
- **Degradation elasticity (`LONGIL`, `4h`, `S=51`):** Raising $\kappa$ from `$0` → `$5` → `$20/MWh` reduces net revenue from `$61.71` → `$44.87` → `$19.79/kW-yr` while cutting annual cycling by **79.2%** (`432.4` → `339.3` → `89.7` EFC).

### Discrete-SoC Grid Convergence (`S = 21, 51, 101, 201`) & Negative-Price LP Pathology

| Case (`D=4h`) | HiGHS LP | HiGHS MILP (`gap=0`) | `S=21` Gap | `S=51` Gap | `S=101` Gap | `S=201` Gap | LP Sim. Charge+Discharge? |
|---|---:|---:|---:|---:|---:|---:|---|
| `LONGIL`, 85% RTE ($\eta\approx0.922$), $\kappa=\$5$ | $45.6772 | $45.6772 | 3.852% | 1.776% | 0.158% | 0.158% | No (0 hrs) |
| `N.Y.C.`, 85% RTE ($\eta\approx0.922$), $\kappa=\$5$ | $37.4235 | $37.4235 | 4.037% | 1.879% | 0.169% | 0.169% | No (0 hrs) |
| `LONGIL`, 81% RTE ($\eta=0.900$), $\kappa=\$5$ | $40.6440 | $40.6440 | 4.378% | 2.302% | 1.134% | 0.324% | No (0 hrs) |
| `CENTRL`, 85% RTE, $\kappa=\$0$ (7 neg hrs) | **$43.9537** | **$43.9536** | 3.909% | 1.812% | 0.163% | 0.163% | **YES: 1 hr (`0.07274 MWh` excess AC import)** |

**Two methodological insights verified directly in `data/benchmark_results.json`:**
1. **Lattice Floor-Quantization Effect:** On a uniform SoC grid, $K_c = \lfloor \eta_c P_{\max}/\Delta e \rfloor$ quantizes the effective hourly AC power cap $\hat{P}_c(S) = K_c \Delta e / \eta_c \le P_{\max}$. For irrational $\eta = \sqrt{0.85} \approx 0.921954$, `S=101` (`K_c=23, K_d=27`) and `S=201` (`K_c=46, K_d=54`) hit the exact same effective power caps (`0.99788 MW` charge, `0.99571 MW` discharge), producing an identical `0.1579%` gap; for rational $\eta = 0.90$ (`81%` RTE), doubling `S=101 → 201` unlocks the exact integer multiple `K_c=45` (`1.00000 MW` charge), dropping the gap from `1.1342%` to `0.3242%`.
2. **Negative-Price Simultaneous Charge/Discharge LP Pathology:** An unconstrained continuous LP allows $b_t > 0$ and $d_t > 0$ in the same hour to dissipate energy through round-trip losses and collect negative-price payments whenever:
   $$-p_t > \kappa \cdot \frac{1 + \eta_{\text{rt}}}{1 - \eta_{\text{rt}}}$$
   On real **2025 NYISO `CENTRL` DAM** (`7` negative-price hours down to `-$4.37/MWh`), at $\kappa = \$0/\text{MWh}$ the HiGHS LP triggers simultaneous charge+discharge in **1 hour** (`05/19/2025 14:00`, $p_t = -\$0.77/\text{MWh}$, $b_t = 1.0000\text{ MW}$, $d_t = 0.4122\text{ MW}$). During that hour, SoC *increased* by `+0.47488 MWh` (`2.7659 → 3.2407 MWh`), so total net AC import was `0.58782 MWh` (`0.51508 MWh` pure charging plus **`0.07274 MWh`** of excess simultaneous-operation AC import loss $d_t(\eta_{\text{rt}}^{-1} - 1)$), generating **`+$0.056`** of unphysical profit above the exact physical HiGHS MILP (`$43,953.6232`, `mip_rel_gap=0.0`). At $\kappa = \$5/\text{MWh}$ and `85%` RTE, the simultaneous-burn threshold is $p_t < -\$61.67/\text{MWh}$, which does not occur in 2025 NYISO DAM. **Our Bellman DP structurally forbids simultaneous charge/discharge in every regime** because each hour transitions to a single scalar next state $s'$.

---

## Security Guards & Deterministic Exit Codes

All three compiled binaries (`dist/storagearb_arm64`, `NEON-C`, `Scalar-C`) copy the validated regular-file input into private anonymous memory (`MAP_PRIVATE | MAP_ANON`) before parsing (preventing external concurrent mutation or `SIGBUS`), perform a TOCTOU-free descriptor aliasing check (`open` without `O_TRUNC` → `fstat64(out_fd)` fail-closed → `(st_dev, st_ino)` comparison → `ftruncate(out_fd, 0)`), and enforce identical fail-closed exit codes **`0..13`** (every code `0..13` asserted individually in `tests/test_suite.py`):

| Exit Code | Constant | Guard Enforced |
|---:|---|---|
| `0` | `EXIT_OK` | Valid solve and output write |
| `1` | `EXIT_USAGE` | `argc != 3` |
| `2` | `EXIT_OPEN_IN` | Input file open failed |
| `3` | `EXIT_STAT_IN` | `fstat64` failed, input is not a regular file (`!S_ISREG`), or `read` failed |
| `4` | `EXIT_BAD_MAGIC` | Input magic `!= "SARB0001"` |
| `5` | `EXIT_BAD_HEADER` | Invalid `version`/`flags`/`reserved`, non-zero `pad[24]` (`40..64`), bounds overflow, or trajectory count mismatch |
| `6` | `EXIT_SIZE_MISMATCH` | File `< 64 B`, `> 1 GiB`, truncated read, or `st_size != 64 + 8*num_series*T + 64*num_scenarios` |
| `7` | `EXIT_NONFINITE` | IEEE-754 `NaN`, `+Inf`, or `-Inf` (`0x7FF` mask) in any price, scenario parameter, step scale, or post-compute result |
| `8` | `EXIT_BAD_SCENARIO` | Invalid `E_max`, `P_max`, `eta_c`, `eta_d`, `kappa`, state indices, scale underflow, or coarse grid with `K_c < 1` / `K_d < 1` |
| `9` | `EXIT_ALIAS_IO` | Opened output fd shares `(st_dev, st_ino)` with input fd (same path, hardlink, or symlink) — rejected **before** `ftruncate` |
| `10` | `EXIT_OPEN_OUT` | Output `open(O_WRONLY | O_CREAT)` or `fstat64(out_fd)` failed |
| `11` | `EXIT_MMAP_FAIL` | `mmap` failed or unified scratch/output buffer exceeds 1 GiB acceptance limit |
| `12` | `EXIT_WRITE_FAIL` | `ftruncate(out_fd, 0)` or `write` failed |
| `13` | `EXIT_INFEASIBLE` | Terminal SoC constraint `s_term_min` is unreachable (`s_term_min > s_init + T*K_c`, final `s < s_term_min`, or `V_0 <= -1e200`) |

---

## Scope, Limitations & Where We Lose

1. **Perfect-Foresight Price-Taker Upper Bound:** Backward-induction DP over realized 2025 DAM LBMPs assumes perfect foresight over the full 8,760-hour horizon and zero price impact (price-taker). Real merchant batteries operate under forecast uncertainty and realize strictly lower revenues than this perfect-foresight benchmark.
2. **Energy-Only Arbitrage (No Capacity / Ancillary Services):** Revenues reported here reflect Day-Ahead energy arbitrage only. Real NYISO BESS revenue stacks also include Installed Capacity (ICAP), Real-Time 5-minute volatility, and Regulation/Spinning Reserves.
3. **Discrete-SoC Grid Gap vs Continuous LP/MILP:** Because DP discretizes SoC onto $S$ states, it incurs a downward floor-quantization gap (`~1.8–2.0%` at `S=51`, `~0.16–0.19%` at `S=101` for `4h`) relative to continuous-SoC HiGHS MILP/LP; comparing durations requires scaling $S$ with duration (constant $\Delta e$) so effective inverter power stays uniform. When a single continuous solve with complex multi-asset coupling constraints is needed, HiGHS MILP is strictly more expressive.
4. **Honest Comparison vs Fair NEON-C & Direct Syscall ABI Limitation:** While the original pre-remediation benchmark showed `dist/storagearb_arm64` (`1,398.57 ms`) beating an un-restricted `clang -O3` NEON-C baseline (`1,722.89 ms`) by `1.23x`, live re-auditing proved that advantage came from missing `-mcpu=native`, 145 stack spills in monolithic `main()`, and Clang if-converting `cnt_c == 0`/`rem_c == 0` into cross-domain GPR→SIMD `fmov/cmeq/dup/bit` stalls. Once `baselines/c/storagearb_c_simd.c` is compiled with `-O3 -mcpu=native` using `restrict` scratch arrays and textbook block-strided Van Herk loops (strict IEEE-754, zero `-ffast-math`, bit-exact `0.00e+00`), fair NEON-C lands at `1.044x` parity on Apple M5 Max (`727.99 ms` vs `697.01 ms`, `RECLASSIFIED_PARITY`) and **`0.95x`** (`776.19 ms` vs `817.73 ms`, `5.1%` lower runtime) with dual-ended block-strided scan on Apple M4. NEON-C is also far easier to maintain, links through `libSystem`, automatically adapts to future ARMv9/SME targets, and handles arbitrary model extensions (e.g., piecewise-linear degradation or state-dependent efficiency curves) cleanly. By contrast, `dist/storagearb_arm64` is Apple Silicon (`Darwin arm64`) only and invokes raw Darwin `svc #0x80` syscalls directly, which Apple does not guarantee as a stable ABI across future macOS versions.
5. **Single-Core Execution:** All benchmarks run single-threaded on one Apple Silicon core to isolate ISA/microarchitectural efficiency; multi-core batch dispatch across scenarios is trivially embarrassingly parallel on top of this kernel.

---

## Reproduce & Verify

```bash
# 1. Read-only SHA-256 & raw-ZIP-to-NPZ verification of all 15 pinned NYISO 2025 files
python3 scripts/fetch_data.py --verify

# 2. Run all 6 hardened verification gates (binary audit, C builds, exit codes 0..13,
#    NaN/Inf & aliasing guards, oracle cross-checks, privacy scan, SHA-256 & README receipts)
bash scripts/verify.sh

# 3. Re-run the 7-rep interleaved benchmark suite & regenerate charts
python3 scripts/benchmark.py
python3 scripts/make_charts.py
```

### Repository Layout

```text
storagearb-silicon/
├── src/emit_storagearb_arm64.py     # Raw AArch64+NEON Mach-O emitter (zero libc/libm)
├── dist/storagearb_arm64            # Emitted & ad-hoc signed 34,752 B (33.9 KiB; 3,696 B __text) binary
├── baselines/c/
│   ├── storagearb_c.c               # Matched Scalar-C baseline (-O3 -mcpu=native -fno-tree/slp-vectorize)
│   └── storagearb_c_simd.c          # Matched fair 2-wide NEON-C baseline (-O3 -mcpu=native, block-strided Van Herk)
├── scripts/
│   ├── fetch_data.py                # NYISO 2025 DAM downloader & fail-closed SHA-256 verifier
│   ├── io_format.py                 # SARB0001/SARO0001 binary protocol & exit codes 0..13
│   ├── oracle.py                    # NumPy Van Herk DP, brute-force DP, HiGHS LP & MILP oracles
│   ├── benchmark.py                 # Interleaved 7-rep benchmark & NYISO empirical analyzer
│   ├── make_charts.py               # Dark-mode 4-panel chart & header banner generator
│   └── verify.sh                    # Self-contained 6-gate verification runner
├── tests/test_suite.py              # Exhaustive exit-code (0..13), guard, and oracle test suite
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

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (`storagearb-silicon` — `RECLASSIFIED_PARITY`):** **No for general production; use Rust (`std::arch::aarch64`) or fair `-O3 -mcpu=native` NEON-C (`<arm_neon.h>`).** The original published **`+23.2%` (`1.23×`)** lead (`1,398.57 ms` vs `1,722.89 ms`) did **not** survive an algorithmically fair `-O3 -mcpu=native` C baseline (strict IEEE-754, zero `-ffast-math`, zero inline compute asm). In the Track 5 live **Apple M5 Max** re-audit (`nyiso_1100_scen`, 5 interleaved reps, Apple Clang 21.0.0), fixing the three baseline handicaps — (1) missing `-mcpu=native` in `scripts/verify.sh`, (2) 145 stack spills from 12 un-restricted pointers sharing `uint8_t *scratch` in monolithic `main()`, and (3) Clang if-converting `if (cnt_c == 0)`/`if (rem_c == 0)` into 4 cross-domain GPR→SIMD `fmov/cmeq/dup/bit` stalls per `s` iteration — collapsed the ratio from **`1.194×`** (`831.88 ms` vs `697.01 ms`) to **`1.044×`** (`727.99 ms` vs `697.01 ms`, **`RECLASSIFIED_PARITY`**, **BIT-EXACT `0.00e+00` max abs / `0.00e+00` max rel** across all `1,100 × 12 = 13,200` doubles). Running forward `P` and backward `Q` in lockstep from both ends of each `wc`/`wd` block in `baselines/c/storagearb_c_simd.c` further eliminates serial max-scan stalls and achieves **`0.95×`** (`776.19 ms` vs `817.73 ms` on Apple M4, bit-exact `0.00e+00`) — meaning standard LLVM NEON-C matches or beats raw hand-emitted ARM64 while keeping full portability, maintainability, and multi-core scalability.

| Benchmark Vintage & Host | Raw ARM64+NEON (`dist/storagearb_arm64`) | Matched NEON-C / LLVM | Scalar-C (`-O3` no-vec) | High-Level Baseline | Parity (`NEON-C` vs `ARM64`) | Verdict |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **Original Published Receipt** *(pre-remediation; `-O3` missing `-mcpu=native`, un-restricted `main()`, `cnt_c`/`rem_c` if-conv)* | `1,398.57 ms` (`1.00×`) | `1,722.89 ms` (`1.23×`) | `2,738.37 ms` (`1.96×`) | `102.75 ms/solve` HiGHS LP (`80.8×`) / `446.63 ms/solve` NumPy DP (`351.3×`) | BIT-EXACT (`0.00e+00`) | *(Superseded — baseline handicap)* |
| **Track 5 Fair-C Re-Audit — Apple M5 Max** *(5 interleaved reps, Apple Clang 21.0.0, `fair_c_check` `-O3 -mcpu=native`, `restrict`, block-strided Van Herk)* | **`697.01 ms`** (`1.00×`) | `831.88 ms` orig (`1.194×`) → **`727.99 ms`** fair (**`1.044×`**) | — | — | **BIT-EXACT (`0.00e+00` abs / `0.00e+00` rel, 13,200 doubles)** | **`RECLASSIFIED_PARITY`** |
| **Remediated Live Receipt — Apple M4** *(`data/benchmark_results.json`, 7 interleaved reps, `-O3 -mcpu=native`, `restrict`, dual-ended block-strided Van Herk)* | **`817.73 ms`** (`1.00×`) | **`776.19 ms`** (**`0.95×`**, C faster) | `1,705.50 ms` (`2.09×`) | `93.66 ms/solve` HiGHS LP (`126.0×`) / `401.30 ms/solve` NumPy DP (`539.8×`) | **BIT-EXACT (`0.00e+00` across all 12 fields & trajectories)** | **`RECLASSIFIED_PARITY` (LLVM wins)** |

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched Fair NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3 -mcpu=native` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Binary Footprint & Imports** | **`34,752 B`** (`3,696 B` `__text`), `27` `.2d` + `33` `.16b` NEON ops, **`0` libc/libm imports** | `33,936 B` (`clang`/LLVM; same backend as `rustc`) | `33,776 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `N = 62` algorithm-matched NEON-C baselines):* raw published median was `1.005×` (geomean `1.0248×`, IQR `[0.925×, 1.113×]`, `9` clear wins `>= 1.20×`). After live Track 5 fair-C re-auditing of all 9 `ARM64_CLEAR_WIN` repos on Apple M5 Max (`-O3 -mcpu=native`, strict IEEE-754, zero inline compute asm), **`0 / 9` clear wins survive above `1.05×`**, moving the suite median to **`0.990×`** (geomean **`0.9573×`**, IQR **`[0.910×, 1.030×]`**; **`0`** clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `28` ties `0.95×–1.09×`, `24` LLVM wins `< 0.95×`). Across the program, **nearly 100% of the 100×–500× speedup over Python/SciPy comes from leaving interpreted runtimes, designing $O(T \cdot S)$ Van Herk DP, and writing explicit 128-bit NEON vectorization** — all of which portable C or Rust captures at parity with hand-emitted ARM64.
