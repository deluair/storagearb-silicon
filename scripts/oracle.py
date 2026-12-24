#!/usr/bin/env python3
"""Independent verification oracles for Grid-Scale Battery Storage Arbitrage:

1. Exact Bellman Backward-Induction DP (Van Herk O(T*S) NumPy reference)
2. Direct Brute-Force O(T*S*K) Bellman DP (cross-checks separable Van Herk math)
3. SciPy HiGHS Continuous-SoC Linear Program (LP upper bound — and decomposes
   simultaneous charge/discharge net AC import vs excess simultaneous-operation
   energy loss under negative prices)
4. SciPy HiGHS Continuous-SoC Mixed-Integer Linear Program (MILP with explicit
   `mip_rel_gap=0.0` and dual-bound verification, enforcing physical inverter
   mutual exclusivity b_t * d_t = 0)
"""
from __future__ import annotations

import math

import numpy as np
from io_format import ScenarioResult, ScenarioSpec, compute_step_limits
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

NEG_INF_SENTINEL = -1e300


def _check_terminal_feasibility(T: int, spec: ScenarioSpec, kc: int) -> None:
    if kc < 1:
        raise ValueError(f"Invalid charge step limit K_c={kc}")
    if spec.s_term_min > spec.s_init:
        needed = spec.s_term_min - spec.s_init
        if T * kc < needed:
            raise ValueError(
                f"Infeasible terminal SoC constraint: s_init={spec.s_init}, "
                f"s_term_min={spec.s_term_min}, T={T}, K_c={kc} (max gain {T * kc} < {needed})"
            )


def solve_dp_van_herk(
    prices: np.ndarray,
    spec: ScenarioSpec,
) -> tuple[ScenarioResult, np.ndarray | None]:
    """Exact Bellman backward induction using separable Van Herk sliding-window max."""
    p = np.asarray(prices, dtype=np.float64)
    T = p.shape[0]
    S = spec.S
    delta_e, kc, kd = compute_step_limits(S, spec.E_max, spec.P_max, spec.eta_c, spec.eta_d)
    if kd < 1:
        raise ValueError(f"Invalid discharge step limit K_d={kd}")
    _check_terminal_feasibility(T, spec, kc)

    wc = kc + 1
    wd = kd + 1
    Lc = ((S - 1) // wc) * wc

    v_next = np.zeros(S, dtype=np.float64)
    if spec.s_term_min > 0:
        v_next[: spec.s_term_min] = NEG_INF_SENTINEL

    policy = np.empty((T, S), dtype=np.int16)
    s_idx = np.arange(S, dtype=np.float64)
    s_int = np.arange(S, dtype=np.int64)

    chg_scale = delta_e / spec.eta_c
    dis_scale = spec.eta_d * delta_e

    pa = np.empty(S, dtype=np.float64)
    qa = np.empty(S, dtype=np.float64)
    pb = np.empty(S, dtype=np.float64)
    qb = np.empty(S, dtype=np.float64)
    ipa = np.empty(S, dtype=np.int64)
    iqa = np.empty(S, dtype=np.int64)
    ipb = np.empty(S, dtype=np.int64)
    iqb = np.empty(S, dtype=np.int64)

    for t in range(T - 1, -1, -1):
        pt = float(p[t])
        c_chg = -(pt + spec.kappa) * chg_scale
        c_dis = (pt - spec.kappa) * dis_scale

        a = v_next + c_chg * s_idx
        b = v_next - c_dis * s_idx

        # Forward prefix max within blocks of wc (for a) and wd (for b)
        cnt_c = 0
        cnt_d = 0
        for s in range(S):
            if cnt_c == 0:
                pa[s] = a[s]
                ipa[s] = s
            else:
                if a[s] > pa[s - 1]:
                    pa[s] = a[s]
                    ipa[s] = s
                else:
                    pa[s] = pa[s - 1]
                    ipa[s] = ipa[s - 1]
            cnt_c += 1
            if cnt_c == wc:
                cnt_c = 0

            if cnt_d == 0:
                pb[s] = b[s]
                ipb[s] = s
            else:
                if b[s] > pb[s - 1]:
                    pb[s] = b[s]
                    ipb[s] = s
                else:
                    pb[s] = pb[s - 1]
                    ipb[s] = ipb[s - 1]
            cnt_d += 1
            if cnt_d == wd:
                cnt_d = 0

        # Backward suffix max within blocks
        qa[S - 1] = a[S - 1]
        iqa[S - 1] = S - 1
        qb[S - 1] = b[S - 1]
        iqb[S - 1] = S - 1
        for s in range(S - 2, -1, -1):
            if (s + 1) % wc == 0:
                qa[s] = a[s]
                iqa[s] = s
            else:
                if a[s] >= qa[s + 1]:
                    qa[s] = a[s]
                    iqa[s] = s
                else:
                    qa[s] = qa[s + 1]
                    iqa[s] = iqa[s + 1]

            if (s + 1) % wd == 0:
                qb[s] = b[s]
                iqb[s] = s
            else:
                if b[s] >= qb[s + 1]:
                    qb[s] = b[s]
                    iqb[s] = s
                else:
                    qb[s] = qb[s + 1]
                    iqb[s] = iqb[s + 1]

        # Combine charge window [s, min(S-1, s + wc - 1)]
        r_idx = np.minimum(S - 1, s_int + (wc - 1))
        use_pa = (s_int < Lc) & (pa[r_idx] > qa)
        best_a = np.where(use_pa, pa[r_idx], qa)
        best_ia = np.where(use_pa, ipa[r_idx], iqa)
        chg_val = best_a - c_chg * s_idx

        # Combine discharge window [max(0, s - wd + 1), s]
        l_idx = np.maximum(0, s_int - (wd - 1))
        use_qb = (s_int >= wd) & (qb[l_idx] >= pb)
        # Match strict tie-break: P_B[s] > Q_B[l] picks P_B[s], else Q_B[l] (smaller index)
        best_b = np.where(use_qb, qb[l_idx], pb)
        best_ib = np.where(use_qb, iqb[l_idx], ipb)
        dis_val = best_b + c_dis * s_idx

        # 3-way max: idle -> charge -> discharge (strict >)
        v_cur = v_next.copy()
        best_s = s_int.copy()

        m_chg = chg_val > v_cur
        v_cur = np.where(m_chg, chg_val, v_cur)
        best_s = np.where(m_chg, best_ia, best_s)

        m_dis = dis_val > v_cur
        v_cur = np.where(m_dis, dis_val, v_cur)
        best_s = np.where(m_dis, best_ib, best_s)

        policy[t, :] = best_s.astype(np.int16)
        v_next = v_cur

    v0_opt = float(v_next[spec.s_init])
    return _rollout_policy(p, spec, policy, delta_e, v0_opt)


def solve_dp_direct_bruteforce(
    prices: np.ndarray,
    spec: ScenarioSpec,
) -> tuple[ScenarioResult, np.ndarray | None]:
    """Direct O(T * S * (K_c + K_d)) Bellman DP without separable transform (cross-check)."""
    p = np.asarray(prices, dtype=np.float64)
    T = p.shape[0]
    S = spec.S
    delta_e, kc, kd = compute_step_limits(S, spec.E_max, spec.P_max, spec.eta_c, spec.eta_d)
    if kd < 1:
        raise ValueError(f"Invalid discharge step limit K_d={kd}")
    _check_terminal_feasibility(T, spec, kc)

    v_next = np.zeros(S, dtype=np.float64)
    if spec.s_term_min > 0:
        v_next[: spec.s_term_min] = NEG_INF_SENTINEL

    policy = np.empty((T, S), dtype=np.int16)
    chg_scale = delta_e / spec.eta_c
    dis_scale = spec.eta_d * delta_e
    s_int = np.arange(S, dtype=np.int64)

    for t in range(T - 1, -1, -1):
        pt = float(p[t])
        c_chg = -(pt + spec.kappa) * chg_scale
        c_dis = (pt - spec.kappa) * dis_scale

        v_cur = v_next.copy()
        best_s = s_int.copy()

        for k in range(1, kc + 1):
            cand = v_next[k:] + c_chg * k
            m = cand > v_cur[: S - k]
            v_cur[: S - k] = np.where(m, cand, v_cur[: S - k])
            best_s[: S - k] = np.where(m, s_int[: S - k] + k, best_s[: S - k])

        for k in range(1, kd + 1):
            cand = v_next[: S - k] + c_dis * k
            m = cand > v_cur[k:]
            v_cur[k:] = np.where(m, cand, v_cur[k:])
            best_s[k:] = np.where(m, s_int[k:] - k, best_s[k:])

        policy[t, :] = best_s.astype(np.int16)
        v_next = v_cur

    v0_opt = float(v_next[spec.s_init])
    return _rollout_policy(p, spec, policy, delta_e, v0_opt)


def _rollout_policy(
    p: np.ndarray,
    spec: ScenarioSpec,
    policy: np.ndarray,
    delta_e: float,
    v0_opt: float,
) -> tuple[ScenarioResult, np.ndarray | None]:
    T = p.shape[0]
    s = spec.s_init
    gross_arb = 0.0
    deg_cost = 0.0
    total_chg = 0.0
    total_dis = 0.0
    neg_chg = 0.0
    neg_rev = 0.0
    traj = np.empty((T, 3), dtype=np.float64) if spec.write_trajectory else None

    for t in range(T):
        s_next = int(policy[t, s])
        pt = float(p[t])
        if s_next > s:
            b = (s_next - s) * delta_e / spec.eta_c
            d = 0.0
        elif s_next < s:
            b = 0.0
            d = (s - s_next) * delta_e * spec.eta_d
        else:
            b = 0.0
            d = 0.0
        gross_t = pt * (d - b)
        deg_t = spec.kappa * (b + d)
        gross_arb += gross_t
        deg_cost += deg_t
        total_chg += b
        total_dis += d
        if pt < 0.0:
            neg_chg += b
            neg_rev += gross_t - deg_t
        s = s_next
        if traj is not None:
            traj[t, 0] = b
            traj[t, 1] = d
            traj[t, 2] = s * delta_e

    rollout_net = gross_arb - deg_cost
    efc = total_dis / spec.E_max
    neg_share = (neg_rev / rollout_net) if rollout_net > 0.0 else 0.0
    final_soc = s * delta_e
    rev_kw_yr = rollout_net / (1000.0 * spec.P_max)

    if not math.isfinite(v0_opt) or not math.isfinite(rollout_net):
        raise ValueError(f"Non-finite DP output: v0={v0_opt}, rollout_net={rollout_net}")
    if s < spec.s_term_min or v0_opt <= -1e200:
        raise ValueError(
            f"Infeasible terminal SoC after rollout: final_s={s} < s_term_min={spec.s_term_min}, v0={v0_opt}"
        )

    res = ScenarioResult(
        v0_optimal_usd=v0_opt,
        rollout_net_usd=rollout_net,
        gross_arb_usd=gross_arb,
        deg_cost_usd=deg_cost,
        total_charge_mwh=total_chg,
        total_discharge_mwh=total_dis,
        equiv_full_cycles=efc,
        neg_price_charge_mwh=neg_chg,
        neg_price_rev_usd=neg_rev,
        neg_price_share=neg_share,
        final_soc_mwh=final_soc,
        rev_per_kw_yr=rev_kw_yr,
    )
    return res, traj


def solve_highs_lp(
    prices: np.ndarray,
    E_max: float,
    P_max: float,
    eta_c: float,
    eta_d: float,
    kappa: float,
    e_init: float = 0.0,
    e_term_min: float = 0.0,
) -> dict:
    """Continuous-SoC LP upper bound via SciPy HiGHS (`linprog(method='highs')`).

    Variables (3*T total):
      b[0..T-1]     in [0, P_max]   (AC grid charge, MWh)
      d[0..T-1]     in [0, P_max]   (AC grid discharge, MWh)
      e[1..T]       in [0, E_max]   (stored energy after hour t; e[T] >= e_term_min)

    Equality constraints (T rows):
      t = 0:   e[1] - eta_c*b[0] + (1/eta_d)*d[0] = e_init
      t >= 1:  e[t+1] - e[t] - eta_c*b[t] + (1/eta_d)*d[t] = 0

    Maximize sum_t [ p_t*(d_t - b_t) - kappa*(b_t + d_t) ]
    <=> Minimize sum_t [ (p_t + kappa)*b_t + (kappa - p_t)*d_t ]
    """
    p = np.asarray(prices, dtype=np.float64)
    T = p.shape[0]
    n_vars = 3 * T

    c = np.zeros(n_vars, dtype=np.float64)
    c[0:T] = p + kappa
    c[T : 2 * T] = kappa - p

    rows = []
    cols = []
    vals = []
    idx = np.arange(T)
    rows.append(idx)
    cols.append(idx)
    vals.append(np.full(T, -eta_c, dtype=np.float64))
    rows.append(idx)
    cols.append(T + idx)
    vals.append(np.full(T, 1.0 / eta_d, dtype=np.float64))
    rows.append(idx)
    cols.append(2 * T + idx)
    vals.append(np.ones(T, dtype=np.float64))
    t_ge1 = np.arange(1, T)
    rows.append(t_ge1)
    cols.append(2 * T + t_ge1 - 1)
    vals.append(np.full(T - 1, -1.0, dtype=np.float64))

    A_eq = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(T, n_vars),
    )
    b_eq = np.zeros(T, dtype=np.float64)
    b_eq[0] = e_init

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.empty(n_vars, dtype=np.float64)
    ub[0:T] = P_max
    ub[T : 2 * T] = P_max
    ub[2 * T : 3 * T] = E_max
    lb[3 * T - 1] = e_term_min

    res = linprog(
        c,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=list(zip(lb, ub)),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"HiGHS LP failed: {res.message}")

    x = res.x
    b = x[0:T]
    d = x[T : 2 * T]
    e = x[2 * T : 3 * T]
    net_usd = float(np.sum(p * (d - b) - kappa * (b + d)))
    sim_mask = (b > 1e-6) & (d > 1e-6)
    sim_hours = int(np.sum(sim_mask))
    sim_profit_usd = (
        float(np.sum((p * (d - b) - kappa * (b + d))[sim_mask])) if sim_hours > 0 else 0.0
    )
    # Decompose simultaneous-hour energy accurately:
    # - net AC import during simultaneous hours: sum(b_t - d_t)
    # - excess AC import attributable strictly to simultaneous operation:
    #   compare actual net AC import (b_t - d_t) against the minimum single-direction
    #   AC import required to produce the exact same SoC change delta_e_t = e_t - e_{t-1}.
    sim_net_ac_import_mwh = float(np.sum((b - d)[sim_mask])) if sim_hours > 0 else 0.0
    sim_excess_import_mwh = 0.0
    sim_soc_delta_mwh = 0.0
    for h in np.where(sim_mask)[0]:
        e_prev = e_init if h == 0 else float(e[h - 1])
        dsoc = float(e[h]) - e_prev
        sim_soc_delta_mwh += dsoc
        pure_import = (dsoc / eta_c) if dsoc >= 0.0 else (dsoc * eta_d)
        sim_excess_import_mwh += (float(b[h]) - float(d[h])) - pure_import

    return {
        "net_usd": net_usd,
        "rev_per_kw_yr": net_usd / (1000.0 * P_max),
        "total_charge_mwh": float(np.sum(b)),
        "total_discharge_mwh": float(np.sum(d)),
        "equiv_full_cycles": float(np.sum(d)) / E_max,
        "final_soc_mwh": float(e[-1]),
        "simultaneous_cd_hours": sim_hours,
        "simultaneous_cd_profit_usd": sim_profit_usd,
        "simultaneous_cd_net_ac_import_mwh": sim_net_ac_import_mwh,
        "simultaneous_cd_excess_import_mwh": sim_excess_import_mwh,
        "simultaneous_cd_soc_delta_mwh": sim_soc_delta_mwh,
    }


def solve_highs_milp(
    prices: np.ndarray,
    E_max: float,
    P_max: float,
    eta_c: float,
    eta_d: float,
    kappa: float,
    e_init: float = 0.0,
    e_term_min: float = 0.0,
) -> dict:
    """Continuous-SoC MILP via SciPy HiGHS forbidding simultaneous charge+discharge.

    Sets `mip_rel_gap=0.0` explicitly and reports both incumbent and `mip_dual_bound_usd`.
    Adds binary z_t in {0, 1} ONLY on hours where simultaneous charge+discharge
    could possibly be profitable: -p_t > kappa * (1 + eta_c*eta_d) / (1 - eta_c*eta_d)
    (with tiny safety margin). This is mathematically equivalent to full-horizon
    binary variables by KKT complementarity on all remaining hours.
    """
    p = np.asarray(prices, dtype=np.float64)
    T = p.shape[0]
    eta_rt = eta_c * eta_d
    if eta_rt < 1.0:
        thresh = -kappa * (1.0 + eta_rt) / (1.0 - eta_rt) + 1e-6
    else:
        thresh = -math.inf
    cand_hours = np.where(p < thresh)[0]
    n_bin = int(cand_hours.size)
    if n_bin == 0:
        lp = solve_highs_lp(prices, E_max, P_max, eta_c, eta_d, kappa, e_init, e_term_min)
        lp["binary_hours_constrained"] = 0
        lp["mip_dual_bound_usd"] = lp["net_usd"]
        lp["mip_gap"] = 0.0
        return lp

    n_vars = 3 * T + n_bin
    c = np.zeros(n_vars, dtype=np.float64)
    c[0:T] = p + kappa
    c[T : 2 * T] = kappa - p

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[3 * T :] = 1

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.empty(n_vars, dtype=np.float64)
    ub[0:T] = P_max
    ub[T : 2 * T] = P_max
    ub[2 * T : 3 * T] = E_max
    lb[3 * T - 1] = e_term_min
    ub[3 * T :] = 1.0

    rows = []
    cols = []
    vals = []
    idx = np.arange(T)
    rows.append(idx)
    cols.append(idx)
    vals.append(np.full(T, -eta_c, dtype=np.float64))
    rows.append(idx)
    cols.append(T + idx)
    vals.append(np.full(T, 1.0 / eta_d, dtype=np.float64))
    rows.append(idx)
    cols.append(2 * T + idx)
    vals.append(np.ones(T, dtype=np.float64))
    t_ge1 = np.arange(1, T)
    rows.append(t_ge1)
    cols.append(2 * T + t_ge1 - 1)
    vals.append(np.full(T - 1, -1.0, dtype=np.float64))

    j_idx = np.arange(n_bin)
    r_b = T + 2 * j_idx
    rows.append(r_b)
    cols.append(cand_hours)
    vals.append(np.ones(n_bin, dtype=np.float64))
    rows.append(r_b)
    cols.append(3 * T + j_idx)
    vals.append(np.full(n_bin, -P_max, dtype=np.float64))
    r_d = T + 2 * j_idx + 1
    rows.append(r_d)
    cols.append(T + cand_hours)
    vals.append(np.ones(n_bin, dtype=np.float64))
    rows.append(r_d)
    cols.append(3 * T + j_idx)
    vals.append(np.full(n_bin, P_max, dtype=np.float64))

    n_cons = T + 2 * n_bin
    A = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_cons, n_vars),
    )
    con_lb = np.full(n_cons, -np.inf, dtype=np.float64)
    con_ub = np.zeros(n_cons, dtype=np.float64)
    con_lb[0:T] = 0.0
    con_ub[0:T] = 0.0
    con_lb[0] = e_init
    con_ub[0] = e_init
    con_ub[T + 1 :: 2] = P_max

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, con_lb, con_ub),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(f"HiGHS MILP failed: {res.message}")

    x = res.x
    b = x[0:T]
    d = x[T : 2 * T]
    e = x[2 * T : 3 * T]
    net_usd = float(np.sum(p * (d - b) - kappa * (b + d)))
    sim_hours = int(np.sum((b > 1e-6) & (d > 1e-6)))
    # milp minimizes c^T x = -profit, so upper bound on profit is -mip_dual_bound
    dual_bound_usd = float(-res.mip_dual_bound) if res.mip_dual_bound is not None else net_usd
    mip_gap = float(res.mip_gap) if res.mip_gap is not None else 0.0
    return {
        "net_usd": net_usd,
        "mip_dual_bound_usd": dual_bound_usd,
        "mip_gap": mip_gap,
        "rev_per_kw_yr": net_usd / (1000.0 * P_max),
        "total_charge_mwh": float(np.sum(b)),
        "total_discharge_mwh": float(np.sum(d)),
        "equiv_full_cycles": float(np.sum(d)) / E_max,
        "final_soc_mwh": float(e[-1]),
        "simultaneous_cd_hours": sim_hours,
        "binary_hours_constrained": n_bin,
    }
