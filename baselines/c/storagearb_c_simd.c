/*
 * Matched NEON-C baseline for Grid-Scale Battery Storage Arbitrage DP.
 * Compiled with: clang -O3 -mcpu=native
 *
 * Implements the EXACT same 2-wide NEON `.2d` paired separable Van Herk O(T*S)
 * Bellman backward-induction DP (dual-ended block-strided prefix/suffix scan
 * with `restrict` scratch arrays, strict IEEE-754, zero `-ffast-math`),
 * SARB0001/SARO0001 wire format, private input snapshot, TOCTOU-free fd
 * aliasing guard (open without O_TRUNC -> fstat -> compare -> ftruncate),
 * validation guards, exit codes (0..13), unified 1 GiB scratch budget, and
 * CNTVCT_EL0/CNTFRQ_EL0 timer boundaries as `dist/storagearb_arm64`.
 */
#if !defined(__aarch64__)
#error "storagearb_c_simd.c requires AArch64 NEON (__aarch64__)"
#endif

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    EXIT_OK = 0,
    EXIT_USAGE = 1,
    EXIT_OPEN_IN = 2,
    EXIT_STAT_IN = 3,
    EXIT_BAD_MAGIC = 4,
    EXIT_BAD_HEADER = 5,
    EXIT_SIZE_MISMATCH = 6,
    EXIT_NONFINITE = 7,
    EXIT_BAD_SCENARIO = 8,
    EXIT_ALIAS_IO = 9,
    EXIT_OPEN_OUT = 10,
    EXIT_MMAP_FAIL = 11,
    EXIT_WRITE_FAIL = 12,
    EXIT_INFEASIBLE = 13
};

typedef struct __attribute__((packed)) {
    uint8_t magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t num_series;
    uint32_t T;
    uint32_t num_scenarios;
    uint32_t max_S;
    uint32_t num_traj_scenarios;
    uint32_t reserved;
    uint8_t pad[24];
} InputHeader;

typedef struct __attribute__((packed)) {
    uint32_t price_series_idx;
    uint32_t S;
    uint32_t s_init;
    uint32_t s_term_min;
    double E_max;
    double P_max;
    double eta_c;
    double eta_d;
    double kappa;
    uint32_t flags;
    uint32_t pad;
} ScenarioSpec;

typedef struct __attribute__((packed)) {
    uint8_t magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t num_scenarios;
    uint32_t T;
    uint32_t num_traj_scenarios;
    uint32_t reserved;
    uint64_t kernel_ticks;
    uint64_t cntfrq_hz;
    uint64_t total_ticks;
    uint64_t paired_batches;
} OutputHeader;

typedef struct __attribute__((packed)) {
    double v0_optimal_usd;
    double rollout_net_usd;
    double gross_arb_usd;
    double deg_cost_usd;
    double total_charge_mwh;
    double total_discharge_mwh;
    double equiv_full_cycles;
    double neg_price_charge_mwh;
    double neg_price_rev_usd;
    double neg_price_share;
    double final_soc_mwh;
    double rev_per_kw_yr;
} ResultRec;

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static inline uint64_t read_cntvct(void) {
    uint64_t t;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(t) :: "memory");
    return t;
}

static inline int is_finite_bits(uint64_t bits) {
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return is_finite_bits(bits);
}

static inline int compute_clamped_step(double raw, int64_t sm1, int64_t *out_k) {
    if (!(raw >= 1.0)) {
        return 0;
    }
    if (raw >= (double)sm1) {
        *out_k = sm1;
        return 1;
    }
    *out_k = (int64_t)floor(raw);
    return (*out_k >= 1);
}

static inline int result_all_finite(const ResultRec *rr) {
    double vals[12];
    memcpy(vals, rr, sizeof(vals));
    for (int k = 0; k < 12; ++k) {
        if (!is_finite_f64(vals[k])) {
            return 0;
        }
    }
    return 1;
}

static inline int rollout_one(
    uint64_t scen_idx,
    int lane,
    const ScenarioSpec *sc,
    const double *prices,
    uint64_t T,
    const int16_t *policy,
    const float64x2_t *V0,
    ResultRec *results,
    double *traj_base,
    uint64_t *traj_written
) {
    int64_t S = (int64_t)sc->S;
    double delta_e = sc->E_max / (double)(S - 1);
    double chg_scale = delta_e / sc->eta_c;
    double dis_scale = sc->eta_d * delta_e;
    double kappa = sc->kappa;
    const double *p = prices + (uint64_t)sc->price_series_idx * T;

    double v0_pair[2];
    vst1q_f64(v0_pair, V0[sc->s_init]);
    double v0_opt = v0_pair[lane];

    int64_t s = (int64_t)sc->s_init;
    double gross_arb = 0.0, deg_cost = 0.0, total_chg = 0.0, total_dis = 0.0;
    double neg_chg = 0.0, neg_rev = 0.0;
    double *traj_ptr = NULL;
    if (sc->flags & 1U) {
        traj_ptr = traj_base + (*traj_written) * T * 3ULL;
        (*traj_written)++;
    }
    for (uint64_t t = 0; t < T; ++t) {
        int64_t s_next = (int64_t)policy[t * (uint64_t)S + (uint64_t)s];
        double pt = p[t];
        double b = 0.0, d = 0.0;
        if (s_next > s) {
            b = (double)(s_next - s) * chg_scale;
        } else if (s_next < s) {
            d = (double)(s - s_next) * dis_scale;
        }
        double gross_t = pt * (d - b);
        double deg_t = kappa * (b + d);
        gross_arb += gross_t;
        deg_cost += deg_t;
        total_chg += b;
        total_dis += d;
        if (pt < 0.0) {
            neg_chg += b;
            neg_rev += gross_t - deg_t;
        }
        s = s_next;
        if (traj_ptr != NULL) {
            traj_ptr[0] = b;
            traj_ptr[1] = d;
            traj_ptr[2] = (double)s * delta_e;
            traj_ptr += 3;
        }
    }
    double rollout_net = gross_arb - deg_cost;
    ResultRec *rr = &results[scen_idx];
    rr->v0_optimal_usd = v0_opt;
    rr->rollout_net_usd = rollout_net;
    rr->gross_arb_usd = gross_arb;
    rr->deg_cost_usd = deg_cost;
    rr->total_charge_mwh = total_chg;
    rr->total_discharge_mwh = total_dis;
    rr->equiv_full_cycles = total_dis / sc->E_max;
    rr->neg_price_charge_mwh = neg_chg;
    rr->neg_price_rev_usd = neg_rev;
    rr->neg_price_share = (rollout_net > 0.0) ? (neg_rev / rollout_net) : 0.0;
    rr->final_soc_mwh = (double)s * delta_e;
    rr->rev_per_kw_yr = rollout_net / (1000.0 * sc->P_max);

    if (!result_all_finite(rr)) {
        return EXIT_NONFINITE;
    }
    if (s < (int64_t)sc->s_term_min || v0_opt <= -1e200) {
        return EXIT_INFEASIBLE;
    }
    return EXIT_OK;
}

static __attribute__((noinline)) const float64x2_t *run_paired_van_herk(
    int64_t S,
    int64_t T,
    int64_t kc0,
    int64_t kd0,
    const double *restrict p0,
    const double *restrict p1,
    float64x2_t v_kappa,
    float64x2_t v_neg_cs,
    float64x2_t v_ds,
    float64x2_t *restrict vn,
    float64x2_t *restrict vc,
    float64x2_t *restrict A,
    float64x2_t *restrict B,
    float64x2_t *restrict P_A,
    float64x2_t *restrict Q_A,
    float64x2_t *restrict P_B,
    float64x2_t *restrict Q_B,
    uint64x2_t  *restrict idxP_A,
    uint64x2_t  *restrict idxQ_A,
    uint64x2_t  *restrict idxP_B,
    uint64x2_t  *restrict idxQ_B,
    int16_t     *restrict policy0,
    int16_t     *restrict policy1
) {
    const int64_t Sm1 = S - 1;
    const int64_t wc = kc0 + 1;
    const int64_t wd = kd0 + 1;
    const int64_t Lc = (Sm1 / wc) * wc;
    const float64x2_t v_one_f = vdupq_n_f64(1.0);
    const uint64x2_t v_one_u = vdupq_n_u64(1ULL);

    for (int64_t t = T - 1; t >= 0; --t) {
        double pt_arr[2] = { p0[t], p1[t] };
        float64x2_t v_p = vld1q_f64(pt_arr);
        float64x2_t v_c_chg = vmulq_f64(vaddq_f64(v_p, v_kappa), v_neg_cs);
        float64x2_t v_c_dis = vmulq_f64(vsubq_f64(v_p, v_kappa), v_ds);

        /* Pass 0: Linearized charge/discharge value transforms A[s], B[s] */
        float64x2_t v_sf = vdupq_n_f64(0.0);
        for (int64_t s = 0; s < S; ++s) {
            float64x2_t v_n = vn[s];
            A[s] = vfmaq_f64(v_n, v_c_chg, v_sf);
            B[s] = vfmsq_f64(v_n, v_c_dis, v_sf);
            v_sf = vaddq_f64(v_sf, v_one_f);
        }

        /* Pass 1: Textbook block-strided Van Herk for A (P_A forward + Q_A backward in lockstep) */
        for (int64_t blk = 0; blk < S; blk += wc) {
            int64_t end = blk + wc;
            if (end > S) end = S;
            int64_t last = end - 1;
            int64_t len = end - blk;

            float64x2_t cur_pa = A[blk];
            uint64x2_t v_sif = vdupq_n_u64((uint64_t)blk);
            uint64x2_t cur_ipa = v_sif;
            P_A[blk] = cur_pa;
            idxP_A[blk] = cur_ipa;

            float64x2_t cur_qa = A[last];
            uint64x2_t v_sib = vdupq_n_u64((uint64_t)last);
            uint64x2_t cur_iqa = v_sib;
            Q_A[last] = cur_qa;
            idxQ_A[last] = cur_iqa;

            for (int64_t k = 1; k < len; ++k) {
                int64_t sf = blk + k;
                int64_t sb = last - k;
                v_sif = vaddq_u64(v_sif, v_one_u);
                v_sib = vsubq_u64(v_sib, v_one_u);

                float64x2_t v_af = A[sf];
                float64x2_t v_ab = A[sb];

                uint64x2_t mf = vcgtq_f64(v_af, cur_pa);
                cur_pa = vbslq_f64(mf, v_af, cur_pa);
                cur_ipa = vbslq_u64(mf, v_sif, cur_ipa);
                P_A[sf] = cur_pa;
                idxP_A[sf] = cur_ipa;

                uint64x2_t mb = vcgeq_f64(v_ab, cur_qa);
                cur_qa = vbslq_f64(mb, v_ab, cur_qa);
                cur_iqa = vbslq_u64(mb, v_sib, cur_iqa);
                Q_A[sb] = cur_qa;
                idxQ_A[sb] = cur_iqa;
            }
        }

        /* Pass 2: Textbook block-strided Van Herk for B (P_B forward + Q_B backward in lockstep) */
        for (int64_t blk = 0; blk < S; blk += wd) {
            int64_t end = blk + wd;
            if (end > S) end = S;
            int64_t last = end - 1;
            int64_t len = end - blk;

            float64x2_t cur_pb = B[blk];
            uint64x2_t v_sif = vdupq_n_u64((uint64_t)blk);
            uint64x2_t cur_ipb = v_sif;
            P_B[blk] = cur_pb;
            idxP_B[blk] = cur_ipb;

            float64x2_t cur_qb = B[last];
            uint64x2_t v_sib = vdupq_n_u64((uint64_t)last);
            uint64x2_t cur_iqb = v_sib;
            Q_B[last] = cur_qb;
            idxQ_B[last] = cur_iqb;

            for (int64_t k = 1; k < len; ++k) {
                int64_t sf = blk + k;
                int64_t sb = last - k;
                v_sif = vaddq_u64(v_sif, v_one_u);
                v_sib = vsubq_u64(v_sib, v_one_u);

                float64x2_t v_bf = B[sf];
                float64x2_t v_bb = B[sb];

                uint64x2_t mf = vcgtq_f64(v_bf, cur_pb);
                cur_pb = vbslq_f64(mf, v_bf, cur_pb);
                cur_ipb = vbslq_u64(mf, v_sif, cur_ipb);
                P_B[sf] = cur_pb;
                idxP_B[sf] = cur_ipb;

                uint64x2_t mb = vcgeq_f64(v_bb, cur_qb);
                cur_qb = vbslq_f64(mb, v_bb, cur_qb);
                cur_iqb = vbslq_u64(mb, v_sib, cur_iqb);
                Q_B[sb] = cur_qb;
                idxQ_B[sb] = cur_iqb;
            }
        }

        /* Pass 3: Combine charge, discharge, and idle transitions */
        v_sf = vdupq_n_f64(0.0);
        uint64x2_t v_si = vdupq_n_u64(0ULL);
        int16_t *restrict pr0 = policy0 + (uint64_t)t * (uint64_t)S;
        int16_t *restrict pr1 = policy1 + (uint64_t)t * (uint64_t)S;

        for (int64_t s = 0; s < S; ++s) {
            float64x2_t best_a = Q_A[s];
            uint64x2_t best_ia = idxQ_A[s];
            if (s < Lc) {
                int64_t r = s + kc0;
                if (r > Sm1) r = Sm1;
                float64x2_t pa_r = P_A[r];
                uint64x2_t m = vcgtq_f64(pa_r, best_a);
                best_a = vbslq_f64(m, pa_r, best_a);
                best_ia = vbslq_u64(m, idxP_A[r], best_ia);
            }
            float64x2_t chg_val = vfmsq_f64(best_a, v_c_chg, v_sf);

            float64x2_t best_b = P_B[s];
            uint64x2_t best_ib = idxP_B[s];
            if (s >= wd) {
                int64_t l = s - kd0;
                float64x2_t qb_l = Q_B[l];
                uint64x2_t m = vcgeq_f64(qb_l, best_b);
                best_b = vbslq_f64(m, qb_l, best_b);
                best_ib = vbslq_u64(m, idxQ_B[l], best_ib);
            }
            float64x2_t dis_val = vfmaq_f64(best_b, v_c_dis, v_sf);

            float64x2_t best = vn[s];
            uint64x2_t best_idx = v_si;
            uint64x2_t m1 = vcgtq_f64(chg_val, best);
            best = vbslq_f64(m1, chg_val, best);
            best_idx = vbslq_u64(m1, best_ia, best_idx);

            uint64x2_t m2 = vcgtq_f64(dis_val, best);
            best = vbslq_f64(m2, dis_val, best);
            best_idx = vbslq_u64(m2, best_ib, best_idx);

            vc[s] = best;
            pr0[s] = (int16_t)vgetq_lane_u64(best_idx, 0);
            pr1[s] = (int16_t)vgetq_lane_u64(best_idx, 1);

            v_sf = vaddq_f64(v_sf, v_one_f);
            v_si = vaddq_u64(v_si, v_one_u);
        }

        float64x2_t *restrict tmp = vn;
        vn = vc;
        vc = tmp;
    }
    return vn;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        return EXIT_USAGE;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    uint64_t cntfrq = read_cntfrq();
    uint64_t total_t0 = read_cntvct();

    int in_fd = open(in_path, O_RDONLY);
    if (in_fd < 0) {
        return EXIT_OPEN_IN;
    }
    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0 || !S_ISREG(st_in.st_mode)) {
        close(in_fd);
        return EXIT_STAT_IN;
    }
    if (st_in.st_size < (off_t)sizeof(InputHeader) || st_in.st_size > (off_t)0x40000000LL) {
        close(in_fd);
        return EXIT_SIZE_MISMATCH;
    }

    /* Copy input into private anonymous memory so external mutation/truncation
       cannot bypass validation or cause SIGBUS. Keep in_fd open until after
       fd-based output aliasing check so the input inode cannot be recycled. */
    size_t in_size = (size_t)st_in.st_size;
    uint8_t *in_ptr = (uint8_t *)mmap(NULL, in_size, PROT_READ | PROT_WRITE,
                                      MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_ptr == MAP_FAILED) {
        close(in_fd);
        return EXIT_MMAP_FAIL;
    }
    size_t rd_off = 0;
    while (rd_off < in_size) {
        ssize_t n = read(in_fd, in_ptr + rd_off, in_size - rd_off);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(in_fd);
            return EXIT_STAT_IN;
        }
        if (n == 0) {
            close(in_fd);
            return EXIT_SIZE_MISMATCH;
        }
        rd_off += (size_t)n;
    }

    const InputHeader *hdr = (const InputHeader *)in_ptr;
    if (memcmp(hdr->magic, "SARB0001", 8) != 0) {
        close(in_fd);
        return EXIT_BAD_MAGIC;
    }
    if (hdr->version != 1 || hdr->flags != 0 || hdr->reserved != 0) {
        close(in_fd);
        return EXIT_BAD_HEADER;
    }
    for (int k = 0; k < 24; ++k) {
        if (hdr->pad[k] != 0) {
            close(in_fd);
            return EXIT_BAD_HEADER;
        }
    }
    uint64_t num_series = hdr->num_series;
    uint64_t T = hdr->T;
    uint64_t num_scenarios = hdr->num_scenarios;
    uint64_t max_S = hdr->max_S;
    uint64_t num_traj = hdr->num_traj_scenarios;
    if (num_series == 0 || num_series > 10000 ||
        T == 0 || T > 100000 ||
        num_scenarios == 0 || num_scenarios > 100000 ||
        max_S < 2 || max_S > 4096 ||
        num_traj > num_scenarios) {
        close(in_fd);
        return EXIT_BAD_HEADER;
    }

    uint64_t prices_count = num_series * T;
    uint64_t expected_in = 64ULL + prices_count * 8ULL + num_scenarios * 64ULL;
    if ((uint64_t)in_size != expected_in) {
        close(in_fd);
        return EXIT_SIZE_MISMATCH;
    }

    const double *prices = (const double *)(in_ptr + 64);
    const ScenarioSpec *specs = (const ScenarioSpec *)(in_ptr + 64 + prices_count * 8ULL);

    const uint64_t *price_bits = (const uint64_t *)prices;
    uint64_t max_abs_p_bits = 0;
    for (uint64_t i = 0; i < prices_count; ++i) {
        uint64_t pb = price_bits[i];
        if (!is_finite_bits(pb)) {
            close(in_fd);
            return EXIT_NONFINITE;
        }
        uint64_t ab = pb & 0x7FFFFFFFFFFFFFFFULL;
        if (ab > max_abs_p_bits) max_abs_p_bits = ab;
    }
    double max_abs_p = 0.0;
    memcpy(&max_abs_p, &max_abs_p_bits, sizeof(max_abs_p));

    uint64_t actual_traj = 0;
    for (uint64_t i = 0; i < num_scenarios; ++i) {
        const ScenarioSpec *sc = &specs[i];
        if (!is_finite_f64(sc->E_max) || !is_finite_f64(sc->P_max) ||
            !is_finite_f64(sc->eta_c) || !is_finite_f64(sc->eta_d) ||
            !is_finite_f64(sc->kappa)) {
            close(in_fd);
            return EXIT_NONFINITE;
        }
        if (sc->price_series_idx >= num_series ||
            sc->S < 2 || sc->S > max_S ||
            sc->s_init >= sc->S || sc->s_term_min >= sc->S ||
            sc->flags > 1 || sc->pad != 0) {
            close(in_fd);
            return EXIT_BAD_SCENARIO;
        }
        if (!(sc->E_max > 0.0) || !(sc->P_max > 0.0) ||
            !(sc->eta_c > 0.0 && sc->eta_c <= 1.0) ||
            !(sc->eta_d > 0.0 && sc->eta_d <= 1.0) ||
            !(sc->kappa >= 0.0)) {
            close(in_fd);
            return EXIT_BAD_SCENARIO;
        }
        if (!is_finite_f64(1000.0 * sc->P_max)) {
            close(in_fd);
            return EXIT_NONFINITE;
        }
        int64_t sm1 = (int64_t)sc->S - 1;
        double delta_e = sc->E_max / (double)sm1;
        double chg_scale = delta_e / sc->eta_c;
        double dis_scale = sc->eta_d * delta_e;
        if (!(delta_e > 0.0) || !is_finite_f64(delta_e) ||
            !(chg_scale > 0.0) || !is_finite_f64(chg_scale) ||
            !(dis_scale > 0.0) || !is_finite_f64(dis_scale)) {
            close(in_fd);
            return EXIT_BAD_SCENARIO;
        }
        double p_kap = max_abs_p + sc->kappa;
        if (!is_finite_f64(p_kap * chg_scale * (double)sm1) ||
            !is_finite_f64(p_kap * dis_scale * (double)sm1)) {
            close(in_fd);
            return EXIT_NONFINITE;
        }
        double raw_c = (sc->eta_c * sc->P_max) / delta_e + 1e-12;
        double raw_d = sc->P_max / dis_scale + 1e-12;
        int64_t kc = 0, kd = 0;
        if (!compute_clamped_step(raw_c, sm1, &kc) ||
            !compute_clamped_step(raw_d, sm1, &kd)) {
            close(in_fd);
            return EXIT_BAD_SCENARIO;
        }
        if (sc->s_term_min > sc->s_init) {
            uint64_t needed = (uint64_t)(sc->s_term_min - sc->s_init);
            if (T * (uint64_t)kc < needed) {
                close(in_fd);
                return EXIT_INFEASIBLE;
            }
        }
        actual_traj += sc->flags;
    }
    if (actual_traj != num_traj) {
        close(in_fd);
        return EXIT_BAD_HEADER;
    }

    uint64_t out_size = 64ULL + num_scenarios * sizeof(ResultRec) + num_traj * T * 24ULL;
    if (out_size > 0x40000000ULL) {
        close(in_fd);
        return EXIT_MMAP_FAIL;
    }
    uint8_t *out_buf = (uint8_t *)mmap(NULL, (size_t)out_size, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        close(in_fd);
        return EXIT_MMAP_FAIL;
    }

    uint64_t stride_vec = max_S * 16ULL;
    uint64_t vec_bytes = 12ULL * stride_vec;
    uint64_t pol_one = ((T * max_S * 2ULL) + 15ULL) & ~15ULL;
    uint64_t scratch_size = vec_bytes + 2ULL * pol_one;
    if (scratch_size > 0x40000000ULL) {
        close(in_fd);
        return EXIT_MMAP_FAIL;
    }
    uint8_t *scratch = (uint8_t *)mmap(NULL, (size_t)scratch_size, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) {
        close(in_fd);
        return EXIT_MMAP_FAIL;
    }

    float64x2_t *V_next = (float64x2_t *)(scratch + 0 * stride_vec);
    float64x2_t *V_cur  = (float64x2_t *)(scratch + 1 * stride_vec);
    float64x2_t *A      = (float64x2_t *)(scratch + 2 * stride_vec);
    float64x2_t *B      = (float64x2_t *)(scratch + 3 * stride_vec);
    float64x2_t *P_A    = (float64x2_t *)(scratch + 4 * stride_vec);
    float64x2_t *Q_A    = (float64x2_t *)(scratch + 5 * stride_vec);
    float64x2_t *P_B    = (float64x2_t *)(scratch + 6 * stride_vec);
    float64x2_t *Q_B    = (float64x2_t *)(scratch + 7 * stride_vec);
    uint64x2_t  *idxP_A = (uint64x2_t  *)(scratch + 8 * stride_vec);
    uint64x2_t  *idxQ_A = (uint64x2_t  *)(scratch + 9 * stride_vec);
    uint64x2_t  *idxP_B = (uint64x2_t  *)(scratch + 10 * stride_vec);
    uint64x2_t  *idxQ_B = (uint64x2_t  *)(scratch + 11 * stride_vec);
    int16_t *policy0 = (int16_t *)(scratch + vec_bytes);
    int16_t *policy1 = (int16_t *)(scratch + vec_bytes + pol_one);

    ResultRec *results = (ResultRec *)(out_buf + 64);
    double *traj_base = (double *)(out_buf + 64 + num_scenarios * sizeof(ResultRec));
    uint64_t traj_written = 0;
    uint64_t paired_batches = 0;

    uint64_t kernel_t0 = read_cntvct();

    uint64_t i = 0;
    while (i < num_scenarios) {
        paired_batches++;
        const ScenarioSpec *sc0 = &specs[i];
        int64_t S = (int64_t)sc0->S;
        int64_t Sm1 = S - 1;
        double delta_e0 = sc0->E_max / (double)Sm1;
        int64_t kc0 = 0, kd0 = 0;
        compute_clamped_step((sc0->eta_c * sc0->P_max) / delta_e0 + 1e-12, Sm1, &kc0);
        compute_clamped_step(sc0->P_max / (sc0->eta_d * delta_e0) + 1e-12, Sm1, &kd0);

        const ScenarioSpec *sc1 = sc0;
        int is_pair = 0;
        if (i + 1 < num_scenarios) {
            const ScenarioSpec *cand = &specs[i + 1];
            if ((int64_t)cand->S == S) {
                double delta_e1 = cand->E_max / (double)Sm1;
                int64_t kc1 = 0, kd1 = 0;
                compute_clamped_step((cand->eta_c * cand->P_max) / delta_e1 + 1e-12, Sm1, &kc1);
                compute_clamped_step(cand->P_max / (cand->eta_d * delta_e1) + 1e-12, Sm1, &kd1);
                if (kc1 == kc0 && kd1 == kd0) {
                    sc1 = cand;
                    is_pair = 1;
                }
            }
        }

        double delta_e1 = sc1->E_max / (double)Sm1;

        double kap_arr[2] = { sc0->kappa, sc1->kappa };
        double neg_cs_arr[2] = { -(delta_e0 / sc0->eta_c), -(delta_e1 / sc1->eta_c) };
        double ds_arr[2] = { sc0->eta_d * delta_e0, sc1->eta_d * delta_e1 };
        float64x2_t v_kappa = vld1q_f64(kap_arr);
        float64x2_t v_neg_cs = vld1q_f64(neg_cs_arr);
        float64x2_t v_ds = vld1q_f64(ds_arr);

        const double *p0 = prices + (uint64_t)sc0->price_series_idx * T;
        const double *p1 = prices + (uint64_t)sc1->price_series_idx * T;

        for (int64_t s = 0; s < S; ++s) {
            double init_v[2] = {
                (s < (int64_t)sc0->s_term_min) ? -1e300 : 0.0,
                (s < (int64_t)sc1->s_term_min) ? -1e300 : 0.0
            };
            V_next[s] = vld1q_f64(init_v);
        }

        const float64x2_t *vn = run_paired_van_herk(
            S, (int64_t)T, kc0, kd0,
            p0, p1, v_kappa, v_neg_cs, v_ds,
            V_next, V_cur, A, B, P_A, Q_A, P_B, Q_B,
            idxP_A, idxQ_A, idxP_B, idxQ_B, policy0, policy1
        );

        int rc0 = rollout_one(i, 0, sc0, prices, T, policy0, vn, results, traj_base, &traj_written);
        if (rc0 != EXIT_OK) {
            close(in_fd);
            return rc0;
        }
        if (is_pair) {
            int rc1 = rollout_one(i + 1, 1, sc1, prices, T, policy1, vn, results, traj_base, &traj_written);
            if (rc1 != EXIT_OK) {
                close(in_fd);
                return rc1;
            }
            i += 2;
        } else {
            i += 1;
        }
    }

    uint64_t kernel_t1 = read_cntvct();
    uint64_t total_t1 = kernel_t1;

    OutputHeader *oh = (OutputHeader *)out_buf;
    memcpy(oh->magic, "SARO0001", 8);
    oh->version = 1;
    oh->flags = 0;
    oh->num_scenarios = (uint32_t)num_scenarios;
    oh->T = (uint32_t)T;
    oh->num_traj_scenarios = (uint32_t)num_traj;
    oh->reserved = 0;
    oh->kernel_ticks = kernel_t1 - kernel_t0;
    oh->cntfrq_hz = cntfrq;
    oh->total_ticks = total_t1 - total_t0;
    oh->paired_batches = paired_batches;

    /* TOCTOU-free output open: open WITHOUT O_TRUNC, fstat(out_fd) fail-closed,
       verify (st_dev, st_ino) != input fd, ONLY THEN ftruncate(out_fd, 0). */
    int out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) {
        close(in_fd);
        return EXIT_OPEN_OUT;
    }
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        close(out_fd);
        close(in_fd);
        return EXIT_OPEN_OUT;
    }
    if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(out_fd);
        close(in_fd);
        return EXIT_ALIAS_IO;
    }
    if (ftruncate(out_fd, 0) != 0) {
        close(out_fd);
        close(in_fd);
        return EXIT_WRITE_FAIL;
    }

    const uint8_t *wp = out_buf;
    size_t rem = (size_t)out_size;
    while (rem > 0) {
        ssize_t n = write(out_fd, wp, rem);
        if (n <= 0) {
            close(out_fd);
            close(in_fd);
            return EXIT_WRITE_FAIL;
        }
        wp += (size_t)n;
        rem -= (size_t)n;
    }
    close(out_fd);
    close(in_fd);
    return EXIT_OK;
}
