/*
 * Matched Scalar-C baseline for Grid-Scale Battery Storage Arbitrage DP.
 * Compiled with: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize
 *
 * Implements the exact same SARB0001/SARO0001 binary protocol, private input
 * snapshot, TOCTOU-free fd aliasing guard (open without O_TRUNC -> fstat ->
 * compare -> ftruncate), validation guards, exit codes (0..13), unified 1 GiB
 * scratch budget, CNTVCT_EL0/CNTFRQ_EL0 timer boundaries (with portable
 * #if defined(__aarch64__) guard), and separable Van Herk O(T*S) Bellman
 * backward-induction DP as `dist/storagearb_arm64`.
 */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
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
#if defined(__aarch64__)
    uint64_t f;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t t;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(t) :: "memory");
    return t;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline int is_finite_bits(uint64_t bits) {
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return is_finite_bits(bits);
}

/* Overflow-safe step-limit computation: clamps >= (S-1) BEFORE (int64_t)floor(). */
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

    /* Strict finiteness guard on all prices + track max(|p_t|) */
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

    /* Validate all scenarios */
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

    /* Unified 1 GiB scratch acceptance budget matching paired NEON-C / ARM64 */
    uint64_t paired_stride = max_S * 16ULL;
    uint64_t paired_pol_one = ((T * max_S * 2ULL) + 15ULL) & ~15ULL;
    uint64_t scratch_budget = 12ULL * paired_stride + 2ULL * paired_pol_one;
    if (scratch_budget > 0x40000000ULL) {
        close(in_fd);
        return EXIT_MMAP_FAIL;
    }

    /* Scalar scratch allocation */
    uint64_t vec_bytes = 8ULL * max_S * sizeof(double) + 4ULL * max_S * sizeof(int64_t);
    uint64_t pol_bytes = T * max_S * sizeof(int16_t);
    uint64_t scratch_size = vec_bytes + pol_bytes + 64ULL;
    uint8_t *scratch = (uint8_t *)mmap(NULL, (size_t)scratch_size, PROT_READ | PROT_WRITE,
                                       MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) {
        close(in_fd);
        return EXIT_MMAP_FAIL;
    }

    double *V_next = (double *)scratch;
    double *V_cur = V_next + max_S;
    double *A = V_cur + max_S;
    double *B = A + max_S;
    double *P_A = B + max_S;
    double *Q_A = P_A + max_S;
    double *P_B = Q_A + max_S;
    double *Q_B = P_B + max_S;
    int64_t *idxP_A = (int64_t *)(Q_B + max_S);
    int64_t *idxQ_A = idxP_A + max_S;
    int64_t *idxP_B = idxQ_A + max_S;
    int64_t *idxQ_B = idxP_B + max_S;
    int16_t *policy = (int16_t *)(idxQ_B + max_S);

    ResultRec *results = (ResultRec *)(out_buf + 64);
    double *traj_base = (double *)(out_buf + 64 + num_scenarios * sizeof(ResultRec));
    uint64_t traj_written = 0;

    uint64_t kernel_t0 = read_cntvct();

    for (uint64_t i = 0; i < num_scenarios; ++i) {
        const ScenarioSpec *sc = &specs[i];
        int64_t S = (int64_t)sc->S;
        int64_t Sm1 = S - 1;
        double delta_e = sc->E_max / (double)Sm1;
        double chg_scale = delta_e / sc->eta_c;
        double dis_scale = sc->eta_d * delta_e;
        int64_t kc = 0, kd = 0;
        compute_clamped_step((sc->eta_c * sc->P_max) / delta_e + 1e-12, Sm1, &kc);
        compute_clamped_step(sc->P_max / dis_scale + 1e-12, Sm1, &kd);
        int64_t wc = kc + 1;
        int64_t wd = kd + 1;
        int64_t Lc = (Sm1 / wc) * wc;
        int64_t rem_c_init = Sm1 - Lc;
        int64_t rem_d_init = Sm1 % wd;
        double neg_chg_scale = -chg_scale;
        double kappa = sc->kappa;
        const double *p = prices + (uint64_t)sc->price_series_idx * T;

        double *vn = V_next;
        double *vc = V_cur;
        for (int64_t s = 0; s < S; ++s) {
            vn[s] = (s < (int64_t)sc->s_term_min) ? -1e300 : 0.0;
        }

        for (int64_t t = (int64_t)T - 1; t >= 0; --t) {
            double pt = p[t];
            double c_chg = (pt + kappa) * neg_chg_scale;
            double c_dis = (pt - kappa) * dis_scale;

            /* Pass 1: Forward A, B, P_A, P_B */
            int64_t cnt_c = 0, cnt_d = 0;
            double cur_pa = 0.0, cur_pb = 0.0;
            int64_t cur_ipa = 0, cur_ipb = 0;
            for (int64_t s = 0; s < S; ++s) {
                double sf = (double)s;
                double a_s = fma(c_chg, sf, vn[s]);
                double b_s = fma(-c_dis, sf, vn[s]);
                A[s] = a_s;
                B[s] = b_s;
                if (cnt_c == 0) {
                    cur_pa = a_s;
                    cur_ipa = s;
                } else if (a_s > cur_pa) {
                    cur_pa = a_s;
                    cur_ipa = s;
                }
                P_A[s] = cur_pa;
                idxP_A[s] = cur_ipa;

                if (cnt_d == 0) {
                    cur_pb = b_s;
                    cur_ipb = s;
                } else if (b_s > cur_pb) {
                    cur_pb = b_s;
                    cur_ipb = s;
                }
                P_B[s] = cur_pb;
                idxP_B[s] = cur_ipb;

                cnt_c++;
                if (cnt_c == wc) cnt_c = 0;
                cnt_d++;
                if (cnt_d == wd) cnt_d = 0;
            }

            /* Pass 2: Backward Q_A, Q_B */
            double cur_qa = A[Sm1], cur_qb = B[Sm1];
            int64_t cur_iqa = Sm1, cur_iqb = Sm1;
            Q_A[Sm1] = cur_qa;
            idxQ_A[Sm1] = cur_iqa;
            Q_B[Sm1] = cur_qb;
            idxQ_B[Sm1] = cur_iqb;
            int64_t rem_c = rem_c_init;
            int64_t rem_d = rem_d_init;
            for (int64_t s = Sm1 - 1; s >= 0; --s) {
                double a_s = A[s];
                double b_s = B[s];
                if (rem_c == 0) {
                    rem_c = wc - 1;
                    cur_qa = a_s;
                    cur_iqa = s;
                } else {
                    rem_c--;
                    if (a_s >= cur_qa) {
                        cur_qa = a_s;
                        cur_iqa = s;
                    }
                }
                Q_A[s] = cur_qa;
                idxQ_A[s] = cur_iqa;

                if (rem_d == 0) {
                    rem_d = wd - 1;
                    cur_qb = b_s;
                    cur_iqb = s;
                } else {
                    rem_d--;
                    if (b_s >= cur_qb) {
                        cur_qb = b_s;
                        cur_iqb = s;
                    }
                }
                Q_B[s] = cur_qb;
                idxQ_B[s] = cur_iqb;
            }

            /* Pass 3: Combine */
            int16_t *pol_row = policy + (uint64_t)t * (uint64_t)S;
            for (int64_t s = 0; s < S; ++s) {
                double sf = (double)s;
                double best_a = Q_A[s];
                int64_t best_ia = idxQ_A[s];
                if (s < Lc) {
                    int64_t r = s + kc;
                    if (r > Sm1) r = Sm1;
                    if (P_A[r] > best_a) {
                        best_a = P_A[r];
                        best_ia = idxP_A[r];
                    }
                }
                double chg_val = fma(-c_chg, sf, best_a);

                double best_b = P_B[s];
                int64_t best_ib = idxP_B[s];
                if (s >= wd) {
                    int64_t l = s - kd;
                    if (Q_B[l] >= best_b) {
                        best_b = Q_B[l];
                        best_ib = idxQ_B[l];
                    }
                }
                double dis_val = fma(c_dis, sf, best_b);

                double best = vn[s];
                int64_t best_idx = s;
                if (chg_val > best) {
                    best = chg_val;
                    best_idx = best_ia;
                }
                if (dis_val > best) {
                    best = dis_val;
                    best_idx = best_ib;
                }
                vc[s] = best;
                pol_row[s] = (int16_t)best_idx;
            }

            double *tmp = vn;
            vn = vc;
            vc = tmp;
        }

        /* Forward rollout */
        double v0_opt = vn[sc->s_init];
        int64_t s = (int64_t)sc->s_init;
        double gross_arb = 0.0, deg_cost = 0.0, total_chg = 0.0, total_dis = 0.0;
        double neg_chg = 0.0, neg_rev = 0.0;
        double *traj_ptr = NULL;
        if (sc->flags & 1U) {
            traj_ptr = traj_base + traj_written * T * 3ULL;
            traj_written++;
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
        ResultRec *rr = &results[i];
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
            close(in_fd);
            return EXIT_NONFINITE;
        }
        if (s < (int64_t)sc->s_term_min || v0_opt <= -1e200) {
            close(in_fd);
            return EXIT_INFEASIBLE;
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
    oh->paired_batches = num_scenarios;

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
