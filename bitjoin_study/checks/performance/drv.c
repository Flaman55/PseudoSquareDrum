/* drv.c - reviewer's driver (check_perf).  Uses the bench2 headers unchanged.
 *  (1) re-times a few stock bench2 kernels with a per-repetition core-clock calibration;
 *  (2) "row-set copies" experiment: the k3_256 kernel with the bit rows replicated m times at
 *      different addresses, u number i using copy (i mod m).  The instruction stream of the visit
 *      loop is identical for every m; only the number of distinct cache lines the row loads fall on
 *      grows (m x 892 lines for k = 14).  This emulates an L1d that is m times smaller relative to
 *      the row set (Zen 3: 32 KB, or a 16 KB share with an SMT sibling, against 48 KB here).
 * usage: taskset -c 1 ./drv w [w ...]    env: REPS (7), GROUP (bit0 stock, bit1 copies; default 3), MS="1 2 3 4 6 8"
 */
#include "../bench2/k3.h"

typedef void (*kfn)(uint64_t, kres_t *);
static uint16_t *g_uoc;                 /* per u: 16 x uint16, unit = 8 bytes */
static int g_m = 1;
static double tsc_ghz;

static void fill_uoc(int m)
{
    for (size_t i = 0; i < NU; i++) {
        const unsigned c = (unsigned)(i % (size_t)m);
        for (int j = 0; j < NR; j++)
            g_uoc[16 * i + j] = (uint16_t)(4u * (c * (unsigned)ROWBASE[NR] + (unsigned)ROWBASE[j] + ru[j][i]));
    }
    g_m = m;
}

AINL void k3_copies(const int k, const int sink, const uint64_t Wk, kres_t *o)
{
    const size_t SET = (size_t)ROWBASE[NR] * 32;
    const int m = g_m;
    uint8_t *rows = g_rows;
    const uint16_t *uoff = g_uoc;
    size_t ulo = NU, uhi = NU;
    uint64_t visits = 0, btsc = 0, atsc = 0;
    __m256i sinkv = _mm256_setzero_si256();
    for (size_t c0 = 0; c0 < NV; c0 += 256) {
        const uint64_t t0 = __rdtsc();
        build_cell(256, k, 3, c0, rows);
        btsc += __rdtsc() - t0;
        for (int c = 1; c < m; c++) memcpy(rows + (size_t)c * SET, rows, (size_t)ROWBASE[k] * 32);
        const uint64_t a = TT - vkey[c0 + 255], b = TT + Wk - vkey[c0];
        while (ulo > 0 && ukey[ulo - 1] >= a) ulo--;
        while (uhi > 0 && ukey[uhi - 1] >= b) uhi--;
        visits += uhi - ulo;
        const uint64_t t1 = __rdtsc();
        for (size_t i = ulo; i < uhi; i++) {
            size_t of[16];
            fetch_offs(uoff + 16 * i, k, 0, of);
            __m256i acc = _mm256_load_si256((const __m256i *)(rows + 8 * of[0]));
            for (int j = 1; j < k; j++)
                acc = _mm256_and_si256(acc, _mm256_load_si256((const __m256i *)(rows + 8 * of[j])));
            if (sink) { sinkv = _mm256_or_si256(sinkv, acc); continue; }
            if (__builtin_expect(!_mm256_testz_si256(acc, acc), 0)) {
                uint64_t wd[4] __attribute__((aligned(32)));
                _mm256_store_si256((__m256i *)wd, acc);
                surv_words(wd, 4, (uint32_t)i, (uint32_t)c0, k, Wk, o);
            }
        }
        atsc += __rdtsc() - t1;
    }
    o->visits = visits; o->btsc = btsc; o->atsc = atsc;
    o->sink = (uint64_t)_mm256_extract_epi64(sinkv, 0) ^ (uint64_t)_mm256_extract_epi64(sinkv, 3);
}

#define K3B(NAME, NB, K, KZ, PF, I32, QM, BLD)                                                    \
    NOINL void NAME(uint64_t Wk, kres_t *o) { k3_big(NB, K, KZ, PF, I32, QM, 0, BLD, Wk, o); }    \
    NOINL void NAME##_s(uint64_t Wk, kres_t *o) { k3_big(NB, K, KZ, PF, I32, QM, 1, BLD, Wk, o); }
#define K3S(NAME, NB, K, KZ, I32, QM, WP, BLD)                                                    \
    NOINL void NAME(uint64_t Wk, kres_t *o) { k3_small(NB, K, KZ, I32, QM, WP, 0, BLD, Wk, o); }  \
    NOINL void NAME##_s(uint64_t Wk, kres_t *o) { k3_small(NB, K, KZ, I32, QM, WP, 1, BLD, Wk, o); }
K3B(k3_256_14, 256, 14, 0, 0, 0, 0, 3)  K3B(k3_256_12, 256, 12, 0, 0, 0, 0, 3)
K3B(k3_512_14, 512, 14, 0, 0, 0, 0, 2)  K3B(k3_1024_14, 1024, 14, 0, 0, 0, 0, 2)
K3S(k3_128_12, 128, 12, 0, 0, 0, 0, 3)  K3S(k3_128_14, 128, 14, 0, 0, 0, 0, 3)
K3S(k3_64_12, 64, 12, 0, 0, 0, 0, 3)    K3S(k3_64_14, 64, 14, 0, 0, 0, 0, 3)
NOINL void k3c_14(uint64_t Wk, kres_t *o) { k3_copies(14, 0, Wk, o); }
NOINL void k3c_14_s(uint64_t Wk, kres_t *o) { k3_copies(14, 1, Wk, o); }
NOINL void k3c_12(uint64_t Wk, kres_t *o) { k3_copies(12, 0, Wk, o); }
NOINL void k3c_12_s(uint64_t Wk, kres_t *o) { k3_copies(12, 1, Wk, o); }

NOINL double ghz_quick(void)
{
    const uint64_t N = 1u << 23;
    double best = 1e30;
    for (int rep = 0; rep < 3; rep++) {
        uint64_t x = 0x1234567 + (uint64_t)rep, c = 0x9E3779B97F4A7C15ull;
        double t0 = now_ns();
        for (uint64_t n = 0; n < N; n += 4) {
            __asm__ volatile("imulq %1, %0\n\timulq %1, %0\n\timulq %1, %0\n\timulq %1, %0" : "+r"(x) : "r"(c));
        }
        double t = now_ns() - t0;
        if (t < best) best = t;
    }
    return 3.0 * (double)N / best;
}
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

typedef struct { double cyc_min, cyc_med, ghz; kres_t o; } st_t;
static st_t timeit(kfn fn, uint64_t Wk, int reps)
{
    st_t s; double c[64];
    memset(&s, 0, sizeof s); s.cyc_min = 1e30;
    double g0 = ghz_quick();
    for (int r = 0; r < reps; r++) {
        kres_t o; memset(&o, 0, sizeof o);
        double t0 = now_ns(); fn(Wk, &o); double t1 = now_ns();
        double g1 = ghz_quick(), g = g0 > g1 ? g0 : g1;
        c[r] = (t1 - t0) * g;
        if (c[r] < s.cyc_min) { s.cyc_min = c[r]; s.ghz = g; s.o = o; }
        g0 = g1;
    }
    qsort(c, (size_t)reps, sizeof(double), cmp_d);
    s.cyc_med = c[reps / 2];
    return s;
}

static uint64_t count_pairs(uint64_t Wk)
{
    uint64_t pairs = 0; size_t lo = NV, hi = NV;
    for (size_t i = 0; i < NU; i++) {
        uint64_t a = TT - ukey[i], b = a + Wk;
        while (lo > 0 && vkey[lo - 1] >= a) lo--;
        while (hi > 0 && vkey[hi - 1] >= b) hi--;
        pairs += hi - lo;
    }
    return pairs;
}

static void line(const char *name, kfn fn, kfn fn_s, int nB, int k, int m, int w, uint64_t Wk, double np, int reps)
{
    st_t f = timeit(fn, Wk, reps), s = timeit(fn_s, Wk, reps < 5 ? reps : 5);
    const double tc = f.ghz / tsc_ghz, tcs = s.ghz / tsc_ghz;      /* core cycles per TSC tick */
    const double vis = (double)f.o.visits;
    const double bld = (double)f.o.btsc * tc;
    const long rowsk = ROWBASE[k];
    printf("%-11s w=%-5d nB=%-4d k=%-2d m=%d | cyc/pair %.4f (med %.4f) | bld/entry-ring %.2f | visits/cell %.0f | cyc/visit: total-build %.2f loop %.2f AND-only(sink) %.2f | row lines %ld (%.0f KB) | k-surv %llu k14-surv %llu h %016llx\n",
           name, w, nB, k, m, f.cyc_min / np, f.cyc_med / np, bld / (double)NV / k, vis / ((double)NV / nB),
           (f.cyc_min - bld) / vis, (double)f.o.atsc * tc / vis, (double)s.o.atsc * tcs / (double)s.o.visits,
           (long)((double)m * rowsk * (nB / 8) / 64.0 + 0.999),
           (double)m * rowsk * (nB / 8) / 1024.0,
           (unsigned long long)f.o.cntk, (unsigned long long)f.o.cnt14, (unsigned long long)f.o.hash14);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 7;
    int group = getenv("GROUP") ? atoi(getenv("GROUP")) : 3;
    const char *ms = getenv("MS") ? getenv("MS") : "1 2 3 4 6 8";
    gen_data(20261116ull); build_init(); k3_init();
    g_uoc = xalloc(32ull * (NU + 64));
    tsc_ghz = calib_tsc_ghz();
    printf("# drv: core %.3f GHz (imul chain) TSC %.3f GHz n_u=%u n_v=%u reps=%d\n", ghz_quick(), tsc_ghz, NU, NV, reps);
    for (int a = 1; a < argc; a++) {
        const int w = atoi(argv[a]);
        const uint64_t Wk = (uint64_t)w * (KK / NV);
        const double np = (double)count_pairs(Wk);
        printf("# w=%d pairs=%.0f (%.1f per u)\n", w, np, np / NU);
        if (group & 4) {       /* K0 scalar, u stride 4 */
            double best = 1e30; res_t r0; uint64_t np0 = 0;
            for (int r = 0; r < 3; r++) {
                double g0 = ghz_quick(), t0 = now_ns(); k0_run(Wk, 4, &r0, &np0); double t1 = now_ns(), g1 = ghz_quick();
                double c = (t1 - t0) * (g0 > g1 ? g0 : g1) / (double)np0;
                if (c < best) best = c;
            }
            printf("K0_scalar   w=%-5d (u stride 4) cyc/pair %.4f  8-ring survivors %llu\n", w, best, (unsigned long long)r0.cnt);
        }
        if (group & 1) {
            line("k3_256_14", k3_256_14, k3_256_14_s, 256, 14, 1, w, Wk, np, reps);
            line("k3_256_12", k3_256_12, k3_256_12_s, 256, 12, 1, w, Wk, np, reps);
            line("k3_128_14", k3_128_14, k3_128_14_s, 128, 14, 1, w, Wk, np, reps);
            line("k3_128_12", k3_128_12, k3_128_12_s, 128, 12, 1, w, Wk, np, reps);
            line("k3_64_14", k3_64_14, k3_64_14_s, 64, 14, 1, w, Wk, np, reps);
            line("k3_64_12", k3_64_12, k3_64_12_s, 64, 12, 1, w, Wk, np, reps);
            line("k3_512_14", k3_512_14, k3_512_14_s, 512, 14, 1, w, Wk, np, reps);
            line("k3_1024_14", k3_1024_14, k3_1024_14_s, 1024, 14, 1, w, Wk, np, reps);
        }
        if (group & 2) {
            const char *p = ms;
            while (*p) {
                int m = (int)strtol(p, (char **)&p, 10);
                if (m < 1 || m > 8) break;
                fill_uoc(m);
                line("copies14", k3c_14, k3c_14_s, 256, 14, m, w, Wk, np, reps);
                line("copies12", k3c_12, k3c_12_s, 256, 12, m, w, Wk, np, reps);
                while (*p == ' ') p++;
            }
        }
    }
    return 0;
}
