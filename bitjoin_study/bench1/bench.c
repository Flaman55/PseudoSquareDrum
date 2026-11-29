/*
 * bench.c -- micro-benchmark: cost per (u,v) pair of the scalar drum join (K0)
 * versus bit-parallel alternatives (K1 "rows", K2 "SoA shuffle") on synthetic
 * data, in the short-window geometry (about 115 v per u).
 *
 * Build (no AVX-512, tuned for Zen 3):
 *   gcc -O3 -mavx2 -mbmi -mbmi2 -mpopcnt -mlzcnt -mtune=znver3 -o bench bench.c
 * Run:
 *   taskset -c 1 ./bench [reps (default 7)] [mode: 0 = everything, 1 = skip B=256/1024, 2 = scalar only]
 * Compile-time knobs (tests only): -DLOGNV= -DLOGNU= -DWINDOW=..ull -DFORCE_SLOW -DK1_BUILDER=build_fast
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <sys/mman.h>
#include <immintrin.h>
#include <x86intrin.h>

#define ALWAYS_INLINE static inline __attribute__((always_inline))
#define NOINLINE static __attribute__((noinline))
#define LIKELY(x) __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)

#define NRING 14
static const int Q[NRING] = {97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163};

#ifndef LOGNV
#define LOGNV 21
#endif
#ifndef LOGNU
#define LOGNU 22
#endif
#define NV (1L << LOGNV)
#define NU (1L << LOGNU)
#define KK (1ull << 62)                 /* keys uniform in [0, K) ; T = K          */
#ifndef WINDOW
#define WINDOW 115ull                   /* mean number of v per u window            */
#endif
#define WK (WINDOW << (62 - LOGNV))     /* Wk = WINDOW * K / NV                     */

typedef uint64_t __attribute__((may_alias)) u64a;
typedef uint32_t __attribute__((may_alias)) u32a;
typedef uint16_t __attribute__((may_alias)) u16a;

/* the user's entry: key + CRT-joined 16-bit residues (97*101, 103*107) + 4 bytes (109,113,127,131) */
typedef struct {
    uint64_t key;
    uint16_t r12, r34;
    union { uint8_t rb[4]; uint32_t r58; };
} ent16;

typedef struct { uint64_t cnt, hash, pairs, tb, tj, aux; } res_t;
typedef void (*kern_fn)(res_t *);

/* ------------------------------------------------------------------ globals */
static uint64_t *vkey, *ukey;            /* sorted keys; vkey has sentinels on both sides  */
static uint8_t *rvs[NRING], *rus[NRING]; /* SoA residues, one byte per entry per ring      */
static ent16 *V0, *U0;                   /* AoS entries for K0                              */
static uint8_t QR2[NRING][512];          /* QR2[j][x] = [x mod q_j is a nonzero square], x<2q */
static uint8_t T12[2 * 97 * 101] __attribute__((aligned(64)));
static uint8_t T34[2 * 103 * 107] __attribute__((aligned(64)));
static uint16_t T12w[2 * 97 * 101] __attribute__((aligned(64)));  /* same content, 2 bytes/entry */
static uint16_t T34w[2 * 103 * 107] __attribute__((aligned(64))); /* (L1-overflow emulation)     */
static uint8_t MTA[64] __attribute__((aligned(64)));              /* 32x00, 32xFF : bytes >= x   */
static uint8_t MTB[64] __attribute__((aligned(64)));              /* 32xFF, 32x00 : bytes <  y   */

/* ------------------------------------------------------------------ utils */
static uint64_t rng_s = 0x1234567887654321ull;
static inline uint64_t rnd(void)
{
    uint64_t z = (rng_s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static inline double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1e9 * (double)ts.tv_sec + (double)ts.tv_nsec;
}
static void *xalloc(size_t n)
{
    void *p = NULL;
    n = (n + 4095) & ~(size_t)4095;
    if (posix_memalign(&p, (size_t)1 << 21, n + ((size_t)1 << 21))) { perror("alloc"); exit(1); }
    madvise(p, n + ((size_t)1 << 21), MADV_HUGEPAGE);
    memset(p, 0, n + ((size_t)1 << 21));
    return p;
}
/* dependent chain of 64-bit imul: 3 cycles each on Zen 3 and on recent Intel cores */
NOINLINE uint64_t imul_chain(uint64_t n, uint64_t m)
{
    uint64_t x = 1;
    __asm__ volatile("1:\n\timul %[m], %[x]\n\tdec %[n]\n\tjnz 1b\n"
                     : [x] "+r"(x), [n] "+r"(n) : [m] "r"(m) : "cc");
    return x;
}
static volatile uint64_t sink;
static double calib_ghz(void)
{
    const uint64_t n = 1ull << 22;
    double best = 1e30;
    for (int i = 0; i < 3; i++) {
        double t0 = now_ns();
        sink = imul_chain(n, 0xD1342543DE82EF95ull);
        double t1 = now_ns();
        if (t1 - t0 < best) best = t1 - t0;
    }
    return 3.0 * (double)n / best; /* cycles per ns = GHz */
}
static double tsc_per_ns;
static void calib_tsc(void)
{
    double t0 = now_ns(); uint64_t c0 = __rdtsc();
    while (now_ns() - t0 < 5e7) { }
    double t1 = now_ns(); uint64_t c1 = __rdtsc();
    tsc_per_ns = (double)(c1 - c0) / (t1 - t0);
}
static inline uint64_t mixh(uint64_t iu, uint64_t iv)
{
    uint64_t x = (iu << 32) | iv;
    x *= 0x9E3779B97F4A7C15ull; x ^= x >> 29;
    x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32;
    return x;
}
static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/* ------------------------------------------------------------------ tables + data */
static void init_tables(void)
{
    for (int j = 0; j < NRING; j++) {
        int q = Q[j];
        uint8_t sq[256] = {0};
        for (int x = 1; x < q; x++) sq[(x * x) % q] = 1;
        for (int x = 0; x < 512; x++) QR2[j][x] = (x < 2 * q) ? sq[x % q] : 0;
    }
    for (int x = 0; x < 2 * 97 * 101; x++) T12w[x] = T12[x] = QR2[0][x % 97] & QR2[1][x % 101];
    for (int x = 0; x < 2 * 103 * 107; x++) T34w[x] = T34[x] = QR2[2][x % 103] & QR2[3][x % 107];
    memset(MTA, 0, 64); memset(MTA + 32, 0xFF, 32);
    memset(MTB, 0, 64); memset(MTB, 0xFF, 32);
}
static void gen_data(void)
{
    vkey = (uint64_t *)xalloc((NV + 16) * 8) + 8;
    ukey = (uint64_t *)xalloc(NU * 8);
    for (long i = 0; i < NV; i++) vkey[i] = rnd() >> 2;
    for (long i = 0; i < NU; i++) ukey[i] = rnd() >> 2;
    qsort(vkey, NV, 8, cmp_u64);
    qsort(ukey, NU, 8, cmp_u64);
    for (int i = 1; i <= 8; i++) { vkey[-i] = 0; vkey[NV + i - 1] = ~0ull; }
    for (int j = 0; j < NRING; j++) {
        rvs[j] = (uint8_t *)xalloc(NV + 1024) + 512;
        rus[j] = (uint8_t *)xalloc(NU + 64);
        for (long i = 0; i < NV; i++) rvs[j][i] = (uint8_t)(rnd() % (uint64_t)Q[j]);
        for (long i = 0; i < NU; i++) rus[j][i] = (uint8_t)(rnd() % (uint64_t)Q[j]);
    }
    static uint16_t crt12[97][101], crt34[103][107];
    for (int x = 0; x < 97 * 101; x++) crt12[x % 97][x % 101] = (uint16_t)x;
    for (int x = 0; x < 103 * 107; x++) crt34[x % 103][x % 107] = (uint16_t)x;
    V0 = (ent16 *)xalloc((NV + 16) * sizeof(ent16)) + 8;
    U0 = (ent16 *)xalloc((NU + 16) * sizeof(ent16));
    for (long i = 0; i < NV; i++) {
        V0[i].key = vkey[i];
        V0[i].r12 = crt12[rvs[0][i]][rvs[1][i]];
        V0[i].r34 = crt34[rvs[2][i]][rvs[3][i]];
        for (int t = 0; t < 4; t++) V0[i].rb[t] = rvs[4 + t][i];
    }
    for (int i = 1; i <= 8; i++) { V0[-i].key = 0; V0[NV + i - 1].key = ~0ull; }
    for (long i = 0; i < NU; i++) {
        U0[i].key = ukey[i];
        U0[i].r12 = crt12[rus[0][i]][rus[1][i]];
        U0[i].r34 = crt34[rus[2][i]][rus[3][i]];
        for (int t = 0; t < 4; t++) U0[i].rb[t] = rus[4 + t][i];
    }
}

/* ------------------------------------------------------------------ scalar reference */
/* independent of the CRT-joined tables: plain residues, rings 1..14, early exit.
 * records count and hash of survivors after 4, 8, 12 and 14 rings.                 */
static uint64_t REFCNT[NRING + 1], REFHASH[NRING + 1], REFPAIRS;
static long REFMAXWIN;
static void ref_scalar(void)
{
    int64_t lo = NV, hi = NV;
    memset(REFCNT, 0, sizeof REFCNT); memset(REFHASH, 0, sizeof REFHASH);
    REFPAIRS = 0; REFMAXWIN = 0;
    for (int64_t iu = 0; iu < NU; iu++) {
        uint64_t lob = KK - ukey[iu], hib = lob + WK;
        while (vkey[hi - 1] >= hib) hi--;
        while (vkey[lo - 1] >= lob) lo--;
        REFPAIRS += (uint64_t)(hi - lo);
        if (hi - lo > REFMAXWIN) REFMAXWIN = hi - lo;
        for (int64_t i = lo; i < hi; i++) {
            int j = 0;
            while (j < NRING && QR2[j][rus[j][iu] + rvs[j][i]]) {
                j++;
                if (j >= 4) { REFCNT[j]++; REFHASH[j] += mixh(iu, i); }
            }
        }
    }
}

/* ------------------------------------------------------------------ K0: scalar baseline */
/* The loop is dominated by branch mispredictions and its speed moves by several percent with
 * the placement of the code, so the same source is instantiated at four alignments (function
 * aligned to 64 bytes, then 0/16/32/48 bytes of padding executed once).  K0w is the same code
 * with 2-byte entries in the two big tables (83 KB instead of 41.6 KB), so that they overflow
 * this machine's 48 KB L1d the way 41.6 KB overflows a 32 KB L1d.                            */
#define DEF_K0(NAME, SKIP, TBL12, TBL34, TTYPE) \
NOINLINE __attribute__((aligned(64))) void NAME(res_t *R) \
{ \
    __asm__ volatile(".skip " #SKIP ", 0x90"); \
    uint64_t cnt = 0, hash = 0, pairs = 0; \
    int64_t lo = NV, hi = NV; \
    const ent16 *V = V0; \
    for (int64_t iu = 0; iu < NU; iu++) { \
        const ent16 *ue = &U0[iu]; \
        const uint64_t lob = KK - ue->key, hib = lob + WK; \
        while (V[hi - 1].key >= hib) hi--; \
        while (V[lo - 1].key >= lob) lo--; \
        const TTYPE *t12 = TBL12 + ue->r12, *t34 = TBL34 + ue->r34; \
        const uint8_t *t5 = QR2[4] + ue->rb[0], *t6 = QR2[5] + ue->rb[1]; \
        const uint8_t *t7 = QR2[6] + ue->rb[2], *t8 = QR2[7] + ue->rb[3]; \
        for (int64_t i = lo; i < hi; i++) { \
            const ent16 *ve = &V[i]; \
            if (t12[ve->r12] & t34[ve->r34]) { \
                if (t5[ve->rb[0]] && t6[ve->rb[1]] && t7[ve->rb[2]] && t8[ve->rb[3]]) { \
                    cnt++; hash += mixh((uint64_t)iu, (uint64_t)i); \
                } \
            } \
        } \
        pairs += (uint64_t)(hi - lo); \
    } \
    R->cnt = cnt; R->hash = hash; R->pairs = pairs; \
}
DEF_K0(k0_a0, 0, T12, T34, uint8_t) DEF_K0(k0_a16, 16, T12, T34, uint8_t)
DEF_K0(k0_a32, 32, T12, T34, uint8_t) DEF_K0(k0_a48, 48, T12, T34, uint8_t)
DEF_K0(k0w_a0, 0, T12w, T34w, uint16_t) DEF_K0(k0w_a16, 16, T12w, T34w, uint16_t)
DEF_K0(k0w_a32, 32, T12w, T34w, uint16_t) DEF_K0(k0w_a48, 48, T12w, T34w, uint16_t)
/* rings 5..8 from the packed bytes; the byte sums cannot carry except out of the top byte */
ALWAYS_INLINE int fin58(int64_t u, int64_t iv)
{
    const uint64_t s = (uint64_t)U0[u].r58 + (uint64_t)V0[iv].r58;
    return QR2[4][s & 255] & QR2[5][(s >> 8) & 255] & QR2[6][(s >> 16) & 255] & QR2[7][s >> 24];
}
ALWAYS_INLINE int fin_generic(int64_t u, int64_t iv, int kfrom)
{
    int ok = 1;
    for (int j = kfrom; j < 8; j++) ok &= QR2[j][rus[j][u] + rvs[j][iv]];
    return ok;
}
/* K0b: same tables, but rings 1-4 are filtered without a branch (candidates appended to a
 * buffer with a conditional increment) and rings 5-8 are tested in batches.               */
#define K0B_CAP 2048
NOINLINE uint64_t k0b_flush(const uint64_t *buf, size_t n, uint64_t *hash)
{
    uint64_t cnt = 0, h = 0;
    for (size_t c = 0; c < n; c++) {
        const uint64_t e = buf[c];
        const int64_t iu = (int64_t)(e >> 32), iv = (int64_t)(uint32_t)e;
        if (fin58(iu, iv)) { cnt++; h += mixh((uint64_t)iu, (uint64_t)iv); }
    }
    *hash += h;
    return cnt;
}
NOINLINE void k0b_scalar(res_t *R)
{
    static uint64_t buf[K0B_CAP + 4096];
    uint64_t cnt = 0, hash = 0, pairs = 0;
    size_t n = 0;
    int64_t lo = NV, hi = NV;
    const ent16 *V = V0;
    for (int64_t iu = 0; iu < NU; iu++) {
        const ent16 *ue = &U0[iu];
        const uint64_t lob = KK - ue->key, hib = lob + WK;
        while (V[hi - 1].key >= hib) hi--;
        while (V[lo - 1].key >= lob) lo--;
        const uint8_t *t12 = T12 + ue->r12, *t34 = T34 + ue->r34;
        const uint64_t tag = (uint64_t)iu << 32;
        if (UNLIKELY(hi - lo > 4096)) { fprintf(stderr, "window too long for K0b\n"); exit(1); }
        for (int64_t i = lo; i < hi; i++) {
            buf[n] = tag | (uint64_t)i;
            n += (size_t)(t12[V[i].r12] & t34[V[i].r34]);
        }
        if (n >= K0B_CAP) { cnt += k0b_flush(buf, n, &hash); n = 0; }
        pairs += (uint64_t)(hi - lo);
    }
    cnt += k0b_flush(buf, n, &hash);
    R->cnt = cnt; R->hash = hash; R->pairs = pairs;
}

/* ------------------------------------------------------------------ window pointers */
/* branch-free two-step pointer update (the v window slides down as u ascends);
 * the rare third step is a (well predicted) loop.                                 */
#define PTR_DOWN(p, bnd) do { \
        p -= (int64_t)(vk[p - 1] >= (bnd)) + (int64_t)(vk[p - 2] >= (bnd)); \
        while (UNLIKELY(vk[p - 1] >= (bnd))) p--; \
    } while (0)

NOINLINE void ptr_branchless(res_t *R)
{
    const uint64_t *const vk = vkey;
    int64_t lo = NV, hi = NV; uint64_t pairs = 0, acc = 0;
    for (int64_t u = 0; u < NU; u++) {
        const uint64_t lob = KK - ukey[u], hib = lob + WK;
        PTR_DOWN(lo, lob); PTR_DOWN(hi, hib);
        pairs += (uint64_t)(hi - lo); acc += (uint64_t)lo;
    }
    R->pairs = pairs; R->aux = acc;
}
NOINLINE void ptr_branchy(res_t *R)
{
    const uint64_t *const vk = vkey;
    int64_t lo = NV, hi = NV; uint64_t pairs = 0, acc = 0;
    for (int64_t u = 0; u < NU; u++) {
        const uint64_t lob = KK - ukey[u], hib = lob + WK;
        while (vk[hi - 1] >= hib) hi--;
        while (vk[lo - 1] >= lob) lo--;
        pairs += (uint64_t)(hi - lo); acc += (uint64_t)lo;
    }
    R->pairs = pairs; R->aux = acc;
}

/* ------------------------------------------------------------------ K1: bit rows */
typedef struct { int n; int s0[5]; int c[4][3]; } seg4;
typedef struct {
    int q, L, nA, rowstart;
    int nsq; int sq[128];
    uint8_t win[256];      /* 4 * (4-bit QR window starting at t), t in [0, q+16) */
    seg4 sB, sC;
    uint16_t permB[176], permC[176];   /* 32 * ((t * d) mod q) for pass B / pass C */
} ringinfo;
static ringinfo RI[NRING];
static int ROWS_UPTO[NRING + 1];

static void make_seg(seg4 *sg, int q, int d)
{
    int o[3], bp[5], nb = 0;
    for (int x = 1; x <= 3; x++) o[x - 1] = (x * d) % q;
    int cand[5] = {0, q - o[0], q - o[1], q - o[2], q};
    for (int a = 0; a < 5; a++) for (int b = a + 1; b < 5; b++) if (cand[b] < cand[a]) { int t = cand[a]; cand[a] = cand[b]; cand[b] = t; }
    for (int a = 0; a < 5; a++) if (nb == 0 || cand[a] != bp[nb - 1]) bp[nb++] = cand[a];
    sg->n = nb - 1;
    for (int g = 0; g < nb; g++) sg->s0[g] = bp[g];
    for (int g = 0; g < nb - 1; g++)
        for (int x = 0; x < 3; x++) sg->c[g][x] = (bp[g] + o[x] >= q) ? o[x] - q : o[x];
}
static void init_rings(void)
{
    int rs = 0;
    for (int j = 0; j < NRING; j++) {
        ringinfo *ri = &RI[j];
        const int q = Q[j];
        ri->q = q; ri->L = (q <= 128) ? 7 : 8; ri->nA = (ri->L == 7) ? 3 : 4;
        ri->rowstart = rs; ROWS_UPTO[j] = rs; rs += q;
        ri->nsq = 0;
        for (int t = 1; t < q; t++) if (QR2[j][t]) ri->sq[ri->nsq++] = t;
        for (int t = 0; t < q + 16; t++) {
            int w = 0;
            for (int y = 0; y < 4; y++) w |= QR2[j][(t + y) % q] << y;
            ri->win[t] = (uint8_t)(4 * w);
        }
        make_seg(&ri->sB, q, 1 << ri->nA);
        make_seg(&ri->sC, q, 1 << (ri->nA + 2));
        for (int t = 0; t < q + 8; t++) {
            ri->permB[t] = (uint16_t)(32 * ((t * (1 << ri->nA)) % q));
            ri->permC[t] = (uint16_t)(32 * ((t * (1 << (ri->nA + 2))) % q));
        }
    }
    ROWS_UPTO[NRING] = rs;
}

#define LOADU(p) _mm256_loadu_si256((const __m256i *)(p))
#define STOREU(p, v) _mm256_storeu_si256((__m256i *)(p), (v))

/* bit planes of 256 residue bytes: M[b] bit i = bit b of rv[i] */
ALWAYS_INLINE void compute_masks(const uint8_t *rv, const int L, __m256i *M)
{
    u32a *mm = (u32a *)M;
    for (int c = 0; c < 8; c++) {
        __m256i x = LOADU(rv + 32 * c);
        if (L == 7) x = _mm256_add_epi8(x, x);
        for (int b = L - 1; b >= 0; b--) {
            mm[8 * b + c] = (uint32_t)_mm256_movemask_epi8(x);
            x = _mm256_add_epi8(x, x);
        }
    }
}

typedef void (*build_fn)(int j, const __m256i *M, const uint8_t *rv, uint8_t *dst, size_t stride);

/* (a) naive scalar bit setting: for every v and every nonzero square t set bit i of row t-r */
NOINLINE void build_naive(int j, const __m256i *M, const uint8_t *rv, uint8_t *dst, size_t stride)
{
    (void)M;
    const ringinfo *ri = &RI[j];
    const int q = ri->q;
    for (int s = 0; s < q; s++) STOREU(dst + (size_t)s * stride, _mm256_setzero_si256());
    for (int i = 0; i < 256; i++) {
        const int r = rv[i];
        const uint64_t bit = 1ull << (i & 63);
        const size_t wo = (size_t)(i >> 6) * 8;
        for (int t = 0; t < ri->nsq; t++) {
            int s = ri->sq[t] - r;
            s += (s >> 31) & q;
            u64a *p = (u64a *)(dst + (size_t)s * stride + wo);
            *p |= bit;
        }
    }
}

ALWAYS_INLINE __m256i sel(__m256i m, __m256i x1, __m256i x0) /* m ? x1 : x0, bitwise */
{
    return _mm256_xor_si256(x0, _mm256_and_si256(m, _mm256_xor_si256(x0, x1)));
}
/* (b) bit-sliced barrel rotation, one radix-2 level per residue bit, starting from the
 *     unrotated Legendre pattern in every column                                        */
NOINLINE void build_barrel(int j, const __m256i *M, const uint8_t *rv, uint8_t *dst, size_t stride)
{
    (void)rv;
    const ringinfo *ri = &RI[j];
    const int q = ri->q, L = ri->L;
    __m256i bufA[168], bufB[168];
    const __m256i ones = _mm256_set1_epi8(-1), zero = _mm256_setzero_si256();
    for (int s = 0; s < q; s++) bufA[s] = QR2[j][s] ? ones : zero;
    const __m256i *src = bufA;
    for (int b = 0; b < L; b++) {
        const int d = 1 << b;
        const __m256i m = M[b];
        uint8_t *out; size_t ostr;
        if (b < L - 1) { out = (uint8_t *)((src == bufA) ? bufB : bufA); ostr = 32; }
        else { out = dst; ostr = stride; }
        int s = 0;
        for (; s < q - d; s++) STOREU(out + (size_t)s * ostr, sel(m, src[s + d], src[s]));
        for (; s < q; s++) STOREU(out + (size_t)s * ostr, sel(m, src[s + d - q], src[s]));
        src = (const __m256i *)out;
    }
}

ALWAYS_INLINE void radix4_pass(const __m256i *src, uint8_t *dst, size_t stride, const seg4 *sg,
                               __m256i ma, __m256i mb)
{
    const __m256i ones = _mm256_set1_epi8(-1);
    const __m256i N3 = _mm256_and_si256(ma, mb);
    const __m256i N1 = _mm256_andnot_si256(mb, ma);
    const __m256i N2 = _mm256_andnot_si256(ma, mb);
    const __m256i N0 = _mm256_andnot_si256(_mm256_or_si256(ma, mb), ones);
    for (int g = 0; g < sg->n; g++) {
        const int c1 = sg->c[g][0], c2 = sg->c[g][1], c3 = sg->c[g][2];
        const int s1 = sg->s0[g + 1];
        for (int s = sg->s0[g]; s < s1; s++) {
            __m256i v = _mm256_and_si256(src[s], N0);
            v = _mm256_or_si256(v, _mm256_and_si256(src[s + c1], N1));
            v = _mm256_or_si256(v, _mm256_and_si256(src[s + c2], N2));
            v = _mm256_or_si256(v, _mm256_and_si256(src[s + c3], N3));
            STOREU(dst + (size_t)s * stride, v);
        }
    }
}
/* (c) fast builder: 3 passes instead of 7-8.
 *   pass A: residue bits 0..nA-1 (nA = 3 or 4) from 16-entry subset tables indexed by the
 *           4-bit windows of the Legendre sequence ("four Russians");
 *   pass B, pass C: radix-4 barrel steps (two residue bits each).                        */
NOINLINE void build_fast(int j, const __m256i *M, const uint8_t *rv, uint8_t *dst, size_t stride)
{
    (void)rv;
    const ringinfo *ri = &RI[j];
    const int q = ri->q, nA = ri->nA;
    __m256i F[16], T[4][16], X[168], Y[168];
    const __m256i ones = _mm256_set1_epi8(-1);
    const __m256i m0 = M[0], m1 = M[1];
    __m256i P[4];
    P[0] = _mm256_andnot_si256(_mm256_or_si256(m0, m1), ones);
    P[1] = _mm256_andnot_si256(m1, m0);
    P[2] = _mm256_andnot_si256(m0, m1);
    P[3] = _mm256_and_si256(m0, m1);
    F[0] = _mm256_setzero_si256();
    for (int p = 1; p < 16; p++) F[p] = _mm256_or_si256(F[p & (p - 1)], P[__builtin_ctz(p)]);
    const uint8_t *w = ri->win;
    if (nA == 3) {
        const __m256i m2 = M[2];
        for (int p = 0; p < 16; p++) { T[0][p] = _mm256_andnot_si256(m2, F[p]); T[1][p] = _mm256_and_si256(m2, F[p]); }
        const uint8_t *t0 = (const uint8_t *)T[0], *t1 = (const uint8_t *)T[1];
        for (int s = 0; s < q; s++)
            X[s] = _mm256_or_si256(LOADU(t0 + 8 * (size_t)w[s]), LOADU(t1 + 8 * (size_t)w[s + 4]));
    } else {
        const __m256i m2 = M[2], m3 = M[3];
        __m256i H[4];
        H[0] = _mm256_andnot_si256(_mm256_or_si256(m2, m3), ones);
        H[1] = _mm256_andnot_si256(m3, m2);
        H[2] = _mm256_andnot_si256(m2, m3);
        H[3] = _mm256_and_si256(m2, m3);
        for (int g = 0; g < 4; g++) for (int p = 0; p < 16; p++) T[g][p] = _mm256_and_si256(H[g], F[p]);
        const uint8_t *t0 = (const uint8_t *)T[0], *t1 = (const uint8_t *)T[1];
        const uint8_t *t2 = (const uint8_t *)T[2], *t3 = (const uint8_t *)T[3];
        for (int s = 0; s < q; s++)
            X[s] = _mm256_or_si256(
                _mm256_or_si256(LOADU(t0 + 8 * (size_t)w[s]), LOADU(t1 + 8 * (size_t)w[s + 4])),
                _mm256_or_si256(LOADU(t2 + 8 * (size_t)w[s + 8]), LOADU(t3 + 8 * (size_t)w[s + 12])));
    }
    radix4_pass(X, (uint8_t *)Y, 32, &ri->sB, M[nA], M[nA + 1]);
    radix4_pass(Y, dst, stride, &ri->sC, M[nA + 2], M[nA + 3]);
}

/* radix-4 barrel step, rows visited in the order s, s+d, s+2d, ... (mod q; q is prime so this is
 * one cycle through all rows): three of the four operands are already in registers, so the pass
 * needs 1 vector load per row instead of 4.  perm[t] = 32*((t*d) mod q); dst stride = 32<<sshift. */
ALWAYS_INLINE void radix4_cyc(const uint8_t *src, uint8_t *dst, const int sshift, const int q, const uint16_t *perm,
                              __m256i ma, __m256i mb)
{
    const __m256i ones = _mm256_set1_epi8(-1);
    const __m256i N3 = _mm256_and_si256(ma, mb);
    const __m256i N1 = _mm256_andnot_si256(mb, ma);
    const __m256i N2 = _mm256_andnot_si256(ma, mb);
    const __m256i N0 = _mm256_andnot_si256(_mm256_or_si256(ma, mb), ones);
#define R4MIX(a, b, c, d) _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(a, N0), _mm256_and_si256(b, N1)), \
                                          _mm256_or_si256(_mm256_and_si256(c, N2), _mm256_and_si256(d, N3)))
    __m256i x0 = LOADU(src + perm[0]), x1 = LOADU(src + perm[1]), x2 = LOADU(src + perm[2]), x3 = LOADU(src + perm[3]);
    int t = 0;
    for (; t + 4 <= q; t += 4) {
        STOREU(dst + ((size_t)perm[t] << sshift), R4MIX(x0, x1, x2, x3));
        x0 = LOADU(src + perm[t + 4]);
        STOREU(dst + ((size_t)perm[t + 1] << sshift), R4MIX(x1, x2, x3, x0));
        x1 = LOADU(src + perm[t + 5]);
        STOREU(dst + ((size_t)perm[t + 2] << sshift), R4MIX(x2, x3, x0, x1));
        x2 = LOADU(src + perm[t + 6]);
        STOREU(dst + ((size_t)perm[t + 3] << sshift), R4MIX(x3, x0, x1, x2));
        x3 = LOADU(src + perm[t + 7]);
    }
    for (; t < q; t++) {
        STOREU(dst + ((size_t)perm[t] << sshift), R4MIX(x0, x1, x2, x3));
        x0 = x1; x1 = x2; x2 = x3; x3 = LOADU(src + perm[t + 4]);
    }
#undef R4MIX
}
/* (c') fast2: pass A as in "fast", passes B and C cycle-following */
NOINLINE void build_fast2(int j, const __m256i *M, const uint8_t *rv, uint8_t *dst, size_t stride)
{
    (void)rv;
    const ringinfo *ri = &RI[j];
    const int q = ri->q, nA = ri->nA;
    __m256i F[16], T[4][16], X[168], Y[168];
    const __m256i ones = _mm256_set1_epi8(-1);
    const __m256i m0 = M[0], m1 = M[1];
    __m256i P[4];
    P[0] = _mm256_andnot_si256(_mm256_or_si256(m0, m1), ones);
    P[1] = _mm256_andnot_si256(m1, m0);
    P[2] = _mm256_andnot_si256(m0, m1);
    P[3] = _mm256_and_si256(m0, m1);
    F[0] = _mm256_setzero_si256();
    for (int p = 1; p < 16; p++) F[p] = _mm256_or_si256(F[p & (p - 1)], P[__builtin_ctz(p)]);
    const uint8_t *w = ri->win;
    if (nA == 3) {
        const __m256i m2 = M[2];
        for (int p = 0; p < 16; p++) { T[0][p] = _mm256_andnot_si256(m2, F[p]); T[1][p] = _mm256_and_si256(m2, F[p]); }
        const uint8_t *t0 = (const uint8_t *)T[0], *t1 = (const uint8_t *)T[1];
        for (int s = 0; s < q; s++)
            X[s] = _mm256_or_si256(LOADU(t0 + 8 * (size_t)w[s]), LOADU(t1 + 8 * (size_t)w[s + 4]));
    } else {
        const __m256i m2 = M[2], m3 = M[3];
        __m256i H[4];
        H[0] = _mm256_andnot_si256(_mm256_or_si256(m2, m3), ones);
        H[1] = _mm256_andnot_si256(m3, m2);
        H[2] = _mm256_andnot_si256(m2, m3);
        H[3] = _mm256_and_si256(m2, m3);
        for (int g = 0; g < 4; g++) for (int p = 0; p < 16; p++) T[g][p] = _mm256_and_si256(H[g], F[p]);
        const uint8_t *t0 = (const uint8_t *)T[0], *t1 = (const uint8_t *)T[1];
        const uint8_t *t2 = (const uint8_t *)T[2], *t3 = (const uint8_t *)T[3];
        for (int s = 0; s < q; s++)
            X[s] = _mm256_or_si256(
                _mm256_or_si256(LOADU(t0 + 8 * (size_t)w[s]), LOADU(t1 + 8 * (size_t)w[s + 4])),
                _mm256_or_si256(LOADU(t2 + 8 * (size_t)w[s + 8]), LOADU(t3 + 8 * (size_t)w[s + 12])));
    }
    const int sshift = (stride == 32) ? 0 : (stride == 64) ? 1 : 2;
    radix4_cyc((const uint8_t *)X, (uint8_t *)Y, 0, q, ri->permB, M[nA], M[nA + 1]);
    radix4_cyc((const uint8_t *)Y, dst, sshift, q, ri->permC, M[nA + 2], M[nA + 3]);
}

/* (d) byte-matrix transposition + movemask: per 32 v, fetch the rotated q-bit column pattern
 *     of every v (16 or 32 bytes from a table), transpose the 32 x 16 byte matrix with
 *     unpacks, then peel bit planes with vpmovmskb (1 movemask = 32 row bits).            */
static uint8_t *COLPAT;                 /* per ring, per residue: 32 bytes (q bits)       */
static void init_colpat(void)
{
    COLPAT = (uint8_t *)xalloc((size_t)ROWS_UPTO[NRING] * 32);
    for (int j = 0; j < NRING; j++)
        for (int r = 0; r < Q[j]; r++) {
            uint8_t *p = COLPAT + (size_t)(RI[j].rowstart + r) * 32;
            for (int s = 0; s < Q[j]; s++) if (QR2[j][s + r]) p[s >> 3] |= (uint8_t)(1 << (s & 7));
        }
}
/* transpose 16 vectors (two independent 16x16 byte matrices, one per 128-bit lane) */
ALWAYS_INLINE void transpose16(__m256i *x)
{
    __m256i t[16];
    for (int i = 0; i < 8; i++) { t[2 * i] = _mm256_unpacklo_epi8(x[i], x[i + 8]); t[2 * i + 1] = _mm256_unpackhi_epi8(x[i], x[i + 8]); }
    for (int i = 0; i < 8; i++) { x[2 * i] = _mm256_unpacklo_epi8(t[i], t[i + 8]); x[2 * i + 1] = _mm256_unpackhi_epi8(t[i], t[i + 8]); }
    for (int i = 0; i < 8; i++) { t[2 * i] = _mm256_unpacklo_epi8(x[i], x[i + 8]); t[2 * i + 1] = _mm256_unpackhi_epi8(x[i], x[i + 8]); }
    for (int i = 0; i < 8; i++) { x[2 * i] = _mm256_unpacklo_epi8(t[i], t[i + 8]); x[2 * i + 1] = _mm256_unpackhi_epi8(t[i], t[i + 8]); }
}
NOINLINE void build_movemask(int j, const __m256i *M, const uint8_t *rv, uint8_t *dst, size_t stride)
{
    (void)M;
    const ringinfo *ri = &RI[j];
    const int q = ri->q;
    const uint8_t *cp = COLPAT + (size_t)ri->rowstart * 32;
    const int nhalf = (q > 128) ? 2 : 1;
    for (int c = 0; c < 8; c++) {              /* 32 v at a time */
        const uint8_t *r = rv + 32 * c;
        for (int h = 0; h < nhalf; h++) {      /* pattern bytes 16h .. 16h+15 */
            __m256i x[16];
            for (int i = 0; i < 16; i++)
                x[i] = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(cp + 32 * (size_t)r[i] + 16 * h))),
                    _mm_loadu_si128((const __m128i *)(cp + 32 * (size_t)r[i + 16] + 16 * h)), 1);
            transpose16(x);                    /* x[t] = byte t of the 32 patterns */
            const int nbytes = (h == 0) ? (q >= 128 ? 16 : (q + 7) / 8) : (q - 128 + 7) / 8;
            for (int t = 0; t < nbytes; t++) {
                __m256i y = x[t];
                const int sbase = 128 * h + 8 * t;
                for (int bit = 7; bit >= 0; bit--) {
                    const int s = sbase + bit;
                    const uint32_t mm = (uint32_t)_mm256_movemask_epi8(y);
                    y = _mm256_add_epi8(y, y);
                    if (s < q) *(u32a *)(dst + (size_t)s * stride + 4 * c) = mm;
                }
            }
        }
    }
}

static uint8_t *ROWBUF;
static __m256i MASKS[4][NRING][8];
static uint8_t *UREC; static size_t UREC_cap;

static void prep_urec(int k, int scale)
{
    const size_t US = 8 + 2 * (size_t)k, need = US * (NU + 16);
    if (need > UREC_cap) { UREC = (uint8_t *)xalloc(need); UREC_cap = need; }
    for (long u = 0; u < NU; u++) {
        uint8_t *p = UREC + (size_t)u * US;
        *(u64a *)p = ukey[u];
        for (int j = 0; j < k; j++) *(u16a *)(p + 8 + 2 * j) = (uint16_t)((RI[j].rowstart + rus[j][u]) * scale);
    }
}

ALWAYS_INLINE void k1_build_block(const int j0, const int j1, const int B, int64_t vb, uint8_t *rowbuf, build_fn bf)
{
    const size_t RB = (size_t)B / 8;
    const int nh = B / 256;
    /* all bit planes first (so that the builders never load a mask that is still in the store
       buffer), then ring by ring, the halves of one ring back to back                          */
    for (int h = 0; h < nh; h++)
        for (int j = j0; j < j1; j++) compute_masks(rvs[j] + vb + 256 * h, RI[j].L, MASKS[h][j]);
    for (int j = j0; j < j1; j++)
        for (int h = 0; h < nh; h++)
            bf(j, MASKS[h][j], rvs[j] + vb + 256 * h, rowbuf + (size_t)RI[j].rowstart * RB + 32 * h, RB);
}

/* survivors of a 256-bit candidate vector, sparse case (k >= 8): the first set bit is located
 * without a branch; candidates outside the exact window [lo,hi) are dropped                */
NOINLINE void ext_sparse(res_t *r, __m256i m, int64_t u, int64_t vbase, int64_t lo, int64_t hi)
{
    uint64_t W[4];
    STOREU(W, m);
    do {
        const unsigned z0 = (W[0] == 0), z1 = z0 & (W[1] == 0), z2 = z1 & (W[2] == 0);
        const unsigned wi = z0 + z1 + z2;
        const uint64_t x = W[wi];
        const int64_t iv = vbase + 64 * (int64_t)wi + (int64_t)_tzcnt_u64(x);
        W[wi] = x & (x - 1);
        if (iv >= lo && iv < hi) { r->cnt++; r->hash += mixh((uint64_t)u, (uint64_t)iv); }
    } while (W[0] | W[1] | W[2] | W[3]);
}
/* dense case (k < 8): finish every candidate with scalar tests of rings k+1..8 */
NOINLINE void ext_fin(res_t *r, __m256i m, int64_t u, int64_t vbase, int64_t lo, int64_t hi, int k)
{
    uint64_t W[4];
    uint64_t cnt = 0, hash = 0;
    STOREU(W, m);
    for (int wi = 0; wi < 4; wi++) {
        uint64_t x = W[wi];
        while (x) {
            const int64_t iv = vbase + 64 * wi + (int64_t)_tzcnt_u64(x);
            x &= x - 1;
            if (iv >= lo && iv < hi) {
                const int ok = (k == 4) ? fin58(u, iv) : fin_generic(u, iv, k);
                if (ok) { cnt++; hash += mixh((uint64_t)u, (uint64_t)iv); }
            }
        }
    }
    r->cnt += cnt; r->hash += hash;
}
/* generic word loop, used only when a window does not fit one 256-bit load */
NOINLINE void k1_slow(res_t *r, const uint8_t *rowbuf, const uint16_t *rid, int k, int64_t u,
                      int64_t vb, int64_t a, int64_t c)
{
    if (c <= a) return;
    const int64_t w0 = a >> 6, w1 = (c - 1) >> 6;
    for (int64_t wi = w0; wi <= w1; wi++) {
        uint64_t x = ~0ull;
        for (int j = 0; j < k; j++) x &= *(const u64a *)(rowbuf + 8 * (size_t)rid[j] + 8 * wi);
        if (wi == w0) x &= ~0ull << (a & 63);
        if (wi == w1) x &= ~0ull >> (63 - ((c - 1) & 63));
        while (x) {
            const int64_t iv = vb + 64 * wi + (int64_t)_tzcnt_u64(x);
            x &= x - 1;
            const int ok = (k >= 8) ? 1 : ((k == 4) ? fin58(u, iv) : fin_generic(u, iv, k));
            if (ok) { r->cnt++; r->hash += mixh((uint64_t)u, (uint64_t)iv); }
        }
    }
}

#ifdef FORCE_SLOW
#define SLOWCOND(c2) 1
#else
#define SLOWCOND(c2) UNLIKELY((c2) > 256)
#endif

/* deferred extraction: nonzero candidate vectors are appended to a small buffer without a
 * branch (the store always happens, the write index advances only when the vector is nonzero)
 * and decoded in batches, where the "is there a survivor" branch no longer sits behind the
 * whole AND chain.  Candidates are checked exactly with the keys.                           */
typedef struct { __m256i m; uint64_t uv; uint64_t pad[3]; } drec;
#define DCAP 48
NOINLINE void k1_flush(res_t *r, const drec *buf, size_t n, const uint8_t *urec, size_t US)
{
    uint64_t cnt = 0, hash = 0;
    for (size_t t = 0; t < n; t++) {
        uint64_t W[4];
        memcpy(W, &buf[t].m, 32);
        const uint64_t u = (uint32_t)buf[t].uv, vbase = buf[t].uv >> 32;
        const uint64_t ku = *(const u64a *)(urec + (size_t)u * US);
        do {
            const unsigned z0 = (W[0] == 0), z1 = z0 & (W[1] == 0), z2 = z1 & (W[2] == 0);
            const unsigned wi = z0 + z1 + z2;
            const uint64_t x = W[wi];
            const uint64_t iv = vbase + 64 * (uint64_t)wi + _tzcnt_u64(x);
            W[wi] = x & (x - 1);
            if (ku + vkey[iv] - KK < WK) { cnt++; hash += mixh(u, iv); }
        } while (W[0] | W[1] | W[2] | W[3]);
    }
    r->cnt += cnt; r->hash += hash;
}

/* one u against the rows of the current block; [a,c) = window in block coordinates */
#define K1_PROCESS(AEXPR, CEXPR) do { \
        int64_t a_ = (AEXPR), c_ = (CEXPR); \
        if (c_ > B) c_ = B; \
        int64_t w_ = a_ >> 6; \
        if (w_ > WMAX) w_ = WMAX; \
        const int64_t a2_ = a_ - 64 * w_, c2_ = c_ - 64 * w_; \
        const u16a *rid_ = (const u16a *)(ur + 8); \
        if (SLOWCOND(c2_)) k1_slow(&r, rowbuf, (const uint16_t *)rid_, k, u, vb, a_, c_); \
        else { \
            const uint8_t *rb_ = rowbuf + 8 * w_; \
            __m256i acc_ = LOADU(rb_ + 8 * (size_t)rid_[0]); \
            for (int j_ = 1; j_ < k; j_++) acc_ = _mm256_and_si256(acc_, LOADU(rb_ + 8 * (size_t)rid_[j_])); \
            acc_ = _mm256_and_si256(acc_, LOADU(MTA + 32 - (a2_ >> 3))); \
            acc_ = _mm256_and_si256(acc_, LOADU(MTB + 32 - ((c2_ + 7) >> 3))); \
            if (defer && k >= 8) { \
                _mm256_store_si256(&dbuf[nd].m, acc_); \
                dbuf[nd].uv = (uint64_t)u | ((uint64_t)(vb + 64 * w_) << 32); \
                nd += !_mm256_testz_si256(acc_, acc_); \
                if (UNLIKELY(nd >= DCAP)) { k1_flush(&r, dbuf, nd, urec, US); nd = 0; } \
            } else if (__builtin_expect(!_mm256_testz_si256(acc_, acc_), k < 8)) { \
                if (k >= 8) ext_sparse(&r, acc_, u, vb + 64 * w_, lo, hi); \
                else ext_fin(&r, acc_, u, vb + 64 * w_, lo, hi, k); \
            } \
        } \
    } while (0)

/* K1 kernel: v is processed in blocks of B entries from the top down (the window slides down
 * as u ascends).  For each block: build the rows of the k rings (B bits per row, all rows of
 * the block are overwritten in place, so the row working set is sum(q)*B/8 bytes), then join
 * every u whose window meets the block.  A u whose window straddles two blocks is visited
 * once per block (the pointer state is rewound).                                           */
ALWAYS_INLINE void k1_generic(res_t *R, const int k, const int B, const build_fn bf, const int defer)
{
    drec dbuf[DCAP + 1];
    size_t nd = 0;
    const size_t US = 8 + 2 * (size_t)k;
    const int64_t WMAX = B / 64 - 4;
    const uint8_t *const urec = UREC;
    uint8_t *const rowbuf = ROWBUF;
    const uint64_t *const vk = vkey;
    res_t r;
    memset(&r, 0, sizeof r);
    uint64_t tb = 0, tj = 0, visits = 0;
    int64_t u = 0, lo = NV, hi = NV;
    for (int64_t b = NV / B - 1; b >= 0 && u < NU; b--) {
        const int64_t vb = b * B;
        const uint64_t t0 = __rdtsc();
        k1_build_block(0, k, B, vb, rowbuf, bf);
        const uint64_t t1 = __rdtsc();
        tb += t1 - t0;
        int straddle = 0;
        const int64_t ustart = u;
        while (u < NU) {            /* phase 1: windows that start inside the block */
            const uint8_t *ur = urec + (size_t)u * US;
            const uint64_t lob = KK - *(const u64a *)ur, hib = lob + WK;
            PTR_DOWN(lo, lob); PTR_DOWN(hi, hib);
            if (lo < vb) { straddle = 1; break; }
            K1_PROCESS(lo - vb, hi - vb);
            u++;
        }
        const int64_t su = u, slo = lo, shi = hi;
        if (straddle) {             /* phase 2: windows that start below the block */
            while (hi > vb) {
                const uint8_t *ur = urec + (size_t)u * US;
                K1_PROCESS(0, hi - vb);
                if (++u >= NU) break;
                ur = urec + (size_t)u * US;
                const uint64_t lob = KK - *(const u64a *)ur, hib = lob + WK;
                PTR_DOWN(lo, lob); PTR_DOWN(hi, hib);
            }
        }
        visits += (uint64_t)(u - ustart);
        u = su; lo = slo; hi = shi;
        tj += __rdtsc() - t1;
    }
    if (nd) k1_flush(&r, dbuf, nd, urec, US);
    r.tb = tb; r.tj = tj; r.aux = visits;
    *R = r;
}

#ifndef K1_BUILDER
#define K1_BUILDER build_fast2
#endif
#define DEFK1(K, BB, D) NOINLINE void k1_k##K##_b##BB##_d##D(res_t *R) { k1_generic(R, K, BB, K1_BUILDER, D); }
DEFK1(4, 512, 0)
DEFK1(8, 256, 1) DEFK1(8, 512, 1) DEFK1(8, 1024, 1) DEFK1(8, 512, 0)
DEFK1(10, 512, 1)
DEFK1(12, 256, 1) DEFK1(12, 512, 1) DEFK1(12, 1024, 1) DEFK1(12, 512, 0)
DEFK1(14, 512, 1)

/* build-only loop, same traversal as the kernel */
static build_fn BB_fn; static int BB_j0, BB_j1, BB_B; static int64_t BB_nblk;
NOINLINE void build_only(res_t *R)
{
    const int B = BB_B;
    int64_t nb = 0;
    for (int64_t b = NV / B - 1; b >= 0 && nb < BB_nblk; b--, nb++)
        k1_build_block(BB_j0, BB_j1, B, b * B, ROWBUF, BB_fn);
    R->aux = (uint64_t)nb;
}

/* ------------------------------------------------------------------ K2: SoA shuffle */
#define K2STR ((size_t)NV + 4288)       /* stride between arrays; avoids L1 set aliasing */
#define K2PAD 2048
static uint8_t *K2BUF;                  /* array 3j: index byte (rv>>3), 3j+1: bit byte (1<<(rv&7)),
                                           3j+2: index byte for pattern bits 128.. (rings q>128)   */
static uint8_t *PATBUF, *PATBUFB;       /* 16 bytes per (ring, u residue): bits 0..127 / 128..255  */
static void init_k2(void)
{
    K2BUF = (uint8_t *)xalloc(3 * NRING * K2STR + 8192);
    PATBUF = (uint8_t *)xalloc((size_t)ROWS_UPTO[NRING] * 16 + 64);
    PATBUFB = (uint8_t *)xalloc((size_t)ROWS_UPTO[NRING] * 16 + 64);
    for (int j = 0; j < NRING; j++) {
        uint8_t *A = K2BUF + (size_t)(3 * j) * K2STR, *Bt = A + K2STR, *IB = A + 2 * K2STR;
        memset(A, 0x80, K2STR); memset(IB, 0x80, K2STR); memset(Bt, 0, K2STR);
        A += K2PAD; Bt += K2PAD; IB += K2PAD;
        for (long i = 0; i < NV; i++) {
            const int rv = rvs[j][i];
            A[i] = (uint8_t)(rv < 128 ? rv >> 3 : 0x80);
            IB[i] = (uint8_t)(rv >= 128 ? (rv - 128) >> 3 : 0x80);
            Bt[i] = (uint8_t)(1 << (rv & 7));
        }
        for (int ru = 0; ru < Q[j]; ru++)
            for (int rv = 0; rv < Q[j]; rv++)
                if (QR2[j][ru + rv]) {
                    const size_t o = (size_t)(RI[j].rowstart + ru) * 16;
                    if (rv < 128) PATBUF[o + (rv >> 3)] |= (uint8_t)(1 << (rv & 7));
                    else PATBUFB[o + ((rv - 128) >> 3)] |= (uint8_t)(1 << (rv & 7));
                }
    }
}
/* 32 v against one u: bit t of the result = [v_t passes all k rings] */
ALWAYS_INLINE uint32_t k2_cm(const int k, const __m256i *P, const __m256i *PB, const uint8_t *p)
{
    __m256i acc = _mm256_and_si256(_mm256_shuffle_epi8(P[0], LOADU(p)), LOADU(p + K2STR));
    for (int j = 1; j < k; j++) {
        __m256i x = _mm256_shuffle_epi8(P[j], LOADU(p + (size_t)(3 * j) * K2STR));
        if (j >= 7) x = _mm256_or_si256(x, _mm256_shuffle_epi8(PB[j], LOADU(p + (size_t)(3 * j + 2) * K2STR)));
        x = _mm256_and_si256(x, LOADU(p + (size_t)(3 * j + 1) * K2STR));
        acc = _mm256_min_epu8(acc, x);
    }
    return ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(acc, _mm256_setzero_si256()));
}
NOINLINE void ext2_sparse(res_t *r, uint64_t x0, uint64_t x1, uint64_t x2, int64_t u, int64_t vbase)
{
    uint64_t W[3] = {x0, x1, x2};
    do {
        const unsigned z0 = (W[0] == 0), z1 = z0 & (W[1] == 0);
        const unsigned wi = z0 + z1;
        const uint64_t x = W[wi];
        const int64_t iv = vbase + 64 * (int64_t)wi + (int64_t)_tzcnt_u64(x);
        W[wi] = x & (x - 1);
        r->cnt++; r->hash += mixh((uint64_t)u, (uint64_t)iv);
    } while (W[0] | W[1] | W[2]);
}
NOINLINE void ext2_fin(res_t *r, uint64_t x0, uint64_t x1, uint64_t x2, int64_t u, int64_t vbase, int k)
{
    const uint64_t W[3] = {x0, x1, x2};
    uint64_t cnt = 0, hash = 0;
    for (int wi = 0; wi < 3; wi++) {
        uint64_t x = W[wi];
        while (x) {
            const int64_t iv = vbase + 64 * wi + (int64_t)_tzcnt_u64(x);
            x &= x - 1;
            const int ok = (k == 4) ? fin58(u, iv) : fin_generic(u, iv, k);
            if (ok) { cnt++; hash += mixh((uint64_t)u, (uint64_t)iv); }
        }
    }
    r->cnt += cnt; r->hash += hash;
}
typedef struct { uint64_t x0, x1, x2, uv; } drec2;
NOINLINE void k2_flush(res_t *r, const drec2 *buf, size_t n)
{
    uint64_t cnt = 0, hash = 0;
    for (size_t t = 0; t < n; t++) {
        uint64_t W[3] = {buf[t].x0, buf[t].x1, buf[t].x2};
        const uint64_t u = (uint32_t)buf[t].uv, vbase = buf[t].uv >> 32;
        do {
            const unsigned z0 = (W[0] == 0), z1 = z0 & (W[1] == 0);
            const unsigned wi = z0 + z1;
            const uint64_t x = W[wi];
            const uint64_t iv = vbase + 64 * (uint64_t)wi + _tzcnt_u64(x);
            W[wi] = x & (x - 1);
            cnt++; hash += mixh(u, iv);
        } while (W[0] | W[1] | W[2]);
    }
    r->cnt += cnt; r->hash += hash;
}
#define EXT2D(x0_, x1_, x2_, base) do { \
        if (k >= 8) { \
            dbuf[nd].x0 = (x0_); dbuf[nd].x1 = (x1_); dbuf[nd].x2 = (x2_); \
            dbuf[nd].uv = (uint64_t)u | ((uint64_t)(base) << 32); \
            nd += (((x0_) | (x1_) | (x2_)) != 0); \
            if (UNLIKELY(nd >= DCAP)) { k2_flush(&r, dbuf, nd); nd = 0; } \
        } else if (((x0_) | (x1_) | (x2_)) != 0) ext2_fin(&r, (x0_), (x1_), (x2_), u, (base), k); } while (0)
#define EXT2(x0, x1, x2, base) do { \
        if (k >= 8) ext2_sparse(&r, (x0), (x1), (x2), u, (base)); \
        else ext2_fin(&r, (x0), (x1), (x2), u, (base), k); } while (0)

ALWAYS_INLINE void k2_generic(res_t *R, const int k, const int aligned)
{
    const size_t US = 8 + 2 * (size_t)k;
    const uint8_t *const urec = UREC;
    const uint64_t *const vk = vkey;
    const uint8_t *const vbuf = K2BUF + K2PAD;
    const uint8_t *const pat = PATBUF, *const patb = PATBUFB;
    res_t r;
    memset(&r, 0, sizeof r);
    drec2 dbuf[DCAP + 1];
    size_t nd = 0;
    int64_t lo = NV, hi = NV;
    for (int64_t u = 0; u < NU; u++) {
        const uint8_t *ur = urec + (size_t)u * US;
        const uint64_t lob = KK - *(const u64a *)ur, hib = lob + WK;
        PTR_DOWN(lo, lob); PTR_DOWN(hi, hib);
        const u16a *pid = (const u16a *)(ur + 8);
        __m256i P[NRING], PB[NRING];
        for (int j = 0; j < k; j++) {
            P[j] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(pat + 8 * (size_t)pid[j])));
            if (j >= 7) PB[j] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(patb + 8 * (size_t)pid[j])));
        }
        const int64_t len = hi - lo;
        if (!aligned) {
            /* four unaligned chunks starting at lo cover 128 v; longer windows take extra chunks */
            const uint8_t *p = vbuf + lo;
            const uint32_t m0 = k2_cm(k, P, PB, p), m1 = k2_cm(k, P, PB, p + 32);
            const uint32_t m2 = k2_cm(k, P, PB, p + 64), m3 = k2_cm(k, P, PB, p + 96);
            uint64_t x0 = (uint64_t)m0 | ((uint64_t)m1 << 32), x1 = (uint64_t)m2 | ((uint64_t)m3 << 32);
            int64_t l0 = len < 64 ? len : 64, l1 = len - 64;
            l1 = l1 < 0 ? 0 : (l1 > 64 ? 64 : l1);
            x0 = _bzhi_u64(x0, (uint32_t)l0); x1 = _bzhi_u64(x1, (uint32_t)l1);
            if (UNLIKELY(len > 128)) {
                for (int64_t o = 128; o < len; o += 32) {
                    uint32_t m = k2_cm(k, P, PB, p + o);
                    const int64_t rem = len - o;
                    if (rem < 32) m = _bzhi_u32(m, (uint32_t)rem);
                    if (m) EXT2((uint64_t)m, 0, 0, lo + o);
                }
            }
            EXT2D(x0, x1, (uint64_t)0, lo);
        } else {
            /* five 32-byte-aligned chunks cover 160 v from lo & ~31 */
            const int64_t i0 = lo & ~(int64_t)31, head = lo - i0, tot = head + len;
            const uint8_t *p = vbuf + i0;
            const uint32_t m0 = k2_cm(k, P, PB, p), m1 = k2_cm(k, P, PB, p + 32);
            const uint32_t m2 = k2_cm(k, P, PB, p + 64), m3 = k2_cm(k, P, PB, p + 96);
            const uint32_t m4 = k2_cm(k, P, PB, p + 128);
            uint64_t x0 = (uint64_t)m0 | ((uint64_t)m1 << 32), x1 = (uint64_t)m2 | ((uint64_t)m3 << 32), x2 = m4;
            int64_t l0 = tot < 64 ? tot : 64, l1 = tot - 64, l2 = tot - 128;
            l1 = l1 < 0 ? 0 : (l1 > 64 ? 64 : l1);
            l2 = l2 < 0 ? 0 : (l2 > 32 ? 32 : l2);
            x0 = _bzhi_u64(x0, (uint32_t)l0) & (~0ull << head);
            x1 = _bzhi_u64(x1, (uint32_t)l1); x2 = _bzhi_u64(x2, (uint32_t)l2);
            if (UNLIKELY(tot > 160)) {
                for (int64_t o = 160; o < tot; o += 32) {
                    uint32_t m = k2_cm(k, P, PB, p + o);
                    const int64_t rem = tot - o;
                    if (rem < 32) m = _bzhi_u32(m, (uint32_t)rem);
                    if (m) EXT2((uint64_t)m, 0, 0, i0 + o);
                }
            }
            EXT2D(x0, x1, x2, i0);
        }
    }
    if (nd) k2_flush(&r, dbuf, nd);
    *R = r;
}
#define DEFK2(K, AL) NOINLINE void k2_k##K##_a##AL(res_t *R) { k2_generic(R, K, AL); }
DEFK2(4, 0) DEFK2(4, 1) DEFK2(7, 0) DEFK2(7, 1) DEFK2(8, 0) DEFK2(8, 1) DEFK2(12, 0) DEFK2(12, 1)

/* ------------------------------------------------------------------ verification of builders */
static void verify_builders(void)
{
    const int B = 512;
    const size_t RB = B / 8, sz = (size_t)ROWS_UPTO[NRING] * RB;
    enum { NB = 5 };
    uint8_t *bufs[NB];
    build_fn fns[NB] = {build_naive, build_barrel, build_fast, build_fast2, build_movemask};
    const char *names[NB] = {"naive", "barrel", "fast", "fast2", "movemask"};
    for (int t = 0; t < NB; t++) bufs[t] = (uint8_t *)xalloc(sz + 64);
    long nblk = 0, bad = 0, defbad = 0;
    for (int64_t b = 0; b < NV / B; b += 37) {
        const int64_t vb = b * B;
        for (int t = 0; t < NB; t++) {
            memset(bufs[t], 0xA5, sz);
            k1_build_block(0, NRING, B, vb, bufs[t], fns[t]);
        }
        for (int t = 1; t < NB; t++)
            if (memcmp(bufs[0], bufs[t], sz)) { bad++; fprintf(stderr, "builder %s differs from naive in block %ld\n", names[t], (long)b); }
        /* definition check on the naive rows */
        for (int j = 0; j < NRING; j++)
            for (int s = 0; s < Q[j]; s++)
                for (int i = 0; i < B; i++) {
                    const int bit = (bufs[0][(size_t)(RI[j].rowstart + s) * RB + (i >> 3)] >> (i & 7)) & 1;
                    if (bit != QR2[j][s + rvs[j][vb + i]]) defbad++;
                }
        nblk++;
    }
    printf("builder check: %ld blocks x 14 rings, B=512: naive==definition: %s ; barrel/fast/fast2/movemask identical to naive: %s\n",
           nblk, defbad ? "FAIL" : "ok", bad ? "FAIL" : "ok");
    if (bad || defbad) exit(1);
    for (int t = 0; t < NB; t++) free(bufs[t]);
}

/* ------------------------------------------------------------------ harness */
/* Every repetition is bracketed by two imul-chain calibrations of the core clock (the VM's core
 * moves between about 3.85 and 4.07 GHz); the repetition's cycle count is ns * max(GHz before,
 * GHz after) and the minimum over the repetitions is reported, together with the ns of that
 * repetition and the spread (median/min and max/min of the cycle counts).                     */
typedef struct { double ns_min, cyc_min, cyc_med, cyc_max, ghz, tb_frac, tj_frac; res_t res; } stat_t;
static int REPS = 7;
static double K0_CYC = 0;
static int cmp_dbl(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

static stat_t run(kern_fn fn, int reps)
{
    stat_t st; memset(&st, 0, sizeof st);
    double cyc[64];
    st.cyc_min = 1e30;
    double g0 = calib_ghz();
    for (int rep = 0; rep < reps; rep++) {
        res_t r; memset(&r, 0, sizeof r);
        const double t0 = now_ns();
        fn(&r);
        const double t1 = now_ns();
        const double g1 = calib_ghz();
        const double g = g0 > g1 ? g0 : g1;
        cyc[rep] = (t1 - t0) * g;
        if (cyc[rep] < st.cyc_min) {
            st.cyc_min = cyc[rep]; st.ns_min = t1 - t0; st.ghz = g; st.res = r;
            st.tb_frac = (double)r.tb / tsc_per_ns / (t1 - t0); st.tj_frac = (double)r.tj / tsc_per_ns / (t1 - t0);
        }
        g0 = g1;
    }
    qsort(cyc, reps, sizeof(double), cmp_dbl);
    st.cyc_med = cyc[reps / 2]; st.cyc_max = cyc[reps - 1];
    return st;
}
static void check(const char *name, const stat_t *st, int nr)
{
    if (st->res.cnt != REFCNT[nr] || st->res.hash != REFHASH[nr]) {
        printf("!!! %s: survivor set MISMATCH vs %d-ring reference: cnt %llu vs %llu, hash %016llx vs %016llx\n", name, nr,
               (unsigned long long)st->res.cnt, (unsigned long long)REFCNT[nr],
               (unsigned long long)st->res.hash, (unsigned long long)REFHASH[nr]);
        exit(1);
    }
}
static void header(void)
{
    printf("%-26s %2s %9s %9s %8s %9s %9s %9s %9s  %s\n", "kernel", "k", "ns/pair", "cyc/pair", "xK0",
           "cyc/u", "bld c/v", "join c/u", "hot bytes", "survivors (ring count) ; spread med/min, max/min ; GHz");
}
static void report(const char *name, int k, const stat_t *st, int nr, double hot, int isk1)
{
    const double pairs = (double)REFPAIRS;
    const double nsp = st->ns_min / pairs, cyc = st->cyc_min / pairs;
    char bld[32] = "-", jn[32] = "-";
    if (isk1) {
        snprintf(bld, sizeof bld, "%.2f", st->tb_frac * st->cyc_min / (double)NV);
        snprintf(jn, sizeof jn, "%.2f", st->tj_frac * st->cyc_min / (double)NU);
    }
    printf("%-26s %2d %9.4f %9.4f %8.4f %9.2f %9s %9s %9.0f  %llu (%d) ; %.3f %.3f ; %.3f\n", name, k, nsp, cyc,
           K0_CYC > 0 ? st->cyc_min / K0_CYC : 1.0, st->cyc_min / (double)NU, bld, jn, hot,
           (unsigned long long)st->res.cnt, nr, st->cyc_med / st->cyc_min, st->cyc_max / st->cyc_min, st->ghz);
    fflush(stdout);
}

static double hot_k1(int k, int B)
{   /* rows; builder temporaries: F (512), T (2048), X and Y (2*q*32, q=163 worst case), bit planes
       (B/256 halves * k * 8 * 32), per-ring index tables (win q+16, two perm tables 2*(q+8) u16);
       mask tables (128); deferred-candidate buffer ((DCAP+1)*64)                                */
    double t = (double)ROWS_UPTO[k] * B / 8 + 512 + 2048 + 2 * 163 * 32 + (B / 256) * k * 256.0 + 128 + (DCAP + 1) * 64.0;
    for (int j = 0; j < k; j++) t += (Q[j] + 16) + 4.0 * (Q[j] + 8);
    return t;
}
static double hot_k2(int k)
{   /* pattern tables actually touched + v window (160 v) of the SoA arrays + deferred buffer */
    double pat = 0, vb = 0;
    for (int j = 0; j < k; j++) { pat += Q[j] * 16.0 * (j >= 7 ? 2 : 1); vb += 160.0 * (j >= 7 ? 3 : 2); }
    return pat + vb + (DCAP + 1) * 32.0;
}

int main(int argc, char **argv)
{
    if (argc > 1) REPS = atoi(argv[1]);
    if (REPS < 1) REPS = 1;
    if (REPS > 64) REPS = 64;
    const int quick = argc > 2 ? atoi(argv[2]) : 0;
    setvbuf(stdout, NULL, _IOLBF, 0);
    init_tables(); init_rings(); gen_data(); init_colpat(); init_k2();
    ROWBUF = (uint8_t *)xalloc((size_t)ROWS_UPTO[NRING] * 128 + 4096);
    calib_tsc();
    double g = 0; for (int i = 0; i < 5; i++) { double x = calib_ghz(); if (x > g) g = x; }
    printf("config: n_v=2^%d n_u=2^%d K=2^62 Wk=%llu*2^%d (mean window %llu v), reps=%d\n", LOGNV, LOGNU,
           (unsigned long long)WINDOW, 62 - LOGNV, (unsigned long long)WINDOW, REPS);
    printf("clock: imul-chain calibration -> core frequency %.4f GHz ; TSC %.4f GHz\n", g, tsc_per_ns);

    verify_builders();
    ref_scalar();
    printf("reference: pairs=%llu (%.3f per u, max window %ld) ; survivors after 4 rings %llu (1 in %.2f), 8 rings %llu (1 in %.1f), "
           "12 rings %llu (1 in %.0f), 14 rings %llu (1 in %.0f)\n",
           (unsigned long long)REFPAIRS, (double)REFPAIRS / NU, REFMAXWIN,
           (unsigned long long)REFCNT[4], (double)REFPAIRS / REFCNT[4], (unsigned long long)REFCNT[8], (double)REFPAIRS / REFCNT[8],
           (unsigned long long)REFCNT[12], (double)REFPAIRS / REFCNT[12], (unsigned long long)REFCNT[14], (double)REFPAIRS / REFCNT[14]);

    stat_t st;
    const double hot_k0 = sizeof T12 + sizeof T34 + 2 * (109 + 113 + 127 + 131);
    printf("\n== join kernels (time includes row building for K1) ==\n");
    header();
    {
        static const struct { const char *name; kern_fn fn; } k0s[] = {
            {"K0 scalar (align 0)", k0_a0}, {"K0 scalar (align 16)", k0_a16}, {"K0 scalar (align 32)", k0_a32}, {"K0 scalar (align 48)", k0_a48}};
        static const struct { const char *name; kern_fn fn; } k0ws[] = {
            {"K0w 2B tbl (align 0)", k0w_a0}, {"K0w 2B tbl (align 16)", k0w_a16}, {"K0w 2B tbl (align 32)", k0w_a32}, {"K0w 2B tbl (align 48)", k0w_a48}};
        stat_t s0[4], sw[4];
        double best = 1e30, worst = 0;
        for (int t = 0; t < 4; t++) {
            s0[t] = run(k0s[t].fn, REPS); check(k0s[t].name, &s0[t], 8);
            if (s0[t].res.pairs != REFPAIRS) { printf("pair count mismatch\n"); return 1; }
            if (s0[t].cyc_min < best) best = s0[t].cyc_min;
            if (s0[t].cyc_min > worst) worst = s0[t].cyc_min;
        }
        K0_CYC = best;  /* ratios are taken against the FASTEST placement of the baseline */
        for (int t = 0; t < 4; t++) report(k0s[t].name, 8, &s0[t], 8, hot_k0, 0);
        printf("%22s    K0 baseline for the xK0 column = fastest placement: %.4f cycles/pair (slowest placement %.4f, +%.1f%%)\n", "",
               best / (double)REFPAIRS, worst / (double)REFPAIRS, 100.0 * (worst / best - 1.0));
        for (int t = 0; t < 4; t++) {
            sw[t] = run(k0ws[t].fn, REPS); check(k0ws[t].name, &sw[t], 8);
            report(k0ws[t].name, 8, &sw[t], 8, hot_k0 + sizeof T12 + sizeof T34, 0);
        }
    }
    st = run(k0b_scalar, REPS); check("K0b", &st, 8);
    report("K0b scalar branchless", 8, &st, 8, hot_k0 + 8 * 2048, 0);

    if (quick == 2) return 0;
    st = run(ptr_branchy, REPS); report("(window ptrs, branchy)", 0, &st, 0, 0, 0);
    st = run(ptr_branchless, REPS); report("(window ptrs, branchfree)", 0, &st, 0, 0, 0);

    static const struct { const char *name; kern_fn fn; int k, B; } k1s[] = {
        {"K1 rows B=512 (fin 5-8)", k1_k4_b512_d0, 4, 512},
        {"K1 rows B=512 direct", k1_k8_b512_d0, 8, 512}, {"K1 rows B=512 defer", k1_k8_b512_d1, 8, 512},
        {"K1 rows B=512 defer", k1_k10_b512_d1, 10, 512},
        {"K1 rows B=512 direct", k1_k12_b512_d0, 12, 512}, {"K1 rows B=512 defer", k1_k12_b512_d1, 12, 512},
        {"K1 rows B=512 defer", k1_k14_b512_d1, 14, 512},
        {"K1 rows B=256 defer", k1_k8_b256_d1, 8, 256}, {"K1 rows B=256 defer", k1_k12_b256_d1, 12, 256},
        {"K1 rows B=1024 defer", k1_k8_b1024_d1, 8, 1024}, {"K1 rows B=1024 defer", k1_k12_b1024_d1, 12, 1024},
    };
    for (size_t t = 0; t < sizeof k1s / sizeof k1s[0]; t++) {
        if (quick && k1s[t].B != 512) continue;
        prep_urec(k1s[t].k, k1s[t].B / 64);
        st = run(k1s[t].fn, REPS);
        const int nr = k1s[t].k < 8 ? 8 : k1s[t].k;
        check(k1s[t].name, &st, nr);
        report(k1s[t].name, k1s[t].k, &st, nr, hot_k1(k1s[t].k, k1s[t].B), 1);
        printf("%22s    u visits per u = %.3f\n", "", (double)st.res.aux / NU);
    }
    static const struct { const char *name; kern_fn fn; int k; } k2s[] = {
        {"K2 shuffle unaligned", k2_k4_a0, 4}, {"K2 shuffle aligned", k2_k4_a1, 4},
        {"K2 shuffle unaligned", k2_k7_a0, 7}, {"K2 shuffle aligned", k2_k7_a1, 7},
        {"K2 shuffle unaligned", k2_k8_a0, 8}, {"K2 shuffle aligned", k2_k8_a1, 8},
        {"K2 shuffle unaligned", k2_k12_a0, 12}, {"K2 shuffle aligned", k2_k12_a1, 12},
    };
    for (size_t t = 0; t < sizeof k2s / sizeof k2s[0]; t++) {
        prep_urec(k2s[t].k, 2);
        st = run(k2s[t].fn, REPS);
        const int nr = k2s[t].k < 8 ? 8 : k2s[t].k;
        check(k2s[t].name, &st, nr);
        report(k2s[t].name, k2s[t].k, &st, nr, hot_k2(k2s[t].k), 0);
    }

    printf("\n== row construction only (B=512, rows written in place into the hot row buffer) ==\n");
    printf("%-10s %-12s %12s %14s %14s %10s\n", "builder", "rings", "ns/v/ring", "cyc/v/ring", "cyc/v (all)", "spread");
    static const struct { const char *name; build_fn fn; int div; } bl[] = {
        {"naive", build_naive, 16}, {"barrel", build_barrel, 1}, {"fast", build_fast, 1}, {"fast2", build_fast2, 1}, {"movemask", build_movemask, 1}};
    static const int rsets[][2] = {{0, 4}, {0, 8}, {0, 12}, {0, 14}, {8, 12}};
    for (size_t t = 0; t < sizeof bl / sizeof bl[0]; t++)
        for (size_t s = 0; s < 5; s++) {
            BB_fn = bl[t].fn; BB_j0 = rsets[s][0]; BB_j1 = rsets[s][1]; BB_B = 512; BB_nblk = (NV / 512) / bl[t].div;
            st = run(build_only, REPS);
            const double nv = (double)BB_nblk * 512, nr = BB_j1 - BB_j0;
            char rs[32]; snprintf(rs, sizeof rs, "%d..%d", BB_j0 + 1, BB_j1);
            printf("%-10s %-12s %12.4f %14.3f %14.2f %10.3f\n", bl[t].name, rs, st.ns_min / nv / nr,
                   st.cyc_min / nv / nr, st.cyc_min / nv, st.cyc_max / st.cyc_min);
        }
    printf("per-ring cost of the fast2 builder (cycles per v entry):");
    for (int j = 0; j < NRING; j++) {
        BB_fn = build_fast2; BB_j0 = j; BB_j1 = j + 1; BB_B = 512; BB_nblk = NV / 512;
        st = run(build_only, REPS < 5 ? REPS : 5);
        printf(" %d:%.2f", Q[j], st.cyc_min / (double)NV);
    }
    printf("\n");
    g = 0; for (int i = 0; i < 5; i++) { double x = calib_ghz(); if (x > g) g = x; }
    printf("clock at end: %.4f GHz\n", g);
    return 0;
}
