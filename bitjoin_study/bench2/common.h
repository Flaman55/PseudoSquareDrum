/* common.h - data model, timing, scalar baseline K0 and scalar reference.
 * Pseudosquare drum join micro-benchmark (bench2).  No AVX-512 anywhere. */
#ifndef COMMON_H
#define COMMON_H
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>
#include <x86intrin.h>

#define NU (1u << 20)
#define NV (1u << 19)
#define NR 14
#define KEYBITS 40
#define KK (1ull << KEYBITS)
#define TT KK
#define AINL static inline __attribute__((always_inline))
#define NOINL static __attribute__((noinline))

static const int Q[NR] = {97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163};
static int ROWBASE[NR + 1];            /* prefix sums of Q */

static uint64_t *ukey, *vkey;          /* sorted keys */
static uint8_t *ru[NR], *rv[NR];       /* residues, SoA, one byte per ring */
static uint8_t LEG[NR][2 * 164];       /* LEG[j][x], x in [0,2q): 1 iff x mod q is a nonzero square */

typedef struct { uint64_t cnt, hash; } res_t;

static inline double now_ns(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return 1e9 * (double)ts.tv_sec + (double)ts.tv_nsec;
}

static uint64_t rng_s;
static inline uint64_t rng(void)
{
    uint64_t z = (rng_s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint64_t mix64(uint64_t i, uint64_t j)
{
    uint64_t x = (i << 32) | j;
    x *= 0x9E3779B97F4A7C15ull; x ^= x >> 32;
    x *= 0xD6E8FEB86659FD93ull; x ^= x >> 29;
    return x;
}

static void *xalloc(size_t n)
{
    void *p = NULL;
    size_t al = n >= (1u << 21) ? (1u << 21) : 4096;
    if (posix_memalign(&p, al, (n + al - 1) / al * al)) { perror("alloc"); exit(1); }
    memset(p, 0, n);
    return p;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

/* ---- K0 entry format: 16-bit CRT-joined residues for 97*101 and 103*107, bytes for 109,113,127,131 */
typedef struct { uint16_t r12, r34; uint8_t r5, r6, r7, r8; } k0e_t;
static k0e_t *ue0, *ve0;
static uint8_t *T12, *T34;             /* byte tables of length 2*q1*q2, indexed by ru+rv unreduced */
#define M12 (97 * 101)
#define M34 (103 * 107)

static void gen_data(uint64_t seed)
{
    rng_s = seed;
    ROWBASE[0] = 0;
    for (int j = 0; j < NR; j++) ROWBASE[j + 1] = ROWBASE[j] + Q[j];
    for (int j = 0; j < NR; j++) {
        uint8_t sq[164] = {0};
        for (int a = 1; a < Q[j]; a++) sq[a * a % Q[j]] = 1;
        for (int x = 0; x < 2 * 164; x++) LEG[j][x] = x < 2 * Q[j] ? sq[x % Q[j]] : 0;
    }
    ukey = xalloc(8ull * (NU + 64)); vkey = xalloc(8ull * (NV + 64));
    for (size_t i = 0; i < NU; i++) ukey[i] = rng() >> (64 - KEYBITS);
    for (size_t i = 0; i < NV; i++) vkey[i] = rng() >> (64 - KEYBITS);
    qsort(ukey, NU, 8, cmp_u64); qsort(vkey, NV, 8, cmp_u64);
    for (int j = 0; j < NR; j++) {
        ru[j] = xalloc(NU + 64); rv[j] = xalloc(NV + 1024);
        for (size_t i = 0; i < NU; i++) ru[j][i] = (uint8_t)(rng() % (uint64_t)Q[j]);
        for (size_t i = 0; i < NV; i++) rv[j][i] = (uint8_t)(rng() % (uint64_t)Q[j]);
    }
    /* K0 formats */
    static uint16_t crt12[97][101], crt34[103][107];
    for (int x = 0; x < M12; x++) crt12[x % 97][x % 101] = (uint16_t)x;
    for (int x = 0; x < M34; x++) crt34[x % 103][x % 107] = (uint16_t)x;
    T12 = xalloc(2 * M12); T34 = xalloc(2 * M34);
    for (int x = 0; x < 2 * M12; x++) T12[x] = LEG[0][x % 97] & LEG[1][x % 101];
    for (int x = 0; x < 2 * M34; x++) T34[x] = LEG[2][x % 103] & LEG[3][x % 107];
    ue0 = xalloc(sizeof(k0e_t) * (size_t)NU); ve0 = xalloc(sizeof(k0e_t) * (size_t)NV);
    for (size_t i = 0; i < NU; i++)
        ue0[i] = (k0e_t){crt12[ru[0][i]][ru[1][i]], crt34[ru[2][i]][ru[3][i]], ru[4][i], ru[5][i], ru[6][i], ru[7][i]};
    for (size_t i = 0; i < NV; i++)
        ve0[i] = (k0e_t){crt12[rv[0][i]][rv[1][i]], crt34[rv[2][i]][rv[3][i]], rv[4][i], rv[5][i], rv[6][i], rv[7][i]};
}

/* ---- K0: the user's current scalar join (survivor = passes rings 1..8) ---- */
NOINL void k0_run(uint64_t Wk, unsigned stride, res_t *out, uint64_t *np)
{
    uint64_t cnt = 0, h = 0, pairs = 0;
    size_t lo = NV, hi = NV;
    const k0e_t *ve = ve0;
    for (size_t i = 0; i < NU; i += stride) {
        uint64_t a = TT - ukey[i], b = a + Wk;          /* need a <= key_v < b */
        while (lo > 0 && vkey[lo - 1] >= a) lo--;
        while (hi > 0 && vkey[hi - 1] >= b) hi--;
        const uint8_t *t12 = T12 + ue0[i].r12, *t34 = T34 + ue0[i].r34;
        const uint8_t *t5 = LEG[4] + ue0[i].r5, *t6 = LEG[5] + ue0[i].r6;
        const uint8_t *t7 = LEG[6] + ue0[i].r7, *t8 = LEG[7] + ue0[i].r8;
        pairs += hi - lo;
        for (size_t j = lo; j < hi; j++) {
            if (t12[ve[j].r12] & t34[ve[j].r34]) {
                if (t5[ve[j].r5] && t6[ve[j].r6] && t7[ve[j].r7] && t8[ve[j].r8]) {
                    cnt++; h += mix64(i, j);
                }
            }
        }
    }
    out->cnt = cnt; out->hash = h; *np = pairs;
}

/* ---- scalar reference / "K0+": same loop, survivors continue through rings 9..14.
 * out[0..3] = survivor sets after 8, 10, 12, 14 rings. ---- */
NOINL void ref_run(uint64_t Wk, unsigned stride, res_t out[4], uint64_t *np)
{
    uint64_t pairs = 0;
    size_t lo = NV, hi = NV;
    const k0e_t *ve = ve0;
    memset(out, 0, 4 * sizeof(res_t));
    for (size_t i = 0; i < NU; i += stride) {
        uint64_t a = TT - ukey[i], b = a + Wk;
        while (lo > 0 && vkey[lo - 1] >= a) lo--;
        while (hi > 0 && vkey[hi - 1] >= b) hi--;
        const uint8_t *t12 = T12 + ue0[i].r12, *t34 = T34 + ue0[i].r34;
        const uint8_t *t5 = LEG[4] + ue0[i].r5, *t6 = LEG[5] + ue0[i].r6;
        const uint8_t *t7 = LEG[6] + ue0[i].r7, *t8 = LEG[7] + ue0[i].r8;
        pairs += hi - lo;
        for (size_t j = lo; j < hi; j++) {
            if (t12[ve[j].r12] & t34[ve[j].r34]) {
                if (t5[ve[j].r5] && t6[ve[j].r6] && t7[ve[j].r7] && t8[ve[j].r8]) {
                    uint64_t m = mix64(i, j);
                    out[0].cnt++; out[0].hash += m;
                    for (int l = 1; l < 4; l++) {
                        int r0 = 6 + 2 * l, r1 = 7 + 2 * l;
                        if (!LEG[r0][ru[r0][i] + rv[r0][j]] || !LEG[r1][ru[r1][i] + rv[r1][j]]) break;
                        out[l].cnt++; out[l].hash += m;
                    }
                }
            }
        }
    }
    *np = pairs;
}

/* core clock calibration: dependent chain of 64-bit imul, 3 cycles each */
NOINL double calib_core_ghz(void)
{
    const uint64_t N = 200000000ull;
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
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

NOINL double calib_tsc_ghz(void)
{
    double t0 = now_ns(); uint64_t c0 = __rdtsc();
    while (now_ns() - t0 < 2e8) ;
    double t1 = now_ns(); uint64_t c1 = __rdtsc();
    return (double)(c1 - c0) / (t1 - t0);
}
#endif
