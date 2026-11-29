/* k4.h - K4: u-major bit-parallel join with exact per-u windows and end masking.
 * Rows are ring-contiguous circular bit arrays over a sliding range of sorted v:
 * row (ring j, shift s) = CW 256-bit words, word (b mod CW) holds v block b (256 consecutive v).
 * u is walked in descending key order so that the v window [lo,hi) slides upward; a v block is
 * built when the window first reaches it. */
#ifndef K4_H
#define K4_H
#include "k3.h"

static uint8_t *g_k4rows;
static __m256i *g_maskge;              /* g_maskge[p], p in [0,256]: bits >= p set */
static int g_k4_cwsh;                  /* log2(CW) */
#define K4_ROWMEM (16u << 20)

static void k4_init(void)
{
    g_k4rows = xalloc(K4_ROWMEM);
    g_maskge = xalloc(32 * 257);
    for (int p = 0; p <= 256; p++) {
        uint64_t wd[4];
        for (int t = 0; t < 4; t++) {
            int lo = p - 64 * t;
            wd[t] = lo <= 0 ? ~0ull : lo >= 64 ? 0ull : ~0ull << lo;
        }
        memcpy(&g_maskge[p], wd, 32);
    }
}

/* choose CW for window parameter w; returns hot bytes of the row set for k rings (0 = not runnable) */
static long k4_prepare(int k, int w)
{
    const uint64_t Wk = (uint64_t)w * (KK / NV);
    size_t lo = 0, hi = 0, maxw = 0;
    for (size_t ii = NU; ii-- > 0;) {
        const uint64_t a = TT - ukey[ii], b = a + Wk;
        while (lo < NV && vkey[lo] < a) lo++;
        while (hi < NV && vkey[hi] < b) hi++;
        if (hi - lo > maxw) maxw = hi - lo;
    }
    size_t need = maxw / 256 + 2, cw = 1;
    int sh = 0;
    while (cw < need) { cw <<= 1; sh++; }
    g_k4_cwsh = sh;
    size_t bytes = (size_t)ROWBASE[k] * cw * 32;
    if ((size_t)ROWBASE[NR] * cw * 32 > K4_ROWMEM) return 0;
    return (long)bytes;
}

AINL __m256i k4_and(const uint8_t *const *rp, const int k, const size_t pos)
{
    __m256i acc = _mm256_load_si256((const __m256i *)(rp[0] + pos));
    for (int j = 1; j < k; j++) acc = _mm256_and_si256(acc, _mm256_load_si256((const __m256i *)(rp[j] + pos)));
    return acc;
}

AINL void k4_core(const int k, const int sink, const uint64_t Wk, kres_t *o)
{
    const int cwsh = g_k4_cwsh;
    const size_t cmask = ((size_t)1 << cwsh) - 1, rstride = (size_t)32 << cwsh;
    uint8_t *base = g_k4rows;
    const uint16_t *uoff = g_uoff32;
    const __m256i ones = _mm256_set1_epi32(-1);
    size_t lo = 0, hi = 0, bnext = 0;
    uint64_t visits = 0, btsc = 0;
    __m256i sinkv = _mm256_setzero_si256();
    for (size_t ii = NU; ii-- > 0;) {
        const uint64_t a = TT - ukey[ii], b = a + Wk;
        while (lo < NV && vkey[lo] < a) lo++;
        while (hi < NV && vkey[hi] < b) hi++;
        if (hi <= lo) continue;
        const size_t wl = lo >> 8, wh = (hi - 1) >> 8;
        while (bnext <= wh) {                                   /* build v block bnext */
            uint32_t pl[NR][64] __attribute__((aligned(32)));
            const uint64_t t0 = __rdtsc();
            for (int j = 0; j < k; j++) build_planes(rv[j] + 256 * bnext, pl[j]);
            for (int j = 0; j < k; j++)
                build_ring_r4(j, pl[j], base + (size_t)ROWBASE[j] * rstride + 32 * (bnext & cmask), rstride, 0, 0, g_scr);
            btsc += __rdtsc() - t0;
            bnext++;
        }
        const uint8_t *rp[16];
        const uint16_t *uo = uoff + 16 * ii;
        for (int j = 0; j < k; j++) rp[j] = base + ((size_t)uo[j] << cwsh);
        const __m256i mfirst = g_maskge[lo & 255];
        const __m256i mlast = _mm256_andnot_si256(g_maskge[((hi - 1) & 255) + 1], ones);
        visits += wh - wl + 1;
        for (size_t wi = wl; wi <= wh; wi++) {
            __m256i acc = k4_and(rp, k, (wi & cmask) * 32);
            if (wi == wl) acc = _mm256_and_si256(acc, mfirst);
            if (wi == wh) acc = _mm256_and_si256(acc, mlast);
            if (sink) { sinkv = _mm256_or_si256(sinkv, acc); continue; }
            if (__builtin_expect(!_mm256_testz_si256(acc, acc), 0)) {
                uint64_t wd[4] __attribute__((aligned(32)));
                _mm256_store_si256((__m256i *)wd, acc);
                surv_words(wd, 4, (uint32_t)ii, (uint32_t)(wi << 8), k, Wk, o);
            }
        }
    }
    o->visits = visits; o->btsc = btsc; o->atsc = 0;
    o->sink = (uint64_t)_mm256_extract_epi64(sinkv, 0) ^ (uint64_t)_mm256_extract_epi64(sinkv, 3);
}
#endif
