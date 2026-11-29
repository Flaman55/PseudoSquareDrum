/* k3.h - K3 "cell-major rows" bit-parallel join.
 * Cells of nB consecutive sorted v; per cell: build k rings of bit rows, then stream the contiguous
 * range of u that can match anything in the cell and AND the k rows selected by u's residues over
 * the whole cell (no per-u masking); survivors get the exact window check and the remaining rings. */
#ifndef K3_H
#define K3_H
#include "build.h"

typedef struct { uint64_t cntk, hashk, cnt14, hash14, visits, btsc, atsc, sink; } kres_t;

static uint8_t *g_rows, *g_scr;
#define STG_CH 4096
static __m256i *g_abuf;                 /* partial ANDs of one u chunk (staged kernel) */
static uint16_t *g_uoff8, *g_uoff16, *g_uoff32;   /* per u: 16 x uint16 = (ROWBASE[j]+ru_j) * unit */

static void k3_init(void)
{
    g_rows = xalloc(1 << 21); g_scr = xalloc(SCR_BYTES); g_abuf = xalloc(32 * (STG_CH + 8));
    g_uoff8 = xalloc(32ull * (NU + 64)); g_uoff16 = xalloc(32ull * (NU + 64)); g_uoff32 = xalloc(32ull * (NU + 64));
    for (size_t i = 0; i < NU; i++)
        for (int j = 0; j < NR; j++) {
            unsigned r = (unsigned)(ROWBASE[j] + ru[j][i]);
            g_uoff8[16 * i + j] = (uint16_t)(8 * r); g_uoff16[16 * i + j] = (uint16_t)(16 * r);
            g_uoff32[16 * i + j] = (uint16_t)(32 * r);
        }
}

/* survivor words of one (u, cell) visit: exact window check, then rings k..13 scalar */
NOINL void surv_words(const uint64_t *wd, int nw, uint32_t i, uint32_t v0, int k, uint64_t Wk, kres_t *o)
{
    const uint64_t uk = ukey[i] - TT;
    for (int t = 0; t < nw; t++) {
        uint64_t x = wd[t];
        while (x) {
            const uint32_t iv = v0 + 64u * (uint32_t)t + (uint32_t)_tzcnt_u64(x);
            x = _blsr_u64(x);
            if ((uint64_t)(uk + vkey[iv]) < Wk) {
                const uint64_t m = mix64(i, iv);
                int j = k;
                o->cntk++; o->hashk += m;
                for (; j < NR; j++) if (!LEG[j][ru[j][i] + rv[j][iv]]) break;
                if (j == NR) { o->cnt14++; o->hash14 += m; }
            }
        }
    }
}

AINL void fetch_offs(const uint16_t *uo, const int k, const int idx32, size_t *of)
{
    if (!idx32) {
        for (int j = 0; j < k; j++) of[j] = uo[j];
    } else {                                     /* one 32-bit load per two rings (fewer AGU uops) */
        for (int j = 0; j < k; j += 2) {
            uint32_t p; memcpy(&p, uo + j, 4);
            of[j] = p & 0xFFFFu; of[j + 1] = p >> 16;
        }
    }
}

AINL void build_cell(const int nB, const int k, const int bld, const size_t c0, uint8_t *rows)
{
    uint32_t pl[NR][64] __attribute__((aligned(32)));
    const size_t rowbytes = (size_t)nB / 8;
    for (int cv = 0; cv < nB / 256; cv++) {
        for (int j = 0; j < k; j++) build_planes(rv[j] + c0 + 256 * (size_t)cv, pl[j]);
        for (int j = 0; j < k; j++) {
            uint8_t *d = rows + (size_t)ROWBASE[j] * rowbytes + 32 * (size_t)cv;
            if (bld == 3) build_ring_r4c(j, pl[j], d, rowbytes, 0, 0, g_scr);
            else build_ring_r4(j, pl[j], d, rowbytes, 0, 0, g_scr);
        }
    }
}

/* AND the k rows selected by one u over a whole cell of nvec AVX2 words */
AINL void and_big(const int nvec, const int k0, const int k1, const uint8_t *rows, const size_t *of, __m256i *acc)
{
    if (k0 == 0)
        for (int v = 0; v < nvec; v++)
            acc[v] = _mm256_load_si256((const __m256i *)(rows + of[0] * (size_t)nvec) + v);
    for (int j = k0 ? k0 : 1; j < k1; j++)
        for (int v = 0; v < nvec; v++)
            acc[v] = _mm256_and_si256(acc[v], _mm256_load_si256((const __m256i *)(rows + of[j] * (size_t)nvec) + v));
}
#define QMAX 512

/* second loop of the survivor queue: re-AND the queued visits and decode their bits */
AINL void flush_big(const int nB, const int k, const int idx32, const uint8_t *rows, const uint16_t *uoff,
                    const uint32_t *qidx, const size_t qn, const size_t c0, const uint64_t Wk, kres_t *o)
{
    const int nvec = nB / 256;
    for (size_t e = 0; e < qn; e++) {
        uint64_t wd[16] __attribute__((aligned(32)));
        size_t of[16];
        __m256i acc[4];
        const uint32_t iu = qidx[e];
        fetch_offs(uoff + 16 * (size_t)iu, k, idx32, of);
        and_big(nvec, 0, k, rows, of, acc);
        for (int v = 0; v < nvec; v++) _mm256_store_si256((__m256i *)(wd + 4 * v), acc[v]);
        surv_words(wd, nB / 64, iu, (uint32_t)c0, k, Wk, o);
    }
}

/* nB in {256,512,1024}: rows of nB/256 AVX2 words.
 * kz>0: test for zero after kz rings and skip the rest; pf>0: prefetch the rows of u[i+pf];
 * idx32: paired index loads; qm: branch-free survivor queue (u index appended, counter += nonzero;
 * queued visits are re-ANDed and decoded in a second loop); sink: no survivor handling (timing only);
 * bld: builder 2 or 3. */
AINL void k3_big(const int nB, const int k, const int kz, const int pf, const int idx32, const int qm,
                 const int sink, const int bld, const uint64_t Wk, kres_t *o)
{
    const int nvec = nB / 256;
    uint8_t *rows = g_rows;
    const uint16_t *uoff = g_uoff32;
    size_t ulo = NU, uhi = NU;
    uint64_t visits = 0, btsc = 0, atsc = 0;
    uint32_t qidx[QMAX + 8];
    __m256i sinkv = _mm256_setzero_si256();
    for (size_t c0 = 0; c0 < NV; c0 += (size_t)nB) {
        const uint64_t t0 = __rdtsc();
        build_cell(nB, k, bld, c0, rows);
        btsc += __rdtsc() - t0;
        const uint64_t a = TT - vkey[c0 + (size_t)nB - 1], b = TT + Wk - vkey[c0];
        while (ulo > 0 && ukey[ulo - 1] >= a) ulo--;
        while (uhi > 0 && ukey[uhi - 1] >= b) uhi--;
        visits += uhi - ulo;
        const uint64_t t1 = __rdtsc();
        size_t qn = 0;
        for (size_t i = ulo; i < uhi; i++) {
            size_t of[16];
            __m256i acc[4], any;
            fetch_offs(uoff + 16 * i, k, idx32, of);
            if (pf) {
                const uint16_t *up = uoff + 16 * (i + (size_t)pf);
                for (int j = 0; j < k; j++) {
                    _mm_prefetch((const char *)rows + (size_t)up[j] * (size_t)nvec, _MM_HINT_T0);
                    if (nvec == 4) _mm_prefetch((const char *)rows + (size_t)up[j] * 4 + 64, _MM_HINT_T0);
                }
            }
            and_big(nvec, 0, kz ? kz : k, rows, of, acc);
            if (kz) {
                any = acc[0];
                for (int v = 1; v < nvec; v++) any = _mm256_or_si256(any, acc[v]);
                if (_mm256_testz_si256(any, any)) continue;
                and_big(nvec, kz, k, rows, of, acc);
            }
            any = acc[0];
            for (int v = 1; v < nvec; v++) any = _mm256_or_si256(any, acc[v]);
            if (sink) { sinkv = _mm256_or_si256(sinkv, any); continue; }
            if (qm) {
                qidx[qn] = (uint32_t)i;
                qn += !_mm256_testz_si256(any, any);
                if (__builtin_expect(qn < QMAX, 1)) continue;
                flush_big(nB, k, idx32, rows, uoff, qidx, qn, c0, Wk, o);
                qn = 0;
                continue;
            }
            if (__builtin_expect(!_mm256_testz_si256(any, any), 0)) {
                uint64_t wd[16] __attribute__((aligned(32)));
                for (int v = 0; v < nvec; v++) _mm256_store_si256((__m256i *)(wd + 4 * v), acc[v]);
                surv_words(wd, nB / 64, (uint32_t)i, (uint32_t)c0, k, Wk, o);
            }
        }
        if (qm) flush_big(nB, k, idx32, rows, uoff, qidx, qn, c0, Wk, o);
        atsc += __rdtsc() - t1;
    }
    o->visits = visits; o->btsc = btsc; o->atsc = atsc;
    o->sink = (uint64_t)_mm256_extract_epi64(sinkv, 0) ^ (uint64_t)_mm256_extract_epi64(sinkv, 3);
}

/* K3 staged (nB=256): the k rings are split into 2 or 3 groups whose row tables each fit in L1;
 * the u range of the cell is processed in chunks of STG_CH u, one ring group at a time, with the
 * partial AND of every u kept in a buffer between stages.  Groups: [0,s1) [s1,s2) [s2,k); s2==k -> 2 stages. */
AINL __m256i and_grp(const uint8_t *rows, const uint16_t *uo, const int j0, const int j1, __m256i acc, const int first)
{
    int j = j0;
    if (first) acc = _mm256_load_si256((const __m256i *)(rows + uo[j++]));
    for (; j < j1; j++) acc = _mm256_and_si256(acc, _mm256_load_si256((const __m256i *)(rows + uo[j])));
    return acc;
}
AINL void k3_stg(const int k, const int s1, const int s2, const int sink, const int bld, const uint64_t Wk, kres_t *o)
{
    const int nB = 256;
    uint8_t *rows = g_rows;
    const uint16_t *uoff = g_uoff32;
    __m256i *abuf = g_abuf;
    size_t ulo = NU, uhi = NU;
    uint64_t visits = 0, btsc = 0, atsc = 0;
    __m256i sinkv = _mm256_setzero_si256();
    for (size_t c0 = 0; c0 < NV; c0 += (size_t)nB) {
        const uint64_t t0 = __rdtsc();
        build_cell(nB, k, bld, c0, rows);
        btsc += __rdtsc() - t0;
        const uint64_t a = TT - vkey[c0 + (size_t)nB - 1], b = TT + Wk - vkey[c0];
        while (ulo > 0 && ukey[ulo - 1] >= a) ulo--;
        while (uhi > 0 && ukey[uhi - 1] >= b) uhi--;
        visits += uhi - ulo;
        const uint64_t t1 = __rdtsc();
        for (size_t cb = ulo; cb < uhi; cb += STG_CH) {
            const size_t ce = cb + STG_CH < uhi ? cb + STG_CH : uhi;
            for (size_t i = cb; i < ce; i++)
                _mm256_store_si256(abuf + (i - cb), and_grp(rows, uoff + 16 * i, 0, s1, sinkv, 1));
            if (s2 < k)
                for (size_t i = cb; i < ce; i++)
                    _mm256_store_si256(abuf + (i - cb), and_grp(rows, uoff + 16 * i, s1, s2, _mm256_load_si256(abuf + (i - cb)), 0));
            for (size_t i = cb; i < ce; i++) {
                const __m256i acc = and_grp(rows, uoff + 16 * i, s2 < k ? s2 : s1, k, _mm256_load_si256(abuf + (i - cb)), 0);
                if (sink) { sinkv = _mm256_or_si256(sinkv, acc); continue; }
                if (__builtin_expect(!_mm256_testz_si256(acc, acc), 0)) {
                    uint64_t wd[4] __attribute__((aligned(32)));
                    _mm256_store_si256((__m256i *)wd, acc);
                    surv_words(wd, 4, (uint32_t)i, (uint32_t)c0, k, Wk, o);
                }
            }
        }
        atsc += __rdtsc() - t1;
    }
    o->visits = visits; o->btsc = btsc; o->atsc = atsc;
    o->sink = (uint64_t)_mm256_extract_epi64(sinkv, 0) ^ (uint64_t)_mm256_extract_epi64(sinkv, 3);
}

/* one visit of an L1-sized cell: returns the 64-bit word (nB=64) or stores the 128-bit word */
AINL uint64_t and_small(const int nB, const int k, const uint8_t *rows, const size_t *of, uint64_t *wd)
{
    if (nB == 64) {
        uint64_t acc = *(const uint64_t *)(rows + of[0]);
        for (int j = 1; j < k; j++) acc &= *(const uint64_t *)(rows + of[j]);
        wd[0] = acc;
        return acc;
    } else {
        __m128i acc = _mm_load_si128((const __m128i *)(rows + of[0]));
        for (int j = 1; j < k; j++) acc = _mm_and_si128(acc, _mm_load_si128((const __m128i *)(rows + of[j])));
        _mm_storeu_si128((__m128i *)wd, acc);
        return (uint64_t)!_mm_testz_si128(acc, acc);
    }
}

/* nB in {64,128}: L1-sized cell tables. A 256-slice is built once and split into 256/nB tables.
 * wp: prefetch the whole cell table before streaming u (it comes back from L2 after the build). */
AINL void k3_small(const int nB, const int k, const int kz, const int idx32, const int qm, const int wp,
                   const int sink, const int bld, const uint64_t Wk, kres_t *o)
{
    const int nsub = 256 / nB, mode = nB == 128 ? 1 : 2;
    const size_t rowbytes = (size_t)nB / 8;
    const size_t TB = ((size_t)ROWBASE[k] * rowbytes + 4095) & ~(size_t)4095;
    uint8_t *tabs = g_rows;
    const uint16_t *uoff = nB == 128 ? g_uoff16 : g_uoff8;
    size_t ulo = NU, uhi = NU;
    uint64_t visits = 0, btsc = 0, atsc = 0, sinkw = 0;
    uint32_t qidx[QMAX + 8];
    for (size_t c0 = 0; c0 < NV; c0 += 256) {
        uint32_t pl[NR][64] __attribute__((aligned(32)));
        const uint64_t t0 = __rdtsc();
        for (int j = 0; j < k; j++) build_planes(rv[j] + c0, pl[j]);
        for (int j = 0; j < k; j++) {
            uint8_t *d = tabs + (size_t)ROWBASE[j] * rowbytes;
            if (bld == 3) build_ring_r4c(j, pl[j], d, 0, mode, TB, g_scr);
            else build_ring_r4(j, pl[j], d, 0, mode, TB, g_scr);
        }
        btsc += __rdtsc() - t0;
        for (int sc = 0; sc < nsub; sc++) {
            const uint8_t *rows = tabs + (size_t)sc * TB;
            const size_t v0 = c0 + (size_t)sc * (size_t)nB;
            const uint64_t a = TT - vkey[v0 + (size_t)nB - 1], b = TT + Wk - vkey[v0];
            while (ulo > 0 && ukey[ulo - 1] >= a) ulo--;
            while (uhi > 0 && ukey[uhi - 1] >= b) uhi--;
            visits += uhi - ulo;
            const uint64_t t1 = __rdtsc();
            size_t qn = 0;
            if (wp) for (size_t x = 0; x < (size_t)ROWBASE[k] * rowbytes; x += 64) _mm_prefetch((const char *)rows + x, _MM_HINT_T0);
            for (size_t i = ulo; i < uhi; i++) {
                size_t of[16];
                uint64_t wd[2], nz;
                fetch_offs(uoff + 16 * i, k, idx32, of);
                if (kz) {
                    if (!and_small(nB, kz, rows, of, wd)) continue;
                }
                nz = and_small(nB, k, rows, of, wd);
                if (sink) { __asm__ volatile("" : "+r"(nz)); sinkw |= nz; continue; }
                if (qm) {
                    qidx[qn] = (uint32_t)i;
                    qn += nz != 0;
                    if (__builtin_expect(qn < QMAX, 1)) continue;
                    for (size_t e = 0; e < qn; e++) {
                        const uint32_t iu = qidx[e];
                        fetch_offs(uoff + 16 * (size_t)iu, k, idx32, of);
                        and_small(nB, k, rows, of, wd);
                        surv_words(wd, nB / 64, iu, (uint32_t)v0, k, Wk, o);
                    }
                    qn = 0;
                } else if (__builtin_expect(nz != 0, 0)) {
                    surv_words(wd, nB / 64, (uint32_t)i, (uint32_t)v0, k, Wk, o);
                }
            }
            if (qm) {
                size_t of[16]; uint64_t wd[2];
                for (size_t e = 0; e < qn; e++) {
                    const uint32_t iu = qidx[e];
                    fetch_offs(uoff + 16 * (size_t)iu, k, idx32, of);
                    and_small(nB, k, rows, of, wd);
                    surv_words(wd, nB / 64, iu, (uint32_t)v0, k, Wk, o);
                }
            }
            atsc += __rdtsc() - t1;
        }
    }
    o->visits = visits; o->btsc = btsc; o->atsc = atsc; o->sink = sinkw;
}
#endif
