/* build.h - builders for the bit rows of one ring over a slice of 256 consecutive v.
 * Row s (s in Z/q) has bit i = [ (s + r[i]) mod q is a nonzero square ].
 * store modes: 0 = one 256-bit vector per row at dst + s*stride
 *              1 = two 128-bit halves into two cell tables (dst, dst+TB), 16 bytes per row
 *              2 = four 64-bit words into four cell tables (dst + c*TB), 8 bytes per row        */
#ifndef BUILD_H
#define BUILD_H
#include "common.h"

static uint16_t CIDX[NR][2 * 164];     /* 32 * (4-bit code L[s],L[s+1],L[s+2],L[s+3]), s in [0,2q) */
/* 4K-aliasing control: scratch X is placed so that Y[s] == X[s+DELB] (mod 4096) and the
 * destination row s == Y[s+DELC] (mod 4096); the deltas maximise the distance (in rows) between a
 * store and the next later load with the same low 12 address bits. */
static int DELB[NR], DELC[NR];
static uint16_t ORD16[NR][176], ORD64[NR][176];   /* 32 * ((n*16) mod q), 32 * ((n*64) mod q) */
#define SCR_BYTES (6 * 4096)

static int best_delta(const int *o, int no)
{
    int best = 0, bestlag = -1;
    for (int del = 0; del < 128; del++) {
        int lag = 128;
        for (int t = 0; t < no; t++) {
            int d = ((del - o[t]) % 128 + 128) % 128;
            if (d != 0 && d < lag) lag = d;
        }
        if (lag > bestlag) { bestlag = lag; best = del; }
    }
    return best;
}

static void build_init(void)
{
    for (int j = 0; j < NR; j++)
        for (int s = 0; s < 2 * Q[j]; s++) {
            int c = 0;
            for (int e = 0; e < 4; e++) c |= LEG[j][(s + e) % Q[j]] << e;
            CIDX[j][s] = (uint16_t)(32 * c);
        }
    for (int j = 0; j < NR; j++)
        for (int n = 0; n < 176; n++) {
            ORD16[j][n] = (uint16_t)(32 * ((n * 16) % Q[j]));
            ORD64[j][n] = (uint16_t)(32 * ((n * 64) % Q[j]));
        }
    for (int j = 0; j < NR; j++) {
        const int q = Q[j];
        int ob[7] = {0, 16, 32, 48, 16 - q, 32 - q, 48 - q};
        int oc[5] = {0, 64, 64 - q, 128, 128 - q};
        DELB[j] = best_delta(ob, 7);
        DELC[j] = best_delta(oc, q > 128 ? 5 : 3);
    }
}

/* B0: naive reference builder, mode 0 only */
static void build_ring_naive(int j, const uint8_t *r, uint8_t *dst, size_t stride)
{
    for (int s = 0; s < Q[j]; s++) {
        uint64_t wd[4] = {0, 0, 0, 0};
        for (int i = 0; i < 256; i++)
            if (LEG[j][s + r[i]]) wd[i >> 6] |= 1ull << (i & 63);
        memcpy(dst + (size_t)s * stride, wd, 32);
    }
}

/* bit planes of 256 residue bytes: pl[8*b + t] = bit b of r[32t .. 32t+31] */
AINL void build_planes(const uint8_t *r, uint32_t *pl)
{
    for (int t = 0; t < 8; t++) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(r + 32 * t));
        for (int b = 7; b >= 0; b--) {
            pl[8 * b + t] = (uint32_t)_mm256_movemask_epi8(x);
            x = _mm256_add_epi8(x, x);
        }
    }
}

AINL void store_row(uint8_t *dst, int s, __m256i x, const size_t stride, const int mode, const size_t TB)
{
    if (mode == 0) {
        _mm256_storeu_si256((__m256i *)(dst + (size_t)s * stride), x);
    } else if (mode == 1) {
        _mm_storeu_si128((__m128i *)(dst + (size_t)s * 16), _mm256_castsi256_si128(x));
        _mm_storeu_si128((__m128i *)(dst + TB + (size_t)s * 16), _mm256_extracti128_si256(x, 1));
    } else {
        __m128i lo = _mm256_castsi256_si128(x), hi = _mm256_extracti128_si256(x, 1);
        *(uint64_t *)(dst + (size_t)s * 8) = (uint64_t)_mm_cvtsi128_si64(lo);
        *(uint64_t *)(dst + TB + (size_t)s * 8) = (uint64_t)_mm_extract_epi64(lo, 1);
        *(uint64_t *)(dst + 2 * TB + (size_t)s * 8) = (uint64_t)_mm_cvtsi128_si64(hi);
        *(uint64_t *)(dst + 3 * TB + (size_t)s * 8) = (uint64_t)_mm_extract_epi64(hi, 1);
    }
}

/* out[s] = OR_{e<ne} w[e] & src[s + d[e]]  for s in [s0,s1) */
AINL void pass_seg(const __m256i *src, int s0, int s1, const int ne, const int *d, const __m256i *w,
                   uint8_t *dst, const size_t stride, const int mode, const size_t TB)
{
    const __m256i w0 = w[0], w1 = w[1], w2 = ne > 2 ? w[2] : w[0], w3 = ne > 3 ? w[3] : w[0];
    const __m256i *p0 = src + d[0], *p1 = src + d[1];
    const __m256i *p2 = src + (ne > 2 ? d[2] : 0), *p3 = src + (ne > 3 ? d[3] : 0);
    for (int s = s0; s < s1; s++) {
        __m256i x = _mm256_or_si256(_mm256_and_si256(w0, _mm256_load_si256(p0 + s)),
                                    _mm256_and_si256(w1, _mm256_load_si256(p1 + s)));
        if (ne > 2) x = _mm256_or_si256(x, _mm256_and_si256(w2, _mm256_load_si256(p2 + s)));
        if (ne > 3) x = _mm256_or_si256(x, _mm256_and_si256(w3, _mm256_load_si256(p3 + s)));
        store_row(dst, s, x, stride, mode, TB);
    }
}

/* out[s] = OR_{e<ne} w[e] & src[(s + e*step) mod q], needs (ne-1)*step < q */
AINL void pass_full(const __m256i *src, const int q, const int ne, const int step, const __m256i *w,
                    uint8_t *dst, const size_t stride, const int mode, const size_t TB)
{
    int s0 = 0;
    for (int g = 0; g < ne; g++) {
        int s1 = (g == ne - 1) ? q : q - (ne - 1 - g) * step;
        int d[4] = {0, 0, 0, 0};
        for (int e = 0; e < ne; e++) d[e] = e * step - ((e > ne - 1 - g) ? q : 0);
        pass_seg(src, s0, s1, ne, d, w, dst, stride, mode, TB);
        s0 = s1;
    }
}

AINL void minterms2(__m256i a, __m256i b, __m256i *t)   /* t[e] = [ (a,b) == (e&1, e>>1) ] */
{
    const __m256i ones = _mm256_set1_epi32(-1);
    t[3] = _mm256_and_si256(a, b);
    t[1] = _mm256_andnot_si256(b, a);
    t[2] = _mm256_andnot_si256(a, b);
    t[0] = _mm256_xor_si256(_mm256_or_si256(a, b), ones);
}

/* B2: bit-sliced barrel, bits (0,1) through 16 precomputed combinations, then radix-4 passes.
 * 3 passes per ring; loads per row: 4 + 4 + (3 or 2). */
AINL void build_ring_r4(const int j, const uint32_t *pl, uint8_t *dst, const size_t stride,
                        const int mode, const size_t TB, uint8_t *scr /* 4096-aligned, SCR_BYTES */)
{
    const int q = Q[j];
    __m256i m[8], t[4], u[4], w[4], z[4];
    /* Y == dst - 32*DELC, X == Y - 32*DELB (mod 4096); cmb sits right behind X */
    const size_t offY = ((size_t)(uintptr_t)dst - 32u * (size_t)DELC[j]) & 4095 & ~(size_t)31;
    const size_t offX = (offY - 32u * (size_t)DELB[j]) & 4095;
    __m256i *X = (__m256i *)(scr + offX), *Y = (__m256i *)(scr + 3 * 4096 + offY);
    __m256i *cmb = X + q;
    for (int b = 0; b < 8; b++) m[b] = _mm256_loadu_si256((const __m256i *)(pl + 8 * b));
    minterms2(m[0], m[1], t);
    cmb[0] = _mm256_setzero_si256();
    for (int c = 1; c < 16; c++) cmb[c] = _mm256_or_si256(cmb[c & (c - 1)], t[__builtin_ctz(c)]);
    minterms2(m[2], m[3], u);
    {
        const __m256i u0 = u[0], u1 = u[1], u2 = u[2], u3 = u[3];
        const uint16_t *ci = CIDX[j];
        const char *cb = (const char *)cmb;
        for (int s = 0; s < q; s++) {
            __m256i x = _mm256_or_si256(
                _mm256_or_si256(_mm256_and_si256(u0, _mm256_load_si256((const __m256i *)(cb + ci[s]))),
                                _mm256_and_si256(u1, _mm256_load_si256((const __m256i *)(cb + ci[s + 4])))),
                _mm256_or_si256(_mm256_and_si256(u2, _mm256_load_si256((const __m256i *)(cb + ci[s + 8]))),
                                _mm256_and_si256(u3, _mm256_load_si256((const __m256i *)(cb + ci[s + 12])))));
            _mm256_store_si256(X + s, x);
        }
    }
    minterms2(m[4], m[5], w);
    pass_full(X, q, 4, 16, w, (uint8_t *)Y, 32, 0, 0);
    if (q > 128) {
        minterms2(m[6], m[7], z);
        pass_full(Y, q, 3, 64, z, dst, stride, mode, TB);
    } else {
        z[0] = _mm256_xor_si256(m[6], _mm256_set1_epi32(-1)); z[1] = m[6];
        pass_full(Y, q, 2, 64, z, dst, stride, mode, TB);
    }
}

/* chain pass: out[s_n] = OR_{e<ne} w[e] & src[s_{n+e}], s_n = (n*step) mod q walked in chain order,
 * so that every source row is loaded once (ord[n] = 32*s_n, q+3 entries). */
AINL void pass_chain(const __m256i *src, const int q, const int ne, const uint16_t *ord, const __m256i *w,
                     uint8_t *dst, const size_t stride, const int mode, const size_t TB)
{
    const __m256i w0 = w[0], w1 = w[1], w2 = ne > 2 ? w[2] : w[0], w3 = ne > 3 ? w[3] : w[0];
    const char *sb = (const char *)src;
    __m256i a0 = _mm256_load_si256((const __m256i *)(sb + ord[0]));
    __m256i a1 = ne > 2 ? _mm256_load_si256((const __m256i *)(sb + ord[1])) : a0;
    __m256i a2 = ne > 3 ? _mm256_load_si256((const __m256i *)(sb + ord[2])) : a0;
    for (int n = 0; n < q; n++) {
        const __m256i an = _mm256_load_si256((const __m256i *)(sb + ord[n + ne - 1]));
        __m256i x;
        if (ne == 4) {
            x = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(w0, a0), _mm256_and_si256(w1, a1)),
                                _mm256_or_si256(_mm256_and_si256(w2, a2), _mm256_and_si256(w3, an)));
            a0 = a1; a1 = a2; a2 = an;
        } else if (ne == 3) {
            x = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(w0, a0), _mm256_and_si256(w1, a1)),
                                _mm256_and_si256(w2, an));
            a0 = a1; a1 = an;
        } else {
            x = _mm256_or_si256(_mm256_and_si256(w0, a0), _mm256_and_si256(w1, an));
            a0 = an;
        }
        store_row(dst, ord[n] >> 5, x, stride, mode, TB);
    }
}

/* B3: as B2 but (i) pass A reads four 16-entry tables T_a[c] = cmb[c] & u_a (ORs only),
 * (ii) passes B and C walk the rows in chain order (one vector load per row). */
AINL void build_ring_r4c(const int j, const uint32_t *pl, uint8_t *dst, const size_t stride,
                         const int mode, const size_t TB, uint8_t *scr /* 4096-aligned, SCR_BYTES */)
{
    const int q = Q[j];
    __m256i m[8], t[4], u[4], w[4], z[4], cmb[16];
    __m256i *X = (__m256i *)scr, *Y = (__m256i *)(scr + 3 * 4096);
    __m256i *T = X + 168;
    for (int b = 0; b < 8; b++) m[b] = _mm256_loadu_si256((const __m256i *)(pl + 8 * b));
    minterms2(m[0], m[1], t);
    cmb[0] = _mm256_setzero_si256();
    for (int c = 1; c < 16; c++) cmb[c] = _mm256_or_si256(cmb[c & (c - 1)], t[__builtin_ctz(c)]);
    minterms2(m[2], m[3], u);
    for (int a = 0; a < 4; a++)
        for (int c = 0; c < 16; c++) _mm256_store_si256(T + 16 * a + c, _mm256_and_si256(cmb[c], u[a]));
    {
        const uint16_t *ci = CIDX[j];
        const char *tb = (const char *)T;
        for (int s = 0; s < q; s++) {
            __m256i x = _mm256_or_si256(
                _mm256_or_si256(_mm256_load_si256((const __m256i *)(tb + ci[s])),
                                _mm256_load_si256((const __m256i *)(tb + 512 + ci[s + 4]))),
                _mm256_or_si256(_mm256_load_si256((const __m256i *)(tb + 1024 + ci[s + 8])),
                                _mm256_load_si256((const __m256i *)(tb + 1536 + ci[s + 12]))));
            _mm256_store_si256(X + s, x);
        }
    }
    minterms2(m[4], m[5], w);
    pass_chain(X, q, 4, ORD16[j], w, (uint8_t *)Y, 32, 0, 0);
    if (q > 128) {
        minterms2(m[6], m[7], z);
        pass_chain(Y, q, 3, ORD64[j], z, dst, stride, mode, TB);
    } else {
        z[0] = _mm256_xor_si256(m[6], _mm256_set1_epi32(-1)); z[1] = m[6];
        pass_chain(Y, q, 2, ORD64[j], z, dst, stride, mode, TB);
    }
}

/* B1: plain binary barrel (7 or 8 xor-select passes), mode 0 only; for comparison */
AINL void build_ring_bin(const int j, const uint32_t *pl, uint8_t *dst, const size_t stride)
{
    const int q = Q[j], nb = q > 128 ? 8 : 7;
    __m256i X[168], Y[168];
    const __m256i ones = _mm256_set1_epi32(-1);
    for (int s = 0; s < q; s++) X[s] = LEG[j][s] ? ones : _mm256_setzero_si256();
    const __m256i *src = X;
    for (int b = 0; b < nb; b++) {
        const __m256i mb = _mm256_loadu_si256((const __m256i *)(pl + 8 * b));
        const int sh = 1 << b;
        __m256i *o = (src == X) ? Y : X;
        for (int s = 0; s < q; s++) {
            int s2 = s + sh; if (s2 >= q) s2 -= q;
            __m256i a = _mm256_load_si256(src + s), c = _mm256_load_si256(src + s2);
            __m256i x = _mm256_xor_si256(a, _mm256_and_si256(mb, _mm256_xor_si256(a, c)));
            if (b == nb - 1) _mm256_storeu_si256((__m256i *)(dst + (size_t)s * stride), x);
            else _mm256_store_si256(o + s, x);
        }
        src = o;
    }
}
#endif
