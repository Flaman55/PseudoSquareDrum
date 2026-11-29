/* drum10.c -- drum9 with a bit-parallel join.
 *
 * drum9 tested every drum match (u, v) on the first funnel rings with table lookups, about 6
 * cycles per pair, 83 % of a run. drum10 keeps the same drum, the same lists, the same chunks
 * and the same checkpoint file, and replaces that inner loop:
 *
 *   - every list entry carries its residues on the first NK funnel rings (up to 12, q <= 163),
 *     one byte per ring in a 16-byte vector; a gathered u or v adds them byte-wise mod q;
 *   - the sorted v of a chunk are cut into blocks of 512; for each block and each ring q the
 *     "bit rows" are built: row s holds bit i when s + (v_i mod q) is a nonzero square mod q
 *     (row builder build_fast2 from the bit-parallel join study: Legendre pattern rotated by
 *     radix-4 barrel steps, 256 v per AVX2 vector);
 *   - a u with shift jj uses row s = (u + (-jj M)) mod q of every ring; the AND of the NK rows
 *     over the u's window of v leaves the pairs that pass all NK rings, 64 pairs per word.
 *
 * The window of every u is found exactly as in drum9 (two pointers on the 128-bit keys), so
 * the set of pairs, the "matches" count, the survivors and the least non-square are the same
 * as drum9's. A drum9 checkpoint is resumed as it is.
 *
 * Added:
 *   - every non-square survivor is written to drum_results.log the moment it is found;
 *     the checkpoint gets an extra last line "nonsq=<count>" (drum9 ignores it);
 *   - progress and ETA are measured in drum matches (the work), not in chunks: chunks differ
 *     by a factor of two and more in matches, so a chunk-based ETA misleads;
 *   - BENCH projects the stage time from matches as well;
 *   - CHUNK_RANGE=a:b (tests only) runs the chunks a..b-1 only, without a checkpoint.
 *
 * Squares: a perfect square n^2 with n coprime to every odd prime <= p passes every ring, so
 * survivors = squares + non-squares. At the end of a window, survivors - nonsq must equal the
 * exact number of such squares in the window (for p = 379, [10^25, 1.23 10^25): 32347117619).
 *
 * build: gcc -O3 -march=native -fopenmp drum10.c -o drum10 -lm
 * run:   ./drum10 p threads 0 hlog slog LO HI     (window mode, as drum9)
 *        ./drum10 p [threads] [start_exp] [hlog] [slog]
 *
 * Earlier history (drum4 .. drum9) is described in drum9.c and PLAN.md.
 */
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <signal.h>
#include <unistd.h>
#include <immintrin.h>

typedef unsigned long long u64;
typedef unsigned __int128 u128;
typedef unsigned char u8;

#define ALWAYS_INLINE static inline __attribute__((always_inline))

#define NPR 200
static int PR[NPR];
static unsigned char *QR[NPR];

static void init_primes(void) {
    int n = 0;
    for (int c = 3; n < NPR; c += 2) {
        int ok = 1; for (int d = 3; d * d <= c; d += 2) if (c % d == 0) { ok = 0; break; }
        if (ok) PR[n++] = c;
    }
    for (int j = 0; j < NPR; j++) {
        int q = PR[j]; QR[j] = calloc(q, 1);
        for (int r = 1; r < q; r++) QR[j][(long)r * r % q] = 1;
    }
}
static void print128(u128 v) {
    char b[64]; int i = 63; b[i] = 0;
    if (!v) { putchar('0'); return; }
    while (v) { b[--i] = '0' + (int)(v % 10); v /= 10; }
    fputs(b + i, stdout);
}
static u128 isqrt128(u128 n) {
    if (!n) return 0;
    u128 x = (u128)sqrtl((long double)n);
    while (x * x > n) x--;
    while ((x + 1) * (x + 1) <= n) x++;
    return x;
}
static u128 mulmod(u128 a, u128 b, u128 m) {
    u128 r = 0; a %= m;
    while (b) { if (b & 1) { r += a; if (r >= m) r -= m; } a <<= 1; if (a >= m) a -= m; b >>= 1; }
    return r;
}
static u64 inv_mod(u64 a, u64 q) { for (u64 x = 1; x < q; x++) if (a * x % q == 1) return x; return 0; }

/* contributions of one ring: allowed state s -> s * e_q mod M */
static int ring_contrib(int q, int j, u128 M, u128 *out) {
    u128 Mq = M / q; u128 e = mulmod(Mq, inv_mod((u64)(Mq % q), q), M);
    if (q == 8) { out[0] = e; return 1; }
    int k = 0;
    for (int s = 1; s < q; s++) if (QR[j][s]) out[k++] = mulmod(e, s, M);
    return k;
}

/* all sums (mod M) of a set of rings, sorted */
static int cmp128(const void *a, const void *b) {
    u128 x = *(const u128 *)a, y = *(const u128 *)b; return x < y ? -1 : x > y;
}
static u128 *sums(int *qs, int *js, int n, u128 M, u64 *len) {
    u64 L = 1; for (int i = 0; i < n; i++) L *= (qs[i] == 8 ? 1 : (qs[i] - 1) / 2);
    u128 *v = malloc(L * sizeof(u128));
    if (!v) { fprintf(stderr, "\nout of memory for a list of %.2e entries (lower the 5th argument)\n", (double)L); exit(1); }
    v[0] = 0; u64 cur = 1;
    u128 c[512];
    for (int i = 0; i < n; i++) {
        int k = ring_contrib(qs[i], js[i], M, c);
        for (u64 t = cur; t-- > 0;) {
            u128 base = v[t];
            for (int r = 0; r < k; r++) { u128 x = base + c[r]; if (x >= M) x -= M; v[t * k + r] = x; }
        }
        cur *= k;
    }
    qsort(v, L, sizeof(u128), cmp128);
    *len = L; return v;
}
static u64 lower_b(const u128 *v, u64 n, u128 x) {   /* first index with v[i] >= x */
    u64 lo = 0, hi = n;
    while (lo < hi) { u64 m = (lo + hi) / 2; if (v[m] < x) lo = m + 1; else hi = m; }
    return lo;
}

static u128 *LA, *LB, *LC, *LD; static u64 nA, nB, nC, nD;

/* ---- residues on the bit rings: one byte per ring, ring k in byte k ---- */
#define KMAX 12
#define QMAX 163                      /* the row builder holds q + 8 rows of scratch, <= 168 */
static int NK;                        /* number of bit rings: funnel rings F0 .. F0 + NK - 1 */
static int KQ[KMAX];
static __m128i QV, QV1;               /* q of every ring as bytes (unused bytes: 1); q - 1 */
static __m128i *RA, *RB, *RC, *RD;

static __m128i *pack_res(const u128 *v, u64 n) {
    __m128i *r = aligned_alloc(16, (n + 1) * sizeof(__m128i));
    if (!r) { fprintf(stderr, "\nout of memory for residues\n"); exit(1); }
    for (u64 i = 0; i < n; i++) {
        u8 b[16] = {0};
        for (int k = 0; k < NK; k++) b[k] = (u8)(u64)(v[i] % (u128)KQ[k]);
        memcpy(&r[i], b, 16);
    }
    return r;
}
/* byte-wise (x + y) mod q for x, y < q <= 255: x - (q - y), plus q when it went below zero */
ALWAYS_INLINE __m128i radd(__m128i x, __m128i y) {
    __m128i qy = _mm_sub_epi8(QV, y);                                  /* in 1 .. q */
    __m128i d = _mm_sub_epi8(x, qy);
    __m128i ge = _mm_cmpeq_epi8(_mm_max_epu8(x, qy), x);               /* x >= q - y */
    return _mm_add_epi8(d, _mm_andnot_si128(ge, QV));
}

static int F0, F1; static u128 MM, LO, HI;
static u64 R64[NPR];   /* 2^64 mod q */
typedef struct { u128 best; u64 surv, matches, nonsq; } acc_t;

/* found non-squares, written to drum_results.log by the thread that commits the chunk */
#define NSMAX 16
typedef struct { u128 N[NSMAX]; int n; } nslist_t;
static __thread nslist_t *NSL;

static inline void emit(u128 N, acc_t *a) {
    u64 h = (u64)(N >> 64), l = (u64)N;
    for (int j = F0 + NK; j < F1; j++) {
        u64 q = PR[j];
        u64 r = h ? ((h % q) * R64[j] + l % q) % q : l % q;
        if (!QR[j][r]) return;
    }
    a->surv++;
    u128 s = isqrt128(N);
    if (s * s != N) {
        a->nonsq++;
        if (!a->best || N < a->best) a->best = N;
        if (NSL && NSL->n < NSMAX) NSL->N[NSL->n++] = N;
    }
}

static volatile sig_atomic_t NSIG_ = 0;
static volatile int STOP = 0;

/* ---- sorted chunks ---- */
typedef struct { u128 *k, *k2; __m128i *r, *r2; u64 n, cap; } vec_t;
#include <sys/mman.h>
/* chunk buffers on 2 MB pages where the system allows it: the radix scatter writes to 4096
   places at once, which on 4 KB pages misses the TLB on almost every element */
static void *big_alloc(size_t n) {
    void *p = NULL; size_t a = (size_t)1 << 21; n = (n + a - 1) & ~(a - 1);
    if (posix_memalign(&p, a, n)) return NULL;
    madvise(p, n, MADV_HUGEPAGE);
    return p;
}
static void vec_grow(vec_t *V) {
    u64 nc = V->cap ? V->cap * 2 : 1 << 16;
    u128 *k = big_alloc(nc * sizeof(u128)), *k2 = big_alloc(nc * sizeof(u128));
    __m128i *r = big_alloc(nc * sizeof(__m128i)), *r2 = big_alloc(nc * sizeof(__m128i));
    if (!k || !k2 || !r || !r2) { fprintf(stderr, "\nout of memory in a chunk buffer\n"); exit(1); }
    if (V->n) { memcpy(k, V->k, V->n * sizeof(u128)); memcpy(r, V->r, V->n * sizeof(__m128i)); }
    free(V->k); free(V->k2); free(V->r); free(V->r2);
    V->k = k; V->k2 = k2; V->r = r; V->r2 = r2;
    V->cap = nc;
}
static inline void vec_push(vec_t *V, u128 key, __m128i r) {
    if (V->n == V->cap) vec_grow(V);
    V->k[V->n] = key; V->r[V->n++] = r;
}
static void ins_sort(u128 *k, __m128i *r, u64 n) {
    for (u64 i = 1; i < n; i++) {
        u128 x = k[i]; __m128i y = r[i]; u64 j = i;
        while (j > 0 && k[j - 1] > x) { k[j] = k[j - 1]; r[j] = r[j - 1]; j--; }
        k[j] = x; r[j] = y;
    }
}
typedef struct { u128 k; __m128i r; } kr_t;
static int cmp_kr(const void *a, const void *b) {
    u128 x = ((const kr_t *)a)->k, y = ((const kr_t *)b)->k; return x < y ? -1 : x > y;
}
/* keys in [base, base + span): LSD radix on the top bits of (key - base) in passes of 11
 * bits, then insertion sort inside each group of equal top bits (as drum7) */
static void vec_sort(vec_t *V, u128 base, u128 span) {
    if (V->n < 2) return;
    int bits = 0; while (bits < 128 && (span >> bits)) bits++;
    int lg = 0; while (lg < 63 && (1ULL << lg) < V->n) lg++;
    int tb = lg + 1; if (tb < 11) tb = 11; if (tb > bits) tb = bits;
    int lo = bits - tb;
    /* passes of equal width, at most 12 bits each (23 bits: two passes of 12 and 11, not 11+11+1) */
    int npass = (tb + 11) / 12, pw = (tb + npass - 1) / npass;
    static __thread u64 cnt[4096];
    for (int sh = lo; sh < bits; sh += pw) {
        int w = bits - sh < pw ? bits - sh : pw; unsigned msk = (1u << w) - 1;
        memset(cnt, 0, (msk + 1) * sizeof cnt[0]);
        for (u64 i = 0; i < V->n; i++) cnt[(unsigned)((V->k[i] - base) >> sh) & msk]++;
        u64 s = 0; for (unsigned d = 0; d <= msk; d++) { u64 t = cnt[d]; cnt[d] = s; s += t; }
        for (u64 i = 0; i < V->n; i++) {
            u64 pos = cnt[(unsigned)((V->k[i] - base) >> sh) & msk]++;
            V->k2[pos] = V->k[i]; V->r2[pos] = V->r[i];
        }
        u128 *tk = V->k; V->k = V->k2; V->k2 = tk; __m128i *tr = V->r; V->r = V->r2; V->r2 = tr;
    }
    if (lo == 0) return;
    u64 g = 0;
    while (g < V->n) {
        u128 top = (V->k[g] - base) >> lo; u64 e = g + 1;
        while (e < V->n && ((V->k[e] - base) >> lo) == top) e++;
        if (e - g > 64) {
            kr_t *t = aligned_alloc(16, (e - g) * sizeof *t);
            for (u64 i = g; i < e; i++) { t[i - g].k = V->k[i]; t[i - g].r = V->r[i]; }
            qsort(t, e - g, sizeof *t, cmp_kr);
            for (u64 i = g; i < e; i++) { V->k[i] = t[i - g].k; V->r[i] = t[i - g].r; }
            free(t);
        } else if (e - g > 1) ins_sort(V->k + g, V->r + g, e - g);
        g = e;
    }
}
/* all x + y with x in X, y in Y and x + y in [lo, hi), unsorted */
static void gather(const u128 *X, const __m128i *RX, u64 nX, const u128 *Y, const __m128i *RY, u64 nY,
                   u128 lo, u128 hi, vec_t *V) {
    V->n = 0;
    for (u64 i = 0; i < nX; i++) {
        u128 x = X[i]; if (x >= hi) break;                 /* X sorted */
        u64 j = lo > x ? lower_b(Y, nY, lo - x) : 0;
        u128 lim = hi - x;
        __m128i rx = RX[i];
        for (; j < nY && Y[j] < lim; j++) vec_push(V, x + Y[j], radd(rx, RY[j]));
    }
}
static __thread vec_t TU, TV;

/* ===================================================================================
 * Bit rows. The row builder below (compute_masks, radix4_cyc, build_fast2 and the ring
 * tables) is taken from the bit-parallel join study (bench1/bench.c), where it reproduces a
 * naive builder exactly; only the ring table is now built for the rings of the stage.
 * =================================================================================== */
typedef struct { int n; int s0[5]; int c[4][3]; } seg4;
typedef struct {
    int q, L, nA, rowstart;
    u8 win[256];                       /* 4 * (4-bit QR window starting at t), t in [0, q+16) */
    seg4 sB, sC;
    unsigned short permB[176], permC[176];
} ringinfo;
static ringinfo RI[KMAX];
static int SUMQ;                       /* rows of all bit rings */

static void make_seg(seg4 *sg, int q, int d) {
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
static void init_rings(void) {
    int rs = 0;
    for (int k = 0; k < NK; k++) {
        ringinfo *ri = &RI[k];
        const int q = KQ[k]; const u8 *sq = QR[F0 + k];
        ri->q = q; ri->L = (q <= 128) ? 7 : 8; ri->nA = (ri->L == 7) ? 3 : 4;
        ri->rowstart = rs; rs += q;
        for (int t = 0; t < q + 16; t++) {
            int w = 0;
            for (int y = 0; y < 4; y++) w |= sq[(t + y) % q] << y;
            ri->win[t] = (u8)(4 * w);
        }
        make_seg(&ri->sB, q, 1 << ri->nA);
        make_seg(&ri->sC, q, 1 << (ri->nA + 2));
        for (int t = 0; t < q + 8; t++) {
            ri->permB[t] = (unsigned short)(32 * ((t * (1 << ri->nA)) % q));
            ri->permC[t] = (unsigned short)(32 * ((t * (1 << (ri->nA + 2))) % q));
        }
    }
    SUMQ = rs;
}

#define LOADU(p) _mm256_loadu_si256((const __m256i *)(p))
#define STOREU(p, v) _mm256_storeu_si256((__m256i *)(p), (v))

/* bit planes of 256 residue bytes: M[b] bit i = bit b of rv[i] */
ALWAYS_INLINE void compute_masks(const u8 *rv, const int L, __m256i *M) {
    unsigned *mm = (unsigned *)M;
    for (int c = 0; c < 8; c++) {
        __m256i x = LOADU(rv + 32 * c);
        if (L == 7) x = _mm256_add_epi8(x, x);
        for (int b = L - 1; b >= 0; b--) {
            mm[8 * b + c] = (unsigned)_mm256_movemask_epi8(x);
            x = _mm256_add_epi8(x, x);
        }
    }
}
ALWAYS_INLINE void radix4_cyc(const u8 *src, u8 *dst, const int sshift, const int q, const unsigned short *perm,
                              __m256i ma, __m256i mb) {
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
/* rows of ring k for 256 v: row s (at dst + s * stride) bit i = [s + rv[i] is a nonzero square mod q] */
static void build_fast2(int k, const __m256i *M, u8 *dst, size_t stride) {
    const ringinfo *ri = &RI[k];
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
    const u8 *w = ri->win;
    if (nA == 3) {
        const __m256i m2 = M[2];
        for (int p = 0; p < 16; p++) { T[0][p] = _mm256_andnot_si256(m2, F[p]); T[1][p] = _mm256_and_si256(m2, F[p]); }
        const u8 *t0 = (const u8 *)T[0], *t1 = (const u8 *)T[1];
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
        const u8 *t0 = (const u8 *)T[0], *t1 = (const u8 *)T[1];
        const u8 *t2 = (const u8 *)T[2], *t3 = (const u8 *)T[3];
        for (int s = 0; s < q; s++)
            X[s] = _mm256_or_si256(
                _mm256_or_si256(LOADU(t0 + 8 * (size_t)w[s]), LOADU(t1 + 8 * (size_t)w[s + 4])),
                _mm256_or_si256(LOADU(t2 + 8 * (size_t)w[s + 8]), LOADU(t3 + 8 * (size_t)w[s + 12])));
    }
    const int sshift = (stride == 32) ? 0 : (stride == 64) ? 1 : 2;
    radix4_cyc((const u8 *)X, (u8 *)Y, 0, q, ri->permB, M[nA], M[nA + 1]);
    radix4_cyc((const u8 *)Y, dst, sshift, q, ri->permC, M[nA + 2], M[nA + 3]);
}

/* ---- the join ---- */
#define BLK 512                        /* v per block */
#define WPB (BLK / 64)                 /* 64-bit words per row */
#define NSLOT 3                        /* blocks kept built at once */
typedef struct {
    u8 *rv[KMAX];                      /* v residues per ring (SoA), padded to whole blocks */
    u64 rvcap;
    u64 *rows[NSLOT]; long blk[NSLOT]; /* rows of a block: (rowstart + s) * WPB + word */
    int rowsq;                         /* SUMQ the rows were allocated for */
    unsigned *bot, *top; u64 ucap;     /* window of every u: TV indices [bot, top) */
} jbuf_t;
static __thread jbuf_t JB;

static void jb_prepare(u64 nv, u64 nu) {
    u64 need = (nv + 2 * BLK) & ~(u64)(BLK - 1);
    if (need > JB.rvcap) {
        for (int k = 0; k < KMAX; k++) { free(JB.rv[k]); JB.rv[k] = aligned_alloc(64, need); }
        JB.rvcap = need;
    }
    if (JB.rowsq < SUMQ || !JB.rows[0]) {
        for (int s = 0; s < NSLOT; s++) {
            free(JB.rows[s]); JB.rows[s] = aligned_alloc(64, (size_t)SUMQ * WPB * 8 + 64);
            if (!JB.rows[s]) { fprintf(stderr, "\nout of memory (rows)\n"); exit(1); }
        }
        JB.rowsq = SUMQ;
    }
    for (int s = 0; s < NSLOT; s++) JB.blk[s] = -1;
    if (nu > JB.ucap) {
        free(JB.bot); free(JB.top);
        JB.bot = malloc(nu * sizeof(unsigned)); JB.top = malloc(nu * sizeof(unsigned)); JB.ucap = nu;
        if (!JB.bot || !JB.top) { fprintf(stderr, "\nout of memory (windows)\n"); exit(1); }
    }
}
/* the slot holding the rows of block b, built if needed (blocks are used from the top down,
   so the slot with the highest block is the one to replace) */
static u64 *block_rows(long b) {
    int free_s = -1, hi_s = 0;
    for (int s = 0; s < NSLOT; s++) {
        if (JB.blk[s] == b) return JB.rows[s];
        if (JB.blk[s] < 0) free_s = s;
        if (JB.blk[s] > JB.blk[hi_s]) hi_s = s;
    }
    int s = free_s >= 0 ? free_s : hi_s;
    u8 *dst = (u8 *)JB.rows[s];
    __m256i M[8];
    for (int k = 0; k < NK; k++)
        for (int h = 0; h < BLK / 256; h++) {
            compute_masks(JB.rv[k] + (size_t)b * BLK + 256 * h, RI[k].L, M);
            build_fast2(k, M, dst + (size_t)RI[k].rowstart * WPB * 8 + 32 * h, WPB * 8);
        }
    JB.blk[s] = b;
    return JB.rows[s];
}

/* residues of the bit rings for one shift jj: (-jj * M) mod q, as bytes */
static __m128i OFFV[4];

#ifdef PROF
#include <x86intrin.h>
enum { P_GU, P_SU, P_GV, P_SV, P_PREP, P_JOIN, P_N };
static unsigned long long PCYC[P_N];
#define PSTAMP(x) unsigned long long x = __rdtsc()
#define PADD(i, d) __atomic_fetch_add(&PCYC[i], (d), __ATOMIC_RELAXED)
#else
#define PSTAMP(x)
#define PADD(i, d)
#endif
static int chunk(u128 U0, u128 U1, acc_t *a) {
    u128 W = HI - LO;
    if (NSIG_ || STOP) return 0;
    PSTAMP(c0);
    gather(LA, RA, nA, LB, RB, nB, U0, U1, &TU);
    PSTAMP(c1);
    vec_sort(&TU, U0, U1 - U0);
    PSTAMP(c2);
    PADD(P_GU, c1 - c0); PADD(P_SU, c2 - c1);
    for (int jj = 0; jj < 4; jj++) {
        u128 T = LO + (u128)jj * MM;
        if (T + W <= U0) continue;                          /* every v would be negative */
        u128 vlo = T > U1 - 1 ? T - (U1 - 1) : 0, vhi = T + W - U0;   /* v in [vlo, vhi) */
        if (vlo >= 2 * MM) continue;
        if (vhi > 2 * MM) vhi = 2 * MM;
        PSTAMP(v0);
        gather(LC, RC, nC, LD, RD, nD, vlo, vhi, &TV);
        PSTAMP(v1); PADD(P_GV, v1 - v0);
        if (!TV.n) continue;
        vec_sort(&TV, vlo, vhi - vlo);
        PSTAMP(v2); PADD(P_SV, v2 - v1);
        u64 nv = TV.n;
        if (nv >= 0xFFFFFFFFull) { fprintf(stderr, "\nchunk too large\n"); exit(1); }
        jb_prepare(nv, TU.n);
        /* v residues, ring by ring */
        { u8 *p[KMAX]; for (int k = 0; k < NK; k++) p[k] = JB.rv[k];
          for (u64 i = 0; i < nv; i++) { const u8 *r = (const u8 *)&TV.r[i]; for (int k = 0; k < NK; k++) p[k][i] = r[k]; }
          for (int k = 0; k < NK; k++) memset(p[k] + nv, 0, (nv + BLK - 1) / BLK * BLK - nv); }
        /* windows: u ascending, the valid v [T - u, T + W - u) slide down (as drum9) */
        u64 top = nv, bot = nv, nu = 0;
        for (u64 i = 0; i < TU.n; i++) {
            u128 u = TU.k[i];
            if (T + W <= u) break;
            u128 lo_v = T > u ? T - u : 0, hi_v = T + W - u;
            while (top > 0 && TV.k[top - 1] >= hi_v) top--;
            if (bot > top) bot = top;
            while (bot > 0 && TV.k[bot - 1] >= lo_v) bot--;
            JB.bot[i] = (unsigned)bot; JB.top[i] = (unsigned)top; nu = i + 1;
        }
        PSTAMP(v3); PADD(P_PREP, v3 - v2);
        u64 pairs = 0;
        for (u64 i = 0; i < nu; i++) {
            if ((i & 4095) == 0 && (NSIG_ || STOP)) return 0;
            u64 b0 = JB.bot[i], b1 = JB.top[i];
            if (b0 >= b1) continue;
            pairs += b1 - b0;
            u128 u = TU.k[i];
            if (!NK) { for (u64 iv = b0; iv < b1; iv++) emit(u + TV.k[iv] - (u128)jj * MM, a); continue; }
            __m128i s = radd(TU.r[i], OFFV[jj]);             /* row of every ring */
            u8 sb[16]; _mm_storeu_si128((__m128i *)sb, s);
            unsigned roff[KMAX];
            for (int k = 0; k < NK; k++) roff[k] = (unsigned)(RI[k].rowstart + sb[k]) * WPB;
            long blo = (long)(b0 / BLK), bhi = (long)((b1 - 1) / BLK);
            for (long b = bhi; b >= blo; b--) {
                const u64 *R = block_rows(b);
                u64 vb = (u64)b * BLK;
                u64 a0 = b0 > vb ? b0 - vb : 0, a1 = b1 - vb < BLK ? b1 - vb : BLK;   /* [a0, a1) in block */
                for (u64 w = a0 >> 6; w <= (a1 - 1) >> 6; w++) {
                    u64 x = R[roff[0] + w];
                    for (int k = 1; k < NK; k++) x &= R[roff[k] + w];
                    if (w == a0 >> 6) x &= ~0ull << (a0 & 63);
                    if (w == (a1 - 1) >> 6) x &= ~0ull >> (63 - ((a1 - 1) & 63));
                    while (x) {
                        u64 iv = vb + 64 * w + (u64)__builtin_ctzll(x);
                        x &= x - 1;
                        emit(u + TV.k[iv] - (u128)jj * MM, a);
                    }
                }
            }
        }
        a->matches += pairs;
        PSTAMP(v4); PADD(P_JOIN, v4 - v3);
    }
    return 1;
}

static int stage_lo, stage_hi;
static char WTAG[160];   /* window mode: "<LO>_<HI>", else empty */

static void on_signal(int sig) { (void)sig; if (++NSIG_ >= 2) _exit(130); }
static void u128_str(u128 v, char *out) {
    char b[64]; int i = 63; b[i] = 0;
    if (!v) { strcpy(out, "0"); return; }
    while (v) { b[--i] = '0' + (int)(v % 10); v /= 10; }
    strcpy(out, b + i);
}
static u128 str_u128(const char *s) { u128 v = 0; while (*s >= '0' && *s <= '9') v = v * 10 + (u128)(*s++ - '0'); return v; }
/* format "drum-ckpt 2" (drum9), plus a last line nonsq=<count> that drum9 does not read */
static void ckpt_save(const char *path, const char *head, int complete, u128 best, u64 surv, u64 matches,
                      u64 nonsq, const unsigned char *dn, u64 nch) {
    char tmp[300], bs[64]; snprintf(tmp, sizeof tmp, "%s.tmp", path); u128_str(best, bs);
    FILE *f = fopen(tmp, "w"); if (!f) { perror("checkpoint"); return; }
    fprintf(f, "%s\ncomplete=%d\nbest=%s\nsurv=%llu\nmatches=%llu\n", head, complete, bs,
            (unsigned long long)surv, (unsigned long long)matches);
    for (u64 i = 0; i < nch; i += 4) {
        int v = 0; for (int k = 0; k < 4 && i + k < nch; k++) v |= (dn[i + k] ? 1 : 0) << k;
        fputc("0123456789abcdef"[v], f);
    }
    fputc('\n', f);
    fprintf(f, "nonsq=%llu\n", (unsigned long long)nonsq);
    if (fflush(f) == 0 && fclose(f) == 0) rename(tmp, path); else perror("checkpoint");
}
static void progress_log(const char *what, const char *tag, u64 done, u64 nch, double secs, u128 best,
                         u64 surv, u64 nonsq, u64 matches, double ptot) {
    FILE *lg = fopen("drum_progress.log", "a"); if (!lg) return;
    char bs[64]; u128_str(best, bs);
    time_t t = time(NULL); char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t));
    fprintf(lg, "%s  drum10 %-11s %s  chunks %llu/%llu (%.4f %%)  matches %.4e (%.4f %% of %.4e)  this run %.0f s"
                "  survivors %llu  non-squares %llu  least non-square %s\n",
            ts, what, tag, (unsigned long long)done, (unsigned long long)nch, 100.0 * done / nch,
            (double)matches, 100.0 * matches / ptot, ptot, secs,
            (unsigned long long)surv, (unsigned long long)nonsq, best ? bs : "none");
    fclose(lg);
}
static void result_line(const char *tag, u128 N, u64 c) {
    FILE *lg = fopen("drum_results.log", "a"); if (!lg) return;
    char bs[64]; u128_str(N, bs);
    time_t t = time(NULL); char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t));
    fprintf(lg, "%s  drum10  %s  non-square survivor %s  (chunk %llu)\n", ts, tag, bs, (unsigned long long)c);
    fclose(lg);
}
static int ckpt_load(const char *path, const char *head, int *complete, u128 *best, u64 *surv, u64 *matches,
                     u64 *nonsq, unsigned char *dn, u64 nch) {
    FILE *f = fopen(path, "r"); if (!f) return 0;
    size_t cap = nch / 4 + 1024; char *line = malloc(cap);
    int ok = 0;
    if (line && fgets(line, (int)cap, f) && strncmp(line, head, strlen(head)) == 0 && line[strlen(head)] == '\n') {
        char bs[80]; unsigned long long a, b, c;
        if (fscanf(f, "complete=%d\nbest=%70s\nsurv=%llu\nmatches=%llu\n", complete, bs, &a, &b) == 4) {
            *best = str_u128(bs); *surv = a; *matches = b;
            if (fgets(line, (int)cap, f) && strlen(line) >= (nch + 3) / 4) {
                for (u64 i = 0; i < nch; i++) {
                    char ch = line[i / 4]; int v = ch <= '9' ? ch - '0' : ch - 'a' + 10;
                    dn[i] = (v >> (i % 4)) & 1;
                }
                ok = 1;
                if (fscanf(f, "nonsq=%llu", &c) == 1) *nonsq = c;
                else if (!*best) *nonsq = 0;          /* a drum9 file: no non-square found so far */
                else { *nonsq = 1; fprintf(stderr, "  (drum9 checkpoint with a non-square: count from it is a lower bound)\n"); }
            }
        }
    }
    fclose(f); free(line);
    if (!ok) fprintf(stderr, "  checkpoint %s belongs to another run or is damaged, not used\n", path);
    return ok;
}

static double BENCH = 0;
static u64 gcd64(u64 a, u64 b) { while (b) { u64 t = a % b; a = b; b = t; } return a; }
static u64 perm_k(u64 n) { if (n < 3) return 1; u64 k = (u64)(n * 0.6180339887) | 1; while (gcd64(k, n) != 1) k += 2; return k % n ? k % n : 1; }
static inline u64 scramble(u64 x, u64 n, u64 k) { return BENCH ? (u64)(((u128)x * k) % n) : x; }

static u128 stage(u128 lo, u128 hi, int np, int threads, int hlog, int slog, u64 *surv, u64 *matches, char *info) {
    double tsetup = omp_get_wtime();
    double best = 1e300; int bq = -1;
    { long double M = 8, all = 1;
      for (int nq = 0; nq < np; nq++) {
          M *= PR[nq]; all *= (PR[nq] - 1) / 2;
          if (M < (long double)hi) continue;
          if (M > ldexpl(1, 124)) break;
          long double cap = ldexpl(1, hlog + slog);
          long double side = sqrtl(all); if (2 * side > cap) continue;
          long double m = (long double)(hi - lo) * all / M;
          double cost = (double)(side * 2 * 13 + side / 2 * 4 * 13 + m * 1);
          if (cost < best) { best = cost; bq = nq; }
      } }
    if (getenv("DRUM_Q")) { int fq = atoi(getenv("DRUM_Q")); for (int j = 0; j < np; j++) if (PR[j] == fq) bq = j; }
    if (bq < 0) { fprintf(stderr, "no drum fits 2^%d with p=%d (raise p or memory)\n", stage_hi, PR[np - 1]); exit(1); }
    int nq = bq + 1;
    u128 M = 8; for (int j = 0; j < nq; j++) M *= PR[j];
    MM = M; LO = lo; HI = hi; F0 = nq; F1 = np;
    long double all = 1; for (int j = 0; j < nq; j++) all *= (PR[j] - 1) / 2;
    long double tL = 2 * sqrtl(all), sL = 1, sR = 1;
    int side[NPR];
    for (int j = nq - 1; j >= 0; j--) {
        long double k = (PR[j] - 1) / 2;
        if (sL * k <= tL) { side[j] = 0; sL *= k; } else { side[j] = 1; sR *= k; }
    }
    int qa[NPR], ja[NPR], na = 0, qb[NPR], jb[NPR], nb = 0, qc[NPR], jc[NPR], nc = 0, qd[NPR], jd[NPR], nd = 0;
    long double hA = 1, hC = 1;
    qa[na] = 8; ja[na++] = -1;
    for (int j = 0; j < nq; j++) {
        long double k = (PR[j] - 1) / 2;
        if (side[j] == 0) {
            if (hA * k <= ldexpl(1, hlog)) { hA *= k; qa[na] = PR[j]; ja[na++] = j; }
            else { qb[nb] = PR[j]; jb[nb++] = j; }
        } else {
            if (hC * k <= ldexpl(1, hlog)) { hC *= k; qc[nc] = PR[j]; jc[nc++] = j; }
            else { qd[nd] = PR[j]; jd[nd++] = j; }
        }
    }
    LA = sums(qa, ja, na, M, &nA); LB = sums(qb, jb, nb, M, &nB);
    LC = sums(qc, jc, nc, M, &nC); LD = sums(qd, jd, nd, M, &nD);
    /* bit rings: the first funnel rings, at most KMAX, each q <= QMAX */
    NK = 0; while (NK < KMAX && F0 + NK < F1 && PR[F0 + NK] <= QMAX) KQ[NK] = PR[F0 + NK], NK++;
    if (getenv("NK_MAX")) { int m = atoi(getenv("NK_MAX")); if (m >= 1 && m < NK) NK = m; }
    { u8 qb8[16], q18[16]; for (int k = 0; k < 16; k++) { qb8[k] = k < NK ? (u8)KQ[k] : 1; q18[k] = qb8[k] - 1; }
      QV = _mm_loadu_si128((const __m128i *)qb8); QV1 = _mm_loadu_si128((const __m128i *)q18); }
    init_rings();
    for (int jj = 0; jj < 4; jj++) {
        u8 o[16] = {0};
        for (int k = 0; k < NK; k++) { u64 q = KQ[k]; u64 mq = (u64)(M % q); o[k] = (u8)((q - (jj * mq) % q) % q); }
        OFFV[jj] = _mm_loadu_si128((const __m128i *)o);
    }
    RA = pack_res(LA, nA); RB = pack_res(LB, nB); RC = pack_res(LC, nC); RD = pack_res(LD, nD);
    sprintf(info, "drum to %d (A %.0e B %.0e C %.0e D %.0e = %.1e states), %d bit rings", PR[nq - 1],
            (double)nA, (double)nB, (double)nC, (double)nD, (double)nA * nB * nC * nD, NK);
    fprintf(stderr, "\r  [2^%d .. 2^%d]  %s\n", stage_lo, stage_hi, info);
    /* expected drum matches of the stage: N in [lo, hi) with N = 1 mod 8 and a nonzero square
       mod every drum ring */
    long double ptot = (long double)(hi - lo) / 8;
    for (int j = 0; j < nq; j++) ptot *= (long double)((PR[j] - 1) / 2) / PR[j];
    /* chunks of the u range [0, 2M): exactly as drum9, so that its checkpoints carry over */
    int use_ck = stage_hi >= 60 && !getenv("NO_CKPT");
    u64 nch = use_ck ? 4096 : (u64)threads * 64;
    { long double per = (long double)(getenv("CHUNK_U") ? atof(getenv("CHUNK_U")) : 4194304.0);
      long double ucount = (long double)nA * nB;
      if (ucount / nch > per) nch = (u64)(ucount / per); }
    u64 c_from = 0, c_to = nch;
    if (getenv("CHUNK_RANGE")) {
        unsigned long long x, y;
        if (sscanf(getenv("CHUNK_RANGE"), "%llu:%llu", &x, &y) == 2 && x < y && y <= nch) { c_from = x; c_to = y; use_ck = 0; }
        else { fprintf(stderr, "CHUNK_RANGE=a:b with a < b <= %llu\n", (unsigned long long)nch); exit(1); }
    }
    u128 step = (2 * M) / nch + 1;
    if (getenv("LOCATE")) {                           /* tests: the chunk that holds N */
        u128 N = str_u128(getenv("LOCATE")), part[2] = {0, 0};
        int *qs[2] = {qa, qb}, *js[2] = {ja, jb}, ns[2] = {na, nb};
        for (int t = 0; t < 2; t++)
            for (int i = 0; i < ns[t]; i++) {
                int q = qs[t][i]; u128 Mq = M / q; u128 e = mulmod(Mq, inv_mod((u64)(Mq % q), q), M);
                u64 r = (u64)(N % (u128)q);
                if (q == 8 ? r != 1 : !QR[js[t][i]][r]) { fprintf(stderr, "N is not in an allowed class (q=%d)\n", q); exit(1); }
                part[t] = (part[t] + mulmod(e, q == 8 ? 1 : r, M)) % M;
            }
        u128 u = part[0] + part[1];
        printf("LOCATE chunk=%llu of %llu\n", (unsigned long long)(u / step), (unsigned long long)nch);
        exit(0);
    }
    u128 bestN = 0; u64 S = 0, Mt = 0, NS = 0, done = 0;
    double t0 = omp_get_wtime(), tlast = t0, setup = t0 - tsetup;
    u64 PK = perm_k(nch);
    unsigned char *dn = calloc(nch, 1);
    char ckpath[256], head[256];
    if (WTAG[0]) {
        snprintf(ckpath, sizeof ckpath, "drum_p%d_w%s.ckpt", PR[np - 1], WTAG);
        snprintf(head, sizeof head, "drum-ckpt 2 p=%d window=%s nq=%d A=%llu B=%llu C=%llu D=%llu nch=%llu",
                 PR[np - 1], WTAG, nq, (unsigned long long)nA, (unsigned long long)nB,
                 (unsigned long long)nC, (unsigned long long)nD, (unsigned long long)nch);
    } else {
        snprintf(ckpath, sizeof ckpath, "drum_p%d_e%d.ckpt", PR[np - 1], stage_lo);
        snprintf(head, sizeof head, "drum-ckpt 2 p=%d lo=2^%d hi=2^%d nq=%d A=%llu B=%llu C=%llu D=%llu nch=%llu",
                 PR[np - 1], stage_lo, stage_hi, nq, (unsigned long long)nA, (unsigned long long)nB,
                 (unsigned long long)nC, (unsigned long long)nD, (unsigned long long)nch);
    }
    if (use_ck) {
        int complete = 0;
        if (ckpt_load(ckpath, head, &complete, &bestN, &S, &Mt, &NS, dn, nch)) {
            for (u64 i = 0; i < nch; i++) done += dn[i];
            if (complete) {
                fprintf(stderr, "\r  [2^%d .. 2^%d]  read from %s (stage already finished)\n", stage_lo, stage_hi, ckpath);
                free(dn); free(LA); free(LB); free(LC); free(LD); free(RA); free(RB); free(RC); free(RD);
                *surv = S; *matches = Mt; return bestN;
            }
            fprintf(stderr, "\r  [2^%d .. 2^%d]  resuming from %s: %llu of %llu chunks, %.2f %% of the matches done\n",
                    stage_lo, stage_hi, ckpath, (unsigned long long)done, (unsigned long long)nch,
                    (double)(100.0L * Mt / ptot));
        }
    }
    u64 done0 = done, Mt0 = Mt;
    char tag[200];
    if (WTAG[0]) snprintf(tag, sizeof tag, "p=%d window %s", PR[np - 1], WTAG);
    else snprintf(tag, sizeof tag, "p=%d stage 2^%d..2^%d", PR[np - 1], stage_lo, stage_hi);
    double tsave = omp_get_wtime();
    #pragma omp parallel num_threads(threads)
    {
        nslist_t nsl; NSL = &nsl;
        #pragma omp for schedule(dynamic, 1)
        for (u64 cc = c_from; cc < c_to; cc++) {
            if (STOP || NSIG_) continue;
            u64 c = (c_from == 0 && c_to == nch) ? scramble(cc, nch, PK) : cc;
            if (dn[c]) continue;
            u128 U0 = step * c, U1 = U0 + step; if (U1 > 2 * M) U1 = 2 * M;
            acc_t ca = {0, 0, 0, 0}; nsl.n = 0;
            if (U0 < U1 && !chunk(U0, U1, &ca)) continue;   /* interrupted: not counted */
            #pragma omp critical
            {
                S += ca.surv; Mt += ca.matches; NS += ca.nonsq;
                if (ca.best && (!bestN || ca.best < bestN)) bestN = ca.best;
                for (int t = 0; t < nsl.n; t++) {
                    char bs[64]; u128_str(nsl.N[t], bs);
                    fprintf(stderr, "\n  non-square survivor %s (chunk %llu)\n", bs, (unsigned long long)c);
                    result_line(tag, nsl.N[t], c);
                }
                dn[c] = 1; done++;
                double now = omp_get_wtime();
                if (BENCH && now - t0 > BENCH) STOP = 1;
                if (now - tlast > 2.0) {
                    double f = (double)((long double)Mt / ptot), el = now - t0;
                    double rate = (double)(Mt - Mt0) / el;
                    fprintf(stderr, "\r  [2^%d .. 2^%d]  matches %6.2f%%  chunks %5.1f%%  %6.0fs  ETA %7.0fs   ",
                            stage_lo, stage_hi, 100 * f, 100.0 * done / nch, el,
                            rate > 0 ? (double)(ptot - Mt) / rate : 0.0);
                    tlast = now;
                }
                if (use_ck && now - tsave > 60) { ckpt_save(ckpath, head, 0, bestN, S, Mt, NS, dn, nch); tsave = now; }
            }
        }
    }
    double work = omp_get_wtime() - t0;
#ifdef PROF
    { double all = 0; for (int i = 0; i < P_N; i++) all += PCYC[i];
      const char *nm[P_N] = { "gather u", "sort u", "gather v", "sort v", "residues+windows", "join (rows, AND, emit)" };
      for (int i = 0; i < P_N; i++) printf("PROF %-24s %5.1f %%  %.2f cycles per match\n", nm[i], 100 * PCYC[i] / all, PCYC[i] / (double)(Mt - Mt0));
    }
#endif
    if (c_from != 0 || c_to != nch) {
        char bs[64]; u128_str(bestN, bs);
        printf("CHUNKS %llu:%llu  matches=%llu  survivors=%llu  nonsq=%llu  best=%s  time=%.2fs\n",
               (unsigned long long)c_from, (unsigned long long)c_to, (unsigned long long)Mt,
               (unsigned long long)S, (unsigned long long)NS, bs, work);
        exit(0);
    }
    if (BENCH) {
        if (use_ck) {
            ckpt_save(ckpath, head, done == nch, bestN, S, Mt, NS, dn, nch);
            progress_log("bench", tag, done, nch, work, bestN, S, NS, Mt, (double)ptot);
        }
        double f = (double)(Mt - Mt0) / (double)ptot;
        printf("BENCH stage=2^%d..2^%d  setup=%.2fs  work=%.2fs  chunks=%llu  matches=%.4e (%.4f%%)  "
               "rate=%.3e matches/s  projected_stage=%.1fs\n",
               stage_lo, stage_hi, setup, work, (unsigned long long)(done - done0), (double)(Mt - Mt0), 100 * f,
               (Mt - Mt0) / work, setup + (f > 0 ? work / f : 1e30));
        fflush(stdout); exit(0);
    }
    if (use_ck) {
        if (NSIG_) {
            ckpt_save(ckpath, head, 0, bestN, S, Mt, NS, dn, nch);
            progress_log("interrupted", tag, done, nch, work, bestN, S, NS, Mt, (double)ptot);
            fprintf(stderr, "\n  interrupted: %llu of %llu chunks saved in %s; run the same command to resume\n",
                    (unsigned long long)done, (unsigned long long)nch, ckpath);
            exit(130);
        }
        ckpt_save(ckpath, head, 1, bestN, S, Mt, NS, dn, nch);
        progress_log("finished", tag, done, nch, work, bestN, S, NS, Mt, (double)ptot);
        FILE *lg = fopen("drum_results.log", "a");
        if (lg) { char bs[64]; u128_str(bestN, bs);
                  fprintf(lg, "%s finished (drum10)  %.1fs this run  matches %llu  survivors %llu  non-squares %llu"
                              "  squares %llu  least non-square %s\n", tag, work, (unsigned long long)Mt,
                          (unsigned long long)S, (unsigned long long)NS, (unsigned long long)(S - NS), bestN ? bs : "none");
                  fclose(lg); }
    }
    free(dn);
    free(LA); free(LB); free(LC); free(LD); free(RA); free(RB); free(RC); free(RD);
    *surv = S; *matches = Mt;
    return bestN;
}

int main(int argc, char **argv) {
    init_primes();
    if (getenv("BENCH")) BENCH = atof(getenv("BENCH"));
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal);
    int p = argc > 1 ? atoi(argv[1]) : 199;
    int threads = argc > 2 ? atoi(argv[2]) : omp_get_max_threads();
    int e0 = argc > 3 ? atoi(argv[3]) : 0;
    int hlog = argc > 4 ? atoi(argv[4]) : 16;
    int slog = argc > 5 ? atoi(argv[5]) : 26;
    int np = 0; while (np < NPR && PR[np] <= p) np++;
    for (int j = 0; j < NPR; j++) { u128 t = ((u128)1 << 64) % PR[j]; R64[j] = (u64)t; }
    double t0 = omp_get_wtime();
    u128 lo = 1, hi = 1 << 10, found = 0; u64 surv, matches;
    if (e0 >= 10) { lo = (u128)1 << e0; hi = lo * 2; }
    char info[256];
    if (argc > 7) {
        lo = str_u128(argv[6]); hi = str_u128(argv[7]);
        if (hi <= lo) { fprintf(stderr, "window: need LO < HI\n"); return 1; }
        snprintf(WTAG, sizeof WTAG, "%s_%s", argv[6], argv[7]);
        stage_lo = (int)log2l((long double)lo); stage_hi = (int)ceill(log2l((long double)hi));
        found = stage(lo, hi, np, threads, hlog, slog, &surv, &matches, info);
        fprintf(stderr, "\r  window done in %.1fs, %s, out of drum %.2e, survivors %llu\n",
                omp_get_wtime() - t0, info, (double)matches, (unsigned long long)surv);
        printf("p=%d  window [%s, %s)  least non-square candidate=", p, argv[6], argv[7]);
        if (found) print128(found); else fputs("none", stdout);
        printf("  matches=%llu  survivors=%llu  time=%.2fs  threads=%d\n", (unsigned long long)matches,
               (unsigned long long)surv, omp_get_wtime() - t0, threads);
        return 0;
    }
    while (!found) {
        stage_lo = (int)(log2l((long double)lo) + 0.5); stage_hi = (int)(log2l((long double)hi) + 0.5);
        double ts = omp_get_wtime();
        found = stage(lo, hi, np, threads, hlog, slog, &surv, &matches, info);
        if (stage_hi >= 30)
            fprintf(stderr, "\r  [2^%d .. 2^%d]  done in %.1fs, %s, out of drum %.2e, survivors %llu%s\n",
                    stage_lo, stage_hi, omp_get_wtime() - ts, info, (double)matches,
                    (unsigned long long)surv, found ? "  -> found" : "");
        if (!found) { lo = hi; hi *= 2; }
    }
    double dt = omp_get_wtime() - t0;
    printf("p=%d  L_p=", p); print128(found);
    printf("  time=%.2fs  searched up to 2^%d  threads=%d%s\n", dt,
           (int)(log2l((long double)hi) + 0.5), threads, e0 >= 10 ? "  (started at 2^e0)" : "");
    return 0;
}
