/* tbuild.c - verify the row builders against the naive builder and time them. */
#include "build.h"

static uint8_t *rowsA, *rowsB, *scr;
static double core_ghz;

NOINL void run_r4(int k, int mode, size_t stride, size_t TB)
{
    uint32_t pl[NR][64] __attribute__((aligned(32)));
    for (size_t c0 = 0; c0 < NV; c0 += 256) {
        for (int j = 0; j < k; j++) build_planes(rv[j] + c0, pl[j]);
        for (int j = 0; j < k; j++)
            build_ring_r4(j, pl[j], rowsA + (size_t)ROWBASE[j] * stride, stride, mode, TB, scr);
    }
}
NOINL void run_r4_ring(int j)                      /* one ring only, L1 destination */
{
    uint32_t pl[64] __attribute__((aligned(32)));
    for (size_t c0 = 0; c0 < NV; c0 += 256) {
        build_planes(rv[j] + c0, pl);
        build_ring_r4(j, pl, rowsA, 32, 0, 0, scr);
    }
}
NOINL void run_r4c(int k, int mode, size_t stride, size_t TB)
{
    uint32_t pl[NR][64] __attribute__((aligned(32)));
    for (size_t c0 = 0; c0 < NV; c0 += 256) {
        for (int j = 0; j < k; j++) build_planes(rv[j] + c0, pl[j]);
        for (int j = 0; j < k; j++)
            build_ring_r4c(j, pl[j], rowsA + (size_t)ROWBASE[j] * stride, stride, mode, TB, scr);
    }
}
NOINL void run_r4c_ring(int j)
{
    uint32_t pl[64] __attribute__((aligned(32)));
    for (size_t c0 = 0; c0 < NV; c0 += 256) {
        build_planes(rv[j] + c0, pl);
        build_ring_r4c(j, pl, rowsA, 32, 0, 0, scr);
    }
}
NOINL void run_bin(int k)
{
    uint32_t pl[NR][64] __attribute__((aligned(32)));
    for (size_t c0 = 0; c0 < NV; c0 += 256) {
        for (int j = 0; j < k; j++) build_planes(rv[j] + c0, pl[j]);
        for (int j = 0; j < k; j++) build_ring_bin(j, pl[j], rowsA + (size_t)ROWBASE[j] * 32, 32);
    }
}
NOINL void run_planes(int k)
{
    uint32_t pl[NR][64] __attribute__((aligned(32)));
    uint32_t acc = 0;
    for (size_t c0 = 0; c0 < NV; c0 += 256) {
        for (int j = 0; j < k; j++) build_planes(rv[j] + c0, pl[j]);
        acc += pl[0][0] + pl[k - 1][63];
    }
    rowsA[0] = (uint8_t)acc;
}
NOINL void run_naive(int k, size_t nslice)
{
    for (size_t c0 = 0; c0 < 256 * nslice; c0 += 256)
        for (int j = 0; j < k; j++) build_ring_naive(j, rv[j] + c0, rowsA + (size_t)ROWBASE[j] * 32, 32);
}

#define TIME(label, call, entries_rings)                                                      \
    do {                                                                                      \
        double best = 1e30, worst = 0;                                                        \
        for (int rep = 0; rep < 7; rep++) {                                                   \
            double t0 = now_ns(); call; double t = now_ns() - t0;                             \
            if (t < best) best = t;                                                           \
            if (t > worst) worst = t;                                                         \
        }                                                                                     \
        double per = best / (double)(entries_rings);                                          \
        printf("%-34s %8.4f ns/entry-ring  %7.3f cyc/entry-ring  (spread max/min %.3f)\n",    \
               label, per, per * core_ghz, worst / best);                                     \
    } while (0)

int main(void)
{
    gen_data(20261116);
    build_init();
    rowsA = xalloc(1 << 20); rowsB = xalloc(1 << 20); scr = xalloc(SCR_BYTES);
    core_ghz = calib_core_ghz();
    printf("core clock (imul chain): %.3f GHz\n", core_ghz);

    /* ---- verification ---- */
    uint64_t bad = 0, checked = 0;
    uint32_t pl[64] __attribute__((aligned(32)));
    for (int it = 0; it < 300; it++) {
        size_t c0 = (size_t)(rng() % (NV / 256)) * 256;
        for (int j = 0; j < NR; j++) {
            const int q = Q[j];
            build_ring_naive(j, rv[j] + c0, rowsB, 32);
            build_planes(rv[j] + c0, pl);
            memset(rowsA, 0xAA, 8192);
            build_ring_r4(j, pl, rowsA, 32, 0, 0, scr);
            bad += memcmp(rowsA, rowsB, (size_t)q * 32) != 0;
            memset(rowsA, 0xAA, 8192);
            build_ring_bin(j, pl, rowsA, 32);
            bad += memcmp(rowsA, rowsB, (size_t)q * 32) != 0;
            memset(rowsA, 0xAA, 8192);
            build_ring_r4c(j, pl, rowsA, 32, 0, 0, scr);
            bad += memcmp(rowsA, rowsB, (size_t)q * 32) != 0;
            memset(rowsA, 0xAA, 32768);
            build_ring_r4c(j, pl, rowsA + 64, 128, 0, 0, scr);
            for (int s = 0; s < q; s++) bad += memcmp(rowsA + 64 + 128 * s, rowsB + 32 * s, 32) != 0;
            memset(rowsA, 0xAA, 16384);
            build_ring_r4c(j, pl, rowsA, 0, 1, 4096, scr);
            for (int s = 0; s < q; s++)
                bad += memcmp(rowsA + 16 * s, rowsB + 32 * s, 16) != 0 ||
                       memcmp(rowsA + 4096 + 16 * s, rowsB + 32 * s + 16, 16) != 0;
            memset(rowsA, 0xAA, 16384);
            build_ring_r4c(j, pl, rowsA, 0, 2, 2048, scr);
            for (int s = 0; s < q; s++)
                for (int c = 0; c < 4; c++)
                    bad += memcmp(rowsA + 2048 * c + 8 * s, rowsB + 32 * s + 8 * c, 8) != 0;
            checked += 4;
            /* strided destination (as for nB=1024, vector 2 of 4) */
            memset(rowsA, 0xAA, 32768);
            build_ring_r4(j, pl, rowsA + 64, 128, 0, 0, scr);
            for (int s = 0; s < q; s++) bad += memcmp(rowsA + 64 + 128 * s, rowsB + 32 * s, 32) != 0;
            /* mode 1: two 128-bit cell tables */
            memset(rowsA, 0xAA, 16384);
            build_ring_r4(j, pl, rowsA, 0, 1, 4096, scr);
            for (int s = 0; s < q; s++)
                bad += memcmp(rowsA + 16 * s, rowsB + 32 * s, 16) != 0 ||
                       memcmp(rowsA + 4096 + 16 * s, rowsB + 32 * s + 16, 16) != 0;
            /* mode 2: four 64-bit cell tables */
            memset(rowsA, 0xAA, 16384);
            build_ring_r4(j, pl, rowsA, 0, 2, 2048, scr);
            for (int s = 0; s < q; s++)
                for (int c = 0; c < 4; c++)
                    bad += memcmp(rowsA + 2048 * c + 8 * s, rowsB + 32 * s + 8 * c, 8) != 0;
            checked += 5;
        }
    }
    printf("builder verification: %llu ring-slices checked against naive, %llu mismatches -> %s\n",
           (unsigned long long)checked, (unsigned long long)bad, bad ? "FAIL" : "OK");

    /* ---- timing ---- */
    const double ent = (double)NV;
    TIME("B0 naive (64 slices, k=14)", run_naive(14, 64), 64.0 * 256 * 14);
    TIME("planes only k=14", run_planes(14), ent * 14);
    TIME("B1 binary barrel k=14 -> 57KB", run_bin(14), ent * 14);
    TIME("B2 radix-4 k=8  mode0 -> 28KB", run_r4(8, 0, 32, 0), ent * 8);
    TIME("B2 radix-4 k=14 mode0 -> 57KB", run_r4(14, 0, 32, 0), ent * 14);
    TIME("B2 radix-4 k=14 mode0 stride128", run_r4(14, 0, 128, 0), ent * 14);
    TIME("B2 radix-4 k=14 mode1 (2x128)", run_r4(14, 1, 16, 28544), ent * 14);
    TIME("B2 radix-4 k=14 mode2 (4x64)", run_r4(14, 2, 8, 14272), ent * 14);
    TIME("B3 chain  k=8  mode0 -> 28KB", run_r4c(8, 0, 32, 0), ent * 8);
    TIME("B3 chain  k=14 mode0 -> 57KB", run_r4c(14, 0, 32, 0), ent * 14);
    TIME("B3 chain  k=14 mode0 stride64", run_r4c(14, 0, 64, 0), ent * 14);
    TIME("B3 chain  k=14 mode0 stride128", run_r4c(14, 0, 128, 0), ent * 14);
    TIME("B3 chain  k=14 mode1 (2x128)", run_r4c(14, 1, 16, 28544), ent * 14);
    TIME("B3 chain  k=14 mode2 (4x64)", run_r4c(14, 2, 8, 14272), ent * 14);
    for (int j = 0; j < NR; j += 13) {
        char lab[64];
        snprintf(lab, sizeof lab, "B3 chain ring q=%d only", Q[j]);
        TIME(lab, run_r4c_ring(j), ent);
    }
    for (int j = 0; j < NR; j += 13) {
        char lab[64];
        snprintf(lab, sizeof lab, "B2 radix-4 ring q=%d only", Q[j]);
        TIME(lab, run_r4_ring(j), ent);
    }
    return bad != 0;
}
