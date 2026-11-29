// Independent check of N2: count n in [A,B) coprime to all primes <= 379 (incl. 2)
// Method 1: Legendre phi recursion (exact). Method 2: plain segmented sieve on sub-ranges.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
typedef unsigned long long u64;
static int pr[100], np;
#define PIMAX 150000
static int PI[PIMAX+1];
#define C 6
static int tab6[30031];
static u64 nodes;
static u64 phi(u64 x, int a) {
    nodes++;
    if (a == C) return (x / 30030) * 5760 + tab6[x % 30030];
    if (x < (u64)pr[a] * pr[a]) {
        if (x < 1) return 0;
        int pix = PI[x]; return 1 + (pix > a ? pix - a : 0);
    }
    u64 s = phi(x, C);
    for (int i = C; i < a; i++) s -= phi(x / pr[i], i);
    return s;
}
// brute force for validation
static u64 brute(u64 lo, u64 hi, int a) { // count n in [lo,hi) coprime to first a primes
    u64 c = 0;
    for (u64 n = lo; n < hi; n++) { int ok = 1; for (int i = 0; i < a; i++) if (n % pr[i] == 0) { ok = 0; break; } c += ok; }
    return c;
}
// segmented sieve on odd numbers in [lo,hi)
static u64 sieve_count(u64 lo, u64 hi, int a) {
    const u64 BLK = 1u << 19; // odd numbers per block
    unsigned char *s = malloc(BLK);
    u64 cnt = 0;
    u64 first = lo | 1; // first odd >= lo
    for (u64 base = first; base < hi; base += 2 * BLK) {
        u64 n = BLK; if (base + 2 * n > hi + 1) n = (hi - base + 1) / 2; // odd numbers base, base+2, ... < hi
        memset(s, 1, n);
        for (int i = 1; i < a; i++) {
            u64 q = pr[i];
            u64 r = base % q; // need smallest j>=0 with base+2j == 0 mod q
            u64 j = (r == 0) ? 0 : ((q - r) % 2 == 0 ? (q - r) / 2 : (2 * q - r) / 2);
            for (; j < n; j += q) s[j] = 0;
        }
        for (u64 j = 0; j < n; j++) cnt += s[j];
    }
    free(s);
    return cnt;
}
int main(int argc, char **argv) {
    // primes up to 400
    static char comp[PIMAX+1];
    for (int i = 2; i <= PIMAX; i++) { if (!comp[i]) { if (i < 400) pr[np++] = i; for (long j = (long)i * i; j <= PIMAX; j += i) comp[j] = 1; } PI[i] = PI[i-1] + !comp[i]; }
    int a = 0; while (pr[a] <= 379) a++; // a = number of primes <= 379
    for (int r = 0; r <= 30030; r++) { int ok = (r > 0); for (int i = 0; i < C && ok; i++) if (r % pr[i] == 0) ok = 0; tab6[r] = (r ? tab6[r-1] : 0) + ok; }
    printf("a=%d p_a=%d p_{a+1}=%d\n", a, pr[a-1], pr[a]);
    // validation of phi vs brute on small x
    u64 xs[] = {1, 2, 378, 379, 383, 146688, 146689, 1000003, 12345678};
    for (unsigned i = 0; i < sizeof xs / sizeof *xs; i++) {
        u64 b = brute(1, xs[i] + 1, a), p = phi(xs[i], a);
        if (b != p) { printf("MISMATCH x=%llu brute=%llu phi=%llu\n", xs[i], b, p); return 1; }
    }
    printf("phi validated against brute force on small x\n");
    u64 A = strtoull(argv[1],0,10), B = strtoull(argv[2],0,10); printf("phi count [%llu,%llu) = %llu\n", A, B, phi(B-1,a)-phi(A-1,a)); return 0;
    clock_t t0 = clock(); nodes = 0;
    u64 pB = phi(B - 1, a), pA = phi(A - 1, a);
    printf("phi(B-1)=%llu phi(A-1)=%llu  COUNT=%llu  nodes=%llu  %.2fs\n", pB, pA, pB - pA, nodes, (double)(clock() - t0) / CLOCKS_PER_SEC);
    // sub-range cross-checks: phi difference vs own sieve
    u64 subs[][2] = {{A, A + 2000000000ULL}, {3300000000001ULL, 3302000000001ULL}, {B - 2000000000ULL, B}, {3456789012345ULL, 3456789012345ULL + 1500000000ULL}};
    for (unsigned i = 0; i < 4; i++) {
        t0 = clock();
        u64 s = sieve_count(subs[i][0], subs[i][1], a);
        u64 p = phi(subs[i][1] - 1, a) - phi(subs[i][0] - 1, a);
        printf("sub [%llu,%llu): sieve=%llu phi=%llu %s  %.2fs\n", subs[i][0], subs[i][1], s, p, s == p ? "OK" : "MISMATCH", (double)(clock() - t0) / CLOCKS_PER_SEC);
    }
    return 0;
}
