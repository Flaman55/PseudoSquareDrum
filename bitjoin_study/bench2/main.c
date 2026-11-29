/* main.c - driver: K0 scalar baseline, scalar reference, K3 / K4 bit-parallel kernels.
 * usage: taskset -c 2 ./bench [w ...]      env: REPS (default 5), KSEL (substring filter), SEED */
#include "k3.h"
#include "k4.h"

typedef void (*kfn)(uint64_t, kres_t *);
typedef struct { const char *name; kfn fn, fn_sink; int nB, k; long hot; const char *note; } var_t;

#define K3B(NAME, NB, K, KZ, PF, I32, QM, BLD)                                                    \
    NOINL void NAME(uint64_t Wk, kres_t *o) { k3_big(NB, K, KZ, PF, I32, QM, 0, BLD, Wk, o); }    \
    NOINL void NAME##_s(uint64_t Wk, kres_t *o) { k3_big(NB, K, KZ, PF, I32, QM, 1, BLD, Wk, o); }
#define K3S(NAME, NB, K, KZ, I32, QM, WP, BLD)                                                    \
    NOINL void NAME(uint64_t Wk, kres_t *o) { k3_small(NB, K, KZ, I32, QM, WP, 0, BLD, Wk, o); }  \
    NOINL void NAME##_s(uint64_t Wk, kres_t *o) { k3_small(NB, K, KZ, I32, QM, WP, 1, BLD, Wk, o); }
#define K3G(NAME, K, S1, S2)                                                                      \
    NOINL void NAME(uint64_t Wk, kres_t *o) { k3_stg(K, S1, S2, 0, 3, Wk, o); }                   \
    NOINL void NAME##_s(uint64_t Wk, kres_t *o) { k3_stg(K, S1, S2, 1, 3, Wk, o); }
#define K4D(NAME, K)                                                                              \
    NOINL void NAME(uint64_t Wk, kres_t *o) { k4_core(K, 0, Wk, o); }                             \
    NOINL void NAME##_s(uint64_t Wk, kres_t *o) { k4_core(K, 1, Wk, o); }

#include "variants.h"

static double core_ghz, tsc_ghz;

static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv)
{
    int reps = getenv("REPS") ? atoi(getenv("REPS")) : 5;
    const char *ksel = getenv("KSEL");
    uint64_t seed = getenv("SEED") ? strtoull(getenv("SEED"), 0, 10) : 20261116ull;
    int ws[16], nw = 0;
    for (int a = 1; a < argc && nw < 16; a++) ws[nw++] = atoi(argv[a]);
    if (!nw) { ws[0] = 500; ws[1] = 2000; ws[2] = 8000; nw = 3; }
    gen_data(seed); build_init(); k3_init(); k4_init();
    core_ghz = calib_core_ghz(); tsc_ghz = calib_tsc_ghz();
    printf("# core clock (imul chain, 3 cyc each): %.3f GHz ; TSC %.3f GHz ; n_u=%u n_v=%u K=2^%d reps=%d seed=%llu\n",
           core_ghz, tsc_ghz, NU, NV, KEYBITS, reps, (unsigned long long)seed);
    printf("# columns: kernel w nB k | ns/pair cyc/pair ratio_to_K0 | build%% surv%% overhang%% | hotKB | spread(max/min) | visits/u-cell cyc/visit | check\n");
    for (int wi = 0; wi < nw; wi++) {
        const int w = ws[wi];
        const uint64_t Wk = (uint64_t)w * (KK / NV);
        const unsigned s0 = w >= 4000 ? 8 : 1;
        res_t ref[4], refs[4], r0;
        uint64_t np, np0, nps;
        double t0 = now_ns();
        ref_run(Wk, 1, ref, &np);
        double tref = now_ns() - t0;
        printf("# w=%d Wk=%llu pairs=%llu (mean window %.1f) ref survivors: k8 %llu k10 %llu k12 %llu k14 %llu ; scalar ref pass %.3f ns/pair\n",
               w, (unsigned long long)Wk, (unsigned long long)np, (double)np / NU, (unsigned long long)ref[0].cnt,
               (unsigned long long)ref[1].cnt, (unsigned long long)ref[2].cnt, (unsigned long long)ref[3].cnt, tref / (double)np);
        if (s0 == 1) { memcpy(refs, ref, sizeof ref); nps = np; } else ref_run(Wk, s0, refs, &nps);
        /* K0 */
        double tk[64], tk0 = 0;
        for (int r = 0; r < reps; r++) { t0 = now_ns(); k0_run(Wk, s0, &r0, &np0); tk[r] = now_ns() - t0; }
        qsort(tk, (size_t)reps, sizeof(double), cmp_d);
        tk0 = tk[0] / (double)np0;
        printf("%-22s %5d %5d %2d | %8.4f %8.4f %8.2f | %5.1f %5.1f %5.1f | %7.1f | %5.3f | - - | %s (u stride %u)\n", "K0_scalar", w, 0, 8,
               tk0, tk0 * core_ghz, 1.0, 0.0, 0.0, 0.0, (2.0 * M12 + 2.0 * M34 + 2 * (109 + 113 + 127 + 131)) / 1024.0,
               tk[reps - 1] / tk[0], (r0.cnt == refs[0].cnt && r0.hash == refs[0].hash && np0 == nps) ? "OK" : "FAIL", s0);
        for (int r = 0; r < reps; r++) { res_t rr[4]; uint64_t n2; t0 = now_ns(); ref_run(Wk, s0, rr, &n2); tk[r] = now_ns() - t0; }
        qsort(tk, (size_t)reps, sizeof(double), cmp_d);
        printf("%-22s %5d %5d %2d | %8.4f %8.4f %8.2f | %5.1f %5.1f %5.1f | %7.1f | %5.3f | - - | ref (u stride %u)\n", "K0plus_scalar_to14", w, 0, 14,
               tk[0] / (double)np0, tk[0] / (double)np0 * core_ghz, tk0 / (tk[0] / (double)np0), 0.0, 0.0, 0.0, 0.0, tk[reps - 1] / tk[0], s0);
        fflush(stdout);
        for (size_t vi = 0; vi < sizeof(VARS) / sizeof(VARS[0]); vi++) {
            var_t *V = &VARS[vi];
            if (ksel && !strstr(V->name, ksel)) continue;
            if (V->fn == NULL) continue;
            kres_t o, os;
            if (!strncmp(V->name, "k4", 2)) { long h = k4_prepare(V->k, w); if (!h) continue; V->hot = h; }
            for (int r = 0; r < reps; r++) { memset(&o, 0, sizeof o); t0 = now_ns(); V->fn(Wk, &o); tk[r] = now_ns() - t0; }
            qsort(tk, (size_t)reps, sizeof(double), cmp_d);
            double tmin = tk[0], tmax = tk[reps - 1], ts = 1e30;
            for (int r = 0; r < 3; r++) { memset(&os, 0, sizeof os); t0 = now_ns(); V->fn_sink(Wk, &os); double t = now_ns() - t0; if (t < ts) ts = t; }
            const res_t *rk = &ref[(V->k - 8) / 2];
            int ok = o.cntk == rk->cnt && o.hashk == rk->hash && o.cnt14 == ref[3].cnt && o.hash14 == ref[3].hash;
            double nsp = tmin / (double)np;
            double bshare = (double)o.btsc / tsc_ghz / tmin;
            double sshare = (tmin - ts) / tmin;
            /* cycles per (u,cell) visit: AND only (sink twin) and AND+survivors, from in-kernel TSC brackets */
            double cva = o.atsc ? (double)os.atsc / tsc_ghz * core_ghz / (double)o.visits : 0, cvs = o.atsc ? (double)o.atsc / tsc_ghz * core_ghz / (double)o.visits : 0;
            double cbe = (double)o.btsc / tsc_ghz * core_ghz / (double)NV / V->k;     /* build cycles per v entry per ring */
            double anded = (double)o.visits * V->nB;
            double over = V->nB ? 1.0 - (double)np / anded : 0.0;
            double cpv = (tmin - (double)o.btsc / tsc_ghz) * core_ghz / (double)o.visits;   /* non-build cycles per (u,cell) visit */
            printf("%-22s %5d %5d %2d | %8.4f %8.4f %8.2f | %5.1f %5.1f %5.1f | %7.1f | %5.3f | %.0f %.2f | and %.2f and+surv %.2f bld/entry-ring %.2f | %s %s\n", V->name, w, V->nB, V->k,
                   nsp, nsp * core_ghz, tk0 / nsp, 100 * bshare, 100 * sshare, 100 * over, (double)V->hot / 1024.0,
                   tmax / tmin, (double)o.visits / ((double)NV / (V->nB ? V->nB : 1)), cpv, cva, cvs, cbe, ok ? "OK" : "FAIL", V->note);
            fflush(stdout);
        }
    }
    return 0;
}
