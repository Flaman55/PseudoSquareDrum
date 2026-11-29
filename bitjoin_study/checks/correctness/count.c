// independent exact count: odd n in [nlo,nhi] coprime to all primes <= B, by Legendre phi recursion (inclusion-exclusion DFS)
#include <stdio.h>
#include <stdlib.h>
typedef unsigned long long u64;
static int P[200], np; static u64 TAB[30031]; static u64 nodes;
static inline u64 phi6(u64 x){ return (x/30030)*5760 + TAB[x%30030]; }
static u64 phi(u64 x, int a){ // #{1<=n<=x coprime to P[0..a-1]}, a>=6
  u64 r = phi6(x); nodes++;
  for (int i = 6; i < a; i++){
    u64 y = x / (u64)P[i];
    if (y == 0) break;
    if (y <= (u64)P[i-1]) { r -= 1; continue; }
    r -= phi(y, i);
  }
  return r;
}
int main(int argc, char**argv){
  u64 nlo = strtoull(argv[1],0,10), nhi = strtoull(argv[2],0,10);
  for (int n = 2; n < 1000; n++){ int ok = 1; for (int d = 2; d*d <= n; d++) if (n%d==0){ok=0;break;} if (ok) P[np++] = n; }
  TAB[0] = 0; for (int x = 1; x <= 30030; x++){ int c = (x%2&&x%3&&x%5&&x%7&&x%11&&x%13); TAB[x] = TAB[x-1]+c; }
  for (int k = 3; k < argc; k++){
    int B = atoi(argv[k]); int a = 0; while (a < np && P[a] <= B) a++;
    nodes = 0; u64 c = phi(nhi, a) - phi(nlo-1, a);
    printf("primes<=%d (pi=%d): count of n in [%llu,%llu] coprime to all = %llu  (nodes %llu)\n", B, a, nlo, nhi, c, nodes);
  }
  return 0;
}
