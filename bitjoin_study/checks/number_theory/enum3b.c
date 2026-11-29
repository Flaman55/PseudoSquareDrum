// Independent enumerator (reviewer's own): all N <= X=floor(tmax/delta_p), N==1 mod 8,
// N a nonzero QR mod every odd prime q<=p.  Wheel (two CRT lists) + bit rows over k for the other primes.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
typedef unsigned long long u64; typedef unsigned __int128 u128; typedef __int128 i128;
static int isprime(int n){ if(n<2) return 0; for(int i=2;i*i<=n;i++) if(n%i==0) return 0; return 1; }
static u64 isqrt64(u64 n){ u64 r=(u64)sqrtl((long double)n); while(r*r>n) r--; while((r+1)*(r+1)<=n) r++; return r; }
static int invmod(int a,int q){ a%=q; for(int x=1;x<q;x++) if((a*x)%q==1) return x; return 0; }
static u64 *sols; static size_t nsol, capsol; static u64 nsq;
static void record(u64 N){ u64 r=isqrt64(N); if(r*r==N){ nsq++; return; } if(nsol==capsol){ capsol=capsol?2*capsol:1024; sols=realloc(sols,capsol*8);} sols[nsol++]=N; }
static int cmpu64(const void*a,const void*b){ u64 x=*(const u64*)a,y=*(const u64*)b; return x<y?-1:x>y; }
int main(int argc,char**argv){
  if(argc<3){ fprintf(stderr,"usage: enum3 p tmax [minK]\n"); return 1; }
  int p=atoi(argv[1]); double tmax=atof(argv[2]); int minK=argc>3?atoi(argv[3]):32;
  clock_t t0=clock();
  int q[400], m=0; for(int i=3;i<=p;i+=2) if(isprime(i)) q[m++]=i;
  long double delta=0.125L; for(int i=0;i<m;i++) delta*=(long double)(q[i]-1)/(2.0L*q[i]);
  u64 X=(u64)floorl((long double)tmax/delta);
  u64 W=8; int w=0; while(w<m-1 && (u128)W*q[w] <= (u128)(X/minK)){ W*=q[w]; w++; }
  int nrem=m-w;
  static unsigned char isqr[400][1024];
  for(int i=0;i<m;i++) for(int a=1;a<q[i];a++) isqr[i][(a*a)%q[i]]=1;
  int grp[400]; u64 szA=1,szB=1;
  for(int i=w-1;i>=0;i--){ u64 c=(q[i]-1)/2; if(szA<=szB){grp[i]=0; szA*=c;} else {grp[i]=1; szB*=c;} }
  u64 *LA=malloc(szA*8), *LB=malloc(szB*8);
  u64 W8=W/8, inv8=1; for(u64 x=1;x<8;x+=2) if(((W8%8)*x)%8==1) inv8=x;
  u64 nA=1,nB=1; LA[0]=(u64)(((u128)W8*inv8)%W); LB[0]=0;
  for(int i=0;i<w;i++){
    u64 Wq=W/q[i]; int iv=invmod((int)(Wq%q[i]),q[i]); u64 e=(u64)(((u128)Wq*iv)%W);
    u64 *L=grp[i]?LB:LA; u64 *n=grp[i]?&nB:&nA; u64 old=*n, cnt=0;
    u64 *tmp=malloc(old*8); memcpy(tmp,L,old*8);
    for(int a=1;a<q[i];a++) if(isqr[i][a]){ u64 add=(u64)(((u128)e*a)%W); for(u64 t=0;t<old;t++){ u64 v=tmp[t]+add; if(v>=W) v-=W; L[cnt++]=v; } }
    *n=cnt; free(tmp);
  }
  u64 KB=X/W+3; int nw=(int)((KB+63)/64);
  uint16_t **sA=malloc(nrem*sizeof*sA), **sB=malloc(nrem*sizeof*sB); u64 **rows=malloc(nrem*sizeof*rows);
  for(int r=0;r<nrem;r++){
    int qq=q[w+r]; int g=(int)(W%qq), gi=invmod(g,qq);
    sA[r]=malloc(nA*2); sB[r]=malloc(nB*2);
    for(u64 i=0;i<nA;i++) sA[r][i]=(uint16_t)(((LA[i]%qq)*gi)%qq);
    for(u64 j=0;j<nB;j++) sB[r][j]=(uint16_t)(((LB[j]%qq)*gi)%qq);
    rows[r]=calloc((size_t)(2*qq-1)*nw,8);
    for(int idx=0;idx<2*qq-1;idx++){ int s=(idx+qq-1)%qq; u64 *row=rows[r]+(size_t)idx*nw;
      for(u64 k=0;k<KB;k++){ int z=(int)((s+k)%qq); if(isqr[w+r][(g*z)%qq]) row[k>>6]|=1ULL<<(k&63); } }
  }
  u64 *ones=malloc(nw*8); memset(ones,0xff,nw*8); u64 *mbuf=malloc(nw*8);
  int U1=nrem<8?nrem:8, U2=nrem<16?nrem:16;
  for(u64 i=0;i<nA;i++){
    size_t ai[16]; for(int r=0;r<U2;r++) ai[r]=sA[r][i];
    for(u64 j=0;j<nB;j++){
      const u64 *rp[8];
      for(int r=0;r<U1;r++) rp[r]=rows[r]+(ai[r]+sB[r][j])*nw;
      for(int r=U1;r<8;r++) rp[r]=ones;
      u64 any=0;
      for(int wd=0;wd<nw;wd++){ u64 mm=rp[0][wd]&rp[1][wd]&rp[2][wd]&rp[3][wd]&rp[4][wd]&rp[5][wd]&rp[6][wd]&rp[7][wd]; mbuf[wd]=mm; any|=mm; }
      if(!any) continue;
      for(int r=U1;r<U2;r++){ const u64 *row=rows[r]+(ai[r]+sB[r][j])*nw; any=0; for(int wd=0;wd<nw;wd++){ u64 mm=mbuf[wd]&row[wd]; mbuf[wd]=mm; any|=mm; } if(!any) break; }
      if(!any) continue;
      for(int wd=0;wd<nw;wd++){ u64 mm=mbuf[wd]; if(!mm) continue;
        for(int r=U2;r<nrem && mm;r++) mm&=rows[r][(size_t)(sA[r][i]+sB[r][j])*nw+wd];
        while(mm){ int b=__builtin_ctzll(mm); mm&=mm-1; i128 N=(i128)LA[i]+(i128)LB[j]+((i128)(wd*64+b)-1)*(i128)W; if(N>=1 && N<=(i128)X) record((u64)N); }
      }
    }
  }
  qsort(sols,nsol,8,cmpu64);
  // expected number of squares: odd n<=sqrt(X) coprime to all q<=p
  u64 R=isqrt64(X); unsigned char *sv=malloc(R+1); memset(sv,1,R+1); sv[0]=0;
  for(u64 n=2;n<=R;n+=2) sv[n]=0;
  for(int i=0;i<m;i++) for(u64 n=q[i];n<=R;n+=q[i]) sv[n]=0;
  u64 esq=0; for(u64 n=1;n<=R;n++) esq+=sv[n];
  printf("P %d delta %.10Le X %llu W %llu wheelprimes %d classes %llu KB %llu nw %d nonsq %zu squares %llu expected_squares %llu %s time %.2f\n",
    p,delta,X,W,w,(u64)(nA*nB),KB,nw,nsol,nsq,esq,nsq==esq?"SQ_OK":"SQ_MISMATCH",(double)(clock()-t0)/CLOCKS_PER_SEC);
  for(size_t i=0;i<nsol;i++) printf("SOL %d %llu %.6Lf\n",p,sols[i],delta*(long double)sols[i]);
  return 0;
}
