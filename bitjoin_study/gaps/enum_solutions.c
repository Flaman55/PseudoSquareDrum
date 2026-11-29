// E3b: enumerate all non-square solutions N<=X of: N==1 mod 8, N nonzero QR mod each odd prime <= p. Writes N (decimal) per line.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
typedef uint64_t u64;
static int primes[200], np=0;
static unsigned char qr[200][2048];
static int cmp(const void*a,const void*b){u64 x=*(u64*)a,y=*(u64*)b;return x<y?-1:x>y;}
int main(int argc,char**argv){
  int p=atoi(argv[1]); double Xd=atof(argv[2]); u64 X=(u64)Xd;
  int wheelmax = argc>3?atoi(argv[3]):19;
  for(int n=3;n<=p;n+=2){int ok=1;for(int d=3;d*d<=n;d+=2)if(n%d==0){ok=0;break;} if(ok)primes[np++]=n;}
  double delta=1.0/8;
  for(int i=0;i<np;i++){int q=primes[i]; memset(qr[i],0,q); for(int a=1;a<q;a++)qr[i][(a*a)%q]=1; delta*=(q-1)/(2.0*q);}
  u64 W=8; int nw=0; while(nw<np && primes[nw]<=wheelmax){W*=primes[nw];nw++;}
  u64 *res=malloc(sizeof(u64)); res[0]=1; u64 nres=1, mod=8;
  for(int i=0;i<nw;i++){int q=primes[i]; u64 *nr=malloc(sizeof(u64)*nres*((q-1)/2)); u64 c=0;
    for(u64 j=0;j<nres;j++) for(int t=0;t<q;t++){u64 v=res[j]+mod*t; if(qr[i][v%q]) nr[c++]=v;}
    free(res);res=nr;nres=c;mod*=q;}
  qsort(res,nres,sizeof(u64),cmp);
  // per residue: precompute residues mod remaining primes (uint16)
  int nr2=np-nw; uint16_t *rr=malloc(sizeof(uint16_t)*nres*(nr2>0?nr2:1));
  for(u64 j=0;j<nres;j++) for(int i=0;i<nr2;i++) rr[j*nr2+i]=res[j]%primes[nw+i];
  fprintf(stderr,"p=%d np=%d W=%llu nres=%llu delta=%.6e 1/delta=%.6e\n",p,np,(unsigned long long)W,(unsigned long long)nres,delta,1/delta);
  u64 cnt=0,cntsq=0;
  printf("# p=%d delta=%.10e X=%.6e\n",p,delta,Xd);
  for(u64 base=0; base<X; base+=W){
    int bq[200]; for(int i=0;i<nr2;i++) bq[i]=base%primes[nw+i];
    for(u64 j=0;j<nres;j++){
      u64 N=base+res[j]; if(N>X) break;
      int ok=1; uint16_t *r=rr+j*nr2;
      for(int i=0;i<nr2;i++){ int t=bq[i]+r[i]; int q=primes[nw+i]; if(t>=q)t-=q; if(!qr[nw+i][t]){ok=0;break;} }
      if(ok){
        u64 s=(u64)sqrtl((long double)N); while(s*s>N)s--; while((s+1)*(s+1)<=N)s++;
        if(s*s==N) cntsq++; else {cnt++; printf("%llu\n",(unsigned long long)N);}
      }
    }
  }
  printf("# total nonsq=%llu squares=%llu delta*X=%.3f\n",(unsigned long long)cnt,(unsigned long long)cntsq,delta*Xd);
  return 0;
}
