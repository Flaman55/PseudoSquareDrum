import math
from fractions import Fraction
def primes_upto(n):
    s=bytearray([1])*(n+1); s[0]=s[1]=0
    for i in range(2,int(n**0.5)+1):
        if s[i]:
            s[i*i::i]=bytearray(len(s[i*i::i]))
    return [i for i in range(n+1) if s[i]]
P=primes_upto(450); OP=[q for q in P if q>2]
def leg(N,q):
    r=pow(N%q,(q-1)//2,q)
    return 1 if r==1 else (-1 if r==q-1 else 0)
def profile(N):
    sq=math.isqrt(N)
    first=None
    for q in OP:
        if leg(N,q)!=1:
            first=(q,leg(N,q)); break
    return N%8, sq*sq==N, first
LO=10**25; HI=123*10**23
N0=12299505549823064272744801
L373=4235025223080597503519329
L367=3655334429477057460046489
for name,N in (("N0",N0),("L373",L373),("L367",L367)):
    m8,issq,first=profile(N)
    print(name,N,"mod8=",m8,"square=",issq,"first prime with symbol!=+1:",first, "all +1 up to", OP[OP.index(first[0])-1])
print("LO<=N0<HI:",LO<=N0<HI,"HI-N0=",HI-N0,"= %.4e"%(HI-N0))
print("isqrt(N0)=",math.isqrt(N0),"N0 - isqrt^2 =",N0-math.isqrt(N0)**2)
# small factor check of N0 (trial division to 10^6)
n=N0; fs=[]
for q in primes_upto(2000000):
    while n%q==0: fs.append(q); n//=q
print("N0 trial factors <2e6:",fs,"cofactor",n, "fermat base2 on cofactor:",pow(2,n-1,n)==1)
# delta_p
def delta(p):
    d=Fraction(1,8)
    for q in OP:
        if q<=p: d*=Fraction(q-1,2*q)
    return d
d379=delta(379)
print("delta_379=%.6e  mean gap=%.4e  window expect=%.4f"%(float(d379),float(1/d379),float(d379*(HI-LO))))
print("t(LO)=%.4f t(HI)=%.4f t(N0)=%.4f"%(float(d379*LO),float(d379*HI),float(d379*N0)))
print("delta_383=%.6e delta_389=%.6e"%(float(delta(383)),float(delta(389))))
# sqrt bounds for N2
a=math.isqrt(LO-1)+1; b=math.isqrt(HI-1)+1
print("n range [%d,%d) len %d"%(a,b,b-a))
# N5: drum and rings
d89=delta(89); M=8
for q in OP:
    if q<=89: M*=q
cls=1
for q in OP:
    if q<=89: cls*=(q-1)//2
print("M=%.5e classes=%.5e drum matches in window=%.4e"%(M,cls,float(d89*(HI-LO))))
c379=Fraction(1,2)
for q in OP:
    if q<=379: c379*=Fraction(q-1,q)
print("c379=%.6f  est squares in window=%.5e"%(float(c379),float(c379*(b-a))))
surv=d89*(HI-LO); i=0
for q in OP:
    if 89<q<=379:
        i+=1; surv*=Fraction(q-1,2*q)
        cq=Fraction(1,2)
        for r in OP:
            if r<=q: cq*=Fraction(r-1,r)
        if 163<=q<=197 or q==379:
            print("ring %2d q=%3d naive survivors=%.4e  squares coprime<=q: %.4e  (always-pass squares 3.2347e10)"%(i,q,float(surv),float(cq*(b-a))))
