# brute-force validation of enum3 for small p
import math,subprocess,sys
def primes(n): return [i for i in range(3,n+1,2) if all(i%j for j in range(3,int(i**.5)+1,2))]
for p in (23,29,31,37,41,43,47):
    qs=primes(p); d=1/8
    for q in qs: d*=(q-1)/(2*q)
    X=int(40/d); qrs=[set((a*a)%q for a in range(1,q)) for q in qs]
    sol=[]; nsq=0
    for N in range(1,X+1,24):
        ok=True
        for q,S in zip(qs,qrs):
            if N%q not in S: ok=False;break
        if ok:
            r=math.isqrt(N)
            if r*r==N: nsq+=1
            else: sol.append(N)
    out=subprocess.run(["./enum3",str(p),"40"],capture_output=True,text=True).stdout.split("\n")
    mine=[int(l.split()[2]) for l in out if l.startswith("SOL")]
    hdr=out[0].split()
    print(p,"X=%d"%X,"brute nonsq=%d sq=%d"%(len(sol),nsq),"enum3 nonsq=%d sq=%s"%(len(mine),hdr[hdr.index("squares")+1]),"MATCH" if mine==sol else "MISMATCH", "first=",sol[0] if sol else None)
