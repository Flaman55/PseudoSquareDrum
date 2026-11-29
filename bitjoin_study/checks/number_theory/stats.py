import math,glob,re,statistics
from fractions import Fraction
def primes_upto(n): return [i for i in range(2,n+1) if all(i%j for j in range(2,int(i**.5)+1))]
OP=[q for q in primes_upto(400) if q>2]
def delta(p):
    d=Fraction(1,8)
    for q in OP:
        if q<=p: d*=Fraction(q-1,2*q)
    return d
d379=delta(379); TLO=float(d379*10**25); THI=float(d379*123*10**23)
print("window in t: [%.4f, %.4f)"%(TLO,THI))
sol={}
for p in OP:
    fn=None
    for cand in ("b_p%d.txt"%p,"out_p%d.txt"%p):
        try: open(cand); fn=cand; break
        except: pass
    if fn and 23<=p:
        sol[p]=[(int(l.split()[2]),float(l.split()[3])) for l in open(fn) if l.startswith("SOL")]
def summarize(ps,label):
    tot=sum(len(sol[p]) for p in ps)
    firsts=[sol[p][0][1] for p in ps if sol[p]]
    nwin_pr=sum(1 for p in ps if any(TLO<=t<THI for _,t in sol[p]))
    nwin=sum(sum(1 for _,t in sol[p] if TLO<=t<THI) for p in ps)
    beyond=[p for p in ps if (not sol[p]) or sol[p][0][1]>=TLO]
    hit=[p for p in beyond if sol[p] and sol[p][0][1]<THI]
    print("== %s: %d primes; total nonsq sols t<=40: %d (%.2f/prime); first-sol t: min %.2f max %.2f median %.2f (primes with none<=40: %s)"%(label,len(ps),tot,tot/len(ps),min(firsts),max(firsts),statistics.median(firsts),[p for p in ps if not sol[p]]))
    print("   primes with >=1 sol in window: %d ; total sols in window: %d (%.3f/prime); primes with first sol beyond %.2f: %d, of which first in window: %d %s"%(nwin_pr,nwin,nwin/len(ps),TLO,len(beyond),len(hit),hit))
    bins=[0]*8
    for p in ps:
        for _,t in sol[p]: bins[min(7,int(t//5))]+=1
    print("   sols per t-bin of width 5 (0-5,...,35-40):",bins," per prime per unit t:",["%.3f"%(b/len(ps)/5) for b in bins])
claim=[p for p in OP if 23<=p<=137]; ext=[p for p in OP if 139<=p<=193 and p in sol]
for p in claim+ext:
    s=sol[p]
    print("p=%3d n(t<=40)=%2d first=%s  in-window=%d  t-list: %s"%(p,len(s),"%.2f"%s[0][1] if s else "none", sum(1 for _,t in s if TLO<=t<THI)," ".join("%.2f"%t for _,t in s)))
summarize(claim,"claimed set 23..137"); summarize(ext,"extension 139..193"); summarize(claim+ext,"all 23..193")
# literature pseudosquares (recalled from memory; validated below as solutions)
Ltxt="""3 73;5 241;7 1009;11 2641;13 8089;17 18001;19 53881;23 87481;29 117049;31 515761;37 1083289;41 3206641;43 3818929;47 9257329;53 22000801;59 48473881;61 48473881;67 175244281;71 427733329;73 427733329;79 898716289;83 2805544681;89 2805544681;97 2805544681;101 10310263441;103 23616331489;107 85157610409;109 85157610409;113 196265095009;127 196265095009;131 2871842842801;137 2871842842801;139 2871842842801;149 26250887023729;151 26250887023729;157 112434732901969;163 112434732901969;167 112434732901969;173 178936222537081;179 178936222537081;181 696161110209049;191 696161110209049;193 2854909648103881;197 6450045516630769;199 6450045516630769;211 11641399247947921;223 11641399247947921;227 190621428905186449;229 196640248121928601;233 712624335095093521;239 1773855791877850321;241 2327687064124474441;251 6384991873059836689;257 8019204661305419761;263 10198100582046287689;269 10198100582046287689;271 10198100582046287689;277 69848288320900186969;281 208936365799044975961;283 533552663339828203681;293 936664079266714697089;307 936664079266714697089;311 2142202860370269916129;313 2142202860370269916129;317 2142202860370269916129;331 13649154491558298803281;337 34594858801670127778801;347 99492945930479213334049;349 99492945930479213334049;353 295363487400900310880401;359 295363487400900310880401;367 3655334429477057460046489;373 4235025223080597503519329"""
L={int(a.split()[0]):int(a.split()[1]) for a in Ltxt.split(";")}
def leg(N,q):
    r=pow(N%q,(q-1)//2,q); return 1 if r==1 else (-1 if r==q-1 else 0)
bad=[]; tfirst={}
prev=None
for p in sorted(L):
    N=L[p]; ok=(N%8==1) and math.isqrt(N)**2!=N and all(leg(N,q)==1 for q in OP if q<=p)
    if prev is not None and L[prev]!=N: ok=ok and leg(L[prev],p)==-1 and N>L[prev]
    if not ok: bad.append(p)
    tfirst[p]=float(delta(p)*N); prev=p
print("literature table: %d entries, failing validation: %s"%(len(L),bad))
mism=[p for p in sol if sol[p] and p in L and sol[p][0][0]!=L[p]]
agree=[p for p in sol if sol[p] and p in L and sol[p][0][0]==L[p]]
print("my first solution == literature L_p for %d primes; mismatches: %s; (no sol<=40 for %s: literature t=%s)"%(len(agree),mism,[p for p in sol if not sol[p]],["%.2f"%tfirst[p] for p in sol if not sol[p]]))
print("t_first = delta_p*L_p for all p:")
print(" ".join("%d:%.1f"%(p,tfirst[p]) for p in sorted(L)))
def hazard(ps,label):
    ts=[tfirst[p] for p in ps]
    beyond=[p for p in ps if tfirst[p]>=TLO]; hit=[p for p in beyond if tfirst[p]<THI]
    distinct=len(set(L[p] for p in ps))
    print("%s: n=%d (distinct L: %d) t_first min %.2f median %.2f max %.2f mean %.2f; beyond %.2f: %d; first in window: %d %s"%(label,len(ps),distinct,min(ts),statistics.median(ts),max(ts),statistics.mean(ts),TLO,len(beyond),len(hit),hit))
allp=sorted(L)
hazard([p for p in allp if p<=19],"p 3..19")
hazard([p for p in allp if 23<=p<=137],"p 23..137")
hazard([p for p in allp if 139<=p<=199],"p 139..199")
hazard([p for p in allp if 211<=p<=283],"p 211..283")
hazard([p for p in allp if 293<=p<=373],"p 293..373")
hazard([p for p in allp if 139<=p<=373],"p 139..373")
hazard([p for p in allp if 23<=p<=373],"p 23..373")
# survival-type summary: fraction with t_first > x
for lab,ps in (("23..137",[p for p in allp if 23<=p<=137]),("139..373",[p for p in allp if p>=139]),("251..373",[p for p in allp if p>=251])):
    ts=sorted(tfirst[p] for p in ps)
    print("P(t_first > x) for p in %s:"%lab," ".join("x=%g:%.2f"%(x,sum(1 for t in ts if t>x)/len(ts)) for x in (2,5,8,12.41,15.27,20,30,40)))
