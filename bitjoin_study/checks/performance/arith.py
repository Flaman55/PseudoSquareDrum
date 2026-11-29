from math import prod
ODD=[3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97,101,103,107,109,113,127,131,137,139,149,151,157,163,167]
LO,HI=10**25,123*10**23; W=HI-LO
M=lambda p: 8*prod(q for q in ODD if q<=p); C=lambda p: prod((q-1)//2 for q in ODD if q<=p)
P=lambda p: C(p)*W/M(p)
def passk(p,k):
    f=1.0
    for q in [q for q in ODD if q>p][:k]: f*=(q-1)/(2*q)
    return f
CPS=12*4.3e9*1.25; T0=6.0*1e16/0.83; GS=0.17*T0
print("today %.3e cyc ; exact P89 %.4e P83 %.4e ; today with exact P: %.3e ; gather+sort %.3e ; beta %.0f"%(T0,P(89),P(83),6*P(89)/0.83,GS,GS/(3.6e13+2*C(89)/3.6e13)))
# K1 per-u-window cost under the triangular window-length distribution (fit to my runs: 34.1@58, 41.4@115, slow path 67@220)
import random
def cwin(L): return 26.7+0.128*L if L<=193 else 67.0
N=400000; s=0.0; s0=0.0
for i in range(N):
    x=((i+0.5)/N)**0.5            # density 2x on [0,1]
    s+=cwin(232*x)+cwin(232*(1-x))
print("K1 mean cycles per u-window, triangular lengths: %.1f (constant-115 model: %.1f)"%(s/N/2,cwin(115)))
nu,nv=3.6e13,C(89)/3.6e13
print("\nP5: drum<=89, current lists. n_u %.3e n_v %.3e pairs/u %.0f pairs/v %.0f"%(nu,nv,P(89)/nu,P(89)/nv))
print(" k cwin cbld zen ctail gsx | join build tail gs+128bit | total  %%today days(of 13.5)")
for k,cwin_,cbld,zen,ctail,gsx,t128 in [(8,41,5.5,1.0,100,1.0,0),(8,41,5.5,1.5,100,1.0,0),(12,41,5.5,1.0,100,1.0,0),(12,41,5.5,1.5,100,1.0,0),
        (8,43.8,4.8,1.1,100,1.0,0.02),(12,43.8,5.7,1.1,100,1.0,0.02),(12,43.8,5.7,1.3,100,1.15,0.02),(8,43.8,4.8,1.6,150,1.1,0.02),(12,43.8,5.7,1.6,150,1.3,0.02)]:
    j=zen*2*nu*cwin_; b=zen*2*nv*k*cbld; t=P(89)*passk(89,k)*ctail; g=GS*gsx+t128*T0
    T=j+b+t+g
    print(" %2d %4.1f %3.1f %3.1f %4d %4.2f | %.2e %.2e %.2e %.2e | %.2e %5.1f%% %4.2f"%(k,cwin_,cbld,zen,ctail,gsx,j,b,t,g,T,100*T/T0,13.5*T/T0))
nu,nv=3.958e12,C(83)/3.958e12; w1=P(83)/(2*nu); vis=2*nu*(w1/256+1)
print("\nP6: drum<=83. n_u %.3e n_v %.3e w1 %.0f visits %.3e ; per-cell u stream %.0f KB (32 B/u, n_u/n_v=2)"%(nu,nv,w1,vis,(w1+256)*nu/nv*32/1024))
print(" cvis cbld zen beta ctail | join build tail gs | total  xfaster hours")
for cvis,cbld,zen,beta,ctail in [(15,5.5,1.0,100,100),(15,5.5,1.0,223,100),(15,5.5,1.5,223,100),(16.5,5.8,1.0,223,100),(16.5,5.8,1.25,223,100),(16.5,5.8,1.4,223,100),
        (16.5,5.8,1.4,280,150),(16.5,5.8,1.7,223,100),(16.5,5.8,1.7,330,200),(16.5,5.8,1.2,100,100),(16.5,5.8,2.0,330,200)]:
    j=zen*vis*cvis; b=zen*2*nv*14*cbld; t=P(83)*passk(83,14)*ctail; g=beta*(nu+2*nv); T=j+b+t+g
    print(" %4.1f %3.1f %4.2f %3d %3d | %.2e %.2e %.2e %.2e | %.2e %5.1f %5.1f"%(cvis,cbld,zen,beta,ctail,j,b,t,g,T,T0/T,T/CPS/3600))
# DRAM traffic if chunks are DRAM-resident: bytes per element = passes*(R+W+RFO)+gather W+RFO + join R
for name,ne,rec,secs in [("today",3.6e13+2*C(89)/3.6e13,16,13.5*86400),("P6 <=83 @16h",nu+2*nv,32,16*3600),("P6 <=83 @10h",nu+2*nv,32,10*3600)]:
    for passes in (2,3,4):
        by=ne*rec*(3*passes+3)
        print("DRAM traffic %-14s rec %2d B, %d radix passes: %.2e B -> %.1f GB/s averaged over the run"%(name,rec,passes,by,by/secs/1e9))
