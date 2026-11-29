from math import isqrt, prod, log
def primes_upto(n):
    s = bytearray([1])*(n+1); s[0:2] = b'\0\0'
    for i in range(2, int(n**0.5)+1):
        if s[i]: s[i*i::i] = bytearray(len(s[i*i::i]))
    return [i for i in range(n+1) if s[i]]
P = primes_upto(1000); odd = [p for p in P if p > 2]
drum = [p for p in odd if p <= 89]; rings = [p for p in odd if 97 <= p <= 379]
M = 8*prod(drum); classes = prod((p-1)//2 for p in drum)
LO = 10**25; HI = 123*10**23; W = HI-LO
print("M =", M, "%.5e" % M, "bits", M.bit_length())
print("classes =", classes, "%.5e" % classes)
print("odd primes<=379:", len([p for p in odd if p <= 379]), " drum odd primes:", len(drum), " funnel rings:", len(rings), rings[:14], "...", rings[-3:])
print("rings needing 8 bits (128..255):", len([q for q in rings if 128 <= q < 256]), " needing 9 bits (>=257):", len([q for q in rings if q >= 256]))
print("4M bits:", (4*M).bit_length(), " 4M<2^119:", 4*M < 2**119, " 3M+HI bits:", (3*M+HI).bit_length())
print("LO bits", LO.bit_length(), "HI-1 bits", (HI-1).bit_length(), "LO%8", LO % 8, "HI%8", HI % 8)
print("M mod q == 0 for any ring:", any(M % q == 0 for q in rings))
def leg(N, q):
    r = pow(N % q, (q-1)//2, q); return 1 if r == 1 else (0 if r == 0 else -1)
N0 = 12299505549823064272744801
for name, N in [("N0", N0), ("L367", 3655334429477057460046489), ("L373", 4235025223080597503519329)]:
    fails = [q for q in odd if leg(N, q) != 1]
    print(name, "mod8 =", N % 8, "square:", isqrt(N)**2 == N, "first failing odd primes:", fails[:4], "bits", N.bit_length())
print("N0 in window:", LO <= N0 < HI, " (HI-N0)/W = %.3e" % ((HI-N0)/W), " HI-N0 = %.4e" % (HI-N0))
dens = 1/8
for p in odd:
    if p <= 379: dens *= (p-1)/(2*p)
print("heuristic density of non-square solutions %.4e; expected in window %.3f; expected in [LO,N0) %.3f" % (dens, dens*W, dens*(N0-LO)))
print("drum matches expected C*W/M = %.4e ; v per u if |C||D|=9.5e12: %.1f" % (classes*W/M, 9.5e12*W/M))
nlo = isqrt(LO-1)+1; nhi = isqrt(HI-1)
print("n range", nlo, nhi, "count", nhi-nlo+1, " check", nlo*nlo >= LO, (nlo-1)**2 < LO, nhi*nhi < HI, (nhi+1)**2 >= HI)
print("M/HI = %.4e  -> a list X has an element < HI only if M_X > this; M^(3/4) = %.3e vs HI = %.3e" % (M/HI, M**0.75, HI))
print("j-density (Irwin-Hall n=4) at s=M,2M,3M: 1/6, 2/3, 1/6")
