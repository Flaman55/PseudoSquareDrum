"""
test3_mutants.py -- mutation testing.  Each mutant (mutants.py) is run on a fixed
battery of cases; for every check we count the cases in which it flags.

Battery groups
  R      random parameter sets (windows not chosen with knowledge of S)
  A      adversarial: window ends / chunk boundaries placed exactly on elements
  BIG    a few large-volume cases (whole period, p_d = 23)
  N>2^53 windows above 2^53 around an odd square (float-sqrt trap, negative j)

usage: python3 test3_mutants.py [seed] [n_random] [n_adv] [n_big] [n_bigN]
"""
import json
import sys
import time

import drum
import harness as H
import mutants as MU

ZTHR = 5.0
GROUPS = ('R', 'A', 'BIG', 'N>2^53')


def cell(counts, chks, sizes):
    """e.g. 'R12 A30' : number of flagged cases per group, over the listed checks (max)."""
    out = []
    for g in GROUPS:
        n = max(counts[c].get(g, 0) for c in chks)
        if n:
            out.append('%s%d' % ({'R': 'R', 'A': 'A', 'BIG': 'B', 'N>2^53': 'N'}[g], n))
    return ' '.join(out) if out else '-'


def letters(counts, mapping):
    s = ''.join(l for chk, l in mapping if any(counts[chk].values()))
    return s or '-'


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
    nr = int(sys.argv[2]) if len(sys.argv) > 2 else 170
    na = int(sys.argv[3]) if len(sys.argv) > 3 else 110
    nb = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    nn = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    t0 = time.time()
    cache = {}
    cases = H.build_battery(seed, nr, na, cache, big=nb) + H.bigN_cases(seed + 1, nn, cache)
    sizes = {g: sum(1 for c in cases if c.tag.split()[0] == g) for g in GROUPS}
    print('battery: %s  (built in %.1f s)' % (sizes, time.time() - t0))

    # baseline must be clean
    base = {}
    for variant in ('u', 'cell', 'cellk'):
        counts, n_exc, st = H.run_battery(drum, cases, variant, ZTHR)
        flagged = {c: v for c, v in counts.items() if v and c != 'dup'}
        zl, zh = st.worst()
        print('baseline %-5s: flags=%s exceptions=%d  z_low_min=%+.2f z_high_max=%+.2f' % (variant, flagged, n_exc, zl, zh))
        assert not flagged and not n_exc and not st.flagged(ZTHR), 'baseline is not clean'
        base[variant] = (zl, zh)

    rows = []
    hdr = ('%-21s %-4s %-5s | %-13s | %-13s | %-5s | %-13s %-5s | %-13s %-6s | %-7s | %s'
           % ('mutant', 'var', 'class', '(i) set', '(ii) squares', '(iii)', '(iv) conserv.', 'which', '(v) asserts', 'which', 'dup', 'exc'))
    print()
    print(hdr)
    print('-' * len(hdr))
    for m in MU.M:
        mod = MU.load(m['patches'], 'mut_' + m['name'])
        for variant in (('u', 'cell') if m['variants'] == 'both' else (m['variants'],)):
            counts, n_exc, st = H.run_battery(mod, cases, variant, ZTHR)
            zl, zh = st.worst()
            iii = st.flagged(ZTHR)
            iv = ('iva', 'ivb', 'ivo', 'ivc', 'ivd')
            v = ('vw', 'vs', 'vr', 'vo', 'vm', 'vx', 'vp')
            row = dict(name=m['name'], variant=variant, kind=m['kind'], desc=m['desc'],
                       counts=counts, exc=n_exc, iii=iii, z_low=zl, z_high=zh)
            rows.append(row)
            print('%-21s %-4s %-5s | %-13s | %-13s | %-5s | %-13s %-5s | %-13s %-6s | %-7s | %s'
                  % (m['name'], variant, m['kind'],
                     cell(counts, ('i',), sizes), cell(counts, ('ii',), sizes),
                     ('YES' if iii else '-'),
                     cell(counts, iv, sizes),
                     letters(counts, (('iva', 'a'), ('ivb', 'b'), ('ivo', 'o'), ('ivc', 'c'), ('ivd', 'd'))),
                     cell(counts, v, sizes),
                     letters(counts, (('vw', 'w'), ('vs', 's'), ('vr', 'r'), ('vo', 'o'), ('vm', 'm'), ('vx', 'x'), ('vp', 'p'))),
                     cell(counts, ('dup',), sizes), (str(n_exc) + str(st.exc_types)) if n_exc else '-'),
                  ('   z_low_min=%+.1f z_high_max=%+.1f' % (zl, zh)) if iii else '')
    print()
    print('legend: Rn/An/Bn/Nn = number of battery cases of group R/A/BIG/N>2^53 in which the check flags; '
          'sizes %s; (iii) is one aggregated z-band test over the whole battery (|z| > %.0f)' % (sizes, ZTHR))
    undetected = [(r['name'], r['variant']) for r in rows
                  if not r['iii'] and not r['exc'] and not any(any(r['counts'][c].values()) for c in H.CHECKS)]
    print('not detected by anything (incl. dup): %s' % undetected)
    out = dict(seed=seed, sizes=sizes, zthr=ZTHR, baseline=base, rows=rows, seconds=time.time() - t0)
    with open(__file__.rsplit('/', 1)[0] + '/results_mutants.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    print('total %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
