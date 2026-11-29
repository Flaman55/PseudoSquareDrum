"""summarize_mutants.py -- compact Markdown detection matrix from results_mutants.json.

Cell format:  r/a  = percentage of the random-parameter cases (groups R+BIG) and
of the adversarially aligned cases (group A) in which the check flags;
'N' = flagged only in the N>2^53 group;  '-' = never flagged.
"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else __file__.rsplit('/', 1)[0] + '/results_mutants.json'
D = json.load(open(path))
sz = D['sizes']
nR = sz['R'] + sz['BIG']
nA = sz['A']


def pct(n, d):
    if n == 0:
        return '0'
    p = 100.0 * n / d
    return '<1' if p < 0.5 else '%.0f' % p


def cell(counts, chks):
    r = max(counts[c].get('R', 0) + counts[c].get('BIG', 0) for c in chks)
    a = max(counts[c].get('A', 0) for c in chks)
    n = max(counts[c].get('N>2^53', 0) for c in chks)
    if r == 0 and a == 0:
        return 'N' if n else '-'
    return '%s/%s' % (pct(r, nR), pct(a, nA))


def letters(counts, mapping):
    return ''.join(l for chk, l in mapping if any(counts[chk].values()))


IV = (('iva', 'a'), ('ivb', 'b'), ('ivo', 'o'), ('ivc', 'c'), ('ivd', 'd'))
V = (('vw', 'w'), ('vs', 's'), ('vr', 'r'), ('vo', 'o'), ('vm', 'm'), ('vx', 'x'), ('vp', 'p'))

rows = []
for r in D['rows']:
    c = r['counts']
    iv = cell(c, [k for k, _ in IV])
    v = cell(c, [k for k, _ in V])
    rows.append([r['name'], r['variant'], r['kind'],
                 cell(c, ['i']), cell(c, ['ii']), 'yes' if r['iii'] else '-',
                 (iv + ' ' + letters(c, IV)).strip() if iv != '-' else '-',
                 (v + ' ' + letters(c, V)).strip() if v != '-' else '-',
                 cell(c, ['dup']), r['desc']])
# merge u / cell rows with identical detection pattern
merged = []
for row in rows:
    if merged and merged[-1][0] == row[0] and merged[-1][3:9] == row[3:9]:
        merged[-1][1] = 'both'
    else:
        merged.append(row)
print('| # | mutant | var | class | (i) | (ii) | (iii) | (iv) | (v) | dup |')
print('|---|---|---|---|---|---|---|---|---|---|')
for i, r in enumerate(merged, 1):
    print('| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % tuple([i] + r[:9]))
print()
print('cases: random R+BIG = %d, adversarial A = %d, N>2^53 = %d; z threshold %.0f' % (nR, nA, sz['N>2^53'], D['zthr']))
print()
for i, r in enumerate(merged, 1):
    print('%2d %-22s %s' % (i, r[0], r[9]))
