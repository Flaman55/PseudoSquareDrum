"""
mutants.py -- realistic bugs injected one at a time into drum.py by textual
patching (the prototype source itself stays clean).  Every patch must match
exactly once inside its scope, otherwise loading the mutant fails loudly.

Each mutant: name, variants it can affect ('u', 'cell' or 'both'), class
(DROP = silently loses candidates, FALSE = lets wrong candidates through,
DUP = reports things twice), description, patches [(scope, old, new)].
"""
import re
import types

SRC_PATH = __file__.rsplit('/', 1)[0] + '/drum.py'


def _scope_span(src, scope):
    if scope is None:
        return 0, len(src)
    start = 0
    if '.' in scope:
        cls, scope = scope.split('.')
        mc = re.search(r'^class %s\b' % re.escape(cls), src, re.M)
        assert mc, 'class %s not found' % cls
        start = mc.end()
    m = re.compile(r'^( *)def %s\(' % re.escape(scope), re.M).search(src, start)
    assert m, 'scope %s not found' % scope
    indent = m.group(1)
    nxt = re.compile(r'^%s(def |class )' % indent if indent else r'^(def |class )', re.M)
    m2 = nxt.search(src, m.end())
    return m.start(), (m2.start() if m2 else len(src))


def mutate_source(src, patches):
    for scope, old, new in patches:
        a, b = _scope_span(src, scope)
        body = src[a:b]
        assert body.count(old) == 1, 'patch %r matches %d times in scope %s' % (old, body.count(old), scope)
        src = src[:a] + body.replace(old, new) + src[b:]
    return src


def load(patches=(), name='drum_mut'):
    with open(SRC_PATH) as fh:
        src = fh.read()
    src = mutate_source(src, patches)
    mod = types.ModuleType(name)
    mod.__file__ = SRC_PATH
    exec(compile(src, SRC_PATH + ':' + name, 'exec'), mod.__dict__)
    return mod


M = []


def mutant(name, variants, kind, desc, patches):
    M.append(dict(name=name, variants=variants, kind=kind, desc=desc, patches=patches))


# ----------------------------------------------------------------- j handling
mutant('drop_j_first', 'both', 'DROP', 'j = 0 never processed',
       [('run', 'J = list(range(jmin, jmax + 1))', 'J = list(range(jmin + 1, jmax + 1))')])
mutant('drop_j_last', 'both', 'DROP', 'j = 3 never processed',
       [('run', 'J = list(range(jmin, jmax + 1))', 'J = list(range(jmin, jmax))')])
mutant('two_j_per_chunk', 'both', 'DROP', 'exactly two j per chunk, chosen from U0 (j in {1,2} if U0 < M else {2,3})',
       [('run', 'for j in J:', 'for j in (J[1:3] if U0 < M else J[2:4]):')])
mutant('j0_first_chunk_only', 'both', 'DROP', 'j = 0 only gathered for chunk 0 (assumes HI <= chunk width)',
       [('run', 'V0 = LO + j * M - (U1 - 1)',
         'if j == jmin and k > 0:\n                    continue\n                V0 = LO + j * M - (U1 - 1)')])
mutant('no_jM_shift', 'both', 'DROP', 'row index ignores -j*M mod q',
       [('run', 'jsh = [(-jr * M) % q for q in self.bp]', 'jsh = [0 for q in self.bp]')])
mutant('jM_sign', 'both', 'DROP', 'row index uses +j*M mod q instead of -j*M mod q',
       [('run', 'jsh = [(-jr * M) % q for q in self.bp]', 'jsh = [(jr * M) % q for q in self.bp]')])
mutant('j_rows_swapped', 'both', 'DROP', 'rows (shifts) of the j-windows of a chunk mixed up (mirrored)',
       [('run', 'jr = j', 'jr = segs[len(segs) - 1 - si][0]')])
mutant('seg_index_as_j', 'both', 'DROP', 'segment index used instead of j for the row shift',
       [('run', 'jr = j', 'jr = si')])

# --------------------------------------------------------------- window ends
mutant('win_hi_minus1', 'u', 'DROP', 'u-major window upper end: <= / < confusion, loses N = HI-1',
       [('join_u', 'x1 = HI + jM - u', 'x1 = HI + jM - u - 1')])
mutant('win_lo_strict', 'u', 'DROP', 'u-major window lower end: > instead of >=, loses N = LO',
       [('join_u', 'while lo > s0 and vv[lo - 1] >= x0:', 'while lo > s0 and vv[lo - 1] > x0:')])
mutant('win_hi_incl', 'u', 'FALSE', 'u-major window upper end: > instead of >=, admits N = HI',
       [('join_u', 'while hi > s0 and vv[hi - 1] >= x1:', 'while hi > s0 and vv[hi - 1] > x1:')])
mutant('empty_window_break', 'u', 'DROP', 'u-major: an empty window ends the u loop (break instead of continue)',
       [('join_u', 'if lo >= hi:\n                continue', 'if lo >= hi:\n                break')])
mutant('cell_win_lo_strict', 'cell', 'DROP', 'cell-major exact window check: LO < N instead of LO <= N',
       [('candidate', 'if not (LO <= N < HI):', 'if not (LO < N < HI):')])
mutant('cell_no_window_check', 'cell', 'FALSE', 'cell-major: survivors are not window-checked',
       [('candidate', 'else:\n                return ', 'else:\n                pass   ')])

# --------------------------------------------------------------------- masks
mutant('mask_last_word', 'u', 'DROP', 'last-word mask (1<<(hi&63))-1: zero when hi is a multiple of 64',
       [('join_u', 'last = ALL64 >> (63 - ((hi - 1) & 63))', 'last = (1 << (hi & 63)) - 1')])
mutant('mask_first_word', 'u', 'DROP', 'first-word mask shifted by one bit too many (loses the first v of the window)',
       [('join_u', 'first = (ALL64 << (lo & 63)) & ALL64', 'first = (ALL64 << ((lo & 63) + 1)) & ALL64')])
mutant('first_bit_only', 'both', 'DROP', 'only the lowest set bit of each 64-bit word is extracted',
       [('join_u', 'while word:', 'if word:'), ('join_cell', 'while word:', 'if word:')])

# ---------------------------------------------------------------- Legendre / rows
mutant('zero_is_square', 'both', 'FALSE', 'residue 0 treated as a square by the funnel (rows and sequential rings; drum lists unaffected)',
       [('legendre_word', 'for x in range(1, q):', 'for x in range(0, q):'),
        ('Drum.__init__', 'allowed[q] = [x for x in range(q) if', 'allowed[q] = [x for x in range(1, q) if')])
mutant('rot_direction', 'both', 'DROP', 'row builder rotates the Legendre word the wrong way',
       [('rot_word', '((L >> r) | (L << (q - r)))', '((L << r) | (L >> (q - r)))')])
mutant('rows_sign_flipped', 'both', 'DROP', 'rows built from chi(-x): invisible for q = 1 mod 4, fatal for q = 3 mod 4',
       [('Drum.__init__', 'L = self.lw[q]\n            cols = []',
         'L = self.lw[q]\n            L = sum((L >> ((-x) % q) & 1) << x for x in range(q))\n            cols = []')])
mutant('field_overflow', 'both', 'DROP', 'carried residue field too narrow (6 bits): residues fit, but unreduced sums of rings q >= 37 carry into the next ring',
       [(None, 'FIELD = 16 ', 'FIELD = 6  ')])
mutant('row_ext_short', 'both', 'DROP', 'row table holds 2q rows per ring: unreduced index + j shift runs into the next ring',
       [(None, 'EXT = 3 ', 'EXT = 2 ')])
mutant('bp_ring_skipped', 'both', 'FALSE', 'first bit-parallel ring never ANDed (off-by-one in the ring loop)',
       [('join_u', 'for t in range(len(self.bp))]', 'for t in range(1, len(self.bp))]'),
        ('join_cell', 'for t in range(len(self.bp))]', 'for t in range(1, len(self.bp))]')])

mutant('row_tail_not_flushed', 'both', 'DROP', 'row builder never flushes the last partial 64-column group (bits of the last n mod 64 slots stay 0)',
       [('build_rows', 'row = int(S[top + s::-q], 2) | (rows[base + s] & keep)',
         'row = (int(S[top + s::-q], 2) & ((1 << (pos & -64)) - 1)) | (rows[base + s] & keep)')])

# ---------------------------------------------------------- chunks / gathers
mutant('chunk_boundary_u', 'both', 'DROP', 'gather loses a u exactly equal to the chunk start',
       [('gather_u', 'lo = bisect_left(Bv, U0 - a)', 'lo = bisect_right(Bv, U0 - a)')])
mutant('boundary_u_twice', 'both', 'DUP', 'a u equal to a chunk end is gathered by both chunks',
       [('gather_u', 'hi = bisect_left(Bv, U1 - a)', 'hi = bisect_right(Bv, U1 - a)')])
mutant('last_chunk_lost', 'both', 'DROP', 'number of chunks rounded down: the tail of the u range is never visited',
       [('run', 'nchunks = -(-UEND // W)', 'nchunks = UEND // W')])
mutant('v_range_top_short', 'both', 'DROP', 'v range of a chunk one value short at the top',
       [('run', 'V1 = HI + j * M - U0 ', 'V1 = HI + j * M - U0 - 1 ')])
mutant('v_range_bottom_excl', 'both', 'DROP', 'v gather loses a v exactly equal to the range start',
       [('gather_v', 'lo = bisect_left(Dv, V0 - c)', 'lo = bisect_right(Dv, V0 - c)')])
mutant('v_run_short', 'both', 'DROP', 'every gathered run of D is one element short',
       [('gather_v', 'hi = bisect_left(Dv, V1 - c)', 'hi = bisect_left(Dv, V1 - c) - 1')])

mutant('unsigned_v_range', 'both', 'DROP', 'v range start computed in unsigned arithmetic: a negative start wraps instead of clamping to 0',
       [('run', 'if V0 < 0:\n                    V0 = 0', 'V0 %= 1 << 128')])
mutant('unsigned_window', 'both', 'DROP', 'window lower bound computed in unsigned arithmetic (negative bound wraps to a huge value)',
       [('join_u', 'x0 = LO + jM - u  ', 'x0 = (LO + jM - u) % (1 << 128)  '),
        ('join_cell', 'b0 = LO + jM - vmax  ', 'b0 = (LO + jM - vmax) % (1 << 128)  ')])

# ----------------------------------------------------------------------- sort
mutant('sort_key_truncated', 'both', 'DROP', 'truncated sort key used as if exact (no tie fix-up)',
       [('sort_block', 'if e - i > 1:', 'if False:')])
mutant('sort_ties_pairs_only', 'both', 'DROP', 'duplicate truncated keys: only runs of exactly two are fixed up',
       [('sort_block', 'if e - i > 1:', 'if e - i == 2:')])

# -------------------------------------------------------- cell-major specific
mutant('stale_pad_bits', 'both', 'DUP', 'rows zero-padded only to a 64-bit word although cells are wider: stale bits beyond the block end',
       [('run', 'nslots = align_up(end, AL)', 'nslots = align_up(end, 64)')])
mutant('stale_vmax', 'cell', 'DROP', 'last partial cell takes vmax from a stale slot beyond the block end',
       [('join_cell', 'vmax = vv[c1 - 1]', 'vmax = vv[c0 + CELL - 1]')])
mutant('cell_range_hi', 'cell', 'DROP', 'cell u-range upper bound uses vmax instead of vmin',
       [('join_cell', 'b1 = HI + jM - vmin', 'b1 = HI + jM - vmax')])
mutant('cell_range_lo', 'cell', 'DROP', 'cell u-range lower bound uses vmin instead of vmax',
       [('join_cell', 'b0 = LO + jM - vmax', 'b0 = LO + jM - vmin')])
mutant('last_partial_cell', 'cell', 'DROP', 'cell loop stops before the last partial cell',
       [('join_cell', 'while c0 < s1:', 'while c0 + CELL <= s1:')])

mutant('cellk_exact_bounds', 'cellk', 'DROP', 'cell-major on truncated-key order takes v[first], v[last] of the cell as its min/max',
       [('join_cellk', 'vmin = vbase + (kb[c0] << vsh)', 'vmin = self.vbuf[c0]'),
        ('join_cellk', 'vmax = vbase + ((kb[c1 - 1] + 1) << vsh) - 1', 'vmax = self.vbuf[c1 - 1]')])
mutant('cellk_key_floor', 'cellk', 'DROP', 'cell-major on truncated-key order: upper v bound of the cell is the key floor (bucket width forgotten)',
       [('join_cellk', 'vmax = vbase + ((kb[c1 - 1] + 1) << vsh) - 1', 'vmax = vbase + (kb[c1 - 1] << vsh)')])

# ------------------------------------------------------------ lists / tail
mutant('list_D_short', 'both', 'DROP', 'list D built one element short (its largest lift is missing)',
       [('Drum.__init__', 'vals.sort()\n', 'vals.sort()\n            if X == 3 and len(vals) > 1:\n                vals.pop()\n')])
mutant('rest_ring_skipped', 'both', 'FALSE', 'first sequential (remaining) ring never tested',
       [('candidate', 'for q in self.rest:', 'for q in self.rest[1:]:')])
mutant('tail_64bit', 'both', 'DROP', 'remaining rings reduce only the low 64 bits of N',
       [('candidate', 'if not lw[q] >> (N % q) & 1:\n                return', 'if not lw[q] >> ((N & ALL64) % q) & 1:\n                return')])

# ------------------------------------------------------------------ the end
mutant('float_square_test', 'both', 'DROP', 'square test in floating point: sqrt(N) == floor(sqrt(N))',
       [('run', 'r = math.isqrt(N)\n            if r * r == N:', 'r = math.sqrt(N)\n            if r == math.floor(r):')])


def by_name(name):
    for m in M:
        if m['name'] == name:
            return m
    raise KeyError(name)


if __name__ == '__main__':
    for m in M:
        load(m['patches'], 'mut_' + m['name'])
    print('%d mutants, all patches apply exactly once' % len(M))
