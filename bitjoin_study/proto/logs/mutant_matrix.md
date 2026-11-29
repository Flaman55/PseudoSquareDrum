| # | mutant | var | class | (i) | (ii) | (iii) | (iv) | (v) | dup |
|---|---|---|---|---|---|---|---|---|---|
| 1 | drop_j_first | both | DROP | 32/7 | 32/5 | - | 76/37 boc | - | - |
| 2 | drop_j_last | both | DROP | 31/16 | 31/16 | - | 64/67 boc | - | - |
| 3 | two_j_per_chunk | both | DROP | 48/15 | 48/14 | - | 80/44 boc | - | - |
| 4 | j0_first_chunk_only | both | DROP | 17/3 | 16/2 | - | 42/13 boc | - | - |
| 5 | no_jM_shift | both | DROP | 76/55 | 74/53 | - | - | 67/31 r | - |
| 6 | jM_sign | both | DROP | 73/56 | 72/55 | - | - | 66/32 r | - |
| 7 | j_rows_swapped | both | DROP | 66/50 | 65/48 | - | - | 59/25 r | - |
| 8 | seg_index_as_j | both | DROP | 50/44 | 50/43 | - | - | 49/26 r | - |
| 9 | win_hi_minus1 | u | DROP | 0/33 | 0/32 | - | 0/37 c | - | - |
| 10 | win_lo_strict | u | DROP | 2/22 | 2/21 | - | 2/25 c | - | - |
| 11 | win_hi_incl | u | FALSE | 0/13 | 0/11 | - | 0/14 c | 0/13 w | - |
| 12 | empty_window_break | u | DROP | 44/31 | 42/31 | - | 51/35 c | - | - |
| 13 | cell_win_lo_strict | cell | DROP | 2/22 | 2/21 | - | - | - | - |
| 14 | cell_no_window_check | cell | FALSE | 70/66 | 70/66 | yes | - | - | - |
| 15 | mask_last_word | u | DROP | 14/3 | 14/3 | - | - | 15/3 m | - |
| 16 | mask_first_word | u | DROP | 74/68 | 73/67 | - | - | 82/75 m | - |
| 17 | first_bit_only | u | DROP | 56/24 | 55/24 | - | - | 56/25 x | - |
| 18 | first_bit_only | cell | DROP | 60/35 | 59/35 | - | - | 72/67 x | - |
| 19 | zero_is_square | both | FALSE | 68/28 | 66/27 | yes | - | 95/99 p | - |
| 20 | rot_direction | both | DROP | 72/55 | 71/55 | - | - | 57/26 r | - |
| 21 | rows_sign_flipped | both | DROP | 66/52 | 65/52 | yes | - | 51/19 r | - |
| 22 | field_overflow | both | DROP | 24/9 | 23/9 | - | - | 17/0 r | - |
| 23 | row_ext_short | both | DROP | 50/29 | 49/29 | yes | - | 25/4 r | - |
| 24 | bp_ring_skipped | both | FALSE | 65/26 | 62/25 | - | - | 68/33 r | - |
| 25 | row_tail_not_flushed | both | DROP | 47/35 | 46/35 | yes | - | 66/71 p | - |
| 26 | chunk_boundary_u | both | DROP | 3/20 | 3/20 | - | 6/31 ac | - | - |
| 27 | boundary_u_twice | both | DUP | - | 0/13 | - | 1/27 ac | - | 0/13 |
| 28 | last_chunk_lost | both | DROP | 14/13 | 14/13 | - | 40/60 aoc | - | - |
| 29 | v_range_top_short | both | DROP | 0/14 | 0/14 | - | 2/16 boc | - | - |
| 30 | v_range_bottom_excl | both | DROP | 3/6 | 3/5 | - | 12/15 boc | - | - |
| 31 | v_run_short | both | DROP | 72/59 | 71/57 | - | 100/100 boc | - | - |
| 32 | unsigned_v_range | both | DROP | 45/16 | 44/15 | - | 71/38 boc | - | - |
| 33 | unsigned_window | u | DROP | 27/4 | 26/4 | - | 36/6 c | - | - |
| 34 | unsigned_window | cell | DROP | 43/12 | 43/12 | - | 51/19 d | - | - |
| 35 | sort_key_truncated | u | DROP | 42/22 | 40/20 | - | 40/27 c | 60/46 wo | - |
| 36 | sort_key_truncated | cell | DROP | 18/6 | 18/6 | - | 40/27 cd | 60/46 o | - |
| 37 | sort_ties_pairs_only | u | DROP | 40/20 | 39/19 | - | 41/25 c | 56/40 wo | - |
| 38 | sort_ties_pairs_only | cell | DROP | 18/5 | 18/5 | - | 41/25 cd | 56/40 o | - |
| 39 | stale_pad_bits | u | DUP | - | - | - | - | 8/2 p | - |
| 40 | stale_pad_bits | cell | DUP | - | 3/1 | - | - | 8/2 sp | 3/1 |
| 41 | stale_vmax | cell | DROP | 71/65 | 70/65 | - | 86/94 d | - | - |
| 42 | cell_range_hi | cell | DROP | 60/40 | 60/39 | - | 73/72 d | - | - |
| 43 | cell_range_lo | cell | DROP | 60/37 | 59/37 | - | 75/70 d | - | - |
| 44 | last_partial_cell | cell | DROP | 75/67 | 75/66 | - | 90/88 d | - | - |
| 45 | cellk_exact_bounds | cellk | DROP | 4/1 | 4/1 | - | - | - | - |
| 46 | cellk_key_floor | cellk | DROP | 26/16 | 25/15 | - | - | - | - |
| 47 | list_D_short | both | DROP | 51/26 | 51/25 | - | 71/75 boc | - | - |
| 48 | rest_ring_skipped | both | FALSE | 35/10 | 35/10 | - | - | - | - |
| 49 | tail_64bit | both | DROP | N | - | - | - | - | - |
| 50 | float_square_test | both | DROP | N | N | - | - | - | - |

cases: random R+BIG = 173, adversarial A = 110, N>2^53 = 12; z threshold 5

 1 drop_j_first           j = 0 never processed
 2 drop_j_last            j = 3 never processed
 3 two_j_per_chunk        exactly two j per chunk, chosen from U0 (j in {1,2} if U0 < M else {2,3})
 4 j0_first_chunk_only    j = 0 only gathered for chunk 0 (assumes HI <= chunk width)
 5 no_jM_shift            row index ignores -j*M mod q
 6 jM_sign                row index uses +j*M mod q instead of -j*M mod q
 7 j_rows_swapped         rows (shifts) of the j-windows of a chunk mixed up (mirrored)
 8 seg_index_as_j         segment index used instead of j for the row shift
 9 win_hi_minus1          u-major window upper end: <= / < confusion, loses N = HI-1
10 win_lo_strict          u-major window lower end: > instead of >=, loses N = LO
11 win_hi_incl            u-major window upper end: > instead of >=, admits N = HI
12 empty_window_break     u-major: an empty window ends the u loop (break instead of continue)
13 cell_win_lo_strict     cell-major exact window check: LO < N instead of LO <= N
14 cell_no_window_check   cell-major: survivors are not window-checked
15 mask_last_word         last-word mask (1<<(hi&63))-1: zero when hi is a multiple of 64
16 mask_first_word        first-word mask shifted by one bit too many (loses the first v of the window)
17 first_bit_only         only the lowest set bit of each 64-bit word is extracted
18 first_bit_only         only the lowest set bit of each 64-bit word is extracted
19 zero_is_square         residue 0 treated as a square by the funnel (rows and sequential rings; drum lists unaffected)
20 rot_direction          row builder rotates the Legendre word the wrong way
21 rows_sign_flipped      rows built from chi(-x): invisible for q = 1 mod 4, fatal for q = 3 mod 4
22 field_overflow         carried residue field too narrow (6 bits): residues fit, but unreduced sums of rings q >= 37 carry into the next ring
23 row_ext_short          row table holds 2q rows per ring: unreduced index + j shift runs into the next ring
24 bp_ring_skipped        first bit-parallel ring never ANDed (off-by-one in the ring loop)
25 row_tail_not_flushed   row builder never flushes the last partial 64-column group (bits of the last n mod 64 slots stay 0)
26 chunk_boundary_u       gather loses a u exactly equal to the chunk start
27 boundary_u_twice       a u equal to a chunk end is gathered by both chunks
28 last_chunk_lost        number of chunks rounded down: the tail of the u range is never visited
29 v_range_top_short      v range of a chunk one value short at the top
30 v_range_bottom_excl    v gather loses a v exactly equal to the range start
31 v_run_short            every gathered run of D is one element short
32 unsigned_v_range       v range start computed in unsigned arithmetic: a negative start wraps instead of clamping to 0
33 unsigned_window        window lower bound computed in unsigned arithmetic (negative bound wraps to a huge value)
34 unsigned_window        window lower bound computed in unsigned arithmetic (negative bound wraps to a huge value)
35 sort_key_truncated     truncated sort key used as if exact (no tie fix-up)
36 sort_key_truncated     truncated sort key used as if exact (no tie fix-up)
37 sort_ties_pairs_only   duplicate truncated keys: only runs of exactly two are fixed up
38 sort_ties_pairs_only   duplicate truncated keys: only runs of exactly two are fixed up
39 stale_pad_bits         rows zero-padded only to a 64-bit word although cells are wider: stale bits beyond the block end
40 stale_pad_bits         rows zero-padded only to a 64-bit word although cells are wider: stale bits beyond the block end
41 stale_vmax             last partial cell takes vmax from a stale slot beyond the block end
42 cell_range_hi          cell u-range upper bound uses vmax instead of vmin
43 cell_range_lo          cell u-range lower bound uses vmin instead of vmax
44 last_partial_cell      cell loop stops before the last partial cell
45 cellk_exact_bounds     cell-major on truncated-key order takes v[first], v[last] of the cell as its min/max
46 cellk_key_floor        cell-major on truncated-key order: upper v bound of the cell is the key floor (bucket width forgotten)
47 list_D_short           list D built one element short (its largest lift is missing)
48 rest_ring_skipped      first sequential (remaining) ring never tested
49 tail_64bit             remaining rings reduce only the low 64 bits of N
50 float_square_test      square test in floating point: sqrt(N) == floor(sqrt(N))
